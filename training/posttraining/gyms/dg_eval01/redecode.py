"""Operator-only capped BF16 dev replication. Private outputs, no training or cloud I/O."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
from score_dev import ARMS, SPLITS, init, rows, score, select, verify
from tokenizers import Tokenizer
from torch.nn import functional as F

TOKENIZER = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"
ARC = "0f87ccd8f51196b3c5923b66e270f8550a13adab0a64b4dc5d24b9ffe793e3f8"


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def reader_prompt(note, question):
    return (
        "<|im_start|>system\nAnswer the question concisely using ONLY the provided notes/excerpts. "
        "Output just the short answer.<|im_end|>\n<|im_start|>user\nNotes:\n"
        + note
        + "\n\nQuestion: "
        + question
        + "<|im_end|>\n<|im_start|>assistant\n"
    )


class Decode:
    """Incremental replication using the pinned model's projections. One cache per visit."""

    def __init__(self, mod, model, tok):
        self.mod = mod
        self.m = model
        self.tok = tok
        self.stops = {0, 2, tok.token_to_id("<|im_end|>")}

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def step(self, ids, start, cache, static=None):
        m = self.m
        mod = self.mod
        size = ids.shape[-1]
        indices = slice(start, start + size)
        trig = (m.cos[:, :, indices], m.sin[:, :, indices])
        if static is not None:
            pos, mask = static
            trig = tuple(t[0, 0].index_select(0, pos)[:, None, None, :] for t in (m.cos, m.sin))
        x = F.embedding(ids, m.base["embed__weight"])
        if m.adapter_enabled:
            x = x + F.embedding(ids.clamp(max=15), m.special_embed_delta) * (ids < 16).unsqueeze(-1)
        for visit, block in enumerate(mod.SCHEDULE_R2):

            def proj(h, key, b=block, v=visit):
                return m._lin(h, b, v, key)

            def norm(h, n, b=block):
                return mod._rms_norm(h, m.base[f"blocks__{b}__n{n}__weight"], m.norm_eps)

            h = norm(x, 1)
            q, k, v = [proj(h, key).view(len(ids), size, -1, m.Dh).transpose(1, 2) for key in ("q", "kp", "v")]
            q = mod._apply_rope_interleaved(q, *trig)
            k = mod._apply_rope_interleaved(k, *trig)
            if static is not None:
                index = pos[:, None, None, None].expand_as(k)
                k = cache[visit][0].scatter_(2, index, k)
                v = cache[visit][1].scatter_(2, index, v)
            elif start:
                k = torch.cat([cache[visit][0], k], dim=2)
                v = torch.cat([cache[visit][1], v], dim=2)
            cache[visit] = (k, v)
            z = F.scaled_dot_product_attention(
                q,
                k.repeat_interleave(4, 1),
                v.repeat_interleave(4, 1),
                attn_mask=mask if static is not None else None,
                is_causal=static is None and start == 0,
            )
            x = x + proj(z.transpose(1, 2).reshape(len(ids), size, -1), "o")
            h = norm(x, 2)
            x = x + proj(F.silu(proj(h, "gate")) * proj(h, "up"), "down")
        final = mod._rms_norm(x[:, -1], m.base["norm__weight"], m.norm_eps)
        logits = F.linear(final, m.base["embed__weight"])
        if m.adapter_enabled:
            logits = logits.index_add(-1, m._special_ids, F.linear(final, m.special_embed_delta))
        return logits.float() if static is not None else logits[0].float()

    def batch(self, prompts, cap, bucket):
        # Pre-fill individually. Decode equal-budget rows together, with distinct absolute
        # positions and a causal prefix mask. Replay one fixed CUDA graph per batch.
        m = self.m
        inputs = [self.encode(p)[-(bucket - cap) :] for p in prompts]
        sizes = list(map(len, inputs))
        cache = {}
        initial = []
        batch = len(inputs)
        width = max(sizes) + cap
        for i, ids in enumerate(inputs):
            temp = {}
            initial.append(self.step(torch.tensor([ids], device=m.dev), 0, temp))
            for visit, kv in temp.items():
                if visit not in cache:
                    cache[visit] = tuple(x.new_zeros(batch, m.KV_H, width, m.Dh) for x in kv)
                for target, value in zip(cache[visit], kv, strict=True):
                    target[i, :, : len(ids)] = value[0]
        pos = torch.tensor(sizes, device=m.dev)
        seq = torch.arange(width, device=m.dev)
        logits = torch.stack(initial)
        tokens = logits.argmax(-1, keepdim=True)

        def forward():
            mask = (seq[None, :] <= pos[:, None])[:, None, None, :]
            return self.step(tokens, 0, cache, (pos, mask))

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                forward()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = forward()
        history = []
        for j in range(cap):
            top, idx = logits.topk(2)
            prob = logits.softmax(1).gather(1, tokens)
            alt = torch.where(tokens == idx[:, :1], idx[:, 1:], idx[:, :1])
            history.append(torch.cat((tokens.float(), prob, top[:, :1] - top[:, 1:], alt.float()), dim=1))
            if j + 1 < cap:
                graph.replay()
                if j == 0:
                    probe = torch.tensor([[*inputs[0], int(tokens[0, 0])]], device=m.dev)
                    torch.testing.assert_close(out[0], self.step(probe, 0, {}), atol=1.0, rtol=0.05)
                pos.add_(1)
                logits = out
                tokens.copy_(out.argmax(1, keepdim=True))
        answers = []
        for size, history_row in zip(sizes, torch.stack(history, dim=1).tolist(), strict=True):
            generated = []
            details = []
            for token, confidence, margin, other in history_row:
                generated.append(int(token))
                details.append((confidence, margin, int(other)))
                if int(token) in self.stops:
                    break
            text = self.tok.decode([x for x in generated if x not in self.stops], skip_special_tokens=cap == 32).strip()
            answers.append(dict(text=text, tokens=generated, top=details, prompt_len=size))
        return answers

    def generate(self, prompt, cap, bucket):
        ids = self.encode(prompt)[-(bucket - cap) :]
        data = torch.tensor([ids], device=self.m.dev)
        cache = {}
        logits = self.step(data, 0, cache)
        generated = []
        details = []
        for i in range(cap):
            choice = int(logits.argmax().item())
            top, idx = logits.topk(2)
            prob = logits.softmax(0)[choice]
            details.append((float(prob), float(top[0] - top[1]), int(idx[1] if idx[0] == choice else idx[0])))
            generated.append(choice)
            if choice in self.stops or i + 1 == cap:
                break
            logits = self.step(torch.tensor([[choice]], device=self.m.dev), len(ids) + i, cache)
        text = self.tok.decode([x for x in generated if x not in self.stops], skip_special_tokens=cap == 32).strip()
        return dict(text=text, tokens=generated, top=details, prompt_len=len(ids))

    def read(self, note, r, ans=None):
        prompt = reader_prompt(note, r["question"])
        if ans is None:
            ans = self.generate(prompt, 32, 512)
        ans["ok"] = self.mod._norm(str(r["answer"])) in self.mod._norm(ans["text"])
        prompt_ids = self.encode(prompt)[-480:]
        answer_ids = self.encode(str(r["answer"]))
        ans["forced"] = score(
            self.m, dict(input_ids=prompt_ids + answer_ids, loss_mask=[0] * len(prompt_ids) + [1] * len(answer_ids))
        )
        return ans

    def retention(self, item):
        labels = item["labels"]
        choices = "\n".join(f"{k}. {v}" for k, v in zip(labels, item["texts"], strict=True))
        prompt = f"Question: {item['question']}\n{choices}\nAnswer:\n"
        tokens = [self.encode(k) for k in labels]
        if any(len(t) != 1 for t in tokens):
            raise ValueError("expected one-token ARC labels")
        data = torch.tensor([self.encode(prompt)[-2047:]], device=self.m.dev)
        logits = self.step(data, 0, {})[[t[0] for t in tokens]]
        return labels[int(logits.argmax())] == item["answer"]


def get_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--repair", type=Path)
    return p.parse_args()


@torch.inference_mode()
def main():
    args = get_args()
    if not os.environ.get("VRAMORAMA_LEASE"):
        raise RuntimeError("Operator GPU lease required")
    torch.cuda.set_per_process_memory_fraction(0.30)
    start = time.monotonic()
    torch.manual_seed(0)
    root, base, out = args.root, args.base, args.out
    out.mkdir(exist_ok=True)
    tok = Tokenizer.from_file(str(verify(base.parent / "npu_tokenizer_chatml/tokenizer.json", TOKENIZER)))
    mod, m = init(root, base, "cuda:0")
    d = Decode(mod, m, tok)
    if args.repair:
        from repair import evaluate

        evaluate(d, args)
        return
    wiki = rows(root, "wiki")
    arc = json.loads(verify(base.parent / "basil_vs_aleph_bench/suite_items_v1.json", ARC).read_text(encoding="utf8"))[
        "ARC-Challenge"
    ]
    for arm in ARMS:
        select(m, root, arm)
        probe = torch.tensor([wiki[0]["input_ids"][:64]], device=m.dev)
        torch.testing.assert_close(d.step(probe, 0, {}), m.forward_logits(probe)[0, -1].float(), atol=0.25, rtol=0.02)
        for domain in SPLITS:
            for i, r in enumerate(rows(root, domain)):
                path = out / f"{domain}-{arm}-{i}.json"
                if not path.exists():
                    save(path, score(m, r))
        if not (out / f"arc-{arm}.json").exists():
            save(out / f"arc-{arm}.json", [d.retention(r) for r in arc])
        print("forced", arm, round(time.monotonic() - start), flush=True)
    for arm in ARMS:
        select(m, root, arm)
        for i in range(0, len(wiki), 12):
            paths = [out / f"entry-{arm}-{j}.json" for j in range(i, i + 12)]
            if all(p.exists() for p in paths):
                continue
            values = d.batch([r["prompt_text"] for r in wiki[i : i + 12]], 160, 1024)
            for path, value in zip(paths, values, strict=True):
                save(path, value)
        print("notes", arm, round(time.monotonic() - start), flush=True)
    for reader in ("frozen_aleph", "ckpt_final"):
        select(m, root, reader)
        for arm in [*ARMS, "plain_topk"]:
            for i in range(0, len(wiki), 12):
                paths = [out / f"read-{arm}-{reader}-{j}.json" for j in range(i, i + 12)]
                if all(p.exists() for p in paths):
                    continue
                batch = wiki[i : i + 12]
                notes = [
                    r["plain_topk_capped"]
                    if arm == "plain_topk"
                    else json.loads((out / f"entry-{arm}-{j}.json").read_text())["text"]
                    for j, r in enumerate(batch, i)
                ]
                vals = d.batch(
                    [reader_prompt(note, r["question"]) for note, r in zip(notes, batch, strict=True)], 32, 512
                )
                for path, v, note, r in zip(paths, vals, notes, batch, strict=True):
                    save(path, d.read(note, r, v))
            print("reader", reader, arm, round(time.monotonic() - start), flush=True)
    print("peak bytes", torch.cuda.max_memory_reserved())


if __name__ == "__main__":
    main()
