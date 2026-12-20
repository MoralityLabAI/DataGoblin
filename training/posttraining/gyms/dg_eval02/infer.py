"""Private inference under one operator lease. Native Aleph or a local Qwen3.5 snapshot."""

import argparse
import os
import sys
from pathlib import Path

from sources import checked, load, save

from datagoblin.hillclimb.reader import INSTRUCTION, NOTES, PANEL, SIZE

PINS = {
    "chat_template.jinja": "273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80",
    "config.json": "b90b86f35c8e6925ef74ee04d0e758f0a845c83a42089ad82bbaa948de9b4204",
    "merges.txt": "a9d356d7bdf1ef4949e3e748e95b8e10ad9d4e2e838eddc38a0a7b6b94d1db8d",
    "model.safetensors-00001-of-00001.safetensors": "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696",
    "model.safetensors.index.json": "d8a08838a613b025eb7952ed9db11696213e57e76a375661ef5c12f9dd5dcf4e",
    "tokenizer_config.json": "49e2b6e395f959f077f1e992b338919c0d4a9732fc6e613995e06557f843500c",
    "tokenizer.json": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "vocab.json": "ce99b4cb2983d118806ce0a8b777a35b093e2000a503ebde25853284c9dfa003",
}


def messages(note, q):
    return [{"role": "system", "content": INSTRUCTION}, {"role": "user", "content": f"Notes:\n{note}\n\nQuestion: {q}"}]


def native(model, cases, arm):
    from redecode import reader_prompt

    prompts = []
    for note, q in cases:
        if arm == "historical":
            p = reader_prompt(note, q)
        else:
            p = (
                "".join("<|im_start|>" + m["role"] + "\n" + m["content"] + "<|im_end|>\n" for m in messages(note, q))
                + "<|im_start|>assistant\n"
            )
        if len(model.encode(p)) > 480:
            raise ValueError("prompt truncation")
        prompts.append(p)
    for out in model.batch(prompts, 32, 512):
        ids = out["tokens"]
        yield dict(text=out["text"], tokens=ids, stop=ids[-1] in model.stops, prompt=out["prompt_len"])


def candidate(model, cases, arm):
    tok, lm = model
    ps = [
        tok.apply_chat_template(messages(n, q), add_generation_prompt=True, tokenize=False, enable_thinking=False)
        for n, q in cases
    ]
    batch = tok(ps, return_tensors="pt", add_special_tokens=False, padding=True).to("cuda")
    context = batch.input_ids.size(1)
    if context > 480:
        raise ValueError("prompt truncation")
    ys = lm.generate(
        **batch,
        max_new_tokens=32,
        do_sample=False,
        num_beams=1,
        use_cache=True,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
    )
    for n, raw in zip(batch.attention_mask.sum(-1).tolist(), ys[:, context:].tolist(), strict=True):
        ended = tok.eos_token_id in raw
        ids = raw[: raw.index(tok.eos_token_id) + 1] if ended else raw
        yield dict(text=tok.decode(ids, skip_special_tokens=True).strip(), tokens=ids, stop=ended, prompt=n)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--native", nargs=2, type=Path, metavar=("OVERNIGHT", "TOKENIZER"))
    args = parser.parse_args()
    if not os.getenv("VRAMORAMA_LEASE") or os.getenv("HF_HUB_OFFLINE") != "1":
        raise SystemExit("requires offline operator RAM cap and GPU lease")
    import torch

    torch.cuda.set_per_process_memory_fraction(0.30)
    rows = load(checked(args.private / "panel.json", PANEL))["rows"]
    if len(rows) != SIZE:
        raise ValueError("panel size")
    if args.native:
        root, path = args.native
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dg_eval01"))
        from redecode import TOKENIZER, Decode, Tokenizer, init, select

        mod, m = init(root, args.model, "cuda:0")
        select(m, root, "frozen_aleph")
        model = Decode(mod, m, Tokenizer.from_file(str(checked(path, TOKENIZER))))
        arms, generate = ["historical", "aleph"], native
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        for name, digest in PINS.items():
            checked(args.model / name, digest)
        tok = AutoTokenizer.from_pretrained(
            args.model, local_files_only=True, trust_remote_code=False, padding_side="left"
        )
        lm = (
            AutoModelForCausalLM.from_pretrained(
                args.model, local_files_only=True, trust_remote_code=False, dtype=torch.bfloat16
            )
            .eval()
            .to("cuda")
        )
        model = (tok, lm)
        arms, generate = ["qwen"], candidate
    with torch.inference_mode():
        for arm in arms:
            for cond in NOTES:
                dest = args.private / f"{arm}-{cond}.json"
                if dest.exists():
                    raise FileExistsError(dest.name)
                records = []
                for i in range(0, len(rows), 12):
                    batch = rows[i : i + 12]
                    cases = [(r["notes"][cond], r["question"]) for r in batch]
                    for r, output in zip(batch, generate(model, cases, arm), strict=True):
                        records.append(dict(arm=arm, condition=cond, source=r["source"], **output))
                save(dest, records)
                print(arm, cond, len(records), flush=True)


if __name__ == "__main__":
    main()
