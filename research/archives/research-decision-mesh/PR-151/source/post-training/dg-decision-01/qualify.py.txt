"""Runtime qualification: residency, determinism, RSS, cold load, prefill, decode, sequential/concurrent, handoff."""
from __future__ import annotations

import argparse
import json
import statistics
import threading
import time
from pathlib import Path

import menu_envs as M
from runtime import DGAdapter, LiquidAdapter, RssGuard, sha256


def prompts(n: int, split="dev"):
    ts = M.make_split(split, 1)
    out = []
    for i in range(n):
        t = ts[i % len(ts)]
        out.append((t, t.render(M.perm_for(t, i // len(ts)))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", type=Path, required=True)
    ap.add_argument("--liquid", type=Path, required=True)
    ap.add_argument("--dg", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--engine-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--n", type=int, default=12)
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    rec: dict = {"threads_each": a.threads, "gpu": {"CUDA_VISIBLE_DEVICES": "", "llama_ngl": 0}}
    with RssGuard() as guard:
        liq = LiquidAdapter(a.server, a.liquid, a.threads, logdir=a.out.parent)
        dg = DGAdapter(a.dg, a.tokenizer, a.engine_root, a.threads)
        rec["liquid_load"] = liq.load()
        rec["rss_after_liquid"] = guard._tree()
        rec["dg_load"] = dg.load()
        rec["rss_after_both"] = guard._tree()
        rec["dg_sha256"] = sha256(a.dg)
        rec["liquid_sha256"] = sha256(a.liquid)
        ps = prompts(a.n)
        # determinism
        det = {"dg": True, "liquid": True, "dg_max_abs": 0.0, "liquid_max_abs": 0.0}
        for t, p in ps[:4]:
            for name, ad, kw in (("dg", dg, {"depth": 2}), ("liquid", liq, {})):
                x, y = ad.score(p, t.n, **kw), ad.score(p, t.n, **kw)
                d = max(abs(u - v) for u, v in zip(x["lp"], y["lp"], strict=True))
                det[name + "_max_abs"] = max(det[name + "_max_abs"], d)
                det[name] = det[name] and d < 1e-5
        rec["determinism"] = det
        # tokenizers independent
        probe = ps[0][1]
        rec["tokenizers"] = {"dg_tokens": len(dg.tok.encode(probe, add_special_tokens=False).ids),
                             "liquid_tokens": liq._req("tokenize", {"content": probe})["tokens"].__len__(),
                             "dg_vocab": dg.tok.get_vocab_size(), "liquid_letter_tokens": liq.letter_tokens,
                             "dg_letter_ids": dg.letter_ids}
        # prefill
        pre = {"dg": {}, "liquid": {}}
        for r in (1, 2, 4):
            xs = [dg.score(p, t.n, r) for t, p in ps[:6]]
            pre["dg"][f"r{r}"] = {
                "cpu_s": statistics.mean(x["cpu"] for x in xs),
                "wall_s": statistics.mean(x["wall"] for x in xs),
                "tokens": statistics.mean(x["tokens"] for x in xs),
                "tok_per_s": sum(x["tokens"] for x in xs) / sum(x["wall"] for x in xs),
            }
        xs = [liq.score(p, t.n) for t, p in ps[:6]]
        pre["liquid"] = {
            "cpu_s": statistics.mean(x["cpu"] for x in xs),
            "wall_s": statistics.mean(x["wall"] for x in xs),
            "tokens": statistics.mean(x["tokens"] for x in xs),
            "tok_per_s": sum(x["tokens"] for x in xs) / sum(x["wall"] for x in xs),
        }
        rec["prefill"] = pre
        # decode
        d = [dg.decode(p, 32, 2) for _, p in ps[:2]]
        g = liq.generate(ps[0][1], 32)
        rec["decode"] = {"dg_r2_tok_per_s": 32 / statistics.mean(x["wall"] for x in d),
                         "dg_cpu_s_per_tok": statistics.mean(x["cpu"] for x in d) / 32,
                         "liquid_tok_per_s": 32 / g["wall"], "liquid_cpu_s_per_tok": g["cpu"] / 32}
        # sequential vs concurrent (dyad per task) and handoff
        def dyad(t, p):
            dg.score(p, t.n, 2)
            liq.score(p, t.n)
        t0 = time.monotonic()
        c0 = time.process_time()
        lcpu0 = sum(liq.ps.cpu_times()[:2])
        for t, p in ps:
            dyad(t, p)
        seq = time.monotonic() - t0
        rec["sequential_dyad"] = {"wall_s": seq, "per_task_s": seq / len(ps),
                                  "cpu_s": (time.process_time() - c0) + sum(liq.ps.cpu_times()[:2]) - lcpu0}
        t0 = time.monotonic()
        c0 = time.process_time()
        lcpu0 = sum(liq.ps.cpu_times()[:2])
        th = []
        for fn in (lambda: [dg.score(p, t.n, 2) for t, p in ps], lambda: [liq.score(p, t.n) for t, p in ps]):
            x = threading.Thread(target=fn)
            x.start()
            th.append(x)
        for x in th:
            x.join()
        conc = time.monotonic() - t0
        rec["concurrent_dyad"] = {"wall_s": conc, "per_task_s": conc / len(ps), "speedup_vs_sequential": seq / conc,
                                  "cpu_s": (time.process_time() - c0) + sum(liq.ps.cpu_times()[:2]) - lcpu0}
        # handoff: blocked vs alternating call order, same calls
        t0 = time.monotonic()
        for t, p in ps:
            dg.score(p, t.n, 2)
        for t, p in ps:
            liq.score(p, t.n)
        blocked = time.monotonic() - t0
        t0 = time.monotonic()
        for t, p in ps:
            dg.score(p, t.n, 2)
            liq.score(p, t.n)
        alt = time.monotonic() - t0
        rec["handoff"] = {"blocked_wall_s": blocked, "alternating_wall_s": alt,
                          "overhead_s_per_switch": (alt - blocked) / (2 * len(ps) - 1)}
        # liquid prompt cache effect on critique-style repeated prefix
        t, p = ps[0]
        liq._req("completion", {"prompt": p, "n_predict": 1, "temperature": 0, "cache_prompt": True})
        t0 = time.monotonic()
        x2 = liq._req("completion", {"prompt": p + " ", "n_predict": 1, "temperature": 0, "cache_prompt": True})
        rec["liquid_prefix_cache"] = {
            "tokens_cached_second_call": x2.get("tokens_cached"),
            "wall_s": time.monotonic() - t0,
        }
        rec["peak_combined_rss_bytes"] = guard.peak
        rec["peak_combined_rss_gib"] = guard.peak / 2**30
        rec["rss_cap_violated"] = guard.violated
        log = (a.out.parent / "llama.log").read_text(errors="ignore")
        rec["liquid_gpu_mentions"] = [
            ln for ln in log.splitlines() if "CUDA" in ln or "Vulkan" in ln or "offloaded" in ln
        ][:5]
        rec["cpu_threads_total"] = 2 * a.threads
        dg.close()
        liq.close()
    a.out.write_text(json.dumps(rec, indent=2))
    print(json.dumps(rec, indent=2))


if __name__ == "__main__":
    main()
