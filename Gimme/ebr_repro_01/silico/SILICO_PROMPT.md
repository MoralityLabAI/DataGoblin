# Silico Turnkey Runbook & Copy-Paste Prompt — `EBR-REPRO-01` (Phase A 16-Shard Repro + Phase B 60K Faithful Pretrain)

**Why Silico:** Native EBR `global_batch_size = 768` × `K = 2` SXM × `7`-step truncated second-order differentiation (`create_graph=True` through $\nabla_z E$) requires `~18–36 GiB` working memory (`sudoku.yaml` fused vs. `sudoku_paper.yaml` reference) and `~3–4 H200-hours` for `60K` updates — overflowing a `16 GiB` RTX 5080 Laptop into `20.3 GiB` host system-RAM PCIe spill (`0.00 it/s` + TDR resets). Running Phase B on Silico preserves the **exact unmodified `global_batch_size = 768` paper recipe** with zero gradient-accumulation compromise and zero spill.

---

## Copy-Paste Prompt for Silico

```text
Execute EBR-REPRO-01 (Phase A official checkpoint reproduction + Phase B faithful 60K random-init Sudoku-Extreme pretraining) on GPU using the pinned official wwillchen/ebr@5036bda850a3db12f0db381935d1a4cbbfda9c30 codebase WITHOUT semantic modifications.

STRICT RULES (FIXED):
1. Pin exact upstream commits/revisions:
   - Code:     https://github.com/wwillchen/ebr @ 5036bda850a3db12f0db381935d1a4cbbfda9c30
   - Dataset:  sapientinc/sudoku-extreme @ 58942f96baeb572ca3127e2a9e9c70f330783d6b (built via official `python -m dataset.build_sudoku_dataset --output-dir data/sudoku-extreme-1k-aug-1000 --subsample-size 1000 --num-aug 1000`)
   - Weights:  wxingxu/ebr @ da0172a51409281079094bb5f6d19b5bdc1c44bb (`sudoku-extreme/sudoku.pth`, MUST verify SHA-256 == 541e57489d8239e36f4124ab63e6ce1ca73322d352e64e8b507f35a83016bd7a against `scripts/download.sh`).
2. Read HF_TOKEN from environment ONLY; NEVER print, log, or commit it.
3. Preserve exact original Phase B architecture & recipe with ZERO extra BPD or contrastive losses:
   - Config: `train/sudoku` (fused Triton + compiled descent wrapper, exact `sudoku_paper` recipe with speed flags; verify parity vs `train/sudoku_paper` first!)
   - d=256, ~1.78M params, 2 attention blocks, global_batch_size=768 (no micro-batch alteration if VRAM fits!), 60,000 updates, 4 training segments, K=2 forward SXM candidates, 7-step truncated differentiation, randomized descent depth/step size, Gaussian noise schedule, RMS projection, native stablemax + correctness-conditioned convergence loss (`convergence_loss_weight=0.75`).
   - Optimizer & EMA copied verbatim from pinned config: Muon on 2D hidden matrices, AdamW on remaining parameters, EMA=0.999.
4. Save checkpoints every 5,000 steps (`checkpoint_interval_steps=5000`) and bank checkpoints, `metrics.jsonl`, `all_config.yaml`, and 16-shard eval JSONs directly to Hugging Face dataset repo `AlephFunk/ebr-repro-01-sudoku-checkpoints` under `phase_ab_silico_seed0/`.
5. For BOTH Phase A (released `sudoku.pth`) and Phase B (final `60K` checkpoint, plus intermediate 5K checkpoints if fast):
   - Collect and aggregate ALL 16 shards of the official Sudoku-Extreme evaluator (`422,786` test boards) before claiming full-test replication.
   - Report N=1, N=5, and N=8 exact solve accuracy separately (paper reference: 99.4% at N=1, 99.9% at N=5).
6. Stop immediately and report exact error if loss/grad becomes non-finite or a SHA-256 check fails.

EXECUTION:
1. Export `HF_TOKEN` from secret store.
2. Run `bash run_silico_ebr_repro01.sh` (or execute the steps above directly if starting in a clean shell without the script).
3. At completion, return:
   - GPU model, driver/CUDA/PyTorch versions, peak VRAM (GiB), wall time (s), steps/s, and measured training FLOPs vs paper `~3 H200-hrs` / `1.92 EFLOPs`.
   - Phase A 16-shard merged exact accuracy at N=1, N=5, N=8 + `sudoku.pth` SHA-256 confirmation.
   - Phase B learning curve every 5K steps (`total_loss`, `lm_loss`, `convergence_loss`, `grad_norm`, eval exact accuracy) + final 60K 16-shard merged accuracy at N=1, N=5, N=8.
   - Exact Hugging Face commit OIDs, URIs, and SHA-256 hashes for every banked 5K/60K checkpoint and receipt.
```
