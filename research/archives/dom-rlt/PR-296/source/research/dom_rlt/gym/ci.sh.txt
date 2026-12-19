#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out="${1:?absolute fresh output directory}"
mkdir -p "$out"
export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
corpus=../history/followup/train_pairs.jsonl
args=(--prior04 ../04 --prior05 ../05 --corpus "$corpus")
for f in frozen_design.sha256 plasticity_design.sha256 balanced_design.sha256; do sha256sum -c "$f"; done
python unpack_receipts.py --out "$out/archived"
cp gym.py PROTOCOL.md plasticity.py PLASTICITY_PROTOCOL.md plasticity_balanced.py BALANCED_PROTOCOL.md suites.json "$out/archived/"
python verify_all.py --dir "$out/archived" "${args[@]}" > "$out/archived-audit.json"
for s in 601 607 613; do python run_seed.py --study gym --seed "$s" "${args[@]}" --out "$out/seed-$s"; done
python merge_shards.py --shards "$out/seed-601" "$out/seed-607" "$out/seed-613" --out "$out/replay"
python plasticity.py "${args[@]}" --suites "$out/replay/suites.json" --out "$out/replay/plasticity.json"
python plasticity_balanced.py "${args[@]}" --suites "$out/replay/suites.json" --out "$out/replay/plasticity_balanced.json"
cp gym.py PROTOCOL.md plasticity.py PLASTICITY_PROTOCOL.md plasticity_balanced.py BALANCED_PROTOCOL.md "$out/replay/"
python interface.py smoke --suites "$out/replay/suites.json" --out "$out/replay/smoke"
python verify_all.py --dir "$out/replay" "${args[@]}" > "$out/replay-audit.json"
python expand_train.py --corpus "$corpus" --out "$out/trajectories.jsonl" > "$out/export.json"
