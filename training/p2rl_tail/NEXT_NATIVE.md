# Execution prompt for the next native campaign

Work from this P2RL branch and a separate BF02 checkout at `cfb4bf100c1104b4097a30cc2d5766f4505247b3`. Read `P2RL10_RESULTS.md`, `READOUT_PROTOCOL.md` and `LEARNABILITY.md`. Use one CPU model worker at a time. Read the original training stores without writing to them. Keep candidates, receipts and model tensors outside the repository. The reproduction below uses local CPU PyTorch, NumPy, tokenizers, safetensors, psutil and pytest. Lean 4.19.0 checks the standalone proof.

## Reproduce the measured campaign

In PowerShell, set these variables to existing local directories and files. `$Research` is the P2RL checkout, `$BF` the pinned BF02 checkout, and `$Run` an empty output directory. `$Exports` is the ordered array of native model export folders for steps 39, 383 and 1528. `$Tok` is the frozen SmolLM2 tokenizer JSON. `$Dev` is the Stage-1 general dev panel. `$Archive` is the 10M v2 corpus ZIP. `$Stage1` and `$Gold` are the two continuation corpus directories. `$Manifests` contains the three *training checkpoint* manifests in step order. `$Progress` is the cumulative step-1528 PROGRESS.json. These names are local inputs. Use the immutable model revisions in the results report and compare actual model bytes to the pinned LFS digests.

```powershell
Set-Location $Research
$env:PYTHONPATH = "$Research;$BF/src;$Research/src"
$cap = Join-Path $Research 'training/p2rl_tail/cap_windows.py'
python -m pytest -q tests/test_p2rl_tail.py tests/test_p2rl_native_audit.py tests/test_p2rl_qualification.py
python -m pytest -q "$BF/tests/unit/test_gb_bf_02.py"
lean training/p2rl_tail/Retention.lean
python -m training.p2rl_tail.corpus_overlap --dev $Dev --v2-archive $Archive --stages $Stage1 $Gold --out "$Run/overlap.json"
python -m training.p2rl_tail.lineage --exports $Exports --training-manifests $Manifests --progress $Progress --config "$($Exports[1])/llama24/config.json" --tokenizer $Tok --eval-receipts "$($Exports[1])/DEV_EVAL_10M_VS_100M.json" "$($Exports[2])/DEV_EVAL_100M_VS_400M_STAGE1_DEV.json" --overlap "$Run/overlap.json" --out "$Run/custody.json"
python -m datagoblin.goblinbench_bf02 generate --out "$Run/pack" --count 256 --eval-count 64 --seed 20261209
foreach ($export in $Exports) {
    $m = Get-Content -Raw -LiteralPath "$export/MANIFEST.json" | ConvertFrom-Json
    $step = $m.step
    python $cap "$Run/parity$step-cap.json" 1200 training.p2rl_tail.export_parity --export $export --tokenizer $Tok --out "$Run/parity$step.json"
    if ($LASTEXITCODE) { throw "Export parity step $step" }
    python $cap "$Run/bf$step-cap.json" 1200 datagoblin.goblinbench_bf02.native --weights "$export/native/model.safetensors" --weights-sha256 $m.files.'native/model.safetensors'.sha256 --tokenizer $Tok --checkpoint "aleph-$step" --positions $m.positions --pack "$Run/pack" --out "$Run/bf$step" --per-family 1 --permutations 2 --depths 1 2 --threads 2
    if ($LASTEXITCODE) { throw "BF02 step $step" }
    python $cap "$Run/head$step-cap.json" 1200 training.p2rl_tail.native_readout --export $export --tokenizer $Tok --out "$Run/head$step.json"
    if ($LASTEXITCODE) { throw "Readout step $step" }
    python $cap "$Run/nll$step-cap.json" 1200 training.p2rl_tail.native_nll --export $export --dev $Dev --out "$Run/nll$step.json"
    if ($LASTEXITCODE) { throw "NLL step $step" }
    if ($step -gt 39) {
        python $cap "$Run/follow$step-cap.json" 1200 training.p2rl_tail.native_nll --export $export --dev $Dev --skip-per-lane 2 --per-lane 8 --out "$Run/follow$step.json"
        if ($LASTEXITCODE) { throw "Fresh NLL slice step $step" }
    }
}
python -m training.p2rl_tail.nll_contrast --initial "$Run/nll383.json" "$Run/nll1528.json" --fresh "$Run/follow383.json" "$Run/follow1528.json" --out "$Run/nll-contrast.json"
python -m training.p2rl_tail.native_audit --historical "$($Exports[1])/DEV_EVAL_10M_VS_100M.json" --runs "$Run/bf39" "$Run/bf383" "$Run/bf1528" --out "$Run/audit-bf.json"
python -m training.p2rl_tail.resource_verifier --pack "$Run/pack" --runs "$Run/bf39" "$Run/bf383" "$Run/bf1528" --candidates "$Run/resource-candidates.jsonl" --out "$Run/resource-audit.json"
python -m training.p2rl_tail.readout_audit --runs "$Run/head39.json" "$Run/head383.json" "$Run/head1528.json" --candidates "$Run/comparator-candidates.jsonl" --out "$Run/readout-audit.json"
python -m training.p2rl_tail.token_value --out "$Run/token-value-final.json"
python -m training.p2rl_tail.repair_geometry --out "$Run/geometry-primary.json"
python -m training.p2rl_tail.repair_geometry --replication --out "$Run/geometry-fresh.json"
python -m training.p2rl_tail.component_probe --out "$Run/component.json"
```

The Windows wrapper sets a single-process Job Object commit ceiling, a hard working-set maximum, two-CPU affinity and a parent wall timeout before model import. On Linux use an operator-provided equivalent cgroup wrapper. Compare structural outcomes and numerical metrics separately from machine-dependent timings. The native execution here uses deterministic prefills and finite action sampling on a cached output head. Any subsequent external teacher rollout is restricted to locally available Inkling 2 Mini.

## Next independent registration

1. **Calibrate the answer interface.** Freeze new unordered numerical roots, a second verbalizer, balanced letter order and an intercept-only control. Fit the intercept on train roots only. Compare intercept only, frozen readout, supervised head and ordinary RL at matched candidate budgets. Log both option-conditioned and unrestricted probabilities. Require positive paired accuracy over both frozen and shuffled reward on newly held roots before extending RL. The existing confirmation roots have already been read.
2. **Test corpus value after an interface clears the gate.** Use the same immutable ancestor, a fixed number of replacement positions and paired optimizer seeds. Change only corpus composition. Estimate the slope at zero, one and two replacement doses using downstream held-root gain divided by positions replaced. Charge selection, verification and rejected trials. Cross the strongest recipe with a second width or lineage before attributing an effect to parameter count.
3. **Qualify causal selection.** On a recurrent model with identified physical parameter factors, choose the component using calibration roots only. Freeze donor, visit, dose and checkpoint. Compare ordinary gradient learning, entropy, random, shuffled, signed-Jacobian-matched and BPD-selected arms on fresh roots. Run protected readout replay after every candidate. Promote only when the paired improvement survives the strongest inexpensive control after verification cost.
4. **Locate step 1179 only from a preserved snapshot.** Require its referenced training manifest and independently hashed native export before adding a fourth checkpoint. The visible pruned checkpoint repository exposes the pointer only. Keep step 1528 labeled 400M.

Return per-root evidence, qualified training-only candidates, costs, uncertainty, failures and source hashes. Preserve the existing checkpoints and the experimental splits.
