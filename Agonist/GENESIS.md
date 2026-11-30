# GOBLIN GENESIS: operator campaign index

The ten experiment contracts are implemented as bounded pilots, an offline
trace analyzer and an offline review-only exporter. See the paired protocols
[01/03](GENESIS01.md), [02/07](GENESIS02_07.md),
[04/06](GENESIS04_06.md), [05/09](GENESIS05_09.md) and
[08/10](GENESIS08_10.md). No live model outcome is claimed.

## Default maximum workload

| Study | Independent adapter fits | Optimizer steps | Sampling calls |
|---|---:|---:|---:|
| GEN-01 | 3 | 6 | 144 |
| GEN-02 | 1 | 4 | 128 |
| GEN-03 | 1 | 2 | 112 |
| GEN-04 | 3 | 18 | 192 |
| GEN-05 | 4 | 8 | 160 |
| GEN-06 | 3 | 6 | 128 |
| GEN-07 | 1 | 4 | 192 |
| GEN-08 | 3 | 12 | 192 |
| Total | 19 | 60 | 1,248 |

Some runs terminate before training if eligibility or label diversity
is inadequate. These upper bounds count application sampling calls,
not network retries or provider overhead. The suite can create 22
sampler snapshots, with requested 24h TTL. Storage charges, rate limits,
and snapshot sampling eligibility must be checked with the provider.
GEN-09 and GEN-10 make no hosted calls. The pilots match row counts
where specified; rendered token counts are not generally matched.
No large-scale training budget is implied by these smoke experiments.

## Offline qualification

From the repository root in PowerShell:

```powershell
python -m pip install -e ".[dev,rlt-pilot]"
if ($LASTEXITCODE -ne 0) { throw "install failed" }
python -m pytest tests/test_genesis01.py tests/test_genesis02.py tests/test_genesis04_06.py tests/test_genesis05_09.py tests/test_genesis08_10.py
if ($LASTEXITCODE -ne 0) { throw "GENESIS tests failed" }
ruff check .
if ($LASTEXITCODE -ne 0) { throw "lint failed" }
python -m Agonist.genesis01 fixture
python -m Agonist.genesis02 fixture
python -m Agonist.genesis04 fixture
python -m Agonist.genesis05 fixture
python -m Agonist.genesis06 fixture
python -m Agonist.genesis08 fixture
python -m Agonist.genesis09 fixture
python -m Agonist.genesis10 --count 16 --out runs/genesis10-oracle
```

GEN-10 uses a fresh destination. Fixture results are synthetic.
The operator can run these checks without Tinker credentials.

## First live qualification

Install the compatible Tinker SDK and Cookbook, verify the exact
free-model ID, account terms, quotas, storage charges, tokenizer,
renderer, and sampler billing. Set TINKER_API_KEY privately in the
operator environment. Use a disposable separate run directory, and
inspect the provider account after this minimal memory pilot:

```powershell
python -m Agonist.genesis01 memory --train 4 --dev 4 --live --accept-storage-charges --out runs/genesis-preflight-memory
```

This preflight is additional to the workload above. Review actual
sampler compatibility, optimizer execution, clean terminations,
checkpoint TTL and ledger behavior before continuing. STOP and replay
must be qualified without blindly retrying unresolved requests.

## Operator-approved launch sequence

Only execute this block after the live qualification, review of the
bounded total workload, and explicit acceptance of storage costs.
Keep one worker per journal. The block runs sequentially, terminates
on any nonzero exit, and never changes the model ID or retries a
failed call. A campaign may return a documented insufficient-data
status without a nonzero exit; examine each result before drawing
conclusions. Use separate fresh run directories for new experiments.

```powershell
$campaigns = @(
    @("Agonist.genesis01", "reason", "genesis01-reason"),
    @("Agonist.genesis01", "memory", "genesis03-memory"),
    @("Agonist.genesis02", "research", "genesis02-taste"),
    @("Agonist.genesis02", "compute", "genesis07-compute"),
    @("Agonist.genesis04", "sleep", "genesis04-sleep"),
    @("Agonist.genesis05", "population", "genesis05-population"),
    @("Agonist.genesis06", "curriculum", "genesis06-curriculum"),
    @("Agonist.genesis08", "transfer", "genesis08-transfer")
)
foreach ($campaign in $campaigns) {
    $dir = "runs/" + $campaign[2]
    python -m $campaign[0] $campaign[1] --live --accept-storage-charges --out $dir
    if ($LASTEXITCODE -ne 0) { throw "GENESIS failed: $dir" }
    Get-Content "$dir/result.json" -TotalCount 5
}
```

If execution is interrupted, preserve all journals and reconcile any
unknown provider outcome before restart. Use identical arguments for
replay. Expired snapshots may require a new operator-authorized run.

## Post-run work

GEN-09 requires real, matched local recurrent-block activation captures
with compatible exported adapters; it cannot collect them from Tinker.
GEN-10 may reconstruct eligible GEN-01/06 train-root observations from
operator journals without including raw responses or evaluation roots.
All output remains training_ready=false until independent corpus
admission checks are complete. No unattended training, deployment,
population reproduction, or corpus mutation is enabled by this index.

## Paired result analysis

After a run completes, use the offline analysis module. It checks observation
pairing, averages repeated presentations within each latent root, and reports
fixed candidate-minus-control contrasts and deterministic root-bootstrap
intervals. Missing pairs are reported without an estimate. Intervals require
at least four roots and are descriptive, not confirmation or a measure of
training-seed variability. The report contains the source receipt SHA-256.

```powershell
python -m pytest tests/test_genesis_analysis.py
python -m Agonist.genesis_analysis --study 01 --result runs/genesis01-reason/result.json --out runs/genesis01-reason/analysis.json
```

Use the matching study ID (01..08) and corresponding result directory.
Keep raw journals, credentials and checkpoint paths on the operator host.
Do not promote a model based on a development interval.
