# CPU-LOOP-03 deployment runbook

The release serves the existing 1B Aleph direct-A model using native cyclic R=2/A=1,
24 logical visits, per-visit FP32 KV, CPU-only native Rust and Prepacked16 when
the host supports it. No model changes, training or external provider calls.

## Local startup (Windows PowerShell, from repo root)

    git fetch origin
    git switch research/aleph-threaded-cpu-engine-20261128
    git pull --ff-only
    python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    python -m pip install numpy safetensors tokenizers psutil pytest
    cargo build --release --manifest-path Agonist/cpu_runner/native_kernels/Cargo.toml
    python -m pytest Agonist/cpu_runner/test_cpu_runner.py Agonist/cpu_runner/test_native_shared_prefill.py Agonist/cpu_runner/test_serve.py -v

Use an isolated Python environment. Point to the locally available **native FP32**
100M export and its original tokenizer (replace paths below). The default pinned
hashes are from CPU_LOOP_02_REPORT.md. Use an operator-controlled cache directory.
A first launch reads and checks the full safetensors, then atomically publishes
the packed artifact. A later launch validates the cache and can omit --checkpoint.

    $Native = 'C:\models\aleph-100m\native\model.safetensors'
    $Tokenizer = 'C:\models\aleph-100m\tokenizer.json'
    $Cache = 'C:\models\aleph-100m\packed\100m-q4.alephp'
    python -m Agonist.cpu_runner.serve --checkpoint $Native --tokenizer $Tokenizer --packed-cache $Cache --dtype q4 --threads 10 --port 8080 --max-batch 16 --kv-mib 2048 --min-free-mib 2048

Use 8000 if 8080 is occupied. Never stop an unrelated service to free the port.
For another host, omit --threads for automatic selection. The packed artifact
is tied to CPU layout, source digest, and precision; use a separate path for
Q8/BF16 or another machine with a different packing layout.

The service deliberately binds only 127.0.0.1. Do not expose it to a public or
shared network; local clients can invoke it without authentication. It accepts
raw text or token IDs, not chat templates or tool calls. It returns non-streaming
completions, supports temperature/top-p/seed and greedy decoding, and bounds
prompt + generated tokens to 2048. Explicit prompt arrays enable native
microbatches of compatible lengths. Independent HTTP requests serialize through
one model and pool; they do not automatically coalesce. Greedy fused decoding
can compute past EOS, but the response truncates at EOS. Confirm EOS identities
against the checkpoint tokenizer and pass --eos-id when required.
The RAM guard is advisory plus a KV allocation cap, not a process-wide hard
limit; use the host watchdog/job object for a hard cap and reserve extra RAM
for prefill scratch and other processes. Use only trusted local packed files.

## Smoke test (second terminal)

    Invoke-RestMethod http://127.0.0.1:8080/health
    Invoke-RestMethod http://127.0.0.1:8080/v1/models
    $Body = @{prompt='A proof begins';max_tokens=16;temperature=0;stream=$false} | ConvertTo-Json
    Invoke-RestMethod http://127.0.0.1:8080/v1/completions -Method Post -ContentType application/json -Body $Body
    $Legacy = @{prompt='A proof begins';n_predict=16;temperature=0.2;stream=$false;cache_prompt=$false} | ConvertTo-Json
    Invoke-RestMethod http://127.0.0.1:8080/completion -Method Post -ContentType application/json -Body $Legacy

The legacy endpoint is compatible with Agonist/tinker_live.py LocalDG's
existing completion request. Configure the actual checkpoint ID from /health
and point the client to http://127.0.0.1:8080 or :8000. Existing Inky service
configuration is unaffected. Do not send paid/provider calls from the runner.

## Bounded deployment soak (second terminal)

After the smoke tests succeed, start a separate terminal:

    python -m Agonist.cpu_runner.soak --port 8080 --seconds 7200 --out runs/cpu-deploy/soak-100m.jsonl

For a short commissioning test, add `--max-requests 6`. The soak checks the
server checkpoint identity, precision, fixed 24-visit schedule, context and
batch admission caps. It cycles deterministic synthetic token-ID prompts
through single-row 128/512/1024/2048 context budgets and short explicit
batches of 8 and 16 where admitted. The receipt records request latency,
returned token counts, sampled server RSS, host RAM and swap, frequency
and thermal readings where the OS exposes them. It stops submitting on
resource-limit breaches or HTTP failures. An already admitted request may
finish after client timeout; the soak never kills the server or other jobs.
The receipt's throughput includes prefill, HTTP overhead and EOS handling.
Missing sensors are reported as null rather than evidence of thermal safety.

## Host qualification before release

1. Verify the build and all three test modules. The dedicated hosted workflow
   tests the native fixture and HTTP contract without private model weights.
   Repository-wide Ruff checks also must pass; CPU-LOOP-03 head had failures.
2. Record cold pack and verified cold reload, model digest, tokenizer digest,
   selected CPU/ISA/layout, and Q4 output on deterministic prompts. Compare
   cached and newly packed generations. Verify API errors for context overflow,
   invalid token IDs, unsupported streaming/chat options, and wrong cache hash.
3. Exercise single requests and explicit batches of 8 and 16 with matched prompt
   lengths. Run a two-hour bounded soak with 128/512/1024/2048 total context
   budgets, monitoring process peak RSS, available RAM, paging, CPU frequency,
   errors, elapsed time, actual emitted tokens and request latency. Save a
   receipt outside model storage. Stop if memory pressure, thermal limits,
   or repeated errors occur. Never treat the short decode benchmark as soak TPS.
4. Verify fallback on a real AVX2 host before claiming cross-host parity.
5. Fix Ruff failures without suppressing checks. Inspect current hosted CI.
   Only then mark PR #129 ready and merge. Keep the last qualified commit and
   packed cache for rollback. Stop service with Ctrl+C; it waits for admitted
   requests to finish. For unattended operation, use the operator's existing
   supervised process launcher; no autostart is installed by this commit.

For a later Aleph snapshot, verify its native tensor geometry and independent
source/tokenizer hashes, use --sha256 and --tokenizer-sha256 as appropriate,
and a new cache path. Keep prior snapshots and caches immutable.

This runbook prepares deployment; actual startup and soak need the user's
host and locally stored checkpoint. No host service or soak is claimed by
the repository patch.
