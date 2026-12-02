# FILT-LDT-17 operator run prompt

Run this gym from the DataGoblin checkout with the FILT-LDT-17 adapter. Preserve the FILT-LDT-16 reference results on draft PR #263. Use one CPU worker locally, a 12,288-token GDK context and only the exact free Tinker model. Keep the key, frozen manifest, confirmation files, live transcripts, candidates and their fingerprints outside Git. The model proposes actions. The local LDT service owns the oracle, proof rejection, repair verification and audit.

## Freeze custody

Choose fresh private destinations. Put the working inventory under the checkout's ignored `runs/` directory so the registered audit recipe can open it. Place confirmation in a distinct operator-controlled parent, outside the checkout and capture worker's data directory. Set the destination ACLs before generation. On Windows the parent must already restrict access to the custodian and SYSTEM; POSIX destinations should be owner-only. Set `PYTHONPATH` to the checkout's `src` and checkout root when running from source.

    python -m datagoblin.ldt.hosted_custody --directory <fresh-private-inventory> --confirmation <fresh-sealed-directory>

The generator draws each finite machine from independent private entropy. It retains reachable, minimal 3–5-state binary-output machines over two or four symbols. It hashes the seed into a lineage identifier, eliminates canonical-language and lineage duplicates globally and freezes all config bytes. The v1 auditor reserves `test` for the 32 confirmation roots. The train/dev counts are 64/32. The manifest contains config digests for every split and relative config paths only for train. The first eight training entries form the ordered capture panel. Re-running generation requires new destinations. An interrupted generation without a validated final manifest is incomplete.

Pin the complete manifest SHA-256 in an independent operator record. Read-only mode and create-once output complement this digest. The capture validator checks the digest, full split counts, grouping, all train config bytes and the frozen panel, without mounting confirmation. Keep the original inventory marked `pending_operator_approval` throughout. Capture consent belongs in a separate record. [Custody schema](../schemas/filt_ldt_17_custody.schema.json)

## Qualify the transport

Build the GDK at this revision with `cargo build --release --locked --jobs 1` in `gdk/`. Run the following from the checkout root. The offline fixture runs a scripted model through the actual GDK, loopback adapter and local verifier. It checks one clean proof, one corrected proof and the FILT-LDT-16 export digests.

    python -m pytest tests/unit/test_ldt_hosted.py
    python gdk/ldt_hosted_smoke.py <data-goblin-binary>

Add `--cap` to the scripted smoke command to exercise the live worker's shared 1 GiB RAM reservation before hosted capture.

Supply `TINKER_API_KEY` to the adapter process through the operator's credential store. Keep it out of shell arguments and command history. Run the fixed public probe. It makes two native chat requests, checks the returned tool-call ID and arguments, sends the public tool result and checks the final response.

    python -m datagoblin.ldt.hosted_adapter

The adapter binds an ephemeral IPv4 loopback port, authenticates the GDK with a per-run token and forwards only non-streaming chat completions to Tinker's fixed HTTPS origin. It pins `thinkingmachines/Inkling-2-Mini:peft:65536:free` and caps each request at 768 output tokens. A provider error or rate limit is a result. The GDK child receives only the loopback token. Its local tool protocol, ledger approval, isolated LDT skill and proof checker remain authoritative. [Tinker free tier](https://tinker-docs.thinkingmachines.ai/changelog/) · [Provider API](https://tinker-docs.thinkingmachines.ai/inference/openai/overview/)

## Request capture approval

Present the complete manifest digest, eight ordered train IDs, provider, model, 12,288-token context, maximum 32 requests per root and scope of outbound data. Tinker receives model-facing instructions, tool definitions, prior model actions and local public observations. The config files, private teacher tables and confirmation data stay local. Explain that roots 1 and 2 receive a prospective recovery challenge. Their model must submit a provisional cover and respond to the actual verifier. Record explicit operator approval for these eight investigations before invoking capture. Public-prompt permission or training eligibility from a different manifest supplies no capture consent.

    python -m datagoblin.ldt.hosted_capture capture --custody <custody.json> --approve-hosted <approved-sha256> --binary <data-goblin-binary>

The live runner requires the GDK resource manager and a 1 GiB CPU RAM reservation per root. Each root gets its own fresh state directory, snapshotted train config, query/symbol/tool limits of 128/4096/96 and a private native GDK receipt. The first two roots receive the same recovery instruction irrespective of model performance. Count the actual replies and terminal outcomes. Preserve rejections, timeouts, abstentions and open sessions. A claimed slot is never automatically sent twice. If interrupted, inspect the private attempt files before continuing unused slots. Keep an incomplete capture incomplete when a receipt is missing.

## Audit and curate

Use a fresh private output directory under the checkout. Keep the same operator-supplied digest and the original eight GDK receipts. The command dispatches the registered `ldt_acquisition_transfer_audit` recipe through the GDK resource wrapper. It checks the three selector arms, ordered traces, five export digests, all proof decisions and an exercised acquisition path. Report actual recovery counts, including zero. Preserve any failed or inconclusive audit and stop before curation.

    python -m datagoblin.ldt.hosted_capture audit-curate --custody <custody.json> --manifest-sha256 <approved-sha256> --out <fresh-private-output>

On a pass, compare the standalone export to all five qualified artifact digests before curating train rows at four presentations per root. Retain trajectories, repair actions and proposal-conditioned acquisition rows as separate evidence classes. Keep every candidate pending independent training approval. Record counts, resource receipts, failures and the first unresolved gate. Any redistribution of raw material or student training requires separate authorization.

## First hosted capture

The worker verified seven of eight investigations and recorded one abstention. Independent replay accepted five trajectories, rejected two receipts containing failed calls and excluded the abstention. One recovery challenge reached verification after a rejected proof, but its receipt contained failed calls. Zero repair rows qualified.

The three selectors reproduced the same ordered trace, manifest and five export digests. Lazy had the fewest effect reads and the longest wall time in the single replay. Curation admitted five verified trajectories and 15 proposal-conditioned acquisition actions from five train roots. Independent training approval remains pending. [Aggregate receipt and per-arm timings](receipts/filt_ldt_17_hosted_capture_aggregate.json)
