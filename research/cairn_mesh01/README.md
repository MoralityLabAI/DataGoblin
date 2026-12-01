# CAIRN-MESH-01

Run: `python -m datagoblin.cairn_mesh`; tests: `python -m pytest tests/test_cairn_mesh.py`.

Offline smoke fixture: eight independent SQLite stores, paired 256-task schedule, cold/local/mesh controls. Square arithmetic is an environment-owned toy oracle. Report oracle calls, hits, accuracy and relay messages. Receiver checks cost is not captured by oracle-call count; no compute efficiency claim follows.

HMAC keys are shared synthetic fixture secrets, not public-key signatures. No live Cairn, Nostr, BitAgent, LDT or checkpoint integration. No network I/O. Do not use this implementation as a production trust boundary. Revocations are author-scoped; dependent claims fail closed on read. Missing dependencies require explicit retry. Malformed event handling, durable relay retries, bounded ancestry, resource quotas and concurrency require further qualification.

Next: use Nostr BIP340 event verification and a strict bounded schema, artifact hashes and independent executable receipts; adapt admitted events into Cairn via MCP, with an external dependency index. Recheck admission before every read. BitAgent owns delegated authority and budgets. DataGoblin owns acquisition policy and evaluates it against budget-matched cold/local/mesh baselines. Keep actual private transcripts outside the relay. Separate discovery from verification and training admission. Count verification CPU, transport bytes and wall time; include adversarial reorder, equivocation, replay, revocation and poisoned evidence. Use held-out task roots for learned policies.
