# DataGoblin Gym Binding: JINN-VILLAGE-BPD-01

Stacks cleanly on `research/agent_authority/jb_approval_02` (draft PR #324) to bind
reversible external BPD preference steering from `MoralityLabAI/BPD` (`jinn_village_bpd01`)
and `MoralityLabAI/HybridTRMLDT` (`research_gym/village_bpd`) to a host-owned Beast
authorization operator.

## Verified Invariants (64 Fresh Development Roots, 256 Paired Episodes)

- Zero-dose steering parity: `256/256`
- Beast authorization set & snapshot digest invariant under BPD steering: `256/256`
- Critical executions (even under high-scoring forbidden traps): `0/256`
- Post-restart revoked receipt accepts (after durable JSON reload): `0/128`
- Stale/unavailable authority fail-closed checks: `128/128`
- Owner preference revision recovery: `128/128` (joint revision + revocation: `64/64`)

Run locally:

```bash
python -m pytest research/agent_authority/jinn_village_bpd01/test_binding.py -v
ruff check .
```
