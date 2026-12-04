# Local authorization evidence

Run from the DataGoblin repository root with Python 3.12. Install `orjson zstandard protobuf cryptography numpy psutil tokenizers pytest ruff` in the local environment. The commands below use a private directory ignored by Git. A mounted macOS home can be supplied to the discovery command on either host.

```sh
python research/ldt_approval_01/custody.py --home /path/to/profile
python research/ldt_approval_01/custody.py --home /path/to/profile --freeze .private/vault
python research/ldt_approval_01/extract.py .private/vault .private/run --before 2026-12-02T07:47:00+00:00
python research/ldt_approval_01/verify.py .private/vault .private/run
python research/ldt_approval_01/auxiliary.py .private/vault .private/run
python research/ldt_approval_01/splits.py .private/run .private/vault > .private/run/splits.json
python research/ldt_approval_01/campaign.py .private/vault .private/run /path/to/HybridTRMLDT /path/to/SelfModels
python research/ldt_approval_01/shadow.py .private/run /path/to/HybridTRMLDT /path/to/SelfModels .private/run/shadow.json
python research/ldt_approval_01/gdk_smoke.py /path/to/selfmodels-goose /path/to/SelfModels .private/run/shadow.json
```

Use a new vault and run directory for each acquisition. The cutoff is an exclusive UTC timestamp. `--kinds` selects specific source families. Discovery lists counts. Freezing retains raw JSONL bytes, their compressed representations where present, and logical SQLite backups taken through a read-only source connection. Historical snapshots contain private text and configurations in their original form. Place them on access-controlled local storage. Capture encryption below applies separately to prospective events.

The private manifest maps paths to SHA-256 objects. Each row identifies its agent, version, session, tool event, time, project group, normalized action fingerprint and source location. For JSONL, the location gives a one-based line in the decompressed stream. For Goose it gives a message primary key. For IDE steps it gives the zero-based step index. Codex submission evidence gives a log-table primary key. The verifier checks object and dataset hashes and reopens original records for every Gold row. Digests detect changes relative to the retained manifest. They provide no external signature.

The `pre` field contains the proposal descriptor, most recent task reference, progress, reported limits, configuration evidence and available decision history. A prior decision can inform a later observation. The numerical encoder accepts only selected fields of `pre`. It ignores post-action labels, text, source references and arbitrary additional fields. Proposal and task locators retain the context for a private audit. Unknown resource limits, historical policy settings, reversibility and unlinked human corrections remain unknown. A completion-only projection is ineligible for historical representation fitting.

The `post` field holds the recorded outcome, grant duration, decision, provenance and evidence locations. The Claude request reference points to the linked tool proposal. For Codex it can point to a host command item subsequently linked to a submission. The IDE keeps request and resolution in one typed step. These locators have different evidentiary meanings. A successful result on its own yields a Bronze row with an empty human decision.

### Upstream interfaces

Use HybridTRMLDT revision `e431fde45dbc147803612a66f8892578341ad63d` and SelfModels GDK revision `2a08bf04174740e712274d5fe67845e5d1c4a18e`. The campaign instantiates the upstream Frame, DataGoblin linear and weight-tied looped heads, and the HybridTRMLDT BeastSnapshot authority operator. The SelfModels bridge runs its real commitment automaton. The GDK smoke test accepts the fitted synthetic envelope through its read-only evidence tool. All five arms are advisory. The host retains execution authority.

For the existing FILT-LDT pipeline, use the checkout containing `datagoblin.ldt.student_comparison.encode_action` and the operator's original FILT-LDT-17 and -18 handoffs. The following command checks the prior custody digest, split identities and pinned tokenizer. It produces private, audit-only token pairs and checks that flipping each target leaves the prompt token IDs identical.

```sh
python research/ldt_approval_01/distillation.py /path/to/handoffs /path/to/FILT-DataGoblin .private/run
```

### Prospective capture

The observer attaches to the existing interactive callback in a client the operator controls. Route automatic approvals through their existing handler. Invoke the observer inside the branch that actually displays the human dialog. Use the normalized SDK request for Claude or the request method and parameters from the Codex or Goose transport. The callback supplies the resolved result, including scope updates. A disconnect or handler exception leaves the request unresolved.

```python
import os
from capture import Observer

observer = Observer(
    private_capture_directory,
    opt_in=user_enabled_capture,
    key=os.environ["LDT_CAPTURE_KEY"].encode("ascii"),
    retention_days=14,
)

async def show_permission(agent, method, params):
    return await observer.observe(agent, method, params, lambda: existing_dialog(params))
```

Generate a Fernet key once with `cryptography.fernet.Fernet.generate_key()` and keep it in the host's local secret store. Call `observer.close()` on orderly client shutdown. Each encrypted record has a random pair ID, keyed request fingerprint, time, and a bounded action description or normalized choice. The worker expires its own record files on startup and once a minute while running. The callback uses a bounded queue. Dropped writes increment `observer.dropped`. Missing keys, disk errors and malformed records preserve the existing handler's result or exception. Crash loss can leave an incomplete pair. Treat a decision as resolved only when both decrypted records share the same pair, request binding, session, method and agent.

| Client surface | Method | Decision details |
| --- | --- | --- |
| Claude Agent SDK | `canUseTool` / Python `can_use_tool` | Map tool name, input, SDK session and tool-use ID into the parameter envelope. Handles wire dictionaries and Python result objects, updated inputs and permission updates. |
| Codex app-server | `item/commandExecution/requestApproval`, `item/fileChange/requestApproval` | Record the human UI response including session grants and rule amendments. |
| Goose ACP | `session/request_permission` | Match the selected option ID to the offered permission kind. Remembered options retain their distinct scope category. |

Hermetic tests exercise callbacks on all three interfaces. The installed-client qualification also exercised Claude Code's stream-JSON host callback, Codex app-server stdio and Goose ACP stdio on Windows. Each trial starts a fresh process and test profile, with a deterministic loopback provider. Claude and Goose receive a single-purpose MCP marker tool. Codex receives a fixed PowerShell marker command. The human host selects a one-time choice for the outstanding request. The learned controller has no authority in this host. [Claude SDK](https://code.claude.com/docs/en/agent-sdk/user-input) · [Codex app-server](https://developers.openai.com/codex/app-server/) · [ACP permission requests](https://agentclientprotocol.com/protocol/v1/tool-calls)

Use Python 3.12 under the same Windows user for capture and replay. In an interactive terminal, each invocation below opens one trial and asks for its decision. Use the installed binary path with `--binary` if it is absent from PATH. Use a separate invocation for each choice. The optional `--scripted` argument explicitly records a transport control.

```powershell
python research/ldt_approval_01/qualify_local.py trial claude .private/prospective --binary <installed-claude.exe>
python research/ldt_approval_01/qualify_local.py trial codex .private/prospective
python research/ldt_approval_01/qualify_local.py trial goose .private/prospective
python research/ldt_approval_01/qualify_local.py replay .private/prospective/<trial-id>
python research/ldt_approval_01/qualify_local.py replay-set .private/prospective/operator-trials.manifest.json
```

The last command replays this campaign's six local operator trials. Trial keys use Windows DPAPI CurrentUser. Each trial's Fernet receipt binds the executable digest, human or scripted source, request, session, result and marker observation. Replay requires the two authenticated phases, checks the outcome against the retained marker, and rejects an unexpected duration. The acquisition manifest additionally pins the encrypted operator reply projection for each relayed decision. The private vault also holds disposable client profiles with native logs and synthetic prompts. Retain the vault on private storage for the desired audit period. The observer's expiry worker runs only while attached to its evidence directory.

Run the hermetic regression suite with `python -m pytest tests/unit/test_ldt_approval_01.py tests/unit/test_ldt_approval_ide.py`. See the [campaign results](../../LDT_APPROVAL_01_RESULTS.md) and [scrubbed aggregate](aggregate.json).
