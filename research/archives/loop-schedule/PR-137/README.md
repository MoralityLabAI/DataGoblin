# LSA-WR-01: work-problem-conditioned loop schedules

Historical research archive of [PR #137](https://github.com/MoralityLabAI/DataGoblin/pull/137), source `716d281bb759e54328143f01906ab9a50b47cb39`. Six exact source/doc files are preserved as inert research material. The manifest pins all 61 source changes; generated receipts, evaluation manifests, provider metadata, and imported context remain at the source commit rather than being recopied. Source branches are retained. No registrations, training data, runtime code, or workflows are enabled by this archive.

The historical report records 128 CPU fits across eight task families, two rounds, four factorial cells, and two paired seeds. Exact answers to 160 proposal probes did not translate into consistently stronger trained models. For example, joint OOD gain for Horn was +9.8 pp in round 1 and −2.7 pp in round 2; round-2 DAG-peak joint OOD gain was −0.4 pp despite positive individual contrasts. These two-seed comparisons are exploratory, not release gates or evidence for broad generalization.

The tables below reproduce the numerical summaries from the source report; the archive did not rerun the campaign.

## Round 1

| Family | Schedule `w` | `d` | `K` | `P` (err) | `tw` | Curriculum | Probes | Dev `AA`/`BB` | OOD `AA`/`BB` | Target OOD | OOD ΔArch | OOD ΔRec | OOD Joint |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `pointer` | `(L^2.H)^3` | `32` | `2` | `27,552` (`0`) | `1/4` | `mixed` | `10/10` | `0.293/0.250` | `0.223/0.160` | `0.156` | `+0.031` | `+0.039` | `+0.062` |
| `modular` | `(L.H)^4` | `32` | `2` | `27,552` (`0`) | `1/4` | `mixed` | `10/10` | `0.191/0.219` | `0.195/0.176` | `0.094` | `+0.016` | `+0.008` | `+0.020` |
| `xor` | `(L.H)^2` | `32` | `2` | `27,552` (`0`) | `1/4` | `mixed` | `10/10` | `0.230/0.219` | `0.223/0.203` | `0.062` | `-0.004` | `+0.043` | `+0.020` |
| `horn` | `(L.H)^3` | `64` | `2` | `87,840` (`0`) | `1/4` | `mixed` | `10/10` | `0.242/0.184` | `0.230/0.133` | `0.938` | `+0.020` | `+0.094` | `+0.098` |
| `dag_peak` | `(L^2.H)^2` | `64` | `2` | `87,840` (`0`) | `1/4` | `mixed` | `10/10` | `0.262/0.254` | `0.254/0.281` | `0.000` | `-0.020` | `-0.031` | `-0.027` |
| `retention` | `(L.H)^3` | `32` | `2` | `27,552` (`0`) | `1/4` | `mixed` | `10/10` | `0.262/0.273` | `0.246/0.254` | `0.312` | `+0.016` | `-0.039` | `-0.008` |
| `belief` | `(L.H)^3` | `32` | `2` | `27,552` (`0`) | `1/4` | `mixed` | `10/10` | `0.227/0.250` | `0.262/0.301` | `0.844` | `-0.004` | `-0.020` | `-0.039` |
| `revocation` | `(L.H)^3` | `32` | `2` | `27,552` (`0`) | `1/4` | `mixed` | `10/10` | `0.234/0.242` | `0.242/0.195` | `0.062` | `+0.004` | `+0.055` | `+0.047` |

## Round 2

| Family | Schedule `w` | `d` | `K` | `P` (err) | `tw` | Curriculum | Probes | Dev `AA`/`BB` | OOD `AA`/`BB` | Target OOD | OOD ΔArch | OOD ΔRec | OOD Joint |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `pointer` | `(L^2.H)^3` | `32` | `2` | `27,552` (`0`) | `1/4` | `mixed` | `10/10` | `0.238/0.262` | `0.195/0.195` | `0.094` | `+0.047` | `-0.012` | `+0.000` |
| `modular` | `(L.H)^4` | `32` | `2` | `27,552` (`0`) | `0` | `mixed` | `10/10` | `0.230/0.246` | `0.184/0.234` | `0.000` | `-0.016` | `-0.004` | `-0.051` |
| `xor` | `(L.H)^2` | `32` | `2` | `27,552` (`0`) | `1/4` | `mixed` | `10/10` | `0.238/0.277` | `0.289/0.285` | `0.062` | `-0.020` | `-0.023` | `+0.004` |
| `horn` | `(L.H)^3` | `64` | `2` | `87,840` (`0`) | `1/4` | `mixed` | `10/10` | `0.207/0.207` | `0.215/0.242` | `0.469` | `-0.039` | `-0.039` | `-0.027` |
| `dag_peak` | `(L.H)^3` | `64` | `2` | `87,840` (`0`) | `1/4` | `mixed` | `10/10` | `0.270/0.289` | `0.219/0.223` | `0.031` | `+0.035` | `+0.039` | `-0.004` |
| `retention` | `(L.H)^3` | `32` | `2` | `27,552` (`0`) | `0` | `mixed` | `10/10` | `0.230/0.199` | `0.195/0.180` | `0.188` | `+0.012` | `-0.008` | `+0.016` |
| `belief` | `(L.H)^3` | `32` | `2` | `27,552` (`0`) | `0` | `mixed` | `10/10` | `0.297/0.266` | `0.238/0.195` | `0.688` | `+0.035` | `+0.027` | `+0.043` |
| `revocation` | `(L.H)^3` | `32` | `2` | `27,552` (`0`) | `1/2` | `mixed` | `10/10` | `0.199/0.238` | `0.188/0.223` | `0.062` | `-0.023` | `-0.027` | `-0.035` |
