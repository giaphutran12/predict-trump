# CLI reference

Package 0.2.0 adds grouped longitudinal-evidence commands beside the unchanged legacy command
surface. Use `--json` for one machine-readable terminal document. Logs and human diagnostics use
standard error. Global leaf flags are `--json`, `--config`, `--workspace`, `--no-color`, and
`--debug`; `--version` is available at the root.

| Command | Contract |
|---|---|
| `doctor` | Validate configuration and local runtime without network. |
| `sources list` | Show registry policy and collection state; never-run sources say `not_collected`. |
| `sources audit --source ID` | Show the complete frozen policy for one source. |
| `sources probe --source ID` | Make a separate, explicit network reachability probe. |
| `corpus demo` | Run the complete official-source fixture path offline. |
| `corpus collect` | Create a run or explicitly resume a compatible run. |
| `runs resume RUN_ID` | Continue from source-native completed IDs after compatibility checks. |
| `corpus normalize` | Normalize a source-native JSON fixture into Evidence v2 using explicit source, observation time, run ID, output, and manifest paths. |
| `corpus verify` | Verify artifact and manifest hashes. |
| `migrate check`, `migrate apply` | Inspect or non-destructively upcast a legacy GovInfo artifact. |
| `artifacts inspect` | Read schema and hash metadata without mutation. |
| `evaluation ablate` | Run matched no-retrieval versus cutoff-safe retrieval offline. |
| `cohort shadow init`, `cohort poll`, `cohort status` | Operate the one-shot shadow lifecycle; `poll --fixture` is offline, omitting it uses exhaustive live pagination. |
| `cohort freeze-model` | Record a complete freeze manifest without opening scoring. |
| `cohort record-outcomes` | Persist authoritative finalized outcome joins without scoring. |
| `cohort scored open`, `cohort score` | Fail with a policy block in this release. |

`collect-govinfo` still means speaker-labeled dialogue collection and retains its existing output.
It is not an alias for `corpus collect --source govinfo_cpd`.

Run `uv run predict-trump COMMAND --help` for arguments. Scheduling stays outside the program;
each cohort poll is one-shot and idempotent for its cohort and scheduled cutoff.
