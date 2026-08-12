# Longitudinal evidence artifacts

Sorted JSONL and hash-bound manifests are authoritative. SQLite is a disposable lookup sidecar.

| Artifact | Purpose | Mutability |
|---|---|---|
| `data/evidence/SOURCE/RANGE.jsonl` | Evidence v2 document versions with valid and system time. | Immutable by content hash. |
| `data/evidence/*.manifest.json` | Ordered artifact hashes, registry hash, cutoff policy, and counts. | Immutable. |
| `artifacts/runs/RUN_ID/state.json` | Resume checkpoint and terminal-attempt ledger. | Atomic mutable state. |
| `artifacts/runs/RUN_ID/receipt-NNN-STATUS.json` | One terminal receipt per attempt. | Immutable. |
| `artifacts/cohorts/shadow-v1/` | Isolated market snapshots, target manifests, timing receipts, and optional model freeze. | Immutable polls plus atomic state. |
| `artifacts/demo/evidence-first.sqlite`, `artifacts/demo/evidence-second.sqlite` | Rebuildable bitemporal indexes produced by the demo. | Disposable. |
| `artifacts/demo/receipt.json` | Offline end-to-end proof and hashes. | Atomic final receipt. |
| `artifacts/migrations/` | Before and after hashes and non-destructive migration receipts. | Immutable. |

Evidence is eligible only when both `public_available_at <= valid_cutoff` and
`project_ingested_at <= system_cutoff`. A historical publication claim requires immutable
availability evidence; otherwise the document is conservatively forward-only from ingestion.
Raw evidence, target definitions, outcomes, and market snapshots remain separate artifact types.

To verify a receipt, inspect its manifest path, compare the stated SHA-256 with the file, rebuild
the SQLite sidecar from that manifest, and compare the resulting query hash. `corpus demo` performs
that rebuild twice and records whether the hashes match.
