# Longitudinal evidence quickstart

The Release 1 and 2 path is credential-free. It collects two official-source fixtures, writes
Evidence v2 JSONL, queries the corpus at valid-time and system-time cutoffs, rebuilds the disposable
SQLite index twice, and runs the matched sparse retrieval ablation. It does not call a model,
enroll a scored cohort, place an order, or build episodes or profiles.

```bash
uv sync
DEMO_DIR="$(mktemp -d)"
uv run predict-trump doctor --workspace "$DEMO_DIR" --json
uv run predict-trump sources list --workspace "$DEMO_DIR" --json
uv run predict-trump corpus demo --workspace "$DEMO_DIR" --json
```

The final command writes exactly one JSON receipt to standard output. Progress logs go to standard
error. A successful receipt has `status=complete`, `network_used=false`,
`index_rebuild_reproducible=true`, an evidence manifest hash, query hashes, and an ablation report
hash. Inspect it without changing it:

```bash
uv run predict-trump artifacts inspect "$DEMO_DIR/artifacts/demo/receipt.json" --json
uv run predict-trump corpus verify --manifest "$DEMO_DIR/artifacts/demo/evidence.manifest.json" --workspace "$DEMO_DIR" --json
```

Collection is explicit and resumable. Validate a run without network, locks, or writes first:

```bash
uv run predict-trump corpus collect --source govinfo_cpd --start 2025-01-20 --end 2025-01-31 --dry-run --json
```

See [errors](errors.md) for exit codes and [the v1 to v2 migration](migrations/v1-to-v2.md) before
using a legacy artifact.
