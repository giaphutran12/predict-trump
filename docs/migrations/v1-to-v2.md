# Migrating legacy GovInfo dialogue to Evidence v2

Package 0.2.0 introduces Evidence v2 without changing `collect-govinfo`. Legacy dialogue JSONL
remains readable through the 0.3.x line and stays an audit artifact. New promotion gates require a
native or migrated, hash-bound Evidence v2 manifest.

Inspect first:

```bash
uv run predict-trump migrate check --input data/utterance/govinfo-current-dialogue.jsonl --json
```

Apply the non-destructive upcast only after reviewing the receipt:

```bash
uv run predict-trump migrate apply --input data/utterance/govinfo-current-dialogue.jsonl --output data/evidence/govinfo-legacy-v2.jsonl --receipt artifacts/migrations/govinfo-v1-to-v2.json --json
```

The migration writes a new artifact, an Evidence v2 manifest beside it, and a receipt with before
and after hashes and estimated storage amplification. Verify the generated manifest with `corpus
verify`. It never edits or deletes the v1 file. Because a legacy row cannot prove its exact
historical first-public time, migrated text is forward-only from migration ingestion. Rollback is
simply selecting the retained v1 artifact. Unknown future schema versions fail closed.

Compatibility milestones are explicit: no alias warning in 0.2.x, warnings no earlier than 0.3.0,
and removal no earlier than 0.4.0. `collect-govinfo` has different semantics, so no removal is
planned.
