# Errors and terminal receipts

Every new grouped command ends with a receipt containing `error_code`, `run_id`, `status`,
`receipt_path`, `retryable`, and `next_command`. Human errors name the problem, cause, fix, and
receipt path. Tracebacks are shown only with `--debug`.

| Exit | Meaning | Typical codes |
|---:|---|---|
| 0 | Complete success. | none |
| 2 | Invalid invocation or incompatible resume. | `INVALID_INVOCATION`, `RESUME_MISMATCH`, `RUN_NOT_FOUND` |
| 3 | Policy or admission block. | `SOURCE_BLOCKED`, `SCORED_COHORT_FORBIDDEN` |
| 4 | Partial, retryable, or concurrent work. | `PARTIAL_COLLECTION`, `CONCURRENT_WRITER`, `SOURCE_PROBE_FAILED` |
| 5 | Integrity, hash, or schema failure. | `HASH_MISMATCH`, `UNKNOWN_SCHEMA_VERSION` |
| 130 | Interrupted after the last committed checkpoint. | `INTERRUPTED` |

Resume is never inferred silently. Use the exact `next_command` from the receipt. A resumed run
must match source, requested range, source-registry hash, adapter version, destination, and
checkpoint schema. Conflicts are named and the original artifact is retained.
