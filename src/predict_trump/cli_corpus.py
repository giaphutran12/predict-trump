from __future__ import annotations

import argparse
import logging
import os
import time
from datetime import date
from pathlib import Path
from typing import Any

from .atomic_io import (
    atomic_write_json,
    atomic_write_jsonl,
    read_jsonl,
    single_writer_lock,
)
from .cli_common import (
    add_leaf_common_flags,
    fixture_path,
    load_json_array,
    load_json_object,
    registry_path,
    workspace,
)
from .context_ablation import SparseModelConstitution, run_matched_sparse_ablation
from .contracts import OperatorError, canonical_sha256, sha256_bytes, terminal_receipt
from .evidence import EvidenceDocument, write_evidence_artifact
from .evidence_index import as_of, rebuild_index
from .migrations import inspect_artifact, migration_apply, migration_check
from .official_sources import (
    collect_live_source_rows,
    fixture_rows_to_evidence,
    load_fixture_rows,
)
from .runs import RunSpec, RunStore, run_spec_from_state
from .source_registry import SourceRegistry
from .temporal_retrieval import RetrievalDocument

logger = logging.getLogger(__name__)
ADAPTER_VERSION = "official-evidence-adapter-v1"
SUPPORTED_SOURCES = {"govinfo_cpd", "federal_register_presidential_documents"}


def doctor(args: argparse.Namespace) -> dict[str, Any]:
    registry = SourceRegistry.load(registry_path(args))
    checks = {
        "registry": "pass",
        "registry_sources": len(registry.sources),
        "workspace_writable": True,
        "network_required": False,
        "credentials_required": False,
        "paid_inference_enabled": False,
        "scored_cohort_enabled": False,
        "automated_trading_enabled": False,
    }
    return terminal_receipt(
        run_id=None,
        status="complete",
        receipt_path=registry.path,
        next_command="predict-trump corpus demo",
        details={"checks": checks, "registry_hash": registry.registry_hash},
    )


def _collection_paths(
    root: Path, source_id: str, start_date: str, end_date: str
) -> tuple[Path, Path]:
    stem = f"{start_date}_{end_date}"
    directory = root / "data" / "evidence" / source_id
    return directory / f"{stem}.jsonl", directory / f"{stem}.manifest.json"


def _validate_collection_request(start_date: str, end_date: str, destination: Path) -> None:
    try:
        start = date.fromisoformat(start_date)
        end = date.fromisoformat(end_date)
    except ValueError as error:
        raise ValueError("collection start and end must use YYYY-MM-DD") from error
    if start > end:
        raise ValueError("collection start cannot be later than end")
    parent = destination.parent
    existing_parent = next((path for path in (parent, *parent.parents) if path.exists()), None)
    if existing_parent is None or not existing_parent.is_dir():
        raise ValueError(f"collection destination has no valid parent: {destination}")
    if not os.access(existing_parent, os.W_OK):
        raise ValueError(f"collection destination is not writable: {destination}")


def _source_native_id(source_id: str, row: dict[str, Any]) -> str:
    field = "packageId" if source_id == "govinfo_cpd" else "document_number"
    value = str(row.get(field) or "").strip()
    if not value:
        raise ValueError(f"{source_id} row is missing {field}")
    return value


def _run_collection(
    *,
    store: RunStore,
    state: dict[str, Any],
    registry: SourceRegistry,
    fixture: Path | None,
    interrupt_after: int | None,
) -> dict[str, Any]:
    run_id = str(state["run_id"])
    spec = run_spec_from_state(state)
    run_path = store.path(run_id)
    partial_path = run_path / "partial-evidence.jsonl"
    completed_ids = set(state.get("checkpoint", {}).get("completed_ids") or [])
    documents = (
        [EvidenceDocument.from_dict(row) for row in read_jsonl(partial_path)]
        if partial_path.exists()
        else []
    )
    completed_ids.update(
        item.logical_document_id for item in documents if item.source_id == spec.source_id
    )
    try:
        if fixture:
            rows = load_fixture_rows(str(fixture))
            discovery_receipt = {"fixture": str(fixture), "input_count": len(rows)}
        else:
            rows, discovery_receipt = collect_live_source_rows(
                spec.source_id, spec.requested_start, spec.requested_end
            )
    except OperatorError:
        raise
    except Exception as error:
        receipt = store.finish(
            run_id,
            status="partial",
            error_code="PARTIAL_COLLECTION",
            details={
                "source_id": spec.source_id,
                "normalized_rows": len(documents),
                "failure_count": 1,
                "reason_code": type(error).__name__,
                "checkpoint_path": str(partial_path),
                "final_artifact_committed": False,
            },
        )
        logger.error(
            "source_discovery_failed run_id=%s source_id=%s reason_code=%s receipt_path=%s",
            run_id,
            spec.source_id,
            type(error).__name__,
            receipt["receipt_path"],
        )
        raise OperatorError(
            error_code="PARTIAL_COLLECTION",
            problem=f"live discovery failed for {spec.source_id}",
            cause=type(error).__name__,
            fix=f"inspect the receipt and resume run {run_id}",
            exit_code=4,
            status="partial",
            retryable=True,
            receipt_path=Path(str(receipt["receipt_path"])),
            run_id=run_id,
            next_command=f"predict-trump runs resume {run_id}",
        ) from error
    processed_this_attempt = 0
    failures: list[dict[str, str]] = [
        {"failure_id": str(failure_id), "reason_code": "SOURCE_FETCH_FAILED"}
        for failure_id in discovery_receipt.get("failure_ids", [])
    ]
    lock_path = Path(spec.destination).parent / ".writer.lock"
    try:
        with single_writer_lock(lock_path, run_id):
            checkpointed_count = len(documents)
            last_native_id: str | None = None

            def flush_checkpoint() -> None:
                nonlocal checkpointed_count
                if len(documents) == checkpointed_count or last_native_id is None:
                    return
                atomic_write_jsonl(partial_path, (item.to_dict() for item in documents))
                store.checkpoint(
                    run_id,
                    cursor=last_native_id,
                    completed_ids=sorted(completed_ids),
                    batch_count=len(completed_ids),
                )
                checkpointed_count = len(documents)
                logger.info(
                    "batch_completed run_id=%s source_id=%s batch_count=%d last_native_id=%s",
                    run_id,
                    spec.source_id,
                    len(completed_ids),
                    last_native_id,
                )

            try:
                for row in rows:
                    try:
                        native_id = _source_native_id(spec.source_id, row)
                    except ValueError:
                        failures.append(
                            {"row_hash": canonical_sha256(row), "reason_code": "SCHEMA_DRIFT"}
                        )
                        logger.error(
                            "source_row_rejected run_id=%s source_id=%s row_hash=%s reason_code=SCHEMA_DRIFT",
                            run_id,
                            spec.source_id,
                            canonical_sha256(row),
                        )
                        continue
                    if native_id in completed_ids:
                        continue
                    try:
                        normalized = fixture_rows_to_evidence(
                            spec.source_id,
                            [row],
                            observed_at=str(state["created_at"]),
                        )[0]
                    except (TypeError, ValueError) as error:
                        failures.append(
                            {"row_hash": canonical_sha256(row), "reason_code": type(error).__name__}
                        )
                        logger.error(
                            "source_row_rejected run_id=%s source_id=%s row_hash=%s reason_code=%s",
                            run_id,
                            spec.source_id,
                            canonical_sha256(row),
                            type(error).__name__,
                        )
                        continue
                    documents.append(normalized)
                    completed_ids.add(native_id)
                    last_native_id = native_id
                    processed_this_attempt += 1
                    should_interrupt = (
                        interrupt_after is not None and processed_this_attempt >= interrupt_after
                    )
                    if processed_this_attempt % 100 == 0 or should_interrupt:
                        flush_checkpoint()
                    if should_interrupt:
                        receipt = store.finish(
                            run_id,
                            status="interrupted",
                            error_code="INTERRUPTED",
                            details={
                                "normalized_rows": len(documents),
                                "failure_count": len(failures),
                                "checkpoint_path": str(partial_path),
                            },
                        )
                        raise OperatorError(
                            error_code="INTERRUPTED",
                            problem=f"run {run_id} was interrupted after a committed checkpoint",
                            cause="the fixture interruption canary fired",
                            fix=f"run predict-trump runs resume {run_id}",
                            exit_code=130,
                            status="interrupted",
                            retryable=True,
                            receipt_path=Path(str(receipt["receipt_path"])),
                            run_id=run_id,
                            next_command=f"predict-trump runs resume {run_id}",
                        )
            except KeyboardInterrupt:
                flush_checkpoint()
                raise
            flush_checkpoint()
            if not failures:
                artifact_path = Path(spec.destination)
                manifest_path = artifact_path.with_suffix(".manifest.json")
                manifest = write_evidence_artifact(
                    documents=documents,
                    artifact_path=artifact_path,
                    manifest_path=manifest_path,
                    registry=registry,
                    run_id=run_id,
                )
    except KeyboardInterrupt as error:
        receipt = store.finish(
            run_id,
            status="interrupted",
            error_code="INTERRUPTED",
            details={
                "normalized_rows": len(documents),
                "failure_count": len(failures),
                "checkpoint_path": str(partial_path),
            },
        )
        raise OperatorError(
            error_code="INTERRUPTED",
            problem=f"run {run_id} was interrupted after its last committed checkpoint",
            cause="the operator sent an interrupt signal",
            fix=f"run predict-trump runs resume {run_id}",
            exit_code=130,
            status="interrupted",
            retryable=True,
            receipt_path=Path(str(receipt["receipt_path"])),
            run_id=run_id,
            next_command=f"predict-trump runs resume {run_id}",
        ) from error
    if failures:
        details = {
            "source_id": spec.source_id,
            "normalized_rows": len(documents),
            "failure_count": len(failures),
            "failure_reasons": failures,
            "checkpoint_path": str(partial_path),
            "final_artifact_committed": False,
            "discovery": discovery_receipt,
        }
        receipt = store.finish(
            run_id,
            status="partial",
            error_code="PARTIAL_COLLECTION",
            details=details,
        )
        raise OperatorError(
            error_code="PARTIAL_COLLECTION",
            problem=f"run {run_id} completed with rejected rows",
            cause=f"{len(failures)} rows failed fetch, schema, or timestamp validation",
            fix=f"inspect the receipt and resume run {run_id} after correcting the source",
            exit_code=4,
            status="partial",
            retryable=True,
            receipt_path=Path(str(receipt["receipt_path"])),
            run_id=run_id,
            next_command=f"predict-trump runs resume {run_id}",
        )
    details = {
        "source_id": spec.source_id,
        "normalized_rows": len(documents),
        "failure_count": len(failures),
        "failure_reasons": failures,
        "timestamp_completeness": 1.0 if documents else None,
        "artifact_path": str(artifact_path),
        "artifact_sha256": manifest["artifact_sha256"],
        "manifest_path": str(manifest_path),
        "manifest_hash": manifest["manifest_hash"],
        "discovery": discovery_receipt,
    }
    return store.finish(run_id, status="complete", error_code=None, details=details)


def collect_corpus(args: argparse.Namespace) -> dict[str, Any]:
    root = workspace(args)
    registry = SourceRegistry.load(registry_path(args))
    if args.source not in SUPPORTED_SOURCES:
        raise OperatorError(
            error_code="SOURCE_BLOCKED",
            problem=f"Release 2 has no evidence adapter for {args.source}",
            cause="the bounded vertical slice includes GovInfo CPD and Federal Register only",
            fix="choose one of the two admitted Release 2 sources",
            exit_code=3,
        )
    registry.require(args.source).require_role("trainable_context", includes_text=True)
    artifact_path, _ = _collection_paths(root, args.source, args.start, args.end)
    if args.output:
        artifact_path = args.output.resolve()
    _validate_collection_request(args.start, args.end, artifact_path)
    spec = RunSpec(
        source_id=args.source,
        requested_start=args.start,
        requested_end=args.end,
        registry_hash=registry.registry_hash,
        adapter_version=ADAPTER_VERSION,
        destination=str(artifact_path),
        input_snapshot_sha256=(sha256_bytes(args.fixture.read_bytes()) if args.fixture else None),
    )
    store = RunStore(root)
    if args.resume_latest:
        args.resume = store.compatible_latest(spec)
    if args.resume:
        state = store.resume(args.resume, spec)
    else:
        state = store.create(spec, run_id=args.run_id, dry_run=args.dry_run)
    if args.dry_run:
        return terminal_receipt(
            run_id=state["run_id"],
            status="validated",
            receipt_path=None,
            next_command=(
                f"predict-trump corpus collect --source {args.source} --start {args.start} "
                f"--end {args.end}"
            ),
            details={
                "dry_run": True,
                "network_used": False,
                "lock_acquired": False,
                "artifact_mutated": False,
                "spec_hash": spec.spec_hash,
                "registry_hash": registry.registry_hash,
            },
        )
    return _run_collection(
        store=store,
        state=state,
        registry=registry,
        fixture=args.fixture,
        interrupt_after=args.fixture_interrupt_after,
    )


def resume_run(args: argparse.Namespace) -> dict[str, Any]:
    root = workspace(args)
    store = RunStore(root)
    state = store.read(args.run_id)
    spec = run_spec_from_state(state)
    if args.fixture:
        current_fixture_hash = sha256_bytes(args.fixture.read_bytes())
        if spec.input_snapshot_sha256 and current_fixture_hash != spec.input_snapshot_sha256:
            raise OperatorError(
                error_code="RESUME_MISMATCH",
                problem=f"run {args.run_id} input snapshot changed",
                cause="the fixture SHA-256 differs from the immutable run identity",
                fix="start a new run ID for corrected input so earlier evidence remains attributable",
                exit_code=2,
                retryable=False,
                run_id=args.run_id,
                receipt_path=store.path(args.run_id) / "spec.json",
            )
    namespace = argparse.Namespace(
        source=spec.source_id,
        start=spec.requested_start,
        end=spec.requested_end,
        output=Path(spec.destination),
        run_id=None,
        resume=args.run_id,
        resume_latest=False,
        dry_run=False,
        fixture=args.fixture,
        fixture_interrupt_after=None,
        workspace=root,
        config=getattr(args, "config", None),
    )
    return collect_corpus(namespace)


def inspect_run(args: argparse.Namespace) -> dict[str, Any]:
    store = RunStore(workspace(args))
    state = store.read(args.run_id)
    return terminal_receipt(
        run_id=args.run_id,
        status=str(state["status"]),
        receipt_path=store.path(args.run_id) / "state.json",
        next_command=(
            f"predict-trump runs resume {args.run_id}"
            if state["status"] in {"partial", "interrupted", "running"}
            else None
        ),
        details={"run": state},
    )


def normalize_fixture(args: argparse.Namespace) -> dict[str, Any]:
    registry = SourceRegistry.load(registry_path(args))
    rows = load_json_array(args.input)
    documents = fixture_rows_to_evidence(args.source, rows, observed_at=args.observed_at)
    manifest = write_evidence_artifact(
        documents=documents,
        artifact_path=args.output,
        manifest_path=args.manifest_output,
        registry=registry,
        run_id=args.run_id,
    )
    return terminal_receipt(
        run_id=args.run_id,
        status="complete",
        receipt_path=args.manifest_output,
        next_command=f"predict-trump corpus verify --manifest {args.manifest_output}",
        details={key: value for key, value in manifest.items() if key != "run_id"},
    )


def verify_corpus(args: argparse.Namespace) -> dict[str, Any]:
    root = workspace(args)
    first_index = root / "artifacts" / "indexes" / "verify-first.sqlite"
    second_index = root / "artifacts" / "indexes" / "verify-second.sqlite"
    first_index.unlink(missing_ok=True)
    second_index.unlink(missing_ok=True)
    first = rebuild_index(manifest_path=args.manifest, index_path=first_index)
    second = rebuild_index(manifest_path=args.manifest, index_path=second_index)
    reproducible = first["all_rows_query_hash"] == second["all_rows_query_hash"]
    if not reproducible:
        raise OperatorError(
            error_code="HASH_MISMATCH",
            problem="SQLite sidecar rebuild is not reproducible",
            cause="two builds produced different all-row query hashes",
            fix="inspect deterministic ordering and SQLite serialization",
            exit_code=5,
            receipt_path=args.manifest,
        )
    return terminal_receipt(
        run_id=None,
        status="complete",
        receipt_path=args.manifest,
        next_command="predict-trump evaluation ablate --manifest <manifest>",
        details={"first_build": first, "second_build": second, "reproducible": True},
    )


def corpus_demo(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    root = workspace(args)
    registry = SourceRegistry.load(registry_path(args))
    observed_at = "2026-08-12T12:00:00Z"
    documents = []
    for source_id, filename in (
        ("govinfo_cpd", "govinfo-cpd.json"),
        ("federal_register_presidential_documents", "federal-register.json"),
    ):
        documents.extend(
            fixture_rows_to_evidence(
                source_id,
                load_json_array(fixture_path(filename)),
                observed_at=observed_at,
            )
        )
    run_id = f"demo-{canonical_sha256([item.document_version_id for item in documents])[:16]}"
    demo_root = root / "artifacts" / "demo"
    artifact_path = demo_root / "evidence.jsonl"
    manifest_path = demo_root / "evidence.manifest.json"
    manifest = write_evidence_artifact(
        documents=documents,
        artifact_path=artifact_path,
        manifest_path=manifest_path,
        registry=registry,
        run_id=run_id,
    )
    first_index = demo_root / "evidence-first.sqlite"
    second_index = demo_root / "evidence-second.sqlite"
    first_index.unlink(missing_ok=True)
    second_index.unlink(missing_ok=True)
    first = rebuild_index(manifest_path=manifest_path, index_path=first_index)
    second = rebuild_index(manifest_path=manifest_path, index_path=second_index)
    cutoff_rows = as_of(
        index_path=first_index,
        valid_time="2026-01-09T00:00:00Z",
        system_time=observed_at,
        corpus_manifest_hash=str(manifest["manifest_hash"]),
    )
    ablation_fixture = load_json_object(fixture_path("ablation.json"))
    for target in ablation_fixture["targets"]:
        target["system_cutoff"] = observed_at
    retrieval_documents = [
        RetrievalDocument(
            document_id=item.document_version_id,
            source=item.source_id,
            source_url=item.source_url,
            published_at=str(item.published_at),
            text=item.text,
            display_text=item.text,
            document_type=item.document_type,
            event_time=item.event_time,
            content_sha256=item.content_sha256,
            public_available_at=item.public_available_at,
            project_ingested_at=item.project_ingested_at,
            valid_from=item.valid_from,
            valid_to=item.valid_to,
            system_seen_from=item.system_seen_from,
            system_seen_to=item.system_seen_to,
        )
        for item in documents
    ]
    ablation = run_matched_sparse_ablation(
        targets=ablation_fixture["targets"],
        outcomes=ablation_fixture["outcomes"],
        evidence_documents=retrieval_documents,
        constitution=SparseModelConstitution(bootstrap_samples=500),
    )
    receipt_path = demo_root / "receipt.json"
    details = {
        "demo_schema_version": "offline-corpus-demo-v1",
        "network_used": False,
        "credentials_used": False,
        "paid_inference": False,
        "sources": ["govinfo_cpd", "federal_register_presidential_documents"],
        "normalized_rows": len(documents),
        "cutoff_eligible_rows": len(cutoff_rows),
        "artifact_sha256": manifest["artifact_sha256"],
        "manifest_hash": manifest["manifest_hash"],
        "index_rebuild_hash": first["all_rows_query_hash"],
        "index_rebuild_reproducible": (
            first["all_rows_query_hash"] == second["all_rows_query_hash"]
        ),
        "ablation_report_hash": ablation["report_hash"],
        "ablation_targets": ablation["targets"],
        "spend_gate_open": False,
    }
    details["receipt_content_hash"] = canonical_sha256(details)
    atomic_write_json(receipt_path, details)
    elapsed = time.monotonic() - started
    logger.info(
        "corpus_demo_completed run_id=%s rows=%d manifest_hash=%s receipt_path=%s",
        run_id,
        len(documents),
        manifest["manifest_hash"],
        receipt_path,
    )
    return terminal_receipt(
        run_id=run_id,
        status="complete",
        receipt_path=receipt_path,
        next_command=f"predict-trump corpus verify --manifest {manifest_path}",
        details={**details, "elapsed_seconds": round(elapsed, 6)},
    )


def migrate_check_handler(args: argparse.Namespace) -> dict[str, Any]:
    result = migration_check(args.input)
    return terminal_receipt(
        run_id=None,
        status="complete",
        receipt_path=args.input,
        next_command=(
            f"predict-trump migrate apply --input {args.input} --output <new-path>"
            if result["migration_required"]
            else None
        ),
        details=result,
    )


def migrate_apply_handler(args: argparse.Namespace) -> dict[str, Any]:
    result = migration_apply(
        source=args.input,
        destination=args.output,
        receipt_path=args.receipt,
        registry=SourceRegistry.load(registry_path(args)),
    )
    return terminal_receipt(
        run_id=None,
        status="complete",
        receipt_path=args.receipt,
        next_command=f"predict-trump corpus verify --manifest {result['manifest_path']}",
        details=result,
    )


def inspect_artifact_handler(args: argparse.Namespace) -> dict[str, Any]:
    result = inspect_artifact(args.path)
    return terminal_receipt(
        run_id=None,
        status="complete",
        receipt_path=args.path,
        next_command=None,
        details={"artifact": result},
    )


def register_corpus(subparsers: Any) -> None:
    doctor_parser = subparsers.add_parser("doctor", help="validate the credential-free setup")
    add_leaf_common_flags(doctor_parser)
    doctor_parser.set_defaults(handler=doctor)

    corpus = subparsers.add_parser("corpus", help="collect and verify evidence v2 artifacts")
    commands = corpus.add_subparsers(dest="corpus_command", required=True)
    demo = commands.add_parser("demo", help="run the complete offline evidence loop")
    add_leaf_common_flags(demo)
    demo.set_defaults(handler=corpus_demo)

    collect = commands.add_parser("collect", help="collect one admitted official source")
    collect.add_argument("--source", required=True)
    collect.add_argument("--start", required=True)
    collect.add_argument("--end", required=True)
    collect.add_argument("--output", type=Path)
    collect.add_argument("--fixture", type=Path)
    collect.add_argument("--run-id")
    collect.add_argument("--resume")
    collect.add_argument("--resume-latest", action="store_true")
    collect.add_argument("--dry-run", action="store_true")
    collect.add_argument("--fixture-interrupt-after", type=int, help=argparse.SUPPRESS)
    add_leaf_common_flags(collect)
    collect.set_defaults(handler=collect_corpus)

    normalize = commands.add_parser("normalize", help="normalize a source-native JSON fixture")
    normalize.add_argument("--source", required=True)
    normalize.add_argument("--input", type=Path, required=True)
    normalize.add_argument("--observed-at", required=True)
    normalize.add_argument("--run-id", required=True)
    normalize.add_argument("--output", type=Path, required=True)
    normalize.add_argument("--manifest-output", type=Path, required=True)
    add_leaf_common_flags(normalize)
    normalize.set_defaults(handler=normalize_fixture)

    verify = commands.add_parser("verify", help="verify evidence and reproducible sidecar builds")
    verify.add_argument("--manifest", type=Path, required=True)
    add_leaf_common_flags(verify)
    verify.set_defaults(handler=verify_corpus)

    runs = subparsers.add_parser("runs", help="inspect and explicitly resume collection runs")
    run_commands = runs.add_subparsers(dest="runs_command", required=True)
    resume = run_commands.add_parser("resume", help="resume one compatible run by ID")
    resume.add_argument("run_id")
    resume.add_argument("--fixture", type=Path)
    add_leaf_common_flags(resume)
    resume.set_defaults(handler=resume_run)
    inspect = run_commands.add_parser("inspect", help="inspect one run without mutation")
    inspect.add_argument("run_id")
    add_leaf_common_flags(inspect)
    inspect.set_defaults(handler=inspect_run)

    migrate = subparsers.add_parser("migrate", help="check and apply non-destructive migrations")
    migrate_commands = migrate.add_subparsers(dest="migrate_command", required=True)
    check = migrate_commands.add_parser("check", help="inspect migration need without mutation")
    check.add_argument("--input", type=Path, required=True)
    add_leaf_common_flags(check)
    check.set_defaults(handler=migrate_check_handler)
    apply = migrate_commands.add_parser("apply", help="write a new v2 artifact and receipt")
    apply.add_argument("--input", type=Path, required=True)
    apply.add_argument("--output", type=Path, required=True)
    apply.add_argument("--receipt", type=Path, required=True)
    add_leaf_common_flags(apply)
    apply.set_defaults(handler=migrate_apply_handler)

    artifacts = subparsers.add_parser("artifacts", help="inspect immutable artifact hashes")
    artifact_commands = artifacts.add_subparsers(dest="artifacts_command", required=True)
    artifact_inspect = artifact_commands.add_parser("inspect", help="inspect one artifact")
    artifact_inspect.add_argument("path", type=Path)
    add_leaf_common_flags(artifact_inspect)
    artifact_inspect.set_defaults(handler=inspect_artifact_handler)
