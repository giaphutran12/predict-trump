from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .atomic_io import atomic_write_json, read_jsonl
from .cli_common import add_leaf_common_flags, load_json_object, workspace
from .context_ablation import SparseModelConstitution, run_matched_sparse_ablation
from .contracts import terminal_receipt
from .evidence import EvidenceDocument
from .temporal_retrieval import RetrievalDocument


def _rows(manifest: dict[str, Any], key: str, base: Path) -> list[dict[str, Any]]:
    inline = manifest.get(key)
    if isinstance(inline, list):
        if not all(isinstance(item, dict) for item in inline):
            raise TypeError(f"{key} must contain objects")
        return inline
    path_value = manifest.get(f"{key}_path")
    if not path_value:
        raise ValueError(f"ablation manifest requires {key} or {key}_path")
    path = Path(str(path_value))
    if not path.is_absolute():
        path = base / path
    if path.suffix == ".jsonl":
        return list(read_jsonl(path))
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise TypeError(f"{path} must contain a JSON array of objects")
    return value


def evaluation_ablate(args: argparse.Namespace) -> dict[str, Any]:
    manifest = load_json_object(args.manifest)
    base = args.manifest.parent
    targets = _rows(manifest, "targets", base)
    outcomes = _rows(manifest, "outcomes", base)
    evidence_rows = _rows(manifest, "evidence", base)
    evidence_documents = []
    for row in evidence_rows:
        if row.get("schema_version") == "2.0":
            item = EvidenceDocument.from_dict(row)
            evidence_documents.append(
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
            )
        else:
            evidence_documents.append(RetrievalDocument(**row))
    model = SparseModelConstitution(
        bootstrap_samples=int(manifest.get("bootstrap_samples") or 10_000)
    )
    report = run_matched_sparse_ablation(
        targets=targets,
        outcomes=outcomes,
        evidence_documents=evidence_documents,
        top_k=int(manifest.get("top_k") or 6),
        lookback_days=int(manifest.get("lookback_days") or 3650),
        constitution=model,
    )
    output = args.output or workspace(args) / str(
        manifest.get("output") or "artifacts/context-ablation.json"
    )
    atomic_write_json(output, report)
    return terminal_receipt(
        run_id=report["report_hash"][:20],
        status="complete",
        receipt_path=output,
        next_command=None,
        details={
            "report_hash": report["report_hash"],
            "targets": report["targets"],
            "metrics": report["metrics"],
            "research_gate": report["research_gate"],
            "spend_gate_open": False,
        },
    )


def register_evaluation(subparsers: Any) -> None:
    evaluation = subparsers.add_parser("evaluation", help="run frozen offline evaluation contracts")
    commands = evaluation.add_subparsers(dest="evaluation_command", required=True)
    ablate = commands.add_parser(
        "ablate", help="compare matched sparse arms with and without retrieval"
    )
    ablate.add_argument("--manifest", type=Path, required=True)
    ablate.add_argument("--output", type=Path)
    add_leaf_common_flags(ablate)
    ablate.set_defaults(handler=evaluation_ablate)
