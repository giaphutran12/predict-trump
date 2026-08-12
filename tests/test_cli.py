import json
from pathlib import Path

import httpx
import pytest

from predict_trump.cli import build_parser, main

LEGACY_COMMANDS = {
    "action-baseline",
    "aggregate-action-experts",
    "augment-graph-retrieval",
    "augment-retrieval",
    "balance-dialogue-eval",
    "build-action-slates",
    "build-forward-context",
    "build-relationship-graph",
    "collect",
    "collect-actions",
    "collect-active",
    "collect-archive",
    "collect-gaggles",
    "collect-govinfo",
    "collect-transcripts",
    "collect-truth-social",
    "combine-dialogue-eval",
    "compare-generations",
    "context-sensitivity",
    "diarize",
    "enrich-archive-dates",
    "enrich-prices",
    "evaluate",
    "export-current-holdout-sft",
    "export-dialogue-sft",
    "export-graph-conditioned-sft",
    "export-sft",
    "export-utterance-sft",
    "fireworks-auth",
    "fireworks-evaluate",
    "fireworks-evaluate-tuned",
    "fireworks-job",
    "fireworks-train",
    "fireworks-upload-dataset",
    "graph-retrieval-ablation",
    "paper-baseline",
    "paper-evaluate",
    "project-forward-mentions",
    "retrieval-baseline",
    "run-action-experts",
    "sample-forward",
    "score-generations",
}


def test_all_legacy_top_level_commands_remain_registered() -> None:
    parser = build_parser()
    subparser_action = next(
        action for action in parser._actions if hasattr(action, "choices") and action.choices
    )

    assert LEGACY_COMMANDS.issubset(subparser_action.choices)
    assert len(LEGACY_COMMANDS) == 42


def test_legacy_collect_govinfo_command_keeps_its_handler_and_meaning() -> None:
    args = build_parser().parse_args(
        ["collect-govinfo", "--start-date", "2026-01-01", "--end-date", "2026-01-02"]
    )

    assert args.handler.__name__ == "_collect_govinfo"
    assert args.corpus_output.name == "govinfo-current-dialogue.jsonl"


def test_demo_json_contract_emits_one_stdout_document(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    main(["corpus", "demo", "--workspace", str(tmp_path), "--json"])

    captured = capsys.readouterr()
    lines = captured.out.splitlines()
    assert len(lines) == 1
    receipt = json.loads(lines[0])
    assert receipt["status"] == "complete"
    assert receipt["network_used"] is False
    assert receipt["index_rebuild_reproducible"] is True
    assert "corpus_demo_completed" in captured.err


def test_sources_list_has_human_table_and_machine_json(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    main(["sources", "list", "--workspace", str(tmp_path)])
    human = capsys.readouterr().out
    assert human.startswith("source_id\tadmission_state\tallowed_roles")
    assert "govinfo_cpd\tadmitted" in human

    main(["sources", "list", "--workspace", str(tmp_path), "--json"])
    machine = json.loads(capsys.readouterr().out)
    assert machine["source_count"] == 42
    assert "_human_output" not in machine


def test_sources_list_skips_corrupt_run_state(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    state_path = tmp_path / "artifacts" / "runs" / "damaged" / "state.json"
    state_path.parent.mkdir(parents=True)
    state_path.write_text("{truncated", encoding="utf-8")

    main(["sources", "list", "--workspace", str(tmp_path), "--json"])

    receipt = json.loads(capsys.readouterr().out)
    assert receipt["status"] == "complete"
    assert receipt["source_count"] == 42


def test_policy_block_has_structured_json_and_exit_three(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    with pytest.raises(SystemExit) as caught:
        main(
            [
                "corpus",
                "collect",
                "--source",
                "app_documents",
                "--start",
                "2026-01-01",
                "--end",
                "2026-01-02",
                "--workspace",
                str(tmp_path),
                "--json",
            ]
        )

    receipt = json.loads(capsys.readouterr().out)
    assert caught.value.code == 3
    assert receipt["error_code"] == "SOURCE_BLOCKED"


def test_parser_error_emits_machine_receipt_when_json_requested(
    capsys: pytest.CaptureFixture,
) -> None:
    with pytest.raises(SystemExit) as caught:
        main(["corpus", "collect", "--json"])

    receipt = json.loads(capsys.readouterr().out)
    assert caught.value.code == 2
    assert receipt["error_code"] == "INVALID_INVOCATION"
    assert {
        "error_code",
        "run_id",
        "status",
        "receipt_path",
        "retryable",
        "next_command",
    }.issubset(receipt)


def test_dry_run_has_no_network_lock_or_mutation(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    main(
        [
            "corpus",
            "collect",
            "--source",
            "govinfo_cpd",
            "--start",
            "2026-01-01",
            "--end",
            "2026-01-02",
            "--dry-run",
            "--workspace",
            str(tmp_path),
            "--json",
        ]
    )

    receipt = json.loads(capsys.readouterr().out)
    assert receipt["network_used"] is False
    assert receipt["lock_acquired"] is False
    assert receipt["artifact_mutated"] is False
    assert not (tmp_path / "artifacts").exists()


def test_dry_run_rejects_invalid_range_and_unwritable_destination(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    with pytest.raises(SystemExit) as bad_range:
        main(
            [
                "corpus",
                "collect",
                "--source",
                "govinfo_cpd",
                "--start",
                "2026-01-10",
                "--end",
                "2026-01-01",
                "--dry-run",
                "--workspace",
                str(tmp_path),
                "--json",
            ]
        )
    assert bad_range.value.code == 2
    assert json.loads(capsys.readouterr().out)["error_code"] == "INVALID_CONFIGURATION"

    with pytest.raises(SystemExit) as bad_destination:
        main(
            [
                "corpus",
                "collect",
                "--source",
                "govinfo_cpd",
                "--start",
                "2026-01-01",
                "--end",
                "2026-01-10",
                "--output",
                "/proc/predict-trump/evidence.jsonl",
                "--dry-run",
                "--workspace",
                str(tmp_path),
                "--json",
            ]
        )
    assert bad_destination.value.code == 2


def test_interrupt_then_explicit_resume_has_no_duplicates(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    fixture = Path("src/predict_trump/fixtures/govinfo-cpd.json").resolve()
    argv = [
        "corpus",
        "collect",
        "--source",
        "govinfo_cpd",
        "--start",
        "2026-01-01",
        "--end",
        "2026-01-10",
        "--fixture",
        str(fixture),
        "--run-id",
        "fixture-resume-run",
        "--fixture-interrupt-after",
        "1",
        "--workspace",
        str(tmp_path),
        "--json",
    ]
    with pytest.raises(SystemExit) as interrupted:
        main(argv)
    interrupted_receipt = json.loads(capsys.readouterr().out)

    assert interrupted.value.code == 130
    assert interrupted_receipt["error_code"] == "INTERRUPTED"
    assert interrupted_receipt["status"] == "interrupted"

    main(
        [
            "runs",
            "resume",
            "fixture-resume-run",
            "--fixture",
            str(fixture),
            "--workspace",
            str(tmp_path),
            "--json",
        ]
    )
    resumed = json.loads(capsys.readouterr().out)
    rows = (tmp_path / "data/evidence/govinfo_cpd/2026-01-01_2026-01-10.jsonl").read_text()

    assert resumed["status"] == "complete"
    assert resumed["normalized_rows"] == 2
    assert len(rows.splitlines()) == 2


def test_incompatible_resume_names_conflicting_fields(tmp_path: Path) -> None:
    fixture = Path("src/predict_trump/fixtures/govinfo-cpd.json").resolve()
    with pytest.raises(SystemExit):
        main(
            [
                "corpus",
                "collect",
                "--source",
                "govinfo_cpd",
                "--start",
                "2026-01-01",
                "--end",
                "2026-01-10",
                "--fixture",
                str(fixture),
                "--run-id",
                "mismatch-run-id",
                "--fixture-interrupt-after",
                "1",
                "--workspace",
                str(tmp_path),
            ]
        )
    with pytest.raises(SystemExit) as mismatch:
        main(
            [
                "corpus",
                "collect",
                "--source",
                "govinfo_cpd",
                "--start",
                "2026-01-02",
                "--end",
                "2026-01-10",
                "--fixture",
                str(fixture),
                "--resume",
                "mismatch-run-id",
                "--workspace",
                str(tmp_path),
            ]
        )

    assert mismatch.value.code == 2


def test_partial_fixture_can_resume_into_one_final_immutable_artifact(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    base_rows = json.loads(Path("src/predict_trump/fixtures/govinfo-cpd.json").read_text())
    malformed = {"packageId": "DCPD-DEMO-003", "dateIssued": "2026-01-09"}
    first_fixture = tmp_path / "first.json"
    first_fixture.write_text(json.dumps([*base_rows, malformed]), encoding="utf-8")
    common = [
        "--source",
        "govinfo_cpd",
        "--start",
        "2026-01-01",
        "--end",
        "2026-01-10",
        "--run-id",
        "partial-resume-run",
        "--workspace",
        str(tmp_path),
        "--json",
    ]

    with pytest.raises(SystemExit) as partial:
        main(["corpus", "collect", *common, "--fixture", str(first_fixture)])
    partial_receipt = json.loads(capsys.readouterr().out)
    artifact = tmp_path / "data/evidence/govinfo_cpd/2026-01-01_2026-01-10.jsonl"
    assert partial.value.code == 4
    assert partial_receipt["error_code"] == "PARTIAL_COLLECTION"
    assert partial_receipt["status"] == "partial"
    assert not artifact.exists()

    corrected = {
        "packageId": "DCPD-DEMO-003",
        "title": "Statement on Tariff Policy",
        "dateIssued": "2026-01-09",
        "text": "The President announced a tariff review.",
    }
    corrected_fixture = tmp_path / "corrected.json"
    corrected_fixture.write_text(json.dumps([*base_rows, corrected]), encoding="utf-8")
    with pytest.raises(SystemExit) as mismatch:
        main(
            [
                "runs",
                "resume",
                "partial-resume-run",
                "--fixture",
                str(corrected_fixture),
                "--workspace",
                str(tmp_path),
                "--json",
            ]
        )
    assert mismatch.value.code == 2
    assert json.loads(capsys.readouterr().out)["error_code"] == "RESUME_MISMATCH"
    assert not artifact.exists()


def test_live_discovery_failure_writes_structured_partial_receipt(
    tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_discovery(*args, **kwargs):
        del args, kwargs
        raise httpx.ConnectError("fixture upstream failure")

    monkeypatch.setattr("predict_trump.cli_corpus.collect_live_source_rows", fail_discovery)
    with pytest.raises(SystemExit) as caught:
        main(
            [
                "corpus",
                "collect",
                "--source",
                "federal_register_presidential_documents",
                "--start",
                "2026-01-01",
                "--end",
                "2026-01-02",
                "--run-id",
                "live-failure-run",
                "--workspace",
                str(tmp_path),
                "--json",
            ]
        )

    receipt = json.loads(capsys.readouterr().out)
    assert caught.value.code == 4
    assert receipt["status"] == "partial"
    assert receipt["error_code"] == "PARTIAL_COLLECTION"
    assert Path(receipt["receipt_path"]).exists()


def test_resume_reconciles_partial_row_written_before_checkpoint(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    fixture = Path("src/predict_trump/fixtures/govinfo-cpd.json").resolve()
    run_id = "boundary-crash-run"
    common = [
        "--source",
        "govinfo_cpd",
        "--start",
        "2026-01-01",
        "--end",
        "2026-01-10",
        "--fixture",
        str(fixture),
        "--run-id",
        run_id,
        "--fixture-interrupt-after",
        "1",
        "--workspace",
        str(tmp_path),
        "--json",
    ]
    with pytest.raises(SystemExit):
        main(["corpus", "collect", *common])
    capsys.readouterr()
    state_path = tmp_path / "artifacts/runs" / run_id / "state.json"
    state = json.loads(state_path.read_text())
    state["checkpoint"] = {"cursor": None, "completed_ids": [], "batch_count": 0}
    state_path.write_text(json.dumps(state), encoding="utf-8")

    main(
        [
            "runs",
            "resume",
            run_id,
            "--fixture",
            str(fixture),
            "--workspace",
            str(tmp_path),
            "--json",
        ]
    )
    receipt = json.loads(capsys.readouterr().out)

    assert receipt["status"] == "complete"
    assert receipt["normalized_rows"] == 2


def test_source_probe_network_failure_is_structured_partial_exit(
    tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_probe(*args, **kwargs):
        del args, kwargs
        raise httpx.ConnectError("fixture connection failure")

    monkeypatch.setattr("predict_trump.cli_sources.httpx.get", fail_probe)
    with pytest.raises(SystemExit) as caught:
        main(
            [
                "sources",
                "probe",
                "--source",
                "govinfo_cpd",
                "--workspace",
                str(tmp_path),
                "--json",
            ]
        )

    receipt = json.loads(capsys.readouterr().out)
    assert caught.value.code == 4
    assert receipt["error_code"] == "SOURCE_PROBE_FAILED"
    assert receipt["retryable"] is True


def test_unknown_manifest_schema_is_structured_integrity_exit(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    manifest = tmp_path / "future.manifest.json"
    manifest.write_text('{"schema_version":"future-v99"}', encoding="utf-8")

    with pytest.raises(SystemExit) as caught:
        main(
            [
                "corpus",
                "verify",
                "--manifest",
                str(manifest),
                "--workspace",
                str(tmp_path),
                "--json",
            ]
        )

    receipt = json.loads(capsys.readouterr().out)
    assert caught.value.code == 5
    assert receipt["error_code"] == "UNKNOWN_SCHEMA_VERSION"
