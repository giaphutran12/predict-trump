import json
from pathlib import Path

from predict_trump.cli import main


def test_official_fixture_to_index_to_ablation_receipt(tmp_path: Path, capsys) -> None:
    main(["corpus", "demo", "--workspace", str(tmp_path), "--json"])
    receipt = json.loads(capsys.readouterr().out)

    assert receipt["normalized_rows"] == 4
    assert receipt["cutoff_eligible_rows"] == 4
    assert receipt["index_rebuild_reproducible"] is True
    assert receipt["ablation_targets"] == 6
    assert receipt["spend_gate_open"] is False
    assert Path(receipt["receipt_path"]).exists()
