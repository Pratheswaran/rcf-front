"""Tests for the disk budget check (standard-library tool under tools/data)."""
import importlib.util
import json
from pathlib import Path

_PATH = Path(__file__).resolve().parents[2] / "tools" / "data" / "disk_budget_check.py"
spec = importlib.util.spec_from_file_location("disk_budget_check", _PATH)
dbc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dbc)


def test_parse_docker_sizes():
    assert dbc.parse_size("12.5GB") == 12.5e9
    assert dbc.parse_size("340MB") == 340e6
    assert dbc.parse_size("0B") == 0


def test_over_budget_and_missing_folders(tmp_path):
    (tmp_path / "big").mkdir()
    (tmp_path / "big" / "f.bin").write_bytes(b"x" * 2_000_000)
    config = {"min_free_gb": 0, "watch_path": str(tmp_path), "items": [
        {"name": "big", "path": str(tmp_path / "big"), "budget_gb": 0.001},
        {"name": "missing", "path": str(tmp_path / "nope"), "budget_gb": 1}]}
    rows, over, free = dbc.check(config)
    assert over == ["big"] and rows[1][1] == 0 and free > 0


def test_exit_code_when_free_space_too_low(tmp_path, capsys):
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({"min_free_gb": 1e9, "watch_path": str(tmp_path), "items": []}))
    assert dbc.main.__code__  # sanity
    import sys
    argv, sys.argv = sys.argv, ["x", "--config", str(cfg)]
    try:
        assert dbc.main() == 1
    finally:
        sys.argv = argv
    assert "FAIL" in capsys.readouterr().out
