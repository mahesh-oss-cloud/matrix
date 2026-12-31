"""Exercise the actual Matrix CLI and dataset checker together."""

import json
import subprocess
import sys
from pathlib import Path


def test_preflight_malformed_rows_and_valid_control(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[3]
    path = tmp_path / "rows.jsonl"
    path.write_text(
        '{"prompt":[{"role":"assistant","tool_calls":[{"function":{"name":"lookup","arguments":[]}}]}]}\n'
        '{"prompt":[{"role":"assistant","content":[{"type":[]}]}]}\n'
        '{"prompt":[{"role":"assistant","content":"ok"}],"metadata":1e999}\n'
        '{"prompt":[{"role":"assistant","tool_calls":[{"function":{"name":"lookup","arguments":{}}}]}]}\n',
        encoding="utf-8",
    )
    result = subprocess.run(
        [sys.executable, "-m", "matrixlab", "dataset", str(path), "--repo", str(repo)],
        cwd=repo / "packages" / "matrix" / "src",
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1, result.stderr
    report = json.loads(result.stdout)
    assert report["valid_rows"] == 1
    assert report["invalid_rows"] == 3
    assert [(item["line"], item["code"]) for item in report["issues"]] == [
        (1, "invalid_tool_arguments"),
        (2, "invalid_content_part"),
        (3, "invalid_json"),
    ]
