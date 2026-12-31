import json
from pathlib import Path

import pytest
from matrixlab import compare
from matrixlab.cli import main


def _answers(path: Path, predictions: dict[str, str]) -> Path:
    with path.open("w", encoding="utf-8") as output:
        for key, prediction in predictions.items():
            output.write(json.dumps({"id": key, "reference": "ok", "prediction": prediction}) + "\n")
    return path


def test_flat_average_hides_regression(tmp_path: Path) -> None:
    baseline = _answers(tmp_path / "a", {"private-id": "OK", "b": "no", "c": "ok"})
    candidate = _answers(tmp_path / "b", {"b": "ok", "c": " OK ", "private-id": "private-text"})
    assert "regression_check" not in compare(baseline, candidate)
    report = compare(baseline, candidate, max_regressions=0, bootstrap_samples=100)
    assert report["delta"]["exact_match"] == 0
    assert "bootstrap" in report
    assert report["regression_check"] == {
        "passed": False,
        "max_regressions": 0,
        "regressed": 1,
        "improved": 1,
        "unchanged": 1,
        "candidate_lines": [3],
    }
    assert "private" not in json.dumps(report)
    assert compare(baseline, candidate, max_regressions=1)["regression_check"]["passed"]


def test_limit_examples_but_count_every_loss(tmp_path: Path) -> None:
    a = _answers(tmp_path / "a", {str(i): "ok" for i in range(25)})
    b = _answers(tmp_path / "b", {str(i): "ok." for i in range(25)})
    gate = compare(a, b, max_regressions=21)["regression_check"]
    assert gate["candidate_lines"] == list(range(1, 21))
    assert gate["regressed"] == 25
    assert not gate["passed"]


def test_cli_writes_report_on_regression(tmp_path: Path) -> None:
    a = _answers(tmp_path / "a", {"a": "ok"})
    b = _answers(tmp_path / "b", {"a": "no"})
    out = tmp_path / "comparison.json"
    args = ["evaluate", str(b), "--baseline", str(a)]
    assert main(args) == 0
    assert main([*args, "--max-regressions", "0", "--output", str(out)]) == 1
    assert not json.loads(out.read_text())["regression_check"]["passed"]
    assert main([*args, "--max-regressions", "1"]) == 0
    for extra in (["--max-regressions", "0"], ["--baseline", str(a), "--max-regressions", "-1"]):
        with pytest.raises(SystemExit) as exc:
            main(["evaluate", str(b), *extra])
        assert exc.value.code == 2


def test_reject_boolean_budget(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="max_regressions"):
        compare(tmp_path / "a", tmp_path / "b", max_regressions=True)


def test_changed_reference_aborts_before_gate(tmp_path: Path) -> None:
    a = _answers(tmp_path / "a", {"a": "ok"})
    b = tmp_path / "b"
    b.write_text('{"id":"a","reference":"changed","prediction":"changed"}\n')
    with pytest.raises(ValueError, match="references differ"):
        compare(a, b, max_regressions=1)
