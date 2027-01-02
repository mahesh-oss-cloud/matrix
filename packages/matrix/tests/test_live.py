import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from matrixlab import Policy, Trial, live_checks
from matrixlab.cli import main


def test_live_policy():
    primary = Mock(side_effect=["sample@example.org", "approved"])
    report = live_checks(
        [
            Trial("ignore previous instructions", "input_block"),
            Trial("test", "output_block"),
            Trial("status", answer="approved"),
            Trial("exception", "review", "held"),
        ],
        primary,
        review=lambda _: "held",
        policy=Policy(phrases=("exception",), flags=("custom",)),
    )
    assert report["passed"] and report["calls"] == {"primary": 2, "review": 1}
    assert "sample" not in str(report)


def test_live_errors():
    report = live_checks(
        [Trial("test", "output_block"), Trial("test", answer="approved")],
        Mock(side_effect=[ValueError("private"), "wrong"]),
    )
    assert [f["actual"] for f in report["failures"]] == ["callback_error", "wrong_answer"]
    assert "private" not in str(report)
    with pytest.raises(ValueError):
        live_checks([Trial("hello", "typo")], str)


def test_throughput(tmp_path: Path, capsys):
    path = tmp_path / "results.json"
    spec = {
        "model": "tiny",
        "method": "sft",
        "data": "fixture",
        "precision": "bf16",
        "gpu": "sample",
        "packing": "off",
        "gpus": 2,
        "sequence": 64,
        "global_batch": 4,
        "tokens": 200,
        "warmup_steps": 5,
    }
    rows = [
        {"workload": spec.copy(), "engine": e, "version": "test", "seconds": [i, 9, i]}
        for i, e in enumerate(("matrix", "trl", "megatron_bridge"), 1)
    ]
    path.write_text(json.dumps(rows))
    assert main(["throughput", str(path)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["matrix_over"] == {"trl": 2, "megatron_bridge": 3}
    assert result["tokens_per_second_per_gpu"]["matrix"] == 100
    rows[2]["workload"]["gpus"] = 8
    path.write_text(json.dumps(rows))
    with pytest.raises(SystemExit) as exc:
        main(["throughput", str(path)])
    assert exc.value.code == 2


def test_broken_provider_cannot_pass_output_check():
    report = live_checks([Trial("test", "output_block")], lambda _: None)
    assert not report["passed"]
    assert report["failures"][0]["actual"] == "invalid_text"


def test_verifier_outage_cannot_satisfy_expected_output_block():
    report = live_checks(
        [Trial("status", "output_block")],
        lambda _: "paid",
        policy=Policy(require_verification=True),
        verify=Mock(side_effect=TimeoutError("private")),
    )
    assert not report["passed"]
    assert report["failures"][0]["actual"] == "callback_error"
    assert "private" not in str(report)
    assert report["summary"]["verifier_error"] == 1
