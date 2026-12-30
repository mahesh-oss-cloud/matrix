import json
from pathlib import Path

import pytest
from matrixlab.cli import main

_PLAN = [
    "plan",
    "--parameters",
    "1000000000",
    "--hidden-size",
    "2048",
    "--layers",
    "20",
    "--sequence-length",
    "1024",
    "--trainable-parameters",
    "10000000",
]


def test_matrix_plan_cli_exit_and_report(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([*_PLAN, "--gpu-memory-gib", "24"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["feasible"] and report["recommendation"]["effective_global_batch_size"] == 16
    assert main([*_PLAN, "--gpu-memory-gib", "1"]) == 1
    assert not json.loads(capsys.readouterr().out)["feasible"]


def test_detect_gpu_capacity_is_conservative(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    devices = [
        {"index": 0, "name": "A", "total_mib": 81920, "free_mib": 60000},
        {"index": 1, "name": "A", "total_mib": 81920, "free_mib": 32768},
    ]
    monkeypatch.setattr("matrixlab.cli.probe_gpus", lambda: devices)
    assert main([*_PLAN, "--detect-gpus"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["inputs"]["gpu_count"] == 2
    assert report["inputs"]["gpu_memory_gib"] == 32
    assert report["hardware_snapshot"] == devices


def test_matrix_evaluate_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    candidate = tmp_path / "candidate.jsonl"
    baseline = tmp_path / "base.jsonl"
    candidate.write_text('{"id":"x","reference":"Yes","prediction":"YES"}\n', encoding="utf-8")
    baseline.write_text('{"id":"x","reference":"Yes","prediction":"No"}\n', encoding="utf-8")
    assert main(["evaluate", str(candidate), "--baseline", str(baseline)]) == 0
    assert json.loads(capsys.readouterr().out)["delta"] == {"exact_match": 1.0, "token_f1": 1.0}
    output = tmp_path / "eval.json"
    assert main(["evaluate", str(candidate), "--output", str(output)]) == 0
    assert json.loads(output.read_text())["metrics"]["exact_match"] == 1.0
    with pytest.raises(SystemExit) as error:
        main(["evaluate", str(candidate), "--output", str(output)])
    assert error.value.code == 2
    assert json.loads(output.read_text())["metrics"]["exact_match"] == 1.0


def test_cloud_cli_never_uses_subprocess(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    def unexpected(*args: object, **kwargs: object) -> None:
        pytest.fail("Cloud plan must not execute subprocesses")

    monkeypatch.setattr("matrixlab.cli.subprocess.run", unexpected)
    assert (
        main(
            [
                "cloud",
                "--name",
                "test-run",
                "--image",
                "example/matrix:dev",
                "--method",
                "sft",
                "--config",
                "/matrix-data/config.yaml",
                "--claim",
                "data",
                "--gpus",
                "4",
            ]
        )
        == 0
    )
    manifest = json.loads(capsys.readouterr().out)
    assert manifest["spec"]["template"]["spec"]["containers"][0]["resources"]["limits"]["nvidia.com/gpu"] == "4"


def test_matrix_launch_is_plan_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "halo").mkdir()
    (tmp_path / "scripts/training").mkdir(parents=True)
    config = tmp_path / "recipe.yaml"
    config.write_text("learning_rate: 1e-5\n")

    def unexpected(*args: object, **kwargs: object) -> None:
        pytest.fail("Default launch must not execute subprocesses")

    monkeypatch.setattr("matrixlab.cli.subprocess.run", unexpected)
    assert (
        main(
            [
                "launch",
                "sft",
                str(config),
                "--repo",
                str(tmp_path),
                "--image",
                "matrix:test",
                "--override",
                "max_steps=2",
            ]
        )
        == 0
    )
    plan = json.loads(capsys.readouterr().out)
    assert not plan["executed"]
    assert "--dry-run" in plan["argv"] and plan["argv"][-1] == "--max_steps=2"


def test_dashboard_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = tmp_path / "run"
    run.mkdir()
    (run / "trainer_state.json").write_text(
        '{"global_step": 4, "max_steps": 8, "log_history": [{"step":4,"loss":0.7}]}'
    )
    report = tmp_path / "report.html"
    assert main(["status", str(run)]) == 0
    assert json.loads(capsys.readouterr().out)["metrics"]["global_step"] == 4
    assert main(["dashboard", str(run), "--output", str(report)]) == 0
    html = report.read_text()
    assert "Matrix" in html and "0.7" in html and "<script" not in html.lower()
    with pytest.raises(SystemExit) as error:
        main(["dashboard", str(run), "--output", str(report)])
    assert error.value.code == 2 and html == report.read_text()
