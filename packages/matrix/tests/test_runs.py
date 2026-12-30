"""Regression tests for local Matrix run inspection and safe dashboard output."""

import json
from pathlib import Path

import pytest
from matrixlab.runs import inspect_run, render_dashboard


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")


def _checkpoint(root: Path, step: int, *, optimizer: bool = True, history: list | None = None) -> Path:
    path = root / f"checkpoint-{step}"
    path.mkdir()
    (path / "model.safetensors").write_bytes(b"training weights")
    _write_json(
        path / "trainer_state.json",
        {
            "global_step": step,
            "epoch": 1.5,
            "max_steps": 20,
            "log_history": history if history is not None else [{"step": step, "loss": 1.5}],
        },
    )
    _write_json(path / "config.json", {"model_type": "example"})
    if optimizer:
        for name in ("optimizer.pt", "scheduler.pt", "rng_state.pth"):
            (path / name).write_bytes(b"state")
    return path


def test_complete_checkpoint_before_interrupted_save(tmp_path: Path) -> None:
    _checkpoint(tmp_path, 2)
    latest = _checkpoint(tmp_path, 10)
    interrupted = tmp_path / "checkpoint-20"
    interrupted.mkdir()
    _write_json(interrupted / ".trainer_state.json.uncommitted", {"global_step": 20})
    (tmp_path / "_incomplete_checkpoints").mkdir()
    result = inspect_run(tmp_path)
    assert [entry["step"] for entry in result["checkpoints"]] == [2, 10, 20]
    assert [entry["status"] for entry in result["checkpoints"]] == ["complete", "complete", "incomplete"]
    assert result["recovery"]["candidate_path"] == str(latest)
    assert result["recovery"]["exact_resume_verified"] is False
    assert result["metrics"]["global_step"] == 10
    assert (interrupted / ".trainer_state.json.uncommitted").is_file()


def test_new_model_only_checkpoint_does_not_silently_roll_back(tmp_path: Path) -> None:
    _checkpoint(tmp_path, 2)
    _checkpoint(tmp_path, 10, optimizer=False)
    result = inspect_run(tmp_path)
    assert result["recovery"]["latest_complete"] == "checkpoint-10"
    assert result["recovery"]["candidate"] is None
    assert result["checkpoints"][1]["resume_evidence_present"] is False
    assert any("optimizer" in reason for reason in result["checkpoints"][1]["notes"])
    assert any("warm restart" in reason for reason in result["recovery"]["notes"])


@pytest.mark.parametrize(
    "raw",
    [
        '{"global_step": 1, "global_step": 2}',
        '{"global_step": true}',
        '{"global_step": 11}',
        '{"global_step": 10, "log_history": {"loss": 1}}',
        '{"global_step": 10, "log_history": [{"step":11,"loss":1}]}',
        '{"global_step": 10, "log_history": [null]}',
        '{"global_step": 10',
    ],
)
def test_malformed_new_checkpoint_blocks_automatic_candidate(tmp_path: Path, raw: str) -> None:
    _checkpoint(tmp_path, 2)
    path = _checkpoint(tmp_path, 10)
    (path / "trainer_state.json").write_text(raw, encoding="utf-8")
    report = inspect_run(tmp_path)
    assert report["checkpoints"][1]["status"] == "invalid"
    assert report["recovery"]["candidate"] is None
    assert report["recovery"]["latest_complete"] == "checkpoint-2"
    assert report["metrics"]["global_step"] == 2


@pytest.mark.parametrize("link_target", ["checkpoint", "trainer_state.json", "model.safetensors", "subdirectory"])
def test_refuses_symlinked_checkpoint_entries(tmp_path: Path, link_target: str) -> None:
    output = tmp_path / "run"
    output.mkdir()
    path = _checkpoint(output, 10)
    outside = tmp_path / "outside"
    outside.mkdir()
    if link_target == "checkpoint":
        relocated = outside / path.name
        path.rename(relocated)
        path.symlink_to(relocated, target_is_directory=True)
    elif link_target == "subdirectory":
        (path / "extra").symlink_to(outside, target_is_directory=True)
    else:
        (path / link_target).rename(outside / link_target)
        (path / link_target).symlink_to(outside / link_target)
    report = inspect_run(output)
    assert report["checkpoints"][0]["status"] == "invalid"
    assert report["recovery"]["candidate"] is None


def test_indexed_shards_missing_then_restored(tmp_path: Path) -> None:
    path = _checkpoint(tmp_path, 10)
    (path / "model.safetensors").unlink()
    _write_json(
        path / "model.safetensors.index.json",
        {"weight_map": {"layers.first": "model-1.safetensors", "layers.second": "model-2.safetensors"}},
    )
    (path / "model-1.safetensors").write_bytes(b"first shard")
    report = inspect_run(tmp_path)
    assert report["checkpoints"][0]["status"] == "review_required"
    assert report["recovery"]["candidate"] is None
    (path / "model-2.safetensors").write_bytes(b"second shard")
    report = inspect_run(tmp_path)
    assert report["checkpoints"][0]["weight_layout"] == "indexed"
    assert report["recovery"]["candidate"] == "checkpoint-10"


@pytest.mark.parametrize("bad_path", ["../../outside.safetensors", "/outside.safetensors", "C:/file", "a//b"])
def test_rejects_unsafe_index_entries(tmp_path: Path, bad_path: str) -> None:
    path = _checkpoint(tmp_path, 10)
    _write_json(path / "model.safetensors.index.json", {"weight_map": {"weights": bad_path}})
    report = inspect_run(tmp_path)
    assert report["checkpoints"][0]["status"] == "invalid"
    assert report["recovery"]["candidate"] is None


def test_adapter_and_sharded_optimizer(tmp_path: Path) -> None:
    path = _checkpoint(tmp_path, 10)
    (path / "model.safetensors").unlink()
    (path / "optimizer.pt").unlink()
    (path / "adapter_model.safetensors").write_bytes(b"adapter weights")
    _write_json(path / "adapter_config.json", {"r": 16})
    (path / "optimizer_shard_00000.pt").write_bytes(b"optimizer shard")
    report = inspect_run(tmp_path)
    assert report["checkpoints"][0]["optimizer"] == "partial_shards"
    assert report["recovery"]["candidate"] is None
    (path / "optimizer_meta.pt").write_bytes(b"opaque metadata; never unpickled")
    report = inspect_run(tmp_path)
    assert report["checkpoints"][0]["weight_layout"] == "adapter"
    assert report["checkpoints"][0]["optimizer"] == "sharded"
    assert report["recovery"]["candidate"] == "checkpoint-10"


def test_expert_parallel_layout_requires_review(tmp_path: Path) -> None:
    path = _checkpoint(tmp_path, 10)
    (path / "model.safetensors").unlink()
    (path / "model-1.safetensors").write_bytes(b"first shard")
    _write_json(
        path / "model.safetensors.index.json",
        {"weight_map": {"weights.shard_0": "model-1.safetensors"}, "metadata": {"format": "ep_sharded"}},
    )
    report = inspect_run(tmp_path)
    assert report["checkpoints"][0]["weight_layout"] == "ep_sharded"
    assert report["checkpoints"][0]["status"] == "review_required"
    assert report["recovery"]["candidate"] is None


def test_root_state_history_and_dashboard_escape(tmp_path: Path) -> None:
    root = tmp_path / "<unsafe & name>"
    root.mkdir()
    _checkpoint(root, 5)
    _write_json(
        root / "trainer_state.json",
        {
            "global_step": 7,
            "epoch": 2.0,
            "max_steps": 10,
            "log_history": [
                {"step": 1, "loss": 3.0, "eval_loss": 3.4},
                {"step": 2, "loss": 2.0, "reward": float("nan"), "comment": "<script>ignored</script>"},
                {"step": 3, "loss": 1.5, "reward": 0.5, "<script>alert(1)</script>": 2},
                {"step": 7, "loss": 1.0, "reward": 0.9, "invalid_flag": True},
            ],
        },
    )
    report = inspect_run(root, history_limit=2)
    assert report["trainer_state_source"] == "trainer_state.json"
    metrics = report["metrics"]
    assert metrics["global_step"] == 7
    assert metrics["history_truncated"] is True
    assert metrics["ignored_nonfinite_metrics"] == 1
    assert metrics["latest_metrics"]["loss"] == {"step": 7, "value": 1.0}
    assert metrics["latest_metrics"]["eval_loss"] == {"step": 1, "value": 3.4}
    assert metrics["latest_metrics"]["reward"] == {"step": 7, "value": 0.9}
    assert "invalid_flag" not in metrics["latest_metrics"]
    assert [row["step"] for row in metrics["history"]] == [3, 7]
    json.dumps(report, allow_nan=False)
    document = render_dashboard(report)
    assert "<script" not in document
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in document
    assert "&lt;unsafe &amp; name&gt;" in document
    assert "checkpoint-5" in document and "polyline" in document
    assert "alert(1)" not in document.replace("&lt;script&gt;alert(1)&lt;/script&gt;", "")


def test_ambiguous_step_alias_blocks_resume(tmp_path: Path) -> None:
    checkpoint = _checkpoint(tmp_path, 10)
    other = tmp_path / "checkpoint-010"
    other.mkdir()
    for file in checkpoint.iterdir():
        (other / file.name).write_bytes(file.read_bytes())
    result = inspect_run(tmp_path)
    assert result["recovery"]["candidate"] is None
    assert all(entry["status"] == "review_required" for entry in result["checkpoints"])


def test_empty_run_and_validation(tmp_path: Path) -> None:
    report = inspect_run(tmp_path)
    assert report["checkpoints"] == []
    assert report["metrics"]["global_step"] is None
    assert report["recovery"]["candidate_path"] is None
    assert "No checkpoint directories found." in render_dashboard(report)
    for invalid in (0, -1, 5001, True, 5.5):
        with pytest.raises(ValueError, match="history_limit"):
            inspect_run(tmp_path, history_limit=invalid)
    symlink = tmp_path / "symlink"
    symlink.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="not a symlink"):
        inspect_run(symlink)


def test_current_root_state_cannot_be_symlink(tmp_path: Path) -> None:
    checkpoint = _checkpoint(tmp_path, 5)
    (tmp_path / "trainer_state.json").symlink_to(checkpoint / "trainer_state.json")
    report = inspect_run(tmp_path)
    assert report["trainer_state_source"] == "checkpoint-5/trainer_state.json"
    assert report["warnings"]


def test_index_cannot_reference_optimizer_blob(tmp_path: Path) -> None:
    path = _checkpoint(tmp_path, 10)
    (path / "model.safetensors").unlink()
    _write_json(path / "model.safetensors.index.json", {"weight_map": {"weights": "optimizer.pt"}})
    assert inspect_run(tmp_path)["checkpoints"][0]["status"] == "invalid"


def test_conflicting_weight_layout_requires_review(tmp_path: Path) -> None:
    path = _checkpoint(tmp_path, 10)
    _write_json(path / "model.safetensors.index.json", {"weight_map": {"weights": "model-1.safetensors"}})
    (path / "model-1.safetensors").write_bytes(b"weights")
    report = inspect_run(tmp_path)
    assert report["checkpoints"][0]["status"] == "review_required"
    assert report["recovery"]["candidate"] is None
