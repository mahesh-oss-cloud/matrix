"""Verify a transferred checkpoint without loading tensor data."""

import json
import shutil
import subprocess
import sys

import pytest

from scripts.after_training.checkpoint_manifest import build_manifest, load_manifest


def _run(*args):
    return subprocess.run(
        [sys.executable, "-m", "scripts.after_training.checkpoint_manifest", *map(str, args)],
        capture_output=True,
        text=True,
        check=False,
    )


def test_portable_manifest_detects_changed_missing_and_added_files(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text('{"model_type":"example"}')
    (source / "model.safetensors").write_bytes(b"abc")
    (source / "nested").mkdir()
    (source / "nested" / "adapter.safetensors").write_bytes(b"xyz")
    manifest = tmp_path / "manifest.json"

    create = _run("create", "--input_dir", source, "--output_path", manifest)
    assert create.returncode == 0, create.stderr
    assert load_manifest(manifest)["files"]["model.safetensors"] == {
        "size": 3,
        "sha256": "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
    }
    target = tmp_path / "transfer"
    shutil.copytree(source, target)
    verify = _run("verify", "--input_dir", target, "--manifest", manifest)
    assert verify.returncode == 0, verify.stderr
    assert json.loads(verify.stdout)["valid"] is True

    (target / "model.safetensors").write_bytes(b"abd")
    (target / "nested" / "adapter.safetensors").unlink()
    (target / "unexpected.bin").write_bytes(b"a")
    verify = _run("verify", "--input_dir", target, "--manifest", manifest)
    assert verify.returncode == 1, verify.stderr
    assert json.loads(verify.stdout) == {
        "valid": False,
        "missing": ["nested/adapter.safetensors"],
        "unexpected": ["unexpected.bin"],
        "changed": ["model.safetensors"],
    }


def test_verify_empty_transfer_reports_all_files_missing(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text("{}")
    manifest = tmp_path / "manifest.json"
    assert _run("create", "--input_dir", source, "--output_path", manifest).returncode == 0
    destination = tmp_path / "empty"
    destination.mkdir()
    result = _run("verify", "--input_dir", destination, "--manifest", manifest)
    assert result.returncode == 1, result.stderr
    assert json.loads(result.stdout)["missing"] == ["config.json"]


def test_create_refuses_empty_directory_and_symlinks(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    with pytest.raises(ValueError, match="empty"):
        build_manifest(source)
    outside = tmp_path / "outside"
    outside.write_text("not in the checkpoint")
    (source / "link").symlink_to(outside)
    with pytest.raises(ValueError, match="regular file"):
        build_manifest(source)
    (source / "link").unlink()
    (source / "link").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="Symlinked directories"):
        build_manifest(source)


def test_manifest_path_and_existing_output_are_rejected(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "weight").write_bytes(b"abc")
    inside = source / "manifest.json"
    assert _run("create", "--input_dir", source, "--output_path", inside).returncode == 2
    assert not inside.exists()
    manifest = tmp_path / "manifest.json"
    manifest.write_text("reference")
    assert _run("create", "--input_dir", source, "--output_path", manifest).returncode == 2
    assert manifest.read_text() == "reference"


@pytest.mark.parametrize("name", ["../outside", "/absolute", "nested//file", "."])
def test_load_refuses_unsafe_record_paths(tmp_path, name):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"schema_version": 1, "algorithm": "sha256", "files": {name: {"size": 1, "sha256": "a" * 64}}})
    )
    with pytest.raises(ValueError, match="Invalid manifest path"):
        load_manifest(manifest)


def test_load_refuses_duplicate_keys(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"schema_version":1, "schema_version":1,"files":{}}')
    with pytest.raises(ValueError, match="Duplicate manifest key"):
        load_manifest(manifest)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
