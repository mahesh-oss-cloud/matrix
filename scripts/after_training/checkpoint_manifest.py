#!/usr/bin/env python
"""Create and verify portable SHA-256 manifests for completed checkpoint directories."""

import argparse
import hashlib
import json
import os
import stat
import tempfile
from pathlib import Path, PurePosixPath


def _raise_walk_error(error: OSError) -> None:
    raise error


def _file_record(path: Path) -> dict[str, int | str]:
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode):
        raise ValueError(f"Not a regular file: {path.name}")
    with path.open("rb") as stream:
        opened = os.fstat(stream.fileno())
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        after = os.fstat(stream.fileno())
    current = path.lstat()
    if not all(
        os.path.samestat(before, item)
        and (before.st_size, before.st_mtime_ns, before.st_ctime_ns)
        == (item.st_size, item.st_mtime_ns, item.st_ctime_ns)
        for item in (opened, after, current)
    ):
        raise ValueError(f"File changed while hashing: {path.name}. Stop the writer and retry.")
    return {"size": before.st_size, "sha256": digest}


def build_manifest(directory: Path, *, allow_empty: bool = False) -> dict:
    """Hash regular files without loading model tensors or following symlinks."""
    if not directory.is_dir():
        raise ValueError(f"Checkpoint directory not found: {directory}")
    records = {}
    for base, dirs, files in os.walk(directory, onerror=_raise_walk_error):
        for name in dirs:
            if (Path(base) / name).is_symlink():
                raise ValueError(f"Symlinked directories are not supported: {name}")
        for name in files:
            path = Path(base) / name
            records[path.relative_to(directory).as_posix()] = _file_record(path)
    if not records and not allow_empty:
        raise ValueError("Checkpoint directory is empty.")
    return {"schema_version": 1, "algorithm": "sha256", "files": records}


def _unique_json_object(pairs: list) -> dict:
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"Duplicate manifest key: {name}")
        result[name] = value
    return result


def load_manifest(path: Path) -> dict:
    """Read a versioned manifest, rejecting malformed entries and unsafe path names."""
    manifest = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_json_object)
    if not isinstance(manifest, dict) or type(manifest.get("schema_version")) is not int:
        raise ValueError("Invalid manifest schema.")
    if manifest["schema_version"] != 1 or manifest.get("algorithm") != "sha256":
        raise ValueError("Unsupported manifest schema or algorithm.")
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("Manifest must contain at least one file.")
    for name, record in files.items():
        relative = PurePosixPath(name)
        if relative.is_absolute() or ".." in relative.parts or relative.as_posix() != name or name == ".":
            raise ValueError(f"Invalid manifest path: {name}")
        if not isinstance(record, dict) or set(record) != {"size", "sha256"}:
            raise ValueError(f"Invalid manifest record: {name}")
        size, digest = record["size"], record["sha256"]
        if (
            type(size) is not int
            or size < 0
            or not isinstance(digest, str)
            or len(digest) != 64
            or any(char not in "0123456789abcdef" for char in digest)
        ):
            raise ValueError(f"Invalid manifest record: {name}")
    return manifest


def _write_manifest(path: Path, manifest: dict) -> None:
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(manifest, stream, indent=2, sort_keys=True)
            stream.write("\n")
        # Publish the full manifest at once without replacing an existing reference.
        os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def compare_manifests(expected: dict, actual: dict) -> dict:
    """Return the missing, unexpected and byte-changed files in an artifact."""
    old, new = expected["files"], actual["files"]
    missing = sorted(old.keys() - new.keys())
    unexpected = sorted(new.keys() - old.keys())
    changed = sorted(name for name in old.keys() & new.keys() if old[name] != new[name])
    return {
        "valid": not (missing or unexpected or changed),
        "missing": missing,
        "unexpected": unexpected,
        "changed": changed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("create", help="Hash a checkpoint before copying it")
    verify = commands.add_parser("verify", help="Verify the destination against a trusted manifest")
    create.add_argument("--output_path", type=Path, required=True)
    verify.add_argument("--manifest", type=Path, required=True)
    for command in (create, verify):
        command.add_argument("--input_dir", type=Path, required=True)
    args = parser.parse_args()
    directory = args.input_dir.resolve()
    manifest_path = (args.output_path if args.command == "create" else args.manifest).resolve()
    if manifest_path.is_relative_to(directory):
        parser.error("The manifest must live outside the checkpoint directory.")
    try:
        if args.command == "create":
            if manifest_path.exists():
                raise ValueError("Manifest already exists; choose a new output path.")
            _write_manifest(manifest_path, build_manifest(directory))
            print(f"Manifest created: {manifest_path.name}")
            return 0
        expected = load_manifest(manifest_path)
        report = compare_manifests(expected, build_manifest(directory, allow_empty=True))
        print(json.dumps(report, indent=2))
        return 0 if report["valid"] else 1
    except (OSError, ValueError, RecursionError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
