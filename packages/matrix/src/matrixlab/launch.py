"""Build explicit, non-shell invocations of the compatible Matrix runtime launcher."""

from __future__ import annotations

import re
from pathlib import Path


def validate_image_reference(image: str) -> None:
    """Require an explicit tagged image or immutable SHA-256 digest, never embedded credentials."""
    if not isinstance(image, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._:/-]*(?:@sha256:[a-f0-9]{64})?", image):
        raise ValueError("image must be an explicit container image reference, without credentials or whitespace.")
    reference, separator, _ = image.partition("@sha256:")
    parts = reference.split("/")
    if any(not part or part in (".", "..") for part in parts):
        raise ValueError("image contains an invalid repository path.")
    tail = parts[-1]
    repo_name, tag_separator, tag = tail.partition(":")
    if not repo_name or (tag_separator and not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}", tag)):
        raise ValueError("image contains an invalid tag.")
    if not separator and (not tag_separator or tag == "latest"):
        raise ValueError("image must include an explicit non-latest tag or immutable sha256 digest.")


def build_launch_argv(
    *,
    method: str,
    config: Path,
    image: str,
    gpus: int,
    repo: Path,
    scratch: Path | None = None,
    env_file: Path | None = None,
    engine: str = "auto",
    execute: bool = False,
    overrides: tuple[str, ...] = (),
) -> list[str]:
    """Plan a local launcher invocation; require an explicit image and never auto-pull it."""
    if not isinstance(method, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]*(?:/[a-z0-9][a-z0-9_-]*)*", method):
        raise ValueError("method must be a training method such as sft or grpo/offline.")
    validate_image_reference(image)
    if type(gpus) is not int or gpus <= 0:
        raise ValueError("gpus must be a positive integer.")
    if engine not in ("auto", "docker", "podman") or type(execute) is not bool:
        raise ValueError("Unsupported engine or execution flag.")
    repo = repo.resolve(strict=True)
    config = config.resolve(strict=True)
    if not (repo / "halo").is_dir() or not (repo / "scripts/training").is_dir():
        raise ValueError("repo must point to a Matrix source checkout.")
    if not config.is_file() or config.suffix.lower() not in (".yaml", ".yml"):
        raise ValueError("config must point to a YAML file.")
    if scratch is not None and not scratch.is_dir():
        raise ValueError("scratch must point to an existing directory.")
    if env_file is not None and not env_file.is_file():
        raise ValueError("env_file must point to an existing file.")
    for item in overrides:
        if not isinstance(item, str) or not re.fullmatch(r"--[A-Za-z_][A-Za-z0-9_]*=[^\x00\r\n]*", item):
            raise ValueError("Each override must use --field=value form (no shell syntax or launcher flags).")
    argv = [
        "whitehalo",
        "launch",
        method,
        str(config),
        "--image",
        image,
        "--repo",
        str(repo),
        "--nproc",
        str(gpus),
        "--gpus",
        ",".join(str(index) for index in range(gpus)),
        "--engine",
        engine,
        "--scratch",
        str(scratch.resolve()) if scratch is not None else "auto",
        "--env-file",
        str(env_file.resolve()) if env_file is not None else "none",
        "--aws",
        "none",
        "--no-sys-ptrace",
        "--no-network-host",
    ]
    if not execute:
        argv.append("--dry-run")
    if overrides:
        argv += ["--", *overrides]
    return argv
