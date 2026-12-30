"""Read NVIDIA GPU capacity and free memory without importing CUDA or PyTorch."""

from __future__ import annotations

import csv
import shutil
import subprocess
from typing import Any


def parse_gpu_inventory(output: str) -> list[dict[str, Any]]:
    """Parse NVIDIA's no-header, no-units CSV; refuse ambiguous or invalid device readings."""
    devices = []
    seen = set()
    try:
        rows = list(csv.reader(output.splitlines(), strict=True))
    except csv.Error as exc:
        raise ValueError("Malformed nvidia-smi CSV output.") from exc
    for row in rows:
        if not row:
            continue
        if len(row) != 4:
            raise ValueError("Unexpected nvidia-smi CSV columns.")
        index, name, total, free = (field.strip() for field in row)
        if not (index.isdecimal() and total.isdecimal() and free.isdecimal() and name):
            raise ValueError("nvidia-smi did not return numeric GPU memory readings.")
        device_index, total_mib, free_mib = int(index), int(total), int(free)
        if device_index in seen or total_mib == 0 or free_mib > total_mib:
            raise ValueError("Inconsistent GPU inventory.")
        seen.add(device_index)
        devices.append({"index": device_index, "name": name, "total_mib": total_mib, "free_mib": free_mib})
    if not devices:
        raise ValueError("No GPUs were found in nvidia-smi output.")
    return sorted(devices, key=lambda device: device["index"])


def probe_gpus() -> list[dict[str, Any]]:
    """Return current visible NVIDIA devices or raise when the driver query is unavailable."""
    executable = shutil.which("nvidia-smi")
    if executable is None:
        raise ValueError("nvidia-smi is unavailable; provide GPU memory capacity manually.")
    try:
        result = subprocess.run(
            [executable, "--query-gpu=index,name,memory.total,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError(
            "nvidia-smi failed or timed out; check the NVIDIA driver or provide capacity manually."
        ) from exc
    return parse_gpu_inventory(result.stdout)
