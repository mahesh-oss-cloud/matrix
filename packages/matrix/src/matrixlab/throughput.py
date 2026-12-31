"""Compare median per-GPU wall-clock rates on matched training workloads."""

import json
import math
from pathlib import Path
from statistics import median


def compare_throughput(path: Path) -> dict:
    """Read three matched series of steady-state wall times, in seconds."""
    with path.open("rb") as stream:
        raw = stream.read(1048577)
    if len(raw) > 1048576:
        raise ValueError("Limit the benchmark report to 1 MiB.")
    try:
        rows = json.loads(raw.decode("utf-8"))
        if not isinstance(rows, list) or len(rows) != 3:
            raise ValueError
        rates = {}
        versions = {}
        reference = None
        for row in rows:
            engine = row["engine"]
            version = row["version"]
            spec = row["workload"]
            times = row["seconds"]
            if (
                engine not in ("matrix", "trl", "megatron_bridge")
                or engine in rates
                or type(version) is not str
                or not version.strip()
            ):
                raise ValueError
            if not isinstance(spec, dict) or any(
                type(spec[k]) is not str or not spec[k].strip()
                for k in ("model", "data", "precision", "gpu", "method", "packing")
            ):
                raise ValueError
            if any(
                type(spec[k]) is not int or not 0 < spec[k] <= 2**53
                for k in ("gpus", "sequence", "global_batch", "tokens", "warmup_steps")
            ):
                raise ValueError
            if reference is not None and reference != spec:
                raise ValueError
            reference = spec
            if (
                type(times) is not list
                or len(times) < 3
                or any(type(t) not in (int, float) or not 1e-9 <= t <= 1e10 or not math.isfinite(t) for t in times)
            ):
                raise ValueError
            rates[engine] = spec["tokens"] / median(times) / spec["gpus"]
            versions[engine] = version
    except (KeyError, TypeError, ValueError, RecursionError, OverflowError):
        raise ValueError(
            "Supply three distinct engines with matching workloads and at least three positive timings each."
        ) from None
    return {
        "workload": reference,
        "versions": versions,
        "tokens_per_second_per_gpu": rates,
        "matrix_over": {engine: rates["matrix"] / rate for engine, rate in rates.items() if engine != "matrix"},
    }
