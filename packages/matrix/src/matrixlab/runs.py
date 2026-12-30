"""Read-only local checkpoint inspection and offline training dashboards."""

from __future__ import annotations

import html
import json
import math
import os
import re
import stat
from collections import deque
from pathlib import Path, PurePosixPath
from typing import Any

_CHECKPOINT = re.compile(r"checkpoint-([0-9]+)")
_STATE = "trainer_state.json"
_STATE_LIMIT = 64 * 1024 * 1024
_MAX_HISTORY = 5000
_MAX_FILES = 100_000
_CHART_METRICS = ("loss", "eval_loss", "reward", "eval_reward", "reward/objective", "learning_rate", "grad_norm")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON object key")
        result[key] = value
    return result


def _read_object(path: Path) -> dict[str, Any]:
    """Parse bounded local JSON without following a symlink at the file itself."""
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_size > _STATE_LIMIT:
        raise ValueError("Expected a regular JSON file within the size limit")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        opened = os.fstat(stream.fileno())
        if not os.path.samestat(info, opened) or not stat.S_ISREG(opened.st_mode):
            raise ValueError("JSON file changed while opening")
        data = stream.read(_STATE_LIMIT + 1)
        after = os.fstat(stream.fileno())
    if len(data) > _STATE_LIMIT or (opened.st_size, opened.st_mtime_ns, opened.st_ctime_ns) != (
        after.st_size,
        after.st_mtime_ns,
        after.st_ctime_ns,
    ):
        raise ValueError("JSON file exceeded its size limit or changed while reading")
    current = path.lstat()
    if not os.path.samestat(after, current) or (after.st_size, after.st_mtime_ns, after.st_ctime_ns) != (
        current.st_size,
        current.st_mtime_ns,
        current.st_ctime_ns,
    ):
        raise ValueError("JSON file was replaced while reading")
    parsed = json.loads(data, object_pairs_hook=_unique_object)
    if not isinstance(parsed, dict):
        raise ValueError("Expected a JSON object")
    return parsed


def _step(value: Any) -> bool:
    return type(value) is int and 0 <= value <= 10**15


def _finite(value: Any) -> bool:
    if type(value) is int:
        return -(10**308) <= value <= 10**308
    return type(value) is float and math.isfinite(value)


def _read_state(path: Path, expected_step: int | None = None) -> dict[str, Any]:
    state = _read_object(path)
    step = state.get("global_step")
    if not _step(step) or (expected_step is not None and step != expected_step):
        raise ValueError("Trainer state's global_step is invalid or disagrees with the checkpoint name")
    history = state.get("log_history", [])
    if not isinstance(history, list):
        raise ValueError("Trainer state's log_history is not an array")
    if any(
        not isinstance(row, dict) or ("step" in row and (not _step(row["step"]) or row["step"] > step))
        for row in history
    ):
        raise ValueError("Trainer state's log_history contains invalid entries or steps")
    return state


def _raise_walk_error(error: OSError) -> None:
    raise error


def _inventory(directory: Path) -> dict[str, int]:
    """List local regular files and sizes; refuse links and special files."""
    if not stat.S_ISDIR(directory.lstat().st_mode):
        raise ValueError("Checkpoint is not a regular directory")
    records: dict[str, int] = {}
    entries_seen = 0
    for base, dirs, files in os.walk(directory, onerror=_raise_walk_error):
        entries_seen += len(dirs) + len(files)
        if entries_seen > _MAX_FILES:
            raise ValueError("Checkpoint exceeds the inventory entry limit")
        for name in dirs:
            if not stat.S_ISDIR((Path(base) / name).lstat().st_mode):
                raise ValueError("Checkpoint contains a symlinked or special directory")
        for name in files:
            path = Path(base) / name
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("Checkpoint contains a symlink or special file")
            records[path.relative_to(directory).as_posix()] = info.st_size
    return records


def _safe_relative_path(name: Any) -> bool:
    if not isinstance(name, str) or not name or "\\" in name or "\x00" in name or ":" in name:
        return False
    path = PurePosixPath(name)
    return not path.is_absolute() and ".." not in path.parts and name != "." and path.as_posix() == name


def _weight_layout(directory: Path, files: dict[str, int]) -> tuple[str, list[str]]:
    """Identify common HF layouts; partial and unrecognized layouts need review."""
    if "adapter_config.json" in files:
        _read_object(directory / "adapter_config.json")
        if any(files.get(name, 0) > 0 for name in ("adapter_model.safetensors", "adapter_model.bin")):
            return "adapter", []
        return "adapter", ["Adapter weights absent or empty"]

    for name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        if name not in files:
            continue
        data = _read_object(directory / name)
        weights = data.get("weight_map")
        if (
            not isinstance(weights, dict)
            or not weights
            or any(not key or not _safe_relative_path(value) for key, value in weights.items())
        ):
            raise ValueError("Model index has an invalid weight_map")
        shards = set(weights.values())
        suffix = ".safetensors" if name == "model.safetensors.index.json" else ".bin"
        if any(not shard.endswith(suffix) for shard in shards):
            raise ValueError("Model index references a file outside its weight format")
        if any(other in files for other in ("model.safetensors", "pytorch_model.bin")) or all(
            other in files for other in ("model.safetensors.index.json", "pytorch_model.bin.index.json")
        ):
            return "indexed", ["Conflicting whole-model and index weight layouts need review"]
        if any(not files.get(shard, 0) for shard in shards):
            return "indexed", [
                "Indexed shards are missing or empty; per-node pipeline saves require review across all nodes"
            ]
        metadata = data.get("metadata", {})
        if not isinstance(metadata, dict):
            raise ValueError("Model index metadata is not an object")
        if metadata.get("format") == "ep_sharded":
            return "ep_sharded", ["Expert-parallel shards require the engine's merge/resume procedure"]
        return "indexed", []

    if any(files.get(name, 0) > 0 for name in ("model.safetensors", "pytorch_model.bin")):
        return "whole_model", []
    return "unknown", ["No recognized nonempty model or adapter weights; verify this layout with the trainer"]


def _resume_evidence(files: dict[str, int]) -> tuple[str, list[str]]:
    shards = [name for name in files if re.fullmatch(r"optimizer_shard_[0-9]+\.pt", name)]
    optimizer = "missing"
    if shards or "optimizer_meta.pt" in files:
        if shards and all(files[name] > 0 for name in shards) and files.get("optimizer_meta.pt", 0) > 0:
            optimizer = "sharded"
        else:
            optimizer = "partial_shards"
    elif any(files.get(name, 0) > 0 for name in ("optimizer.pt", "optimizer.bin")):
        optimizer = "replicated"

    missing = []
    if optimizer not in ("sharded", "replicated"):
        missing.append("Nonempty optimizer state and, for sharded saves, metadata not established")
    if not files.get("scheduler.pt", 0):
        missing.append("Scheduler state missing or empty")
    if not any(size > 0 and re.fullmatch(r"rng_state(?:_[0-9]+)?\.pth", name) for name, size in files.items()):
        missing.append("RNG state missing or empty")
    return optimizer, missing


def _inspect_checkpoint(directory: Path, step: int) -> tuple[dict[str, Any], dict[str, Any] | None]:
    result: dict[str, Any] = {
        "name": directory.name,
        "step": step,
        "status": "invalid",
        "weight_layout": None,
        "optimizer": None,
        "resume_evidence_present": False,
        "notes": [],
    }
    state = None
    try:
        files = _inventory(directory)
        if _STATE not in files or ".trainer_state.json.uncommitted" in files:
            result.update(status="incomplete", notes=["Trainer completion marker not published"])
            return result, None
        state = _read_state(directory / _STATE, step)
        layout, issues = _weight_layout(directory, files)
        if "config.json" in files:
            _read_object(directory / "config.json")
        optimizer, missing = _resume_evidence(files)
        result.update(
            status="review_required" if issues else "complete",
            weight_layout=layout,
            optimizer=optimizer,
            resume_evidence_present=not issues and not missing,
            notes=issues + missing,
        )
    except (OSError, ValueError, RecursionError):
        # Invalid file names, JSON keys or other contents may be private; do not echo them.
        result["notes"] = ["Checkpoint files or trainer metadata are invalid, unreadable or changed during inspection"]
        return result, None
    return result, state


def _metric_history(state: dict[str, Any] | None, limit: int) -> dict[str, Any]:
    if state is None:
        return {
            "global_step": None,
            "max_steps": None,
            "epoch": None,
            "history": [],
            "history_truncated": False,
            "latest_metrics": {},
            "ignored_nonfinite_metrics": 0,
        }
    history = state.get("log_history", [])
    latest: dict[str, Any] = {}
    rows: deque[dict[str, Any]] = deque(maxlen=limit)
    row_count = 0
    rejected = 0
    for row in history:
        step = row.get("step", state["global_step"])
        metrics: dict[str, int | float] = {}
        for name, value in row.items():
            if name in ("step", "epoch") or not name:
                continue
            if _finite(value):
                metrics[name] = value
                previous = latest.get(name)
                if previous is None or step >= previous["step"]:
                    latest[name] = {"step": step, "value": value}
            elif type(value) in (float, int):
                rejected += 1
        if metrics:
            row_count += 1
            rows.append({"step": step, "metrics": metrics})
    max_steps = state.get("max_steps")
    epoch = state.get("epoch")
    return {
        "global_step": state["global_step"],
        "max_steps": max_steps if _step(max_steps) else None,
        "epoch": epoch if _finite(epoch) else None,
        "history": list(rows),
        "history_truncated": row_count > limit,
        "latest_metrics": latest,
        "ignored_nonfinite_metrics": rejected,
    }


def inspect_run(output_dir: str | Path, *, history_limit: int = 250) -> dict[str, Any]:
    """Inspect a quiescent local run without changing files, unpickling state or loading weights.

    A recovery candidate has known local weight layout, published matching trainer state
    and some optimizer, scheduler and RNG evidence. Exact resume remains unverified.
    """
    if type(history_limit) is not int or not 1 <= history_limit <= _MAX_HISTORY:
        raise ValueError(f"history_limit must be an integer from 1 through {_MAX_HISTORY}")
    directory = Path(output_dir).expanduser().absolute()
    if not stat.S_ISDIR(directory.lstat().st_mode):
        raise ValueError("Output directory must be a regular directory, not a symlink")

    checkpoints = []
    latest_state: tuple[int, str, dict[str, Any]] | None = None
    warnings = []
    for child in directory.iterdir():
        match = _CHECKPOINT.fullmatch(child.name)
        if match is None:
            continue
        if len(match[1]) > 16 or not _step(step := int(match[1])):
            warnings.append("Ignored a checkpoint name with an out-of-range step")
            continue
        result, state = _inspect_checkpoint(child, step)
        checkpoints.append(result)
        if state is not None and (latest_state is None or (step, child.name) > latest_state[:2]):
            latest_state = (step, child.name, state)
    checkpoints.sort(key=lambda item: (item["step"], item["name"]))

    by_step: dict[int, list[dict[str, Any]]] = {}
    for checkpoint in checkpoints:
        by_step.setdefault(checkpoint["step"], []).append(checkpoint)
    for duplicates in by_step.values():
        if len(duplicates) > 1:
            for result in duplicates:
                if result["status"] == "complete":
                    result["status"] = "review_required"
                result["resume_evidence_present"] = False
                result["notes"].append("Ambiguous checkpoint names for the same step")
    state = latest_state[2] if latest_state is not None else None
    source = str(Path(latest_state[1]) / _STATE) if latest_state is not None else None
    if os.path.lexists(directory / _STATE):
        try:
            root_state = _read_state(directory / _STATE)
            if state is None or root_state["global_step"] >= state["global_step"]:
                state, source = root_state, _STATE
            else:
                warnings.append("Ignored a root trainer state older than a checkpoint")
        except (OSError, ValueError, RecursionError):
            warnings.append("Root trainer state is invalid, unreadable or changed during inspection")

    complete = [item for item in checkpoints if item["status"] == "complete"]
    latest_complete = complete[-1]["name"] if complete else None
    # Never silently select an older checkpoint if a newer step needs manual review.
    # Surface the newest structurally complete checkpoint, and leave rollback to the operator.
    candidate = complete[-1] if complete and complete[-1]["resume_evidence_present"] else None
    if candidate is not None and any(
        item["step"] > candidate["step"] and item["status"] != "incomplete" for item in checkpoints
    ):
        candidate = None
    candidate_name = candidate["name"] if candidate else None
    recovery_notes = [
        "Run is not launched or modified; local file presence does not prove tensor integrity or exact resume.",
        "Verify the trusted checkpoint manifest, original recipe, model revision, optimizer and topology on every rank.",
        "Keep allow_optimizer_warm_restart: false and inspect engine diagnostics; some layouts or model-only saves can still warm restart.",
    ]
    if candidate_name is None:
        recovery_notes.append(
            "No unambiguous candidate with local resume-state evidence; manual checkpoint review is required."
        )
    return {
        "schema_version": 1,
        "output_dir": str(directory),
        "checkpoints": checkpoints,
        "trainer_state_source": source,
        "metrics": _metric_history(state, history_limit),
        "warnings": warnings,
        "recovery": {
            "status": "review_required" if candidate_name else "manual_review_required",
            "latest_complete": latest_complete,
            "candidate": candidate_name,
            "candidate_path": str(directory / candidate_name) if candidate_name else None,
            "exact_resume_verified": False,
            "notes": recovery_notes,
        },
    }


def _display(value: Any) -> str:
    if value is None:
        return "—"
    if type(value) is float:
        return f"{value:.6g}"
    return html.escape(str(value), quote=True)


def _sparkline(history: list[dict[str, Any]], metric: str) -> str:
    values = [row["metrics"][metric] for row in history if metric in row["metrics"]]
    if len(values) < 2:
        return '<p class="muted">Not enough logged observations for a trend.</p>'
    # Normalize before subtraction to avoid overflow from opposite-signed finite floats.
    scale = max(abs(value) for value in values) or 1
    normalized = [value / scale for value in values]
    low, high = min(normalized), max(normalized)
    points = " ".join(
        f"{5 + 250 * i / (len(values) - 1):.2f},{55 - 50 * ((value - low) / (high - low) if high != low else 0.5):.2f}"
        for i, value in enumerate(normalized)
    )
    return (
        '<svg viewBox="0 0 260 65" role="img" aria-label="Trend of logged observations">'
        f'<polyline points="{points}" fill="none" stroke="currentColor" stroke-width="2.2" '
        'stroke-linejoin="round" stroke-linecap="round"/></svg>'
        f'<p class="muted">{len(values)} observations · min {_display(min(values))} · max {_display(max(values))}</p>'
    )


def render_dashboard(report: dict[str, Any]) -> str:
    """Render an escaped, standalone HTML snapshot with no scripts or network resources."""
    metrics = report["metrics"]
    recovery = report["recovery"]
    latest = metrics["latest_metrics"]
    charts = []
    for metric in _CHART_METRICS:
        if metric in latest:
            charts.append(
                f'<section class="chart"><h3>{_display(metric)}</h3>'
                f"<strong>{_display(latest[metric]['value'])}</strong>"
                f"<small> at step {_display(latest[metric]['step'])}</small>"
                f"{_sparkline(metrics['history'], metric)}</section>"
            )
    chart_html = "".join(charts) or '<p class="muted">No headline metrics logged yet.</p>'
    checkpoint_rows = (
        "".join(
            f"<tr><td>{_display(item['name'])}</td><td>{_display(item['status'])}</td>"
            f"<td>{_display(item['weight_layout'])}</td><td>{_display(item['optimizer'])}</td>"
            f"<td>{_display('; '.join(item['notes']) or 'Local checks passed')}</td></tr>"
            for item in reversed(report["checkpoints"])
        )
        or '<tr><td colspan="5">No checkpoint directories found.</td></tr>'
    )
    metric_rows = (
        "".join(
            f"<tr><td>{_display(name)}</td><td>{_display(value['step'])}</td><td>{_display(value['value'])}</td></tr>"
            for name, value in sorted(latest.items())
        )
        or '<tr><td colspan="3">No numerical metrics logged.</td></tr>'
    )
    notes = "".join(f"<li>{_display(note)}</li>" for note in recovery["notes"] + report["warnings"])
    history_note = (
        "Showing the trailing logged observations." if metrics["history_truncated"] else "Showing logged observations."
    )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Matrix · Training dashboard</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#f4f6fa;color:#172336;font:15px/1.5 system-ui,sans-serif}}
main{{max-width:1180px;margin:auto;padding:36px 24px 60px}}h1,h2,h3,p{{margin:0 0 12px}}
header{{border-bottom:1px solid #cdd4df;padding-bottom:18px;margin-bottom:22px}}h1{{font-size:2rem}}
h2{{font-size:1.25rem;margin:8px 0 14px}}h3{{font-size:.9rem;color:#475569}}.muted,small{{color:#53637a}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:14px}}
section{{background:#fff;border:1px solid #d8e0ec;border-radius:12px;padding:18px;margin-bottom:18px}}
.grid section{{margin:0}}.chart strong,.stat strong{{font-size:1.6rem;font-variant-numeric:tabular-nums}}
.chart svg{{display:block;color:#2864dc;width:100%;margin-top:12px;height:65px}}
.table-scroll{{overflow:auto}}table{{width:100%;border-collapse:collapse;min-width:480px}}
thead{{background:#edf2f8}}td,th{{padding:10px 12px;text-align:left;border-bottom:1px solid #e0e7ef;overflow-wrap:anywhere}}
.path{{overflow-wrap:anywhere}}.review{{border-left:4px solid #a16207;background:#fffbeb}}
@media (prefers-color-scheme:dark){{body{{background:#101827;color:#f0f4fb}}section{{background:#182337;border-color:#35445c}}.review{{background:#302719}}.muted,small,h3{{color:#b7c5d8}}thead{{background:#243249}}td,th{{border-color:#35445c}}.chart svg{{color:#78a4ff}}}}
</style></head>
<body><main>
<header><h1>Matrix · Training dashboard</h1><p class="path muted">{_display(report["output_dir"])}</p>
<p class="muted">Read-only local snapshot · checkpoint-based metrics, not live GPU telemetry</p></header>
<div class="grid"><section class="stat"><h3>Training step</h3><strong>{_display(metrics["global_step"])}</strong>
<p>of {_display(metrics["max_steps"])}</p></section>
<section class="stat"><h3>Epoch</h3><strong>{_display(metrics["epoch"])}</strong></section>
<section class="stat"><h3>Checkpoints</h3><strong>{len(report["checkpoints"])}</strong>
<p>Latest locally complete: {_display(recovery["latest_complete"])}</p></section></div>
<section class="review"><h2>Recovery — manual review required</h2>
<p>Candidate: <strong>{_display(recovery["candidate"] or "None established")}</strong></p><ul>{notes}</ul></section>
<h2>Training metrics</h2><p class="muted">{history_note} {metrics["ignored_nonfinite_metrics"]} nonfinite or out-of-range metrics omitted.</p>
<div class="grid">{chart_html}</div>
<section><h2>Checkpoint inventory</h2><div class="table-scroll"><table>
<thead><tr><th>Checkpoint</th><th>Local status</th><th>Weight layout</th><th>Optimizer</th><th>Notes</th></tr></thead>
<tbody>{checkpoint_rows}</tbody></table></div></section>
<section><h2>Latest numerical metrics</h2><div class="table-scroll"><table>
<thead><tr><th>Metric</th><th>Step</th><th>Value</th></tr></thead><tbody>{metric_rows}</tbody></table></div></section>
<p class="muted">Trainer state source: {_display(report["trainer_state_source"])}</p>
</main></body></html>
"""
