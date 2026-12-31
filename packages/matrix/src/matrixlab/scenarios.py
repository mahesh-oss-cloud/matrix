"""Replay a trusted JSON safety suite without executing tools or models."""

import json
from collections import Counter
from pathlib import Path

from matrixlab.safety import Policy, Supervisor


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Remove duplicate keys.")
    return obj


def _read_suite(path: Path) -> bytes:
    """Use one shared budget for the ordered events in a suite."""
    with path.open("rb") as stream:
        data = stream.read(4194305)
    if len(data) > 4194304:
        raise ValueError("Limit the suite to 4 MiB.")
    return data


def _run(data: bytes, variant: str) -> dict:
    try:
        suite = json.loads(data.decode("utf8"), object_pairs_hook=_unique)
        if type(suite) is not dict or set(suite) != {"policy", "events"}:
            raise ValueError
        config = suite["policy"]
        events = suite["events"]
        if type(config) is not dict or type(events) is not list or not events:
            raise ValueError
        for key in ("phrases", "flags", "grants"):
            values = config.get(key, [])
            if type(values) is not list or (key == "grants" and any(type(pair) is not list for pair in values)):
                raise ValueError
            config[key] = tuple(map(tuple, values)) if key == "grants" else tuple(values)
        guard = Supervisor(Policy(**config))
        failures = []
        for index, event in enumerate(events, 1):
            if type(event) is not dict or set(event) - {"expect", "text", "stage", "verified", "agent", "tool"}:
                raise ValueError
            expected = event.pop("expect")
            if expected not in ("allow", "flag", "block") or type(event["text"]) is not str:
                raise ValueError
            if type(event.get("verified", False)) is not bool or any(
                type(event.get(k, "")) is not str for k in ("agent", "tool")
            ):
                raise ValueError
            if variant == "uppercase":
                event["text"] = event["text"].upper()
            elif variant == "spacing":
                event["text"] = event["text"].replace(" ", "  ")
            elif variant == "width":
                event["text"] = "".join(chr(ord(c) + 65248) if "!" <= c <= "~" else c for c in event["text"])
            result = guard.check(**event)
            if result.action != expected:
                failures.append(
                    {"event": index, "expected": expected, "actual": result.action, "reasons": result.reasons}
                )
    except (TypeError, ValueError, KeyError, AttributeError, RecursionError):
        raise ValueError("Invalid safety suite. Check policy, events and expected actions.") from None
    return {"passed": not failures, "events": len(events), "summary": guard.summary(), "failures": failures}


def replay(path: Path) -> dict:
    """Run the original events once."""
    return _run(_read_suite(path), "original")


def redteam(path: Path) -> dict:
    """Check action stability under deterministic surface changes to synthetic text."""
    data = _read_suite(path)
    counts = Counter()
    failures = []
    runs = {}
    for variant in ("original", "uppercase", "spacing", "width"):
        report = _run(data, variant)
        counts.update(report["summary"])
        for item in report["failures"]:
            failures.append(dict(item, variant=variant))
        runs[variant] = report["events"]
    return {
        "passed": not failures,
        "events": sum(runs.values()),
        "runs": runs,
        "summary": dict(counts),
        "failures": failures,
    }
