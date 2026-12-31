"""Replay a trusted JSON safety suite without executing tools or models."""

import json
from pathlib import Path

from matrixlab.safety import Policy, Supervisor


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Remove duplicate keys.")
    return obj


def replay(path: Path) -> dict:
    """Use one shared budget for the ordered events in a suite."""
    with path.open("rb") as stream:
        data = stream.read(4194305)
    if len(data) > 4194304:
        raise ValueError("Limit the suite to 4 MiB.")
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
            result = guard.check(**event)
            if result.action != expected:
                failures.append(
                    {"event": index, "expected": expected, "actual": result.action, "reasons": result.reasons}
                )
    except (TypeError, ValueError, KeyError, AttributeError, RecursionError):
        raise ValueError("Invalid safety suite. Check policy, events and expected actions.") from None
    return {"passed": not failures, "events": len(events), "summary": guard.summary(), "failures": failures}
