"""Offline evaluation of saved text predictions and paired benchmark comparisons."""

from __future__ import annotations

import hashlib
import json
import math
import random
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from typing import NotRequired, TypedDict, cast

MAX_LINE_BYTES = 1024 * 1024
MAX_DATASET_BYTES = 64 * 1024 * 1024
MAX_ROWS = 100_000
MAX_JSON_DEPTH = 16
MAX_BOOTSTRAP_SAMPLES = 10_000
MAX_BOOTSTRAP_DRAWS = 20_000_000
MIN_BOOTSTRAP_SAMPLES = 100
METRIC_SPEC = "nfkc-casefold-whitespace-v1"


class EvaluationError(ValueError):
    """Invalid evaluation data, pairing or bootstrap settings."""


class Metrics(TypedDict):
    exact_match: float
    token_f1: float


class BenchmarkSummary(TypedDict):
    row_count: int
    sha256: str
    metrics: Metrics


class ConfidenceIntervals(TypedDict):
    exact_match: list[float]
    token_f1: list[float]


class BootstrapReport(TypedDict):
    samples: int
    seed: int
    confidence_level: float
    method: str
    intervals: ConfidenceIntervals


class EvaluationReport(BenchmarkSummary):
    schema_version: int
    metric_spec: str
    unicode_version: str
    bootstrap: NotRequired[BootstrapReport]


class RegressionCheck(TypedDict):
    passed: bool
    max_regressions: int
    regressed: int
    improved: int
    unchanged: int
    candidate_lines: list[int]


class ComparisonReport(TypedDict):
    regression_check: NotRequired[RegressionCheck]
    schema_version: int
    metric_spec: str
    unicode_version: str
    row_count: int
    baseline: BenchmarkSummary
    candidate: BenchmarkSummary
    delta: Metrics
    bootstrap: NotRequired[BootstrapReport]


@dataclass(frozen=True, slots=True)
class _Score:
    exact_match: float
    token_f1: float


@dataclass(frozen=True, slots=True)
class _Row:
    reference: str
    score: _Score


@dataclass(frozen=True, slots=True)
class _Dataset:
    sha256: str
    rows: dict[str, _Row]


def normalize_answer(value: str) -> str:
    """Apply Unicode NFKC, casefold and whitespace collapse; preserve punctuation."""
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def score_answer(reference: str, prediction: str) -> Metrics:
    """Return normalized exact match and multiset whitespace-token F1 in [0, 1]."""
    ref = normalize_answer(reference)
    pred = normalize_answer(prediction)
    ref_tokens = ref.split()
    pred_tokens = pred.split()
    total = len(ref_tokens) + len(pred_tokens)
    overlap = sum((Counter(ref_tokens) & Counter(pred_tokens)).values())
    return {
        "exact_match": float(ref == pred),
        "token_f1": 2 * overlap / total if total else 1.0,
    }


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise EvaluationError("duplicate JSON object key")
        obj[key] = value
    return obj


def _reject_nonfinite(_: str) -> object:
    raise EvaluationError("non-finite JSON constant")


def _validate_json_depth(raw: bytes, prefix: str) -> None:
    # Most records need no Python-level scan.
    if raw.count(b"{") + raw.count(b"[") <= MAX_JSON_DEPTH:
        return
    depth = 0
    quoted = escaped = False
    for byte in raw:
        if quoted:
            if escaped:
                escaped = False
            elif byte == 92:
                escaped = True
            elif byte == 34:
                quoted = False
        elif byte == 34:
            quoted = True
        elif byte in (91, 123):
            depth += 1
            if depth > MAX_JSON_DEPTH:
                raise EvaluationError(f"{prefix}: JSON nesting exceeds {MAX_JSON_DEPTH} levels")
        elif byte in (93, 125):
            depth -= 1
            if depth < 0:
                return


def _parse_row(raw: bytes, prefix: str) -> tuple[str, _Row]:
    _validate_json_depth(raw, prefix)
    try:
        record: object = json.loads(
            raw.decode("utf-8"), object_pairs_hook=_reject_duplicate_keys, parse_constant=_reject_nonfinite
        )
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
        raise EvaluationError(f"{prefix}: malformed UTF-8 JSON record") from None
    except EvaluationError as exc:
        raise EvaluationError(f"{prefix}: {exc}") from None
    except ValueError:
        raise EvaluationError(f"{prefix}: malformed JSON record") from None

    if not isinstance(record, dict) or set(record) != {"id", "reference", "prediction"}:
        raise EvaluationError(f"{prefix}: expected exactly the keys id, reference, prediction")
    fields = cast(dict[str, object], record)
    row_id, reference, prediction = fields["id"], fields["reference"], fields["prediction"]
    if not isinstance(row_id, str) or not isinstance(reference, str) or not isinstance(prediction, str):
        raise EvaluationError(f"{prefix}: id, reference and prediction must be strings")
    if not row_id or row_id != row_id.strip() or any(unicodedata.category(c) == "Cc" for c in row_id):
        raise EvaluationError(f"{prefix}: id must be non-blank, trimmed and free of control characters")
    try:
        for value in (row_id, reference, prediction):
            value.encode("utf-8")
    except UnicodeEncodeError:
        raise EvaluationError(f"{prefix}: strings must contain valid Unicode scalar values") from None
    metrics = score_answer(reference, prediction)
    return row_id, _Row(reference=reference, score=_Score(**metrics))


def _load_dataset(path: str | Path, role: str) -> _Dataset:
    source = Path(path)
    if not source.is_file():
        raise EvaluationError(f"{role}: expected a regular local JSONL file")
    rows: dict[str, _Row] = {}
    digest = hashlib.sha256()
    total_bytes = 0
    with source.open("rb") as stream:
        line_number = 0
        while raw := stream.readline(MAX_LINE_BYTES + 1):
            line_number += 1
            prefix = f"{role} line {line_number}"
            total_bytes += len(raw)
            if len(raw) > MAX_LINE_BYTES:
                raise EvaluationError(f"{prefix}: exceeds {MAX_LINE_BYTES}-byte line limit")
            if total_bytes > MAX_DATASET_BYTES:
                raise EvaluationError(f"{prefix}: exceeds {MAX_DATASET_BYTES}-byte dataset limit")
            if line_number > MAX_ROWS:
                raise EvaluationError(f"{prefix}: exceeds {MAX_ROWS}-row dataset limit")
            row_id, row = _parse_row(raw, prefix)
            if row_id in rows:
                raise EvaluationError(f"{prefix}: duplicate id")
            digest.update(raw)
            rows[row_id] = row
    if not rows:
        raise EvaluationError(f"{role}: dataset is empty")
    return _Dataset(digest.hexdigest(), rows)


def _mean(scores: list[_Score]) -> Metrics:
    return {
        "exact_match": fmean(row.exact_match for row in scores),
        "token_f1": fmean(row.token_f1 for row in scores),
    }


def _ordered_scores(dataset: _Dataset) -> list[_Score]:
    return [dataset.rows[row_id].score for row_id in sorted(dataset.rows)]


def _summary(dataset: _Dataset, scores: list[_Score]) -> BenchmarkSummary:
    return {"sha256": dataset.sha256, "row_count": len(scores), "metrics": _mean(scores)}


def _validate_bootstrap_settings(samples: int, seed: int) -> None:
    if type(samples) is not int or (samples != 0 and not MIN_BOOTSTRAP_SAMPLES <= samples <= MAX_BOOTSTRAP_SAMPLES):
        raise EvaluationError(
            f"bootstrap_samples must be 0 or an integer in [{MIN_BOOTSTRAP_SAMPLES}, {MAX_BOOTSTRAP_SAMPLES}]"
        )
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise EvaluationError("seed must be an unsigned 64-bit integer")


def _percentile(sorted_samples: list[float], probability: float) -> float:
    position = probability * (len(sorted_samples) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    return sorted_samples[lower] + (position - lower) * (sorted_samples[upper] - sorted_samples[lower])


def _interval(samples: list[float]) -> list[float]:
    samples.sort()
    return [_percentile(samples, 0.025), _percentile(samples, 0.975)]


def _bootstrap(scores: list[_Score], samples: int, seed: int) -> BootstrapReport:
    row_count = len(scores)
    if row_count * samples > MAX_BOOTSTRAP_DRAWS:
        raise EvaluationError(f"bootstrap needs more than {MAX_BOOTSTRAP_DRAWS} row draws; reduce bootstrap_samples")
    rng = random.Random(seed)
    exact_means: list[float] = []
    f1_means: list[float] = []
    for _ in range(samples):
        exact_total = f1_total = 0.0
        for _ in range(row_count):
            score = scores[int(rng.random() * row_count)]
            exact_total += score.exact_match
            f1_total += score.token_f1
        exact_means.append(exact_total / row_count)
        f1_means.append(f1_total / row_count)
    return {
        "samples": samples,
        "seed": seed,
        "confidence_level": 0.95,
        "method": "row-resampling-percentile",
        "intervals": {"exact_match": _interval(exact_means), "token_f1": _interval(f1_means)},
    }


def evaluate(path: str | Path, *, bootstrap_samples: int = 0, seed: int = 0) -> EvaluationReport:
    """Evaluate strict JSONL id/reference/prediction rows; report only aggregate metrics and provenance."""
    _validate_bootstrap_settings(bootstrap_samples, seed)
    dataset = _load_dataset(path, "evaluation")
    scores = _ordered_scores(dataset)
    report: EvaluationReport = {
        "schema_version": 1,
        "metric_spec": METRIC_SPEC,
        "unicode_version": unicodedata.unidata_version,
        **_summary(dataset, scores),
    }
    if bootstrap_samples:
        report["bootstrap"] = _bootstrap(scores, bootstrap_samples, seed)
    return report


def _check_regressions(before: _Dataset, after: _Dataset, limit: int) -> RegressionCheck:
    # The loader rejects blank lines and duplicate IDs, so insertion order gives physical lines.
    lines: list[int] = []
    regressed = improved = 0
    for line, (row_id, current) in enumerate(after.rows.items(), 1):
        previous = before.rows[row_id].score.exact_match
        if current.score.exact_match < previous:
            regressed += 1
            if len(lines) < 20:
                lines.append(line)
        elif current.score.exact_match > previous:
            improved += 1
    return RegressionCheck(
        passed=regressed <= limit,
        max_regressions=limit,
        regressed=regressed,
        improved=improved,
        unchanged=len(after.rows) - regressed - improved,
        candidate_lines=lines,
    )


def compare(
    baseline: str | Path,
    candidate: str | Path,
    *,
    bootstrap_samples: int = 0,
    seed: int = 0,
    max_regressions: int | None = None,
) -> ComparisonReport:
    """Compare identical IDs and references. Optionally limit lost exact matches and bootstrap paired deltas."""
    if max_regressions is not None and (type(max_regressions) is not int or max_regressions < 0):
        raise EvaluationError("max_regressions must be a nonnegative integer")
    _validate_bootstrap_settings(bootstrap_samples, seed)
    before = _load_dataset(baseline, "baseline")
    after = _load_dataset(candidate, "candidate")
    if before.rows.keys() != after.rows.keys():
        missing = len(before.rows.keys() - after.rows.keys())
        unexpected = len(after.rows.keys() - before.rows.keys())
        raise EvaluationError(f"candidate id set differs from baseline: {missing} missing, {unexpected} unexpected")
    if any(row.reference != after.rows[row_id].reference for row_id, row in before.rows.items()):
        raise EvaluationError("candidate references differ from baseline; compare the same benchmark answers")

    before_scores = _ordered_scores(before)
    after_scores = _ordered_scores(after)
    changes = [
        _Score(new.exact_match - old.exact_match, new.token_f1 - old.token_f1)
        for old, new in zip(before_scores, after_scores, strict=True)
    ]
    report: ComparisonReport = {
        "schema_version": 1,
        "metric_spec": METRIC_SPEC,
        "unicode_version": unicodedata.unidata_version,
        "row_count": len(changes),
        "baseline": _summary(before, before_scores),
        "candidate": _summary(after, after_scores),
        "delta": _mean(changes),
    }
    if max_regressions is not None:
        report["regression_check"] = _check_regressions(before, after, max_regressions)
    if bootstrap_samples:
        report["bootstrap"] = _bootstrap(changes, bootstrap_samples, seed)
    return report
