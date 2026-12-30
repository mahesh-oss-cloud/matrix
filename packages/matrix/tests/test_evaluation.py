"""CPU tests for strict JSONL evaluation and paired benchmark comparisons."""

from __future__ import annotations

import hashlib
import json
import unicodedata
from pathlib import Path

import pytest
from matrixlab import evaluation
from matrixlab.evaluation import EvaluationError, compare, evaluate, normalize_answer, score_answer


def _write_rows(path: Path, rows: list[tuple[str, str, str]]) -> Path:
    path.write_text(
        "".join(json.dumps({"id": row_id, "reference": ref, "prediction": pred}) + "\n" for row_id, ref, pred in rows),
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize(
    ("reference", "prediction", "exact_match", "token_f1"),
    [
        ("The CAT", "the  cat", 1.0, 1.0),
        ("Straße", "STRASSE", 1.0, 1.0),
        ("ＩＯ", "io", 1.0, 1.0),
        ("one two", "two one", 0.0, 1.0),
        ("YES!", "yes", 0.0, 0.0),
        ("red red blue", "red blue blue", 0.0, 2 / 3),
        ("two words", "one of three words", 0.0, 1 / 3),
        ("", " ", 1.0, 1.0),
        ("", "an answer", 0.0, 0.0),
        ("answer", "", 0.0, 0.0),
    ],
)
def test_scores_apply_explicit_normalization_and_multiset_overlap(
    reference: str, prediction: str, exact_match: float, token_f1: float
) -> None:
    assert score_answer(reference, prediction) == {"exact_match": exact_match, "token_f1": pytest.approx(token_f1)}
    assert score_answer(prediction, reference) == score_answer(reference, prediction)


def test_normalization_collapses_unicode_whitespace_and_retains_punctuation() -> None:
    assert normalize_answer("  HELLO\u2003world!\t Ｘ  ") == "hello world! x"


def test_evaluate_reports_provenance_macro_means_without_example_payloads(tmp_path: Path) -> None:
    source = _write_rows(
        tmp_path / "benchmark.jsonl",
        [("secret-id", "The blue whale", "the blue whale"), ("other-id", "secret-red secret-fish", "secret-red")],
    )
    report = evaluate(source)
    assert report["schema_version"] == 1
    assert report["row_count"] == 2
    assert report["metric_spec"] == "nfkc-casefold-whitespace-v1"
    assert report["unicode_version"] == unicodedata.unidata_version
    assert report["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert report["metrics"] == {"exact_match": 0.5, "token_f1": pytest.approx(5 / 6)}
    assert "bootstrap" not in report
    serialized = json.dumps(report, allow_nan=False)
    for payload in ("secret-id", "secret-red", "secret-fish", "whale"):
        assert payload not in serialized


def test_last_line_without_newline_and_crlf_are_valid(tmp_path: Path) -> None:
    valid = b'{"id":"first","reference":"a","prediction":"a"}'
    source = tmp_path / "benchmark.jsonl"
    source.write_bytes(valid + b"\r\n" + valid.replace(b"first", b"second"))
    report = evaluate(source)
    assert report["row_count"] == 2
    assert report["metrics"] == {"exact_match": 1, "token_f1": 1}


@pytest.mark.parametrize(
    ("bad_bytes", "reason"),
    [
        (b"", "dataset is empty"),
        (b"\n", "malformed UTF-8 JSON record"),
        (b'{"id": "secret-example-id",', "malformed UTF-8 JSON record"),
        (b'{"id":"secret-example-id","reference":"\xff","prediction":"none"}', "malformed UTF-8 JSON record"),
        (b'["secret-example-id", "a", "b"]', "expected exactly the keys"),
        (b'{"id":"secret-example-id","reference":"a"}', "expected exactly the keys"),
        (b'{"id":"secret-example-id","reference":"a","prediction":"b","extra":1}', "expected exactly the keys"),
        (b'{"id":"secret-example-id","reference":"a","prediction":1}', "must be strings"),
        (b'{"id":"secret-example-id","reference":[],"prediction":"a"}', "must be strings"),
        (b'{"id":"secret-example-id","reference":NaN,"prediction":"a"}', "non-finite JSON constant"),
        (b'{"id":"secret-example-id","reference":"a","prediction":"a","prediction":"b"}', "duplicate JSON object key"),
        (b'{"id":"secret-example-id","reference":{"x":1,"x":2},"prediction":"a"}', "duplicate JSON object key"),
        (b'{"id":" ","reference":"a","prediction":"a"}', "id must be non-blank"),
        (b'{"id":"secret-example-id ","reference":"a","prediction":"a"}', "id must be non-blank"),
        (b'{"id":"secret\\nexample","reference":"a","prediction":"a"}', "id must be non-blank"),
        (b'{"id":"secret-example-id","reference":"\\ud800","prediction":"a"}', "strings must contain valid Unicode"),
        pytest.param(b"[" * 5000 + b"]" * 5000, "JSON nesting exceeds", id="nesting-limit"),
    ],
)
def test_malformed_input_is_rejected_without_echoing_data(tmp_path: Path, bad_bytes: bytes, reason: str) -> None:
    source = tmp_path / "benchmark.jsonl"
    source.write_bytes(bad_bytes)
    with pytest.raises(EvaluationError, match=reason) as failure:
        evaluate(source)
    assert "secret-example-id" not in str(failure.value)
    assert "evaluation line 1:" in str(failure.value) if bad_bytes else "evaluation:" in str(failure.value)


def test_duplicate_ids_are_rejected_at_their_second_occurrence(tmp_path: Path) -> None:
    source = _write_rows(tmp_path / "benchmark.jsonl", [("private-id", "a", "a"), ("private-id", "b", "c")])
    with pytest.raises(EvaluationError, match="evaluation line 2: duplicate id") as failure:
        evaluate(source)
    assert "private-id" not in str(failure.value)


@pytest.mark.parametrize(
    ("constant", "limit", "message"),
    [
        ("MAX_LINE_BYTES", 10, "line limit"),
        ("MAX_DATASET_BYTES", 80, "dataset limit"),
        ("MAX_ROWS", 1, "row dataset limit"),
    ],
)
def test_bounded_parsing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, constant: str, limit: int, message: str
) -> None:
    source = _write_rows(tmp_path / "benchmark.jsonl", [("id1", "a", "b"), ("id2", "a", "b")])
    monkeypatch.setattr(evaluation, constant, limit)
    with pytest.raises(EvaluationError, match=message):
        evaluate(source)


def test_nonregular_or_missing_file_is_rejected(tmp_path: Path) -> None:
    for source in (tmp_path, tmp_path / "absent.jsonl"):
        with pytest.raises(EvaluationError, match="regular local JSONL file"):
            evaluate(source)


def test_compare_joins_by_id_and_reports_candidate_minus_baseline(tmp_path: Path) -> None:
    baseline = _write_rows(tmp_path / "baseline.jsonl", [("x", "hello world", "hello"), ("y", "yes", "no")])
    candidate = _write_rows(tmp_path / "candidate.jsonl", [("y", "yes", "yes"), ("x", "hello world", "hello world")])
    report = compare(baseline, candidate)
    assert report["row_count"] == 2
    assert report["baseline"]["metrics"] == {"exact_match": 0.0, "token_f1": pytest.approx(1 / 3)}
    assert report["candidate"]["metrics"] == {"exact_match": 1.0, "token_f1": 1.0}
    assert report["delta"] == {"exact_match": 1.0, "token_f1": pytest.approx(2 / 3)}
    assert report["baseline"]["sha256"] != report["candidate"]["sha256"]
    reverse = compare(candidate, baseline)
    assert reverse["delta"] == {"exact_match": -1.0, "token_f1": pytest.approx(-2 / 3)}


def test_compare_refuses_mismatched_id_sets_and_references(tmp_path: Path) -> None:
    baseline = _write_rows(tmp_path / "baseline.jsonl", [("private-id", "secret ref", "a")])
    candidate = _write_rows(tmp_path / "candidate.jsonl", [("other-id", "secret ref", "b")])
    with pytest.raises(EvaluationError, match="1 missing, 1 unexpected") as failure:
        compare(baseline, candidate)
    assert "private-id" not in str(failure.value)
    _write_rows(candidate, [("private-id", "SECRET REF", "b")])
    with pytest.raises(EvaluationError, match="references differ") as failure:
        compare(baseline, candidate)
    assert "secret ref" not in str(failure.value)


def test_bootstrap_is_paired_seeded_and_invariant_to_file_order(tmp_path: Path) -> None:
    before = [("a", "x", "y"), ("b", "x", "x"), ("c", "x", "y")]
    after = [("a", "x", "x"), ("b", "x", "x"), ("c", "x", "y")]
    baseline = _write_rows(tmp_path / "before.jsonl", before)
    candidate = _write_rows(tmp_path / "after.jsonl", after)
    report = compare(baseline, candidate, bootstrap_samples=1000, seed=42)
    expected = {
        "samples": 1000,
        "seed": 42,
        "method": "row-resampling-percentile",
        "confidence_level": 0.95,
        "intervals": {"exact_match": [0.0, 1.0], "token_f1": [0.0, 1.0]},
    }
    assert "bootstrap" in report
    assert report["bootstrap"] == expected
    assert compare(baseline, candidate, bootstrap_samples=1000, seed=42) == report
    _write_rows(baseline, before[::-1])
    _write_rows(candidate, after[::-1])
    reordered = compare(baseline, candidate, bootstrap_samples=1000, seed=42)
    assert reordered["delta"] == report["delta"]
    assert "bootstrap" in reordered
    assert reordered["bootstrap"] == report["bootstrap"]
    assert reordered["candidate"]["sha256"] != report["candidate"]["sha256"]


def test_identical_paired_scores_produce_zero_uncertainty(tmp_path: Path) -> None:
    source = _write_rows(tmp_path / "benchmark.jsonl", [("a", "red blue", "red"), ("b", "yes", "yes")])
    report = compare(source, source, bootstrap_samples=100, seed=5)
    assert report["delta"] == {"exact_match": 0.0, "token_f1": 0.0}
    assert "bootstrap" in report
    assert report["bootstrap"]["intervals"] == {"exact_match": [0.0, 0.0], "token_f1": [0.0, 0.0]}


def test_evaluation_singleton_bootstrap_interval_matches_point_estimate(tmp_path: Path) -> None:
    source = _write_rows(tmp_path / "benchmark.jsonl", [("a", "red blue", "red")])
    report = evaluate(source, bootstrap_samples=100)
    assert "bootstrap" in report
    assert report["bootstrap"]["intervals"] == {"exact_match": [0.0, 0.0], "token_f1": [2 / 3, 2 / 3]}


@pytest.mark.parametrize("samples", [True, -1, 99, 10001, 100.5])
def test_invalid_bootstrap_sample_count_is_rejected(tmp_path: Path, samples: int) -> None:
    source = _write_rows(tmp_path / "benchmark.jsonl", [("a", "yes", "yes")])
    with pytest.raises(EvaluationError, match="bootstrap_samples must be"):
        evaluate(source, bootstrap_samples=samples)


@pytest.mark.parametrize("seed", [True, -1, 2**64, 0.5])
def test_invalid_seed_is_rejected(tmp_path: Path, seed: int) -> None:
    source = _write_rows(tmp_path / "benchmark.jsonl", [("a", "yes", "yes")])
    with pytest.raises(EvaluationError, match="seed must be"):
        evaluate(source, seed=seed)


def test_bootstrap_resampling_work_is_bounded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = _write_rows(tmp_path / "benchmark.jsonl", [("a", "yes", "yes"), ("b", "yes", "no")])
    monkeypatch.setattr(evaluation, "MAX_BOOTSTRAP_DRAWS", 199)
    with pytest.raises(EvaluationError, match="row draws"):
        evaluate(source, bootstrap_samples=100)


def test_quotes_and_brackets_inside_answer_strings_do_not_count_as_json_nesting(tmp_path: Path) -> None:
    answer = r'[{ \ " ' * 100
    source = _write_rows(tmp_path / "benchmark.jsonl", [("a", answer, answer)])
    assert evaluate(source)["metrics"] == {"exact_match": 1.0, "token_f1": 1.0}
