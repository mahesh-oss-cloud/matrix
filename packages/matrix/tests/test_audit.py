import json
from pathlib import Path

import pytest
from matrixlab import audit_splits
from matrixlab.cli import main


def _file(path: Path, *rows: object) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def test_canonical_records_and_original_line_numbers(tmp_path: Path) -> None:
    a = tmp_path / "a"
    a.write_text('\n{"a":1, "b":{"x":2,"y":3}}\n{"a":1,"b":{"x":2,"y":3}}\n')
    b = _file(tmp_path / "b", {"a": 2}, {"b": {"y": 3, "x": 2}, "a": 1})
    report = audit_splits(a, b)
    assert not report["passed"]
    assert report["train_rows"] == report["holdout_rows"] == 2
    assert report["counts"] == {"shared_record": 1}
    assert report["examples"] == [{"code": "shared_record", "split": "holdout", "line": 2, "first_line": 2}]


def test_multiple_reasons_one_affected_row_and_private_report(tmp_path: Path) -> None:
    (tmp_path / "private-photo").write_bytes(b"private")
    (tmp_path / "renamed").write_bytes(b"private")
    row = {"customer": "private-user", "prompt": ["private question"], "images": "private-photo"}
    a = _file(tmp_path / "a", row)
    b = _file(tmp_path / "b", dict(row, images=["renamed"], answer="private text"))
    assert audit_splits(a, b)["passed"]
    report = audit_splits(a, b, key_field="prompt", group_field="customer", media_field="images")
    assert report["counts"] == {"shared_key": 1, "shared_group": 1, "shared_media": 1}
    assert report["overlapping_rows"] == 1
    assert "private" not in json.dumps(report)
    assert "renamed" not in json.dumps(report)


def test_bounded_summary_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    a = _file(tmp_path / "train", {"q": "one", "account": 0})
    b = _file(tmp_path / "eval", {"q": "two", "account": 0}, {"q": "one", "account": 3})
    args = ["audit", str(a), str(b), "--group-field", "account", "--key-field", "q", "--max-examples", "0"]
    assert main(args) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["examples"] == []
    assert report["omitted"] == report["overlapping_rows"] == 2
    assert report["counts"] == {"shared_key": 1, "shared_group": 1}
    assert main(["audit", str(a), str(b)]) == 0


def test_media_scope_and_strict_mode(tmp_path: Path) -> None:
    for folder in ("one", "two"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "image").write_text(folder)
    a = _file(tmp_path / "one/a", {"id": 1, "p": ["image", "image"]})
    b = _file(tmp_path / "two/b", {"id": 2, "p": "image"})
    report = audit_splits(a, b, media_field="p")
    assert report["passed"] and report["media_references"] == 3
    assert report["counts"] == {"repeated_media": 1}
    assert not audit_splits(a, b, media_field="p", strict=True)["passed"]
    shared = audit_splits(a, b, media_field="p", media_root=tmp_path / "two", max_examples=1)
    assert not shared["passed"] and shared["examples"][0]["code"] == "shared_media"
    assert shared["omitted"] == 1


@pytest.mark.parametrize(
    "name", ["../private", "symlink", "https://example.org/private", "", [], None, ".", "missing"]
)
def test_bad_media_cannot_create_a_clean_result(tmp_path: Path, name: object) -> None:
    root = tmp_path / "media"
    root.mkdir()
    outside = tmp_path / "private"
    outside.write_text("secret")
    (root / "symlink").symlink_to(outside)
    a = _file(tmp_path / "train", {"p": name})
    with pytest.raises(ValueError, match="train line 1") as exc:
        audit_splits(a, a, media_field="p", media_root=root)
    assert "private" not in str(exc.value)


@pytest.mark.parametrize(
    "raw",
    [
        b"",
        b"\n",
        b"[]",
        b"{}",
        b"null",
        b"\xff",
        b'{"x":1,"x":2}',
        b'{"x":NaN}',
        b'{"x":1e999}',
        b'{"x":"\\ud800"}',
        b" " * (1024 * 1024 + 1),
    ],
)
def test_corrupt_holdout_aborts_even_after_overlap(tmp_path: Path, raw: bytes) -> None:
    a = _file(tmp_path / "train", {"value": "ok"})
    b = tmp_path / "eval"
    b.write_bytes((a.read_bytes() if raw.strip() else b"") + raw)
    with pytest.raises(ValueError, match="holdout"):
        audit_splits(a, b)


@pytest.mark.parametrize("field", ["key_field", "group_field"])
@pytest.mark.parametrize("value", [None, " ", False, [], {}])
def test_invalid_identifiers(tmp_path: Path, field: str, value: object) -> None:
    a = _file(tmp_path / "a", {"x": value})
    with pytest.raises(ValueError, match="train line 1"):
        audit_splits(a, a, **{field: "x"})


def test_no_partial_or_overwritten_report(tmp_path: Path) -> None:
    a = _file(tmp_path / "train", {"x": 1})
    b = _file(tmp_path / "eval", {"y": 2})
    output = tmp_path / "report"
    args = ["audit", str(a), str(b), "--output", str(output)]
    with pytest.raises(SystemExit) as exc:
        main([*args, "--key-field", "x"])
    assert exc.value.code == 2 and not output.exists()
    assert main(args) == 0
    original = output.read_bytes()
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 2 and output.read_bytes() == original


@pytest.mark.parametrize("limit", [-1, 1001, True, 1.5])
def test_invalid_example_limits(limit: int) -> None:
    with pytest.raises(ValueError, match="max_examples"):
        audit_splits("train", "eval", max_examples=limit)


def test_shared_media_counts_one_row_even_with_multiple_matches(tmp_path: Path) -> None:
    for name in ("a", "b", "c"):
        (tmp_path / name).write_text(name)
    train = _file(tmp_path / "train", {"images": ["a", "b"]})
    holdout = _file(tmp_path / "eval", {"images": ["b", "a", "c"]})
    report = audit_splits(train, holdout, media_field="images")
    assert report["counts"] == {"shared_media": 1}
    assert report["overlapping_rows"] == 1
    assert report["media_references"] == 5


def test_root_requires_media_field(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="requires media_field"):
        audit_splits("train", "eval", media_root=tmp_path)
