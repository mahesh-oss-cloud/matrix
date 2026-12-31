"""Offline overlap checks for training and held-out JSONL records."""

import hashlib
import json
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import TypedDict

MAX_LINE_BYTES = 1024 * 1024
MAX_ROWS = 100_000
MAX_MEDIA_REFERENCES = 250_000
MAX_EXAMPLES = 1000


class Finding(TypedDict):
    code: str
    split: str
    line: int
    first_line: int


class AuditReport(TypedDict):
    schema_version: int
    passed: bool
    train_rows: int
    holdout_rows: int
    overlapping_rows: int
    media_references: int
    counts: dict[str, int]
    examples: list[Finding]
    omitted: int


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    record = dict(pairs)
    if len(record) != len(pairs):
        raise ValueError("duplicate key")
    return record


def _records(path: Path, split: str) -> Iterator[tuple[int, dict[str, object]]]:
    try:
        if not path.is_file():
            raise ValueError(f"{split}: expected a local JSONL file")
        with path.open("rb") as stream:
            for line, raw in enumerate(iter(lambda: stream.readline(MAX_LINE_BYTES + 1), b""), 1):
                if len(raw) > MAX_LINE_BYTES:
                    raise ValueError(f"{split} line {line}: record exceeds 1 MiB")
                if not raw.strip():
                    continue
                try:
                    row = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_fields)
                    # Reject non-finite numbers and unpaired surrogates even in ignored fields.
                    json.dumps(row, allow_nan=False, ensure_ascii=False).encode("utf-8")
                except (ValueError, RecursionError):
                    raise ValueError(f"{split} line {line}: invalid JSON or duplicate key") from None
                if not isinstance(row, dict) or not row:
                    raise ValueError(f"{split} line {line}: expected a nonempty JSON object")
                yield line, row
    except OSError:
        raise ValueError(f"{split}: cannot read local JSONL file") from None


def _fingerprint(value: object) -> bytes:
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).digest()


def _media_digest(root: Path, name: object, location: str) -> bytes:
    if not isinstance(name, str) or not name.strip() or Path(name).is_absolute() or "://" in name:
        raise ValueError(f"{location}: expected a relative local media path")
    try:
        path = (root / name).resolve(strict=True)
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").digest()
    except (ValueError, OSError, RuntimeError):
        raise ValueError(f"{location}: expected a readable file inside the media root") from None


def audit_splits(
    train: str | Path,
    holdout: str | Path,
    *,
    key_field: str | None = None,
    group_field: str | None = None,
    media_field: str | None = None,
    media_root: str | Path | None = None,
    max_examples: int = 20,
    strict: bool = False,
) -> AuditReport:
    """Count holdout rows matching training data. Raise ValueError for incomplete checks.

    Compare whole JSON objects or a selected key, plus optional group IDs and file bytes.
    Repeated media within one row only fails the check in strict mode.
    """
    if type(max_examples) is not int or not 0 <= max_examples <= MAX_EXAMPLES:
        raise ValueError(f"max_examples must be between 0 and {MAX_EXAMPLES}")
    if type(strict) is not bool:
        raise ValueError("strict must be a boolean")
    fields = [field for field in (key_field, group_field, media_field) if field is not None]
    if any(not isinstance(field, str) or not field.strip() for field in fields):
        raise ValueError("field names must be nonempty strings")
    if media_root is not None and media_field is None:
        raise ValueError("media_root requires media_field")

    index: dict[tuple[str, bytes], int] = {}
    counts: Counter[str] = Counter()
    rows: Counter[str] = Counter()
    overlaps = references = 0
    matches: list[Finding] = []
    repeats: list[Finding] = []
    for split, source in (("train", Path(train)), ("holdout", Path(holdout))):
        root = None
        if media_field:
            try:
                root = (Path(media_root) if media_root is not None else source.parent).resolve(strict=True)
                if not root.is_dir():
                    raise ValueError
            except (ValueError, RuntimeError, OSError):
                raise ValueError(f"{split}: invalid media root") from None
        for line, row in _records(source, split):
            rows[split] += 1
            if rows[split] > MAX_ROWS:
                raise ValueError(f"{split}: exceeds {MAX_ROWS} rows")
            location = f"{split} line {line}"
            if key_field:
                key = row.get(key_field)
                if (
                    key is None
                    or isinstance(key, bool)
                    or (isinstance(key, str) and not key.strip())
                    or key in ([], {})
                ):
                    raise ValueError(f"{location}: missing or invalid key field")
                keys = [("key", _fingerprint(key))]
            else:
                keys = [("record", _fingerprint(row))]
            if group_field:
                group = row.get(group_field)
                if type(group) not in (str, int) or not str(group).strip():
                    raise ValueError(f"{location}: expected a string or integer group ID")
                keys.append(("group", _fingerprint(group)))
            if media_field and root is not None:
                media = row.get(media_field)
                names = media if isinstance(media, list) else [media]
                if not names:
                    raise ValueError(f"{location}: empty media list")
                references += len(names)
                if references > MAX_MEDIA_REFERENCES:
                    raise ValueError(f"{location}: too many media references")
                digests = dict.fromkeys(_media_digest(root, name, location) for name in names)
                if len(digests) < len(names):
                    counts["repeated_media"] += 1
                    if len(repeats) < max_examples:
                        repeats.append(Finding(code="repeated_media", split=split, line=line, first_line=line))
                keys.extend(("media", digest) for digest in digests)

            if split == "train":
                for entry in keys:
                    index.setdefault(entry, line)
                continue
            hits: dict[str, int] = {}
            for entry in keys:
                if entry in index:
                    hits.setdefault(entry[0], index[entry])
            if hits:
                overlaps += 1
            for kind, first_line in hits.items():
                code = f"shared_{kind}"
                counts[code] += 1
                if len(matches) < max_examples:
                    matches.append(Finding(code=code, split=split, line=line, first_line=first_line))
        if not rows[split]:
            raise ValueError(f"{split}: no records")
    examples = (matches + repeats)[:max_examples]
    return AuditReport(
        schema_version=1,
        passed=not (overlaps or (strict and counts["repeated_media"])),
        train_rows=rows["train"],
        holdout_rows=rows["holdout"],
        overlapping_rows=overlaps,
        media_references=references,
        counts=dict(counts),
        examples=examples,
        omitted=counts.total() - len(examples),
    )
