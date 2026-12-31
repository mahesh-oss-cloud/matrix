#!/usr/bin/env python3
"""Check local SFT JSONL structure and media references without loading a model or downloading data."""

import argparse
import base64
import binascii
import json
import math
from collections import Counter
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

# These are the source spellings accepted by the raw VLM row format.
_IMAGE_SOURCE_KEYS = ("image", "path", "base64", "url")
_UNSUPPORTED_PARTS = ("video", "image_url", "input_image", "video_url", "audio_url", "input_audio")


@dataclass(frozen=True)
class Issue:
    severity: Literal["error", "warning"]
    code: str
    location: str


def _object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    values = {}
    for key, value in pairs:
        if key in values:
            raise ValueError("duplicate object key")
        values[key] = value
    return values


def _reject_constant(_: str) -> None:
    raise ValueError("non-finite JSON constant")


def _finite_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("non-finite JSON number")
    return value


def _load_json(source: str) -> Any:
    return json.loads(
        source, object_pairs_hook=_object_pairs, parse_constant=_reject_constant, parse_float=_finite_float
    )


def _messages(value: Any) -> Iterator[tuple[str, Any]]:
    """Yield role/content messages or the user/assistant pairs accepted by the raw VLM path."""
    for index, message in enumerate(value):
        location = f"message[{index}]"
        if isinstance(message, dict) and "role" not in message and "user" in message:
            yield location, {"role": "user", "content": message["user"]}
            if message.get("assistant") is not None:
                yield location, {"role": "assistant", "content": message["assistant"]}
        else:
            yield location, message


def _check_path(value: Any, root: Path, location: str, *, remote_allowed: bool = False) -> Iterator[Issue]:
    if not isinstance(value, str) or not value.strip():
        yield Issue("error", "invalid_media_path", location)
        return
    if "://" in value:
        severity = "warning" if remote_allowed else "error"
        yield Issue(severity, "remote_media_unchecked" if remote_allowed else "unsupported_media_url", location)
        return
    try:
        if not (root / value).is_file():
            yield Issue("error", "missing_media_file", location)
    except (OSError, ValueError):
        yield Issue("error", "invalid_media_path", location)


def _check_base64(value: Any, location: str) -> Iterator[Issue]:
    try:
        if not isinstance(value, str):
            raise ValueError("expected string")
        if value.startswith("data:image"):
            header, _, value = value.partition(",")
            if not header.endswith(";base64"):
                raise ValueError("expected base64 data URI")
        if not base64.b64decode("".join(value.split()), validate=True):
            raise ValueError("missing image bytes")
    except (ValueError, binascii.Error):
        yield Issue("error", "invalid_image_base64", location)


def _check_image(value: Any, root: Path, location: str, *, key: str = "image") -> Iterator[Issue]:
    if key == "base64" or (isinstance(value, str) and value.startswith("data:image")):
        yield from _check_base64(value, location)
    elif key in ("path", "url"):
        source = value.removeprefix("file://") if isinstance(value, str) else value
        yield from _check_path(source, root, location)
    elif isinstance(value, str):
        yield from _check_path(value, root, location)
    elif isinstance(value, dict) and value.get("bytes") is None:
        yield from _check_path(value.get("path"), root, location, remote_allowed=True)
    else:
        yield Issue("error", "invalid_image_source", location)


def _items(value: Any) -> list:
    return [] if value is None else value if isinstance(value, list) else [value]


def _check_calls(message: dict, location: str) -> Iterator[Issue]:
    calls = message.get("tool_calls")
    if calls is None:
        return
    if not isinstance(calls, list):
        yield Issue("error", "invalid_tool_calls", location)
        return
    for index, call in enumerate(calls):
        target = f"{location}.tool_calls[{index}]"
        if not isinstance(call, dict):
            yield Issue("error", "invalid_tool_call", target)
            continue
        function = call.get("function")
        if not isinstance(function, dict):
            function = call
        arguments = function.get("arguments")
        if arguments is not None and not isinstance(arguments, (str, dict)):
            yield Issue("error", "invalid_tool_arguments", target)
        elif isinstance(arguments, str) and arguments.strip():
            try:
                if not isinstance(_load_json(arguments), dict):
                    raise ValueError("expected object")
            except (ValueError, RecursionError):
                yield Issue("error", "invalid_tool_arguments", target)


def check_row(
    row: Any, *, conversation_field: str, images_field: str | None, media_root: Path, allow_prompt_only: bool
) -> Iterator[Issue]:
    """Report structural errors and unverified references; never include record values in diagnostics."""
    if not isinstance(row, dict):
        yield Issue("error", "invalid_record", "record")
        return
    conversation = row.get(conversation_field)
    if isinstance(conversation, str):
        try:
            conversation = _load_json(conversation)
        except (ValueError, RecursionError):
            conversation = None
    if not isinstance(conversation, list) or not conversation:
        yield Issue("error", "invalid_conversation", "conversation")
        return

    image_column = images_field or next((key for key in ("images", "image") if key in row), None)
    images = _items(row.get(image_column))
    audios = _items(row.get("audios"))
    image_placeholders = audio_parts = 0
    roles = set()

    for location, message in _messages(conversation):
        if not isinstance(message, dict) or not isinstance(message.get("role"), str) or not message["role"].strip():
            yield Issue("error", "invalid_message", location)
            continue
        roles.add(message["role"])
        yield from _check_calls(message, location)
        content = message.get("content")
        if content is None or isinstance(content, str):
            continue
        if not isinstance(content, list):
            yield Issue("error", "invalid_content", location)
            continue
        for index, part in enumerate(content):
            part_location = f"{location}.content[{index}]"
            if not isinstance(part, dict):
                yield Issue("error", "invalid_content_part", part_location)
                continue
            kind = part.get("type")
            if not isinstance(kind, str) or not kind.strip():
                yield Issue("error", "invalid_content_part", part_location)
            elif kind in _UNSUPPORTED_PARTS:
                yield Issue("error", "unsupported_media_part", part_location)
            elif kind == "audio":
                audio_parts += 1
                if any(value is not None for key, value in part.items() if key != "type"):
                    yield Issue("error", "inline_audio_source", part_location)
            elif kind == "image":
                if not part.get("image") and all(part.get(key) is None for key in _IMAGE_SOURCE_KEYS[1:]):
                    image_placeholders += 1
                else:
                    source = next(key for key in _IMAGE_SOURCE_KEYS if part.get(key) is not None)
                    yield from _check_image(part[source], media_root, part_location, key=source)

    if not allow_prompt_only and "assistant" not in roles:
        yield Issue("error", "missing_assistant_turn", "conversation")
    if image_placeholders and image_placeholders != len(images):
        yield Issue("error", "image_placeholder_count_mismatch", "conversation")
    if images and not image_placeholders and "user" not in roles:
        yield Issue("error", "missing_user_for_images", "conversation")
    if audio_parts != len(audios):
        yield Issue("error", "audio_placeholder_count_mismatch", "conversation")
    for index, image in enumerate(images):
        yield from _check_image(image, media_root, f"images[{index}]")
    for index, audio in enumerate(audios):
        location = f"audios[{index}]"
        if not isinstance(audio, dict) or audio.get("bytes") is not None:
            yield Issue("error", "invalid_audio_source", location)
        else:
            yield from _check_path(audio.get("path"), media_root, location, remote_allowed=True)


def inspect_jsonl(
    path: Path,
    *,
    conversation_field: str,
    images_field: str | None,
    media_root: Path,
    allow_prompt_only: bool,
    max_issues: int,
) -> dict[str, Any]:
    """Scan all nonblank records and retain only a bounded sample of issues."""
    counts: dict[str, Counter[str]] = {"error": Counter(), "warning": Counter()}
    examples = []
    rows = valid_rows = 0

    def record(line: int | None, issues: Iterator[Issue]) -> bool:
        valid = True
        for issue in issues:
            counts[issue.severity][issue.code] += 1
            valid &= issue.severity != "error"
            if len(examples) < max_issues:
                examples.append({"line": line, **asdict(issue)})
        return valid

    with path.open("rb") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            rows += 1
            try:
                row = _load_json(line.decode("utf-8"))
            except (ValueError, RecursionError):
                record(line_number, iter((Issue("error", "invalid_json", "record"),)))
                continue
            valid = record(
                line_number,
                check_row(
                    row,
                    conversation_field=conversation_field,
                    images_field=images_field,
                    media_root=media_root,
                    allow_prompt_only=allow_prompt_only,
                ),
            )
            valid_rows += int(valid)
    if not rows:
        record(None, iter((Issue("error", "empty_dataset", "dataset"),)))
    return {
        "rows": rows,
        "valid_rows": valid_rows,
        "invalid_rows": rows - valid_rows,
        "error_counts": dict(counts["error"]),
        "warning_counts": dict(counts["warning"]),
        "issues": examples,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Local UTF-8 JSONL file to inspect.")
    parser.add_argument("--conversation_field", default="prompt", help="Column holding the conversation.")
    parser.add_argument("--images_field", help="Image column; defaults to 'images' or 'image' where present.")
    parser.add_argument(
        "--media_root",
        type=Path,
        default=Path.cwd(),
        help="Directory for relative media paths (default: current directory).",
    )
    parser.add_argument(
        "--allow_prompt_only", action="store_true", help="Accept conversations without an assistant turn."
    )
    parser.add_argument(
        "--max_issues", type=int, default=25, help="Maximum number of examples in the report; all rows are counted."
    )
    args = parser.parse_args()
    if args.max_issues < 0:
        parser.error("--max_issues must be nonnegative")
    try:
        report = inspect_jsonl(
            args.dataset,
            conversation_field=args.conversation_field,
            images_field=args.images_field,
            media_root=args.media_root,
            allow_prompt_only=args.allow_prompt_only,
            max_issues=args.max_issues,
        )
    except OSError:
        parser.exit(2, "Unable to open or read the dataset. Check its path and permissions.\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return int(bool(report["error_counts"]))


if __name__ == "__main__":
    raise SystemExit(main())
