"""The standalone dataset preflight reads complete JSONL files, reports locations and never emits record contents."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[3] / "scripts/before_training/dataset_preflight.py"
_CHAT = [{"role": "user", "content": "Question"}, {"role": "assistant", "content": "Answer"}]


def _write_rows(path, *rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _run(path, *flags):
    return subprocess.run(
        [sys.executable, str(_SCRIPT), str(path), *flags], capture_output=True, text=True, check=False
    )


def test_text_and_multimodal_rows(tmp_path):
    (tmp_path / "picture.png").touch()
    (tmp_path / "clip.wav").touch()
    dataset = tmp_path / "data.jsonl"
    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe these."},
                {"type": "image"},
                {"type": "image", "image": "data:image/png;base64,AQID"},
                {"type": "audio"},
            ],
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"function": {"name": "describe", "arguments": '{"item": "image"}'}}],
        },
    ]
    _write_rows(
        dataset,
        {"messages": _CHAT},
        {"messages": json.dumps(conversation), "media": [{"path": "picture.png"}], "audios": [{"path": "clip.wav"}]},
        {"messages": [{"user": "What is it?", "assistant": "A picture."}], "media": "picture.png"},
        {"messages": [{"role": "user", "content": [{"type": "image", "base64": "AQID"}]}, _CHAT[-1]]},
        {"messages": [{"role": "user", "content": [{"type": "image", "url": "file://picture.png"}]}, _CHAT[-1]]},
    )
    result = _run(
        dataset, "--conversation_field", "messages", "--images_field", "media", "--media_root", str(tmp_path)
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {
        "rows": 5,
        "valid_rows": 5,
        "invalid_rows": 0,
        "error_counts": {},
        "warning_counts": {},
        "issues": [],
    }


def test_corrupt_and_malformed_rows_are_counted_without_disclosing_data(tmp_path):
    dataset = tmp_path / "data.jsonl"
    secret = "DO_NOT_LOG_PRIVATE_TRAINING_CONTENT"
    dataset.write_bytes(
        b"\n"
        + f'{{"prompt": "{secret}"\n'.encode()
        + b'{"prompt":[],"prompt":[]}\n'
        + b'{"prompt": NaN}\n'
        + b'{"prompt":"\xff"}\n'
        + b"[]\n"
        + (json.dumps({"prompt": [{"role": "assistant", "content": 1}]}) + "\n").encode()
        + (json.dumps({"prompt": [{"role": "user", "content": secret}]}) + "\n").encode()
        + (json.dumps({"prompt": [{"role": "assistant", "content": ["bad"]}]}) + "\n").encode()
        + (json.dumps({"prompt": [{"role": "assistant", "tool_calls": [{"arguments": "[1]"}]}]}) + "\n").encode()
        + (json.dumps({"prompt": [None, _CHAT[-1]]}) + "\n").encode()
        + (json.dumps({"prompt": _CHAT}) + "\n").encode()
    )
    result = _run(dataset)
    assert result.returncode == 1
    assert secret not in result.stdout + result.stderr
    report = json.loads(result.stdout)
    assert report["rows"] == 11
    assert report["valid_rows"] == 1
    assert report["invalid_rows"] == 10
    assert report["error_counts"] == {
        "invalid_json": 4,
        "invalid_record": 1,
        "invalid_content": 1,
        "missing_assistant_turn": 1,
        "invalid_content_part": 1,
        "invalid_tool_arguments": 1,
        "invalid_message": 1,
    }
    assert report["issues"][0]["line"] == 2
    assert report["issues"][-1]["line"] == 11


def test_media_counts_and_missing_sources(tmp_path):
    dataset = tmp_path / "data.jsonl"
    _write_rows(
        dataset,
        {
            "prompt": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "image", "image": "does-not-exist.png"},
                        {"type": "image", "url": "https://private.example/asset.png"},
                        {"type": "image", "base64": "not valid base64!"},
                        {"type": "audio", "audio": "inline.wav"},
                        {"type": "video"},
                    ],
                },
                _CHAT[-1],
            ]
        },
        {"prompt": _CHAT, "audios": [{"path": "missing.wav"}]},
        {"prompt": _CHAT, "images": {"path": "s3://private/asset.png"}},
        {"prompt": _CHAT, "images": {"bytes": [1, 2, 3]}},
    )
    result = _run(dataset, "--media_root", str(tmp_path), "--max_issues", "2")
    report = json.loads(result.stdout)
    assert result.returncode == 1
    assert report["rows"] == 4
    assert report["valid_rows"] == 1
    assert report["invalid_rows"] == 3
    assert report["error_counts"] == {
        "missing_media_file": 2,
        "unsupported_media_url": 1,
        "invalid_image_base64": 1,
        "inline_audio_source": 1,
        "unsupported_media_part": 1,
        "image_placeholder_count_mismatch": 1,
        "audio_placeholder_count_mismatch": 2,
        "invalid_image_source": 1,
    }
    assert report["warning_counts"] == {"remote_media_unchecked": 1}
    assert len(report["issues"]) == 2
    assert "private" not in result.stdout + result.stderr


def test_remote_storage_paths_are_reported_without_fetching(tmp_path):
    dataset = tmp_path / "data.jsonl"
    _write_rows(dataset, {"prompt": _CHAT, "images": [{"path": "https://127.0.0.1:1/never-fetch.png"}]})
    result = _run(dataset)
    assert result.returncode == 0
    report = json.loads(result.stdout)
    assert report["valid_rows"] == 1
    assert report["warning_counts"] == {"remote_media_unchecked": 1}
    assert report["issues"] == [
        {"line": 1, "severity": "warning", "code": "remote_media_unchecked", "location": "images[0]"}
    ]


def test_prompt_only_opt_in_and_empty_dataset(tmp_path):
    dataset = tmp_path / "data.jsonl"
    _write_rows(dataset, {"prompt": [_CHAT[0]]})
    assert _run(dataset).returncode == 1
    result = _run(dataset, "--allow_prompt_only")
    assert result.returncode == 0
    assert json.loads(result.stdout)["valid_rows"] == 1
    dataset.write_text("\n\n", encoding="utf-8")
    result = _run(dataset, "--max_issues", "0")
    assert result.returncode == 1
    report = json.loads(result.stdout)
    assert report["rows"] == 0
    assert report["issues"] == []
    assert report["error_counts"] == {"empty_dataset": 1}


def test_unreadable_dataset_and_invalid_option_have_usage_exit_code(tmp_path):
    missing = _run(tmp_path / "missing.jsonl")
    assert missing.returncode == 2
    assert "Unable to open or read the dataset" in missing.stderr
    assert _run(tmp_path / "missing.jsonl", "--max_issues", "-1").returncode == 2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
