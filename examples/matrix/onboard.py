"""Generate a single-file native Transformers checkpoint probe for one model family."""

import argparse
import re
from pathlib import Path
from string import Template

_PROBE = Template('''"""Native Transformers checkpoint probe for $family."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from transformers import $factory

MODEL_TYPE = "$family"
MOE_BLOCK = $block


def load(directory):
    """Read local safetensors with the stock loader and check the requested family."""
    directory = Path(directory)
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    if config.get("model_type") != MODEL_TYPE:
        raise ValueError(f"Expected model_type {MODEL_TYPE} in the top-level config.")
    model, info = $factory.from_pretrained(
        directory,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        use_kernels=False,
        dtype="auto",
        output_loading_info=True,
    )
    for field in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        if info.get(field):
            raise ValueError(f"Investigate {field} before training or serving this model.")
    if MOE_BLOCK and not any(type(layer).__name__ == MOE_BLOCK for layer in model.modules()):
        raise ValueError(f"Expected at least one {MOE_BLOCK} in the loaded model.")
    return model


def check_round_trip(source, scratch):
    """Compare the full state dict after a native save and reload of a small fixture."""
    original = load(source)
    with TemporaryDirectory(dir=scratch) as work:
        original.save_pretrained(work)
        restored = load(work)
        left, right = original.state_dict(), restored.state_dict()
        if not left or left.keys() != right.keys():
            raise ValueError("Check state dictionary names and coverage.")
        for name, tensor in left.items():
            if tensor.dtype != right[name].dtype or not torch.equal(tensor, right[name]):
                raise ValueError(f"Check dtype and values of {name}.")
        return len(left)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Small local safetensors checkpoint directory.")
    parser.add_argument("--scratch", required=True, type=Path, help="Existing directory for one temporary export.")
    args = parser.parse_args()
    count = check_round_trip(args.source, args.scratch)
    print(json.dumps({"model_type": MODEL_TYPE, "matched_tensors": count}))
''')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_type", help="Top-level config.json model_type.")
    parser.add_argument("--moe-block", help="Require this exact routed block class name.")
    parser.add_argument("--multimodal", action="store_true", help="Use AutoModelForImageTextToText.")
    parser.add_argument("--output", type=Path, required=True, help="New Python file.")
    args = parser.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_][a-zA-Z0-9_.-]*", args.model_type):
        parser.error("Use a model type containing letters, digits, underscores, hyphens or periods.")
    if args.moe_block is not None and not args.moe_block.isidentifier():
        parser.error("Supply a Python class name for --moe-block.")
    if args.output.suffix != ".py":
        parser.error("Choose a new .py file.")
    source = _PROBE.substitute(
        family=args.model_type,
        block=repr(args.moe_block),
        factory="AutoModelForImageTextToText" if args.multimodal else "AutoModelForCausalLM",
    )
    try:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(source)
    except OSError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
