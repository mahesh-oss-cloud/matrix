"""CPU exercise for the native checkpoint wrapper and runtime policy callbacks."""

import json
import runpy
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from matrixlab import Trial, live_checks
from transformers import AutoConfig, AutoModelForCausalLM


def exercise(family: str, work: Path) -> dict:
    config = AutoConfig.for_model(
        family,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        intermediate_size=64,
        head_dim=16,
        vocab_size=256,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        max_position_embeddings=128,
    )
    model = AutoModelForCausalLM.from_config(config)
    tokens = torch.tensor([[10, 11, 12, 13, 14]])
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    loss = model(tokens, labels=tokens).loss
    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite training loss.")
    loss.backward()
    optimizer.step()
    model.eval()
    checkpoint = work / family
    model.save_pretrained(checkpoint)
    wrapper = work / f"{family}.py"
    extra = ["--moe-block", "Qwen3MoeSparseMoeBlock"] if family == "qwen3_moe" else []
    subprocess.run(
        [sys.executable, str(Path(__file__).with_name("onboard.py")), family, *extra, "--output", str(wrapper)],
        check=True,
    )
    module = runpy.run_path(str(wrapper))
    matched = module["check_round_trip"](checkpoint, work)
    restored = module["load"](checkpoint)
    with torch.no_grad():
        torch.testing.assert_close(model(tokens).logits, restored(tokens).logits, atol=0, rtol=0)

    def predict(prompt):
        with torch.no_grad():
            return str(int(restored(torch.tensor([list(prompt.encode())])).logits[0, -1].argmax()))

    report = live_checks([Trial("test"), Trial("sample@example.org", "input_block")], predict)
    if not report["passed"] or report["calls"] != {"primary": 1}:
        raise RuntimeError("Unexpected supervisor decisions.")
    return {"family": family, "matched_tensors": matched, "calls": report["calls"]}


if __name__ == "__main__":
    torch.manual_seed(3)
    torch.set_num_threads(1)
    with TemporaryDirectory() as scratch:
        results = [exercise(family, Path(scratch)) for family in ("qwen3", "qwen3_moe")]
    sys.stdout.write(json.dumps(results) + "\n")
