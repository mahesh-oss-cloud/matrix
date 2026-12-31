import json
import runpy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

_SCRIPT = Path(__file__).resolve().parents[3] / "examples/matrix/onboard.py"


def _generate(path, *args):
    return subprocess.run(
        [sys.executable, str(_SCRIPT), *args, "--output", str(path)], capture_output=True, text=True, check=False
    )


def test_generator_refuses_invalid_inputs_and_overwrite(tmp_path):
    path = tmp_path / "fixture.py"
    for args in [('broken"',), ("test", "--moe-block", "x.y"), ("test", "--moe-block", "")]:
        assert _generate(path, *args).returncode == 2
        assert not path.exists()
    path.write_text("existing")
    assert _generate(path, "test").returncode == 2
    assert path.read_text() == "existing"


@pytest.mark.parametrize("moe", [True, False])
def test_native_contract(tmp_path, monkeypatch, moe):
    path = tmp_path / "check.py"
    args = ["--multimodal", "--moe-block", "SparseBlock"] if moe else []
    assert _generate(path, "test", *args).returncode == 0
    factory = Mock()
    class_name = "AutoModelForImageTextToText" if moe else "AutoModelForCausalLM"
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(**{class_name: factory}))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(equal=lambda a, b: a == b))
    probe = runpy.run_path(str(path))
    config = tmp_path / "config.json"
    config.write_text('{"model_type":"other"}')
    with pytest.raises(ValueError, match="model_type"):
        probe["load"](tmp_path)
    factory.from_pretrained.assert_not_called()
    config.write_text(json.dumps({"model_type": "test"}))
    model = Mock()
    info = {"missing_keys": ["w"]}
    factory.from_pretrained.return_value = (model, info)
    with pytest.raises(ValueError, match="missing_keys"):
        probe["load"](tmp_path)
    info.clear()
    if moe:
        model.modules.return_value = []
        with pytest.raises(ValueError, match="SparseBlock"):
            probe["load"](tmp_path)
        model.modules.return_value = [type("SparseBlock", (), {})()]
    model.save_pretrained.side_effect = lambda work: (Path(work) / "config.json").write_text(config.read_text())
    weight = SimpleNamespace(dtype="float32", value=1)
    model.state_dict.return_value = {"w": weight}
    assert probe["check_round_trip"](tmp_path, tmp_path) == 1
    kwargs = factory.from_pretrained.call_args.kwargs
    assert kwargs["local_files_only"] and kwargs["use_safetensors"] and not kwargs["trust_remote_code"]
    model.state_dict.side_effect = [{"w": weight}, {"w": SimpleNamespace(dtype="float32", value=2)}]
    with pytest.raises(ValueError, match="dtype"):
        probe["check_round_trip"](tmp_path, tmp_path)
