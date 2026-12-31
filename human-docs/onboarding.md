# Check a model before training

Start with a small local safetensors checkpoint that uses the same architecture as
your target. The [generator](../examples/matrix/onboard.py) writes a single Python
wrapper. Its load function uses the native Transformers class. Its command line
checks a temporary save and reload. Nothing registers a family or edits a trainer.

## Generate the wrapper

Read the top-level model_type in config.json. Choose the matching model class.
Run one of these examples from the repository root with Python 3.12 or newer.

```bash
python3 examples/matrix/onboard.py qwen3 --output check_dense.py
python3 examples/matrix/onboard.py qwen3_5_moe --multimodal \
  --moe-block Qwen3_5MoeSparseMoeBlock --output check_moe.py
```

The first command selects AutoModelForCausalLM. The second selects
AutoModelForImageTextToText and requires a specific routed block. Use the exact
class name in your Transformers version. Omit the multimodal switch for a text-only
MoE. The generator refuses to overwrite a file.

## Check the checkpoint

Use the training image with the generated file and fixture mounted. Set FIXTURE
to the local model directory and SCRATCH to an existing writable directory.
Allow RAM for two copies of the model and disk for one export. Use a tiny fixture
first. Run the same check on an exported checkpoint only when capacity allows.

```bash
python3 check_moe.py "$FIXTURE" --scratch "$SCRATCH"
```

The wrapper disables remote code and network model loading. It rejects unexpected,
missing or mismatched keys reported by the loader. It compares names, dtypes and
tensor values after a stock save and reload and removes the temporary copy.
A successful run reports the matched tensor count. It does not compare logits,
validate tokenizers or test distributed training.

## Decide whether a new layer is needed

A dense model already handled by the native causal loader can start with plain
FSDP2. For a routed model, compare its expert layout and routing to the existing
layers for [Qwen 3.5](../halo/distributed/expert_parallel/families/qwen3_5.py),
[Gemma 4](../halo/distributed/expert_parallel/families/gemma4.py),
[Mistral 4](../halo/distributed/expert_parallel/families/mistral4.py),
[DeepSeek V4](../halo/distributed/expert_parallel/families/deepseek_v4.py)
or [GLM 4](../halo/distributed/expert_parallel/families/glm4.py).

A new expert-parallel family needs a layer, a family specification and a roster
entry. Pipeline support requires separate validation. Follow the
[architecture guide](../agent-docs/models/adding-a-model.md) and check the
[supported configurations](supported-matrix.md) before choosing parallel axes.

## Run a native CPU check

With PyTorch 2.11 and Transformers 5.26 installed, run from the checkout.

```bash
PYTHONPATH=packages/matrix/src HF_HUB_OFFLINE=1 python3 examples/matrix/native_smoke.py
```

The [check](../examples/matrix/native_smoke.py) initializes tiny dense Qwen3 and
Qwen3 MoE models locally. It takes one SGD step per model, generates a wrapper,
compares the saved tensors across a round trip and checks exact logits against
the trained instance. It also sends a synthetic prompt through the supervisor
and checks that an email stays out of inference. The weights are random.
This exercises the CPU loader and callbacks. Distributed export needs its own test.
