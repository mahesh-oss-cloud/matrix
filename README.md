<!-- Modified for Matrix; upstream: whitecircle/halo. -->
# Matrix

**Matrix is a Python SDK and CLI for enforcing agent policies and testing model releases.**

A support agent says a refund went through. The ticket still says *pending review*.
Matrix can check the reply against your ticket system and block it before the customer sees it.

[Run the demo](#try-runtime-safety) · [Compare two models](#try-a-support-ticket-release-check) · [Install the SDK](#quick-start) · [Training methods](human-docs/training-methods/README.md) · [Contribute](CONTRIBUTING.md)

## What Matrix adds

This repository is a fork of [Halo](https://github.com/whitecircle/halo), which provides the distributed
training engine. Matrix adds a [separate Python package](packages/matrix/) that runs these checks
without importing the engine. You can use it with a model you already serve.

| Check | How it works | Code |
| --- | --- | --- |
| Can this agent call this tool? | Check tool permissions and remaining steps before dispatch. | [Supervisor](packages/matrix/src/matrixlab/safety.py) |
| Is this reply supported by a record? | Supply a verifier that compares the proposed answer with trusted data. | [Working example](examples/matrix/supervise.py) |
| Did a release break a previously correct answer? | Pair saved predictions by ID and flag regressions even when accuracy stays flat. | [Evaluator](packages/matrix/src/matrixlab/evaluation.py) |
| Did training data reach the holdout? | Check for shared prompts, account IDs or identical media bytes across splits. | [Split audit](packages/matrix/src/matrixlab/audit.py) |

## Try runtime safety

Run the [refund example](examples/matrix/supervise.py) with Python 3.12 or newer in Bash.
It uses synthetic tickets and local callbacks. No GPU, model download or API key is required.

```bash
git clone --depth 1 https://github.com/mahesh-oss-cloud/matrix.git
cd matrix
PYTHONPATH=packages/matrix/src python3 examples/matrix/supervise.py
```

The first three lines show a request routed to review, a rejected payment claim and
a suspicious instruction stopped before the model call.

```text
pending review
output blocked by unverified
input blocked by injection
```

The final line contains decision counts. [Connect your own callbacks](human-docs/safety.md)
or [run ten policy checks](examples/matrix/safety.json) with
`PYTHONPATH=packages/matrix/src python3 -m matrixlab safety examples/matrix/safety.json`.

### Would another ticket pass your refund check?

Run the [verifier comparison](examples/matrix/verification.py) from the same checkout.

```bash
PYTHONPATH=packages/matrix/src python3 examples/matrix/verification.py
```

Both verifiers see the same proposed reply, `paid`. In the `other ticket` case,
ticket 42 is pending and ticket 43 shows a completed payment. Searching all records
accepts the reply for ticket 42. Checking its own record blocks the reply.
The script checks ten decisions across five synthetic cases and exits with an error
on a mismatch. The [verification guide](human-docs/safety.md#verifier-failures)
explains the timeout row.

## Test a policy and open the dashboard

Run the [governance suite](examples/matrix/governance.json) with Python 3.12 or newer.
It checks 16 synthetic events in four forms, including a paraphrased instruction, a tool
request from the wrong agent and personal identifiers in replies.

```bash
PYTHONPATH=packages/matrix/src python3 -m matrixlab safety examples/matrix/governance.json --red-team --dashboard governance.html
```

Open the new governance.html file locally. Switch between counts and percentages and
inspect the signals that triggered each category of decision. The report contains
aggregate counts. [Connect a model through HTTP](human-docs/safety.md#serve-a-model-over-http)
or [configure intent detection and redaction](human-docs/safety.md#check-intent-and-personal-data).

For real inference, run [live model checks](human-docs/safety.md#run-live-checks)
or configure [HTTPS and gateway limits](human-docs/gateway.md).

## Try a support ticket release check

Would you ship a new model that fixes expired invites but starts sending billing questions to the
access team? Both models in this [three-ticket example](examples/matrix/support/) get two answers
right. Matrix shows which answer broke.

From a fresh checkout, run these commands in Bash with Python 3.12 or newer. All data is synthetic.
You need no GPU, model weights or API key.

```bash
export PYTHONPATH=packages/matrix/src
d=examples/matrix/support
python3 -m matrixlab audit "$d/train.jsonl" "$d/holdout.jsonl" --key-field question --group-field account
python3 -m matrixlab evaluate "$d/candidate.jsonl" --baseline "$d/baseline.jsonl" --max-regressions 0
```

The audit passes. The comparison exits with code 1 because line 3 of the candidate file lost
an exact match. To see a data leak, replace `holdout.jsonl` with `leaky.jsonl` in the audit.
[Set up these checks in CI](human-docs/matrix.md#check-for-training-data-in-the-holdout).

## Check a multimodal dataset before training

[![Matrix launch video showing how to check a dataset and plan a training run](human-docs/assets/matrix-launch.jpg)](https://github.com/mahesh-oss-cloud/matrix/raw/refs/heads/main/human-docs/assets/matrix-launch.mp4)

[Watch the launch video](https://github.com/mahesh-oss-cloud/matrix/raw/refs/heads/main/human-docs/assets/matrix-launch.mp4) (40 seconds, 8.7 MB MP4). The demo uses synthetic data and a simulated training run.

<details>
<summary>Reproduce the missing-image check from your checkout</summary>

Run this command from the repository root in Bash. You don't need a GPU, a model download or any Python packages.

```bash
PYTHONPATH=packages/matrix/src python3 -m matrixlab dataset human-docs/assets/missing-image.jsonl
```

One of the 1,024 synthetic examples points to a missing image. Matrix reports
`missing_media_file` at `images[0]` on [line 482](human-docs/assets/missing-image.jsonl#L482)
and exits with status 1. That's the expected result. You can use the same exit code to stop a
CI job before it allocates a GPU.

</details>

## What you can train

| Method | Use case |
| --- | --- |
| Supervised fine-tuning (SFT, LoRA, QLoRA) | Adapt text and supported vision/audio models to demonstrations |
| Preference optimization (DPO, SMPO, KTO) | Learn from preferences and feedback |
| GRPO (offline, online, asynchronous environments) | Train policies with scalar or verifiable rewards |
| Distillation | Learn from teacher or self-generated targets |
| Reward, classification and embedding models | Train evaluators, classifiers and representations |
| Pre-training | Train a model from scratch with the same engine |

The engine uses Hugging Face Transformers, TRL, and Accelerate with native PyTorch FSDP2, expert,
context, tensor, expert-tensor and pipeline parallelism. See the [supported matrix](human-docs/supported-matrix.md)
before selecting a model or a parallelism combination.

### Train and reload a model

Start with the [native CPU check](human-docs/onboarding.md#run-a-native-cpu-check).
It trains tiny dense and MoE models for one step, reloads the weights and checks the logits.

On Hopper and Blackwell, select a [supported parallel layout](human-docs/parallelism.md).
FSDP2 handles data parallelism. Tensor, context, expert and pipeline sharding have
[combination limits](agent-docs/parallelism/README.md#stacking-the-dimensions).
FlashAttention, Liger fused linear cross-entropy and grouped expert GEMM depend on the model,
precision and hardware. See the [training checklist](human-docs/measurements.md).

## What's new in Matrix

- **Dataset preflight:** inspect local JSONL data before allocating GPUs. Catch malformed rows,
  invalid chat messages, missing assistant turns, bad media references and placeholder mismatches.
  Reports contain line numbers and issue codes; training examples stay local.
- **Checkpoint integrity manifests:** generate SHA-256 manifests for completed artifacts and verify
  every file after moving a model between machines or storage. Results list missing, unexpected and
  changed files.
- **Safer launcher planning:** detect conflicting container mounts before Docker or Podman starts a job.
  Repeated mounts of the same path honor the last access mode.

- **Matrix CLI and SDK:** lightweight `matrix` command and `matrixlab` Python API, with no PyTorch or CUDA dependencies.
- **Memory and batch planning:** transparent estimates for replicated dense text SFT with exact batch scheduling and hardware detection.
- **Reproducible evaluation:** paired baseline/candidate comparisons with exact match, token F1, dataset fingerprints and optional bootstrap intervals.
- **Recovery and monitoring:** checkpoint inspection and offline HTML training dashboards, without loading tensors or automatically resuming.
- **Cloud job planning:** persistent-storage-backed, bounded single-node Kubernetes GPU Job manifests, with no automatic cloud spend.

The host-side tools are tested independently of the training engine. Estimates are not measured GPU peaks;
training throughput, GPU correctness and cloud deployment have not been independently validated for Matrix.

## Quick start

### Install Matrix and plan a run

Clone the repository and use Python 3.12 or newer:

```bash
git clone https://github.com/mahesh-oss-cloud/matrix.git
cd matrix
pip install ./packages/matrix
matrix --help

# Try a synthetic dense model; use real parameters for your own model.
matrix plan --parameters 1000000000 --hidden-size 2048 --layers 20 \
  --sequence-length 1024 --gpu-memory-gib 24 --trainable-parameters 10000000

# Validate your own dataset before launch.
matrix dataset data/train.jsonl --conversation-field messages
```

### Train, evaluate and recover

Build the GPU runtime from **this checkout** and install the compatible launcher:

```bash
pip install ./packages/whitehalo
make build-blackwell     # for Hopper: make build-hopper
docker tag halo:blackwell matrix:dev  # use the compatibility image built locally

# Offline launch plan. Add --check for the launcher's preflight, --execute to start training.
matrix launch sft examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml \
  --image matrix:dev --gpus 1 --override report_to=none

# Evaluate saved model predictions and view a recorded training run.
matrix evaluate candidate.jsonl --baseline baseline.jsonl --bootstrap-samples 1000 --seed 42
matrix status checkpoints/my-run
matrix dashboard checkpoints/my-run --output run-report.html
matrix checkpoint create --directory checkpoints/my-run/checkpoint-500 --manifest checkpoint.json
```

See the [Matrix SDK and CLI guide](human-docs/matrix.md) for memory estimates, data formats, exact
resume review, and Kubernetes job planning. See [Installation](human-docs/installation.md) for the
runtime's NVIDIA drivers, hardware compatibility, and storage requirements.

Existing engine imports, `halo` container commands, and the `whitehalo` launcher are compatibility
interfaces; their upstream prebuilt images and published package are not Matrix releases.

## Documentation

| Guide | What it covers |
| --- | --- |
| [Start here](human-docs/README.md) | Installation, configuration and training guides |
| [Runtime safety](human-docs/safety.md) | Tool permissions, review routing, verification and live tests |
| [Matrix SDK and CLI](human-docs/matrix.md) | Memory planning, evaluation, monitoring and cloud job export |
| [Choosing a method](human-docs/choosing-a-method.md) | Data requirements and objectives |
| [CLI](human-docs/cli.md) | Training, inference and data/checkpoint tools |
| [Launcher and SDK](human-docs/whitehalo.md) | Host-side job planning |
| [Parallelism](human-docs/parallelism.md) | Distributed training layouts |
| [Checkpoints](human-docs/checkpoints.md) | Save, resume, export and serving |
| [Technical reference](agent-docs/README.md) | Model integration, kernels and internals |

## Repository layout

| Directory | Purpose |
| --- | --- |
| `halo/` | Upstream-compatible model, trainer and distributed engine |
| `examples/` | Training recipes organized by method and family |
| `scripts/` | Training commands, offline validation, inference and checkpoint tools |
| `packages/matrix/` | Matrix-native CLI and Python SDK |
| `packages/whitehalo/` | Compatibility runtime launcher |
| `tests/` | CPU and GPU regression tests |
| `human-docs/`, `agent-docs/` | User and technical documentation |

## Benchmarks

[Compare matched runs](human-docs/measurements.md#compare-three-engines) with Matrix, TRL and Megatron Bridge.

The [performance guide](human-docs/performance.md) preserves upstream Halo measurements and
their hardware and test conditions. They are historical upstream results. Contributions that measure throughput, peak memory or quality on this checkout are welcome.

## Contributing

Start with a reproducible issue or a focused pull request. Read [CONTRIBUTING.md](CONTRIBUTING.md)
for tests, reviews, and disclosures when using AI assistance.

Suggested work: reproduce the GPU test matrix, extend preflight to preference and RL datasets,
extend evaluation to task-specific metrics, and improve first-time multimodal runs.

## Acknowledgments

Matrix is based on [Halo 1.3.2](https://github.com/whitecircle/halo) at commit
`f8424d3e40b592094a49a57fd72e05b75739a84f`. Matrix is independent of White Circle.
The project also builds on the following open-source work.

- **[Hugging Face](https://huggingface.co)**: Transformers, TRL, Accelerate, Datasets, and PEFT.
- **[Liger Kernel](https://github.com/linkedin/Liger-Kernel)**: fused cross-entropy, SwiGLU, and RMSNorm.
- **[FlashAdamW](https://github.com/databricks/flashoptim)** by Databricks AI Research: memory-efficient
  AdamW with quantized optimizer states and compact master weights.
- **[DeepEP](https://github.com/deepseek-ai/DeepEP)** and **[DeepGEMM](https://github.com/deepseek-ai/DeepGEMM)**
  by DeepSeek-AI: expert communication and grouped GEMM. Halo's aux-loss-free router balancing also
  follows the approach introduced with DeepSeek-V3.
- **[Mixture-of-Kittens](https://github.com/cursor/mixture-of-kittens)**: the fused MoE kernels behind the
  opt-in `moe_backend: mok`.
- **[Flash Attention](https://github.com/Dao-AILab/flash-attention)** by Tri Dao and contributors:
  FA2, FA3, and FA4.
- **[vLLM](https://github.com/vllm-project/vllm)**: the rollout/serving engine behind online and
  environmental RL.
- **[PyTorch](https://pytorch.org)**: DTensor, FSDP2, and `torch.distributed`.
- **[SGLang](https://github.com/sgl-project/sglang)**: the alternative rollout engine, with NCCL weight
  synchronization, for multi-turn environment RL.
- **[SDPG](https://arxiv.org/abs/2606.04036)**, led by researchers at UCLA: self-distilled policy
  gradient for online reinforcement learning.

DeepEP is built from upstream at a pinned commit in the training image and keeps its upstream license;
the build pins, Flash Attention's included, live in the [`Dockerfile`](Dockerfile).
See [`pyproject.toml`](pyproject.toml) for the full dependency set.

The original Halo project is maintained by **[White Circle](https://whitecircle.com)**.

<br/>

## License

Matrix is open source under the [Apache License 2.0](LICENSE). Contributions are welcome.
See [CONTRIBUTING.md](CONTRIBUTING.md) for the development workflow and [NOTICE](NOTICE) for attribution.
