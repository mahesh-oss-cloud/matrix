<!-- Modified for PostTrain Lab; upstream: whitecircle/halo. -->
# PostTrain Lab

A source-available engineering toolkit for post-training large language and multimodal models.

[Quick start](#quick-start) · [Training methods](human-docs/training-methods/README.md) ·
[Examples](examples/) · [Technical reference](agent-docs/README.md) · [Contributing](CONTRIBUTING.md)

PostTrain Lab is an independent derivative of [Halo by White Circle](https://github.com/whitecircle/halo),
based on Halo 1.3.2 at commit `f8424d3e40b592094a49a57fd72e05b75739a84f`.
It retains the upstream training engine and its license, and adds tools for finding issues before
a run and verifying artifacts after it. It is not affiliated with White Circle.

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

## What's new in this derivative

- **Dataset preflight:** inspect local JSONL data before allocating GPUs. Catch malformed rows,
  invalid chat messages, missing assistant turns, bad media references and placeholder mismatches.
  Reports contain line numbers and issue codes; training examples stay local.
- **Checkpoint integrity manifests:** generate SHA-256 manifests for completed artifacts and verify
  every file after moving a model between machines or storage. Results list missing, unexpected and
  changed files.
- **Safer launcher planning:** detect conflicting container mounts before Docker or Podman starts a job.
  Repeated mounts of the same path honor the last access mode.

These tools are tested independently of the training engine; the GPU training and benchmarks have
not been rerun for this derivative.

## Quick start

### Inspect data and checkpoints without GPUs

Clone the repository and use Python 3.12:

```bash
git clone https://github.com/mahesh-oss-cloud/posttrain-lab.git
cd posttrain-lab

# Try a small synthetic record first.
printf '%s\n' '{"prompt":[{"role":"user","content":"Hello"},{"role":"assistant","content":"Hi!"}]}' > /tmp/posttrain-demo.jsonl
python scripts/before_training/dataset_preflight.py /tmp/posttrain-demo.jsonl

# Inspect your own data if it uses the "messages" field.
python scripts/before_training/dataset_preflight.py data/train.jsonl --conversation_field messages

python scripts/after_training/checkpoint_manifest.py create \
    --input_dir checkpoints/run/checkpoint-500 --output_path checkpoint-500.manifest.json

python scripts/after_training/checkpoint_manifest.py verify \
    --input_dir /path/to/copied/checkpoint-500 --manifest checkpoint-500.manifest.json
```

See [data validation](human-docs/data.md#check-local-jsonl-before-training) and
[checkpoint integrity](human-docs/checkpoints.md#verify-checkpoint-transfers).

### Run training

Build the upstream-compatible GPU runtime from **this checkout**. Published `whitehalo` PyPI packages and White Circle ECR images belong to upstream Halo.

```bash
# B200/B300
make build-blackwell

# H100/H200 instead
make build-hopper

cp .env.example .env
make train METHOD=sft CONFIG=examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml NPROC=1
```

For Hopper, add `IMAGE=halo:hopper` to `make train`. Check
[Installation](human-docs/installation.md) for NVIDIA drivers, GPU requirements, cache and disk
setup. Add `EXTRA="--report_to=none"` when running without Weights & Biases credentials.

Inside the locally built container, the compatible engine CLI is still called `halo`:

```bash
halo launch --list
halo launch sft examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml
halo launch sft examples/sft/qwen3_5/qwen3.5-35b-a3b-ultrachat-ep.yaml -n 8
halo run --list
```

You can install the lightweight launcher from this checkout with
`pip install ./packages/whitehalo`. Use local images to run the derivative; the existing
`whitehalo setup` command targets upstream distributions.

## Documentation

| Guide | What it covers |
| --- | --- |
| [Start here](human-docs/README.md) | Installation, configuration and training guides |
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
| `packages/whitehalo/` | Lightweight launcher and Python SDK |
| `tests/` | CPU and GPU regression tests |
| `human-docs/`, `agent-docs/` | User and technical documentation |

## Benchmarks

The [performance guide](human-docs/performance.md) preserves upstream Halo measurements and
their hardware and test conditions. They are historical upstream results. Contributions that measure throughput, peak memory or quality on this checkout are welcome.

## Contributing

Start with a reproducible issue or a focused pull request. Read [CONTRIBUTING.md](CONTRIBUTING.md)
for tests, reviews, and disclosures when using AI assistance.

Suggested work: reproduce the GPU test matrix, extend preflight to preference and RL datasets,
add reproducible evaluation comparisons, and improve documentation for first-time multimodal runs.

## Acknowledgments

Halo builds on open-source work, in particular:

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

This derivative is distributed under the complete **Halo License**: the Apache License 2.0
([`APACHE-2.0.txt`](APACHE-2.0.txt)) as modified by the Supplemental Terms in [`LICENSE`](LICENSE).
Copyright © 2026 White Circle, PBC.

In plain terms: free to use, modify, self-host, and to train your own models and ship them in your
own products, at any scale. The one commercial condition is offering Halo's training functionality
to third parties as a service: that's free up to US \$20M in such revenue over any 12 months, and
above that requires a commercial agreement with White Circle. A model that anyone over \$20M in annual
revenue trains with Halo and then publicly releases or commercially deploys must carry a "Trained with Halo" credit.

Questions or commercial licensing: [halo@whitecircle.ai](mailto:halo@whitecircle.ai).
