# Installation

> Modified for Matrix.

The Matrix training engine runs in a Docker (or rootless Podman) image with the full Python stack, including PyTorch 2.11
(CUDA 13), Transformers, TRL, Flash Attention, and DeepEP. Don't `pip install` the training stack on
the host, since the compiled kernels only exist in the image.

For a CLI and Python SDK on the host, install Matrix from this checkout. The compatible launcher checks
your setup and launches containers without compiling ML dependencies. Build the local training
image before launching:

```bash
pip install ./packages/matrix ./packages/whitehalo
matrix --help
matrix hardware
```

See the [Matrix SDK](matrix.md) and [compatible launcher](whitehalo.md) for planning, rootless Podman and the
JSON mode for agents. The manual steps below do the same work with the repo and Docker directly.

You need an NVIDIA driver R580 or newer on the host
([Docker](../agent-docs/infrastructure/docker.md) ↗), Docker with the NVIDIA Container Toolkit (or
rootless Podman with NVIDIA CDI), and git. The images are x86_64 only, so Grace-based GB200/GB300
hosts (aarch64) need an arm64 build, which the Dockerfile does not support.

## 1. Clone the repo

The configs, scripts and `make` targets live in the repo:

```bash
git clone https://github.com/mahesh-oss-cloud/matrix.git
cd matrix
```

## 2. Get the image

Pick the image that matches your GPUs:

| GPU | Image | Attention |
| --- | --- | --- |
| B200 / B300 | `halo:blackwell` | Flash Attention 4 + 2 |
| H100 / H200 | `halo:hopper` | Flash Attention 3 + 2 |
| A100, RTX 3060 / 3090 / 4090 (single GPU, LoRA/QLoRA) | `halo:blackwell` | Flash Attention 2 / SDPA; no DeepEP; not validated |
| RTX PRO 6000, RTX 50-series (no expert parallelism) | `halo:blackwell` | Flash Attention 2 / SDPA; no DeepEP, which needs NVLink between the GPUs; not validated |

On a 12 GB card you can run the [Qwen3-4B QLoRA recipe](../examples/sft/qwen3/qwen3-4b-ultrachat-qlora.yaml)
as is, and the [LoRA recipe](../examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml) with the settings in its
header. One person ran both on an RTX 3060, once each, and they peaked at 7.7 and 10.0 GiB
([#255](https://github.com/whitecircle/halo/issues/255)).

Build the Matrix training image from this checkout (no registry credentials needed):

```bash
make build-blackwell     # or: make build-hopper
docker tag halo:blackwell matrix:dev  # or tag halo:hopper
```

The build's compatibility tags are retained for existing recipes and `make` targets, which default
to `halo:blackwell`. On Hopper, pass `IMAGE=halo:hopper` to `make` and set `TRAIN_IMAGE=halo:hopper`
for compose. Use `matrix:dev` as the explicit local image for `matrix launch`.

The original prebuilt registry images are upstream releases (not Matrix builds). Their versioned
release tags and rollout images are documented in the [compatible launcher guide](whitehalo.md).

A published image contains its release's dependencies, so use it with the checkout of that release's tag.
`main` moves ahead of the published images between releases, and a checkout of `main` needs an image built
from it. Mixing the two across the move to transformers 5.26.0 makes `import halo` fail in both directions:
a checkout on that pin fails on a 1.3.0 image, and an older checkout fails on an image built on the pin.

The first build is slow because it compiles DeepEP from source in both images, plus DeepGEMM and
Mixture-of-Kittens in the Blackwell one and Flash Attention in the Hopper one. Mixture-of-Kittens,
the kernels behind `moe_backend: mok`, is not in the published images of 1.3.1 and earlier, and it
is built for B300 alone, so that setting needs B300 GPUs and the Blackwell image of 1.3.2 or later.

## 3. Create a `.env` file

Put your secrets in `.env` at the repo root. `.env.example` is a template:

```bash
# gated models and datasets on the HuggingFace Hub
HF_TOKEN=hf_...
# Weights & Biases logging
WANDB_API_KEY=...
# only for s3:// datasets
AWS_ACCESS_KEY_ID=...
AWS_SECRET_ACCESS_KEY=...
AWS_DEFAULT_REGION=...
```

You can omit any key you don't need, and a run on a public model without tracking works with an
empty file. Keep each comment on its own line, as `docker run --env-file` reads everything after `=`
as the value.

Halo never loads `.env` itself. A `docker run` you type needs `--env-file .env`, but `make train`
and the `training` service in `docker-compose.vllm.yml` pass it for you.

## 4. Point caches at a large disk

Model weights, dataset caches and checkpoints can add up to hundreds of gigabytes, and the root
filesystem is usually too small to hold them. Find your large volume and check its size. Note that a
path called `/mnt` may still be on the root disk.

```bash
df -h                             # find the volume with real space
findmnt -T /mnt -no TARGET,AVAIL  # the filesystem that actually holds /mnt
```

The container points `HF_HOME`, `HF_DATASETS_CACHE`, `TMPDIR` and `HALO_DATA_ROOT`
([what each holds](environment-variables.md#paths)) at that volume, but checkpoints go to the
recipe's `output_dir`, which is relative to the repo root (`checkpoints/<run>`). Either clone the
repo onto that volume or pass `--output_dir=/path/to/large-volume/checkpoints/<run>` at launch.

## 5. Start a container

From the repo root:

```bash
D=/path/to/large-volume   # the volume you checked in step 4
docker run --rm -it --gpus all \
    --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 --shm-size=128g \
    --cap-add=SYS_PTRACE --env-file .env \
    -e HF_HOME="$D/hf" -e HF_DATASETS_CACHE="$D/hf/datasets" \
    -e TMPDIR="$D/tmp" -e HALO_DATA_ROOT="$D" \
    -v "$(pwd)":/workspace -v "$D:$D" -v ~/.aws:/root/.aws -w /workspace \
    halo:blackwell bash
```

- `--ipc=host`, `--shm-size=128g` and the two ulimits are for NCCL across GPUs, a rollout server in a
  second container and the environment sandbox. You don't need any of them for one process on one GPU,
  except to raise `--shm-size` when the batches your DataLoader workers hold at once (workers × prefetch
  factor) outgrow docker's 64 MB `/dev/shm`, and to keep the stack ulimit when an environment grades
  compiled programs in the local sandbox
  ([what each flag does](../agent-docs/infrastructure/docker.md#standard-training-launch) ↗).
- `--cap-add=SYS_PTRACE` lets you attach py-spy to a hung run. Without it, you can only do that on
  hosts where `kernel.yama.ptrace_scope` is 0.
- For an RL run, add `--network host` so the trainer can reach a rollout server
  that compose started on the same host.
- Drop `-v ~/.aws:/root/.aws` unless you read S3 through your AWS profile.

`make train` runs the same command, but with `--network host` and without `--cap-add=SYS_PTRACE`. It
mounts the volume named by `HALO_SCRATCH`, or when that is unset, the local mount other than `/`
with the most free space:

```bash
make train CONFIG=examples/sft/qwen3/qwen3-4b-ultrachat.yaml NPROC=8
```

If your Docker default runtime rejects `--gpus` (e.g. `sysbox-runc`), set `DOCKER_RUNTIME=nvidia` on
any `make` target.

## 6. Verify

Inside the container:

```bash
nvidia-smi                                                   # GPUs visible
python -c "import torch; print(torch.cuda.is_available())"   # True
halo launch --list                                           # CLI works, methods indexed
```

If a check fails, the usual causes are a missing `--gpus all`, the wrong image
for your GPU architecture, or a missing NVIDIA Container Toolkit. See
[Troubleshooting](troubleshooting.md).

## Next steps

Start with [Quickstart](quickstart.md) to run your first job, then
[Writing a config](configuration.md) to change it. See
[Docker](../agent-docs/infrastructure/docker.md) ↗ for image internals, the multi-container RL setup
and registry publishing. Building outside the image is unsupported, but
[DeepEP](../agent-docs/infrastructure/deepep.md) ↗ and
[Flash Attention](../agent-docs/optimization/flash-attention.md) ↗ list the pins you'd need.
