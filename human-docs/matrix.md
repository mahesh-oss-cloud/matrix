# Matrix SDK and CLI

Matrix is the host-side interface for preparing, evaluating and operating LLM and multimodal
training runs. It is a separate, dependency-free Python package; it does not import the GPU
training engine. The existing engine imports, recipes and container tags remain compatible.

## Install

From your Matrix checkout, with Python 3.12 or newer:

```bash
pip install ./packages/matrix
matrix --version
matrix --help
```

For actual Docker or Podman training, also install the compatible launcher from the same checkout
and [build the runtime image](installation.md#2-get-the-image). The `matrix launch` command
requires an explicit image and does not pull one automatically.

```bash
pip install ./packages/whitehalo
make build-blackwell
# Or make build-hopper and tag that image instead.
docker tag halo:blackwell matrix:dev
```

The Matrix package distribution is `matrixlab-toolkit` and the Python import is `matrixlab`.
Install it from the checkout, not from a similarly named package on an external registry.

## Plan a training run

Estimate the memory per device and a schedule that exactly matches a target global batch size.
Supply the base parameter count, hidden size, layer count, vocabulary size, max sequence length,
and trainable adapter parameter count from your own model and adapter configuration. For example,
this is a synthetic one-billion-parameter dense text model:

```bash
matrix plan --parameters 1000000000 --hidden-size 2048 --layers 20 \
  --sequence-length 1024 --vocab-size 128000 --method lora \
  --trainable-parameters 10000000 --gpu-count 1 --gpu-memory-gib 24 \
  --global-batch-size 16
```

Use `matrix hardware` to read current NVIDIA driver-reported memory, or `--detect-gpus` instead of
`--gpu-memory-gib` to plan against the least free memory among the first requested devices (all
reported devices if `--gpu-count` is omitted). This is not a scheduler allocation or CUDA visibility
check. Use manual values if you plan for a specific GPU assignment. Check the runtime's supported
model and hardware combination before launching.

The report includes memory by component, headroom, assumptions, the recommended number of devices,
per-device batch size, gradient accumulation steps and feasibility. Exit codes are 0 for a fitting
estimate, 1 for an infeasible estimate and 2 for invalid inputs. This is a heuristic for replicated
dense **text SFT** with BF16 weights/compute, FP32 gradients/Adam state and memory-efficient attention.
It covers full, LoRA and QLoRA sizing, not actual GPU allocations. It takes no memory credit for
FSDP or other sharding, and does not model multimodal towers, MoE, preference objectives or RL
rollout servers. Always profile a short representative run before committing to a long job.

## Validate datasets and launch

The dataset and checkpoint commands call the utilities in your Matrix repository checkout. Run
from that checkout or pass `--repo PATH`.

```bash
matrix dataset data/train.jsonl --conversation-field messages --media-root data
matrix launch sft examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml \
  --image matrix:dev --gpus 1 --override report_to=none
```

By default, `launch` returns the argument vector and does not execute it. Add `--check` to request
an actual dry run from the locally installed launcher (which may inspect Docker, GPUs and storage).
Add `--execute` only when you want to allocate the GPUs and start training. Pass an explicit
`--scratch` directory on a verified volume, and `--env-file` when gated models or storage credentials
are required. The default is no environment file, no AWS mount, no host network and no ptrace
capability. Recipes requiring a separate rollout server or specialized networking may need the
[advanced compatible launcher](whitehalo.md). Do not include secrets in CLI overrides, which
are visible in the plan and local process arguments.

## Evaluate predictions and compare checkpoints

Run inference with your selected model on a fixed held-out benchmark, then export each model's text
predictions as UTF-8 JSON Lines, one row per stable ID. Exactly `id`, `reference`, `prediction`
string fields are required. A vision model may produce text predictions for the same evaluation,
but the evaluator does not itself load images or models.

```json
{"id":"sample-1","reference":"Paris","prediction":"paris"}
{"id":"sample-2","reference":"blue sky","prediction":"sky"}
```

```bash
matrix evaluate candidate.jsonl
matrix evaluate candidate.jsonl --baseline baseline.jsonl \
  --bootstrap-samples 1000 --seed 42 --output comparison.json
```

Results contain macro-average normalized exact match and multiset whitespace-token F1 (0–1), with
Unicode NFKC, case folding and whitespace collapse; punctuation is preserved. The paired comparison
requires identical row IDs and reference strings in both files, regardless of row order. It reports
candidate-minus-baseline deltas and optional seeded, paired 95% percentile bootstrap intervals.
File SHA-256 fingerprints, metric specification and Unicode version identify the data and protocol;
raw predictions and IDs are not in the summary. This is a narrow answer-matching metric, not a
substitute for subjective quality, task-specific metrics, or independently executed inference.

## Inspect and recover runs

```bash
matrix status checkpoints/my-run
matrix dashboard checkpoints/my-run --output run-report.html
matrix checkpoint create --directory checkpoints/my-run/checkpoint-500 --manifest ckpt-500.json
matrix checkpoint verify --directory /path/to/copied/checkpoint-500 --manifest ckpt-500.json
```

Open `run-report.html` in a browser. The dashboard is a static local snapshot of the saved trainer
state: latest step and epoch, metric history, and checkpoint inventory. It is not live GPU telemetry.
Inspect a quiescent run for reliable results. The recovery report excludes uncommitted saves,
identifies incomplete or unfamiliar weight layouts, and highlights a locally supported candidate only
when checkpoint files and optimizer, scheduler and RNG state evidence are present. It never restores
or unpickles state. Verify a trusted SHA-256 manifest, original model revision, recipe, optimizer
configuration and distributed rank topology before resuming. Keep `allow_optimizer_warm_restart: false`
when exact resume is required, and follow the engine's [checkpoint guidance](checkpoints.md).

## Plan a cloud GPU job

For a cluster that already has a compatible NVIDIA GPU device plugin, a suitable node pool, and an
existing persistent volume claim, export a single-node Kubernetes Job. Your training image must be
built from the Matrix checkout and accessible from the cluster. No cluster is contacted or provisioned.

```bash
matrix cloud --name sft-example --namespace training \
  --image registry.example/matrix:verified-build --method sft \
  --config /matrix-data/recipes/sft.yaml --claim training-data \
  --gpus 2 --cpus 8 --memory-gib 64 --shm-gib 16 \
  --deadline-seconds 14400 --output job.json
```

Review the GPU compatibility, resources, storage, config, registry credentials and namespace before
submitting. Put your recipe and datasets in the claim; paths in the config must resolve inside the
container. Checkpoints go to `/matrix-data/runs/sft-example`, and model caches live on the claim.
The generated Job has a runtime deadline and no automatic retry. It does not mount any credentials,
provision infrastructure or configure external rollout services. Private images/models need appropriate
credentials configured separately. Prefer an immutable image digest. Check `/dev/shm`, NCCL support,
permissions and device exposure with the cluster administrator before a real run. The manifest is
structurally tested; cluster submission and training have not been validated in this environment.

When ready, `kubectl --context YOUR_CONTEXT apply -f job.json` submits the reviewed manifest and can
incur GPU charges. `kubectl --context YOUR_CONTEXT -n training logs -f job/sft-example` follows it.

## Python SDK

The same planning and operations functions are available without invoking subprocesses:

```python
from matrixlab import PlanningRequest, plan_training, evaluate, compare, inspect_run

report = plan_training(PlanningRequest(
    parameters=1_000_000_000, hidden_size=2048, layers=20,
    sequence_length=1024, gpu_memory_gib=24, trainable_parameters=10_000_000,
))
print(report["recommendation"])
quality = compare("baseline.jsonl", "candidate.jsonl", bootstrap_samples=1000, seed=42)
status = inspect_run("checkpoints/my-run")
```

`KubernetesJob` and `build_kubernetes_job` return a manifest dictionary. `build_launch_argv` returns
an explicit argument vector. `probe_gpus` uses `nvidia-smi` with a timeout; `render_dashboard`
returns an HTML string. No Python GPU dependencies are required by this package.

## Test the host-side package

```bash
cd packages/matrix
python -m pytest -q
```

Install pytest in your development environment first. The regression tests use synthetic files and
mocked hardware; the GPU runtime, kernels, and distributed training have separate test requirements.
