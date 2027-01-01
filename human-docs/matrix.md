# Matrix SDK and CLI

Use the `matrixlab` Python SDK to [enforce agent permissions](safety.md) and the
`matrix` CLI to [check a model release](../README.md#try-a-support-ticket-release-check).
Both ship in [one package](../packages/matrix/) with no runtime dependencies.
The package also helps plan and monitor training runs. Training uses the separate
GPU engine included in this fork.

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
reported devices if `--gpu-count` is omitted). Detection cannot verify scheduler allocations or CUDA
visibility. Use manual values if you plan for a specific GPU assignment. Check the runtime's supported
model and hardware combination before launching.

The report includes memory by component, headroom, assumptions, the recommended number of devices,
per-device batch size, gradient accumulation steps and feasibility. Exit codes are 0 for a fitting
estimate, 1 for an infeasible estimate and 2 for invalid inputs. The planner estimates replicated
dense **text SFT** with BF16 weights/compute, FP32 gradients/Adam state and memory-efficient attention.
It covers full, LoRA and QLoRA sizing, not actual GPU allocations. It takes no memory credit for
FSDP or other sharding, and does not model multimodal towers, MoE, preference objectives or RL
rollout servers. Always profile a short representative run before committing to a long job.

## Check for training data in the holdout

Run `matrix audit` before training. It reads two local JSONL files without changing them. The
installed package works outside the repository. This example uses the synthetic
[support tickets](../examples/matrix/support/) from a checkout.

```bash
d=examples/matrix/support
matrix audit "$d/train.jsonl" "$d/leaky.jsonl" --key-field question --group-field account
```

Two holdout rows overlap. Line 1 belongs to a training account. Line 2 repeats a training question
under a different account. For each finding, `line` points to the flagged row and `first_line`
points to the matching training row. Count each affected holdout row once with `overlapping_rows`,
even if several rules matched. Use physical line numbers, including blank lines.

| Option | What Matrix compares |
| --- | --- |
| No flags | Whole JSON objects, ignoring object key order and formatting. Array order, string case and spaces inside strings matter. |
| `--key-field question` | One top-level value instead of the entire row. Useful when the same prompt has different labels or IDs. |
| `--group-field account` | Also check a string or integer group ID. Use consistent types across files. |
| `--media-field images` | Also compare file bytes, even after a rename. Each row needs a relative local path or a nonempty list of them. |

Media paths resolve below each JSONL file's parent directory. Pass `--media-root DIR` for a shared
root. Matrix rejects paths that resolve outside it. Identical files within a row count as
`repeated_media`. They may describe a valid unchanged pair, so only `--strict` makes this warning
fail the check. For that warning both line numbers refer to the same row. Re-encoded images,
paraphrases and semantic duplicates can escape detection.

Reports include counts and up to 20 examples with locations, without input values or media paths.
Use `--max-examples 0` for counts alone or `--output audit.json` to save a new file. The maximum is
1,000 examples. Each split accepts up to 100,000 records, each line up to 1 MiB, and both files
together up to 250,000 media references. Missing selected fields, unreadable media, malformed
records and empty splits stop the audit. Use [dataset validation](#validate-datasets-and-launch)
separately to check conversation structure.

### Run both checks in CI

With Matrix installed, this Bash step stops on a failed check. Use a fresh output directory for
each build. Replace the example paths with your own files and run inference on the checked holdout
before scoring. Matrix cannot verify that predictions came from that file.

```bash
set -e
d=examples/matrix/support
matrix audit "$d/train.jsonl" "$d/holdout.jsonl" --key-field question --group-field account
matrix evaluate "$d/candidate.jsonl" --baseline "$d/baseline.jsonl" --max-regressions 0
```

The audit passes and the example comparison fails by design. Both commands return 0 for a pass,
1 for a failed check with a report and 2 for invalid inputs or I/O errors. In Python, use
`audit_splits(train, holdout, key_field="question", group_field="account")["passed"]` from
`matrixlab`. The SDK raises `ValueError` for malformed data.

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
Unicode NFKC, case folding and whitespace collapse. Scoring preserves punctuation. The paired comparison
requires identical row IDs and reference strings in both files, regardless of row order. It reports
candidate-minus-baseline deltas and optional seeded, paired 95% percentile bootstrap intervals.
File SHA-256 fingerprints, metric specification and Unicode version identify the data and protocol.
The report omits raw predictions and IDs. For subjective tasks, review answers separately or
choose a metric that reflects the task.

### Catch regressions hidden by averages

Add `--max-regressions N` with `--baseline` to allow at most N formerly correct answers to lose
their normalized exact match. Fixes elsewhere do not offset losses. The `regression_check` object
reports `passed`, `regressed`, `improved`, `unchanged` and the first 20 affected `candidate_lines`
in candidate file order. The limit applies to all rows. An unchanged exact-match result can
still have a different token F1. Without the flag, the command only reports scores.

In Python, run `report = compare(baseline, candidate, max_regressions=0)` and inspect
`report["regression_check"]["passed"]`. Choose the budget for your task. For a routing label
a punctuation change might break a parser, while a free-form answer may need human review.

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
