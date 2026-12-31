"""Matrix CLI: offline planning, evaluation, run inspection and explicit job launch."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from matrixlab import __version__
from matrixlab.audit import audit_splits
from matrixlab.cloud import KubernetesJob, build_kubernetes_job
from matrixlab.dashboard import render_governance
from matrixlab.evaluation import compare, evaluate
from matrixlab.hardware import probe_gpus
from matrixlab.launch import build_launch_argv
from matrixlab.planning import PlanningRequest, plan_training
from matrixlab.runs import inspect_run, render_dashboard
from matrixlab.scenarios import redteam, replay
from matrixlab.throughput import compare_throughput


def _emit(report: object, output: Path | None = None) -> None:
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if output is None:
        sys.stdout.write(text)
    else:
        with output.open("x", encoding="utf-8") as stream:
            stream.write(text)


def _run_script(repo: Path, relative: str, arguments: list[str]) -> int:
    script = (repo / relative).resolve()
    if not script.is_relative_to(repo.resolve()) or not script.is_file():
        raise ValueError("The Matrix checkout does not contain the requested utility; pass --repo PATH.")
    return subprocess.run([sys.executable, str(script), *arguments], check=False).returncode


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="matrix", description="Matrix runtime safety and post-training")
    parser.add_argument("--version", action="version", version=f"Matrix {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("hardware", help="Inspect visible NVIDIA GPU memory (no CUDA import).")

    plan = commands.add_parser("plan", help="Estimate dense text SFT memory and an exact-batch schedule.")
    for field in ("parameters", "hidden-size", "layers", "sequence-length"):
        plan.add_argument(f"--{field}", required=True, type=int)
    capacity = plan.add_mutually_exclusive_group(required=True)
    capacity.add_argument("--gpu-memory-gib", type=float, help="Minimum free GiB per selected GPU.")
    capacity.add_argument("--detect-gpus", action="store_true", help="Use the minimum current free GPU memory.")
    plan.add_argument("--gpu-count", type=int, help="Manual count or number of first detected devices to consider.")
    plan.add_argument("--method", choices=("full", "lora", "qlora"), default="lora")
    plan.add_argument("--trainable-parameters", type=int)
    plan.add_argument("--global-batch-size", type=int, default=16)
    plan.add_argument("--max-micro-batch-size", type=int, default=8)
    plan.add_argument("--max-gradient-accumulation-steps", type=int, default=32)
    plan.add_argument("--vocab-size", type=int, default=128_000)
    plan.add_argument("--reserve-fraction", type=float, default=0.15)
    plan.add_argument("--fixed-overhead-gib", type=float, default=2.0)
    plan.add_argument("--no-checkpointing", action="store_true")

    evaluation = commands.add_parser("evaluate", help="Score JSONL predictions or compare against a baseline.")
    evaluation.add_argument("predictions", type=Path)
    evaluation.add_argument("--baseline", type=Path)
    evaluation.add_argument("--bootstrap-samples", type=int, default=0)
    evaluation.add_argument(
        "--max-regressions",
        type=int,
        help="Fail if more than N previously exact answers stop matching. Requires --baseline.",
    )
    evaluation.add_argument("--seed", type=int, default=0)
    evaluation.add_argument("--output", type=Path)

    status = commands.add_parser("status", help="Inspect training metrics and recovery candidates.")
    status.add_argument("run_dir", type=Path)
    status.add_argument("--history-limit", type=int, default=250)
    dashboard = commands.add_parser("dashboard", help="Write a local, script-free HTML run report.")
    dashboard.add_argument("run_dir", type=Path)
    dashboard.add_argument("--output", type=Path, required=True)
    dashboard.add_argument("--history-limit", type=int, default=250)

    cloud = commands.add_parser("cloud", help="Prepare a reviewable Kubernetes GPU job (does not submit it).")
    for field in ("name", "image", "method", "config", "claim"):
        cloud.add_argument(f"--{field}", required=True)
    cloud.add_argument("--namespace", default="default")
    cloud.add_argument("--gpus", type=int, default=1)
    cloud.add_argument("--cpus", type=int, default=4)
    cloud.add_argument("--memory-gib", type=int, default=32)
    cloud.add_argument("--shm-gib", type=int, default=8)
    cloud.add_argument("--deadline-seconds", type=int, default=86400)
    cloud.add_argument("--gpu-selector")
    cloud.add_argument("--output", type=Path)

    launch = commands.add_parser("launch", help="Plan a local training launch; execute only with --execute.")
    launch.add_argument("method")
    launch.add_argument("config", type=Path)
    launch.add_argument("--repo", type=Path, default=Path.cwd())
    launch.add_argument("--image", required=True, help="Explicit runtime image built from the Matrix checkout.")
    launch.add_argument("--gpus", type=int, default=1)
    launch.add_argument("--scratch", type=Path)
    launch.add_argument("--env-file", type=Path)
    launch.add_argument("--engine", choices=("auto", "docker", "podman"), default="auto")
    launch.add_argument("--override", action="append", default=[], metavar="KEY=VALUE")
    launch_mode = launch.add_mutually_exclusive_group()
    launch_mode.add_argument("--execute", action="store_true", help="Request the actual launcher to start a job.")
    launch_mode.add_argument("--check", action="store_true", help="Request the compatible launcher's dry run.")

    throughput = commands.add_parser("throughput", help="Compare matched Matrix, TRL and Megatron Bridge timings.")
    throughput.add_argument("measurements", type=Path)
    throughput.add_argument("--output", type=Path)

    safety = commands.add_parser("safety", help="Replay a JSON policy suite without external calls.")
    safety.add_argument("suite", type=Path)
    safety.add_argument("--output", type=Path)
    safety.add_argument("--red-team", action="store_true", help="Test case, spacing and character width variants.")
    safety.add_argument("--dashboard", type=Path, help="Write aggregate counts to a new offline HTML report.")

    audit = commands.add_parser("audit", help="Check train and holdout JSONL for overlapping examples.")
    audit.add_argument("train", type=Path)
    audit.add_argument("holdout", type=Path)
    audit.add_argument("--key-field", help="Compare this top-level field instead of the entire record.")
    audit.add_argument("--group-field", help="Flag shared group IDs, e.g. customer_id.")
    audit.add_argument("--media-field", help="Compare file bytes for a local path or list of paths in each row.")
    audit.add_argument("--media-root", type=Path, help="Shared media directory. Defaults to each JSONL parent.")
    audit.add_argument("--strict", action="store_true", help="Also fail on identical files within one example.")
    audit.add_argument("--max-examples", type=int, default=20, help="Limit reported locations (0 to 1000).")
    audit.add_argument("--output", type=Path, help="Write JSON to a new file instead of stdout.")

    data = commands.add_parser("dataset", help="Validate local SFT and multimodal JSONL before training.")
    data.add_argument("dataset", type=Path)
    data.add_argument("--repo", type=Path, default=Path.cwd())
    data.add_argument("--conversation-field", default="prompt")
    data.add_argument("--images-field")
    data.add_argument("--media-root", type=Path, default=Path.cwd())
    data.add_argument("--allow-prompt-only", action="store_true")
    data.add_argument("--max-issues", type=int, default=25)

    checkpoint = commands.add_parser("checkpoint", help="Create or verify a portable checkpoint manifest.")
    checkpoint_commands = checkpoint.add_subparsers(dest="action", required=True)
    for action in ("create", "verify"):
        sub = checkpoint_commands.add_parser(action)
        sub.add_argument("--repo", type=Path, default=Path.cwd())
        sub.add_argument("--directory", type=Path, required=True)
        sub.add_argument("--manifest", type=Path, required=True)
    return parser


def _plan(args: argparse.Namespace) -> int:
    capacity, count = args.gpu_memory_gib, args.gpu_count
    devices: list[dict[str, Any]] | None = None
    if args.detect_gpus:
        devices = probe_gpus()
        if count is None:
            count = len(devices)
        if not 1 <= count <= len(devices):
            raise ValueError("gpu-count exceeds the number of detected devices or is not positive.")
        devices = devices[:count]
        capacity = min(device["free_mib"] for device in devices) / 1024
    elif count is None:
        count = 1
    report = plan_training(
        PlanningRequest(
            parameters=args.parameters,
            hidden_size=args.hidden_size,
            layers=args.layers,
            sequence_length=args.sequence_length,
            gpu_memory_gib=capacity,
            gpu_count=count,
            method=args.method,
            trainable_parameters=args.trainable_parameters,
            global_batch_size=args.global_batch_size,
            max_micro_batch_size=args.max_micro_batch_size,
            max_gradient_accumulation_steps=args.max_gradient_accumulation_steps,
            vocab_size=args.vocab_size,
            checkpointing=not args.no_checkpointing,
            reserve_fraction=args.reserve_fraction,
            fixed_overhead_gib=args.fixed_overhead_gib,
        )
    )
    result = dict(report)
    if devices is not None:
        result["hardware_snapshot"] = devices
        result["hardware_caveat"] = (
            "Physical device snapshot; allocation, CUDA visibility and GPU compatibility are unverified."
        )
    _emit(result)
    return 0 if report["feasible"] else 1


def _launch(args: argparse.Namespace) -> int:
    argv = build_launch_argv(
        method=args.method,
        config=args.config,
        image=args.image,
        gpus=args.gpus,
        repo=args.repo,
        scratch=args.scratch,
        env_file=args.env_file,
        engine=args.engine,
        execute=args.execute,
        overrides=tuple(f"--{value}" for value in args.override),
    )
    if not (args.check or args.execute):
        _emit({"status": "planned", "executed": False, "argv": argv})
        return 0
    executable = shutil.which(argv[0])
    if executable is None:
        raise ValueError("Compatible launcher missing; install it from the checkout: pip install ./packages/whitehalo")
    return subprocess.run([executable, *argv[1:]], check=False).returncode


def _dataset(args: argparse.Namespace) -> int:
    command = [
        str(args.dataset),
        "--conversation_field",
        args.conversation_field,
        "--media_root",
        str(args.media_root),
        "--max_issues",
        str(args.max_issues),
    ]
    if args.images_field is not None:
        command.extend(["--images_field", args.images_field])
    if args.allow_prompt_only:
        command.append("--allow_prompt_only")
    return _run_script(args.repo, "scripts/before_training/dataset_preflight.py", command)


def _dispatch(args: argparse.Namespace) -> int:
    if args.command == "hardware":
        _emit({"devices": probe_gpus(), "snapshot_only": True})
    elif args.command == "plan":
        return _plan(args)
    elif args.command == "evaluate":
        options = {"bootstrap_samples": args.bootstrap_samples, "seed": args.seed}
        if args.baseline:
            comparison = compare(args.baseline, args.predictions, max_regressions=args.max_regressions, **options)
            _emit(comparison, args.output)
            if "regression_check" in comparison and not comparison["regression_check"]["passed"]:
                return 1
        else:
            if args.max_regressions is not None:
                raise ValueError("--max-regressions requires --baseline")
            _emit(evaluate(args.predictions, **options), args.output)
    elif args.command == "status":
        _emit(inspect_run(args.run_dir, history_limit=args.history_limit))
    elif args.command == "dashboard":
        report = inspect_run(args.run_dir, history_limit=args.history_limit)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(render_dashboard(report))
        _emit({"status": "written", "path": str(args.output)})
    elif args.command == "cloud":
        request = KubernetesJob(
            name=args.name,
            image=args.image,
            method=args.method,
            config=args.config,
            claim=args.claim,
            namespace=args.namespace,
            gpus=args.gpus,
            cpus=args.cpus,
            memory_gib=args.memory_gib,
            shm_gib=args.shm_gib,
            deadline_seconds=args.deadline_seconds,
            gpu_selector=args.gpu_selector,
        )
        _emit(build_kubernetes_job(request), args.output)
    elif args.command == "launch":
        return _launch(args)
    elif args.command == "throughput":
        _emit(compare_throughput(args.measurements), args.output)
    elif args.command == "safety":
        report = redteam(args.suite) if args.red_team else replay(args.suite)
        if args.dashboard:
            with args.dashboard.open("x", encoding="utf-8") as page:
                page.write(render_governance(dict(report["summary"], mismatches=len(report["failures"]))))
        _emit(report, args.output)
        return 0 if report["passed"] else 1
    elif args.command == "audit":
        audit_report = audit_splits(
            args.train,
            args.holdout,
            key_field=args.key_field,
            group_field=args.group_field,
            media_field=args.media_field,
            media_root=args.media_root,
            max_examples=args.max_examples,
            strict=args.strict,
        )
        _emit(audit_report, args.output)
        return 0 if audit_report["passed"] else 1
    elif args.command == "dataset":
        return _dataset(args)
    elif args.command == "checkpoint":
        flag = "--output_path" if args.action == "create" else "--manifest"
        return _run_script(
            args.repo,
            "scripts/after_training/checkpoint_manifest.py",
            [
                args.action,
                "--input_dir",
                str(args.directory),
                flag,
                str(args.manifest),
            ],
        )
    else:
        raise ValueError("Unknown Matrix command.")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a shell exit code (2 for input or I/O errors)."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        return _dispatch(args)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"matrix: {exc}\n")
