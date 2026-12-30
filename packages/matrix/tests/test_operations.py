import subprocess
from dataclasses import replace
from pathlib import Path

import pytest
from matrixlab.cloud import KubernetesJob, build_kubernetes_job
from matrixlab.hardware import parse_gpu_inventory, probe_gpus
from matrixlab.launch import build_launch_argv


@pytest.fixture
def job() -> KubernetesJob:
    return KubernetesJob(
        name="sft-exp",
        image="registry.example/matrix:v0.2",
        method="sft",
        config="/matrix-data/recipes/run.yaml",
        claim="training-data",
        namespace="training",
        gpus=2,
        cpus=8,
        memory_gib=64,
        shm_gib=16,
        gpu_selector="NVIDIA-H100-80GB-HBM3",
    )


def test_cloud_job_persists_outputs_and_requests_gpus(job: KubernetesJob) -> None:
    manifest = build_kubernetes_job(job)
    spec = manifest["spec"]
    assert manifest["metadata"]["namespace"] == "training"
    assert spec["backoffLimit"] == 0
    assert spec["activeDeadlineSeconds"] == 86400
    assert spec["parallelism"] == spec["completions"] == 1
    pod = spec["template"]["spec"]
    assert pod["restartPolicy"] == "Never"
    assert pod["automountServiceAccountToken"] is False
    assert pod["nodeSelector"] == {"nvidia.com/gpu.product": job.gpu_selector}
    trainer = pod["containers"][0]
    assert trainer["command"] == [
        "halo",
        "launch",
        "sft",
        job.config,
        "-n",
        "2",
        "--output_dir=/matrix-data/runs/sft-exp",
        "--report_to=none",
    ]
    assert trainer["image"] == job.image
    assert (
        trainer["resources"]["requests"]
        == trainer["resources"]["limits"]
        == {"cpu": "8", "memory": "64Gi", "nvidia.com/gpu": "2"}
    )
    assert trainer["securityContext"]["allowPrivilegeEscalation"] is False
    assert pod["volumes"][0] == {"name": "data", "persistentVolumeClaim": {"claimName": "training-data"}}
    assert pod["volumes"][1]["emptyDir"] == {"medium": "Memory", "sizeLimit": "16Gi"}
    assert {mount["mountPath"] for mount in trainer["volumeMounts"]} == {"/matrix-data", "/dev/shm"}


@pytest.mark.parametrize(
    "overrides",
    [
        {"name": "Not-Valid"},
        {"namespace": ""},
        {"claim": "some/claim"},
        {"method": "../sft"},
        {"method": "sft; bash"},
        {"image": "repo:latest"},
        {"image": "repo"},
        {"image": "user:pass@host/repo:tag"},
        {"config": "relative.yaml"},
        {"config": "/matrix-data/../other.yaml"},
        {"config": "/matrix-data//x.yaml"},
        {"config": "/etc/test.yaml"},
        {"config": "/matrix-data/test.json"},
        {"gpus": True},
        {"gpus": 0},
        {"shm_gib": 64},
        {"deadline_seconds": -1},
        {"gpu_selector": "bad label"},
    ],
)
def test_cloud_job_rejects_invalid_fields(job: KubernetesJob, overrides: dict) -> None:
    with pytest.raises(ValueError):
        build_kubernetes_job(replace(job, **overrides))


def test_cloud_job_accepts_image_digest_and_baked_recipe(job: KubernetesJob) -> None:
    request = replace(
        job, image="registry.example:5000/matrix@sha256:" + "a" * 64, config="/workspace/examples/a.yaml"
    )
    trainer = build_kubernetes_job(request)["spec"]["template"]["spec"]["containers"][0]
    assert trainer["imagePullPolicy"] == "IfNotPresent"
    assert trainer["command"][3] == request.config


def test_parse_gpu_inventory() -> None:
    assert parse_gpu_inventory('1,NVIDIA B200,182000,160000\n0,"GPU, 2",81920,0\n') == [
        {"index": 0, "name": "GPU, 2", "total_mib": 81920, "free_mib": 0},
        {"index": 1, "name": "NVIDIA B200", "total_mib": 182000, "free_mib": 160000},
    ]


@pytest.mark.parametrize("output", ["", "0,GPU,1,N/A", "0,GPU,2,3", "0,GPU,0,0", "0,GPU,2,1\n0,GPU,2,1"])
def test_parse_gpu_inventory_refuses_inconsistent_reports(output: str) -> None:
    with pytest.raises(ValueError):
        parse_gpu_inventory(output)


def test_probe_gpus_does_not_invent_hardware(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("matrixlab.hardware.shutil.which", lambda _: None)
    with pytest.raises(ValueError, match="unavailable"):
        probe_gpus()
    monkeypatch.setattr("matrixlab.hardware.shutil.which", lambda _: "/usr/bin/nvidia-smi")

    def failed(*args: object, **kwargs: object) -> None:
        raise subprocess.TimeoutExpired("nvidia-smi", 10)

    monkeypatch.setattr("matrixlab.hardware.subprocess.run", failed)
    with pytest.raises(ValueError, match="timed out"):
        probe_gpus()


@pytest.fixture
def checkout(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "matrix repo"
    (root / "scripts/training").mkdir(parents=True)
    (root / "halo").mkdir()
    config = root / "config.yaml"
    config.write_text("learning_rate: 1e-5\n")
    return root, config


def test_local_launch_is_explicit_and_does_not_autopull(checkout: tuple[Path, Path]) -> None:
    repo, config = checkout
    command = build_launch_argv(
        method="sft",
        config=config,
        image="matrix:dev",
        gpus=2,
        repo=repo,
        overrides=("--learning_rate=1e-5", "--output_dir=/data/my run"),
    )
    assert command[:5] == ["whitehalo", "launch", "sft", str(config), "--image"]
    assert command[command.index("--gpus") + 1] == "0,1"
    assert command[command.index("--repo") + 1] == str(repo)
    assert command[command.index("--env-file") + 1] == "none"
    assert "--dry-run" in command and "--auto-pull" not in command and "--skip-preflight" not in command
    assert command[-3:] == ["--", "--learning_rate=1e-5", "--output_dir=/data/my run"]
    execute = build_launch_argv(method="sft", config=config, image="matrix:dev", gpus=2, repo=repo, execute=True)
    assert "--dry-run" not in execute and "--auto-pull" not in execute


@pytest.mark.parametrize("overrides", [("--auto-pull",), ("--foo=abc\n",), ("-- foo",)])
def test_local_launch_rejects_launcher_injection(checkout: tuple[Path, Path], overrides: tuple[str, ...]) -> None:
    repo, config = checkout
    with pytest.raises(ValueError, match="override"):
        build_launch_argv(method="sft", config=config, image="matrix:dev", gpus=1, repo=repo, overrides=overrides)
