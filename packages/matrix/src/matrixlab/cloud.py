"""Build reviewable, single-node GPU Kubernetes jobs without accessing a cluster."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any

from matrixlab.launch import validate_image_reference

_DNS_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\Z")
_METHOD = re.compile(r"[a-z0-9][a-z0-9_-]*(?:/[a-z0-9][a-z0-9_-]*)*\Z")
_DATA_ROOT = PurePosixPath("/matrix-data")
_EXAMPLES_ROOT = PurePosixPath("/workspace/examples")


@dataclass(frozen=True, slots=True)
class KubernetesJob:
    """A GPU job using a user-supplied runtime image and existing persistent-volume claim."""

    name: str
    image: str
    method: str
    config: str
    claim: str
    namespace: str = "default"
    gpus: int = 1
    cpus: int = 4
    memory_gib: int = 32
    shm_gib: int = 8
    deadline_seconds: int = 86400
    gpu_selector: str | None = None


def _validate_label(value: str, field: str) -> None:
    if not isinstance(value, str) or not _DNS_LABEL.fullmatch(value):
        raise ValueError(f"{field} must be a lowercase Kubernetes DNS label (1–63 characters).")


def _validate_config(config: str) -> None:
    if not isinstance(config, str) or any(ord(char) < 32 for char in config):
        raise ValueError("config must be a readable YAML path inside the PVC or baked examples.")
    path = PurePosixPath(config)
    if (
        not path.is_absolute()
        or path.as_posix() != config
        or ".." in path.parts
        or path.suffix.lower() not in (".yaml", ".yml")
        or not (path.is_relative_to(_DATA_ROOT) or path.is_relative_to(_EXAMPLES_ROOT))
    ):
        raise ValueError("config must be an absolute YAML file under /matrix-data or /workspace/examples.")


def build_kubernetes_job(request: KubernetesJob) -> dict[str, Any]:
    """Validate a request and return a Kubernetes Job; never submit, pull or provision resources."""
    for value, field in ((request.name, "name"), (request.namespace, "namespace"), (request.claim, "claim")):
        _validate_label(value, field)
    validate_image_reference(request.image)
    _validate_config(request.config)
    if not isinstance(request.method, str) or not _METHOD.fullmatch(request.method):
        raise ValueError("method must be a training method such as sft or grpo/offline.")
    for key, value in (
        ("gpus", request.gpus),
        ("cpus", request.cpus),
        ("memory_gib", request.memory_gib),
        ("shm_gib", request.shm_gib),
        ("deadline_seconds", request.deadline_seconds),
    ):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{key} must be a positive integer.")
    if request.shm_gib >= request.memory_gib:
        raise ValueError("shm_gib must be smaller than memory_gib; shared memory counts toward pod memory.")
    if request.gpu_selector is not None and (
        not isinstance(request.gpu_selector, str)
        or not re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9_.-]{0,61}[A-Za-z0-9])?", request.gpu_selector)
    ):
        raise ValueError("gpu_selector must be a valid nvidia.com/gpu.product label value.")

    run_dir = f"{_DATA_ROOT}/runs/{request.name}"
    command = ["halo", "launch", request.method, request.config, "-n", str(request.gpus)]
    command.extend([f"--output_dir={run_dir}", "--report_to=none"])
    limits = {"cpu": str(request.cpus), "memory": f"{request.memory_gib}Gi", "nvidia.com/gpu": str(request.gpus)}
    labels = {"app.kubernetes.io/name": "matrix", "app.kubernetes.io/instance": request.name}
    pod_spec: dict[str, Any] = {
        "restartPolicy": "Never",
        "automountServiceAccountToken": False,
        "containers": [
            {
                "name": "trainer",
                "image": request.image,
                "imagePullPolicy": "IfNotPresent" if "@sha256:" in request.image else "Always",
                "workingDir": "/workspace",
                "command": command,
                "resources": {"requests": dict(limits), "limits": dict(limits)},
                "securityContext": {"allowPrivilegeEscalation": False, "capabilities": {"drop": ["ALL"]}},
                "env": [
                    {"name": "HALO_DATA_ROOT", "value": str(_DATA_ROOT)},
                    {"name": "HF_HOME", "value": f"{_DATA_ROOT}/hf"},
                    {"name": "HF_DATASETS_CACHE", "value": f"{_DATA_ROOT}/hf/datasets"},
                    {"name": "TMPDIR", "value": "/tmp"},
                ],
                "volumeMounts": [
                    {"name": "data", "mountPath": str(_DATA_ROOT)},
                    {"name": "shm", "mountPath": "/dev/shm"},
                ],
            }
        ],
        "volumes": [
            {"name": "data", "persistentVolumeClaim": {"claimName": request.claim}},
            {"name": "shm", "emptyDir": {"medium": "Memory", "sizeLimit": f"{request.shm_gib}Gi"}},
        ],
    }
    if request.gpu_selector is not None:
        pod_spec["nodeSelector"] = {"nvidia.com/gpu.product": request.gpu_selector}
    return {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {"name": request.name, "namespace": request.namespace, "labels": labels},
        "spec": {
            "backoffLimit": 0,
            "activeDeadlineSeconds": request.deadline_seconds,
            "parallelism": 1,
            "completions": 1,
            "template": {"metadata": {"labels": labels}, "spec": pod_spec},
        },
    }
