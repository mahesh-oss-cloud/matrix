"""Lightweight Matrix SDK for planning, evaluating and operating training runs."""

from matrixlab.audit import audit_splits
from matrixlab.cloud import KubernetesJob, build_kubernetes_job
from matrixlab.dashboard import render_governance
from matrixlab.evaluation import compare, evaluate
from matrixlab.gateway import Gateway
from matrixlab.hardware import probe_gpus
from matrixlab.intent import IntentDetector
from matrixlab.launch import build_launch_argv
from matrixlab.live import Trial, live_checks
from matrixlab.planning import PlanningRequest, plan_training
from matrixlab.privacy import pii_kinds, redact
from matrixlab.runs import inspect_run, render_dashboard
from matrixlab.safety import Blocked, Decision, Policy, Supervisor
from matrixlab.scenarios import redteam

__version__ = "0.2.0"
__all__ = [
    "Trial",
    "live_checks",
    "IntentDetector",
    "Gateway",
    "pii_kinds",
    "redact",
    "render_governance",
    "redteam",
    "Blocked",
    "Decision",
    "Policy",
    "Supervisor",
    "KubernetesJob",
    "PlanningRequest",
    "audit_splits",
    "build_kubernetes_job",
    "build_launch_argv",
    "compare",
    "evaluate",
    "inspect_run",
    "plan_training",
    "probe_gpus",
    "render_dashboard",
]
