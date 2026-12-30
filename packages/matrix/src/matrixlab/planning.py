"""Estimate replicated training memory and exact-batch schedules without a GPU runtime."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Literal, TypedDict

GIB = 1 << 30
TrainMethod = Literal["full", "lora", "qlora"]
_MAX_INTEGER = (1 << 63) - 1


def _positive_integer(name: str, value: object, *, maximum: int = _MAX_INTEGER) -> int:
    if type(value) is not int or not 1 <= value <= maximum:
        raise ValueError(f"{name} must be an integer between 1 and {maximum}")
    return value


def _finite_number(name: str, value: object, *, minimum: float, maximum: float) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not minimum <= value <= maximum
        or not math.isfinite(value)
    ):
        raise ValueError(f"{name} must be a finite number between {minimum} and {maximum}")
    return float(value)


@dataclass(frozen=True, slots=True)
class PlanningRequest:
    """Describe a dense-model, memory-efficient-attention training scenario.

    Parameters counts the base model without adapters. GPU memory is the least free memory
    across the candidate devices; additional reserve is withheld from that value.
    """

    parameters: int
    hidden_size: int
    layers: int
    sequence_length: int
    gpu_memory_gib: float
    gpu_count: int = 1
    method: TrainMethod = "lora"
    trainable_parameters: int | None = None
    global_batch_size: int = 16
    max_micro_batch_size: int = 8
    checkpointing: bool = True
    reserve_fraction: float = 0.15
    fixed_overhead_gib: float = 2.0
    vocab_size: int = 128_000
    max_gradient_accumulation_steps: int = 32

    def __post_init__(self) -> None:
        for name in ("parameters", "hidden_size", "layers", "sequence_length", "vocab_size"):
            _positive_integer(name, getattr(self, name))
        # These bound the exact batch search without constraining the model sizes.
        _positive_integer("gpu_count", self.gpu_count, maximum=65_536)
        _positive_integer("global_batch_size", self.global_batch_size, maximum=1_000_000)
        _positive_integer("max_micro_batch_size", self.max_micro_batch_size, maximum=1_000_000)
        _positive_integer("max_gradient_accumulation_steps", self.max_gradient_accumulation_steps)
        _finite_number("gpu_memory_gib", self.gpu_memory_gib, minimum=1 / GIB, maximum=1_000_000)
        _finite_number("fixed_overhead_gib", self.fixed_overhead_gib, minimum=0, maximum=1_000_000)
        _finite_number("reserve_fraction", self.reserve_fraction, minimum=0, maximum=0.99)
        if type(self.checkpointing) is not bool:
            raise ValueError("checkpointing must be a boolean")
        if self.method not in ("full", "lora", "qlora"):
            raise ValueError("method must be full, lora, or qlora")
        if self.method == "full":
            if self.trainable_parameters is not None:
                _positive_integer("trainable_parameters", self.trainable_parameters)
                if self.trainable_parameters != self.parameters:
                    raise ValueError("full training requires all base parameters to be trainable")
        else:
            _positive_integer("trainable_parameters", self.trainable_parameters, maximum=self.parameters)


class MemoryReport(TypedDict):
    breakdown_gib: dict[str, float]
    required_gib: float
    free_input_gib: float
    reserved_gib: float
    budget_gib: float
    remaining_budget_gib: float


class BatchRecommendation(TypedDict):
    world_size: int
    per_device_train_batch_size: int
    gradient_accumulation_steps: int
    effective_global_batch_size: int
    max_length: int


class PlanningReport(TypedDict):
    inputs: dict[str, object]
    feasible: bool
    reason: str
    recommendation: BatchRecommendation | None
    memory: MemoryReport
    max_memory_feasible_micro_batch_size: int
    method: TrainMethod
    assumptions: dict[str, object]
    limitations: list[str]


def _memory_bytes(request: PlanningRequest, micro_batch_size: int) -> dict[str, int]:
    trainable = request.parameters if request.method == "full" else request.trainable_parameters
    assert trainable is not None
    # BF16 model weights; QLoRA budgets a whole byte/base parameter for 4-bit data + metadata.
    base_bytes = request.parameters * (1 if request.method == "qlora" else 2)
    adapter_bytes = trainable * 2 if request.method != "full" else 0
    gradients = trainable * 4
    optimizer = trainable * 8
    master_weights = trainable * 4
    tokens = request.sequence_length * micro_batch_size
    # A deliberately simple, user-visible saved-state coefficient, not a measured peak.
    bytes_per_hidden = 8 if request.checkpointing else 32
    activations = tokens * request.hidden_size * request.layers * bytes_per_hidden
    # Budget BF16 logits and a potential FP32 loss buffer rather than assume fused loss.
    logits_and_loss = tokens * request.vocab_size * 6
    overhead = math.ceil(request.fixed_overhead_gib * GIB)
    return {
        "base_weights": base_bytes,
        "adapter_weights": adapter_bytes,
        "gradients": gradients,
        "optimizer_moments": optimizer,
        "master_weights": master_weights,
        "activations": activations,
        "logits_and_loss": logits_and_loss,
        "fixed_overhead": overhead,
    }


def _memory_report(memory: dict[str, int], capacity_bytes: int, usable_bytes: int) -> MemoryReport:
    breakdown = {name: value / GIB for name, value in memory.items()}
    total = sum(memory.values())
    return {
        "breakdown_gib": breakdown,
        "required_gib": total / GIB,
        "free_input_gib": capacity_bytes / GIB,
        "reserved_gib": (capacity_bytes - usable_bytes) / GIB,
        "budget_gib": usable_bytes / GIB,
        "remaining_budget_gib": (usable_bytes - total) / GIB,
    }


def _largest_feasible_micro_batch(request: PlanningRequest, usable_bytes: int) -> int:
    # Memory is affine in micro-batch size. Derive the bound without a GPU or probing allocations.
    first = _memory_bytes(request, 1)
    variable = first["activations"] + first["logits_and_loss"]
    fixed = sum(first.values()) - variable
    return min(request.max_micro_batch_size, request.global_batch_size, max(0, (usable_bytes - fixed) // variable))


def _divisors_at_most(value: int, limit: int) -> list[int]:
    divisors: set[int] = set()
    for candidate in range(1, math.isqrt(value) + 1):
        if value % candidate == 0:
            if candidate <= limit:
                divisors.add(candidate)
            if value // candidate <= limit:
                divisors.add(value // candidate)
    return sorted(divisors)


def plan_training(request: PlanningRequest) -> PlanningReport:
    """Return a JSON-ready plan; choose the fewest devices meeting the accumulation limit.

    The result is a sizing scenario for identical replicas, not a launch or a sharding plan.
    Exact batch equality is enforced, and no feasible estimate is reported when it cannot hold.
    """
    capacity_bytes = math.floor(request.gpu_memory_gib * GIB)
    usable_bytes = math.floor(capacity_bytes * (1 - request.reserve_fraction))
    micro_limit = _largest_feasible_micro_batch(request, usable_bytes)
    recommendation: BatchRecommendation | None = None
    memory = _memory_bytes(request, 1)
    reason = "insufficient_per_device_memory" if not micro_limit else "batch_constraints_unsatisfied"
    if micro_limit:
        for world_size in _divisors_at_most(request.global_batch_size, request.gpu_count):
            local_batch = request.global_batch_size // world_size
            candidates = _divisors_at_most(local_batch, micro_limit)
            if not candidates:
                continue
            micro_batch_size = candidates[-1]
            accumulation_steps = local_batch // micro_batch_size
            if accumulation_steps > request.max_gradient_accumulation_steps:
                continue
            recommendation = {
                "world_size": world_size,
                "per_device_train_batch_size": micro_batch_size,
                "gradient_accumulation_steps": accumulation_steps,
                "effective_global_batch_size": request.global_batch_size,
                "max_length": request.sequence_length,
            }
            reason = "fits_estimate"
            memory = _memory_bytes(request, micro_batch_size)
            break
    return {
        "inputs": asdict(request),
        "feasible": recommendation is not None,
        "reason": reason,
        "recommendation": recommendation,
        "memory": _memory_report(memory, capacity_bytes, usable_bytes),
        "max_memory_feasible_micro_batch_size": micro_limit,
        "method": request.method,
        "assumptions": {
            "replicated_model": True,
            "base_weight_bytes_per_parameter": 1 if request.method == "qlora" else 2,
            "adapter_weight_bytes_per_parameter": 2 if request.method != "full" else 0,
            "gradient_bytes_per_trainable_parameter": 4,
            "adam_moment_bytes_per_trainable_parameter": 8,
            "master_weight_bytes_per_trainable_parameter": 4,
            "activation_bytes_per_token_hidden_layer": 8 if request.checkpointing else 32,
            "logits_and_loss_bytes_per_token_vocabulary_entry": 6,
            "fixed_overhead_gib": request.fixed_overhead_gib,
            "reserve_fraction": request.reserve_fraction,
            "selection_policy": "lowest world size; largest exact-divisor micro-batch within accumulation cap",
            "memory_basis": "per device, micro-batch one if infeasible",
        },
        "limitations": [
            "Heuristic only; actual memory can be higher. Profile a short representative run before training.",
            "Dense text model with memory-efficient attention, BF16 weights/compute, FP32 Adam state and gradients.",
            "No FSDP, ZeRO, expert, tensor, pipeline or context sharding credit is taken; extra devices cannot fix a per-device memory shortfall.",
            "No accounting for multimodal towers, MoE dispatch, RL rollout/model servers, reference models, or optimizer-specific workspaces.",
            "QLoRA assumes compatible quantized base weights and a one-byte-per-parameter storage budget; dequantization workspaces may exceed reserve.",
            "The recommendation is a batch sizing scenario, not a verified recipe or a compatibility claim.",
        ],
    }
