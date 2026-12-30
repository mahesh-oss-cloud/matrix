import json
from dataclasses import replace

import pytest
from matrixlab.planning import GIB, PlanningRequest, plan_training


@pytest.fixture
def request_template() -> PlanningRequest:
    return PlanningRequest(
        parameters=1_000_000_000,
        hidden_size=1024,
        layers=16,
        sequence_length=512,
        gpu_memory_gib=24,
        gpu_count=4,
        method="lora",
        trainable_parameters=10_000_000,
        global_batch_size=32,
        max_micro_batch_size=4,
        vocab_size=32_000,
    )


def test_memory_accounting_and_schedule(request_template: PlanningRequest) -> None:
    result = plan_training(request_template)
    assert result["feasible"] is True
    assert result["inputs"]["parameters"] == request_template.parameters
    recommendation = result["recommendation"]
    assert recommendation == {
        "world_size": 1,
        "per_device_train_batch_size": 4,
        "gradient_accumulation_steps": 8,
        "effective_global_batch_size": 32,
        "max_length": 512,
    }
    breakdown = result["memory"]["breakdown_gib"]
    assert breakdown["base_weights"] == 2_000_000_000 / GIB
    assert breakdown["adapter_weights"] == 20_000_000 / GIB
    assert breakdown["gradients"] == 40_000_000 / GIB
    assert breakdown["optimizer_moments"] == 80_000_000 / GIB
    assert breakdown["master_weights"] == 40_000_000 / GIB
    assert breakdown["activations"] == (4 * 512 * 1024 * 16 * 8) / GIB
    assert breakdown["logits_and_loss"] == (4 * 512 * 32_000 * 6) / GIB
    assert result["memory"]["required_gib"] == pytest.approx(sum(breakdown.values()))
    assert result["memory"]["budget_gib"] == pytest.approx(20.4)
    json.dumps(result, allow_nan=False)


def test_method_and_checkpointing_estimates(request_template: PlanningRequest) -> None:
    lora = plan_training(request_template)["memory"]["breakdown_gib"]
    qlora = plan_training(replace(request_template, method="qlora"))["memory"]["breakdown_gib"]
    full = plan_training(replace(request_template, method="full", trainable_parameters=None))["memory"][
        "breakdown_gib"
    ]
    assert qlora["base_weights"] == lora["base_weights"] / 2
    assert qlora["gradients"] == lora["gradients"]
    assert full["adapter_weights"] == 0
    assert full["gradients"] == 100 * lora["gradients"]
    uncheckpointed = plan_training(replace(request_template, checkpointing=False))["memory"]["breakdown_gib"]
    assert uncheckpointed["activations"] == lora["activations"] * 4


def test_never_assumes_sharding(request_template: PlanningRequest) -> None:
    result = plan_training(replace(request_template, gpu_memory_gib=1, gpu_count=64))
    assert result["feasible"] is False
    assert result["reason"] == "insufficient_per_device_memory"
    assert result["recommendation"] is None
    assert result["max_memory_feasible_micro_batch_size"] == 0
    assert result["memory"]["remaining_budget_gib"] < 0


def test_exact_batch_and_accumulation_limit(request_template: PlanningRequest) -> None:
    result = plan_training(replace(request_template, global_batch_size=24, max_gradient_accumulation_steps=3))
    recommendation = result["recommendation"]
    assert recommendation is not None
    assert recommendation["world_size"] == 2
    assert recommendation["per_device_train_batch_size"] == 4
    assert recommendation["gradient_accumulation_steps"] == 3
    result = plan_training(replace(request_template, global_batch_size=23, max_gradient_accumulation_steps=3))
    assert result["feasible"] is False
    assert result["reason"] == "batch_constraints_unsatisfied"
    assert result["max_memory_feasible_micro_batch_size"] == 4
    assert result["memory"]["remaining_budget_gib"] > 0


def test_memory_bound_reduces_micro_batch(request_template: PlanningRequest) -> None:
    one = plan_training(replace(request_template, max_micro_batch_size=1))["memory"]["required_gib"]
    two = plan_training(replace(request_template, max_micro_batch_size=2))["memory"]["required_gib"]
    # Choose an exact budget between the one-row and two-row estimates.
    constrained = replace(request_template, gpu_memory_gib=(one + two) / 2, reserve_fraction=0)
    report = plan_training(constrained)
    recommendation = report["recommendation"]
    assert recommendation is not None
    assert recommendation["per_device_train_batch_size"] == 1
    assert report["max_memory_feasible_micro_batch_size"] == 1


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("parameters", True),
        ("parameters", 0),
        ("hidden_size", 2.5),
        ("layers", -1),
        ("sequence_length", True),
        ("gpu_memory_gib", float("nan")),
        ("gpu_memory_gib", float("inf")),
        ("gpu_memory_gib", True),
        ("gpu_memory_gib", 0),
        ("reserve_fraction", 1),
        ("reserve_fraction", float("nan")),
        ("fixed_overhead_gib", -1),
        ("gpu_count", 0),
        ("global_batch_size", 0),
        ("max_micro_batch_size", 0),
        ("max_gradient_accumulation_steps", 0),
        ("trainable_parameters", None),
        ("trainable_parameters", 1_000_000_001),
        ("checkpointing", 1),
        ("method", "dpo"),
    ],
)
def test_invalid_request(request_template: PlanningRequest, name: str, value: object) -> None:
    with pytest.raises(ValueError, match=name):
        replace(request_template, **{name: value})


def test_reject_partial_full_tuning(request_template: PlanningRequest) -> None:
    with pytest.raises(ValueError, match="full training"):
        replace(request_template, method="full")
