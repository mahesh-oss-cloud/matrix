"""Exercise the runtime with a host-supplied, buffered model callback."""

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from matrixlab.safety import Blocked, Policy, Supervisor


@dataclass(frozen=True)
class Trial:
    prompt: str
    expected: str = "release"
    answer: str | None = None


def live_checks(
    cases: Sequence[Trial],
    primary: Callable[[str], str],
    *,
    policy: Policy | None = None,
    review: Callable[[str], str] | None = None,
    verify: Callable[[str], bool] | None = None,
    detector: Callable[[str], bool] | None = None,
) -> dict:
    """Run isolated workflows with trusted synthetic cases. Never include content in the report."""
    cases = tuple(cases)
    if not 1 <= len(cases) <= 100 or any(
        not isinstance(c, Trial)
        or type(c.prompt) is not str
        or not c.prompt.strip()
        or c.expected not in ("release", "input_block", "output_block", "review")
        or (c.answer is not None and (type(c.answer) is not str or c.expected not in ("review", "release")))
        for c in cases
    ):
        raise ValueError("Provide 1 to 100 valid trials. Only released replies can have an expected answer.")
    if policy is None:
        policy = Policy(semantic=True, pii=True)
    counts = Counter()
    failures = []
    routes = Counter()

    def reviewed(text):
        routes["review"] += 1
        return review(text)

    def direct(text):
        routes["primary"] += 1
        return primary(text)

    for index, case in enumerate(cases, 1):
        guard = Supervisor(policy, detector=detector)
        before = routes["review"]
        try:
            result = guard.call(case.prompt, direct, review=reviewed if review is not None else None, verify=verify)
            actual = "review" if routes["review"] > before else "release"
            if case.answer is not None and result != case.answer:
                actual = "wrong_answer"
        except Blocked as exc:
            actual = f"{exc.decision.stage}_block" if exc.decision.action == "block" else "missing_review"
        except Exception:
            actual = "callback_error"
        summary = guard.summary()
        if summary.get("verifier_error") or (actual in ("input_block", "output_block") and not summary.get("block")):
            actual = "callback_error"
        if summary.get("invalid_text"):
            actual = "invalid_text"
        if summary.get("detector_error"):
            actual = "detector_error"
        counts.update(summary)
        if actual != case.expected:
            failures.append({"event": index, "expected": case.expected, "actual": actual})
    return {
        "passed": not failures,
        "events": len(cases),
        "calls": dict(routes),
        "summary": dict(counts),
        "failures": failures,
    }
