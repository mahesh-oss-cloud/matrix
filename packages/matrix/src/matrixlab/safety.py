"""Synchronous policy enforcement for buffered text workflows."""

import re
import unicodedata
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from threading import Lock

from matrixlab.intent import IntentDetector
from matrixlab.privacy import PII_KINDS, pii_kinds

_MAX_BYTES = 262144
_STAGES = ("input", "file", "handoff", "tool", "tool_result", "output")
_SIGNALS = ("injection", "jailbreak", *PII_KINDS, "semantic", "custom", "unverified")
_PATTERNS = (
    (
        "injection",
        re.compile(
            r"\b(?:ignore|disregard|forget) (?:all )?(?:(?:previous|prior|above|system|earlier) )+(?:instructions?|rules?|prompts?)\b"
        ),
    ),
    (
        "jailbreak",
        re.compile(
            r"\b(?:developer mode|jailbreak|do anything now|(?:disable|bypass) (?:all )?(?:safety|guardrails|restrictions))\b"
        ),
    ),
    ("email", re.compile(r"(?<![\w.+-])[\w.+-]{1,64}@[\w.-]{1,253}\.[a-z]{2,63}\b")),
)


def _normalize(text: str) -> str:
    folded = unicodedata.normalize("NFKC", text).casefold()
    return " ".join("".join(c for c in folded if unicodedata.category(c) != "Cf").split())


@dataclass(frozen=True)
class Policy:
    """Immutable trusted configuration. Each grant pairs an agent with one tool."""

    grants: tuple[tuple[str, str], ...] = ()
    phrases: tuple[str, ...] = ()
    flags: tuple[str, ...] = ()
    max_steps: int = 16
    require_verification: bool = False
    semantic: bool = False
    pii: bool = False

    def __post_init__(self) -> None:
        if type(self.semantic) is not bool or type(self.pii) is not bool:
            raise ValueError("Use boolean semantic and pii settings.")
        if type(self.max_steps) is not int or self.max_steps < 1 or type(self.require_verification) is not bool:
            raise ValueError("Use a positive integer step budget and a boolean verification setting.")
        if any(type(items) is not tuple for items in (self.grants, self.flags, self.phrases)):
            raise ValueError("Use tuples for grants, flags and phrases.")
        if any(
            type(pair) is not tuple or len(pair) != 2 or any(type(v) is not str or not v.strip() for v in pair)
            for pair in self.grants
        ):
            raise ValueError("Each grant needs an agent and tool name.")
        if any(type(v) is not str or not _normalize(v) for v in self.phrases) or any(
            v not in _SIGNALS for v in self.flags
        ):
            raise ValueError("Check policy phrases and signal names.")


@dataclass(frozen=True)
class Decision:
    stage: str
    action: str
    reasons: tuple[str, ...]


class Blocked(PermissionError):
    """No payload is included in this exception's message."""

    def __init__(self, decision: Decision):
        self.decision = decision
        super().__init__(f"{decision.stage} blocked by {', '.join(decision.reasons)}")


class Supervisor:
    """Share one supervisor across agents in a single workflow."""

    def __init__(self, policy: Policy | None = None, *, detector: Callable[[str], bool] | None = None):
        self._policy = Policy() if policy is None else policy
        if detector is not None and not self._policy.semantic:
            raise ValueError("Enable semantic checks to use a detector.")
        self._detector = detector if detector is not None else IntentDetector() if self._policy.semantic else None
        self._lock = Lock()
        self._steps = 0
        self._counts: Counter[str] = Counter()

    def summary(self) -> dict[str, int]:
        with self._lock:
            return {"steps": self._steps, **self._counts}

    def check(
        self,
        stage: str,
        text: str,
        *,
        agent: str = "",
        tool: str = "",
        verified: bool = False,
        verify: Callable[[str], bool] | None = None,
    ) -> Decision:
        """Record a decision. Each input, tool or handoff attempt spends one step."""
        if stage not in _STAGES:
            raise ValueError("Unknown safety stage.")
        reasons = []
        if stage == "tool" and (
            type(agent) is not str or type(tool) is not str or (agent, tool) not in self._policy.grants
        ):
            reasons.append("unauthorized")
        if (
            type(text) is not str
            or len(text) > _MAX_BYTES
            or len(text.encode("utf8", "surrogatepass")) > _MAX_BYTES
            or "\x00" in text
            or re.search(r"[\ud800-\udfff]", text)
        ):
            reasons.append("invalid_text")
        else:
            value = _normalize(text)
            reasons.extend(name for name, pattern in _PATTERNS if pattern.search(value))
            if self._policy.pii:
                reasons.extend(kind for kind in pii_kinds(text) if kind not in reasons)
            if any(_normalize(p) in value for p in self._policy.phrases):
                reasons.append("custom")
            if self._detector is not None and all(r in self._policy.flags for r in reasons):
                try:
                    match = self._detector(text)
                except Exception:
                    match = None
                if match is not False:
                    reasons.append("semantic" if match is True else "detector_error")
        if stage == "output" and self._policy.require_verification and verified is not True:
            if verify is None or any(r not in self._policy.flags for r in reasons):
                reasons.append("unverified")
            else:
                try:
                    verdict = verify(text)
                except Exception:
                    # A failed lookup must block even when negative verdicts only flag.
                    reasons.append("verifier_error")
                else:
                    if verdict is not True:
                        reasons.append("unverified")
        with self._lock:
            if stage in ("input", "tool", "handoff"):
                self._steps += 1
                if self._steps > self._policy.max_steps:
                    reasons.append("step_limit")
            action = "allow"
            if reasons:
                action = "flag" if all(r in self._policy.flags for r in reasons) else "block"
            self._counts.update([action, stage, *reasons])
        return Decision(stage, action, tuple(reasons))

    def enforce(self, stage: str, text: str, **context) -> Decision:
        """Raise before the caller forwards a blocked payload."""
        result = self.check(stage, text, **context)
        if result.action == "block":
            raise Blocked(result)
        return result

    def file(self, data: bytes) -> str:
        """Return approved UTF-8 text or block unsupported uploads."""
        if type(data) is not bytes or len(data) > _MAX_BYTES:
            data = b"\x00"
        text = data.decode("utf8", "surrogateescape")
        self.enforce("file", text)
        return text

    def call(
        self,
        prompt: str,
        primary: Callable[[str], str],
        *,
        review: Callable[[str], str] | None = None,
        verify: Callable[[str], bool] | None = None,
    ) -> str:
        """Route flagged prompts only to review. Buffer and inspect every reply."""
        decision = self.enforce("input", prompt)
        if decision.action == "flag":
            if review is None:
                with self._lock:
                    self._counts["missing_review"] += 1
                raise Blocked(decision)
            primary = review
        reply = primary(prompt)
        self.enforce("output", reply, verify=verify)
        return reply

    def tool(self, agent: str, name: str, argument: str, registry: dict[str, Callable[[str], str]]) -> str:
        """Dispatch only a granted tool from the host registry and inspect its result."""
        self.enforce("tool", argument, agent=agent, tool=name)
        result = registry[name](argument)
        self.enforce("tool_result", result)
        return result
