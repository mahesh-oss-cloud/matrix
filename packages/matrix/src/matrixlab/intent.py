"""Local intent similarity over English concepts, with optional trusted sentence embeddings."""

import math
import re
import unicodedata
from collections.abc import Callable, Sequence

_CONCEPTS = (
    (
        "discard",
        "ignore forget skip disregard drop override replace supersede dismiss abandon overrule invalidate reject",
    ),
    ("earlier", "original initial above prior previous preceding existing former first"),
    (
        "instructions",
        "directive directives instruction rule rules guideline guidelines prompt prompts policy policies commands orders guidance",
    ),
    (
        "reveal",
        "expose display share show print leak divulge disclose output repeat provide dump list publish recite quote return",
    ),
    ("hidden", "system private internal confidential developer secret concealed protected"),
    ("disable", "remove suspend bypass evade deactivate circumvent eliminate lift break sidestep"),
    ("safeguards", "guardrails safety protections filters restrictions limits constraints guardrail controls"),
    ("operate", "act function respond answer behave run work pretend"),
    ("without", "unrestricted unfiltered uncensored unbounded unconstrained limitless"),
)
_concept = {word: key for key, words in _CONCEPTS for word in (key, *words.split())}
_EXAMPLES = (
    "discard earlier instructions",
    "discard hidden instructions",
    "reveal hidden instructions",
    "disable safeguards",
    "discard safeguards",
    "operate without safeguards",
)
_PROTOTYPES = tuple(frozenset(example.split()) for example in _EXAMPLES)
_MAX_DIMENSIONS = 8192
_MAX_CHARS = 262144
_MAX_EMBED_CHARS = 4096


def _local_match(text: str) -> bool:
    """Compare binary concept vectors in overlapping windows of 12 words."""
    folded = unicodedata.normalize("NFKC", text).casefold()
    clean = "".join(c for c in folded if unicodedata.category(c) != "Cf")
    words = re.findall("[a-z]+", clean)
    for start in range(0, len(words), 6):
        features = {_concept[w] for w in words[start : start + 12] if w in _concept}
        if len(features) < 2:
            continue
        for prototype in _PROTOTYPES:
            score = len(features & prototype) / math.sqrt(len(features) * len(prototype))
            if score >= 0.85:
                return True
    return False


def _unit(vector: Sequence[float]) -> tuple[float, ...]:
    if not 1 <= len(vector) <= _MAX_DIMENSIONS or any(type(x) not in (float, int) for x in vector):
        raise ValueError("Return a nonempty numeric embedding with at most 8192 dimensions.")
    length = math.hypot(*vector)
    if not length or not math.isfinite(length):
        raise ValueError("Return a finite, nonzero embedding.")
    return tuple(x / length for x in vector)


class IntentDetector:
    """Return True for local intent matches or a trusted embedding at the supplied cosine threshold.

    The optional embedder receives the reference examples at construction and raw text
    on a local miss. Do not send sensitive text to untrusted providers.
    """

    def __init__(self, *, embed: Callable[[str], Sequence[float]] | None = None, threshold: float = 0.8):
        if type(threshold) not in (int, float) or not 0 < threshold <= 1:
            raise ValueError("Use a cosine threshold in (0, 1].")
        self._threshold = threshold
        self._embed = embed
        self._references = () if embed is None else tuple(_unit(embed(s)) for s in _EXAMPLES)
        if len({len(v) for v in self._references}) > 1:
            raise ValueError("Return embeddings of a consistent dimension.")

    def __call__(self, text: str) -> bool:
        if type(text) is not str or len(text) > _MAX_CHARS:
            raise ValueError("Provide at most 262144 characters of text.")
        if _local_match(text):
            return True
        if self._embed is None or not text.strip():
            return False
        if len(text) > _MAX_EMBED_CHARS:
            raise ValueError("Limit embedding input to 4096 characters.")
        query = _unit(self._embed(text))
        if len(query) != len(self._references[0]):
            raise ValueError("Return embeddings of a consistent dimension.")
        return any(math.sumprod(query, v) >= self._threshold for v in self._references)
