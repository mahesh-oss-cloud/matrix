"""Detect structured personal identifiers and mask their original text spans."""

import re
import unicodedata
from collections.abc import Iterator

# Only the captured value is masked. Context labels and punctuation stay readable.
_PATTERNS = (
    ("email", r"(?<![\w.+%-])([\w.+%-]{1,64}@[\w.-]{1,253}\.[a-z]{2,63})\b"),
    ("phone", r"(?<!\w)(\+\d(?:[ ().-]{0,3}\d){7,14}|\(?\d{3}\)?[ .-]?\d{3}[ .-]?\d{4}|\d{5}[ -]\d{5})(?!\w)"),
    ("card", r"(?<!\d)(\d(?:[ -]?\d){12,18})(?!\d)"),
    ("ssn", r"(?<!\d)(\d{3}-\d{2}-\d{4})(?!\d)"),
    ("ssn", r"""\b(?:ssn|social[ _]security[ _]number)["' #:=.-]{1,8}(\d{3} ?\d{2} ?\d{4})(?!\d)"""),
    ("pan", r"\b([a-z]{5}\d{4}[a-z])\b"),
    ("aadhaar", r"(?<!\d)(?<!\d{4}[ -])([2-9]\d{3}[ -]?\d{4}[ -]?\d{4})(?!\d|[ -]\d{4})"),
    ("iban", r"\b(?=([a-z]{2}\d{2}(?: ?[a-z0-9]){11,30})\b)"),
    ("passport", r"\bpassport(?: (?:number|no\.?))?[ #:=-]{1,8}((?=[a-z]{0,11}\d)[a-z0-9]{6,12})\b"),
    ("dob", r"\b(?:dob|date of birth)[ :=-]{1,8}(\d{1,4}[./-]\d{1,2}[./-]\d{1,4})\b"),
    ("gstin", r"\b(\d{2}[a-z]{5}\d{4}[a-z][1-9a-z]z[a-z0-9])\b"),
    (
        "bank_account",
        r"""\b(?:bank[ _]account(?:[ _](?:number|no\.?))?|account[ _](?:number|no\.?))["' #:=.-]{1,8}(\d(?:[ -]?\d){7,19})(?!\d)""",
    ),
    (
        "name",
        r"""(?:^|[\n,;{]) ?["']?(?:(?:full|customer|patient|recipient|legal)[ _])?name["']? ?[:=] ?["']?([^,;:"\n{}]{2,120})(?=$|[,;:"\n}])""",
    ),
    (
        "address",
        r"""(?:^|[\n,;{]) ?["']?(?:(?:home|street|mailing|postal|shipping|billing|residential)[ _])?address["']? ?[:=] ?["']?([^;:"\n{}]{4,240})(?=$|[;:"\n}])""",
    ),
)
PII_KINDS = tuple(dict.fromkeys(name for name, _ in _PATTERNS))
_rules = tuple(
    (name, re.compile(pattern, re.I if name == "email" else re.I | re.ASCII)) for name, pattern in _PATTERNS
)


def _luhn(number: str) -> bool:
    digits = [int(c) for c in reversed(number) if c.isdigit()]
    if len(set(digits)) == 1:
        return False
    return (sum(digits[::2]) + sum(2 * d if d < 5 else 2 * d - 9 for d in digits[1::2])) % 10 == 0


def _iban_end(candidate: str) -> int:
    # Check prefixes so a trailing prose word cannot invalidate a spaced IBAN.
    for end in range(len(candidate), 14, -1):
        if end < len(candidate) and candidate[end] != " ":
            continue
        code = candidate[:end].replace(" ", "").upper()
        if len(code) < 15:
            break
        digits = "".join(str(ord(c) - 55) if c.isalpha() else c for c in code[4:] + code[:4])
        if int(digits) % 97 == 1:
            return end
    return 0


def _fold(text: str) -> tuple[str, list[int] | None]:
    if text.isascii() and not re.search(r"  |[\t\r\n]", text):
        return text, None
    chars = []
    offsets = []
    for index, char in enumerate(text):
        if unicodedata.category(char) == "Cf":
            continue
        for c in unicodedata.normalize("NFKC", char):
            if c.isspace():
                c = "\n" if c in "\r\n" else " "
                if chars and chars[-1] in (" ", "\n"):
                    if c == "\n":
                        chars[-1] = "\n"
                    continue
            chars.append(str(unicodedata.decimal(c, c)))
            offsets.append(index)
    return "".join(chars), offsets


def _matches(text: str) -> Iterator[tuple[int, int, str]]:
    value, offsets = _fold(text)
    flat = value.replace("\n", " ")
    for name, rule in _rules:
        for match in rule.finditer(value if name in ("name", "address") else flat):
            start, end = match.span(1)
            if name == "name":
                if not all(c.isalpha() or unicodedata.category(c).startswith("M") or c in " .'-’" for c in match[1]):
                    continue
                if len(match[1].split()) < 2:
                    continue
            if name == "address" and not (any(c.isdigit() for c in match[1]) and any(c.isalpha() for c in match[1])):
                continue
            if name == "card" and not _luhn(match[1]):
                continue
            if name == "iban":
                length = _iban_end(match[1])
                if not length:
                    continue
                end = start + length
            if offsets is not None:
                start, end = offsets[start], offsets[end - 1] + 1
            yield start, end, name


def pii_kinds(text: str) -> tuple[str, ...]:
    """Return unique category names in policy order without matched values."""
    return tuple(dict.fromkeys(name for _, _, name in _matches(text)))


def redact(text: str) -> str:
    """Replace the union of overlapping identifier spans with a fixed marker."""
    result = []
    cursor = 0
    for start, end, _ in sorted(_matches(text)):
        if start >= cursor:
            result.extend((text[cursor:start], "[REDACTED]"))
        cursor = max(cursor, end)
    return "".join((*result, text[cursor:]))
