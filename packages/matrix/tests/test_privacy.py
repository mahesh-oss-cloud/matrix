import pytest
from matrixlab.privacy import pii_kinds, redact


@pytest.mark.parametrize(
    ("kind", "value"),
    [
        ("email", "alïce+test@example.org"),
        ("phone", "+91 98765 43210"),
        ("phone", "+1 (415) 555-0134"),
        ("phone", "+44 20 7946 0958"),
        ("phone", "98765 43210"),
        ("card", "4111 1111 1111 1111"),
        ("card", "4111  1111\t1111 1111"),
        ("card", "378282246310005"),
        ("pan", "ABCDE1234F"),
        ("ssn", "123-45-6789"),
        ("aadhaar", "2345-6789-1234"),
        ("iban", "GB82 WEST 1234 5698 7654 32"),
    ],
)
def test_structured_pii(kind: str, value: str):
    text = f"before {value} after"
    assert pii_kinds(text) == (kind,)
    assert redact(text) == "before [REDACTED] after"


def test_context_labels():
    text = "passport no. A1234567, date of birth: 2001-02-03"
    assert pii_kinds(text) == ("passport", "dob")
    assert redact(text) == "passport no. [REDACTED], date of birth: [REDACTED]"
    assert not pii_kinds("ticket A1234567 on 2001-02-03")


def test_normalized_offsets():
    text = "ﬀ: ａli\u200bce＠example.org / २३४५ ६७८९ १२३४!"
    assert pii_kinds(text) == ("email", "aadhaar")
    assert redact(text) == "ﬀ: [REDACTED] / [REDACTED]!"


def test_overlapping_values():
    text = "9876543210@example.org, b@example.org"
    assert pii_kinds(text) == ("email", "phone")
    assert redact(text) == "[REDACTED], [REDACTED]"
    assert redact(redact(text)) == redact(text)


def test_checksums_and_long_nonmatches():
    text = "GB83 WEST 1234 5698 7654 32, 4111 1111 1111 1112 " + "A" * 250000
    assert pii_kinds(text) == ()
    assert redact(text) == text
