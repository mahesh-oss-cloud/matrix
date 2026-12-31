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


@pytest.mark.parametrize(
    ("kind", "field", "value"),
    [
        ("name", "Full name: ", "Zoë O’Connor"),
        ("name", "patient_name=", "आशा शर्मा"),
        ("name", "Name: ", "Jo\u200bn Doe"),
        ("address", "shipping_address: ", "42 Sample Road, Bengaluru 560001"),
        ("address", "Home address: ", "Apartment 7B, Example Lane"),
        ("bank_account", "Bank account no. ", "1234 5678 9012 3456"),
        ("ssn", "social security number: ", "123 45 6789"),
        ("ssn", "SSN: ", "123456789"),
        ("gstin", "", "27ABCDE1234F1Z5"),
    ],
)
def test_labeled_fields_and_identifiers(kind, field, value):
    text = f"{field}{value}; status: open"
    assert kind in pii_kinds(text)
    assert redact(text) == f"{field}[REDACTED]; status: open"


def test_distinct_multiline_fields():
    source = "Name: Léa Chen \r\n Address: 89 Test St, Apt 2\nNext step: pending"
    assert pii_kinds(source) == ("name", "address")
    assert redact(source) == "Name: [REDACTED] \r\n Address: [REDACTED]\nNext step: pending"


def test_structured_json_fields():
    source = '{"customer_name":"Ari Silva","street_address":"12 Test Street","ssn":"123456789"}'
    assert redact(source) == '{"customer_name":"[REDACTED]","street_address":"[REDACTED]","ssn":"[REDACTED]"}'


@pytest.mark.parametrize(
    "text",
    [
        "file name: Test Report",
        "passport application",
        "IP address: 127.0.0.1",
        "account status: open",
        "name: test",
        "address: unknown",
        "ticket 123456789",
        "name: " + "x" * 262000,
    ],
)
def test_label_false_positives(text):
    assert pii_kinds(text) == ()
