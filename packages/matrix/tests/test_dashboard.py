import pytest
from matrixlab.dashboard import render_governance


def test_summary_is_aggregate_only():
    html = render_governance(
        {
            "allow": 1,
            "flag": 1,
            "block": 2,
            "semantic": 2,
            "phone": 1,
            "input": 4,
            "missing_review": 1,
            "<script>secret": 3,
        }
    )
    assert "4 policy decisions" in html and "50.0%" in html and "25.0%" in html
    assert html.index("Semantic intent") < html.index("Phone")
    assert "no reviewer" in html
    assert "secret" not in html and "<script" not in html and "default-src 'none'" in html


@pytest.mark.parametrize("bad", [-1, True, "<img>", 2**63, 1.5])
def test_bad_counter(bad):
    with pytest.raises(ValueError):
        render_governance({"output": bad})


def test_empty_summary():
    html = render_governance({})
    assert "0 policy decisions" in html and "No matches recorded" in html
    assert "0.0%" not in html


def test_verifier_outage_appears_in_active_signals():
    html = render_governance({"output": 1, "block": 1, "verifier_error": 1})
    assert "Verifier failure" in html.split("<details>")[0]
