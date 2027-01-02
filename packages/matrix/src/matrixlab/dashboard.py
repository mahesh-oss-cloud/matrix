"""Offline, script-free policy dashboards with fixed labels and aggregate counters."""

_ACTIONS = (("allow", "Allowed"), ("flag", "Flagged"), ("block", "Blocked"))
_STAGES = (
    ("input", "Input"),
    ("file", "File"),
    ("tool", "Tool call"),
    ("tool_result", "Tool result"),
    ("handoff", "Agent handoff"),
    ("output", "Output"),
)
_REASONS = (
    ("semantic", "Semantic intent"),
    ("detector_error", "Detector failure"),
    ("injection", "Prompt injection"),
    ("jailbreak", "Jailbreak"),
    ("email", "Email"),
    ("phone", "Phone"),
    ("card", "Payment card"),
    ("ssn", "SSN"),
    ("pan", "PAN"),
    ("aadhaar", "Aadhaar"),
    ("iban", "IBAN"),
    ("passport", "Passport"),
    ("dob", "Date of birth"),
    ("name", "Name"),
    ("address", "Address"),
    ("bank_account", "Bank account"),
    ("gstin", "GSTIN"),
    ("custom", "Custom phrase"),
    ("verifier_error", "Verifier failure"),
    ("unverified", "Unverified reply"),
    ("step_limit", "Step limit"),
    ("unauthorized", "Unauthorized tool"),
    ("invalid_text", "Invalid text"),
)
_HEADER = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Matrix · Governance</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f5f7fa;color:#172031;font:15px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main,header>div{width:min(94%,1020px);margin:auto}
header{background:#132036;color:white}
header>div,.line,.legend,.outcomes{display:flex;align-items:center;gap:12px}
header>div{height:66px}
header strong{font-size:21px;letter-spacing:-.7px}
header span{margin-left:auto;color:#b7d6ef;font:12px monospace;letter-spacing:.1em}
.logo{width:23px;height:23px;background:repeating-conic-gradient(#6ee1c8 0 25%,transparent 0 50%) 0 0/15px 15px}
h1{font-size:clamp(25px,4vw,34px);letter-spacing:-.045em;margin:30px 0 18px}
h2{font-size:18px;letter-spacing:-.02em;margin:0}
section{padding:24px;background:white;border:1px solid #dce3ec;border-radius:16px}
.line{justify-content:space-between;flex-wrap:wrap}
small,footer,p{font-size:13px;color:#536177}
p{margin:6px 0 16px}
.outcomes{gap:4px;margin:21px 0;height:14px;border-radius:5px;overflow:hidden;background:#eef2f7}
i{display:block;background:var(--color);height:100%}
.allow{--color:#0c896f}.flag{--color:#eca120}.block{--color:#dc485d}
.legend{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}
.legend b{display:block;font-size:26px;overflow-wrap:anywhere}
.legend i{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:6px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin:18px 0}
.row{display:grid;grid-template-columns: minmax(110px,38%) 1fr minmax(58px,auto);align-items:center;
gap:8px;padding:9px 0;font-size:14px}
.row b{text-align:right;overflow-wrap:anywhere;max-width:100px}
.track{height:8px;background:#eef2f7;border-radius:8px;overflow:hidden}
.track i{--color:#4a67cb;border-radius:8px}
.percent{display:none}
input{accent-color:#344cb5;vertical-align:middle}
label,summary{font-size:13px;font-weight:500;color:#334ca9;cursor:pointer}
main:has(#share:checked) .percent{display:inline}
main:has(#share:checked) .count{display:none}
summary{margin-top:14px}
footer{padding-bottom:32px}
@media(max-width:760px){.grid{grid-template-columns:1fr}section{padding:16px}.legend{font-size:13px}}
@media print{section{break-inside:avoid}*{print-color-adjust:exact}label{display:none}}
</style></head><body>
<header><div><div class="logo"></div><strong>Matrix</strong><span>OFFLINE REPORT</span></div></header>
<main><div class="line"><h1>Governance overview</h1>
<label><input id="share" type="checkbox"> Show shares of decisions</label></div>"""


def _metric(n: int, total: int) -> str:
    percent = f"{100 * n / total:.1f}%" if total else "—"
    return f'<b><span class="count">{n:,}</span><span class="percent">{percent}</span></b>'


def _row(label: str, n: int, total: int) -> str:
    width = min(n * 100 / total, 100) if total else 0
    return f'<div class="row">{label}<div class="track"><i style="width:{width}%"></i></div>{_metric(n, total)}</div>'


def render_governance(summary: dict[str, int]) -> str:
    """Render a standalone HTML snapshot. Only known nonnegative integer counters appear."""
    counts = {}
    for key in ("steps", "mismatches", "missing_review", *(name for name, _ in _ACTIONS + _STAGES + _REASONS)):
        value = summary.get(key, 0)
        if type(value) is not int or not 0 <= value < 2**63:
            raise ValueError("Supply nonnegative counters within the signed 64-bit range.")
        counts[key] = value

    total = sum(counts[key] for key, _ in _ACTIONS)
    segments = "".join(f'<i class="{key}" style="flex:{counts[key]}"></i>' for key, _ in _ACTIONS if counts[key])
    legend = "".join(
        f'<div><i class="{key}"></i>{label}{_metric(counts[key], total)}</div>' for key, label in _ACTIONS
    )
    stages = "".join(_row(label, counts[key], total) for key, label in _STAGES)
    reasons = "".join(
        _row(label, counts[key], total)
        for key, label in sorted(_REASONS, key=lambda pair: -counts[pair[0]])
        if counts[key]
    )
    inactive = ", ".join(label for key, label in _REASONS if not counts[key])
    details = f"<details><summary>Signals with zero matches</summary><p>{inactive}</p></details>" if inactive else ""
    warning = (
        f"<p>Flagged inputs held because no reviewer was available · {counts['missing_review']:,}</p>"
        if counts["missing_review"]
        else ""
    )
    if "mismatches" in summary:
        warning += f"<p>Policy test mismatches · {counts['mismatches']:,}</p>"
    heading = f"{total:,} policy decision" + ("s" if total != 1 else "")
    return (
        _HEADER
        + f"""
<section><div class="line"><h2>{heading}</h2><small>Step attempts · {counts["steps"]:,}</small></div>
<div class="outcomes">{segments}</div><div class="legend">{legend}</div>{warning}</section>
<div class="grid">
<section><h2>Workflow stages</h2><p>Each check contributes one decision.</p>{stages}</section>
<section><h2>Policy signals</h2><p>One decision can trigger several signals.</p>
{reasons or "<p>No matches recorded.</p>"}{details}</section></div>
<footer>Aggregate counts only · No prompts, files or replies included</footer>
</main></body></html>"""
    )
