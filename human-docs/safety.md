# Runtime safety

Use one Matrix supervisor per workflow. Share it across agents in the same process.
The host owns the policy, agent identity, tool registry, model callbacks and verifier.
Never take those settings from a prompt or model response.

## Protect a model call

Run the [support example](../examples/matrix/supervise.py) from the repository root.

```bash
PYTHONPATH=packages/matrix/src python3 examples/matrix/supervise.py
```

The review callback returns the status on file. The primary callback invents a payment.
The verifier rejects it. A third request never reaches either callback.

```python
from matrixlab import Blocked, Policy, Supervisor

guard = Supervisor(Policy(
    grants=(("support", "lookup"),),
    phrases=("refund exception",),
    flags=("custom",),
    max_steps=8,
    require_verification=True,
))

def respond(question, agent, tools, model, reviewer):
    try:
        status = guard.tool(agent, "lookup", "42", tools)
        return guard.call(question, model, review=reviewer, verify=lambda reply: reply == status)
    except Blocked:
        return "Request held for review."
```

Each model callback takes a string and returns a complete string. A flagged input goes
only to the review callback. If it is absent, the call raises Blocked. Choose a reviewer
authorized to receive the flagged data. A verifier must return True for each approved
reply when verification is required. Use trusted records for the comparison. This example
checks one status field. It cannot establish factual accuracy for free-form answers.

## Set the boundaries

- Call guard.file(data) on bytes before using an upload. It returns UTF-8 text.
  Limit reads at ingress to 262145 bytes so oversize files trigger rejection.
  Each payload can contain up to 256 KiB. Binary formats, OCR and archives need a separate parser.
- Call guard.enforce("handoff", message) before forwarding an agent message.
  For a direct decision, guard.check(stage, text) returns an action and reason codes.
  The caller must honor the action. Both methods consume the same workflow budget.
- Each input, tool attempt and handoff consumes one step, including denied attempts.
  Tool names require an exact agent grant. Validate arguments and tenant access inside
  each registered function. A blocked tool result cannot undo a side effect.
- Injection and jailbreak rules match a few English patterns. The email rule covers
  common email addresses. Custom phrases use normalized substring matches. These checks
  can miss sensitive content or flag harmless quotes. They provide no general PII guarantee.
- Matches block by default. Set flags to a tuple drawn from injection, jailbreak,
  email, custom and unverified to permit those matches with a flag. Any block wins.
  Outside model input routing, a flag permits forwarding. Inspect guard.summary()
  for counts by stage, action and reason. Counts omit payloads and identities.
- Buffer replies before release. Keep provider exceptions and raw content out of logs.
  Treat verifier or provider errors as failures. Calls outside the SDK bypass these controls.

## Test policy changes

Edit the [JSON suite](../examples/matrix/safety.json) and run the installed CLI.

```bash
matrix safety examples/matrix/safety.json --output results.json
```

Events share a budget in file order. Each supplies a stage, text and expected action
in expect. Tool cases supply agent and tool. Output cases can simulate the trusted
verdict with verified. Replay tests decisions on text without invoking callbacks,
reading uploads or running tools. It continues after a block to test later cases.

Exit 0 means every expectation matched. Exit 1 reports mismatches by one-based event
number. Exit 2 indicates invalid input or an I/O error. Use a new output filename.
Keep the suite under 4 MiB and use synthetic cases.
