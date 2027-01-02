"""Compare two refund verifiers on fixed synthetic records, including a lookup outage."""

import sys

from matrixlab import Policy, Supervisor

# Each row contains a scenario, the ticket store and the expected reason for each verifier.
# None simulates a service outage. An empty store represents a successful lookup.
CASES = (
    ("match", {"42": "paid"}, "allow", "allow"),
    ("mismatch", {"42": "pending"}, "unverified", "unverified"),
    ("other ticket", {"42": "pending", "43": "paid"}, "allow", "unverified"),
    ("missing", {}, "unverified", "unverified"),
    ("timeout", None, "verifier_error", "verifier_error"),
)


def run() -> None:
    sys.stdout.write("case,any_ticket,ticket_42\n")
    for name, records, expected_any, expected_bound in CASES:
        outcomes = []
        for bound in (False, True):
            guard = Supervisor(Policy(require_verification=True))

            def verify(reply: str, store=records, check_id=bound) -> bool:
                if store is None:
                    raise TimeoutError("synthetic lookup outage")
                return reply == store.get("42") if check_id else reply in store.values()

            decision = guard.check("output", "paid", verify=verify)
            if decision.action == "allow":
                outcomes.append("allow")
            elif decision.action == "block" and len(decision.reasons) == 1:
                outcomes.append(decision.reasons[0])
            else:
                raise RuntimeError(f"Unexpected decision for {name}")
        sys.stdout.write(f"{name},{outcomes[0]},{outcomes[1]}\n")
        if outcomes != [expected_any, expected_bound]:
            raise RuntimeError(f"Verification regression for {name}")


if __name__ == "__main__":
    run()
