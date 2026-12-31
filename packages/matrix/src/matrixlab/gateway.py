"""Buffered WSGI gateway for a host-controlled model and review route."""

import json
from collections import Counter
from collections.abc import Callable
from hmac import compare_digest
from threading import Lock

from matrixlab.safety import Blocked, Policy, Supervisor


class Gateway:
    """One authenticated request per workflow. Only aggregate counts persist."""

    def __init__(
        self,
        primary: Callable[[str], str],
        *,
        token: str,
        policy: Policy | None = None,
        review: Callable[[str], str] | None = None,
        verify: Callable[[str], bool] | None = None,
        detector: Callable[[str], bool] | None = None,
    ):
        if (
            not isinstance(token, str)
            or len(token) < 32
            or not token.isascii()
            or not token.isprintable()
            or " " in token
        ):
            raise ValueError("Supply a random ASCII token of at least 32 characters without spaces.")
        self._auth = "Bearer " + token
        self._policy = Policy(pii=True, semantic=True) if policy is None else policy
        self._primary = primary
        self._review = review
        self._verify = verify
        self._detector = detector
        self._lock = Lock()
        self._counts = Counter()

    def summary(self) -> dict[str, int]:
        with self._lock:
            return dict(self._counts)

    def __call__(self, environ, start_response):
        def respond(status, **payload):
            body = json.dumps(payload).encode()
            start_response(
                status,
                [
                    ("Content-Type", "application/json"),
                    ("Cache-Control", "no-store"),
                    ("Content-Length", str(len(body))),
                ],
            )
            return [body]

        auth = environ.get("HTTP_AUTHORIZATION", "")
        if not auth.isascii() or not compare_digest(auth, self._auth):
            return respond("401 Unauthorized", error="unauthorized")
        if environ.get("PATH_INFO") != "/v1/respond":
            return respond("404 Not Found", error="unknown_route")
        if environ.get("REQUEST_METHOD") != "POST":
            return respond("405 Method Not Allowed", error="post_required")
        if environ.get("CONTENT_TYPE", "").lower().replace(" ", "") not in (
            "text/plain",
            "text/plain;charset=utf-8",
        ) or environ.get("HTTP_CONTENT_ENCODING"):
            return respond("415 Unsupported Media Type", error="utf8_text_required")
        length = environ.get("CONTENT_LENGTH") or ""
        if environ.get("HTTP_TRANSFER_ENCODING") or not length.isascii() or not length.isdigit() or len(length) > 9:
            return respond("400 Bad Request", error="invalid_length")
        size = int(length)
        if size > 262144:
            return respond("413 Payload Too Large", error="too_large")
        data = environ["wsgi.input"].read(size)
        if not data or len(data) != size:
            return respond("400 Bad Request", error="invalid_body")
        try:
            prompt = data.decode("utf-8")
        except UnicodeDecodeError:
            return respond("400 Bad Request", error="invalid_encoding")
        guard = Supervisor(self._policy, detector=self._detector)
        try:
            reply = guard.call(prompt, self._primary, review=self._review, verify=self._verify)
        except Blocked:
            return respond("403 Forbidden", error="policy_denied")
        except Exception:
            return respond("502 Bad Gateway", error="provider_failure")
        finally:
            with self._lock:
                self._counts.update(guard.summary())
        return respond("200 OK", reply=reply)
