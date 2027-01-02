"""Buffered WSGI gateway for a host-controlled model and review route."""

import json
import math
import re
from collections import Counter, deque
from collections.abc import Callable
from hmac import compare_digest
from threading import Lock
from time import monotonic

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
        require_https: bool = False,
        max_in_flight: int | None = None,
        requests_per_minute: int | None = None,
    ):
        if type(require_https) is not bool:
            raise ValueError("Use a boolean for require_https.")
        for limit in (max_in_flight, requests_per_minute):
            if limit is not None and (type(limit) is not int or limit < 1):
                raise ValueError("Use positive integer gateway limits.")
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
        self._require_https = require_https
        self._max_in_flight = max_in_flight
        self._requests_per_minute = requests_per_minute
        self._in_flight = 0
        self._admissions: deque[float] = deque()

    def summary(self) -> dict[str, int]:
        with self._lock:
            return dict(self._counts)

    def __call__(self, environ, start_response):
        def respond(status, *headers, **payload):
            body = json.dumps(payload).encode()
            start_response(
                status,
                [
                    ("Content-Type", "application/json"),
                    ("Cache-Control", "no-store"),
                    ("X-Content-Type-Options", "nosniff"),
                    ("Content-Security-Policy", "default-src 'none'; frame-ancestors 'none'"),
                    *headers,
                    ("Content-Length", str(len(body))),
                ],
            )
            return [body]

        if self._require_https and environ.get("wsgi.url_scheme") != "https":
            return respond("403 Forbidden", error="https_required")
        auth = environ.get("HTTP_AUTHORIZATION", "")
        if not auth.isascii() or not compare_digest(auth, self._auth):
            return respond("401 Unauthorized", ("WWW-Authenticate", "Bearer"), error="unauthorized")
        if environ.get("PATH_INFO") != "/v1/respond":
            return respond("404 Not Found", error="unknown_route")
        if environ.get("REQUEST_METHOD") != "POST":
            return respond("405 Method Not Allowed", ("Allow", "POST"), error="post_required")
        if environ.get("QUERY_STRING"):
            return respond("400 Bad Request", error="unexpected_query")
        media = environ.get("CONTENT_TYPE", "").lower()
        if "HTTP_CONTENT_ENCODING" in environ or not re.fullmatch(r"text/plain(?:[ \t]*;[ \t]*charset=utf-8)?", media):
            return respond("415 Unsupported Media Type", error="utf8_text_required")
        length = environ.get("CONTENT_LENGTH") or ""
        if "HTTP_TRANSFER_ENCODING" in environ or not re.fullmatch(r"[0-9]{1,9}", length):
            return respond("400 Bad Request", error="invalid_length")
        size = int(length)
        if size > 262144:
            return respond("413 Payload Too Large", error="too_large")
        if not size:
            return respond("400 Bad Request", error="invalid_body")
        retry = self._admit()
        if retry:
            return respond("429 Too Many Requests", ("Retry-After", str(retry)), error="capacity_limit")
        try:
            return self._process(environ["wsgi.input"], size, respond)
        finally:
            with self._lock:
                self._in_flight -= 1

    def _admit(self) -> int:
        """Reserve one slot atomically or return a retry delay in seconds."""
        with self._lock:
            if self._max_in_flight is not None and self._in_flight >= self._max_in_flight:
                return 1
            if self._requests_per_minute is not None:
                now = monotonic()
                while self._admissions and self._admissions[0] <= now - 60:
                    self._admissions.popleft()
                if len(self._admissions) >= self._requests_per_minute:
                    return max(1, math.ceil(self._admissions[0] + 60 - now))
                self._admissions.append(now)
            self._in_flight += 1
            return 0

    def _process(self, stream, size, respond):
        try:
            data = stream.read(size)
        except (OSError, ValueError):
            return respond("400 Bad Request", error="body_read_failed")
        if not isinstance(data, bytes) or len(data) != size:
            return respond("400 Bad Request", error="invalid_body")
        try:
            prompt = data.decode("utf-8")
        except UnicodeDecodeError:
            return respond("400 Bad Request", error="invalid_encoding")
        guard = Supervisor(self._policy, detector=self._detector)
        try:
            reply = guard.call(prompt, self._primary, review=self._review, verify=self._verify)
        except Blocked:
            if guard.summary().get("verifier_error"):
                return respond("502 Bad Gateway", error="provider_failure")
            return respond("403 Forbidden", error="policy_denied")
        except Exception:
            return respond("502 Bad Gateway", error="provider_failure")
        finally:
            with self._lock:
                self._counts.update(guard.summary())
        return respond("200 OK", reply=reply)
