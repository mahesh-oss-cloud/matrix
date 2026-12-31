# Deploy the Matrix gateway

Serve the [gateway](safety.md#serve-a-model-over-http) as a WSGI application.
Configure the host with a trusted model function and a secret from your secret store.

```python
from matrixlab import Gateway

def build_gateway(model, secret):
    return Gateway(
        model,
        token=secret,
        require_https=True,
        max_in_flight=8,
        requests_per_minute=60,
    )
```

These limits are examples for one application instance. Choose values based on provider
quotas and measured latency. Existing callers keep HTTPS enforcement and both limits
disabled unless they set them.

## Set the trust boundary

1. Terminate TLS at a trusted ingress. Restrict worker access to that ingress. Have the
   WSGI server set `wsgi.url_scheme` from its own TLS session or authenticated proxy
   metadata. Matrix ignores client forwarding headers. The HTTPS check rejects insecure
   requests with 403. It cannot protect a token already sent over plaintext.
2. Use a random bearer token with at least 32 printable ASCII characters and no spaces.
   Keep it server-side. Authenticate and authorize individual users at ingress. Strip
   client authorization headers before injecting the service token. Rotate the token
   through your secret store and restart workers.
3. Permit only POST to `/v1/respond` without a query string. Reject duplicate framing
   and authorization headers before WSGI merges them. Set the body limit to 256 KiB.
   Forward buffered UTF-8 plain text with one Content-Length header. Disable request
   compression. Set read deadlines at ingress and explicit timeouts on model calls.
4. Apply per-client quotas before authentication. The instance limits apply after
   authentication and header validation. The rolling 60-second window counts admitted
   requests even if a body read fails, a policy blocks or a provider raises. Busy
   instances return 429 with Retry-After in seconds. Bound retries and add jitter.
5. Use a production WSGI server. A separate process or replica has independent counters
   and limits. With four workers at the example settings, the aggregate ceiling is
   32 simultaneous requests and 240 admissions per minute. Use shared ingress quotas
   for a global cap. Restarts clear counters.

## Verify before rollout

Run `pytest -q packages/matrix/tests/test_gateway.py` from the repository root with
the SDK installed. Test the actual ingress with synthetic requests. Confirm 401 for a
missing token over TLS, 403 for a blocked prompt, 413 for an oversized payload and
429 under controlled saturation. Confirm recovery after the window expires.

Monitor HTTP status, queue depth, model latency and provider timeouts separately
from policy counters. Exclude credentials, query strings, request bodies and replies
from application, proxy and tracing logs.
