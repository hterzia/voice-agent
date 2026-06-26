"""Access guard for the read-only ``/debug/*`` diagnostics endpoints.

These endpoints expose operational telemetry (per-turn metrics, vLLM/GPU infra
stats). The phone gateway is forwarded to a *public* ngrok URL and both products
run with ``network_mode: host``, so the endpoints must not be open to the
internet/LAN by default.

:func:`debug_guard` is a FastAPI dependency shared by both products (web + the
phone gateway) — it lives in :mod:`src.common` so neither product imports the
other. Policy:

* If ``VA_DEBUG_TOKEN`` is set, a request must carry a matching
  ``X-Debug-Token`` header (constant-time compared). This is the way to reach
  the endpoints remotely.
* If ``VA_DEBUG_TOKEN`` is unset, only *direct on-box* requests are allowed —
  the client must be loopback **and** the request must not have arrived through
  a forwarding proxy. ngrok (and any reverse proxy) adds an ``X-Forwarded-For``
  header, so a public request tunnelled to ``localhost`` is rejected even though
  its socket peer is ``127.0.0.1``. This keeps on-box ``curl localhost`` working
  while closing the public/LAN path by default.
"""

from __future__ import annotations

import hmac
import os

from fastapi import HTTPException, Request

# Socket peers we treat as "on this host".
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})
# Presence of any of these means the request was relayed by a proxy (ngrok,
# load balancer, …) rather than made directly to us.
_PROXY_HEADERS = ("x-forwarded-for", "forwarded", "x-real-ip")

_TOKEN_ENV = "VA_DEBUG_TOKEN"
_TOKEN_HEADER = "x-debug-token"


def debug_guard(request: Request) -> None:
    """Allow read-only debug access only when authorized; else raise 403.

    Use as a FastAPI dependency: ``@app.get("/debug/x", dependencies=[Depends(debug_guard)])``.
    """
    token = os.environ.get(_TOKEN_ENV)
    if token:
        provided = request.headers.get(_TOKEN_HEADER, "")
        if hmac.compare_digest(provided, token):
            return
        raise HTTPException(
            status_code=403,
            detail="debug endpoints require a valid X-Debug-Token",
        )

    # No token configured → only direct, non-proxied loopback requests.
    client_host = request.client.host if request.client else None
    proxied = any(h in request.headers for h in _PROXY_HEADERS)
    if client_host in _LOOPBACK_HOSTS and not proxied:
        return

    raise HTTPException(
        status_code=403,
        detail=(
            "debug endpoints are restricted to the local host; set VA_DEBUG_TOKEN "
            "and send an X-Debug-Token header for remote access"
        ),
    )
