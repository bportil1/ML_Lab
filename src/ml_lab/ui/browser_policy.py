"""Resource boundary for ML Lab's local browser workbench.

This is intentionally independent of PAH's external-service permission: the
workbench has no managed remote executor, and its browser requires local assets
only. It is not a network sandbox or an authorization boundary for the host.
"""
from __future__ import annotations

# Relative and same-origin URLs work both at / and at a host-mounted prefix.
# Inline styles are used by the templates and shared graph/matrix renderers.
# Blob/data images support the existing SVG-to-PNG export path. Executable
# scripts (including dynamic module imports) must be served by the same origin.
LOCAL_RESOURCE_POLICY = "; ".join((
    "default-src 'none'",
    "script-src 'self'",
    "style-src 'self' 'unsafe-inline'",
    "img-src 'self' data: blob:",
    "font-src 'self' data:",
    "connect-src 'self'",
    "object-src 'none'",
    "frame-src 'none'",
    "base-uri 'none'",
    "form-action 'self'",
))


def restrict_browser_resources(response):
    """Restrict document responses, not JSON/data or the enclosing host app.

    Add rather than replace CSP so any stricter caller policy still applies.
    Do not set frame-ancestors: PAH may embed this independently served UI.
    """
    if response.mimetype in {"text/html", "application/xhtml+xml", "image/svg+xml"}:
        if LOCAL_RESOURCE_POLICY not in response.headers.getlist("Content-Security-Policy"):
            response.headers.add("Content-Security-Policy", LOCAL_RESOURCE_POLICY)
        response.headers["X-DNS-Prefetch-Control"] = "off"
    return response
