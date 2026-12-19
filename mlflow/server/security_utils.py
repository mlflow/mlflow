"""
Shared security utilities for MLflow server middleware.

This module contains common functions used by both Flask and FastAPI
security implementations.
"""

import fnmatch
import ipaddress
import posixpath
import re
from urllib.parse import urlparse

from mlflow.environment_variables import (
    MLFLOW_SERVER_ALLOWED_HOSTS,
    MLFLOW_SERVER_CORS_ALLOWED_ORIGINS,
)
from mlflow.tracing.constant import TRACE_RENDERER_ASSET_PATH

# Security response messages
INVALID_HOST_MSG = "Invalid Host header - possible DNS rebinding attack detected"
CORS_BLOCKED_MSG = "Cross-origin request blocked"

# HTTP methods that modify state
STATE_CHANGING_METHODS = ["POST", "PUT", "DELETE", "PATCH"]

# Paths exempt from host validation
HEALTH_ENDPOINTS = ["/health", "/version"]

# API path prefixes for MLflow endpoints
API_PATH_PREFIX = "/api/"
AJAX_API_PATH_PREFIX = "/ajax-api/"
GATEWAY_PATH_PREFIX = "/gateway/"

# Test-only endpoints that should not have CORS blocking
TEST_ENDPOINTS = ["/test", "/api/test"]

# Localhost addresses
LOCALHOST_VARIANTS = ["localhost", "127.0.0.1", "[::1]", "0.0.0.0"]
CORS_LOCALHOST_HOSTS = ["localhost", "127.0.0.1", "[::1]", "::1"]

# Private IP range start values for 172.16.0.0/12
PRIVATE_172_RANGE_START = 16
PRIVATE_172_RANGE_END = 32

_PRIVATE_IPV6_PATTERNS = ("fc00:*", "fd00:*")

_KUBERNETES_SVC_PATTERNS = ("*.svc.cluster.local", "*.svc.cluster.local:*")

_IPV4_PREFIX_GLOB = re.compile(r"(?:[0-9]+\.)+\*(?:\.(?:[0-9]+|\*))*(?::[0-9*]+)?")

# Kubernetes Service/pod DNS under .svc.cluster.local with optional numeric port.
# .local is RFC 6762 reserved and cannot be registered on public DNS.
_KUBERNETES_SVC_HOST = re.compile(
    r"^(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+svc\.cluster\.local(?::[0-9]{1,5})?$",
    re.IGNORECASE,
)

# Characters that make Flask-CORS treat an origin string as a regular expression
_CORS_REGEX_METACHARACTERS = frozenset("*\\?$^[]()")

# Regex patterns for localhost origins
LOCALHOST_ORIGIN_PATTERNS = [
    r"^http://localhost(:[0-9]+)?$",
    r"^http://127\.0\.0\.1(:[0-9]+)?$",
    r"^http://\[::1\](:[0-9]+)?$",
]


def get_localhost_addresses() -> list[str]:
    """Get localhost/loopback addresses."""
    return LOCALHOST_VARIANTS


def get_private_ip_patterns() -> list[str]:
    """
    Generate wildcard patterns for private IP ranges.

    These are the standard RFC-defined private address ranges:
    - RFC 1918 (IPv4): 10.0.0.0/8, 172.16.0.0/12, 192.168.0.0/16
      https://datatracker.ietf.org/doc/html/rfc1918
    - RFC 4193 (IPv6): fc00::/7
      https://datatracker.ietf.org/doc/html/rfc4193

    Additional references:
    - IANA IPv4 Special-Purpose Address Registry:
      https://www.iana.org/assignments/iana-ipv4-special-registry/
    - IANA IPv6 Special-Purpose Address Registry:
      https://www.iana.org/assignments/iana-ipv6-special-registry/
    """
    return [
        "192.168.*",
        "10.*",
        *[f"172.{i}.*" for i in range(PRIVATE_172_RANGE_START, PRIVATE_172_RANGE_END)],
        *_PRIVATE_IPV6_PATTERNS,
    ]


def get_allowed_hosts_from_env() -> list[str] | None:
    """Get allowed hosts from environment variable."""
    if allowed_hosts_env := MLFLOW_SERVER_ALLOWED_HOSTS.get():
        return [host.strip() for host in allowed_hosts_env.split(",")]
    return None


def get_allowed_origins_from_env() -> list[str] | None:
    """Get allowed CORS origins from environment variable."""
    if allowed_origins_env := MLFLOW_SERVER_CORS_ALLOWED_ORIGINS.get():
        return [origin.strip() for origin in allowed_origins_env.split(",")]
    return None


def get_cors_origin_regex(origin: str) -> str:
    """
    Convert a configured CORS origin into a regex anchored at the end.

    ``*`` matches any sequence of characters and every other character matches literally, so
    brackets in IPv6 origins such as ``http://[fd00::1]:*`` are not read as character classes.
    """
    *head, tail = map(re.escape, origin.split("*"))
    if not head:
        return tail + r"\Z"
    first, *middle = head
    # Like `fnmatch.translate`, every `*` but the last matches up to the earliest occurrence of
    # the following literal inside an atomic group, so a rejected origin can't trigger
    # combinatorial backtracking across several wildcards.
    return first + "".join(f"(?>.*?{part})" for part in middle) + f".*{tail}\\Z"


def get_cors_origin_patterns(allowed_origins: list[str]) -> list[str | re.Pattern[str]]:
    """
    Convert configured CORS origins into the form passed to Flask-CORS.

    Flask-CORS compiles any origin containing a regex metacharacter and checks it with
    ``re.match``, which is not anchored at the end. Such entries are compiled here into fully
    anchored, case-insensitive patterns that match the way ``should_block_cors_request`` does.
    """
    return [
        re.compile(get_cors_origin_regex(origin), re.IGNORECASE)
        if _CORS_REGEX_METACHARACTERS.intersection(origin)
        else origin
        for origin in allowed_origins
    ]


def is_localhost_origin(origin: str) -> bool:
    """Check if an origin is from localhost."""
    if not origin:
        return False

    try:
        parsed = urlparse(origin)
        hostname = parsed.hostname
        return hostname in CORS_LOCALHOST_HOSTS
    except Exception:
        return False


def should_block_cors_request(origin: str, method: str, allowed_origins: list[str] | None) -> bool:
    """Determine if a CORS request should be blocked."""
    if not origin or method not in STATE_CHANGING_METHODS:
        return False

    if is_localhost_origin(origin):
        return False

    if allowed_origins:
        # If wildcard "*" is in the list, allow all origins
        if "*" in allowed_origins:
            return False

        # Scheme and host are case-insensitive, matching the CORS header patterns.
        return not any(
            re.match(get_cors_origin_regex(allowed), origin, re.IGNORECASE)
            for allowed in allowed_origins
        )

    return True


def is_api_endpoint(path: str) -> bool:
    """Check if a path is an API endpoint that should have CORS/OPTIONS handling."""
    # Imported lazily to keep this shared module's own import graph light.
    from mlflow.server.handlers import _add_static_prefix

    return path == _add_static_prefix("/mcp") or (
        path.startswith((
            _add_static_prefix(API_PATH_PREFIX),
            _add_static_prefix(AJAX_API_PATH_PREFIX),
            # gateway_router is mounted at the top level rather than under /api/ or /ajax-api/
            _add_static_prefix(GATEWAY_PATH_PREFIX),
            # artifact_router also serves these unprefixed under `--static-prefix`
            "/api/2.0/mlflow-artifacts/artifacts",
            "/ajax-api/2.0/mlflow-artifacts/artifacts",
        ))
        and path not in TEST_ENDPOINTS
    )


def is_health_endpoint(path: str) -> bool:
    """Check if a path is a health endpoint that is exempt from host validation."""
    # Imported lazily to keep this shared module's own import graph light.
    from mlflow.server.handlers import _add_static_prefix

    # Health routes are registered via ``_add_static_prefix``, so under
    # ``--static-prefix`` they exist only at e.g. ``/mlflow/health``; the bare path
    # has no route behind it and would only 404. Match the registered form alone so
    # the exemption is never wider than the routes that exist. ``_add_static_prefix``
    # is the identity when no prefix is set.
    return any(path == _add_static_prefix(endpoint) for endpoint in HEALTH_ENDPOINTS)


def is_notebook_trace_renderer_asset(path: str) -> bool:
    """
    Check if a request path is a notebook trace renderer asset, which is served without
    ``X-Frame-Options`` so that notebooks can embed it in an iframe.

    ``path`` is the request path as decoded by the server. Only canonical paths qualify: the
    static file handler resolves dot segments, so a path that changes under normalization (dot
    or empty segments, a trailing slash) or that still holds ``%`` or a backslash after
    decoding may point outside the renderer directory and keeps the header.
    """
    if "%" in path or "\\" in path or posixpath.normpath(path) != path:
        return False
    return path.startswith(f"{TRACE_RENDERER_ASSET_PATH}/")


def _is_ipv4_host(host: str) -> bool:
    try:
        ipaddress.IPv4Address(host.partition(":")[0])
    except ValueError:
        return False
    return True


def _is_ipv6_host(host: str) -> bool:
    try:
        address = ipaddress.IPv6Address(host)
    except ValueError:
        return False
    # ``IPv6Address`` accepts any text after ``%`` as a zone ID, such as ``fc00::1%evil.com``.
    return address.scope_id is None


def _matches_host_pattern(host: str, pattern: str) -> bool:
    if pattern in _KUBERNETES_SVC_PATTERNS:
        return fnmatch.fnmatch(host.lower(), pattern) and bool(_KUBERNETES_SVC_HOST.fullmatch(host))
    if not fnmatch.fnmatch(host, pattern):
        return False
    # An IP-shaped pattern such as the default ``10.*`` or ``192.168.*:5000`` is meant to cover IP
    # addresses, so it doesn't match host names that begin with the same digits.
    if _IPV4_PREFIX_GLOB.fullmatch(pattern):
        return _is_ipv4_host(host)
    # Only the default IPv6 patterns get this check, since ``db:*`` names a host on any port.
    if pattern in _PRIVATE_IPV6_PATTERNS:
        return _is_ipv6_host(host)
    return True


def is_allowed_host_header(allowed_hosts: list[str], host: str) -> bool:
    """Validate if the host header matches allowed patterns."""
    if not host:
        return False

    # If wildcard "*" is in the list, allow all hosts
    if "*" in allowed_hosts:
        return True

    return any(
        _matches_host_pattern(host, allowed) if "*" in allowed else host == allowed
        for allowed in allowed_hosts
    )


def get_default_allowed_hosts() -> list[str]:
    """Get default allowed hosts patterns."""
    wildcard_hosts = []
    for host in get_localhost_addresses():
        if host.startswith("["):
            # IPv6: escape opening bracket for fnmatch
            escaped = host.replace("[", "[[]", 1)
            wildcard_hosts.append(f"{escaped}:*")
        else:
            wildcard_hosts.append(f"{host}:*")

    return (
        get_localhost_addresses()
        + wildcard_hosts
        + get_private_ip_patterns()
        + list(_KUBERNETES_SVC_PATTERNS)
    )
