"""Connect-time SSRF protection for AI Gateway upstream calls.

Write-time validation of a secret's ``api_base`` cannot stop DNS rebinding, redirects to
internal hosts, or rows stored before it existed. This module enforces the same policy at
the egress point: ``SSRFGuardedResolver`` rejects non-public addresses before aiohttp dials
them, ``assert_public_upstream_url`` covers IP literals (which aiohttp never resolves), and
``assert_public_upstream_host`` is the pre-call check for LiteLLM's own HTTP client.
``_aiohttp_post`` never follows redirects, and ``refuse_upstream_redirects`` makes the HTTP
clients LiteLLM uses refuse redirects from the upstream it was checked against.

Enforcement is per request via ``upstream_ssrf_protection`` (set in
``mlflow.server.gateway_api._enable_upstream_ssrf_protection``) and is skipped entirely
when ``MLFLOW_GATEWAY_API_BASE_ALLOW_PRIVATE_IPS`` is true.
"""

import asyncio
import functools
import ipaddress
import socket
import threading
from contextvars import ContextVar
from typing import Any, Callable
from urllib.parse import urlparse

import aiohttp
import yarl
from aiohttp import hdrs
from aiohttp.abc import AbstractResolver
from aiohttp.resolver import DefaultResolver

from mlflow.environment_variables import MLFLOW_GATEWAY_API_BASE_ALLOW_PRIVATE_IPS
from mlflow.utils.validation import _is_ip_literal_like, _is_public_ip


class GatewaySSRFProtectionError(Exception):
    """Raised when an upstream connection would target a non-public IP address.

    Not an ``OSError`` subclass, so aiohttp propagates it unchanged instead of wrapping it.
    """


# Request-scoped: set by mlflow.server.gateway_api once the endpoint config is known, so
# every provider call for that request, including streamed bodies, observes it.
upstream_ssrf_protection: ContextVar[bool] = ContextVar(
    "gateway_upstream_ssrf_protection", default=False
)


# The ``api_base`` values handed to LiteLLM during the current request, checked by
# ``assert_public_upstream_host``. A redirect from one of these hosts is refused.
_redirect_guarded_upstreams: ContextVar[tuple[str, ...]] = ContextVar(
    "gateway_redirect_guarded_upstreams", default=()
)

_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
_redirect_guard_lock = threading.Lock()
_redirect_guard_installed = False


def upstream_protection_enabled() -> bool:
    """Whether upstream connections made for the current request must target public IPs."""
    return upstream_ssrf_protection.get() and not MLFLOW_GATEWAY_API_BASE_ALLOW_PRIVATE_IPS.get()


def _assert_public_ip(ip_str: str, host: str) -> None:
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError as e:
        raise GatewaySSRFProtectionError(
            f"Gateway upstream {host!r} resolved to an invalid IP address: {ip_str!r}"
        ) from e
    if not _is_public_ip(ip):
        raise GatewaySSRFProtectionError(
            f"Gateway upstream connection blocked: {host!r} resolves to {ip}, which is not a "
            "public IP address. Set MLFLOW_GATEWAY_API_BASE_ALLOW_PRIVATE_IPS=true to allow "
            "private upstreams."
        )


def _parse_upstream_hostname(url: str) -> str:
    try:
        hostname = urlparse(url).hostname
    except ValueError as e:
        raise GatewaySSRFProtectionError(f"Invalid gateway upstream URL {url!r}: {e}") from e
    if not hostname:
        raise GatewaySSRFProtectionError(f"Gateway upstream URL must include a hostname: {url!r}")
    return hostname


def assert_public_upstream_url(url: str) -> None:
    """Reject an upstream URL whose host is a non-public or non-canonical IP literal.

    Hostnames are left to ``SSRFGuardedResolver`` at connect time. Anything aiohttp would
    dial as a literal must parse canonically, since aiohttp skips the resolver for it and
    ``socket`` would silently map a legacy spelling such as ``127.1`` onto an address.
    """
    if not upstream_protection_enabled():
        return
    hostname = _parse_upstream_hostname(url)
    if not _is_ip_literal_like(hostname):
        return
    try:
        ipaddress.ip_address(hostname)
    except ValueError as e:
        raise GatewaySSRFProtectionError(
            f"Gateway upstream host {hostname!r} is not a canonical IP address literal."
        ) from e
    _assert_public_ip(hostname, hostname)


async def _getaddrinfo(hostname: str) -> list[Any]:
    return await asyncio.get_running_loop().getaddrinfo(hostname, None)


async def assert_public_upstream_host(url: str) -> None:
    """Resolve an upstream URL's host and reject it unless every address is public.

    For clients that bypass ``_aiohttp_post`` (LiteLLM). The lookup is separate from the
    client's own, so a DNS-rebinding window remains between the two.
    """
    if not upstream_protection_enabled():
        return
    assert_public_upstream_url(url)
    hostname = _parse_upstream_hostname(url)
    if _is_ip_literal_like(hostname):
        return
    try:
        addr_infos = await _getaddrinfo(hostname)
    except (OSError, UnicodeError, ValueError) as e:
        raise GatewaySSRFProtectionError(
            f"Cannot resolve gateway upstream host {hostname!r}: {e}"
        ) from e
    for addr_info in addr_infos:
        _assert_public_ip(addr_info[4][0], hostname)


class SSRFGuardedResolver(AbstractResolver):
    """aiohttp resolver that only returns public addresses.

    aiohttp dials exactly what the resolver returns, so this checks the real connection target.
    """

    def __init__(self, resolver: AbstractResolver | None = None) -> None:
        self._resolver = resolver or DefaultResolver()

    async def resolve(
        self, host: str, port: int = 0, family: socket.AddressFamily = socket.AF_INET
    ) -> list[Any]:
        results = await self._resolver.resolve(host, port, family=family)
        for result in results:
            _assert_public_ip(result["host"], host)
        return results

    async def close(self) -> None:
        await self._resolver.close()


def build_ssrf_guarded_connector() -> aiohttp.TCPConnector | None:
    """Return a guarded connector, or ``None`` for aiohttp's default when protection is off."""
    if not upstream_protection_enabled():
        return None
    return aiohttp.TCPConnector(resolver=SSRFGuardedResolver())


def _normalize_redirect_host(host: bytes | str | None) -> str:
    if isinstance(host, bytes):
        host = host.decode("ascii", errors="replace")
    return (host or "").rstrip(".").lower()


def _is_redirect_guarded(
    host: bytes | str | None, parse_host: Callable[[str], bytes | str | None]
) -> bool:
    if not (host := _normalize_redirect_host(host)):
        return False
    for api_base in _redirect_guarded_upstreams.get():
        try:
            guarded_host = _normalize_redirect_host(parse_host(api_base))
        except Exception:
            # Fail closed: a value the parser rejects cannot be told apart from ``host``.
            return True
        if guarded_host == host:
            return True
    return False


def _redirect_refused(host: bytes | str | None, status: int) -> GatewaySSRFProtectionError:
    host = _normalize_redirect_host(host)
    return GatewaySSRFProtectionError(
        f"Gateway upstream {host!r} answered with an HTTP {status} redirect, which is not "
        "followed. Set 'api_base' to the URL the upstream redirects to."
    )


def _install_redirect_guard() -> None:
    """Wrap the send methods of the HTTP clients LiteLLM uses, once per process.

    LiteLLM picks the client per provider: httpx directly, httpx inside the OpenAI SDK, or
    aiohttp, and some of its handlers follow ``Location`` headers themselves. The wrappers
    change nothing unless the request goes to a host registered by
    ``refuse_upstream_redirects`` for the current request.
    """
    global _redirect_guard_installed

    import httpx

    with _redirect_guard_lock:
        if _redirect_guard_installed:
            return

        def httpx_host(url: str) -> bytes:
            return httpx.URL(url).raw_host

        def yarl_host(url: str) -> str | None:
            return yarl.URL(url).raw_host

        original_async_send = httpx.AsyncClient.send
        original_send = httpx.Client.send
        original_aiohttp_request = aiohttp.ClientSession._request

        @functools.wraps(original_async_send)
        async def async_send(self, request, **kwargs):
            if not _is_redirect_guarded(request.url.raw_host, httpx_host):
                return await original_async_send(self, request, **kwargs)
            response = await original_async_send(
                self, request, **{**kwargs, "follow_redirects": False}
            )
            if response.has_redirect_location:
                await response.aclose()
                raise _redirect_refused(request.url.raw_host, response.status_code)
            return response

        @functools.wraps(original_send)
        def send(self, request, **kwargs):
            if not _is_redirect_guarded(request.url.raw_host, httpx_host):
                return original_send(self, request, **kwargs)
            response = original_send(self, request, **{**kwargs, "follow_redirects": False})
            if response.has_redirect_location:
                response.close()
                raise _redirect_refused(request.url.raw_host, response.status_code)
            return response

        @functools.wraps(original_aiohttp_request)
        async def aiohttp_request(self, method, str_or_url, *args, **kwargs):
            host = yarl.URL(str_or_url).raw_host
            if not _is_redirect_guarded(host, yarl_host):
                return await original_aiohttp_request(self, method, str_or_url, *args, **kwargs)
            response = await original_aiohttp_request(
                self, method, str_or_url, *args, **{**kwargs, "allow_redirects": False}
            )
            if response.status in _REDIRECT_STATUSES and hdrs.LOCATION in response.headers:
                response.release()
                raise _redirect_refused(host, response.status)
            return response

        httpx.AsyncClient.send = async_send
        httpx.Client.send = send
        aiohttp.ClientSession._request = aiohttp_request
        _redirect_guard_installed = True


def refuse_upstream_redirects(api_base: str) -> None:
    """Refuse redirects answered by ``api_base``'s host for the rest of the current request.

    ``assert_public_upstream_host`` checks ``api_base`` once, before LiteLLM is called, but
    LiteLLM's HTTP clients follow redirects to any address. Like ``_aiohttp_post``, a
    redirect from the upstream is therefore refused, not followed. Requests LiteLLM sends to
    other hosts, such as image URLs it downloads and validates hop by hop, are left alone.
    """
    _install_redirect_guard()
    _redirect_guarded_upstreams.set((*_redirect_guarded_upstreams.get(), api_base))
