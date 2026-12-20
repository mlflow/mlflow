# DO NO IMPORT MLFLOW IN THIS FILE.
# This file is imported by download_cloud_file_chunk.py.
# Importing mlflow is time-consuming and we want to avoid that in artifact download subprocesses.
import os
import random
import socket
from functools import lru_cache

import requests
import urllib3
from packaging.version import Version
from requests.adapters import HTTPAdapter
from requests.exceptions import HTTPError
from urllib3.connection import HTTPConnection
from urllib3.util import Retry

# Response codes that generally indicate transient network failures and merit client retries,
# based on guidance from cloud service providers
# (https://docs.microsoft.com/en-us/azure/architecture/best-practices/retry-service-specific#general-rest-and-retry-guidelines)
_TRANSIENT_FAILURE_RESPONSE_CODES = frozenset([
    408,  # Request Timeout
    429,  # Too Many Requests
    500,  # Internal Server Error
    502,  # Bad Gateway
    503,  # Service Unavailable
    504,  # Gateway Timeout
])


def _build_socket_options() -> list[tuple[int, int, int]]:
    """Returns socket options with TCP keepalive enabled."""
    from mlflow.environment_variables import (
        MLFLOW_HTTP_TCP_KEEPALIVE,
        MLFLOW_HTTP_TCP_KEEPALIVE_COUNT,
        MLFLOW_HTTP_TCP_KEEPALIVE_IDLE,
        MLFLOW_HTTP_TCP_KEEPALIVE_INTERVAL,
    )

    socket_options = list(HTTPConnection.default_socket_options or [])

    if not MLFLOW_HTTP_TCP_KEEPALIVE.get():
        return socket_options

    socket_options.append((socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1))
    # TCP_KEEPIDLE (Linux) vs TCP_KEEPALIVE (macOS/BSD) for idle time before first probe
    idle = MLFLOW_HTTP_TCP_KEEPALIVE_IDLE.get()
    if hasattr(socket, "TCP_KEEPIDLE"):
        socket_options.append((socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, idle))
    elif hasattr(socket, "TCP_KEEPALIVE"):
        socket_options.append((socket.IPPROTO_TCP, socket.TCP_KEEPALIVE, idle))

    interval = MLFLOW_HTTP_TCP_KEEPALIVE_INTERVAL.get()
    if hasattr(socket, "TCP_KEEPINTVL"):
        socket_options.append((socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, interval))

    count = MLFLOW_HTTP_TCP_KEEPALIVE_COUNT.get()
    if hasattr(socket, "TCP_KEEPCNT"):
        socket_options.append((socket.IPPROTO_TCP, socket.TCP_KEEPCNT, count))

    return socket_options


class TCPKeepAliveHTTPAdapter(HTTPAdapter):
    """HTTPAdapter with TCP keepalive enabled to detect stale/dead connections faster."""

    def init_poolmanager(self, connections, maxsize, block=False, **pool_kwargs):
        pool_kwargs.setdefault("socket_options", _build_socket_options())
        super().init_poolmanager(connections, maxsize, block=block, **pool_kwargs)

    def proxy_manager_for(self, proxy, **proxy_kwargs):
        proxy_kwargs.setdefault("socket_options", _build_socket_options())
        return super().proxy_manager_for(proxy, **proxy_kwargs)


class JitteredRetry(Retry):
    """
    urllib3 < 2 doesn't support `backoff_jitter`. This class is a workaround for that.
    """

    def __init__(self, *args, backoff_jitter=0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.backoff_jitter = backoff_jitter

    def get_backoff_time(self):
        """
        Source: https://github.com/urllib3/urllib3/commit/214b184923388328919b0a4b0c15bff603aa51be
        """
        backoff_value = super().get_backoff_time()
        if self.backoff_jitter != 0.0:
            backoff_value += random.random() * self.backoff_jitter
        # The attribute `BACKOFF_MAX` was renamed to `DEFAULT_BACKOFF_MAX` in this commit:
        # https://github.com/urllib3/urllib3/commit/f69b1c89f885a74429cabdee2673e030b35979f0
        # which was part of the major release of 2.0 for urllib3 and the support for both
        # constants was added in 1.26.9:
        # https://github.com/urllib3/urllib3/blob/1.26.9/src/urllib3/util/retry.py
        default_backoff = (
            Retry.BACKOFF_MAX
            if Version(urllib3.__version__) < Version("1.26.9")
            else Retry.DEFAULT_BACKOFF_MAX
        )

        return float(max(0, min(default_backoff, backoff_value)))


def augmented_raise_for_status(response):
    """Wrap the standard `requests.response.raise_for_status()` method and return reason"""
    try:
        response.raise_for_status()
    except HTTPError as e:
        if response.text:
            raise HTTPError(
                f"{e}. Response text: {response.text}", request=e.request, response=e.response
            )
        else:
            raise e


def download_chunk(
    *,
    range_start,
    range_end,
    headers,
    download_path,
    http_uri,
    verify=None,
    allow_ignored_range=False,
):
    """
    Raises ``IOError`` if the response body length does not match the requested range, unless
    ``allow_ignored_range`` is True and the body is longer than requested (e.g., GCS
    decompressive transcoding ignores ``Range`` and returns the whole object).
    """
    combined_headers = {**headers, "Range": f"bytes={range_start}-{range_end}"}

    request_kwargs = {}
    if verify is not None:
        request_kwargs["verify"] = verify

    with cloud_storage_http_request(
        "get",
        http_uri,
        stream=False,
        headers=combined_headers,
        timeout=10,
        **request_kwargs,
    ) as response:
        expected_length = response.headers.get("Content-Length")
        if expected_length is not None:
            actual_length = response.raw.tell()
            expected_length = int(expected_length)
            if actual_length < expected_length:
                raise IOError(
                    "Incomplete read ({} bytes read, {} more expected)".format(
                        actual_length, expected_length - actual_length
                    )
                )
        augmented_raise_for_status(response)
        content = response.content
        requested_length = range_end - range_start + 1
        if len(content) != requested_length and not (
            allow_ignored_range and len(content) > requested_length
        ):
            raise IOError(
                f"Received {len(content)} bytes for range bytes={range_start}-{range_end}, "
                f"expected {requested_length} bytes"
            )
        # File will have been created upstream. Use r+b to ensure chunks
        # don't overwrite the entire file.
        with open(download_path, "r+b") as f:
            f.seek(range_start)
            f.write(content)


class _StatusForcelistOnlyRetry(Retry):
    """
    Retries only the statuses in ``status_forcelist``. ``Retry`` also retries a 413, 429 or 503
    that has a ``Retry-After`` header; a retried status still waits as long as the header asks.
    """

    RETRY_AFTER_STATUS_CODES = frozenset()


class _StatusForcelistOnlyJitteredRetry(JitteredRetry):
    RETRY_AFTER_STATUS_CODES = frozenset()


@lru_cache(maxsize=64)
def _cached_get_request_session(
    max_retries,
    backoff_factor,
    backoff_jitter,
    retry_codes,
    raise_on_status,
    # To create a new Session object for each process, we use the process id as the cache key.
    # This is to avoid sharing the same Session object across processes, which can lead to issues
    # such as https://stackoverflow.com/q/3724900.
    _pid,
    respect_retry_after_header=True,
    retry_read_errors=True,
    retry_on_retry_after=True,
):
    """
    This function should not be called directly. Instead, use `_get_request_session` below.
    """

    retry_kwargs = {
        "total": max_retries,
        "connect": max_retries,
        # `False` raises the original error, such as a read timeout, instead of `MaxRetryError`.
        "read": max_retries if retry_read_errors else False,
        "redirect": max_retries,
        "status": max_retries,
        "status_forcelist": retry_codes,
        "backoff_factor": backoff_factor,
        "backoff_jitter": backoff_jitter,
        "raise_on_status": raise_on_status,
        "respect_retry_after_header": respect_retry_after_header,
    }
    urllib3_version = Version(urllib3.__version__)
    if urllib3_version >= Version("1.26.0"):
        retry_kwargs["allowed_methods"] = None
    else:
        retry_kwargs["method_whitelist"] = None

    if urllib3_version < Version("2.0"):
        retry_cls = JitteredRetry if retry_on_retry_after else _StatusForcelistOnlyJitteredRetry
    else:
        retry_cls = Retry if retry_on_retry_after else _StatusForcelistOnlyRetry
    retry = retry_cls(**retry_kwargs)
    from mlflow.environment_variables import (
        MLFLOW_HTTP_POOL_CONNECTIONS,
        MLFLOW_HTTP_POOL_MAXSIZE,
    )

    adapter = TCPKeepAliveHTTPAdapter(
        pool_connections=MLFLOW_HTTP_POOL_CONNECTIONS.get(),
        pool_maxsize=MLFLOW_HTTP_POOL_MAXSIZE.get(),
        max_retries=retry,
    )
    session = requests.Session()
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def _get_request_session(
    max_retries,
    backoff_factor,
    backoff_jitter,
    retry_codes,
    raise_on_status,
    respect_retry_after_header,
    retry_read_errors=True,
    retry_on_retry_after=True,
):
    """Returns a `Requests.Session` object for making an HTTP request.

    Args:
        max_retries: Maximum total number of retries.
        backoff_factor: A time factor for exponential backoff. e.g. value 5 means the HTTP
            request will be retried with interval 5, 10, 20... seconds. A value of 0 turns off the
            exponential backoff.
        backoff_jitter: A random jitter to add to the backoff interval.
        retry_codes: A list of HTTP response error codes that qualifies for retry.
        raise_on_status: Whether to raise an exception, or return a response, if status falls
            in retry_codes range and retries have been exhausted.
        respect_retry_after_header: Whether to respect Retry-After header on status codes defined
            as Retry.RETRY_AFTER_STATUS_CODES or not.
        retry_read_errors: Whether to retry errors raised once the request may have reached the
            server, such as a read timeout or a reset connection.
        retry_on_retry_after: Whether to retry a 413, 429 or 503 response that has a
            ``Retry-After`` header even when its status isn't in ``retry_codes``. Only applies when
            ``respect_retry_after_header`` is true.

    Returns:
        requests.Session object.

    """
    return _cached_get_request_session(
        max_retries,
        backoff_factor,
        backoff_jitter,
        retry_codes,
        raise_on_status,
        _pid=os.getpid(),
        respect_retry_after_header=respect_retry_after_header,
        retry_read_errors=retry_read_errors,
        retry_on_retry_after=retry_on_retry_after,
    )


def _get_http_response_with_retries(
    method,
    url,
    max_retries,
    backoff_factor,
    backoff_jitter,
    retry_codes,
    raise_on_status=True,
    allow_redirects=None,
    respect_retry_after_header=True,
    retry_read_errors=True,
    retry_on_retry_after=True,
    **kwargs,
):
    """Performs an HTTP request using Python's `requests` module with an automatic retry policy.

    Args:
        method: A string indicating the method to use, e.g. "GET", "POST", "PUT".
        url: The target URL address for the HTTP request.
        max_retries: Maximum total number of retries.
        backoff_factor: A time factor for exponential backoff. e.g. value 5 means the HTTP
            request will be retried with interval 5, 10, 20... seconds. A value of 0 turns off the
            exponential backoff.
        backoff_jitter: A random jitter to add to the backoff interval.
        retry_codes: A list of HTTP response error codes that qualifies for retry.
        raise_on_status: Whether to raise an exception, or return a response, if status falls
            in retry_codes range and retries have been exhausted.
        retry_read_errors: Whether to retry errors raised once the request may have reached the
            server, such as a read timeout or a reset connection.
        retry_on_retry_after: Whether to retry a 413, 429 or 503 response that has a
            ``Retry-After`` header even when its status isn't in ``retry_codes``. Only applies when
            ``respect_retry_after_header`` is true.
        kwargs: Additional keyword arguments to pass to `requests.Session.request()`

    Returns:
        requests.Response object.
    """
    session = _get_request_session(
        max_retries,
        backoff_factor,
        backoff_jitter,
        retry_codes,
        raise_on_status,
        respect_retry_after_header,
        retry_read_errors,
        retry_on_retry_after,
    )

    # the environment variable is hardcoded here to avoid importing mlflow.
    # however, documentation is available in environment_variables.py
    env_value = os.environ.get("MLFLOW_ALLOW_HTTP_REDIRECTS", "true").lower() in ["true", "1"]
    allow_redirects = env_value if allow_redirects is None else allow_redirects

    return session.request(method, url, allow_redirects=allow_redirects, **kwargs)


def cloud_storage_http_request(
    method,
    url,
    max_retries=5,
    backoff_factor=2,
    backoff_jitter=1.0,
    retry_codes=_TRANSIENT_FAILURE_RESPONSE_CODES,
    timeout=None,
    **kwargs,
):
    """Performs an HTTP PUT/GET/PATCH request using Python's `requests` module with automatic retry.

    Args:
        method: string of 'PUT' or 'GET' or 'PATCH', specify to do http PUT or GET or PATCH.
        url: the target URL address for the HTTP request.
        max_retries: maximum number of retries before throwing an exception.
        backoff_factor: a time factor for exponential backoff. e.g. value 5 means the HTTP
            request will be retried with interval 5, 10, 20... seconds. A value of 0 turns off the
            exponential backoff.
        backoff_jitter: A random jitter to add to the backoff interval.
        retry_codes: a list of HTTP response error codes that qualifies for retry.
        timeout: wait for timeout seconds for response from remote server for connect and
            read request. Default to None owing to long duration operation in read / write.
        kwargs: Additional keyword arguments to pass to `requests.Session.request()`.

    Returns:
        requests.Response object.
    """
    if method.lower() not in ("put", "get", "patch", "delete"):
        raise ValueError("Illegal http method: " + method)
    return _get_http_response_with_retries(
        method,
        url,
        max_retries,
        backoff_factor,
        backoff_jitter,
        retry_codes,
        timeout=timeout,
        **kwargs,
    )
