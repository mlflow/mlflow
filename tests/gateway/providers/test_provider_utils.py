import contextlib
import re
from unittest import mock
from urllib.parse import unquote, urlsplit

import aiohttp
import pytest
from fastapi import HTTPException

from mlflow.gateway.providers import utils as provider_utils
from mlflow.gateway.providers.utils import (
    SUPPORTED_ACCEPT_ENCODING,
    _aiohttp_post,
    proxy_root_url,
    rename_payload_keys,
    send_proxy_request,
    send_request,
    send_stream_request,
)

from tests.gateway.tools import (
    MockAsyncResponse,
    is_under,
    mock_http_client,
    requested_proxy_paths,
)


def test_rename_payload_keys():
    payload = {"old_key1": "value1", "old_key2": "value2", "old_key3": None, "old_key4": []}
    mapping = {"old_key1": "new_key1", "old_key2": "new_key2"}
    expected = {"new_key1": "value1", "new_key2": "value2", "old_key3": None, "old_key4": []}
    assert rename_payload_keys(payload, mapping) == expected


@pytest.mark.parametrize(
    ("payload", "mapping", "expected"),
    [
        (
            {"old_key1": "value1", "old_key2": None, "old_key3": "value3"},
            {"old_key1": "new_key1", "old_key3": "new_key3"},
            {"new_key1": "value1", "old_key2": None, "new_key3": "value3"},
        ),
        (
            {"old_key1": None, "old_key2": "value2", "old_key3": []},
            {"old_key1": "new_key1", "old_key3": "new_key3"},
            {"new_key1": None, "old_key2": "value2", "new_key3": []},
        ),
        (
            {"old_key1": "value1", "old_key2": "value2"},
            {"old_key1": "new_key1", "old_key3": "new_key3"},
            {"new_key1": "value1", "old_key2": "value2"},
        ),
    ],
)
def test_rename_payload_keys_parameterized(payload, mapping, expected):
    assert rename_payload_keys(payload, mapping) == expected


@pytest.mark.asyncio
async def test_aiohttp_post_includes_supported_accept_encoding():
    mock_client = mock_http_client(MockAsyncResponse({}))
    with mock.patch("aiohttp.ClientSession", return_value=mock_client) as mock_session_cls:
        async with _aiohttp_post(
            headers={"Authorization": "Bearer key"},
            base_url="https://api.example.com",
            path="/v1/chat",
            payload={"model": "x"},
        ):
            pass
        mock_session_cls.assert_called_once()
        call_headers = mock_session_cls.call_args.kwargs["headers"]
        assert call_headers.get("Accept-Encoding") == SUPPORTED_ACCEPT_ENCODING


@pytest.mark.asyncio
async def test_aiohttp_post_strips_client_content_encoding():
    # The client's Content-Encoding describes the body it sent, which is decompressed before
    # reaching here, so forwarding it would label the re-serialized JSON as still encoded.
    mock_client = mock_http_client(MockAsyncResponse({}))
    with mock.patch("aiohttp.ClientSession", return_value=mock_client) as mock_session_cls:
        async with _aiohttp_post(
            headers={"Authorization": "Bearer key", "content-encoding": "zstd"},
            base_url="https://api.example.com",
            path="/v1/chat",
            payload={"model": "x"},
        ):
            pass
        call_headers = mock_session_cls.call_args.kwargs["headers"]
        assert not any(k.lower() == "content-encoding" for k in call_headers)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "header_name",
    [
        "cookie",
        "Cookie",
        "x-mlflow-assistant-delegation",
        "X-MLflow-Assistant-Delegation",
        "x-mlflow-authorization",
    ],
)
async def test_aiohttp_post_strips_caller_mlflow_credentials(header_name):
    mock_client = mock_http_client(MockAsyncResponse({}))
    with mock.patch("aiohttp.ClientSession", return_value=mock_client) as mock_session_cls:
        async with _aiohttp_post(
            headers={"Authorization": "Bearer key", "x-custom": "kept", header_name: "secret"},
            base_url="https://api.example.com",
            path="/v1/chat",
            payload={"model": "x"},
        ):
            pass
        call_headers = mock_session_cls.call_args.kwargs["headers"]
        assert header_name.lower() not in {k.lower() for k in call_headers}
        assert call_headers["Authorization"] == "Bearer key"
        assert call_headers["x-custom"] == "kept"


@pytest.mark.asyncio
async def test_aiohttp_post_uses_timeout_from_env_var(monkeypatch):
    monkeypatch.setenv("MLFLOW_GATEWAY_ROUTE_TIMEOUT_SECONDS", "2")

    mock_client = mock_http_client(MockAsyncResponse({}))
    with mock.patch("aiohttp.ClientSession", return_value=mock_client):
        async with _aiohttp_post(
            headers={"Authorization": "Bearer key"},
            base_url="https://api.example.com",
            path="/v1/chat",
            payload={"model": "x"},
        ):
            pass

    mock_client.post.assert_called_once()
    assert mock_client.post.call_args.kwargs["timeout"].total == 2


@pytest.mark.asyncio
async def test_aiohttp_post_never_follows_redirects():
    # A redirect from the upstream could otherwise steer the request to an internal host
    # that the SSRF guard never saw.
    mock_client = mock_http_client(MockAsyncResponse({}))
    with mock.patch("aiohttp.ClientSession", return_value=mock_client):
        async with _aiohttp_post(
            headers={"Authorization": "Bearer key"},
            base_url="https://api.example.com",
            path="/v1/chat",
            payload={"model": "x"},
        ):
            pass

    assert mock_client.post.call_args.kwargs["allow_redirects"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("server_hostname", ["mlflow.example.com", None])
async def test_aiohttp_post_passes_server_hostname_only_when_set(server_hostname):
    mock_client = mock_http_client(MockAsyncResponse({}))
    with mock.patch("aiohttp.ClientSession", return_value=mock_client):
        async with _aiohttp_post(
            headers={},
            base_url="https://127.0.0.1:5000",
            path="/gateway/ep/mlflow/invocations",
            payload={},
            ssrf_protect=False,
            server_hostname=server_hostname,
        ):
            pass

    kwargs = mock_client.post.call_args.kwargs
    if server_hostname is None:
        assert "server_hostname" not in kwargs
    else:
        assert kwargs["server_hostname"] == server_hostname


@pytest.mark.asyncio
async def test_aiohttp_post_rejects_server_hostname_with_ssrf_protection():
    with mock.patch("aiohttp.ClientSession") as mock_session_cls:
        with pytest.raises(ValueError, match="ssrf_protect is False"):
            async with _aiohttp_post(
                headers={},
                base_url="https://api.example.com",
                path="/v1/chat",
                payload={},
                ssrf_protect=True,
                server_hostname="mlflow.example.com",
            ):
                pass

    mock_session_cls.assert_not_called()


@pytest.mark.asyncio
async def test_aiohttp_post_sets_read_bufsize_for_large_sse_lines():
    mock_client = mock_http_client(MockAsyncResponse({}))
    with mock.patch("aiohttp.ClientSession", return_value=mock_client) as mock_session_cls:
        async with _aiohttp_post(
            headers={"Authorization": "Bearer key"},
            base_url="https://api.example.com",
            path="/v1/chat",
            payload={"model": "x"},
        ):
            pass

    assert mock_session_cls.call_args.kwargs["read_bufsize"] == 2**20


@pytest.mark.parametrize(
    ("base_url", "expected"),
    [
        ("https://api.anthropic.com/v1", "https://api.anthropic.com"),
        ("https://api.openai.com/v1", "https://api.openai.com"),
        ("https://api.groq.com/openai/v1", "https://api.groq.com/openai"),
        ("https://api.example.com/v1/", "https://api.example.com"),
    ],
)
def test_proxy_root_url(base_url, expected):
    assert proxy_root_url(base_url) == expected


# Body that cannot be read at all, as opposed to one that is read as None or "".
_UNREADABLE = object()


class _FailingResponse:
    """Response double for an upstream error, with the body shapes set per test.

    ``json``/``text`` raise for ``_UNREADABLE``, standing in for a response that is not
    JSON, or whose body cannot be read at all. aiohttp's own ``json()`` returns None for
    an empty body and its ``text()`` returns "", which tests pass explicitly.
    """

    def __init__(
        self,
        json_body=_UNREADABLE,
        text_body=_UNREADABLE,
        status=400,
        message="Bad Request",
        headers=None,
    ):
        self.status = status
        self.headers = {"Content-Type": "application/json"} if headers is None else headers
        self.message = message
        self.reason = message
        self._json_body = json_body
        self._text_body = text_body

    def raise_for_status(self):
        raise aiohttp.ClientResponseError(None, None, status=self.status, message=self.message)

    async def json(self):
        if self._json_body is _UNREADABLE:
            raise ValueError("body is not JSON")
        return self._json_body

    async def text(self, errors="strict"):
        if self._text_body is _UNREADABLE:
            raise ValueError("body could not be read")
        return self._text_body


@contextlib.asynccontextmanager
async def _upstream(response):
    yield response


@pytest.mark.parametrize("status_code", [400, 429, 503])
@pytest.mark.parametrize(
    ("error_body", "expected_detail"),
    [
        ({"error": {"message": "quota exhausted"}}, "quota exhausted"),
        # MosaicML's status translation reads the unwrapped error dictionary.
        ({"message": "quota exhausted"}, {"message": "quota exhausted"}),
        ({"error": None, "message": "quota exhausted"}, "quota exhausted"),
        ({"error": "quota exhausted"}, "{'error': 'quota exhausted'}"),
        ({"error": None}, "{'error': None}"),
        ("quota exhausted", "quota exhausted"),
        (None, "Bad Request"),
        ({}, {}),
    ],
)
@pytest.mark.asyncio
async def test_send_request_preserves_upstream_error_status(
    status_code, error_body, expected_detail
):
    response = _FailingResponse(json_body=error_body, status=status_code)
    with (
        mock.patch(
            "mlflow.gateway.providers.utils._aiohttp_post",
            side_effect=lambda *args, **kwargs: _upstream(response),
        ),
        pytest.raises(HTTPException, match=re.escape(str(expected_detail))) as exc_info,
    ):
        await send_request({}, "https://api.example.com", "chat", {})

    assert exc_info.value.status_code == status_code
    assert exc_info.value.detail == expected_detail


@pytest.mark.parametrize(
    ("headers", "text_body", "expected_detail"),
    [
        ({}, "", {"message": "Bad Request"}),
        (
            {"Content-Type": "text/html; charset=utf-8"},
            "<html>Service Unavailable</html>",
            {"message": "<html>Service Unavailable</html>"},
        ),
        (
            {"Content-Type": "application/problem+json"},
            '{"title": "Too Many Requests"}',
            {"message": '{"title": "Too Many Requests"}'},
        ),
    ],
)
@pytest.mark.parametrize("status_code", [401, 429, 503])
@pytest.mark.asyncio
async def test_send_request_preserves_upstream_error_status_for_unsupported_content_type(
    status_code, headers, text_body, expected_detail
):
    response = _FailingResponse(text_body=text_body, status=status_code, headers=headers)
    with (
        mock.patch(
            "mlflow.gateway.providers.utils._aiohttp_post",
            side_effect=lambda *args, **kwargs: _upstream(response),
        ) as mock_post,
        pytest.raises(HTTPException, match=re.escape(str(expected_detail))) as exc_info,
    ):
        await send_request({}, "https://api.example.com", "chat", {})

    assert exc_info.value.status_code == status_code
    assert exc_info.value.detail == expected_detail
    mock_post.assert_called_once()


@pytest.mark.parametrize(
    ("text_body", "expected_detail"),
    [
        (
            "<html>Service Unavailable</html>",
            {"message": "<html>Service Unavailable</html>"},
        ),
        (
            '{"error": {"message": "Rate limit exce',
            {"message": '{"error": {"message": "Rate limit exce'},
        ),
        ("", {"message": "Bad Request"}),
    ],
)
@pytest.mark.parametrize("status_code", [429, 503])
@pytest.mark.asyncio
async def test_send_request_preserves_upstream_error_status_for_unparsable_json(
    status_code, text_body, expected_detail
):
    response = _FailingResponse(text_body=text_body, status=status_code)
    with (
        mock.patch(
            "mlflow.gateway.providers.utils._aiohttp_post",
            side_effect=lambda *args, **kwargs: _upstream(response),
        ) as mock_post,
        pytest.raises(HTTPException, match=re.escape(str(expected_detail))) as exc_info,
    ):
        await send_request({}, "https://api.example.com", "chat", {})

    assert exc_info.value.status_code == status_code
    assert exc_info.value.detail == expected_detail
    mock_post.assert_called_once()


@pytest.mark.asyncio
async def test_send_request_rejects_unsupported_content_type_on_success():
    response = MockAsyncResponse({"headers": {"Content-Type": "text/html"}})
    with (
        mock.patch(
            "mlflow.gateway.providers.utils._aiohttp_post",
            side_effect=lambda *args, **kwargs: _upstream(response),
        ) as mock_post,
        pytest.raises(HTTPException, match="Received content type: text/html") as exc_info,
    ):
        await send_request({}, "https://api.example.com", "chat", {})

    assert exc_info.value.status_code == 502
    mock_post.assert_called_once()


@pytest.mark.parametrize(
    ("error_body", "expected_detail"),
    [
        # OpenAI-compatible providers nest the message under "error".
        ({"error": {"message": "max_tokens is too large"}}, "max_tokens is too large"),
        # Amazon Bedrock returns a top-level "message".
        (
            {"message": "thinking.type.enabled is not supported"},
            "thinking.type.enabled is not supported",
        ),
        # Neither shape: the body is still more useful than the reason phrase.
        ({"reason": "quota exhausted"}, "{'reason': 'quota exhausted'}"),
        ({"error": {"message": ""}}, "{'error': {'message': ''}}"),
    ],
)
@pytest.mark.asyncio
async def test_send_stream_request_preserves_upstream_error_message(error_body, expected_detail):
    response = _FailingResponse(json_body=error_body)
    with (
        mock.patch(
            "mlflow.gateway.providers.utils._aiohttp_post",
            side_effect=lambda *args, **kwargs: _upstream(response),
        ) as mock_post,
        pytest.raises(HTTPException, match=re.escape(expected_detail)) as exc_info,
    ):
        [chunk async for chunk in send_stream_request({}, "https://api.example.com", "chat", {})]

    assert exc_info.value.status_code == 400
    assert exc_info.value.detail == expected_detail
    mock_post.assert_called_once()


@pytest.mark.asyncio
async def test_send_stream_request_falls_back_to_response_text():
    response = _FailingResponse(text_body="<html>Bad Gateway</html>", status=502)
    with (
        mock.patch(
            "mlflow.gateway.providers.utils._aiohttp_post",
            side_effect=lambda *args, **kwargs: _upstream(response),
        ) as mock_post,
        pytest.raises(HTTPException, match="Bad Gateway") as exc_info,
    ):
        [chunk async for chunk in send_stream_request({}, "https://api.example.com", "chat", {})]

    assert exc_info.value.status_code == 502
    assert exc_info.value.detail == "<html>Bad Gateway</html>"
    mock_post.assert_called_once()


@pytest.mark.parametrize(
    ("json_body", "text_body"),
    [
        # aiohttp reads an empty JSON body as None and an empty text body as "".
        (None, _UNREADABLE),
        ({}, _UNREADABLE),
        (_UNREADABLE, ""),
        (_UNREADABLE, _UNREADABLE),
    ],
)
@pytest.mark.asyncio
async def test_send_stream_request_falls_back_to_reason_phrase(json_body, text_body):
    response = _FailingResponse(json_body=json_body, text_body=text_body)
    with (
        mock.patch(
            "mlflow.gateway.providers.utils._aiohttp_post",
            side_effect=lambda *args, **kwargs: _upstream(response),
        ) as mock_post,
        pytest.raises(HTTPException, match="Bad Request") as exc_info,
    ):
        [chunk async for chunk in send_stream_request({}, "https://api.example.com", "chat", {})]

    assert exc_info.value.detail == "Bad Request"
    mock_post.assert_called_once()


@pytest.mark.asyncio
async def test_send_proxy_request_preserves_upstream_error_message():
    response = _FailingResponse(json_body={"message": "model is not enabled in this region"})
    with (
        mock.patch(
            "mlflow.gateway.providers.utils._aiohttp_post",
            side_effect=lambda *args, **kwargs: _upstream(response),
        ) as mock_post,
        pytest.raises(HTTPException, match="model is not enabled in this region") as exc_info,
    ):
        await send_proxy_request({}, "https://api.example.com", "v1/messages", {}).__anext__()

    assert exc_info.value.status_code == 400
    assert exc_info.value.detail == "model is not enabled in this region"
    mock_post.assert_called_once()


@pytest.mark.parametrize(
    "path",
    [
        "../v1/chat/completions",
        "v1/../../other/v1/chat/completions",
        "%2e%2e/v1/chat/completions",
        "v1/.%2E/x",
        "./v1/chat/completions",
        "v1/chat/..?alt=sse",
        "..#x",
        ".\t./x",
        "..\r\n/x",
        ".\n.#x",
        "v1/.%09./x",
        "v1/..%0A/x",
        "v1/%0D../x",
        "v1/..%2F..%2Fother",
        "v1/%2e%2e%2fother",
    ],
)
@pytest.mark.asyncio
async def test_send_proxy_request_rejects_dot_segments(path):
    with (
        mock.patch("mlflow.gateway.providers.utils._aiohttp_post") as mock_post,
        pytest.raises(HTTPException, match="segments are not allowed") as exc_info,
    ):
        await send_proxy_request({}, "https://api.example.com/tenant/v1", path, {}).__anext__()

    assert exc_info.value.status_code == 400
    mock_post.assert_not_called()


@pytest.mark.parametrize(
    "path",
    [
        "v1/chat/completions",
        "v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse",
        "v1/files?after=../x",
        "v1/..foo/.bar",
    ],
)
@pytest.mark.asyncio
async def test_send_proxy_request_allows_paths_without_dot_segments(path):
    response = _FailingResponse(json_body={"message": "upstream reached"})
    with (
        mock.patch(
            "mlflow.gateway.providers.utils._aiohttp_post",
            side_effect=lambda *args, **kwargs: _upstream(response),
        ) as mock_post,
        pytest.raises(HTTPException, match="upstream reached"),
    ):
        await send_proxy_request({}, "https://api.example.com", path, {}).__anext__()

    mock_post.assert_called_once()
    assert mock_post.call_args.args[2] == path


@pytest.mark.parametrize(
    "base_url",
    [
        "https://api.example.com/openai/deployments/../../api/2.0",
        "https://api.example.com/openai/deployments/%2e%2e/%2e%2e/api/2.0?api-version=1",
        "https://api.example.com/projects/./x",
    ],
)
@pytest.mark.parametrize("send", [send_request, send_stream_request])
@pytest.mark.asyncio
async def test_send_request_rejects_dot_segments_in_base_url(send, base_url):
    mock_client = mock_http_client(MockAsyncResponse({}))

    async def call():
        result = send({}, base_url, "chat/completions", {})
        if send is send_stream_request:
            await result.__anext__()
        else:
            await result

    with (
        mock.patch("aiohttp.ClientSession", return_value=mock_client),
        pytest.raises(HTTPException, match="segments are not allowed") as exc_info,
    ):
        await call()

    assert exc_info.value.status_code == 400
    assert urlsplit(base_url).path not in exc_info.value.detail
    mock_client.post.assert_not_called()


@pytest.mark.parametrize(
    "path",
    [
        "../../api/2.0/token/create",
        "models/%2e%2e/%2e%2e/api/2.0/token/create?x=:generateContent",
        "models/.%2E/x:streamGenerateContent",
        "models/.\t./x",
        "models/.%09./x",
    ],
)
@pytest.mark.parametrize("send", [send_request, send_stream_request])
@pytest.mark.asyncio
async def test_send_request_rejects_dot_segments(send, path):
    mock_client = mock_http_client(MockAsyncResponse({}))

    async def call():
        result = send({}, "https://api.example.com/serving-endpoints", path, {})
        if send is send_stream_request:
            await result.__anext__()
        else:
            await result

    with (
        mock.patch("aiohttp.ClientSession", return_value=mock_client),
        pytest.raises(HTTPException, match="segments are not allowed") as exc_info,
    ):
        await call()

    assert exc_info.value.status_code == 400
    mock_client.post.assert_not_called()


async def _send_proxy_request(path):
    gen = send_proxy_request({}, "https://api.example.com/tenant/v1", path, {})
    try:
        await gen.__anext__()
    finally:
        await gen.aclose()


@pytest.mark.asyncio
async def test_send_proxy_request_keeps_every_request_under_the_base_url():
    requested = await requested_proxy_paths(_send_proxy_request)

    assert ("a/a", "/tenant/v1/a/a") in requested
    assert [(path, url) for path, url in requested if not is_under(url, "/tenant/v1")] == []


def _without_control_char_removal(path):
    path_only = re.split(r"[?#]", path, maxsplit=1)[0]
    return any(segment in (".", "..") for segment in unquote(path_only).split("/"))


def _without_fragment_split(path):
    path = re.sub(r"[\t\r\n]", "", path).split("?", 1)[0]
    return any(segment in (".", "..") for segment in unquote(path).split("/"))


def _without_decoding(path):
    path = re.split(r"[?#]", re.sub(r"[\t\r\n]", "", path), maxsplit=1)[0]
    return any(segment in (".", "..") for segment in path.split("/"))


@pytest.mark.parametrize(
    "weakened_check",
    [_without_control_char_removal, _without_fragment_split, _without_decoding],
)
@pytest.mark.asyncio
async def test_proxy_path_enumeration_catches_weakened_dot_segment_checks(weakened_check):
    # Each weakened check drops one step of the fix in https://github.com/mlflow/mlflow/pull/28447.
    with mock.patch.object(
        provider_utils, "_has_dot_segment", side_effect=weakened_check
    ) as mock_check:
        requested = await requested_proxy_paths(_send_proxy_request)

    mock_check.assert_called()
    assert any(not is_under(url, "/tenant/v1") for _, url in requested)
