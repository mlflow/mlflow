import importlib.metadata
from unittest import mock

import pytest
from packaging.version import Version

from tests.helper_functions import start_mock_openai_server

_OPENAI_MAJOR = Version(importlib.metadata.version("openai")).major
is_v1 = _OPENAI_MAJOR >= 1

if _OPENAI_MAJOR >= 3:
    import httpx2 as httpx
else:
    import httpx


def mock_openai_response(client, **response_kwargs):
    def send(request, **kwargs):
        return httpx.Response(status_code=200, request=request, **response_kwargs)

    return mock.patch.object(client._client, "send", side_effect=send)


@pytest.fixture(scope="module", autouse=True)
def mock_openai():
    with start_mock_openai_server() as base_url:
        yield base_url
