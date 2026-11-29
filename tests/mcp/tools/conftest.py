import pytest

from mlflow.mcp.request_context import StdioToolContext


@pytest.fixture
def ctx():
    return StdioToolContext()
