from unittest import mock

import pytest

from mlflow.gateway.config import EndpointConfig
from mlflow.gateway.providers.openai import OpenAIProvider
from mlflow.gateway.schemas import chat
from mlflow.gateway.uc_function_utils import join_uc_functions


@pytest.mark.asyncio
@pytest.mark.parametrize("uc_function_count", [1, 2])
async def test_chat_with_uc_function_continuation(monkeypatch, uc_function_count):
    monkeypatch.setenv("MLFLOW_ENABLE_UC_FUNCTIONS", "true")
    monkeypatch.setenv("DATABRICKS_WAREHOUSE_ID", "synthetic-warehouse")
    provider = OpenAIProvider(
        EndpointConfig(
            name="chat",
            endpoint_type="llm/v1/chat",
            model={
                "provider": "openai",
                "name": "synthetic-model",
                "config": {
                    "openai_api_base": "http://127.0.0.1:20000/v1",
                    "openai_api_key": "sk-synthetic-test",
                },
            },
        )
    )
    uc_functions = [
        (
            {
                "id": f"call_uc_{index}",
                "name": f"test_catalog.test_schema.test_function_{index}",
                "arguments": "{}",
            },
            {"tool_call_id": f"call_uc_{index}", "content": str(index)},
        )
        for index in range(uc_function_count)
    ]
    user_tool_call = {
        "id": "call_user",
        "type": "function",
        "function": {"name": "test_tool", "arguments": "{}"},
    }
    user_tool_message = {"role": "tool", "tool_call_id": "call_user", "content": "2"}
    payload = chat.RequestPayload(
        messages=[
            {
                "role": "system",
                # Surround the serialized pairs with text so the parser recognizes both boundaries.
                "content": "prefix\n" + join_uc_functions(uc_functions) + "\nsuffix",
            },
            {"role": "assistant", "tool_calls": [user_tool_call]},
            user_tool_message,
        ]
    )
    usage = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
    mock_response = {
        "id": "synthetic-completion",
        "object": "chat.completion",
        "created": 0,
        "model": "synthetic-model",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "done"},
                "finish_reason": "stop",
            }
        ],
        "usage": usage.copy(),
    }

    with (
        mock.patch("mlflow.gateway.providers.openai._get_workspace_client"),
        mock.patch(
            "mlflow.gateway.providers.openai.send_request",
            new_callable=mock.AsyncMock,
            return_value=mock_response,
        ) as send_request,
        pytest.warns(FutureWarning, match="Unity Catalog function integration.*deprecated"),
    ):
        response = await provider.chat(payload)

    send_request.assert_awaited_once()
    messages = send_request.call_args.kwargs["payload"]["messages"]
    assert messages[-(uc_function_count + 2) :] == [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [call for call, _ in uc_functions] + [user_tool_call],
        },
        *[result for _, result in uc_functions],
        user_tool_message,
    ]
    assert response.choices[0].message.content == "done"
    assert response.usage.model_dump() == usage
