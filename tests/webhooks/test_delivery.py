import json
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from flask import Flask, g
from urllib3.util.retry import Retry

from mlflow.entities.webhook import Webhook, WebhookAction, WebhookEntity, WebhookEvent
from mlflow.environment_variables import (
    _MLFLOW_WEBHOOK_ALLOW_PRIVATE_IPS,
    MLFLOW_ENABLE_WORKSPACES,
    MLFLOW_WEBHOOK_CACHE_TTL,
    MLFLOW_WEBHOOK_INCLUDE_USER,
)
from mlflow.store.model_registry.file_store import FileStore
from mlflow.store.model_registry.sqlalchemy_store import SqlAlchemyStore
from mlflow.store.model_registry.sqlalchemy_workspace_store import WorkspaceAwareSqlAlchemyStore
from mlflow.utils.workspace_context import WorkspaceContext
from mlflow.webhooks.delivery import (
    _create_webhook_session,
    _send_webhook_request,
    deliver_webhook,
)
from mlflow.webhooks.delivery import test_webhook as send_test_webhook


@pytest.fixture
def file_store(tmp_path: Path) -> FileStore:
    pytest.skip("FileStore is no longer supported.")
    return FileStore(str(tmp_path))


@pytest.fixture
def sql_store(tmp_path: Path) -> SqlAlchemyStore:
    db_file = tmp_path / "test.db"
    db_uri = f"sqlite:///{db_file}"
    return SqlAlchemyStore(db_uri)


@pytest.fixture
def workspace_store(db_uri: str) -> Iterator[WorkspaceAwareSqlAlchemyStore]:
    store = WorkspaceAwareSqlAlchemyStore(db_uri)
    yield store
    store.engine.dispose()


@pytest.fixture
def webhook_event() -> WebhookEvent:
    return WebhookEvent(WebhookEntity.REGISTERED_MODEL, WebhookAction.CREATED)


@pytest.fixture
def webhook_payload() -> dict[str, str]:
    return {"name": "test_model", "description": "Test model"}


@pytest.fixture
def webhook(webhook_event: WebhookEvent) -> Webhook:
    return Webhook(
        webhook_id="wh-1",
        name="test",
        url="https://example.com/hook",
        events=[webhook_event],
        creation_timestamp=0,
        last_updated_timestamp=0,
        workspace="team-a",
    )


def test_deliver_webhook_exits_early_for_file_store(
    file_store: FileStore, webhook_event: WebhookEvent, webhook_payload: dict[str, str]
) -> None:
    pytest.skip("FileStore is no longer supported.")
    with patch("mlflow.webhooks.delivery._deliver_webhook_impl") as mock_impl:
        deliver_webhook(
            event=webhook_event,
            payload=webhook_payload,
            store=file_store,
        )

        # _deliver_webhook_impl should not be called for FileStore
        mock_impl.assert_not_called()


def test_deliver_webhook_calls_impl_for_sql_store(
    sql_store: SqlAlchemyStore, webhook_event: WebhookEvent, webhook_payload: dict[str, str]
) -> None:
    with patch("mlflow.webhooks.delivery._deliver_webhook_impl") as mock_impl:
        deliver_webhook(
            event=webhook_event,
            payload=webhook_payload,
            store=sql_store,
        )

        # _deliver_webhook_impl should be called for SqlAlchemyStore
        mock_impl.assert_called_once_with(
            event=webhook_event,
            payload=webhook_payload,
            store=sql_store,
        )


def test_deliver_webhook_handles_exception_for_sql_store(
    sql_store: SqlAlchemyStore, webhook_event: WebhookEvent, webhook_payload: dict[str, str]
) -> None:
    with (
        patch("mlflow.webhooks.delivery._deliver_webhook_impl", side_effect=Exception("Test")),
        patch("mlflow.webhooks.delivery._logger") as mock_logger,
    ):
        # This should not raise an exception
        deliver_webhook(
            event=webhook_event,
            payload=webhook_payload,
            store=sql_store,
        )

        # Verify that the error was logged
        mock_logger.error.assert_called_once()
        assert "Failed to deliver webhook for event" in str(mock_logger.error.call_args)


def test_deliver_webhook_no_exception_for_file_store(
    file_store: FileStore, webhook_event: WebhookEvent, webhook_payload: dict[str, str]
) -> None:
    pytest.skip("FileStore is no longer supported.")
    with (
        patch(
            "mlflow.webhooks.delivery._deliver_webhook_impl", side_effect=Exception("Test")
        ) as mock_impl,
        patch("mlflow.webhooks.delivery._logger") as mock_logger,
    ):
        # This should not raise an exception and should return early
        deliver_webhook(
            event=webhook_event,
            payload=webhook_payload,
            store=file_store,
        )

        # _deliver_webhook_impl should not be called, so no error should be logged
        mock_impl.assert_not_called()
        mock_logger.error.assert_not_called()


@pytest.mark.parametrize(
    ("urllib3_version", "expected_kwargs"),
    [
        ("1.26.18", {}),
        ("2.0.0", {"backoff_max": 60.0, "backoff_jitter": 1.0}),
    ],
)
def test_create_webhook_session_retry_kwargs_depend_on_urllib3_version(
    urllib3_version: str, expected_kwargs: dict[str, float]
):
    with (
        patch("mlflow.webhooks.delivery.urllib3.__version__", urllib3_version),
        patch("mlflow.webhooks.delivery.Retry", return_value=Retry(total=0)) as mock_retry,
    ):
        _create_webhook_session()

    mock_retry.assert_called_once()
    kwargs = mock_retry.call_args.kwargs
    assert {k: kwargs[k] for k in ("backoff_max", "backoff_jitter") if k in kwargs} == (
        expected_kwargs
    )


def test_deliver_webhook_does_not_create_session_without_webhooks(
    sql_store: SqlAlchemyStore, webhook_event: WebhookEvent, webhook_payload: dict[str, str]
):
    with patch("mlflow.webhooks.delivery._get_or_create_webhook_session") as mock_get_session:
        deliver_webhook(event=webhook_event, payload=webhook_payload, store=sql_store)

    mock_get_session.assert_not_called()


def test_test_webhook_rejects_private_ip():
    event = WebhookEvent(WebhookEntity.MODEL_VERSION, WebhookAction.CREATED)
    webhook = Webhook(
        webhook_id="wh-1",
        name="test",
        url="https://localhost/hook",
        events=[event],
        creation_timestamp=0,
        last_updated_timestamp=0,
    )

    result = send_test_webhook(webhook)

    assert result.success is False
    assert "must not resolve to a non-public" in result.error_message


def test_send_webhook_request_includes_workspace_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
    webhook: Webhook,
    webhook_event: WebhookEvent,
    webhook_payload: dict[str, str],
) -> None:
    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "true")
    session = Mock()
    session.post.return_value = Mock(status_code=200, text="ok")

    with patch("mlflow.webhooks.delivery._validate_webhook_url"):
        _send_webhook_request(webhook, webhook_payload, webhook_event, session)

    actual_payload = json.loads(session.post.call_args.kwargs["data"].decode("utf-8"))
    assert actual_payload["entity"] == webhook_event.entity.value
    assert actual_payload["action"] == webhook_event.action.value
    assert actual_payload["workspace"] == webhook.workspace
    assert actual_payload["data"] == webhook_payload
    assert "timestamp" in actual_payload


def test_send_webhook_request_omits_workspace_when_disabled(
    monkeypatch: pytest.MonkeyPatch,
    webhook: Webhook,
    webhook_event: WebhookEvent,
    webhook_payload: dict[str, str],
) -> None:
    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "false")
    session = Mock()
    session.post.return_value = Mock(status_code=200, text="ok")

    with patch("mlflow.webhooks.delivery._validate_webhook_url"):
        _send_webhook_request(webhook, webhook_payload, webhook_event, session)

    actual_payload = json.loads(session.post.call_args.kwargs["data"].decode("utf-8"))
    assert "workspace" not in actual_payload


def test_deliver_webhook_cache_is_workspace_scoped(
    workspace_store: WorkspaceAwareSqlAlchemyStore,
    monkeypatch: pytest.MonkeyPatch,
    webhook_event: WebhookEvent,
    webhook_payload: dict[str, str],
):
    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "true")
    monkeypatch.setenv(MLFLOW_WEBHOOK_CACHE_TTL.name, "60")
    # Skip DNS resolution of the webhook hostnames
    monkeypatch.setenv(_MLFLOW_WEBHOOK_ALLOW_PRIVATE_IPS.name, "true")
    monkeypatch.setattr("mlflow.webhooks.delivery._webhook_cache", None)
    for workspace in ("team-a", "team-b"):
        with WorkspaceContext(workspace):
            workspace_store.create_webhook(
                name=f"{workspace}-hook",
                url=f"https://{workspace}.example.com/hook",
                events=[webhook_event],
            )

    with (
        patch("mlflow.webhooks.delivery._webhook_delivery_executor") as mock_executor,
        patch.object(
            workspace_store, "list_webhooks_by_event", wraps=workspace_store.list_webhooks_by_event
        ) as mock_list_webhooks,
    ):
        for workspace in ("team-a", "team-b", "team-a"):
            with WorkspaceContext(workspace):
                deliver_webhook(event=webhook_event, payload=webhook_payload, store=workspace_store)

    # The second team-a delivery is served from the cache
    assert mock_list_webhooks.call_count == 2
    delivered = [c.args[1] for c in mock_executor.submit.call_args_list]
    assert [(w.workspace, w.url) for w in delivered] == [
        ("team-a", "https://team-a.example.com/hook"),
        ("team-b", "https://team-b.example.com/hook"),
        ("team-a", "https://team-a.example.com/hook"),
    ]


@pytest.mark.parametrize("user", ["alice", None])
def test_send_webhook_request_user_field(
    webhook: Webhook,
    webhook_event: WebhookEvent,
    webhook_payload: dict[str, str],
    user: str | None,
) -> None:
    session = Mock()
    session.post.return_value = Mock(status_code=200, text="ok")

    with patch("mlflow.webhooks.delivery._validate_webhook_url"):
        _send_webhook_request(webhook, webhook_payload, webhook_event, session, user=user)

    actual_payload = json.loads(session.post.call_args.kwargs["data"].decode("utf-8"))
    if user is not None:
        assert actual_payload["user"] == user
    else:
        assert "user" not in actual_payload


def test_deliver_webhook_omits_user_by_default(
    sql_store: SqlAlchemyStore,
    monkeypatch: pytest.MonkeyPatch,
    webhook_event: WebhookEvent,
    webhook_payload: dict[str, str],
) -> None:
    monkeypatch.delenv(MLFLOW_WEBHOOK_INCLUDE_USER.name, raising=False)
    monkeypatch.setenv(_MLFLOW_WEBHOOK_ALLOW_PRIVATE_IPS.name, "true")
    monkeypatch.setattr("mlflow.webhooks.delivery._webhook_cache", None)
    sql_store.create_webhook(
        name="user-hook", url="https://example.com/hook", events=[webhook_event]
    )

    app = Flask(__name__)
    with (
        patch("mlflow.webhooks.delivery._webhook_delivery_executor") as mock_executor,
        app.test_request_context(),
    ):
        g.mlflow_authenticated_user = "alice"
        deliver_webhook(event=webhook_event, payload=webhook_payload, store=sql_store)

    assert [c.args[5] for c in mock_executor.submit.call_args_list] == [None]


def test_deliver_webhook_captures_authenticated_request_user_when_enabled(
    sql_store: SqlAlchemyStore,
    monkeypatch: pytest.MonkeyPatch,
    webhook_event: WebhookEvent,
    webhook_payload: dict[str, str],
) -> None:
    monkeypatch.setenv(MLFLOW_WEBHOOK_INCLUDE_USER.name, "true")
    monkeypatch.setenv(_MLFLOW_WEBHOOK_ALLOW_PRIVATE_IPS.name, "true")
    monkeypatch.setattr("mlflow.webhooks.delivery._webhook_cache", None)
    sql_store.create_webhook(
        name="user-hook", url="https://example.com/hook", events=[webhook_event]
    )

    app = Flask(__name__)
    with patch("mlflow.webhooks.delivery._webhook_delivery_executor") as mock_executor:
        with app.test_request_context():
            g.mlflow_authenticated_user = "alice"
            deliver_webhook(event=webhook_event, payload=webhook_payload, store=sql_store)
        with app.test_request_context():
            deliver_webhook(event=webhook_event, payload=webhook_payload, store=sql_store)
        deliver_webhook(event=webhook_event, payload=webhook_payload, store=sql_store)
        monkeypatch.setenv(MLFLOW_WEBHOOK_INCLUDE_USER.name, "false")
        with app.test_request_context():
            g.mlflow_authenticated_user = "alice"
            deliver_webhook(event=webhook_event, payload=webhook_payload, store=sql_store)

    submitted_users = [c.args[5] for c in mock_executor.submit.call_args_list]
    assert submitted_users == ["alice", None, None, None]


@pytest.mark.parametrize(("include_user", "expected_user"), [("false", None), ("true", "alice")])
def test_test_webhook_respects_include_user_flag(
    monkeypatch: pytest.MonkeyPatch,
    webhook: Webhook,
    include_user: str,
    expected_user: str | None,
) -> None:
    monkeypatch.setenv(MLFLOW_WEBHOOK_INCLUDE_USER.name, include_user)
    session = Mock()
    session.post.return_value = Mock(status_code=200, text="ok")
    app = Flask(__name__)

    with (
        patch("mlflow.webhooks.delivery._get_or_create_webhook_session", return_value=session),
        patch("mlflow.webhooks.delivery._validate_webhook_url"),
        app.test_request_context(),
    ):
        g.mlflow_authenticated_user = "alice"
        result = send_test_webhook(webhook)

    assert result.success is True
    actual_payload = json.loads(session.post.call_args.kwargs["data"].decode("utf-8"))
    assert actual_payload.get("user") == expected_user
    if expected_user is None:
        assert "user" not in actual_payload
