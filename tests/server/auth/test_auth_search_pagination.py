import base64
import json
import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from flask import Flask
from starlette.testclient import TestClient
from werkzeug.datastructures import Authorization

from mlflow.entities.mcp_server import MCPStatus
from mlflow.environment_variables import MLFLOW_AUTH_PAGE_TOKEN_ENCRYPTION_KEY
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import RESOURCE_DOES_NOT_EXIST
from mlflow.server import auth, handlers
from mlflow.server.auth.permissions import DENY, READ
from mlflow.store.entities.paged_list import PagedList
from mlflow.store.model_registry.file_store import FileStore
from mlflow.utils import workspace_context
from mlflow.utils.search_utils import SearchUtils

from tests.server.auth.test_auth_search_scope import (
    large_scope_search_setup as large_scope_search_setup,
)
from tests.server.test_mcp_server_api import _create_registry_fastapi_app


@pytest.fixture
def search_client(large_scope_search_setup, monkeypatch, collection, prefix):
    auth_store, _, _, _, username, password = large_scope_search_setup
    if collection in {"experiments", "registered-models"}:
        handler = (
            handlers._search_experiments
            if collection == "experiments"
            else handlers._search_registered_models
        )
        app = Flask(__name__)
        app.before_request(auth._before_request)
        app.after_request(auth._after_request)
        path = f"{prefix}/2.0/mlflow/{collection}/search"
        app.add_url_rule(path, view_func=handler, methods=["GET"])
        client = app.test_client()
        headers = {
            "Authorization": Authorization(
                "basic", {"username": username, "password": password}
            ).to_header()
        }

        def get(params, expected_status=200):
            response = client.get(path, query_string=params, headers=headers)
            assert response.status_code == expected_status
            return response.json

    else:
        user = auth_store.get_user(username)
        monkeypatch.setattr(auth, "_authenticate_fastapi_request", lambda _: user)
        monkeypatch.setattr(
            auth,
            "resolve_workspace_for_request_if_enabled",
            lambda *_: SimpleNamespace(name="team-a"),
        )
        app = _create_registry_fastapi_app()

        @app.middleware("http")
        async def workspace_middleware(request, call_next):
            with workspace_context.WorkspaceContext("team-a"):
                return await call_next(request)

        auth.add_fastapi_permission_middleware(app)
        client = TestClient(app)
        path = f"{prefix}/3.0/mlflow/mcp-servers"
        if collection == "endpoints":
            path += "/endpoints"

        def get(params, expected_status=200):
            response = client.get(path, params=params)
            assert response.status_code == expected_status
            return response.json()

    return get


def create_row(tracking, collection, label):
    if collection == "experiments":
        resource_id = tracking.create_experiment(label)
        return resource_id, tracking.get_experiment(resource_id)
    name = f"com.example/{label}"
    server = tracking.create_mcp_server(name=name)
    if collection == "servers":
        return name, server
    tracking.create_mcp_server_version({"name": name, "version": "1.0.0"}, status=MCPStatus.ACTIVE)
    tracking.set_mcp_server_alias(name, "live", "1.0.0")
    return name, tracking.create_mcp_access_endpoint(
        name, f"https://example.com/{label}", server_alias="live"
    )


COLLECTION_FIELDS = {
    "experiments": ("search_experiments", "experiments", "experiment_id", "experiment"),
    "servers": ("search_mcp_servers", "mcp_servers", "name", "mcp_server"),
    "endpoints": (
        "search_mcp_access_endpoints",
        "mcp_access_endpoints",
        "server_name",
        "mcp_server",
    ),
}


@pytest.mark.parametrize("collection", list(COLLECTION_FIELDS))
@pytest.mark.parametrize("prefix", ["/api", "/ajax-api"])
@pytest.mark.parametrize("grant", ["named", "wildcard-deny"])
@pytest.mark.parametrize("max_results", [1, 2])
def test_scoped_search_paginates_in_backend_without_additional_queries(
    large_scope_search_setup, search_client, monkeypatch, collection, prefix, grant, max_results
):
    auth_store, tracking, _, role, _, _ = large_scope_search_setup
    method, result_key, name_key, resource_type = COLLECTION_FIELDS[collection]
    labels = ["hidden-0", "visible-a", "hidden-1", "visible-b", "hidden-2", "visible-c", "hidden-3"]
    ids = {label: create_row(tracking, collection, label)[0] for label in labels}
    with workspace_context.WorkspaceContext("team-b"):
        outside, _ = create_row(tracking, collection, "visible-outside")
    auth_store.add_role_permission(role.id, resource_type, outside, READ.name)
    if grant == "wildcard-deny":
        auth_store.add_role_permission(role.id, resource_type, "*", READ.name)
    for label, resource_id in ids.items():
        if label.startswith("visible") and grant == "named":
            auth_store.add_role_permission(role.id, resource_type, resource_id, READ.name)
        elif label.startswith("hidden") and grant == "wildcard-deny":
            auth_store.add_role_permission(role.id, resource_type, resource_id, DENY.name)

    backend_pages = []
    original_search = getattr(tracking, method)

    def search_page(**kwargs):
        page = original_search(**kwargs)
        token = page.token.decode() if isinstance(page.token, bytes) else page.token
        backend_pages.append(([getattr(row, name_key) for row in page], token))
        return page

    search = Mock(side_effect=search_page)
    monkeypatch.setattr(tracking, method, search)
    caller_filter = (
        "name != 'Default'" if collection == "experiments" else f"{name_key} != 'excluded'"
    )
    params = {
        "filter" if collection == "experiments" else "filter_string": caller_filter,
        "max_results": max_results,
        "order_by": "created_at ASC" if collection == "endpoints" else "name ASC",
    }
    if collection == "endpoints":
        params["server_alias"] = "live"
    pages = []
    for _ in range(4):
        data = search_client(params)
        page = [row[name_key] for row in data.get(result_key, [])]
        token = data.get("next_page_token")
        pages.append(page)
        assert backend_pages[-1] == (page, token or None)
        assert search.call_count == len(pages)
        if not token:
            break
        params["page_token"] = token
    else:
        pytest.fail("Scoped pagination did not terminate")
    visible = [ids[label] for label in labels if label.startswith("visible")]
    assert pages == [visible[i : i + max_results] for i in range(0, len(visible), max_results)]
    search.assert_called()
    for call in search.call_args_list:
        assert caller_filter in call.kwargs["filter_string"]
        assert call.kwargs["max_results"] == max_results
        assert call.kwargs["order_by"] == [params["order_by"]]
        if collection == "endpoints":
            assert call.kwargs["server_alias"] == "live"
            assert call.kwargs["server_version"] is None


@pytest.mark.parametrize("collection", list(COLLECTION_FIELDS))
@pytest.mark.parametrize("prefix", ["/api", "/ajax-api"])
@pytest.mark.parametrize("empty", [True, False])
def test_scoped_search_preserves_opaque_backend_continuation(
    large_scope_search_setup, search_client, monkeypatch, collection, prefix, empty
):
    auth_store, tracking, _, role, _, _ = large_scope_search_setup
    method, result_key, name_key, resource_type = COLLECTION_FIELDS[collection]
    resource_id, row = create_row(tracking, collection, "visible")
    auth_store.add_role_permission(role.id, resource_type, resource_id, READ.name)
    token = "opaque-backend-continuation"
    search = Mock(return_value=PagedList([] if empty else [row], token))
    monkeypatch.setattr(tracking, method, search)
    data = search_client({"max_results": 2, "page_token": "opaque-request-continuation"})
    assert [item[name_key] for item in data.get(result_key, [])] == ([] if empty else [resource_id])
    assert data["next_page_token"] == token
    search.assert_called_once()
    assert search.call_args.kwargs["page_token"] == "opaque-request-continuation"
    assert search.call_args.kwargs["max_results"] == 2
    assert resource_id in search.call_args.kwargs["filter_string"]


@pytest.mark.parametrize("collection", ["registered-models"])
@pytest.mark.parametrize("prefix", ["/api", "/ajax-api"])
@pytest.mark.parametrize("empty_pages", [0, 2])
@pytest.mark.parametrize("grant", ["named", "wildcard-deny"])
@pytest.mark.usefixtures("page_token_key")
def test_retained_registry_filter_fills_pages_with_opaque_tokens(
    large_scope_search_setup, search_client, monkeypatch, collection, prefix, empty_pages, grant
):
    auth_store, _, registry, role, _, _ = large_scope_search_setup
    names = ["hidden-0", "visible-a", "hidden-1", "visible-b", "hidden-2", "visible-c", "hidden-3"]
    rows = [registry.create_registered_model(name) for name in names]
    if grant == "wildcard-deny":
        auth_store.add_role_permission(role.id, "registered_model", "*", READ.name)
    for name in names:
        if name.startswith("visible") and grant == "named":
            auth_store.add_role_permission(role.id, "registered_model", name, READ.name)
        elif name.startswith("hidden") and grant == "wildcard-deny":
            auth_store.add_role_permission(role.id, "registered_model", name, DENY.name)
    cursors = {}

    def token_for(state):
        token = f"opaque-{state[0]}-{state[1]}"
        cursors[token] = state
        return token

    def search_page(**kwargs):
        offset, empty_left = (
            cursors[kwargs["page_token"]] if kwargs.get("page_token") else (0, empty_pages)
        )
        if empty_left:
            return PagedList([], token_for((offset, empty_left - 1)))
        page = rows[offset : offset + kwargs["max_results"]]
        next_offset = offset + len(page)
        return PagedList(page, token_for((next_offset, 0)) if next_offset < len(rows) else None)

    search = Mock(side_effect=search_page)
    monkeypatch.setattr(registry, "search_registered_models", search)
    scope = (
        "name IN ('visible-a', 'visible-b', 'visible-c')"
        if grant == "named"
        else "name NOT IN ('hidden-0', 'hidden-1', 'hidden-2', 'hidden-3')"
    )
    params = {"filter": "name != 'excluded'", "max_results": 2, "order_by": "name ASC"}
    pages = []
    for _ in range(3):
        data = search_client(params)
        pages.append([row["name"] for row in data.get("registered_models", [])])
        if not (token := data.get("next_page_token")):
            break
        params["page_token"] = token
    else:
        pytest.fail("Retained registry pagination did not terminate")
    assert pages == [["visible-a", "visible-b"], ["visible-c"]]
    search.assert_called()
    for call in search.call_args_list:
        assert call.kwargs["filter_string"] == f"name != 'excluded' AND {scope}"
        assert call.kwargs["order_by"] == ["name ASC"]
        assert 0 < call.kwargs["max_results"] <= 2
        assert call.kwargs["page_token"] is None or call.kwargs["page_token"] in cursors


@pytest.mark.parametrize("collection", ["registered-models"])
@pytest.mark.parametrize("prefix", ["/api", "/ajax-api"])
@pytest.mark.parametrize("grant", ["named", "wildcard-deny"])
def test_retained_registry_filter_rejects_repeated_backend_token(
    large_scope_search_setup, search_client, monkeypatch, collection, prefix, grant
):
    auth_store, _, registry, role, _, _ = large_scope_search_setup
    hidden = registry.create_registered_model("hidden")
    visible = registry.create_registered_model("visible")
    if grant == "wildcard-deny":
        auth_store.add_role_permission(role.id, "registered_model", "*", READ.name)
        auth_store.add_role_permission(role.id, "registered_model", hidden.name, DENY.name)
    else:
        auth_store.add_role_permission(role.id, "registered_model", visible.name, READ.name)
    token = "opaque-repeated"
    search = Mock(
        side_effect=[
            PagedList([hidden], token),
            PagedList([hidden], token),
        ]
    )
    monkeypatch.setattr(registry, "search_registered_models", search)
    data = search_client({"max_results": 1}, expected_status=500)
    assert data["message"] == "Search backend repeated a pagination token."
    assert search.call_count == 2
    assert search.call_args.kwargs["page_token"] == token


@pytest.fixture
def retained_search_setup(large_scope_search_setup, collection, prefix, grant):
    auth_store, _, registry, role, username, password = large_scope_search_setup
    visible = registry.create_registered_model("visible")
    hidden = registry.create_registered_model("hidden")
    backend = registry
    if collection == "model-versions":
        visible = registry.create_model_version("visible", source="/model", run_id=None)
        hidden = registry.create_model_version("hidden", source="/model", run_id=None)
        method = "search_model_versions"
        handler = handlers._search_model_versions
        result_key = "model_versions"
    else:
        method = "search_registered_models"
        handler = handlers._search_registered_models
        result_key = "registered_models"
    payload = {"max_results": 1, "filter": "name != 'excluded'", "order_by": ["name ASC"]}
    resource_type = "registered_model"
    visible_id = "visible"
    hidden_id = "hidden"
    http_method = "GET"
    if grant == "named":
        auth_store.add_role_permission(role.id, resource_type, visible_id, READ.name)
    else:
        auth_store.add_role_permission(role.id, resource_type, "*", READ.name)
    if grant == "wildcard-deny":
        auth_store.add_role_permission(role.id, resource_type, hidden_id, DENY.name)
    app = Flask(__name__)
    app.before_request(auth._before_request)
    app.after_request(auth._after_request)
    path = f"{prefix}/2.0/mlflow/{collection}/search"
    app.add_url_rule(path, view_func=handler, methods=[http_method])
    client = app.test_client()
    headers = {
        "Authorization": Authorization(
            "basic", {"username": username, "password": password}
        ).to_header()
    }

    def search_request(page_token=None, max_results=1):
        payload["page_token"] = page_token
        payload["max_results"] = max_results
        options = {"json": payload} if http_method == "POST" else {"query_string": payload}
        return client.open(path, method=http_method, headers=headers, **options)

    return backend, method, visible, hidden, result_key, search_request


@pytest.mark.parametrize("collection", ["registered-models", "model-versions"])
@pytest.mark.parametrize("prefix", ["/api", "/ajax-api"])
@pytest.mark.parametrize("grant", ["named", "wildcard-deny"])
@pytest.mark.parametrize("cycle_length", [1, 2])
def test_retained_search_rejects_continuation_cycles(
    retained_search_setup, monkeypatch, cycle_length
):
    backend, method, _, hidden, _, search_request = retained_search_setup
    tokens = [f"opaque-private-{index}" for index in range(cycle_length)]
    search = Mock(
        side_effect=[
            PagedList([hidden], tokens[0]),
            *[
                PagedList([hidden], tokens[(index + 1) % cycle_length])
                for index in range(cycle_length)
            ],
        ]
    )
    monkeypatch.setattr(backend, method, search)
    response = search_request()
    assert response.status_code == 500
    assert response.json["error_code"] == "INTERNAL_ERROR"
    assert response.json["message"] == "Search backend repeated a pagination token."
    assert all(token not in response.get_data(as_text=True) for token in tokens)
    assert search.call_count == cycle_length + 1
    assert [call.kwargs["page_token"] for call in search.call_args_list] == [None, *tokens]


@pytest.mark.parametrize("collection", ["registered-models", "model-versions"])
@pytest.mark.parametrize("prefix", ["/api", "/ajax-api"])
@pytest.mark.parametrize("grant", ["named", "wildcard-deny"])
@pytest.mark.parametrize("readable_tail", [False, True])
def test_retained_search_preserves_progressing_opaque_continuations(
    retained_search_setup, monkeypatch, readable_tail
):
    backend, method, visible, hidden, result_key, search_request = retained_search_setup
    token = "opaque-first"
    search = Mock(
        side_effect=[
            PagedList([hidden], token),
            PagedList([], "opaque-empty"),
            PagedList([hidden], "opaque-hidden"),
            PagedList([visible] if readable_tail else [], None),
        ]
    )
    monkeypatch.setattr(backend, method, search)
    response = search_request()
    assert response.status_code == 200
    assert len(response.json.get(result_key, [])) == int(readable_tail)
    assert not response.json.get("next_page_token")
    assert search.call_count == 4
    assert [call.kwargs["page_token"] for call in search.call_args_list] == [
        None,
        token,
        "opaque-empty",
        "opaque-hidden",
    ]


@pytest.mark.parametrize("collection", ["registered-models", "model-versions"])
@pytest.mark.parametrize("prefix", ["/api", "/ajax-api"])
@pytest.mark.parametrize("grant", ["named", "wildcard-deny"])
@pytest.mark.parametrize("refill", [False, True])
def test_retained_search_returns_no_token_before_unreadable_tail(
    retained_search_setup, monkeypatch, refill, collection, grant
):
    backend, method, visible, hidden, result_key, search_request = retained_search_setup
    expected_filter = "name != 'excluded'"
    if collection == "registered-models":
        expected_filter += (
            " AND name IN ('visible')" if grant == "named" else " AND name NOT IN ('hidden')"
        )
    tokens = [*(["opaque-refill"] if refill else []), "opaque-unreadable-tail"]
    search = Mock(
        side_effect=[
            *([PagedList([hidden], "opaque-refill")] if refill else []),
            PagedList([visible], "opaque-unreadable-tail"),
            PagedList([hidden], None),
        ]
    )
    monkeypatch.setattr(backend, method, search)

    response = search_request()

    assert response.status_code == 200
    assert [row["name"] for row in response.json[result_key]] == [visible.name]
    assert not response.json.get("next_page_token")
    assert all(token not in response.get_data(as_text=True) for token in tokens)
    assert [call.kwargs["page_token"] for call in search.call_args_list] == [None, *tokens]
    for call in search.call_args_list:
        assert call.kwargs["max_results"] == 1
        assert call.kwargs["filter_string"] == expected_filter
        assert call.kwargs["order_by"] == ["name ASC"]


def _new_page_token_key():
    return base64.b64encode(os.urandom(32)).decode()


@pytest.fixture
def page_token_key(monkeypatch, request):
    """Configure a page token key, or none under ``indirect`` parametrization with ``False``."""
    if getattr(request, "param", True):
        monkeypatch.setenv(MLFLOW_AUTH_PAGE_TOKEN_ENCRYPTION_KEY.name, _new_page_token_key())
        return True
    monkeypatch.delenv(MLFLOW_AUTH_PAGE_TOKEN_ENCRYPTION_KEY.name, raising=False)
    return False


@pytest.mark.parametrize(
    "value",
    [
        # The example the basic-auth docs give for the Flask secret.
        "my-secret-key",
        "not base64!",
        base64.b64encode(bytes(16)).decode(),
        base64.b64encode(bytes(33)).decode(),
        base64.urlsafe_b64encode(b"\xff" * 32).decode(),
    ],
)
def test_page_token_key_must_be_32_base64_encoded_bytes(monkeypatch, value):
    monkeypatch.setenv(MLFLOW_AUTH_PAGE_TOKEN_ENCRYPTION_KEY.name, value)
    with pytest.raises(MlflowException, match="MLFLOW_AUTH_PAGE_TOKEN_ENCRYPTION_KEY"):
        auth.get_page_token_encryption_key()


@pytest.mark.parametrize("value", [None, "", " \n"])
def test_page_token_key_is_optional(monkeypatch, value):
    if value is None:
        monkeypatch.delenv(MLFLOW_AUTH_PAGE_TOKEN_ENCRYPTION_KEY.name, raising=False)
    else:
        monkeypatch.setenv(MLFLOW_AUTH_PAGE_TOKEN_ENCRYPTION_KEY.name, value)
    assert auth.get_page_token_encryption_key() is None


def test_page_token_key_may_end_with_a_newline(monkeypatch):
    key = os.urandom(32)
    monkeypatch.setenv(
        MLFLOW_AUTH_PAGE_TOKEN_ENCRYPTION_KEY.name, base64.b64encode(key).decode() + "\n"
    )
    assert auth.get_page_token_encryption_key() == key


@pytest.mark.usefixtures("page_token_key")
def test_search_continuation_length_does_not_vary_with_the_store_position():
    positions = [
        ("", 0, 1),
        (SearchUtils.create_page_token(9).decode(), 9, 25),
        (SearchUtils.create_page_token(10**12).decode(), 99_999, 200_000),
    ]
    lengths = {
        len(
            auth._encode_search_continuation(
                5, auth._SearchLandmark(store_token, index, size, "model", "1"), "reader"
            )
        )
        for store_token, index, size in positions
    }
    assert len(lengths) == 1


@pytest.mark.usefixtures("page_token_key")
def test_search_continuation_opens_only_for_the_caller_and_key_it_was_sealed_with(monkeypatch):
    landmark = auth._SearchLandmark("opaque-store-token", 3, 25, "model", "7")
    token = auth._encode_search_continuation(5, landmark, "reader")

    assert b"opaque-store-token" not in base64.b64decode(token)
    assert auth._decode_search_continuation(token, "reader") == auth._SearchContinuation(
        5, landmark
    )
    assert auth._decode_search_continuation(token, "other") == auth._SearchContinuation(5)

    monkeypatch.setenv(MLFLOW_AUTH_PAGE_TOKEN_ENCRYPTION_KEY.name, _new_page_token_key())
    assert auth._decode_search_continuation(token, "reader") == auth._SearchContinuation(5)

    monkeypatch.delenv(MLFLOW_AUTH_PAGE_TOKEN_ENCRYPTION_KEY.name)
    assert auth._decode_search_continuation(token, "reader") == auth._SearchContinuation(5)


@pytest.mark.parametrize("page_token_key", [False], indirect=True)
def test_search_continuation_is_a_bare_readable_offset_without_a_page_token_key(page_token_key):
    landmark = auth._SearchLandmark("opaque-store-token", 3, 25, "model", "7")
    token = auth._encode_search_continuation(5, landmark, "reader")

    assert json.loads(base64.b64decode(token)) == {"offset": 5}


def _continuation_offset(token):
    return json.loads(base64.b64decode(token))["offset"]


@pytest.fixture
def paged_search_setup(
    large_scope_search_setup, retained_search_setup, monkeypatch, collection, grant
):
    """
    ``retained_search_setup`` plus more rows, so that name order is a-readable, hidden, m-private,
    visible, z-readable. The caller reads three of the five, or all of them under the plain
    ``wildcard`` grant. Pages hold one row.
    """
    auth_store, _, registry, role, _, _ = large_scope_search_setup
    backend, method, _, _, result_key, search_request = retained_search_setup
    for name, readable in [("a-readable", True), ("m-private", False), ("z-readable", True)]:
        registry.create_registered_model(name)
        if collection == "model-versions":
            registry.create_model_version(name, source="/model", run_id=None)
        if readable and grant == "named":
            auth_store.add_role_permission(role.id, "registered_model", name, READ.name)
        elif not readable and grant == "wildcard-deny":
            auth_store.add_role_permission(role.id, "registered_model", name, DENY.name)
    search = Mock(wraps=getattr(backend, method))
    monkeypatch.setattr(backend, method, search)

    def page(token=None, max_results=1):
        response = search_request(token, max_results)
        assert response.status_code == 200, response.json
        names = [row["name"] for row in response.json.get(result_key, [])]
        return names, response.json.get("next_page_token")

    return registry, search, page


@pytest.mark.parametrize("collection", ["registered-models", "model-versions"])
@pytest.mark.parametrize("prefix", ["/api", "/ajax-api"])
@pytest.mark.parametrize("grant", ["named", "wildcard-deny"])
@pytest.mark.parametrize("page_token_key", [True, False], indirect=True)
def test_retained_search_pages_and_tokens_ignore_unreadable_rows(
    paged_search_setup, page_token_key
):
    registry, _, page = paged_search_setup

    def walk():
        pages = []
        token = None
        for _ in range(5):
            names, token = page(token)
            if token:
                # Only a server with a page token key adds a resume point to the readable offset.
                assert set(json.loads(base64.b64decode(token))) == (
                    {"offset", "resume"} if page_token_key else {"offset"}
                )
            # A token's length must not vary with the store position sealed inside it.
            pages.append((names, token and (_continuation_offset(token), len(token))))
            if not token:
                return pages
        pytest.fail("Pagination did not terminate")

    pages = walk()
    assert [names for names, _ in pages] == [["a-readable"], ["visible"], ["z-readable"]]
    assert [token and token[0] for _, token in pages] == [1, 2, None]

    for name in ("hidden", "m-private"):
        registry.delete_registered_model(name)
    assert walk() == pages


@pytest.mark.parametrize("collection", ["registered-models", "model-versions"])
@pytest.mark.parametrize("prefix", ["/api", "/ajax-api"])
@pytest.mark.parametrize("grant", ["named", "wildcard-deny"])
@pytest.mark.usefixtures("page_token_key")
def test_retained_search_resumes_without_reading_earlier_pages(paged_search_setup):
    _, search, page = paged_search_setup
    _, token = page()
    resumed = []
    while token:
        search.reset_mock()
        names, token = page(token)
        resumed.append(names)
        assert all(call.kwargs["page_token"] for call in search.call_args_list)
    assert resumed == [["visible"], ["z-readable"]]


@pytest.mark.parametrize("collection", ["registered-models", "model-versions"])
@pytest.mark.parametrize("prefix", ["/api", "/ajax-api"])
@pytest.mark.parametrize("grant", ["wildcard"])
@pytest.mark.parametrize(
    ("page_token_key", "reads_prompts", "searches"),
    [
        # A caller who may not read prompts holds no backend token: each page but the last costs
        # the search that returns it and one that finds the readable row after it.
        (True, False, 9),
        # Without a page token key there is no resume point, so each request reads the listing
        # from its first page: the caller's page, then one sized to reach the row after the page
        # it returns.
        (False, False, 10),
        # Nothing can be hidden from a caller who reads both, so the backend paginates.
        (True, True, 5),
        (False, True, 5),
    ],
    indirect=["page_token_key"],
)
def test_search_walk_backend_searches(
    large_scope_search_setup, paged_search_setup, page_token_key, reads_prompts, searches
):
    auth_store, _, _, role, _, _ = large_scope_search_setup
    if reads_prompts:
        auth_store.add_role_permission(role.id, "prompt", "*", READ.name)
    _, search, page = paged_search_setup
    walked = []
    token = None
    for _ in range(5):
        names, token = page(token)
        walked += names
    assert walked == ["a-readable", "hidden", "m-private", "visible", "z-readable"]
    assert token is None
    assert search.call_count == searches


@pytest.mark.parametrize("collection", ["registered-models", "model-versions"])
@pytest.mark.parametrize("prefix", ["/api", "/ajax-api"])
@pytest.mark.parametrize("grant", ["named", "wildcard-deny"])
@pytest.mark.parametrize(
    ("deleted", "expected"),
    [
        # A row leaving before the resume point moves it in the store; the page still starts there.
        ("a-readable", ["visible"]),
        ("hidden", ["visible"]),
        # Without the row the token names, the page starts at the readable offset.
        ("visible", ["z-readable"]),
    ],
)
@pytest.mark.usefixtures("page_token_key")
def test_retained_search_resumes_at_the_same_row_after_rows_change(
    paged_search_setup, collection, deleted, expected
):
    registry, search, page = paged_search_setup
    _, token = page()
    registry.delete_registered_model(deleted)
    search.reset_mock()

    names, _ = page(token)

    assert names == expected
    # A stale sealed position is not trusted: the search starts over. The name scope keeps the
    # hidden row out of a registered-model search, so its removal leaves that position intact.
    stale = deleted != "hidden" or collection == "model-versions"
    assert (None in [call.kwargs["page_token"] for call in search.call_args_list]) == stale


@pytest.mark.parametrize("collection", ["registered-models", "model-versions"])
@pytest.mark.parametrize("prefix", ["/api", "/ajax-api"])
@pytest.mark.parametrize("grant", ["named", "wildcard-deny"])
@pytest.mark.parametrize("page_token_key", [True, False], indirect=True)
def test_retained_search_does_not_read_the_listing_for_a_deleted_resume_row(
    large_scope_search_setup, paged_search_setup, page_token_key, collection, grant
):
    auth_store, _, _, role, _, _ = large_scope_search_setup
    registry, search, page = paged_search_setup
    for index in range(10):
        name = f"zz-more-{index}"
        registry.create_registered_model(name)
        if collection == "model-versions":
            registry.create_model_version(name, source="/model", run_id=None)
        if grant == "named":
            auth_store.add_role_permission(role.id, "registered_model", name, READ.name)
    _, token = page()
    registry.delete_registered_model("visible")
    search.reset_mock()

    names, _ = page(token)

    assert names == ["z-readable"]
    # Reading on for the deleted row would take the listing to its end. The offset is two rows
    # away, past two unreadable rows in a version search, which has no name scope.
    assert search.call_count == (2 if collection == "registered-models" else 3)
    assert all(call.kwargs["max_results"] <= 3 for call in search.call_args_list)


@pytest.mark.parametrize("collection", ["registered-models", "model-versions"])
@pytest.mark.parametrize("prefix", ["/api", "/ajax-api"])
@pytest.mark.parametrize("grant", ["named", "wildcard-deny"])
@pytest.mark.parametrize("page_token_key", [True, False], indirect=True)
def test_retained_search_skips_to_an_offset_in_large_backend_pages(
    paged_search_setup, page_token_key
):
    _, search, page = paged_search_setup
    search.reset_mock()

    names, token = page(base64.b64encode(json.dumps({"offset": 10**9}).encode()).decode())

    assert names == []
    assert token is None
    # The caller's page of one row, then the rest of the listing in a single search.
    assert [call.kwargs["max_results"] for call in search.call_args_list] == [
        1,
        auth._SEARCH_SKIP_PAGE_ROWS,
    ]


@pytest.mark.parametrize("collection", ["registered-models", "model-versions"])
@pytest.mark.parametrize("prefix", ["/api", "/ajax-api"])
@pytest.mark.parametrize("grant", ["named", "wildcard-deny"])
@pytest.mark.usefixtures("page_token_key")
def test_retained_search_resumes_in_the_larger_page_a_skip_read(paged_search_setup):
    _, search, page = paged_search_setup
    names, token = page(base64.b64encode(json.dumps({"offset": 1}).encode()).decode())
    assert names == ["visible"]
    skip_sizes = [call.kwargs["max_results"] for call in search.call_args_list]
    assert max(skip_sizes) > 1
    search.reset_mock()

    names, token = page(token)

    # The resume point counts rows of the page the skip read, so the backend is asked for a page
    # of that size again, and the caller still gets the one row they asked for.
    assert names == ["z-readable"]
    assert token is None
    first = search.call_args_list[0].kwargs
    assert first["page_token"]
    assert first["max_results"] == skip_sizes[-1]


class _OpaqueTokenRegistryStore:
    """
    A registry store of a type the auth app does not know, whose page tokens are only valid for
    the page size of the search that issued them.
    """

    def __init__(self, store):
        self._store = store
        self.search_registered_models = Mock(
            side_effect=self._paging(store.search_registered_models)
        )
        self.search_model_versions = Mock(side_effect=self._paging(store.search_model_versions))

    def __getattr__(self, name):
        return getattr(self._store, name)

    @staticmethod
    def _paging(search):
        def strict_search(**kwargs):
            token = kwargs.get("page_token")
            if token:
                size, _, token = token.partition(":")
                if int(size) != kwargs["max_results"]:
                    raise MlflowException.invalid_parameter_value(
                        "max_results must not change between pages"
                    )
            page = search(**{**kwargs, "page_token": token or None})
            next_token = auth._store_token_text(page.token)
            return PagedList(list(page), next_token and f"{kwargs['max_results']}:{next_token}")

        return strict_search


@pytest.fixture
def opaque_token_store(large_scope_search_setup, monkeypatch):
    _, _, registry, _, _, _ = large_scope_search_setup
    store = _OpaqueTokenRegistryStore(registry)
    monkeypatch.setattr(handlers, "_get_model_registry_store", lambda: store)
    monkeypatch.setattr(auth, "_get_model_registry_store", lambda: store)
    return store


def test_only_stores_that_page_by_offset_are_searched_in_other_page_sizes(
    large_scope_search_setup, monkeypatch
):
    _, _, registry, _, _, _ = large_scope_search_setup
    for store, expected in [
        (registry, True),
        (Mock(spec=FileStore), True),
        (_OpaqueTokenRegistryStore(registry), False),
    ]:
        monkeypatch.setattr(auth, "_get_model_registry_store", lambda store=store: store)
        assert auth._registry_store_pages_by_offset() is expected


@pytest.mark.parametrize("collection", ["registered-models", "model-versions"])
@pytest.mark.parametrize("prefix", ["/api", "/ajax-api"])
@pytest.mark.parametrize("grant", ["named", "wildcard-deny"])
@pytest.mark.parametrize("page_token_key", [True, False], indirect=True)
def test_retained_search_keeps_one_page_size_for_opaque_backend_tokens(
    paged_search_setup, opaque_token_store, page_token_key, collection
):
    _, _, page = paged_search_setup
    search = (
        opaque_token_store.search_registered_models
        if collection == "registered-models"
        else opaque_token_store.search_model_versions
    )
    walked = []
    token = None
    for _ in range(5):
        names, token = page(token)
        walked.append(names)
        if not token:
            break
    assert walked == [["a-readable"], ["visible"], ["z-readable"]]

    names, token = page(base64.b64encode(json.dumps({"offset": 10**9}).encode()).decode())
    assert names == []
    assert token is None
    assert {call.kwargs["max_results"] for call in search.call_args_list} == {1}


@pytest.mark.parametrize("collection", ["registered-models", "model-versions"])
@pytest.mark.parametrize("prefix", ["/api", "/ajax-api"])
@pytest.mark.parametrize("grant", ["named", "wildcard-deny"])
@pytest.mark.usefixtures("page_token_key")
def test_retained_search_does_not_resume_an_opaque_backend_token_in_another_page_size(
    paged_search_setup, opaque_token_store, collection
):
    _, _, page = paged_search_setup
    search = (
        opaque_token_store.search_registered_models
        if collection == "registered-models"
        else opaque_token_store.search_model_versions
    )
    _, token = page()
    search.reset_mock()

    names, _ = page(token, max_results=2)

    assert names == ["visible", "z-readable"]
    assert search.call_args_list[0].kwargs["page_token"] is None
    assert {call.kwargs["max_results"] for call in search.call_args_list} == {2}


@pytest.mark.parametrize(
    ("get_row", "readable", "expected"),
    [
        (Mock(return_value=SimpleNamespace(name="model")), True, True),
        (Mock(return_value=SimpleNamespace(name="model")), False, False),
        (
            Mock(side_effect=MlflowException("gone", error_code=RESOURCE_DOES_NOT_EXIST)),
            True,
            False,
        ),
    ],
)
def test_landmark_is_readable_while_its_row_exists_and_is_readable(get_row, readable, expected):
    landmark = auth._SearchLandmark("", 0, 1, "model", "1")
    can_read = Mock(return_value=readable)

    assert auth._landmark_is_readable(landmark, get_row, can_read) is expected
    get_row.assert_called_once_with(landmark)


def test_landmark_lookup_errors_other_than_missing_rows_are_raised():
    get_row = Mock(side_effect=MlflowException("store is down"))
    with pytest.raises(MlflowException, match="store is down"):
        auth._landmark_is_readable(auth._SearchLandmark("", 0, 1, "model", "1"), get_row, Mock())
    get_row.assert_called_once()


@pytest.mark.parametrize("collection", ["registered-models", "model-versions"])
@pytest.mark.parametrize("prefix", ["/api", "/ajax-api"])
@pytest.mark.parametrize("grant", ["named", "wildcard-deny"])
@pytest.mark.parametrize("resume", [None, "", "not-sealed-by-this-server", 7])
@pytest.mark.usefixtures("page_token_key")
def test_retained_search_resumes_by_offset_without_a_usable_resume_point(
    paged_search_setup, resume
):
    _, search, page = paged_search_setup
    _, token = page()
    payload = json.loads(base64.b64decode(token))
    if resume is None:
        del payload["resume"]
    else:
        payload["resume"] = resume
    search.reset_mock()

    names, _ = page(base64.b64encode(json.dumps(payload).encode()).decode())

    assert names == ["visible"]
    assert search.call_args_list[0].kwargs["page_token"] is None


@pytest.mark.parametrize("collection", ["registered-models", "model-versions"])
@pytest.mark.parametrize("prefix", ["/api", "/ajax-api"])
@pytest.mark.parametrize("grant", ["named", "wildcard-deny"])
def test_retained_search_ignores_resume_points_without_a_page_token_key(
    paged_search_setup, page_token_key, monkeypatch
):
    _, search, page = paged_search_setup
    _, sealed = page()
    assert "resume" in json.loads(base64.b64decode(sealed))
    monkeypatch.delenv(MLFLOW_AUTH_PAGE_TOKEN_ENCRYPTION_KEY.name)
    search.reset_mock()

    names, token = page(sealed)

    assert names == ["visible"]
    assert json.loads(base64.b64decode(token)) == {"offset": 2}
    assert search.call_args_list[0].kwargs["page_token"] is None


@pytest.mark.parametrize("collection", ["registered-models", "model-versions"])
@pytest.mark.parametrize("prefix", ["/api", "/ajax-api"])
@pytest.mark.parametrize("grant", ["wildcard-deny"])
def test_search_scoped_to_readable_names_keeps_backend_continuation(
    large_scope_search_setup, retained_search_setup, monkeypatch, collection
):
    auth_store, _, _, role, _, _ = large_scope_search_setup
    # With every prompt readable, excluding the denied model leaves the store nothing to hide.
    auth_store.add_role_permission(role.id, "prompt", "*", READ.name)
    backend, method, visible, hidden, result_key, search_request = retained_search_setup
    search = Mock(
        side_effect=[
            PagedList([visible], "opaque-backend-continuation"),
            PagedList([hidden], None),
        ]
    )
    monkeypatch.setattr(backend, method, search)

    response = search_request()

    assert response.status_code == 200
    assert [row["name"] for row in response.json[result_key]] == [visible.name]
    if collection == "registered-models":
        assert response.json["next_page_token"] == "opaque-backend-continuation"
        search.assert_called_once()
        assert search.call_args.kwargs["filter_string"].endswith("AND name NOT IN ('hidden')")
    else:
        # Version searches carry no name scope, so the denied model's versions are still filtered.
        assert "next_page_token" not in response.json
        assert search.call_count == 2


@pytest.mark.parametrize("collection", ["registered-models", "model-versions"])
@pytest.mark.parametrize("prefix", ["/api", "/ajax-api"])
@pytest.mark.parametrize("grant", ["named", "wildcard-deny"])
@pytest.mark.parametrize("token", [{"offset": -1}, {"cursor": 1}])
def test_retained_search_rejects_tokens_that_are_not_readable_offsets(
    retained_search_setup, monkeypatch, token
):
    backend, method, _, _, _, search_request = retained_search_setup
    search = Mock()
    monkeypatch.setattr(backend, method, search)

    response = search_request(base64.b64encode(json.dumps(token).encode()).decode())

    assert response.status_code == 400
    assert response.json["error_code"] == "INVALID_PARAMETER_VALUE"
    search.assert_not_called()


@pytest.mark.parametrize("collection", ["registered-models", "model-versions"])
@pytest.mark.parametrize("prefix", ["/api", "/ajax-api"])
@pytest.mark.parametrize("grant", ["wildcard"])
def test_search_with_nothing_hidden_keeps_backend_continuation(
    large_scope_search_setup, retained_search_setup, monkeypatch
):
    auth_store, _, _, role, _, _ = large_scope_search_setup
    # Registry searches return models or prompts, so the caller has to be able to read both.
    auth_store.add_role_permission(role.id, "prompt", "*", READ.name)
    backend, method, visible, hidden, result_key, search_request = retained_search_setup
    search = Mock(return_value=PagedList([visible, hidden], "opaque-backend-continuation"))
    monkeypatch.setattr(backend, method, search)

    response = search_request("opaque-request-continuation")

    assert response.status_code == 200
    assert [row["name"] for row in response.json[result_key]] == [visible.name, hidden.name]
    assert response.json["next_page_token"] == "opaque-backend-continuation"
    search.assert_called_once()
    assert search.call_args.kwargs["page_token"] == "opaque-request-continuation"
