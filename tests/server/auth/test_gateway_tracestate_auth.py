from unittest import mock

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from mlflow.exceptions import MlflowException
from mlflow.server import auth

TRACEPARENT = f"00-{'a' * 32}-{'b' * 16}-01"


@pytest.fixture
def client():
    app = FastAPI()

    @app.post("/gateway/{endpoint_name}/mlflow/invocations")
    async def invoke(request: Request):
        return dict(request.headers)

    auth.add_fastapi_permission_middleware(app)
    user = mock.Mock(username="alice", id=1, is_admin=False)

    def authorize_create(username, experiment_id, created_type):
        if experiment_id == "missing":
            raise MlflowException("No such experiment")
        return experiment_id == "allowed"

    with (
        mock.patch("mlflow.server.auth.authenticate_fastapi_request_user", return_value=user),
        mock.patch("mlflow.server.auth._validate_gateway_use_permission", return_value=True),
        mock.patch(
            "mlflow.server.auth._authorize_create_in_experiment_as", side_effect=authorize_create
        ),
    ):
        yield TestClient(app)


@pytest.mark.parametrize(
    ("experiment_ids", "expected_tracestate"),
    [
        (["allowed"], "mlflow_experiment_id=allowed"),
        (["denied"], None),
        (["missing"], None),
        (["denied", "allowed"], None),
    ],
)
def test_gateway_drops_tracestate_of_unauthorized_experiment(
    client, experiment_ids, expected_tracestate
):
    headers = [("traceparent", TRACEPARENT)] + [
        ("tracestate", f"mlflow_experiment_id={experiment_id}") for experiment_id in experiment_ids
    ]
    response = client.post("/gateway/my-endpoint/mlflow/invocations", json={}, headers=headers)

    assert response.status_code == 200
    assert response.json().get("tracestate") == expected_tracestate
    assert response.json()["traceparent"] == TRACEPARENT
