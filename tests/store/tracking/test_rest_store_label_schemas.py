import json
from unittest import mock

from mlflow.protos import label_schemas_pb2 as pb
from mlflow.store.tracking.rest_store import RestStore
from mlflow.utils.rest_utils import MlflowHostCreds

_CALL = "mlflow.store.tracking.rest_store.call_endpoint"


def _store():
    return RestStore(lambda: MlflowHostCreds("https://hello"))


def _schema_proto(schema_id, name, position):
    return pb.LabelSchema(
        schema_id=schema_id,
        experiment_id="1",
        name=name,
        type=pb.FEEDBACK,
        input=pb.LabelSchemaInput(text=pb.InputText()),
        position=position,
    )


def test_batch_update_label_schemas_builds_request_and_parses_response():
    response_proto = pb.BatchUpdateLabelSchemas.Response(
        label_schemas=[_schema_proto("ls-1", "a", 1), _schema_proto("ls-2", "b", 0)]
    )
    captured = {}

    def _side_effect(host_creds, endpoint, method, json_body, resp, **kwargs):
        captured["endpoint"] = endpoint
        captured["method"] = method
        captured["body"] = json.loads(json_body)
        resp.CopyFrom(response_proto)
        return resp

    with mock.patch(_CALL, side_effect=_side_effect) as mock_call:
        result = _store().batch_update_label_schemas("1", [("a", 1), ("b", 0)])

    mock_call.assert_called_once()
    assert captured["endpoint"] == "/api/3.0/mlflow/label-schemas/batch-update"
    assert captured["method"] == "POST"
    # Position 0 must survive serialization: it is a real position, not "unset".
    assert captured["body"] == {
        "experiment_id": "1",
        "updates": [{"name": "a", "position": 1}, {"name": "b", "position": 0}],
    }
    assert [(s.schema_id, s.name, s.position) for s in result] == [
        ("ls-1", "a", 1),
        ("ls-2", "b", 0),
    ]
