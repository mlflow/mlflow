import pytest
from jsonschema import validate

from mlflow.mcp.tools._proto import response_schema
from mlflow.protos import service_pb2 as api
from mlflow.utils.proto_json_utils import message_to_dict


@pytest.mark.parametrize(
    "message",
    [
        api.FileInfo(is_dir=False, file_size=2**60),
        api.GatewayEndpointModelMapping(weight=float("inf")),
        api.MetricDataPoint(dimensions={"env": "test"}, values={"mean": 1.5, "max": float("nan")}),
    ],
)
def test_schema_accepts_serialized_scalars_and_maps(message):
    validate(message_to_dict(message), response_schema(message.DESCRIPTOR))
