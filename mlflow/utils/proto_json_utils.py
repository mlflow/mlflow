import base64
import datetime
import importlib
import json
import logging
import math
import os
from collections import defaultdict
from copy import deepcopy
from functools import partial
from json import JSONEncoder
from typing import Any

import pydantic
from google.protobuf import json_format
from google.protobuf.descriptor import FieldDescriptor
from google.protobuf.duration_pb2 import Duration
from google.protobuf.json_format import MessageToDict, ParseDict
from google.protobuf.struct_pb2 import NULL_VALUE, Value
from google.protobuf.timestamp_pb2 import Timestamp

from mlflow.exceptions import MlflowException

_PROTOBUF_INT64_FIELDS = [
    FieldDescriptor.TYPE_INT64,
    FieldDescriptor.TYPE_UINT64,
    FieldDescriptor.TYPE_FIXED64,
    FieldDescriptor.TYPE_SFIXED64,
    FieldDescriptor.TYPE_SINT64,
]

from mlflow.protos.databricks_pb2 import BAD_REQUEST

_logger = logging.getLogger(__name__)
_USE_INT64_NUMBER_JSON_PRINTER = True


def _mark_int64_fields_for_proto_maps(proto_map, value_field_type):
    """Converts a proto map to JSON, preserving only int64-related fields."""
    json_dict = {}
    for key, value in proto_map.items():
        # The value of a protobuf map can only be a scalar or a message (not a map or repeated
        # field).
        if value_field_type == FieldDescriptor.TYPE_MESSAGE:
            json_dict[key] = _mark_int64_fields(value)
        elif value_field_type in _PROTOBUF_INT64_FIELDS:
            json_dict[key] = int(value)
        elif isinstance(key, int):
            json_dict[key] = value
    return json_dict


def _mark_int64_fields(proto_message):
    """Converts a proto message to JSON, preserving only int64-related fields."""
    json_dict = {}
    for field, value in proto_message.ListFields():
        if (
            # These three conditions check if this field is a protobuf map.
            # See the official implementation: https://bit.ly/3EMx1rl
            field.type == FieldDescriptor.TYPE_MESSAGE
            and field.message_type.has_options
            and field.message_type.GetOptions().map_entry
        ):
            # Deal with proto map fields separately in another function.
            json_dict[field.name] = _mark_int64_fields_for_proto_maps(
                value, field.message_type.fields_by_name["value"].type
            )
            continue

        if field.type == FieldDescriptor.TYPE_MESSAGE:
            ftype = partial(_mark_int64_fields)
        elif field.type in _PROTOBUF_INT64_FIELDS:
            ftype = int
        else:
            # Skip all non-int64 fields.
            continue

        # Use is_repeated property (preferred) with fallback to deprecated label
        try:
            is_repeated = field.is_repeated
        except AttributeError:
            is_repeated = field.label == FieldDescriptor.LABEL_REPEATED

        json_dict[field.name] = [ftype(v) for v in value] if is_repeated else ftype(value)
    return json_dict


def _merge_json_dicts(from_dict, to_dict):
    """Merges the json elements of from_dict into to_dict. Only works for json dicts
    converted from proto messages
    """
    for key, value in from_dict.items():
        if isinstance(key, int) and str(key) in to_dict:
            # When the key (i.e. the proto field name) is an integer, it must be a proto map field
            # with integer as the key. For example:
            # from_dict is {'field_map': {1: '2', 3: '4'}}
            # to_dict is {'field_map': {'1': '2', '3': '4'}}
            # So we need to replace the str keys with int keys in to_dict.
            to_dict[key] = to_dict[str(key)]
            del to_dict[str(key)]

        if key not in to_dict:
            continue

        if isinstance(value, dict):
            _merge_json_dicts(from_dict[key], to_dict[key])
        elif isinstance(value, list):
            for i, v in enumerate(value):
                if isinstance(v, dict):
                    _merge_json_dicts(v, to_dict[key][i])
                else:
                    to_dict[key][i] = v
        else:
            to_dict[key] = from_dict[key]
    return to_dict


class _Int64NumberJsonPrinter(json_format._Printer):
    _convert_int64_to_number = True

    def _RegularMessageToJsonObject(self, message, js):
        js = super()._RegularMessageToJsonObject(message, js)
        if self._convert_int64_to_number and message.DESCRIPTOR.extension_ranges:
            for field, _ in message.ListFields():
                # Older protobuf versions use unbracketed keys for repeated extensions,
                # allowing the original merge to convert their int64 fields.
                if field.is_extension and field.name in js:
                    return _merge_json_dicts(_mark_int64_fields(message), js)
        return js

    def _FieldToJsonObject(self, field, value):
        if field.is_extension:
            # Extension conversion depends on the JSON key used by the protobuf version.
            convert_int64_to_number = self._convert_int64_to_number
            self._convert_int64_to_number = False
            try:
                return super()._FieldToJsonObject(field, value)
            finally:
                self._convert_int64_to_number = convert_int64_to_number

        # Wrappers retained ProtoJSON's string encoding in the previous path.
        if (
            self._convert_int64_to_number
            and field.type in _PROTOBUF_INT64_FIELDS
            and field.containing_type.file.name != "google/protobuf/wrappers.proto"
        ):
            return int(value)
        return super()._FieldToJsonObject(field, value)

    def _AnyMessageToJsonObject(self, message):
        # Keep packed Any messages in ProtoJSON's standard int64 representation.
        convert_int64_to_number = self._convert_int64_to_number
        self._convert_int64_to_number = False
        try:
            return super()._AnyMessageToJsonObject(message)
        finally:
            self._convert_int64_to_number = convert_int64_to_number


def message_to_dict(message):
    """Return the same JSON object as the MLflow REST API, including numeric int64 fields."""
    global _USE_INT64_NUMBER_JSON_PRINTER

    if _USE_INT64_NUMBER_JSON_PRINTER:
        try:
            return _Int64NumberJsonPrinter(preserving_proto_field_name=True)._MessageToJsonObject(
                message
            )
        except Exception:
            _USE_INT64_NUMBER_JSON_PRINTER = False
            _logger.exception(
                "Optimized protobuf JSON serialization failed. Switching to public protobuf "
                "APIs for subsequent calls."
            )

    # Retain the original two-pass conversion if protobuf's private printer API changes.
    json_dict = MessageToDict(message, preserving_proto_field_name=True)
    return _merge_json_dicts(_mark_int64_fields(message), json_dict)


def message_to_json(
    message,
    *,
    pretty: bool = True,
    convert_int64_to_number: bool = True,
):
    """Converts a message to JSON, using snake_case for field names.

    If the optimized private protobuf printer fails, subsequent calls use public APIs.
    """
    json_dict = (
        message_to_dict(message)
        if convert_int64_to_number
        else MessageToDict(message, preserving_proto_field_name=True)
    )

    if pretty:
        return json.dumps(json_dict, indent=2)
    return json.dumps(json_dict, separators=(",", ":"))


def proto_timestamp_to_milliseconds(timestamp: str) -> int:
    """
    Converts a timestamp string (e.g. "2025-04-15T08:49:18.699Z") to milliseconds.
    """
    t = Timestamp()
    t.FromJsonString(timestamp)
    return t.ToMilliseconds()


def milliseconds_to_proto_timestamp(milliseconds: int) -> str:
    """
    Converts milliseconds to a timestamp string (e.g. "2025-04-15T08:49:18.699Z").
    """
    t = Timestamp()
    t.FromMilliseconds(milliseconds)
    return t.ToJsonString()


def proto_duration_to_milliseconds(duration: str) -> int:
    """
    Converts a duration string (e.g. "1.5s") to milliseconds.
    """
    d = Duration()
    d.FromJsonString(duration)
    return d.ToMilliseconds()


def milliseconds_to_proto_duration(milliseconds: int) -> str:
    """
    Converts milliseconds to a duration string (e.g. "1.5s").
    """
    d = Duration()
    d.FromMilliseconds(milliseconds)
    return d.ToJsonString()


def parse_dict(js_dict, message):
    """Parses a JSON dictionary into a message proto, ignoring unknown fields in the JSON."""
    ParseDict(js_dict=js_dict, message=message, ignore_unknown_fields=True)


def set_pb_value(proto: Value, value: Any):
    """
    DO NOT USE THIS FUNCTION. Preserved for backwards compatibility.

    Set a value to the google.protobuf.Value object.
    """
    if isinstance(value, dict):
        for key, val in value.items():
            set_pb_value(proto.struct_value.fields[key], val)
    elif isinstance(value, list):
        for val in value:
            pb = Value()
            set_pb_value(pb, val)
            proto.list_value.values.append(pb)
    elif isinstance(value, bool):
        proto.bool_value = value
    elif isinstance(value, (int, float)):
        proto.number_value = value
    elif isinstance(value, str):
        proto.string_value = value
    elif value is None:
        proto.null_value = NULL_VALUE

    else:
        raise ValueError(f"Unsupported value type: {type(value)}")


def parse_pb_value(proto: Value) -> Any | None:
    """
    DO NOT USE THIS FUNCTION. Preserved for backwards compatibility.

    Extract a value from the google.protobuf.Value object.
    """
    if proto.HasField("struct_value"):
        return {key: parse_pb_value(val) for key, val in proto.struct_value.fields.items()}
    elif proto.HasField("list_value"):
        return [parse_pb_value(val) for val in proto.list_value.values]
    elif proto.HasField("bool_value"):
        return proto.bool_value
    elif proto.HasField("number_value"):
        return proto.number_value
    elif proto.HasField("string_value"):
        return proto.string_value

    return None


class NumpyEncoder(JSONEncoder):
    """Special json encoder for numpy types.
    Note that some numpy types doesn't have native python equivalence,
    hence json.dumps will raise TypeError.
    In this case, you'll need to convert your numpy types into its closest python equivalence.
    """

    def try_convert(self, o):
        import numpy as np
        import pandas as pd

        def encode_binary(x):
            return base64.encodebytes(x).decode("ascii")

        if isinstance(o, np.ndarray):
            if o.dtype == object:
                return [self.try_convert(x)[0] for x in o.tolist()], True
            elif o.dtype == np.bytes_:
                return np.vectorize(encode_binary)(o), True
            else:
                return o.tolist(), True

        if isinstance(o, np.generic):
            return o.item(), True
        if isinstance(o, (bytes, bytearray)):
            return encode_binary(o), True
        if isinstance(o, np.datetime64):
            return np.datetime_as_string(o), True
        if isinstance(o, (pd.Timestamp, datetime.date, datetime.datetime, datetime.time)):
            return o.isoformat(), True
        if isinstance(o, pydantic.BaseModel):
            return o.model_dump(), True
        return o, False

    def default(self, o):
        res, converted = self.try_convert(o)
        if converted:
            return res
        else:
            return super().default(o)


class MlflowInvalidInputException(MlflowException):
    def __init__(self, message):
        super().__init__(f"Invalid input. {message}", error_code=BAD_REQUEST)


class MlflowFailedTypeConversion(MlflowInvalidInputException):
    def __init__(self, col_name, col_type, ex):
        super().__init__(
            message=f"Data is not compatible with model signature. "
            f"Failed to convert column {col_name} to type '{col_type}'. Error: '{ex!r}'"
        )


def _parse_boolean(value):
    # Accept the same values as `read_csv` with a bool dtype: true/false in any case, and numeric 1
    # and 0, such as `1` or `0.0`
    number = value
    if isinstance(value, str):
        if value.lower() == "true":
            return True
        if value.lower() == "false":
            return False
        try:
            number = float(value)
        except ValueError:
            number = None
    if number in (0, 1):
        return bool(number)
    raise ValueError(f"Invalid boolean value {value!r}")


def _cast_boolean_column(column):
    if column.dtype == bool:
        return column
    values = column.map(_parse_boolean, na_action="ignore").astype(object)
    # `astype(bool)` turns None into False and NaN into True. Keep missing values for schema
    # enforcement.
    return values if values.isna().any() else values.astype(bool)


def _validate_numeric_cast(source, result):
    """
    Check that casting the array `source` to the array `result` didn't truncate, wrap, or overflow
    a value. Rounding to the nearest float is allowed, since JSON has no float32 type.
    """
    import numpy as np

    if result.dtype.kind == "f":
        infinite = np.isinf(result)
        changed = np.zeros_like(infinite)
        # Strings such as "1e400" overflow even float64, so check that the text says infinity
        changed[infinite] = [
            "inf" not in x.lower() if isinstance(x, str) else not math.isinf(x)
            for x in source[infinite].tolist()
        ]
    elif result.dtype.kind == "i":
        info = np.iinfo(result.dtype)
        if source.dtype.kind in ("b", "i", "u"):
            changed = (source < info.min) | (source > info.max)
        else:
            # Python compares ints and floats exactly. Parse strings too, since numpy 1.x wraps
            # out-of-range ones.
            changed = np.array(
                [
                    (int(x) if isinstance(x, str) else x) != y
                    for x, y in zip(source.ravel().tolist(), result.ravel().tolist())
                ],
                dtype=bool,
            ).reshape(source.shape)
    else:
        return
    if changed.any():
        value = source[changed].tolist()[0]
        raise ValueError(f"Can not safely convert {value!r} to {result.dtype}")


def cast_df_types_according_to_schema(pdf, schema, build_object_df=None):
    """
    Cast the columns of `pdf` to the types in `schema`.

    Args:
        pdf: DataFrame to cast in place.
        schema: MLflow schema.
        build_object_df: Function that builds `pdf` with object columns holding the original JSON
            values. pandas infers float64 for a column that mixes integers and floats, which rounds
            large integers.

    Returns:
        pandas.DataFrame.
    """
    import numpy as np
    import pandas as pd

    from mlflow.models.utils import _enforce_array, _enforce_map, _enforce_object
    from mlflow.types.schema import AnyType, Array, DataType, Map, Object

    actual_cols = set(pdf.columns)
    if schema.has_input_names():
        dtype_list = zip(schema.input_names(), schema.input_types())
    elif schema.is_tensor_spec() and len(schema.input_types()) == 1:
        dtype_list = zip(actual_cols, [schema.input_types()[0] for _ in actual_cols])
    else:
        n = min(len(schema.input_types()), len(pdf.columns))
        dtype_list = zip(pdf.columns[:n], schema.input_types()[:n])
    required_input_names = set(schema.required_input_names())
    object_df = None

    for col_name, col_type_spec in dtype_list:
        if isinstance(col_type_spec, DataType):
            col_type = col_type_spec.to_pandas()
        else:
            col_type = col_type_spec
        if col_name in actual_cols:
            required = col_name in required_input_names
            try:
                if isinstance(col_type_spec, DataType) and col_type_spec == DataType.binary:
                    # NB: We expect binary data to be passed base64 encoded
                    pdf[col_name] = pdf[col_name].map(
                        lambda x: base64.decodebytes(bytes(x, "utf8"))
                    )
                elif col_type == np.dtype(bytes):
                    pdf[col_name] = pdf[col_name].map(lambda x: bytes(x, "utf8"))
                elif schema.is_tensor_spec() and isinstance(pdf[col_name].iloc[0], list):
                    # For dataframe with multidimensional column, it contains
                    # list type values, we cannot convert
                    # its type by `astype`, skip conversion.
                    # The conversion will be done in `_enforce_schema` while
                    # `PyFuncModel.predict` being called.
                    pass
                elif isinstance(col_type_spec, Array):
                    pdf[col_name] = pdf[col_name].map(
                        lambda x: _enforce_array(x, col_type_spec, required=required)
                    )
                elif isinstance(col_type_spec, Object):
                    pdf[col_name] = pdf[col_name].map(
                        lambda x: _enforce_object(x, col_type_spec, required=required)
                    )
                elif isinstance(col_type_spec, Map):
                    pdf[col_name] = pdf[col_name].map(
                        lambda x: _enforce_map(x, col_type_spec, required=required)
                    )
                elif isinstance(col_type_spec, AnyType):
                    pass
                elif (
                    not required
                    and schema.has_input_names()
                    and col_type_spec in (DataType.integer, DataType.long)
                    and pdf[col_name].dtype == np.float64
                    and pdf[col_name].hasnans
                ):
                    # NumPy integer dtypes cannot hold NaN. Keep the floats so schema
                    # enforcement can validate the non-missing values before prediction.
                    continue
                elif col_type_spec == DataType.boolean:
                    pdf[col_name] = _cast_boolean_column(pdf[col_name])
                elif isinstance(col_type_spec, DataType) and col_type_spec == DataType.datetime:
                    parsed = pd.to_datetime(pdf[col_name])
                    # pandas 3 parses to microseconds by default, but `DataType.datetime` is
                    # nanoseconds. `.dt.unit` is absent before pandas 2, which is always
                    # nanoseconds.
                    if pd.api.types.is_datetime64_any_dtype(parsed) and (
                        getattr(parsed.dt, "unit", "ns") != "ns"
                    ):
                        parsed = parsed.dt.as_unit("ns")
                    pdf[col_name] = parsed
                else:
                    # In pandas 3.0+, string columns with NaN are inferred as StringDtype
                    # instead of object. Skip casting StringDtype to object/numpy str as they
                    # are compatible; casting would downgrade StringDtype back to object.
                    if (
                        col_type == object
                        or (isinstance(col_type, np.dtype) and col_type.kind == "U")
                    ) and isinstance(pdf[col_name].dtype, pd.StringDtype):
                        continue
                    source = pdf[col_name]
                    if build_object_df and col_type_spec in (DataType.integer, DataType.long):
                        values = source.to_numpy()
                        if values.dtype == np.float64 and not np.isnan(values).any():
                            if object_df is None:
                                object_df = build_object_df()
                            source = object_df[col_name]
                    casted = source.astype(col_type)
                    if isinstance(col_type_spec, DataType):
                        _validate_numeric_cast(source.to_numpy(), casted.to_numpy())
                    pdf[col_name] = casted
            except Exception as ex:
                raise MlflowFailedTypeConversion(col_name, col_type, ex)
    return pdf


def dataframe_from_parsed_json(decoded_input, pandas_orient, schema=None):
    """Convert parsed json into pandas.DataFrame. If schema is provided this methods will attempt to
    cast data types according to the schema. This include base64 decoding for binary columns.

    Args:
        decoded_input: Parsed json - either a list or a dictionary.
        pandas_orient: pandas data frame convention used to store the data.
        schema: MLflow schema used when parsing the data.

    Returns:
        pandas.DataFrame.
    """
    import pandas as pd

    if pandas_orient == "records":
        if not isinstance(decoded_input, list):
            if isinstance(decoded_input, dict):
                typemessage = "dictionary"
            else:
                typemessage = f"type {type(decoded_input)}"
            raise MlflowInvalidInputException(
                f"Dataframe records format must be a list of records. Got {typemessage}."
            )
        build_df = partial(pd.DataFrame, data=decoded_input)
        try:
            pdf = build_df()
        except Exception as ex:
            raise MlflowInvalidInputException(
                f"Provided dataframe_records field is not a valid dataframe representation in "
                f"'records' format. Error: '{ex}'"
            )
    elif pandas_orient == "split":
        if not isinstance(decoded_input, dict):
            if isinstance(decoded_input, list):
                typemessage = "list"
            else:
                typemessage = f"type {type(decoded_input)}"
            raise MlflowInvalidInputException(
                f"Dataframe split format must be a dictionary. Got {typemessage}."
            )
        keys = set(decoded_input.keys())
        missing_data = "data" not in keys
        extra_keys = keys.difference({"columns", "data", "index"})
        if missing_data or extra_keys:
            raise MlflowInvalidInputException(
                f"Dataframe split format must have 'data' field and optionally 'columns' "
                f"and 'index' fields. Got {keys}.'"
            )
        build_df = partial(
            pd.DataFrame,
            index=decoded_input.get("index"),
            columns=decoded_input.get("columns"),
            data=decoded_input["data"],
        )
        try:
            pdf = build_df()
        except Exception as ex:
            raise MlflowInvalidInputException(
                f"Provided dataframe_split field is not a valid dataframe representation in "
                f"'split' format. Error: '{ex}'"
            )
    if schema is not None:
        pdf = cast_df_types_according_to_schema(pdf, schema, partial(build_df, dtype=object))
    return pdf


def dataframe_from_raw_json(path_or_str, schema=None, pandas_orient: str = "split"):
    """Parse raw json into a pandas.Dataframe.

    If schema is provided this methods will attempt to cast data types according to the schema. This
    include base64 decoding for binary columns.

    Args:
        path_or_str: Path to a json file or a json string.
        schema: MLflow schema used when parsing the data.
        pandas_orient: pandas data frame convention used to store the data.

    Returns:
        pandas.DataFrame.
    """
    if os.path.exists(path_or_str):
        with open(path_or_str) as f:
            parsed_json = json.load(f)
    else:
        parsed_json = json.loads(path_or_str)

    return dataframe_from_parsed_json(parsed_json, pandas_orient, schema)


def _get_jsonable_obj(data, pandas_orient="records"):
    """Attempt to make the data json-able via standard library.

    Look for some commonly used types that are not jsonable and convert them into json-able ones.
    Unknown data types are returned as is.

    Args:
        data: Data to be converted, works with pandas and numpy, rest will be returned as is.
        pandas_orient: If `data` is a Pandas DataFrame, it will be converted to a JSON
            dictionary using this Pandas serialization orientation.
    """
    import numpy as np
    import pandas as pd

    if isinstance(data, np.ndarray):
        return data.tolist()
    if isinstance(data, pd.DataFrame):
        return data.to_dict(orient=pandas_orient)
    if isinstance(data, pd.Series):
        return pd.DataFrame(data).to_dict(orient=pandas_orient)
    else:  # by default just return whatever this is and hope for the best
        return data


def convert_data_type(data, spec):
    """
    Convert input data to the type specified in the spec.

    Args:
        data: Input data.
        spec: ColSpec or TensorSpec.
    """
    import numpy as np

    from mlflow.models.utils import _enforce_array, _enforce_map, _enforce_object
    from mlflow.types.schema import AnyType, Array, ColSpec, DataType, Map, Object, TensorSpec

    try:
        if spec is None:
            return np.array(data)
        if isinstance(spec, TensorSpec):
            return np.array(data, dtype=spec.type)
        if isinstance(spec, ColSpec):
            if isinstance(spec.type, DataType):
                # numpy turns None into False for booleans and into "None" for strings and
                # bytes. Keep missing values as is and let schema enforcement handle them.
                if spec.type in (DataType.boolean, DataType.string, DataType.binary):
                    if data is None:
                        return None
                    if isinstance(data, list) and any(x is None for x in data):
                        if all(np.isscalar(x) for x in data if x is not None):
                            return np.array(
                                [x if x is None else convert_data_type(x, spec) for x in data],
                                dtype=object,
                            )
                values = data if isinstance(data, (list, np.ndarray)) else [data]
                result = np.array(values, spec.type.to_numpy())
                if spec.type not in (
                    DataType.boolean,
                    DataType.integer,
                    DataType.long,
                    DataType.float,
                    DataType.double,
                ):
                    return result if values is data else result[0]
                # `parse_instances_data` converts one cell at a time, so check plain numbers without
                # building another array
                if isinstance(data, (int, float)):
                    value = result[0].item()
                    is_safe = math.isfinite(value) if result.dtype.kind == "f" else value == data
                    if is_safe:
                        return result[0]
                source = np.asarray(values)
                if source.dtype.kind not in ("b", "i", "u", result.dtype.kind):
                    # numpy turns mixed values such as `[1.5, "2"]` into strings, and rounds large
                    # integers in lists such as `[2**63 - 1, 1.0]` to floats
                    source = np.array(values, dtype=object)
                if spec.type == DataType.boolean and source.dtype != bool:
                    parsed = [_parse_boolean(x) for x in source.ravel().tolist()]
                    result = np.array(parsed, dtype=bool).reshape(source.shape)
                else:
                    _validate_numeric_cast(source, result)
                return result if values is data else result[0]
            elif isinstance(spec.type, Array):
                # convert to numpy array for backwards compatibility
                return np.array(_enforce_array(data, spec.type, required=spec.required))
            elif isinstance(spec.type, Object):
                return _enforce_object(data, spec.type, required=spec.required)
            elif isinstance(spec.type, Map):
                return _enforce_map(data, spec.type, required=spec.required)
            elif isinstance(spec.type, AnyType):
                return data
    except MlflowException as e:
        raise MlflowInvalidInputException(e.message)
    except Exception as ex:
        raise MlflowInvalidInputException(f"{ex}")

    raise MlflowInvalidInputException(
        f"Failed to convert data type for data `{data}` with spec `{spec}`."
    )


def _is_positional_rows(input_data, schema) -> bool:
    from mlflow.types.schema import ColSpec

    width = len(schema.inputs)
    return (
        width > 0
        and all(
            isinstance(spec, ColSpec) and type(spec.name) is int and spec.name == i
            for i, spec in enumerate(schema.inputs)
        )
        and isinstance(input_data, list)
        and len(input_data) > 0
        and all(isinstance(row, list) and len(row) == width for row in input_data)
    )


def _cast_schema_type(input_data, schema=None):
    import numpy as np

    input_data = deepcopy(input_data)
    # spec_name -> spec mapping
    types_dict = schema.input_dict() if schema and schema.has_input_names() else {}
    if schema is not None:
        if _is_positional_rows(input_data, schema):
            # Rows of a positional schema (columns named 0, 1, ..., as inferred from a list of
            # lists such as `[[1, 0.5], [2, 0.75]]`) are cast column by column so that each
            # value gets its own column's type.
            input_data = {
                spec.name: [row[i] for row in input_data] for i, spec in enumerate(schema.inputs)
            }
        elif (
            len(types_dict) == 1
            and isinstance(input_data, list)
            and not any(isinstance(x, dict) for x in input_data)
        ):
            # for data with a single column (not List[Dict]), match input with column
            input_data = {next(iter(types_dict)): input_data}
        # Un-named schema should only contain a single column or a single value
        elif not schema.has_input_names() and not (
            isinstance(input_data, list) or np.isscalar(input_data)
        ):
            raise MlflowInvalidInputException(
                "Failed to parse input data. This model contains an un-named "
                " model signature which expects a single n-dimensional array or "
                "a single value as input, however, an input of type "
                f"{type(input_data)} was found."
            )
    if isinstance(input_data, dict):
        # each key corresponds to a column, values should be
        # checked against the schema
        input_data = {
            col: convert_data_type(data, types_dict.get(col)) for col, data in input_data.items()
        }
    elif isinstance(input_data, list):
        # List of dictionaries of column_name -> value mapping
        # List[Dict] must correspond to a schema with named columns
        if all(isinstance(x, dict) for x in input_data):
            input_data = [
                {col: convert_data_type(value, types_dict.get(col)) for col, value in data.items()}
                for data in input_data
            ]
        # List of values
        else:
            spec = schema.inputs[0] if schema else None
            input_data = convert_data_type(input_data, spec)
    else:
        spec = schema.inputs[0] if schema else None
        try:
            input_data = convert_data_type(input_data, spec)
        except Exception as e:
            raise MlflowInvalidInputException(
                f"Failed to convert data `{input_data}` to type `{spec}` defined "
                "in the model signature."
            ) from e
    return input_data


def parse_instances_data(data, schema=None):
    import numpy as np

    from mlflow.types.schema import Array

    if "instances" not in data:
        raise MlflowInvalidInputException("Expecting data to have `instances` as key.")
    data = data["instances"]
    # List[Dict]
    if isinstance(data, list) and len(data) > 0 and isinstance(data[0], dict):
        # convert items to column format (map column/input name to tensor)
        data_dict = defaultdict(list)
        types_dict = schema.input_dict() if schema and schema.has_input_names() else {}
        for item in data:
            for col, v in item.items():
                data_dict[col].append(convert_data_type(v, types_dict.get(col)))
        # convert to numpy array for backwards compatibility
        data = {col: np.array(v) for col, v in data_dict.items()}
    else:
        data = _cast_schema_type(data, schema)

    # Sanity check inputted data. This check will only be applied
    # when the row-format `instances` is used since it requires
    # same 0-th dimension for all items.
    if isinstance(data, dict):
        # ensure all columns have the same number of items
        # Only check the data when it's a list or numpy array
        check_data = {k: v for k, v in data.items() if isinstance(v, (list, np.ndarray))}
        if schema and schema.has_input_names():
            # Only check required columns
            required_cols = schema.required_input_names()
            # For Array schema we should not check the length of the data matching
            check_cols = {
                col for col, spec in schema.input_dict().items() if not isinstance(spec.type, Array)
            }
            check_cols = list(set(required_cols) & check_cols & set(check_data.keys()))
        else:
            check_cols = list(check_data.keys())

        if check_cols:
            expected_len = len(check_data[check_cols[0]])
            if not all(len(check_data[col]) == expected_len for col in check_cols[1:]):
                raise MlflowInvalidInputException(
                    "The length of values for each input/column name are not the same"
                )
    return data


# TODO: Reuse this function for `inputs` key data parsing in serving, and
# add `convert_to_numpy` param to avoid converting data to numpy arrays for
# genAI flavors.
def parse_inputs_data(inputs_data_or_path, schema=None):
    """
    Helper function to cast inputs_data based on the schema.
    Inputs data must be able to pass to the model for pyfunc predict directly.

    Args:
        inputs_data_or_path: A json-serializable object or path to a json file
        schema: data schema to cast to. Be of type `mlflow.types.Schema`.
    """
    if isinstance(inputs_data_or_path, str) and os.path.exists(inputs_data_or_path):
        with open(inputs_data_or_path) as handle:
            inputs_data = json.load(handle)
    else:
        inputs_data = inputs_data_or_path
    return _cast_schema_type(inputs_data, schema)


def parse_tf_serving_input(inp_dict, schema=None):
    """
    Args:
        inp_dict: A dict deserialized from a JSON string formatted as described in TF's
            serving API doc
            (https://www.tensorflow.org/tfx/serving/api_rest#request_format_2)
        schema: MLflow schema used when parsing the data.
    """

    if "signature_name" in inp_dict:
        raise MlflowInvalidInputException('"signature_name" parameter is currently not supported')

    if not (list(inp_dict.keys()) == ["instances"] or list(inp_dict.keys()) == ["inputs"]):
        raise MlflowInvalidInputException(
            'One of "instances" and "inputs" must be specified (not both or any other keys).'
            f"Received: {list(inp_dict.keys())}"
        )

    # Read the JSON
    try:
        # objects & arrays schema for List[Dict] and Dict[List] are different
        # so the conversion for `instances` below changes the schema.
        # e.g.
        # [{"col1": 1, "col2": 2}, {"col1": 3, "col2": 4}] -> {"col1": [1, 3], "col2": [2, 4]}
        # Schema([ColSpec(long, "col1"), ColSpec(long, "col2")]) ->
        # Schema([ColSpec(Array(long), "col1"), ColSpec(Array(long), "col2")])
        # To avoid this, we shouldn't use `instances` for such data.
        if "instances" in inp_dict:
            return parse_instances_data(inp_dict, schema)
        else:
            # items already in column format, convert values to tensor
            return _cast_schema_type(inp_dict["inputs"], schema)
    except MlflowException as e:
        raise e
    except Exception as e:
        # Add error into message to provide details for serving usage
        raise MlflowInvalidInputException(
            f"Ensure that the input is a valid JSON-formatted string.\nError: {e!r}"
        ) from e


# Reference: https://stackoverflow.com/a/12126976
class _CustomJsonEncoder(json.JSONEncoder):
    def default(self, o):
        import numpy as np
        import pandas as pd

        if isinstance(o, (datetime.datetime, datetime.date, datetime.time, pd.Timestamp)):
            return o.isoformat()

        if isinstance(o, np.ndarray):
            return o.tolist()

        return super().default(o)


def get_jsonable_input(name, data):
    import numpy as np

    if isinstance(data, np.ndarray):
        return data.tolist()
    else:
        raise MlflowException(f"Incompatible input type:{type(data)} for input {name}.")


def dump_input_data(data, inputs_key="inputs", params: dict[str, Any] | None = None):
    """
    Args:
        data: Input data.
        inputs_key: Key to represent data in the request payload.
        params: Additional parameters to pass to the model for inference.
    """
    import numpy as np
    import pandas as pd

    # Convert scipy data to numpy array
    if importlib.util.find_spec("scipy.sparse"):
        from scipy.sparse import csc_matrix, csr_matrix

        if isinstance(data, (csc_matrix, csr_matrix)):
            data = data.toarray()

    if isinstance(data, pd.DataFrame):
        post_data = {"dataframe_split": data.to_dict(orient="split")}
    elif isinstance(data, dict):
        post_data = {inputs_key: {k: get_jsonable_input(k, v) for k, v in data.items()}}
    elif isinstance(data, np.ndarray):
        post_data = {inputs_key: data.tolist()}
    elif isinstance(data, list):
        post_data = {inputs_key: data}
    else:
        post_data = data

    if params is not None:
        if not isinstance(params, dict):
            raise MlflowException(
                f"Params must be a dictionary. Got type '{type(params).__name__}'."
            )
        # if post_data is not dictionary, params should be included in post_data directly
        if isinstance(post_data, dict):
            post_data["params"] = params

    if not isinstance(post_data, str):
        post_data = json.dumps(post_data, cls=_CustomJsonEncoder)

    return post_data
