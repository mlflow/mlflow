"""
Scoring server for python model format.
The passed int model is expected to have function:
   predict(pandas.Dataframe) -> pandas.DataFrame

Input, expected in text/csv or application/json format,
is parsed into pandas.DataFrame and passed to the model.

Defines four endpoints:
    /ping used for health check
    /health (same as /ping)
    /version used for getting the mlflow version
    /invocations used for scoring
"""

import asyncio
import inspect
import json
import logging
import os
import shlex
import sys
from decimal import Decimal, InvalidOperation
from functools import partial, wraps
from typing import Any, NamedTuple

from mlflow.environment_variables import (
    _MLFLOW_IS_IN_SERVING_ENVIRONMENT,
    MLFLOW_SCORING_SERVER_REQUEST_TIMEOUT,
)

# NB: We need to be careful what we import form mlflow here. Scoring server is used from within
# model's conda environment. The version of mlflow doing the serving (outside) and the version of
# mlflow in the model's conda environment (inside) can differ. We should therefore keep mlflow
# dependencies to the minimum here.
# ALl of the mlflow dependencies below need to be backwards compatible.
from mlflow.exceptions import MlflowException
from mlflow.pyfunc.model import _log_warning_if_params_not_in_predict_signature
from mlflow.types import DataType, ParamSchema, Schema
from mlflow.utils import reraise
from mlflow.utils.file_utils import path_to_local_file_uri
from mlflow.utils.proto_json_utils import (
    MlflowInvalidInputException,
    NumpyEncoder,
    _get_jsonable_obj,
    dataframe_from_parsed_json,
    parse_tf_serving_input,
)
from mlflow.version import VERSION

try:
    from mlflow.pyfunc import PyFuncModel, load_model
except ImportError:
    from mlflow.pyfunc import load_pyfunc as load_model
from io import BytesIO, StringIO

from mlflow.protos.databricks_pb2 import BAD_REQUEST, INVALID_PARAMETER_VALUE
from mlflow.pyfunc.utils.serving_data_parser import is_unified_llm_input

_SERVER_MODEL_PATH = "__pyfunc_model_path__"
SERVING_MODEL_CONFIG = "SERVING_MODEL_CONFIG"

CONTENT_TYPE_CSV = "text/csv"
CONTENT_TYPE_JSON = "application/json"
CONTENT_TYPE_PARQUET = "application/vnd.apache.parquet"

CONTENT_TYPES = [
    CONTENT_TYPE_CSV,
    CONTENT_TYPE_JSON,
    CONTENT_TYPE_PARQUET,
]

_logger = logging.getLogger(__name__)

DF_RECORDS = "dataframe_records"
DF_SPLIT = "dataframe_split"
INSTANCES = "instances"
INPUTS = "inputs"

SUPPORTED_FORMATS = {DF_RECORDS, DF_SPLIT, INSTANCES, INPUTS}
SERVING_PARAMS_KEY = "params"

REQUIRED_INPUT_FORMAT = (
    f"The input must be a JSON dictionary with exactly one of the input fields {SUPPORTED_FORMATS}"
)
SCORING_PROTOCOL_CHANGE_INFO = (
    "IMPORTANT: The MLflow Model scoring protocol has changed in MLflow version 2.0. If you are"
    " seeing this error, you are likely using an outdated scoring request format. To resolve the"
    " error, either update your request format or adjust your MLflow Model's requirements file to"
    " specify an older version of MLflow (for example, change the 'mlflow' requirement specifier"
    " to 'mlflow==1.30.0'). If you are making a request using the MLflow client"
    " (e.g. via `mlflow.pyfunc.spark_udf()`), upgrade your MLflow client to a version >= 2.0 in"
    " order to use the new request format. For more information about the updated MLflow"
    " Model scoring protocol in MLflow 2.0, see"
    " https://mlflow.org/docs/latest/models.html#deploy-mlflow-models."
)


def load_model_with_mlflow_config(model_uri):
    extra_kwargs = {}
    if model_config_json := os.environ.get(SERVING_MODEL_CONFIG):
        extra_kwargs["model_config"] = json.loads(model_config_json)

    return load_model(model_uri, **extra_kwargs)


def _decode_json_input(json_input):
    """
    Args:
        json_input: A JSON-formatted string representation of TF serving input or a Pandas
                    DataFrame, or a stream containing such a string representation.

    Returns:
        A dictionary representation of the JSON input.
    """
    if isinstance(json_input, dict):
        return json_input

    try:
        decoded_input = json.loads(json_input)
    except (json.decoder.JSONDecodeError, UnicodeDecodeError) as ex:
        # json.loads() decodes bytes before parsing them, so a payload that is
        # not valid UTF-8 raises UnicodeDecodeError rather than JSONDecodeError.
        raise MlflowInvalidInputException(
            "Ensure that input is a valid JSON formatted string. "
            f"Error: '{ex!r}'\nInput: \n{json_input}\n"
        ) from ex

    if isinstance(decoded_input, dict):
        return decoded_input
    if isinstance(decoded_input, list):
        raise MlflowInvalidInputException(f"{REQUIRED_INPUT_FORMAT}. Received a list.")

    raise MlflowInvalidInputException(
        f"{REQUIRED_INPUT_FORMAT}. Received unexpected input type '{type(decoded_input)}."
    )


def _split_data_and_params_for_llm_input(json_input, param_schema: ParamSchema | None):
    data = {}
    params = {}
    schema_params = {param.name for param in param_schema.params} if param_schema else {}

    for key, value in json_input.items():
        # if the model defines a param schema, then we can add
        # it to the params dict. otherwise, add it to the data
        # dict to prevent it from being ignored at inference time
        if key in schema_params:
            params[key] = value
        else:
            data[key] = value

    return data, params


def _split_data_and_params(json_input):
    input_dict = _decode_json_input(json_input)
    data = {k: v for k, v in input_dict.items() if k in SUPPORTED_FORMATS}
    params = input_dict.pop(SERVING_PARAMS_KEY, None)
    return data, params


def infer_and_parse_data(data, schema: Schema = None):
    """
    Args:
        data: A dictionary representation of TF serving input or a Pandas
            DataFrame, or a stream containing such a string representation.
        schema: Optional schema specification to be used during parsing.
    """

    format_keys = set(data.keys()).intersection(SUPPORTED_FORMATS)
    if len(format_keys) != 1:
        message = f"Received dictionary with input fields: {list(data.keys())}"
        raise MlflowException(
            message=f"{REQUIRED_INPUT_FORMAT}. {message}. {SCORING_PROTOCOL_CHANGE_INFO}",
            error_code=BAD_REQUEST,
        )
    input_format = format_keys.pop()
    if input_format in (INSTANCES, INPUTS):
        return parse_tf_serving_input(data, schema=schema)

    if input_format in (DF_SPLIT, DF_RECORDS):
        pandas_orient = input_format[10:]  # skip the dataframe_ prefix
        return dataframe_from_parsed_json(
            data[input_format], pandas_orient=pandas_orient, schema=schema
        )


def _parse_csv_bool_value(value):
    if not isinstance(value, str):
        # A blank cell, which `read_csv` reads as NaN
        return value
    # Match case-insensitively, as `read_csv` with a bool dtype does
    if value.lower() == "true":
        return True
    if value.lower() == "false":
        return False
    # `read_csv` with a bool dtype also accepts numeric 1 and 0, such as `1` or `0.0`
    try:
        number = float(value)
    except ValueError:
        number = None
    if number in (0, 1):
        return bool(number)
    raise ValueError(f"Invalid boolean value {value!r}")


def _parse_csv_bool_column(column):
    values = column.map(_parse_csv_bool_value).astype(object)
    if values.isna().any():
        # Keep blanks as missing values in an object column, which schema enforcement passes
        # through unchanged rather than casting NaN to True
        return values
    return values.astype(bool)


def _parse_csv_integer(value, dtype):
    """
    Parse CSV text exactly as an integer of `dtype`, accepting integral decimals such as `1.0`.
    """
    import numpy as np

    if not isinstance(value, str):
        raise ValueError("Integer columns cannot hold missing values")
    try:
        number = Decimal(value)
    except InvalidOperation:
        raise ValueError(f"Invalid integer value {value!r}") from None
    if not number.is_finite():
        raise ValueError(f"Invalid integer value {value!r}")
    # Check the range before `int()`, which would expand a short token such as `1e999999999`
    # into a huge integer
    info = np.iinfo(dtype)
    if not info.min <= number <= info.max:
        raise ValueError(f"Value {value!r} is out of range for {dtype}")
    if number != number.to_integral_value():
        raise ValueError(f"Invalid integer value {value!r}")
    return int(number)


def _cast_csv_integers(numbers, dtype):
    import numpy as np

    info = np.iinfo(dtype)
    if not numbers.empty and (int(numbers.min()) < info.min or int(numbers.max()) > info.max):
        raise ValueError(f"Column {numbers.name!r} has values out of range for {dtype}")
    return numbers.astype(dtype)


def _check_csv_float(text, result, dtype):
    """
    Check that `result`, the float `dtype` value parsed from the CSV `text`, didn't overflow
    and didn't round a whole number. A whole number in any notation, such as `9007199254740993`
    or `9.007199254740993e15`, must be held exactly, unless it is written as a float (with a
    decimal point or exponent) the way `result` itself prints, as in `DataFrame.to_csv` output
    like `8.011182072309089e+17`. Fractions such as `0.1` round to the nearest float.
    """
    import numpy as np

    if text == str(result):
        return
    number = Decimal(text)
    if not number.is_finite():
        return
    if not np.isfinite(result):
        raise ValueError(f"Value {text!r} is out of range for {dtype}")
    is_integer_token = text.strip().lstrip("+-").isdecimal()
    if (
        number == number.to_integral_value()
        and Decimal(float(result)) != number
        and (is_integer_token or Decimal(str(result)) != number)
    ):
        raise ValueError(f"Value {text!r} cannot be represented exactly as {dtype}")


def _float_exact_integer_limit(dtype):
    import numpy as np

    # Below 2 ** (mantissa bits + 1), a float dtype holds every whole number exactly and
    # cannot overflow
    return 2.0 ** (np.finfo(dtype).nmant + 1)


def _convert_csv_numeric_column(column, dtype):
    """
    Convert a column as `read_csv` parsed it, with an inferred dtype for an integer `dtype` and
    float64 for a float `dtype`. Returns None if the column has values `read_csv` may have
    altered, which must be parsed from their text by `_parse_csv_numeric_text_column`.
    """
    if dtype.kind in "iu":
        if column.dtype.kind == "f" and column.isna().any():
            # Integer dtypes cannot hold missing values. Return floats, which schema enforcement
            # rejects with a hint about missing values
            return column
        if column.dtype.kind in "iu":
            return _cast_csv_integers(column, dtype)
        # Decimals such as `1.0` are parsed as floats, which round large integers
        return None
    if column.dtype.kind != "f" or (column.abs() >= _float_exact_integer_limit(dtype)).any():
        return None
    return column.astype(dtype)


def _parse_csv_numeric_text_column(column, dtype):
    """Parse a numeric column from its CSV text, checking each value `dtype` may not hold."""
    import numpy as np

    if dtype.kind in "iu":
        return column.map(partial(_parse_csv_integer, dtype=dtype)).astype(dtype)
    # Parse each value from its own text, so `-0` keeps its sign
    values = column.astype("float64")
    with np.errstate(over="ignore"):
        result = values.astype(dtype)
    texts = column.to_numpy()
    results = result.to_numpy()
    for i in np.flatnonzero(values.abs().to_numpy() >= _float_exact_integer_limit(dtype)):
        _check_csv_float(texts[i], results[i], dtype)
    return result


def _convert_csv_numeric_columns(df, numeric_dtypes, read_csv_text):
    """
    Convert numeric columns of `df` to their schema dtypes. Passing those dtypes to `read_csv`
    silently wraps out-of-range integers and rounds large whole numbers, so `df` holds them as
    `read_csv` parsed them. Ordinary values are converted directly, and columns with values
    `read_csv` may have altered are re-read as text with `read_csv_text` and parsed exactly.
    """
    text_columns = []
    for name, dtype in numeric_dtypes.items():
        converted = _convert_csv_numeric_column(df[name], dtype)
        if converted is None:
            text_columns.append(name)
        else:
            df[name] = converted
    if text_columns:
        texts = read_csv_text()
        for name in text_columns:
            df[name] = _parse_csv_numeric_text_column(texts[name], numeric_dtypes[name])
    return df


def parse_csv_input(csv_input, schema: Schema = None):
    """
    Args:
        csv_input: A CSV-formatted string representation of a Pandas DataFrame, or a stream
                   containing such a string representation.
        schema: Optional schema specification to be used during parsing.
    """
    import pandas as pd

    try:
        if schema is None:
            return pd.read_csv(csv_input)

        # Numeric columns may need a second read as text, so buffer a stream that can't seek
        if hasattr(csv_input, "read") and not getattr(csv_input, "seekable", lambda: False)():
            content = csv_input.read()
            csv_input = StringIO(content) if isinstance(content, str) else BytesIO(content)
        start = csv_input.tell() if hasattr(csv_input, "read") else None

        def read_csv_text():
            if start is not None:
                csv_input.seek(start)
            return pd.read_csv(csv_input, dtype=str)

        if schema.is_tensor_spec():
            # Tensor-based schemas have no pandas dtypes. Schema enforcement casts named inputs
            # and single columns, but checks a multi-column frame for an unnamed input without
            # casting, so convert the columns of a `(-1, N)` input with N > 1 to its dtype here.
            # Numeric columns are parsed as float64 or int64, so float dtypes wider than float64,
            # such as `longdouble`, are left out rather than losing precision and range
            tensor_spec = schema.inputs[0]
            dtype = tensor_spec.type
            if (
                schema.has_input_names()
                or dtype.kind not in "biuf"
                or dtype.itemsize > 8
                or len(tensor_spec.shape) != 2
                or tensor_spec.shape[1] < 2
            ):
                return pd.read_csv(csv_input)
            if dtype.kind == "b":
                df = pd.read_csv(csv_input, dtype=str)
                for name in df.columns:
                    df[name] = _parse_csv_bool_column(df[name])
                return df
            df = pd.read_csv(csv_input, dtype="float64" if dtype.kind == "f" else None)
            return _convert_csv_numeric_columns(df, dict.fromkeys(df.columns, dtype), read_csv_text)
        else:
            # Only primitive types map to pandas dtypes. Leave other columns, such as Array,
            # Object, and AnyType, to pandas inference and schema enforcement
            dtypes = {
                name: spec.type.to_pandas()
                for name, spec in zip(schema.input_names(), schema.inputs)
                if isinstance(spec.type, DataType)
            }
            # Only string columns are read with their dtype. The others are converted
            # afterwards:
            # - `read_csv` rejects datetime dtypes, so datetime columns are read as strings and
            #   converted with `astype`, the conversion schema enforcement applies to string
            #   columns. Unlike `pd.to_datetime` on the JSON path, it parses each value
            #   separately, so a column can mix formats such as `2024-01-01 10:00:00` and
            #   `2024-01-03T00:00:00`.
            # - `read_csv` with a bool dtype rejects blank cells, so boolean columns are read
            #   as strings and converted by `_parse_csv_bool_column`.
            # - Numeric columns are converted by `_convert_csv_numeric_columns`.
            datetime_dtype = DataType.datetime.to_pandas()
            bool_dtype = DataType.boolean.to_pandas()
            read_dtypes = {}
            converters = {}
            numeric_dtypes = {}
            for name, dtype in dtypes.items():
                if dtype == datetime_dtype:
                    read_dtypes[name] = str
                    converters[name] = lambda column: column.astype(datetime_dtype)
                elif dtype == bool_dtype:
                    read_dtypes[name] = str
                    converters[name] = _parse_csv_bool_column
                elif getattr(dtype, "kind", None) in ("i", "u", "f"):
                    numeric_dtypes[name] = dtype
                    if dtype.kind == "f":
                        read_dtypes[name] = "float64"
                else:
                    read_dtypes[name] = dtype
            df = pd.read_csv(csv_input, dtype=read_dtypes)

            def column_label(name):
                # Unnamed schemas key `dtypes` by column position, while CSV labels are strings
                if not schema.has_input_names():
                    return df.columns[name] if name < len(df.columns) else None
                return name if name in df.columns else None

            for name, convert in converters.items():
                if (label := column_label(name)) is not None:
                    df[label] = convert(df[label])
            numeric_labels = {
                label: dtype
                for name, dtype in numeric_dtypes.items()
                if (label := column_label(name)) is not None
            }
            return _convert_csv_numeric_columns(df, numeric_labels, read_csv_text)
    except Exception as e:
        _handle_serving_error(
            error_message=(
                "Failed to parse input as a Pandas DataFrame. Ensure that the input is"
                " a valid CSV-formatted Pandas DataFrame produced using the"
                f" `pandas.DataFrame.to_csv()` method. Error: '{e}'"
            ),
            error_code=BAD_REQUEST,
            log_level=logging.WARNING,
        )


def parse_parquet_input(parquet_input):
    """
    Args:
        parquet_input: A Parquet BinaryIO stream containing a representation of a Pandas DataFrame,
                       or a Parquet file path containing such a representation.
    """
    import pandas as pd

    try:
        return pd.read_parquet(parquet_input)
    except Exception as e:
        _handle_serving_error(
            error_message=(
                "Failed to parse input as a Pandas DataFrame. Ensure that the input is"
                " a valid Parquet Pandas DataFrame produced using the"
                f" `pandas.DataFrame.to_parquet()` method. Error: '{e}'"
            ),
            error_code=BAD_REQUEST,
            log_level=logging.WARNING,
        )


def unwrapped_predictions_to_json(raw_predictions, output):
    predictions = _get_jsonable_obj(raw_predictions, pandas_orient="records")
    return json.dump(predictions, output, cls=NumpyEncoder)


def predictions_to_json(raw_predictions, output, metadata=None):
    if metadata and "predictions" in metadata:
        raise MlflowException(
            "metadata cannot contain 'predictions' key", error_code=INVALID_PARAMETER_VALUE
        )
    predictions = _get_jsonable_obj(raw_predictions, pandas_orient="records")
    return json.dump({"predictions": predictions, **(metadata or {})}, output, cls=NumpyEncoder)


def _handle_serving_error(error_message, error_code, log_level=logging.ERROR):
    """
    Logs the exception that is currently being handled and reraises it with the specified error
    message. The stack trace is not included in the reraised error, which is returned to the
    client.

    Args:
        error_message: A message for the reraised exception.
        error_code: An appropriate error code for the reraised exception. This should be one of
            the codes listed in the `mlflow.protos.databricks_pb2` proto.
        log_level: The level to log the error at. At ``ERROR`` the stack trace is always logged;
            at lower levels it is logged only when ``DEBUG`` logging is enabled.
    """
    _logger.log(
        log_level,
        error_message,
        exc_info=log_level >= logging.ERROR or _logger.isEnabledFor(logging.DEBUG),
    )
    reraise(MlflowException, MlflowException(message=error_message, error_code=error_code))


class InvocationsResponse(NamedTuple):
    response: str
    status: int
    mimetype: str


def invocations(data, content_type, model, input_schema):
    type_parts = list(map(str.strip, content_type.split(";")))
    mime_type = type_parts[0]
    parameter_value_pairs = type_parts[1:]
    parameter_values = {
        key: value for pair in parameter_value_pairs for key, _, value in [pair.partition("=")]
    }

    charset = parameter_values.get("charset", "utf-8").lower()
    if charset != "utf-8":
        return InvocationsResponse(
            response="The scoring server only supports UTF-8",
            status=415,
            mimetype="text/plain",
        )

    if unexpected_content_parameters := set(parameter_values.keys()).difference({"charset"}):
        return InvocationsResponse(
            response=(
                f"Unrecognized content type parameters: "
                f"{', '.join(unexpected_content_parameters)}. "
                f"{SCORING_PROTOCOL_CHANGE_INFO}"
            ),
            status=415,
            mimetype="text/plain",
        )

    # The traditional JSON request/response format, wraps the data with one of the supported keys
    # like "dataframe_split" and "predictions". For LLM use cases, we also support unwrapped JSON
    # payload, to provide unified prediction interface.
    should_parse_as_unified_llm_input = False

    if mime_type == CONTENT_TYPE_CSV:
        # Convert from CSV to pandas
        if isinstance(data, bytes):
            try:
                data = data.decode("utf-8")
            except UnicodeDecodeError as ex:
                raise MlflowInvalidInputException(
                    f"Ensure that input is a valid UTF-8 encoded string. Error: '{ex!r}'"
                ) from ex
        csv_input = StringIO(data)
        data = parse_csv_input(csv_input=csv_input, schema=input_schema)
        params = None
    elif mime_type == CONTENT_TYPE_JSON:
        parsed_json_input = _parse_json_data(data, model.metadata, input_schema)
        data = parsed_json_input.data
        params = parsed_json_input.params
        should_parse_as_unified_llm_input = parsed_json_input.is_unified_llm_input
    elif mime_type == CONTENT_TYPE_PARQUET:
        # Convert from Parquet to pandas
        parquet_input = BytesIO(data)
        data = parse_parquet_input(parquet_input=parquet_input)
        params = None
    else:
        return InvocationsResponse(
            response=(
                "This predictor only supports the following content types:"
                f" Types: {CONTENT_TYPES}."
                f" Got '{content_type}'."
            ),
            status=415,
            mimetype="text/plain",
        )

    # Do the prediction
    # NB: utils._validate_serving_input mimic the scoring process here to validate input_example
    # work for serving, so any changes here should be reflected there as well
    try:
        if "params" in inspect.signature(model.predict).parameters:
            raw_predictions = model.predict(data, params=params)
        else:
            _log_warning_if_params_not_in_predict_signature(_logger, params)
            raw_predictions = model.predict(data)
    except MlflowException as e:
        if "Failed to enforce schema" in e.message:
            _logger.warning(
                "If using `instances` as input key, we internally convert "
                "the data type from `records` (List[Dict]) type to "
                "`list` (Dict[str, List]) type if the data is a pandas "
                "dataframe representation. This might cause schema changes. "
                "Please use `inputs` to avoid this conversion.\n"
            )
        e.message = f"Failed to predict data '{data}'. \nError: {e.message}"
        raise e
    except Exception as e:
        _handle_serving_error(
            error_message=(
                f"Encountered an unexpected error ({type(e).__name__}) while evaluating the"
                " model. Verify that the serialized input Dataframe is compatible with the"
                " model for inference."
            ),
            error_code=BAD_REQUEST,
        )
    result = StringIO()

    # if the data was formatted using the unified LLM format,
    # then return the data without the "predictions" key
    if should_parse_as_unified_llm_input:
        unwrapped_predictions_to_json(raw_predictions, result)
    else:
        predictions_to_json(raw_predictions, result)

    return InvocationsResponse(response=result.getvalue(), status=200, mimetype="application/json")


class ParsedJsonInput(NamedTuple):
    data: Any
    params: dict[str, Any] | None
    is_unified_llm_input: bool


def _parse_json_data(data, metadata, input_schema):
    json_input = _decode_json_input(data)
    _is_unified_llm_input = is_unified_llm_input(json_input)
    # no data parsing for unified LLM input format
    if _is_unified_llm_input:
        # Unified LLM input format
        if hasattr(metadata, "get_params_schema"):
            params_schema = metadata.get_params_schema()
        else:
            params_schema = None
        data, params = _split_data_and_params_for_llm_input(json_input, params_schema)
    else:
        # Traditional json input format
        data, params = _split_data_and_params(data)
        # data only needs to be parsed if the model signature is not from type hint
        # default to True for backwards compatibility
        should_parse_data = (
            not metadata._is_signature_from_type_hint()
            if hasattr(metadata, "_is_signature_from_type_hint")
            else True
        )
        if should_parse_data:
            data = infer_and_parse_data(data, input_schema)
        else:
            if INPUTS not in data:
                raise MlflowException.invalid_parameter_value(
                    "Request payload must be a dictionary with 'inputs' key when "
                    f"the model contains a valid type hint. Found keys in payload: {data.keys()}."
                )
            data = data[INPUTS]
    return ParsedJsonInput(data, params, _is_unified_llm_input)


def _async_catch_mlflow_exception(func):
    from fastapi.responses import Response

    @wraps(func)
    async def wrapper(*args, **kwargs):
        try:
            return await func(*args, **kwargs)
        except MlflowException as e:
            return Response(
                content=e.serialize_as_json(),
                status_code=e.get_http_status_code(),
                media_type="application/json",
            )

    return wrapper


def init(model: PyFuncModel):
    """
    Initialize the server. Loads pyfunc model from the path.
    """
    from fastapi import FastAPI, Request
    from fastapi.responses import Response

    # FastAPI >= 0.142 native log telemetry calls `opentelemetry._logs.get_logger` with
    # positional arguments, which opentelemetry-api 1.46.0 rejects, failing every request.
    # https://github.com/open-telemetry/opentelemetry-python/issues/6017
    telemetry_kwargs = (
        {"telemetry": {"logs": False}}
        if "telemetry" in inspect.signature(FastAPI.__init__).parameters
        else {}
    )
    app = FastAPI(**telemetry_kwargs)
    input_schema = model.metadata.get_input_schema()
    # set the environment variable to indicate that we are in a serving environment
    os.environ[_MLFLOW_IS_IN_SERVING_ENVIRONMENT.name] = "true"
    timeout = MLFLOW_SCORING_SERVER_REQUEST_TIMEOUT.get()

    @app.middleware("http")
    async def timeout_middleware(request: Request, call_next):
        try:
            return await asyncio.wait_for(call_next(request), timeout=timeout)
        except (asyncio.TimeoutError, TimeoutError):
            return Response(
                content="Request processing time exceeded limit",
                status_code=504,
                media_type="application/json",
            )

    async def ping():
        """
        Determine if the container is working and healthy.
        We declare it healthy if we can load the model successfully.
        """
        health = model is not None
        status = 200 if health else 404
        return Response(content="\n", status_code=status, media_type="application/json")

    app.get("/ping")(ping)
    app.get("/health")(ping)

    @app.get("/version")
    async def version():
        """
        Returns the current mlflow version.
        """
        return Response(content=VERSION, status_code=200, media_type="application/json")

    @app.post("/invocations")
    @_async_catch_mlflow_exception
    async def transformation(request: Request):
        """
        Do an inference on a single batch of data. In this sample server,
        we take data as CSV or json, convert it to a Pandas DataFrame or Numpy,
        generate predictions and convert them back to json.
        """

        data = await request.body()
        content_type = request.headers.get("content-type")
        # TODO: convert "invocations" to an async method to make internal logic fully non-blocking.
        result = await asyncio.to_thread(invocations, data, content_type, model, input_schema)

        return Response(
            content=result.response, status_code=result.status, media_type=result.mimetype
        )

    return app


def _predict(model_uri, input_path, output_path, content_type):
    from mlflow.pyfunc.utils.environment import _simulate_serving_environment

    with _simulate_serving_environment():
        pyfunc_model = load_model(model_uri)

        should_parse_as_unified_llm_input = False
        if content_type == "json":
            if input_path is None:
                input_str = sys.stdin.read()
            else:
                with open(input_path) as f:
                    input_str = f.read()
            parsed_json_input = _parse_json_data(
                data=input_str,
                metadata=pyfunc_model.metadata,
                input_schema=pyfunc_model.metadata.get_input_schema(),
            )
            df = parsed_json_input.data
            params = parsed_json_input.params
            should_parse_as_unified_llm_input = parsed_json_input.is_unified_llm_input
        elif content_type == "csv":
            df = parse_csv_input(
                input_path if input_path is not None else sys.stdin,
                schema=pyfunc_model.metadata.get_input_schema(),
            )
            params = None
        else:
            raise Exception(f"Unknown content type '{content_type}'")

        if "params" in inspect.signature(pyfunc_model.predict).parameters:
            raw_predictions = pyfunc_model.predict(df, params=params)
        else:
            _log_warning_if_params_not_in_predict_signature(_logger, params)
            raw_predictions = pyfunc_model.predict(df)

        parse_output_func = (
            unwrapped_predictions_to_json
            if should_parse_as_unified_llm_input
            else predictions_to_json
        )

        if output_path is None:
            parse_output_func(raw_predictions, sys.stdout)
        else:
            with open(output_path, "w") as fout:
                parse_output_func(raw_predictions, fout)


def _serve(model_uri, port, host):
    pyfunc_model = load_model(model_uri)
    init(pyfunc_model).run(port=port, host=host)


def get_cmd(
    model_uri: str,
    port: int | None = None,
    host: str | None = None,
    timeout: int | None = None,
    nworkers: int | None = None,
) -> tuple[str, dict[str, str]]:
    local_uri = path_to_local_file_uri(model_uri)
    timeout = timeout or MLFLOW_SCORING_SERVER_REQUEST_TIMEOUT.get()

    args = []
    if host:
        args.append(f"--host {shlex.quote(host)}")

    if port:
        args.append(f"--port {port}")

    if nworkers:
        args.append(f"--workers {nworkers}")

    command = f"uvicorn {' '.join(args)} mlflow.pyfunc.scoring_server.app:app"

    command_env = os.environ.copy()
    command_env[_SERVER_MODEL_PATH] = local_uri
    command_env[MLFLOW_SCORING_SERVER_REQUEST_TIMEOUT.name] = str(timeout)

    return command, command_env
