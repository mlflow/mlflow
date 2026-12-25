import datetime
import os
import subprocess
import sys
import threading
from dataclasses import dataclass
from functools import cached_property
from typing import Any, Dict, List, Optional, Union, get_args
from unittest import mock

import numpy as np
import pandas as pd
import pydantic
import pytest
from scipy.sparse import csc_matrix, csr_matrix

from mlflow.exceptions import MlflowException
from mlflow.models.signature import _infer_signature_from_type_hints, _TypeHints
from mlflow.models.utils import PyFuncOutput, _enforce_schema
from mlflow.types.schema import AnyType, Array, ColSpec, DataType, Map, Object, Property, Schema
from mlflow.types.type_hints import (
    InvalidTypeHintException,
    UnsupportedTypeHintException,
    _convert_data_to_type_hint,
    _convert_dataframe_to_example_format,
    _infer_schema_from_list_type_hint,
    _is_example_valid_for_type_from_example,
    _signature_cannot_be_inferred_from_type_hint,
    _validate_data_against_type_hint,
)
from mlflow.types.utils import _infer_schema


def test_import_responses_suppresses_expected_schema_inference_warnings():
    code = """
import logging

logging.basicConfig(level=logging.WARNING)

import mlflow.types.responses
from mlflow.types.type_hints import _infer_schema_from_type_hint

_infer_schema_from_type_hint(list[int | str])
"""
    env = os.environ.copy()
    env.pop("MLFLOW_LOGGING_CONFIGURE_LOGGING", None)
    env["MLFLOW_CONFIGURE_LOGGING"] = "0"

    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        check=True,
        text=True,
    )

    warning = (
        "Union type hint is inferred as AnyType, and MLflow doesn't validate the data against "
        "its element types."
    )
    assert result.stderr.count(warning) == 1
    assert "Union type hint with multiple non-None types" not in result.stderr


class CustomModel(pydantic.BaseModel):
    long_field: int
    str_field: str
    bool_field: bool
    double_field: float
    binary_field: bytes
    datetime_field: datetime.datetime
    any_field: Any
    optional_str: str | None = None


class Message(pydantic.BaseModel):
    role: str
    content: str


class CustomModel2(pydantic.BaseModel):
    custom_field: dict[str, Any]
    messages: list[Message]
    optional_int: int | None = None


@pytest.mark.parametrize(
    ("type_hint", "expected_schema"),
    [
        (
            list[CustomModel],
            Schema([
                ColSpec(
                    type=Object([
                        Property(name="long_field", dtype=DataType.long),
                        Property(name="str_field", dtype=DataType.string),
                        Property(name="bool_field", dtype=DataType.boolean),
                        Property(name="double_field", dtype=DataType.double),
                        Property(name="binary_field", dtype=DataType.binary),
                        Property(name="datetime_field", dtype=DataType.datetime),
                        Property(name="any_field", dtype=AnyType()),
                        Property(name="optional_str", dtype=DataType.string, required=False),
                    ])
                )
            ]),
        ),
        (
            list[list[CustomModel]],
            Schema([
                ColSpec(
                    type=Array(
                        Object([
                            Property(name="long_field", dtype=DataType.long),
                            Property(name="str_field", dtype=DataType.string),
                            Property(name="bool_field", dtype=DataType.boolean),
                            Property(name="double_field", dtype=DataType.double),
                            Property(name="binary_field", dtype=DataType.binary),
                            Property(name="datetime_field", dtype=DataType.datetime),
                            Property(name="any_field", dtype=AnyType()),
                            Property(name="optional_str", dtype=DataType.string, required=False),
                        ])
                    )
                )
            ]),
        ),
        (
            list[CustomModel2],
            Schema([
                ColSpec(
                    type=Object([
                        Property(name="custom_field", dtype=Map(AnyType())),
                        Property(
                            name="messages",
                            dtype=Array(
                                Object([
                                    Property(name="role", dtype=DataType.string),
                                    Property(name="content", dtype=DataType.string),
                                ])
                            ),
                        ),
                        Property(name="optional_int", dtype=DataType.long, required=False),
                    ])
                )
            ]),
        ),
    ],
)
def test_infer_schema_from_pydantic_model(type_hint, expected_schema):
    schema = _infer_schema_from_list_type_hint(type_hint)
    assert schema == expected_schema


@pytest.mark.parametrize(
    ("type_hint", "expected_schema"),
    [
        # scalars
        (list[int], Schema([ColSpec(type=DataType.long)])),
        (list[str], Schema([ColSpec(type=DataType.string)])),
        (list[bool], Schema([ColSpec(type=DataType.boolean)])),
        (list[float], Schema([ColSpec(type=DataType.double)])),
        (list[bytes], Schema([ColSpec(type=DataType.binary)])),
        (list[datetime.datetime], Schema([ColSpec(type=DataType.datetime)])),
        # lists
        (list[list[str]], Schema([ColSpec(type=Array(DataType.string))])),
        (List[List[str]], Schema([ColSpec(type=Array(DataType.string))])),  # noqa: UP006
        (list[list[list[str]]], Schema([ColSpec(type=Array(Array(DataType.string)))])),
        (List[List[List[str]]], Schema([ColSpec(type=Array(Array(DataType.string)))])),  # noqa: UP006
        # dictionaries
        (list[dict[str, str]], Schema([ColSpec(type=Map(DataType.string))])),
        (list[dict[str, int]], Schema([ColSpec(type=Map(DataType.long))])),
        (list[Dict[str, int]], Schema([ColSpec(type=Map(DataType.long))])),  # noqa: UP006
        (list[dict[str, list[str]]], Schema([ColSpec(type=Map(Array(DataType.string)))])),
        (list[Dict[str, List[str]]], Schema([ColSpec(type=Map(Array(DataType.string)))])),  # noqa: UP006
        # Union
        (list[Union[int, str]], Schema([ColSpec(type=AnyType())])),  # noqa: UP007
        (list[int | str], Schema([ColSpec(type=AnyType())])),
        (list[list[int | str]], Schema([ColSpec(type=Array(AnyType()))])),
        # Any
        (list[Any], Schema([ColSpec(type=AnyType())])),
        (list[list[Any]], Schema([ColSpec(type=Array(AnyType()))])),
    ],
)
def test_infer_schema_from_python_type_hints(type_hint, expected_schema):
    schema = _infer_schema_from_list_type_hint(type_hint)
    assert schema == expected_schema


@pytest.mark.parametrize(
    "type_hint",
    [
        pd.DataFrame,
        pd.Series,
        np.ndarray,
        csc_matrix,
        csr_matrix,
    ],
)
def test_type_hints_needs_signature(type_hint):
    assert _signature_cannot_be_inferred_from_type_hint(type_hint) is True


def test_infer_schema_from_type_hints_errors():
    with pytest.raises(MlflowException, match=r"Type hints must be wrapped in list\[...\]"):
        _infer_schema_from_list_type_hint(str)

    with pytest.raises(
        MlflowException, match=r"Type hint `list` doesn't contain a collection element type"
    ):
        _infer_schema_from_list_type_hint(list)

    class InvalidModel(pydantic.BaseModel):
        bool_field: bool | None

    message = (
        r"Optional field `bool_field` in Pydantic model `InvalidModel` "
        r"doesn't have a default value. Please set default value to None for this field."
    )
    with pytest.raises(
        MlflowException,
        match=message,
    ):
        _infer_schema_from_list_type_hint(list[InvalidModel])

    with pytest.raises(MlflowException, match=message):
        _infer_schema_from_list_type_hint(list[list[InvalidModel]])

    message = r"Input cannot be Optional type"
    with pytest.raises(MlflowException, match=message):
        _infer_schema_from_list_type_hint(Optional[list[str]])  # noqa: UP045

    with pytest.raises(MlflowException, match=message):
        _infer_schema_from_list_type_hint(list[str] | None)

    with pytest.raises(MlflowException, match=message):
        _infer_schema_from_list_type_hint(list[Optional[str]])  # noqa: UP045

    with pytest.raises(MlflowException, match=message):
        _infer_schema_from_list_type_hint(list[str | None])

    with pytest.raises(MlflowException, match=message):
        _infer_schema_from_list_type_hint(list[Union[str, int, type(None)]])  # noqa: UP007

    with pytest.raises(MlflowException, match=message):
        _infer_schema_from_list_type_hint(list[str | int | type(None)])

    with pytest.raises(
        MlflowException, match=r"Collections must have only a single type definition"
    ):
        _infer_schema_from_list_type_hint(list[str, int])

    with pytest.raises(MlflowException, match=r"Dictionary key type must be str"):
        _infer_schema_from_list_type_hint(list[dict[int, int]])

    with pytest.raises(
        MlflowException, match=r"Dictionary type hint must contain two element types"
    ):
        _infer_schema_from_list_type_hint(list[dict[int]])

    message = r"it must include a valid element type"
    with pytest.raises(MlflowException, match=message):
        _infer_schema_from_list_type_hint(list[Union])

    with pytest.raises(MlflowException, match=message):
        _infer_schema_from_list_type_hint(list[Optional])

    with pytest.raises(MlflowException, match=message):
        _infer_schema_from_list_type_hint(list[list])

    with pytest.raises(MlflowException, match=message):
        _infer_schema_from_list_type_hint(list[dict])

    with pytest.raises(UnsupportedTypeHintException, match=r"Unsupported type hint"):
        _infer_schema_from_list_type_hint(list[object])


@pytest.mark.parametrize(
    ("type_hint", "example"),
    [
        (
            CustomModel,
            {
                "long_field": 1,
                "str_field": "a",
                "bool_field": False,
                "double_field": 1.0,
                "binary_field": b"abc",
                "datetime_field": datetime.datetime.now(),
                "any_field": "a",
                "optional_str": "b",
            },
        ),
        (
            CustomModel,
            {
                "long_field": 1,
                "str_field": "a",
                "bool_field": True,
                "double_field": 1.0,
                "binary_field": b"abc",
                "datetime_field": datetime.datetime.now(),
                "any_field": "a",
            },
        ),
        (
            CustomModel,
            CustomModel(
                long_field=1,
                str_field="a",
                bool_field=True,
                double_field=1.0,
                datetime_field=datetime.datetime.now(),
                binary_field=b"abc",
                any_field="a",
            ),
        ),
        (
            list[CustomModel],
            [
                {
                    "long_field": 1,
                    "str_field": "a",
                    "bool_field": True,
                    "double_field": 1.0,
                    "binary_field": b"abc",
                    "datetime_field": datetime.datetime.now(),
                    "any_field": "a",
                    "optional_str": "b",
                },
                {
                    "long_field": 2,
                    "str_field": "b",
                    "bool_field": False,
                    "double_field": 2.0,
                    "binary_field": b"def",
                    "datetime_field": datetime.datetime.now(),
                    "any_field": "b",
                },
            ],
        ),
        (
            CustomModel2,
            {
                "custom_field": {"a": 1},
                "messages": [{"role": "a", "content": "b"}],
                "optional_int": 1,
            },
        ),
        (
            CustomModel2,
            {
                "custom_field": {"a": "abc"},
                "messages": [{"role": "a", "content": "b"}, {"role": "c", "content": "d"}],
            },
        ),
    ],
)
def test_pydantic_model_validation(type_hint, example):
    if isinstance(example, dict):
        assert _validate_data_against_type_hint(data=example, type_hint=type_hint) == type_hint(
            **example
        )
    elif isinstance(example, list):
        assert _validate_data_against_type_hint(data=example, type_hint=type_hint) == [
            get_args(type_hint)[0](**item) for item in example
        ]
    else:
        assert (
            _validate_data_against_type_hint(data=example.model_dump(), type_hint=type_hint)
            == example
        )


@pytest.mark.parametrize(
    ("field_kwargs", "example"),
    [
        ({"alias": "external_value"}, {"external_value": 1}),
        (
            {"validation_alias": "input_value", "serialization_alias": "output_value"},
            {"input_value": 1},
        ),
        (
            {"validation_alias": pydantic.AliasChoices("first_value", "second_value")},
            {"second_value": 1},
        ),
        (
            {"validation_alias": pydantic.AliasPath("payload", "value")},
            {"payload": {"value": 1}},
        ),
    ],
)
def test_pydantic_model_validation_with_aliases(field_kwargs, example):
    class Model(pydantic.BaseModel):
        value: int = pydantic.Field(**field_kwargs)

    instance = Model(**example)
    assert _validate_data_against_type_hint(instance, Model) is instance
    assert _validate_data_against_type_hint(example, Model) == instance
    with pytest.raises(MlflowException, match="Data doesn't match type hint"):
        _validate_data_against_type_hint({"value": 1}, Model)


def test_pydantic_model_validation_with_nested_aliases():
    class Inner(pydantic.BaseModel):
        value: int = pydantic.Field(alias="external_value")

    class Outer(pydantic.BaseModel):
        inner: Inner

    inner = Inner(external_value=1)
    outer = Outer(inner=inner)
    assert _validate_data_against_type_hint(outer, Outer) is outer
    assert _validate_data_against_type_hint([inner], list[Inner])[0] is inner
    assert _validate_data_against_type_hint({"item": inner}, dict[str, Inner])["item"] is inner


@pytest.mark.parametrize(
    ("revalidate_instances", "subclass_instance", "should_revalidate"),
    [
        ("never", False, False),
        ("never", True, False),
        ("always", False, True),
        ("always", True, True),
        ("subclass-instances", False, False),
        ("subclass-instances", True, True),
    ],
)
def test_pydantic_model_instance_revalidation(
    revalidate_instances, subclass_instance, should_revalidate
):
    class Model(pydantic.BaseModel):
        model_config = pydantic.ConfigDict(
            revalidate_instances=revalidate_instances, populate_by_name=True
        )
        value: int = pydantic.Field(alias="external_value")

    class Subclass(Model):
        pass

    model_class = Subclass if subclass_instance else Model
    instance = model_class.model_construct(value="invalid")
    if should_revalidate:
        with pytest.raises(MlflowException, match="Data doesn't match type hint"):
            _validate_data_against_type_hint(instance, Model)
    else:
        assert _validate_data_against_type_hint(instance, Model) is instance


def test_pydantic_model_instance_validation_runs_model_validators():
    class Model(pydantic.BaseModel):
        value: int

        @pydantic.model_validator(mode="after")
        def check_positive(self):
            if self.value < 0:
                raise ValueError("value must be positive")
            return self

    with pytest.raises(MlflowException, match="value must be positive"):
        _validate_data_against_type_hint(Model.model_construct(value=-1), Model)


def test_pydantic_model_instance_validation_does_not_mutate_nested_fields():
    class Model(pydantic.BaseModel):
        values: list[str]

        @pydantic.model_validator(mode="after")
        def append_value(self):
            self.values.append("validated")
            return self

    instance = Model(values=["hello"])
    for _ in range(2):
        assert _validate_data_against_type_hint(instance, Model) is instance
        assert instance.values == ["hello", "validated"]


@pytest.mark.parametrize("nested", [False, True])
def test_pydantic_model_instance_validation_with_private_lock(nested):
    class Inner(pydantic.BaseModel):
        value: str = pydantic.Field(alias="input_value")
        _lock: Any = pydantic.PrivateAttr(default_factory=threading.Lock)

        @pydantic.model_validator(mode="after")
        def prepend_prefix(self):
            self.value = f"prefix: {self.value}"
            return self

    class Outer(pydantic.BaseModel):
        inner: Inner

        @pydantic.model_validator(mode="after")
        def prepend_prefix(self):
            self.inner.value = f"outer: {self.inner.value}"
            return self

    inner = Inner(input_value="hello")
    instance = Outer(inner=inner) if nested else inner
    original_value = inner.value
    for _ in range(2):
        assert _validate_data_against_type_hint(instance, type(instance)) is instance
        assert inner.value == original_value
        assert not inner._lock.locked()


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("wrapped", [False, True])
def test_pydantic_model_instance_validation_preserves_cached_field_references(nested, wrapped):
    created_locks = []

    class Inner(pydantic.BaseModel):
        values: list[str] = pydantic.Field(alias="input_values")

        @cached_property
        def cached_values(self):
            return {"values": self.values} if wrapped else self.values

        @cached_property
        def cached_lock(self):
            lock = threading.Lock()
            created_locks.append(lock)
            return lock

        @pydantic.model_validator(mode="after")
        def append_value(self):
            with self.cached_lock:
                values = self.cached_values["values"] if wrapped else self.cached_values
                values.append("validated")
            return self

    class Outer(pydantic.BaseModel):
        inner: Inner

        @pydantic.model_validator(mode="after")
        def append_value(self):
            values = self.inner.cached_values["values"] if wrapped else self.inner.cached_values
            values.append("outer")
            return self

    inner = Inner(input_values=["hello"])
    instance = Outer(inner=inner) if nested else inner
    original_values = inner.values.copy()
    for _ in range(2):
        assert _validate_data_against_type_hint(instance, type(instance)) is instance
        assert inner.values == original_values
        cached_values = inner.cached_values["values"] if wrapped else inner.cached_values
        assert cached_values is inner.values
        assert not inner.cached_lock.locked()
    assert created_locks == [inner.cached_lock]


@pytest.mark.parametrize("wrapped", [False, True])
def test_pydantic_model_instance_validation_preserves_private_field_references(wrapped):
    unrelated_state = []

    class Model(pydantic.BaseModel):
        values: list[str]
        _cache: Any = pydantic.PrivateAttr()
        _cache_alias: Any = pydantic.PrivateAttr()
        _lock: Any = pydantic.PrivateAttr(default_factory=threading.Lock)
        _unrelated: Any = pydantic.PrivateAttr(default_factory=lambda: unrelated_state)

        def model_post_init(self, context):
            self._cache = (
                {"values": self.values, "state": unrelated_state} if wrapped else self.values
            )
            if wrapped:
                self._cache["self"] = self._cache
            self._cache_alias = self._cache

        @pydantic.model_validator(mode="after")
        def append_value(self):
            if self._unrelated is not unrelated_state or self._cache_alias is not self._cache:
                raise ValueError("private state identity was lost")
            if wrapped and (
                self._cache["state"] is not unrelated_state
                or self._cache["self"] is not self._cache
            ):
                raise ValueError("private cache reference was lost")
            with self._lock:
                values = self._cache["values"] if wrapped else self._cache
                values.append("validated")
            return self

    instance = Model(values=["hello"])
    for _ in range(2):
        assert _validate_data_against_type_hint(instance, Model) is instance
        assert instance.values == ["hello", "validated"]
        assert not instance._lock.locked()


@pytest.mark.parametrize("wrapped", [False, True])
def test_pydantic_model_instance_validation_with_noncopyable_any_value(wrapped):
    lock = threading.Lock()

    class Model(pydantic.BaseModel):
        value: Any

        @pydantic.model_validator(mode="after")
        def check_lock(self):
            value = self.value["lock"] if wrapped else self.value
            if value is not lock:
                raise ValueError("opaque field identity was lost")
            return self

    value = {"lock": lock} if wrapped else lock
    instance = Model(value=value)
    Model.model_validate(instance.model_dump(), strict=True)
    assert _validate_data_against_type_hint(instance, Model) is instance
    assert instance.value is value
    assert not lock.locked()


@pytest.mark.parametrize("dataclass_value", [False, True])
def test_pydantic_model_instance_validation_copies_mutable_objects(dataclass_value):
    @dataclass
    class DataclassValue:
        values: list[str]

    class Box:
        def __init__(self, values):
            self.values = values

    value_class = DataclassValue if dataclass_value else Box
    value_type = DataclassValue if dataclass_value else Any

    class Model(pydantic.BaseModel):
        value: value_type

        @pydantic.model_validator(mode="after")
        def append_value(self):
            self.value.values.append("validated")
            return self

    instance = Model(value=value_class(values=["hello"]))
    for _ in range(2):
        assert _validate_data_against_type_hint(instance, Model) is instance
        assert instance.value.values == ["hello", "validated"]


def test_pydantic_model_instance_validation_discards_failed_copy_memo():
    @dataclass
    class Resource:
        values: list[Any]

    lock = threading.Lock()

    class Model(pydantic.BaseModel):
        resource: Any
        values: list[Any]

        @pydantic.model_validator(mode="after")
        def append_value(self):
            if self.values != [lock]:
                raise ValueError("failed copy leaked a partially copied field")
            self.values.append("validated")
            return self

    values = [lock]
    resource = Resource(values=values)
    instance = Model.model_construct(resource=resource, values=values)
    assert _validate_data_against_type_hint(instance, Model) is instance
    assert instance.values == [lock]
    assert instance.resource is resource


@pytest.mark.parametrize("slots", [False, True])
def test_pydantic_model_instance_validation_with_dataclass_wrapped_models(slots):
    class Inner(pydantic.BaseModel):
        values: list[str] = pydantic.Field(alias="input_values")
        _lock: Any = pydantic.PrivateAttr(default_factory=threading.Lock)

    @dataclass(slots=slots)
    class Wrapper:
        first: Inner
        second: Inner
        cycle: Any | None = None

    class Model(pydantic.BaseModel):
        wrapper: Any

        @pydantic.model_validator(mode="after")
        def append_value(self):
            if self.wrapper.first is not self.wrapper.second:
                raise ValueError("shared nested model reference was lost")
            if self.wrapper.cycle is not self.wrapper:
                raise ValueError("dataclass cycle was lost")
            with self.wrapper.first._lock:
                self.wrapper.first.values.append("validated")
            return self

    inner = Inner(input_values=["hello"])
    wrapper = Wrapper(first=inner, second=inner)
    wrapper.cycle = wrapper
    instance = Model(wrapper=wrapper)
    for _ in range(2):
        assert _validate_data_against_type_hint(instance, Model) is instance
        assert inner.values == ["hello", "validated"]
        assert wrapper.first is wrapper.second is inner
        assert wrapper.cycle is wrapper
        assert not inner._lock.locked()


def test_pydantic_model_instance_validation_with_large_datetime_list():
    class Model(pydantic.BaseModel):
        timestamps: list[datetime.datetime]

        @pydantic.model_validator(mode="after")
        def reverse_values(self):
            self.timestamps.reverse()
            return self

    values = [
        datetime.datetime(2024, 1, 1) + datetime.timedelta(microseconds=i) for i in range(4096)
    ]
    instance = Model(timestamps=values)
    expected = list(reversed(values))
    for _ in range(2):
        assert _validate_data_against_type_hint(instance, Model) is instance
        assert instance.timestamps == expected


def test_pydantic_model_instance_validation_preserves_field_cycles():
    class Model(pydantic.BaseModel):
        values: list[Any]

        @pydantic.model_validator(mode="after")
        def append_value(self):
            if self.values[0] is not self.values:
                raise ValueError("cyclic field reference was lost")
            self.values.append("validated")
            return self

    values = []
    values.append(values)
    instance = Model.model_construct(values=values)
    assert _validate_data_against_type_hint(instance, Model) is instance
    assert len(instance.values) == 1
    assert instance.values[0] is instance.values


def test_pydantic_model_instance_validation_preserves_shared_nested_models():
    class Inner(pydantic.BaseModel):
        values: list[str]
        _lock: Any = pydantic.PrivateAttr(default_factory=threading.Lock)

    class Outer(pydantic.BaseModel):
        first: Inner
        second: Inner

        @pydantic.model_validator(mode="after")
        def append_value(self):
            if self.first is not self.second:
                raise ValueError("shared model reference was lost")
            self.first.values.append("validated")
            return self

    inner = Inner(values=["hello"])
    instance = Outer.model_construct(first=inner, second=inner)
    assert _validate_data_against_type_hint(instance, Outer) is instance
    assert inner.values == ["hello"]
    assert instance.first is instance.second is inner


def test_pydantic_model_instance_validation_does_not_serialize():
    class Model(pydantic.BaseModel):
        value: int

        @pydantic.field_serializer("value")
        def serialize_value(self, value):
            return str(value)

    instance = Model(value=1)
    assert _validate_data_against_type_hint(instance, Model) is instance


def test_pydantic_model_validation_preserves_cross_model_input():
    class Source(pydantic.BaseModel):
        value: int

    class Target(pydantic.BaseModel):
        value: int

    instance = Source(value=1)
    assert _validate_data_against_type_hint(instance, Target) is instance


def test_pydantic_model_validation_with_alias_is_strict():
    class Model(pydantic.BaseModel):
        value: int = pydantic.Field(alias="external_value")

    with pytest.raises(MlflowException, match="Data doesn't match type hint"):
        _validate_data_against_type_hint({"external_value": "1"}, Model)


@pytest.mark.parametrize(
    ("type_hint", "example"),
    [
        (int, 1),
        (str, "a"),
        (bool, True),
        (float, 1.0),
        (bytes, b"abc"),
        (datetime.datetime, datetime.datetime.now()),
        (Any, "a"),
        (Any, ["a", 1]),
        (list[str], ["a", "b"]),
        (list[list[str]], [["a", "b"], ["c", "d"]]),
        (dict[str, int], {"a": 1, "b": 2}),
        (dict[str, list[str]], {"a": ["a", "b"], "b": ["c", "d"]}),
        (Union[int, str], 1),  # noqa: UP007
        (Union[int, str], "a"),  # noqa: UP007
        (int | str, 1),
        (int | str, "a"),
        # Union type is inferred as AnyType, so it accepts double here as well
        (Union[int, str], 1.2),  # noqa: UP007
        (int | str, 1.2),
        (list[Any], [1, "a"]),
    ],
)
def test_python_type_hints_validation(type_hint, example):
    assert _validate_data_against_type_hint(data=example, type_hint=type_hint) == example


@pytest.mark.parametrize(
    ("type_hint", "example", "expected"),
    [
        (float, 1, 1.0),
        (float | None, 1, 1.0),
        (list[float], [1, 2.5], [1.0, 2.5]),
        (list[list[float]], [[1, 2.5]], [[1.0, 2.5]]),
        (dict[str, float], {"a": 1}, {"a": 1.0}),
    ],
)
def test_float_type_hint_converts_int(type_hint, example, expected):
    result = _validate_data_against_type_hint(data=example, type_hint=type_hint)
    # Compare reprs because `1 == 1.0`
    assert repr(result) == repr(expected)


@pytest.mark.parametrize(
    ("type_hint", "example", "match"),
    [
        (float, True, r"Expected type float, but got bool"),
        (float, "1", r"Expected type float, but got str"),
        pytest.param(float, 10**400, r"int too large to convert to float", id="int-overflow"),
        (int, 1.0, r"Expected type int, but got float"),
    ],
)
def test_numeric_type_hint_rejects_invalid_data(type_hint, example, match):
    with pytest.raises(MlflowException, match=match):
        _validate_data_against_type_hint(data=example, type_hint=type_hint)


def test_type_hints_validation_errors():
    with pytest.raises(MlflowException, match=r"Data doesn't match type hint"):
        _validate_data_against_type_hint({"long_field": 1, "str_field": "a"}, CustomModel)

    with pytest.raises(MlflowException, match=r"Expected type int, but got str"):
        _validate_data_against_type_hint("a", int)

    with pytest.raises(MlflowException, match=r"Expected list, but got str"):
        _validate_data_against_type_hint("a", list[str])

    with pytest.raises(
        MlflowException,
        match=r"Failed to validate data against type hint `list\[str\]`",
    ):
        _validate_data_against_type_hint(["a", 1], list[str])

    with pytest.raises(
        MlflowException,
        match=r"Expected dict, but got list",
    ):
        _validate_data_against_type_hint(["a", 1], dict[str, int])

    with pytest.raises(
        MlflowException,
        match=r"Failed to validate data against type hint `dict\[str, list\[str\]\]`",
    ):
        _validate_data_against_type_hint({1: ["a", "b"], "a": 1}, dict[str, list[str]])

    with pytest.raises(
        MlflowException,
        match=r"Expected type int, but got str",
    ):
        _validate_data_against_type_hint("a", int | None)

    with pytest.raises(
        InvalidTypeHintException,
        match=r"Invalid type hint `list`, it must include a valid element type.",
    ):
        _validate_data_against_type_hint(["a"], list)


@pytest.mark.parametrize(
    ("data", "type_hint", "expected_data"),
    [
        ("a", str, "a"),
        (["a", "b"], list[str], ["a", "b"]),
        ({"a": 1, "b": 2}, dict[str, int], {"a": 1, "b": 2}),
        (1, Optional[int], 1),  # noqa: UP045
        (1, int | None, 1),
        (None, Optional[int], None),  # noqa: UP045
        (None, int | None, None),
        (pd.DataFrame({"a": ["a", "b"]}), list[str], ["a", "b"]),
        (pd.DataFrame({"a": [{"x": "x"}]}), list[dict[str, str]], [{"x": "x"}]),
        (
            pd.DataFrame({"a": [1, 3], "b": [2, 4]}),
            list[dict[str, int]],
            [{"a": 1, "b": 2}, {"a": 3, "b": 4}],
        ),
        # This is a temp workaround for evaluate
        (pd.DataFrame({"a": ["x", "y"], "b": ["c", "d"]}), list[str], ["x", "y"]),
    ],
)
def test_maybe_convert_data_for_type_hint(data, type_hint, expected_data):
    if isinstance(expected_data, pd.DataFrame):
        pd.testing.assert_frame_equal(_convert_data_to_type_hint(data, type_hint), expected_data)
    else:
        assert _convert_data_to_type_hint(data, type_hint) == expected_data


def test_maybe_convert_data_for_type_hint_errors():
    with mock.patch("mlflow.types.type_hints._logger.warning") as mock_warning:
        _convert_data_to_type_hint(pd.DataFrame({"a": ["x", "y"], "b": ["c", "d"]}), list[str])
        assert mock_warning.call_count == 1
        assert (
            "The data will be converted to a list of the first column."
            in mock_warning.call_args[0][0]
        )

    with pytest.raises(
        MlflowException,
        match=r"Only `list\[\.\.\.\]` type hint supports pandas DataFrame input",
    ):
        _convert_data_to_type_hint(pd.DataFrame([["a", "b"]]), str)


def test_is_example_valid_for_type_from_example():
    for data in [
        pd.DataFrame({"a": ["x", "y", "z"], "b": [1, 2, 3]}),
        pd.Series([1, 2, 3]),
        ["a", "b", "c"],
        [1, 2, 3],
    ]:
        assert _is_example_valid_for_type_from_example(data) is True

    for data in [
        "abc",
        123,
        None,
        {"a": 1},
        {"a": ["x", "y"]},
    ]:
        assert _is_example_valid_for_type_from_example(data) is False


@pytest.mark.parametrize(
    "data",
    [
        # list[scalar]
        ["x", "y", "z"],
        [1, 2, 3],
        [1.0, 2.0, 3.0],
        [True, False, True],
        [b"Hello", b"World"],
        # list[dict]
        [{"a": 1, "b": 2}],
        [{"role": "user", "content": "hello"}, {"role": "admin", "content": "hi"}],
        # pd Series
        pd.Series([1, 2, 3]),
        # pd DataFrame
        pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]}),
    ],
)
def test_convert_dataframe_to_example_format(data):
    schema = _infer_schema(data)
    df = _enforce_schema(data, schema)
    converted_data = _convert_dataframe_to_example_format(df, data)
    if isinstance(data, pd.Series):
        pd.testing.assert_series_equal(converted_data, data)
    elif isinstance(data, pd.DataFrame):
        pd.testing.assert_frame_equal(converted_data, data)
    else:
        assert converted_data == data


def test_dict_in_pyfunc_output():
    """
    Ensure dict is in PyFuncOutput union.

    ResponsesAgent, ChatAgent, and ChatModel all return dict[str, Any]
    at runtime via their pyfunc wrappers. PyFuncOutput must include dict
    to accurately reflect this behavior.
    """
    output_types = get_args(PyFuncOutput)
    # Check if dict is in the union (it could be dict or dict[str, Any])
    has_dict = any(
        t is dict or (hasattr(t, "__origin__") and t.__origin__ is dict) for t in output_types
    )
    assert has_dict, (
        f"dict must be in PyFuncOutput for ResponsesAgent/ChatAgent/ChatModel. "
        f"Current types: {output_types}"
    )


def test_infer_signature_from_type_hints_reports_the_underlying_error():
    with pytest.raises(
        MlflowException,
        match=r"Error: Type hint `list` doesn.t contain a collection element type",
    ):
        _infer_signature_from_type_hints(
            python_model=lambda x: x, context=None, type_hints=_TypeHints(input_=list)
        )
