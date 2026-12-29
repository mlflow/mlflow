"""
Helpers for the ``inference`` section of the MLmodel file.

The ``inference`` section holds facts about a saved model artifact that MLflow records and that a
serving system reads, such as whether the model can be batched. MLflow writes it; it is separate
from the user-owned ``metadata`` section and from ``model_config``, which the model itself reads.

MLmodel format::

    inference:
      batchable:
        value: true     # true | false | unknown
        source: user    # user | detected
      triton:           # optional; written by mlflow.onnx.save_model
        format_version: 1
        backend: onnxruntime
        path: model.onnx  # relative to the model directory
        requires:         # what the runtime must support to load the file
          onnx_ir_version: 8
          onnx_opset: 17      # default-domain opset
          onnx_ml_opset: 3    # only when the model imports ai.onnx.ml

Consumers may batch a model only if ``inference.batchable.value`` is ``true``. Anything else,
including a missing section, means "do not batch". Unknown keys are preserved, so that newer
MLflow versions can add fields without breaking older ones.

``triton`` names a file in the model directory that Triton's ``backend`` can run natively. It
describes the file only: a consumer serves it natively only if the model is also batchable, and
only if its runtime supports the versions under ``requires``.
"""

import copy
from enum import Enum
from typing import Any, Literal, TypedDict

from mlflow.exceptions import MlflowException

BATCHABLE = "batchable"
VALUE = "value"
SOURCE = "source"

BATCHABLE_UNKNOWN: Literal["unknown"] = "unknown"

TRITON = "triton"
TRITON_FORMAT_VERSION_KEY = "format_version"
TRITON_BACKEND = "backend"
TRITON_PATH = "path"
TRITON_REQUIRES = "requires"
TRITON_FORMAT_VERSION = 1
TRITON_BACKEND_ONNXRUNTIME = "onnxruntime"


class BatchableSource(str, Enum):
    """Who determined the ``batchable`` value."""

    # The user passed ``inference={"batchable": ...}`` when logging the model.
    USER = "user"
    # MLflow detected the value. Not used yet.
    DETECTED = "detected"


class InferenceArgument(TypedDict, total=False):
    """The ``inference`` argument of ``log_model``."""

    batchable: bool


class BatchableEntry(TypedDict):
    """The stored ``inference.batchable`` entry."""

    # True, False, or "unknown".
    value: bool | str
    # A ``BatchableSource`` value.
    source: str


class InferenceSection(TypedDict, total=False):
    """The ``inference`` section of the MLmodel file, as stored."""

    batchable: BatchableEntry


_SUPPORTED_ARGUMENT_KEYS = (BATCHABLE,)
_SOURCE_VALUES = tuple(source.value for source in BatchableSource)


def _is_valid_batchable_value(value: Any) -> bool:
    # `value in (True, False, "unknown")` would also accept 0 and 1.
    return isinstance(value, bool) or value == BATCHABLE_UNKNOWN


def _build_inference_section(inference: InferenceArgument | None) -> InferenceSection | None:
    """
    Validate the ``inference`` argument of ``log_model`` and convert it into the ``inference``
    section of the MLmodel file. ``Model.log`` calls it before anything is written.

    Args:
        inference: The user's argument, for example ``{"batchable": True}``.

    Returns:
        The section to record, for example
        ``{"batchable": {"value": True, "source": "user"}}``, or ``None`` if ``inference`` is
        ``None`` or empty, in which case nothing is recorded.
    """
    if inference is None:
        return None
    if not isinstance(inference, dict):
        raise MlflowException.invalid_parameter_value(
            f"`inference` must be a dict, for example {{'batchable': True}}. "
            f"Got a value of type {type(inference).__name__}."
        )
    if unknown_keys := [k for k in inference if k not in _SUPPORTED_ARGUMENT_KEYS]:
        raise MlflowException.invalid_parameter_value(
            f"Unknown key(s) in `inference`: {unknown_keys}. "
            f"Supported keys: {list(_SUPPORTED_ARGUMENT_KEYS)}."
        )

    section: InferenceSection = {}
    if BATCHABLE in inference:
        batchable = inference[BATCHABLE]
        if not isinstance(batchable, bool):
            raise MlflowException.invalid_parameter_value(
                f"`inference['{BATCHABLE}']` must be True or False. Got {batchable!r} "
                f"of type {type(batchable).__name__}."
            )
        section[BATCHABLE] = {VALUE: batchable, SOURCE: BatchableSource.USER.value}
    return section or None


def _validate_inference_section(section: Any) -> InferenceSection | None:
    """
    Validate an ``inference`` section as stored in the MLmodel file and return a copy of it.
    Unknown keys, under ``inference`` and under ``inference.batchable``, are kept as they are.
    An empty section is normalized to ``None``.

    Raises:
        MlflowException: If the section, or a known entry in it, is malformed.
    """
    if section is None:
        return None
    if not isinstance(section, dict):
        raise MlflowException.invalid_parameter_value(
            f"The `inference` section of a model must be a dict. Got a value of type "
            f"{type(section).__name__}."
        )
    if not section:
        return None

    if BATCHABLE in section:
        batchable = section[BATCHABLE]
        if not isinstance(batchable, dict):
            raise MlflowException.invalid_parameter_value(
                f"`inference.{BATCHABLE}` must be a dict with `{VALUE}` and `{SOURCE}` keys, for "
                f"example {{'{VALUE}': True, '{SOURCE}': '{BatchableSource.USER.value}'}}. "
                f"Got {batchable!r}. To declare batchability when logging a model, pass "
                "`log_model(..., inference={'batchable': True})`."
            )
        if VALUE not in batchable or not _is_valid_batchable_value(batchable[VALUE]):
            raise MlflowException.invalid_parameter_value(
                f"`inference.{BATCHABLE}.{VALUE}` must be true, false or "
                f"'{BATCHABLE_UNKNOWN}'. Got {batchable.get(VALUE)!r}."
            )
        if batchable.get(SOURCE) not in _SOURCE_VALUES:
            raise MlflowException.invalid_parameter_value(
                f"`inference.{BATCHABLE}.{SOURCE}` must be one of {list(_SOURCE_VALUES)}. "
                f"Got {batchable.get(SOURCE)!r}."
            )

    return copy.deepcopy(section)
