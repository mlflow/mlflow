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

Consumers may batch a model only if ``inference.batchable.value`` is ``true``. Anything else,
including a missing section, means "do not batch". Unknown keys are preserved, so that newer
MLflow versions can add fields without breaking older ones.
"""

import copy
from typing import Any

from mlflow.exceptions import MlflowException

BATCHABLE = "batchable"
VALUE = "value"
SOURCE = "source"

SOURCE_USER = "user"
SOURCE_DETECTED = "detected"
BATCHABLE_UNKNOWN = "unknown"

_SUPPORTED_ARGUMENT_KEYS = (BATCHABLE,)
_SOURCES = (SOURCE_USER, SOURCE_DETECTED)


def _is_valid_batchable_value(value: Any) -> bool:
    # `value in (True, False, "unknown")` would also accept 0 and 1.
    return isinstance(value, bool) or value == BATCHABLE_UNKNOWN


def _build_inference_section(inference: dict[str, Any] | None) -> dict[str, Any] | None:
    """
    Validate the ``inference`` argument of ``log_model`` / ``save_model`` and convert it into the
    ``inference`` section of the MLmodel file.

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

    section = {}
    if BATCHABLE in inference:
        batchable = inference[BATCHABLE]
        if not isinstance(batchable, bool):
            raise MlflowException.invalid_parameter_value(
                f"`inference['{BATCHABLE}']` must be True or False. Got {batchable!r} "
                f"of type {type(batchable).__name__}."
            )
        section[BATCHABLE] = {VALUE: batchable, SOURCE: SOURCE_USER}
    return section or None


def _validate_inference_section(section: dict[str, Any] | None) -> dict[str, Any] | None:
    """
    Validate an ``inference`` section as stored in the MLmodel file and return a copy of it.
    Unknown keys, under ``inference`` and under ``inference.batchable``, are kept as they are.
    An empty section is normalized to ``None``.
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
                f"example {{'{VALUE}': True, '{SOURCE}': '{SOURCE_USER}'}}. Got {batchable!r}. "
                "To declare batchability when logging a model, pass "
                "`log_model(..., inference={'batchable': True})`."
            )
        if VALUE not in batchable or not _is_valid_batchable_value(batchable[VALUE]):
            raise MlflowException.invalid_parameter_value(
                f"`inference.{BATCHABLE}.{VALUE}` must be true, false or "
                f"'{BATCHABLE_UNKNOWN}'. Got {batchable.get(VALUE)!r}."
            )
        if batchable.get(SOURCE) not in _SOURCES:
            raise MlflowException.invalid_parameter_value(
                f"`inference.{BATCHABLE}.{SOURCE}` must be one of {list(_SOURCES)}. "
                f"Got {batchable.get(SOURCE)!r}."
            )

    return copy.deepcopy(section)


def _set_inference(mlflow_model, inference: dict[str, Any] | None):
    """
    Validate the ``inference`` argument of a flavor's ``save_model`` and record it on
    ``mlflow_model``, creating the :py:class:`Model <mlflow.models.Model>` if needed. Call it
    before ``save_model`` writes anything, so that an invalid argument leaves no files behind.

    Returns:
        The model to keep saving into. It is ``mlflow_model`` unchanged if ``inference`` is
        ``None`` or empty.
    """
    section = _build_inference_section(inference)
    if section is None:
        return mlflow_model
    if mlflow_model is None:
        # Lazy import: `mlflow.models.model` imports this module.
        from mlflow.models import Model

        mlflow_model = Model()
    mlflow_model.inference = section
    return mlflow_model
