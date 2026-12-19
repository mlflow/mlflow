import json
import logging
import re
import tempfile
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any

import dspy
import pydantic
from dspy import Example

import mlflow
from mlflow.entities import LoggedModelOutput

_logger = logging.getLogger(__name__)

EXCLUDE_LM_PARAMS = {
    "api_key",
    "api_base",
    "base_url",
    "aws_bedrock_runtime_endpoint",
    "aws_sts_endpoint",
    "gigachat_auth_url",
    "oauth_token_url",
    "sagemaker_base_url",
    "azure_ad_token",
    "client_secret",
    "azure_password",
    "extra_headers",
    "headers",
}

# Matches credential-like keys that LiteLLM and other providers accept as client settings, such
# as `aws_secret_access_key`, `vertex_credentials`, `aws_session_token`, or `default_headers`.
# Credential keys end with `token`, so `max_tokens` and `tokenizer` are kept.
_SENSITIVE_KEY_PATTERN = re.compile(
    r"(?i:api[_-]?key|private[_-]?key|secret|password|authorization|credential|headers$)"
    r"|(?<![A-Za-z])(?i:token)$"
    r"|(?<=[a-z])Token$"
)


def save_dspy_module_state(program, file_name: str = "model.json"):
    """
    Save states of dspy `Module` to a temporary directory and log it as an artifact.

    Args:
        program: The dspy `Module` to be saved.
        file_name: The name of the file to save the dspy module state. Default is `model.json`.
    """
    try:
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir, file_name)
            program.save(path)
            mlflow.log_artifact(path)
    except Exception as e:
        _logger.warning(f"Failed to save dspy module state: {e}")


def log_dspy_module_params(program):
    """
    Log the parameters of the dspy `Module` as run parameters.

    Args:
        program: The dspy `Module` to be logged.
    """
    try:
        states = program.dump_state()
        flat_state_dict = _flatten_dspy_module_state(
            states, exclude_keys=("metadata", "lm", "traces", "train")
        )
        mlflow.log_params({
            f"{program.__class__.__name__}.{k}": v for k, v in flat_state_dict.items()
        })
    except Exception as e:
        _logger.warning(f"Failed to log dspy module params: {e}")


def log_dspy_dataset(dataset: list["Example"], file_name: str):
    """
    Log the DSPy dataset as a table.

    Args:
        dataset: The dataset to be logged.
        file_name: The name of the file to save the dataset.
    """
    result = defaultdict(list)
    try:
        for example in dataset:
            for k, v in example.items():
                result[k].append(v)
        mlflow.log_table(result, file_name)
    except Exception as e:
        _logger.warning(f"Failed to log dataset: {e}")


def log_dspy_lm_state():
    """
    Log the current DSPy LM state as run parameters.
    This logs the language model configuration from dspy.settings.lm as a JSON string.
    """
    try:
        if dspy.settings.lm is None:
            return

        lm = dspy.settings.lm

        lm_attributes = sanitize_params(getattr(lm, "kwargs", {}))

        for attr in ["model", "model_type", "cache", "temperature", "max_tokens"]:
            value = getattr(lm, attr, None)
            if value is not None:
                lm_attributes[attr] = value

        if lm_attributes:
            mlflow.log_param("lm_params", json.dumps(lm_attributes, sort_keys=True))

    except Exception as e:
        _logger.warning(f"Failed to log DSPy LM state: {e}")


def _flatten_dspy_module_state(
    d, parent_key="", sep=".", exclude_keys: set[str] | None = None
) -> dict[str, Any]:
    """
    Flattens a nested dictionary and accumulates the key names.

    Args:
        d: The dictionary or list to flatten.
        parent_key: The base key used in recursion. Defaults to "".
        sep: Separator for nested keys. Defaults to '.'.
        exclude_keys: Keys to exclude from the flattened dictionary. Defaults to ().

    Returns:
        dict: A flattened dictionary with accumulated keys.

    Example:
        >>> _flatten_dspy_module_state({"a": {"b": [5, 6]}})
        {'a.b.0': 5, 'a.b.1': 6}
    """
    items: dict[str, Any] = {}

    if isinstance(d, dict):
        for k, v in d.items():
            if exclude_keys and k in exclude_keys:
                continue
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            if isinstance(v, Example):
                # Don't flatten Example objects further even if it has dict or list values
                v = {key: str(value) for key, value in v.items()}
            items.update(_flatten_dspy_module_state(v, new_key, sep))
    elif isinstance(d, list):
        for i, v in enumerate(d):
            new_key = f"{parent_key}{sep}{i}" if parent_key else str(i)
            if isinstance(v, Example):
                # Don't flatten Example objects further even if it has dict or list values
                v = {key: str(value) for key, value in v.items()}
            items.update(_flatten_dspy_module_state(v, new_key, sep))
    else:
        if d is not None:
            items[parent_key] = d

    return items


def log_dummy_model_outputs():
    try:
        from mlflow.dspy.autolog import FLAVOR_NAME
        from mlflow.tracking.fluent import _create_logged_model

        run_id = mlflow.active_run().info.run_id
        logged_model = _create_logged_model(name="dspy", source_run_id=run_id, flavor=FLAVOR_NAME)
        mlflow.log_outputs(models=[LoggedModelOutput(model_id=logged_model.model_id, step=0)])
    except Exception as e:
        _logger.debug(f"Failed to log a dummy DSPy model outputs: {e}")


def _is_sensitive_key(key: Any) -> bool:
    return isinstance(key, str) and (
        key in EXCLUDE_LM_PARAMS or _SENSITIVE_KEY_PATTERN.search(key) is not None
    )


def _sanitize_value(value: Any, ancestors: set[int]) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value

    if id(value) in ancestors:
        return type(value).__name__
    ancestors.add(id(value))
    try:
        # Pydantic models and dataclasses (e.g. the `Request` that DSPy passes to an LM) are
        # expanded the same way the trace JSON encoder expands them, so that client settings
        # nested inside them are removed too.
        if isinstance(value, pydantic.BaseModel):
            return _sanitize_value(value.model_dump(warnings=False), ancestors)
        if is_dataclass(value) and not isinstance(value, type):
            return _sanitize_value(
                {f.name: getattr(value, f.name) for f in fields(value)}, ancestors
            )
        if isinstance(value, Mapping):
            return {
                k: _sanitize_value(v, ancestors)
                for k, v in value.items()
                if not _is_sensitive_key(k)
            }
        if isinstance(value, (list, tuple, set)):
            return [_sanitize_value(v, ancestors) for v in value]
        if callable(value) and not isinstance(value, type):
            # A bound method's repr embeds its owner's repr, which can include credentials,
            # so emit a name only.
            return getattr(value, "__qualname__", type(value).__name__)
        return value
    finally:
        ancestors.discard(id(value))


def sanitize_params(params: dict[str, Any]) -> dict[str, Any]:
    """
    Sanitize the parameters by recursively removing credential-like keys.

    Fails closed: if sanitization itself raises, an empty dictionary is returned rather than
    the unsanitized parameters.
    """
    try:
        return _sanitize_value(params, set())
    except Exception as e:
        _logger.debug(f"Failed to sanitize DSPy LM parameters: {e}")
        return {}
