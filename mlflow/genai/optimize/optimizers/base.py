from abc import ABC, abstractmethod
from typing import Any, Callable

from mlflow.exceptions import MlflowException, get_error_code
from mlflow.genai.optimize.types import EvaluationResultRecord, PromptOptimizerOutput
from mlflow.protos.databricks_pb2 import INTERNAL_ERROR, ErrorCode

# The evaluation function that takes candidate prompts as a dict
# (prompt template name -> prompt template) and a dataset as a list of dicts,
# and returns a list of EvaluationResultRecord.
_EvalFunc = Callable[[dict[str, str], list[dict[str, Any]]], list[EvaluationResultRecord]]


def _reflection_error_code(error: Exception) -> int:
    """Keep explicit MLflow codes and HTTP statuses through reflection error wrappers."""
    current: BaseException | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, MlflowException):
            if (code := ErrorCode.Value(current.error_code)) != INTERNAL_ERROR:
                return code

        # The lightweight gateway wraps HTTP errors with MLflow's default internal error code.
        status_code = getattr(current, "status_code", None)
        if not isinstance(status_code, int):
            status_code = getattr(getattr(current, "response", None), "status_code", None)
        if isinstance(status_code, int):
            return get_error_code(status_code)

        if current.__cause__ is not None:
            current = current.__cause__
        elif not current.__suppress_context__:
            current = current.__context__
        else:
            current = None
    return INTERNAL_ERROR


class BasePromptOptimizer(ABC):
    @abstractmethod
    def optimize(
        self,
        eval_fn: _EvalFunc,
        train_data: list[dict[str, Any]],
        target_prompts: dict[str, str],
        enable_tracking: bool = True,
    ) -> PromptOptimizerOutput:
        """
        Optimize the target prompts using the given evaluation function,
        dataset and target prompt templates.

        Args:
            eval_fn: The evaluation function that takes candidate prompts as a dict
                (prompt template name -> prompt template) and a dataset as a list of dicts,
                and returns a list of EvaluationResultRecord. Note that eval_fn is not thread-safe.
            train_data: The dataset to use for optimization. Each record should
                include the inputs and outputs fields with dict values.
            target_prompts: The target prompt templates to use. The key is the prompt template
                name and the value is the prompt template.
            enable_tracking: If True (default), automatically log optimization progress.

        Returns:
            The outputs of the prompt optimizer that includes the optimized prompts
            as a dict (prompt template name -> prompt template).
        """
