import functools
import json
import logging
import tempfile
import traceback
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, ParamSpec, TypeVar

import mlflow
from mlflow.exceptions import MlflowException
from mlflow.gateway.constants import GatewayCaller
from mlflow.genai.optimize.optimizers.base import (
    BasePromptOptimizer,
    _EvalFunc,
    _reflection_error_code,
)
from mlflow.genai.optimize.types import EvaluationResultRecord, PromptOptimizerOutput

if TYPE_CHECKING:
    import gepa

_logger = logging.getLogger(__name__)

# Artifact path and file name constants
PROMPT_CANDIDATES_DIR = "prompt_candidates"
EVAL_RESULTS_FILE = "eval_results.json"
SCORES_FILE = "scores.json"

# MLflow stops GEPA when this many reflection calls fail before GEPA evaluates its first
# proposal. Each call already retries a failed request. GEPA reflects again once after a failed
# reflection in the same iteration, so the stop usually comes after two failed iterations.
_MAX_REFLECTION_FAILURES_WITHOUT_A_PROPOSAL = 3

_ReflectionPrompt = str | list[dict[str, Any]]
_P = ParamSpec("_P")
_T = TypeVar("_T")


def _to_messages(prompt: _ReflectionPrompt) -> list[dict[str, Any]]:
    return [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt


def _gateway_reflection_lm(
    reflection_model: str, inference_params: dict[str, Any] | None
) -> Callable[[_ReflectionPrompt], str | None]:
    """
    A GEPA reflection model that calls an MLflow AI Gateway endpoint.

    GEPA resolves a model string through LiteLLM, which cannot route ``gateway:/`` URIs, so a
    gateway endpoint is passed to GEPA as a callable instead.
    """

    def reflection_lm(prompt: _ReflectionPrompt) -> str | None:
        from mlflow.genai.utils.llm_utils import _call_llm

        response = _call_llm(
            reflection_model,
            _to_messages(prompt),
            inference_params=inference_params,
            gateway_caller=GatewayCaller.PROMPT_OPTIMIZATION,
        )
        return response.choices[0].message.content if response.choices else None

    return reflection_lm


def _litellm_reflection_lm(
    litellm_model: str, reflection_lm_kwargs: dict[str, Any] | None
) -> Callable[[_ReflectionPrompt], str | None]:
    """
    The reflection model that GEPA makes from a LiteLLM model string.

    MLflow makes it here instead of GEPA, so that MLflow can see the result of each call.
    """
    try:
        from gepa.lm import LM
    except ImportError:
        # GEPA before 0.1.2 has no `LM` class. Like `LM`, retry a failed request, because
        # GEPA stops after a few failed reflection calls in a row.
        completion_kwargs = {"num_retries": 3, **(reflection_lm_kwargs or {})}

        def reflection_lm(prompt: _ReflectionPrompt) -> str | None:
            import litellm

            completion = litellm.completion(
                model=litellm_model, messages=_to_messages(prompt), **completion_kwargs
            )
            return completion.choices[0].message.content if completion.choices else None

        return reflection_lm

    return LM(litellm_model, **(reflection_lm_kwargs or {}))


def _clear_traceback_frames(error: BaseException) -> None:
    """Clears the frames of the traceback of ``error`` and of the errors that it chains."""
    pending: list[BaseException | None] = [error]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        traceback.clear_frames(current.__traceback__)
        pending.extend((current.__cause__, current.__context__))


class _ReflectionCallTracker:
    """
    Records the failed reflection calls of GEPA.

    GEPA logs a failed reflection call and continues. If no reflection makes a new candidate,
    GEPA returns the seed prompts as the optimized prompts. The records let MLflow report this
    case as an error, and stop GEPA when the reflections fail again and again.

    A successful call alone does not show that the reflection worked: GEPA drops the proposal
    of a reflection when one of its calls fails.
    """

    def __init__(
        self, reflection_model: str, reflection_lm: Callable[[_ReflectionPrompt], str | None]
    ):
        self.reflection_model = reflection_model
        self._reflection_lm = reflection_lm
        self.failures = 0
        self.first_error: Exception | None = None

    def __call__(self, prompt: _ReflectionPrompt) -> str:
        return self.record(lambda: self._check_content(self._reflection_lm(prompt)))

    def _check_content(self, content: str | None) -> str:
        if content is None or not content.strip():
            # GEPA cannot make a new prompt from a reflection without content.
            raise MlflowException(
                f"The reflection model '{self.reflection_model}' returned no content."
            )
        return content

    def _batch_complete(self, batch_complete: Callable[..., list[str]], *args, **kwargs):
        try:
            contents = batch_complete(*args, **kwargs)
        except AttributeError as e:
            # `litellm.batch_completion` returns a failed request as an exception, and the
            # `batch_complete` of GEPA's `LM` then cannot read its `choices`. Report the error of
            # the request, not the AttributeError.
            if isinstance(request_error := getattr(e, "obj", None), Exception):
                raise request_error from e
            raise
        # GEPA would make an empty prompt from an empty reflection. After this error, GEPA
        # reflects again once for each candidate, so a reflection with content can still be used.
        for content in contents:
            self._check_content(content)
        return contents

    def record(self, call: Callable[[], _T]) -> _T:
        """Runs ``call`` and records it when it fails."""
        if self.first_error is not None:
            # The traceback of the first error stays for the final error. Its frames are done
            # now, so release their local variables, such as the reflection prompt. A client
            # such as LiteLLM raises its error from the error of the request, whose frames hold
            # the prompt too.
            _clear_traceback_frames(self.first_error)
        try:
            return call()
        except Exception as e:
            self.failures += 1
            if self.first_error is None:
                self.first_error = e
            raise

    def track(self, function: Callable[_P, _T]) -> Callable[_P, _T]:
        """Returns a function that calls ``function`` and records it when it fails."""

        @functools.wraps(function)
        def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _T:
            return self.record(lambda: function(*args, **kwargs))

        return wrapper

    def __getattr__(self, name: str) -> Any:
        # GEPA reads the cost and the token counts of its `LM` class, for example for
        # `max_reflection_cost`. A plain callable does not have them, so GEPA wraps it.
        if name.startswith("_"):
            raise AttributeError(name)
        attr = getattr(self._reflection_lm, name)
        if name == "batch_complete":
            # GEPA sends several reflection prompts in one `batch_complete` call when the
            # reflection model has it, for example with `module_selector="all"`.
            return self.track(lambda *args, **kwargs: self._batch_complete(attr, *args, **kwargs))
        return attr


class _TrackedReflectionStrategy:
    """
    A GEPA ``reflection_strategy`` from ``gepa_kwargs``, changed to record its failed reflections.

    GEPA calls the strategy instead of the reflection model, and logs a failed reflection in
    the same way. A stateful strategy returns the strategy for the next reflection, so the
    returned strategy is changed too.
    """

    def __init__(self, strategy: Any, tracker: _ReflectionCallTracker):
        self._strategy = strategy
        self._tracker = tracker

    def _wrap(self, strategy: Any) -> Any:
        if strategy is self._strategy:
            return self
        return _TrackedReflectionStrategy(strategy, self._tracker)

    def reflect(self, *args: Any, **kwargs: Any) -> tuple[Any, Any]:
        proposal, next_strategy = self._tracker.record(
            lambda: self._strategy.reflect(*args, **kwargs)
        )
        return proposal, self._wrap(next_strategy)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        attr = getattr(self._strategy, name)
        if name != "reflect_many":
            return attr

        def reflect_many(*args: Any, **kwargs: Any) -> list[tuple[Any, Any]]:
            results = self._tracker.record(lambda: list(attr(*args, **kwargs)))
            return [(proposal, self._wrap(next_strategy)) for proposal, next_strategy in results]

        return reflect_many


class _StopAfterReflectionFailures:
    """
    A GEPA stop callback that stops the run when the reflections fail again and again, before
    GEPA evaluates a proposal.

    A completed proposal can legitimately keep the original text or score worse than the seed.
    """

    def __init__(self, tracker: _ReflectionCallTracker, reflection_source: str):
        self.tracker = tracker
        self.reflection_source = reflection_source
        self.stopped = False
        self.has_evaluated_proposal = False
        self._gepa_state = None

    def update_progress(self) -> None:
        if self.has_evaluated_proposal or self._gepa_state is None:
            return
        # GEPA restores both histories from run_dir. A rejected or unchanged proposal is absent
        # from program_candidates, but its completed minibatch evaluation is in the run trace.
        self.has_evaluated_proposal = len(self._gepa_state.program_candidates) > 1 or any(
            "new_subsample_scores" in iteration for iteration in self._gepa_state.full_program_trace
        )

    def __call__(self, gepa_state: Any) -> bool:
        self._gepa_state = gepa_state
        self.update_progress()
        if (
            self.has_evaluated_proposal
            or self.tracker.failures < _MAX_REFLECTION_FAILURES_WITHOUT_A_PROPOSAL
        ):
            return False
        if not self.stopped:
            self.stopped = True
            _logger.warning(
                "Stopping GEPA because %d calls to %s failed, and GEPA made no new prompt.",
                self.tracker.failures,
                self.reflection_source,
            )
        return True


class GepaPromptOptimizer(BasePromptOptimizer):
    """
    A prompt adapter that uses GEPA (Genetic-Pareto) optimization algorithm
    to optimize prompts.

    GEPA uses iterative mutation, reflection, and Pareto-aware candidate selection
    to improve text components like prompts. It leverages large language models to
    reflect on system behavior and propose improvements.

    Args:
        reflection_model: Name of the model to use for reflection and optimization.
            Format: "<provider>:/<model>"
            (e.g., "openai:/gpt-4o", "anthropic:/claude-3-5-sonnet-20241022"), or
            "gateway:/<endpoint-name>" to call an MLflow AI Gateway endpoint.
            If the reflection calls fail and GEPA makes no new prompt, ``optimize`` raises an
            ``MlflowException``. When 3 reflection calls fail before GEPA evaluates a proposal,
            MLflow stops GEPA early. GEPA reflects again once after a failed reflection in the
            same iteration, so this usually occurs after two failed iterations.
        max_metric_calls: Maximum number of evaluation calls during optimization.
            Higher values may lead to better results but increase optimization time.
            Default: 100
        display_progress_bar: Whether to show a progress bar during optimization.
            Default: False
        gepa_kwargs: Additional keyword arguments to pass directly to
            gepa.optimize <https://github.com/gepa-ai/gepa/blob/main/src/gepa/api.py>.
            Useful for accessing advanced GEPA features not directly exposed
            through MLflow's GEPA interface.

            Note: Parameters already handled by MLflow's GEPA class will be overridden by the direct
            parameters and should not be passed through gepa_kwargs. List of predefined params:

            - max_metric_calls
            - display_progress_bar
            - seed_candidate
            - trainset
            - adapter
            - reflection_lm
            - use_mlflow

            MLflow keeps the ``stop_callbacks`` that you pass, and adds its own stop callback.
            MLflow also records the calls of a ``reflection_strategy`` or a
            ``custom_candidate_proposer`` that you pass, in the same way as the calls to the
            reflection model.

    Example:

        .. code-block:: python

            import mlflow
            import openai
            from mlflow.genai.optimize.optimizers import GepaPromptOptimizer

            prompt = mlflow.genai.register_prompt(
                name="qa",
                template="Answer the following question: {{question}}",
            )


            def predict_fn(question: str) -> str:
                completion = openai.OpenAI().chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role": "user", "content": prompt.format(question=question)}],
                )
                return completion.choices[0].message.content


            dataset = [
                {"inputs": {"question": "What is the capital of France?"}, "outputs": "Paris"},
                {"inputs": {"question": "What is the capital of Germany?"}, "outputs": "Berlin"},
            ]

            result = mlflow.genai.optimize_prompts(
                predict_fn=predict_fn,
                train_data=dataset,
                prompt_uris=[prompt.uri],
                optimizer=GepaPromptOptimizer(
                    reflection_model="openai:/gpt-4o",
                    display_progress_bar=True,
                ),
            )

            print(result.optimized_prompts[0].template)
    """

    def __init__(
        self,
        reflection_model: str,
        max_metric_calls: int = 100,
        display_progress_bar: bool = False,
        gepa_kwargs: dict[str, Any] | None = None,
    ):
        self.reflection_model = reflection_model
        self.max_metric_calls = max_metric_calls
        self.display_progress_bar = display_progress_bar
        self.gepa_kwargs = gepa_kwargs or {}

    def optimize(
        self,
        eval_fn: _EvalFunc,
        train_data: list[dict[str, Any]],
        target_prompts: dict[str, str],
        enable_tracking: bool = True,
    ) -> PromptOptimizerOutput:
        """
        Optimize the target prompts using GEPA algorithm.

        Args:
            eval_fn: The evaluation function that takes candidate prompts as a dict
                (prompt template name -> prompt template) and a dataset as a list of dicts,
                and returns a list of EvaluationResultRecord.
            train_data: The dataset to use for optimization. Each record should
                include the inputs and outputs fields with dict values.
            target_prompts: The target prompt templates to use. The key is the prompt template
                name and the value is the prompt template.
            enable_tracking: If True (default), automatically log optimization progress.

        Returns:
            The outputs of the prompt optimizer that includes the optimized prompts
            as a dict (prompt template name -> prompt template).
        """
        from mlflow.metrics.genai.model_utils import _parse_model_uri

        if not train_data:
            raise MlflowException.invalid_parameter_value(
                "GEPA optimizer requires `train_data` to be provided."
            )

        try:
            import gepa
        except ImportError as e:
            raise ImportError(
                "GEPA >= 0.0.26 is required. Please install it with: `pip install 'gepa>=0.0.26'`"
            ) from e

        provider, model = _parse_model_uri(self.reflection_model)

        class MlflowGEPAAdapter(gepa.GEPAAdapter):
            """
            MLflow optimization adapter for GEPA optimization

            Args:
                eval_function: Function that evaluates candidate prompts on a dataset.
                prompts_dict: Dictionary mapping prompt names to their templates.
                tracking_enabled: Whether to log traces/metrics/params/artifacts during
                    optimization.
                full_dataset_size: Size of the full training dataset, used to distinguish
                    full validation passes from minibatch evaluations.
            """

            def __init__(
                self,
                eval_function,
                prompts_dict,
                tracking_enabled,
                full_dataset_size,
            ):
                self.eval_function = eval_function
                self.prompts_dict = prompts_dict
                self.prompt_names = list(prompts_dict.keys())
                self.tracking_enabled = tracking_enabled
                self.full_dataset_size = full_dataset_size
                self.validation_iteration = 0

            def evaluate(
                self,
                batch: list[dict[str, Any]],
                candidate: dict[str, str],
                capture_traces: bool = False,
            ) -> "gepa.EvaluationBatch":
                """
                Evaluate a candidate prompt using the MLflow eval function.

                Args:
                    batch: List of data instances to evaluate
                    candidate: Proposed text components (prompts)
                    capture_traces: Whether to capture execution traces

                Returns:
                    EvaluationBatch with outputs, scores, and optional trajectories
                """
                eval_results = self.eval_function(candidate, batch)

                outputs = [result.outputs for result in eval_results]
                scores = [result.score for result in eval_results]
                trajectories = eval_results if capture_traces else None
                objective_scores = [result.individual_scores for result in eval_results]

                # Track validation candidates only during full dataset validation
                # (not during minibatch evaluation in reflective mutation)
                is_full_validation = not capture_traces and len(batch) == self.full_dataset_size
                if is_full_validation and self.tracking_enabled:
                    self._log_validation_candidate(candidate, eval_results)

                return gepa.EvaluationBatch(
                    outputs=outputs,
                    scores=scores,
                    trajectories=trajectories,
                    objective_scores=objective_scores if any(objective_scores) else None,
                )

            def _log_validation_candidate(
                self,
                candidate: dict[str, str],
                eval_results: list[EvaluationResultRecord],
            ) -> None:
                """
                Log validation candidate prompts and scores as MLflow artifacts.

                Args:
                    candidate: The candidate prompts being validated
                    eval_results: Evaluation results containing scores
                """
                if not self.tracking_enabled:
                    return

                iteration = self.validation_iteration
                self.validation_iteration += 1

                # Compute aggregate score across all records
                aggregate_score = (
                    sum(r.score for r in eval_results) / len(eval_results) if eval_results else 0.0
                )

                # Collect all scorer names
                scorer_names = set()
                for result in eval_results:
                    scorer_names |= result.individual_scores.keys()

                # Build the evaluation results table and log to MLflow as a table artifact
                eval_results_table = {
                    "inputs": [r.inputs for r in eval_results],
                    "output": [r.outputs for r in eval_results],
                    "expectation": [r.expectations for r in eval_results],
                    "aggregate_score": [r.score for r in eval_results],
                }
                for scorer_name in scorer_names:
                    eval_results_table[scorer_name] = [
                        r.individual_scores.get(scorer_name) for r in eval_results
                    ]

                iteration_dir = f"{PROMPT_CANDIDATES_DIR}/iteration_{iteration}"
                mlflow.log_table(
                    data=eval_results_table,
                    artifact_file=f"{iteration_dir}/{EVAL_RESULTS_FILE}",
                )

                # Compute per-scorer average scores
                per_scorer_scores = {}
                for scorer_name in scorer_names:
                    scores = [
                        r.individual_scores[scorer_name]
                        for r in eval_results
                        if scorer_name in r.individual_scores
                    ]
                    if scores:
                        per_scorer_scores[scorer_name] = sum(scores) / len(scores)

                # Log per-scorer metrics for time progression visualization
                mlflow.log_metrics(
                    {"eval_score": aggregate_score}
                    | {f"eval_score.{name}": score for name, score in per_scorer_scores.items()},
                    step=iteration,
                )

                # Log scores summary as JSON artifact
                scores_data = {
                    "aggregate": aggregate_score,
                    "per_scorer": per_scorer_scores,
                }
                with tempfile.TemporaryDirectory() as tmp_dir:
                    tmp_path = Path(tmp_dir)
                    scores_path = tmp_path / SCORES_FILE
                    with open(scores_path, "w") as f:
                        json.dump(scores_data, f, indent=2)
                    mlflow.log_artifact(scores_path, artifact_path=iteration_dir)

                    # Write each prompt as a separate text file
                    for prompt_name, prompt_text in candidate.items():
                        prompt_path = tmp_path / f"{prompt_name}.txt"
                        with open(prompt_path, "w") as f:
                            f.write(prompt_text)
                        mlflow.log_artifact(prompt_path, artifact_path=iteration_dir)

            def make_reflective_dataset(
                self,
                candidate: dict[str, str],
                eval_batch: "gepa.EvaluationBatch[EvaluationResultRecord, Any]",
                components_to_update: list[str],
            ) -> dict[str, list[dict[str, Any]]]:
                """
                Build a reflective dataset for instruction refinement.

                Args:
                    candidate: The evaluated candidate
                    eval_batch: Result of evaluate with capture_traces=True
                    components_to_update: Component names to update

                Returns:
                    Dict of reflective dataset per component
                """
                reflective_datasets = {}

                for component_name in components_to_update:
                    component_data = []

                    trajectories = eval_batch.trajectories

                    for i, (trajectory, score) in enumerate(zip(trajectories, eval_batch.scores)):
                        trace = trajectory.trace
                        spans = []
                        if trace:
                            spans = [
                                {
                                    "name": span.name,
                                    "inputs": span.inputs,
                                    "outputs": span.outputs,
                                }
                                for span in trace.data.spans
                            ]

                        component_data.append({
                            "component_name": component_name,
                            "trace": spans,
                            "score": score,
                            "inputs": trajectory.inputs,
                            "outputs": trajectory.outputs,
                            "expectations": trajectory.expectations,
                            "rationales": trajectory.rationales,
                            "index": i,
                        })

                    reflective_datasets[component_name] = component_data

                return reflective_datasets

        # GEPA applies reflection_lm_kwargs only to a model string, so forward them here.
        reflection_lm_kwargs = self.gepa_kwargs.get("reflection_lm_kwargs")
        if provider == "gateway":
            reflection_lm = _gateway_reflection_lm(self.reflection_model, reflection_lm_kwargs)
        else:
            reflection_lm = _litellm_reflection_lm(f"{provider}/{model}", reflection_lm_kwargs)
        reflection_tracker = _ReflectionCallTracker(self.reflection_model, reflection_lm)

        # With one of these, GEPA does not call the reflection model, so the errors come from it.
        strategy = self.gepa_kwargs.get("reflection_strategy")
        proposer = self.gepa_kwargs.get("custom_candidate_proposer")
        if strategy is not None:
            reflection_source = "the `reflection_strategy` in `gepa_kwargs`"
        elif proposer is not None:
            reflection_source = "the `custom_candidate_proposer` in `gepa_kwargs`"
        else:
            reflection_source = f"the reflection model '{self.reflection_model}'"

        adapter = MlflowGEPAAdapter(
            eval_fn,
            target_prompts,
            enable_tracking,
            full_dataset_size=len(train_data),
        )

        stop_callbacks = self.gepa_kwargs.get("stop_callbacks") or []
        # Like GEPA, accept one stop callback or any sequence of them.
        if not isinstance(stop_callbacks, Sequence):
            stop_callbacks = [stop_callbacks]

        failure_stopper = _StopAfterReflectionFailures(reflection_tracker, reflection_source)
        kwargs = self.gepa_kwargs | {
            "seed_candidate": target_prompts,
            "trainset": train_data,
            "adapter": adapter,
            "reflection_lm": reflection_tracker,
            "max_metric_calls": self.max_metric_calls,
            "display_progress_bar": self.display_progress_bar,
            "use_mlflow": enable_tracking,
            "stop_callbacks": [
                *stop_callbacks,
                failure_stopper,
            ],
        }
        if strategy is not None:
            kwargs["reflection_strategy"] = _TrackedReflectionStrategy(strategy, reflection_tracker)
        if proposer is not None:
            kwargs["custom_candidate_proposer"] = reflection_tracker.track(proposer)

        gepa_result = gepa.optimize(**kwargs)
        # A user stop callback can short-circuit GEPA's final stop check. The saved state is
        # mutable, so it also contains proposals evaluated after our callback last ran.
        failure_stopper.update_progress()

        if (
            (first_error := reflection_tracker.first_error) is not None
            and not failure_stopper.has_evaluated_proposal
            # A run that resumes from a GEPA `run_dir` can return candidates from the earlier run.
            and gepa_result.best_candidate == target_prompts
        ):
            # Without a reflection, GEPA returns the seed prompts as the optimized prompts.
            raise MlflowException(
                "Prompt optimization failed because GEPA made no new prompt. The calls to "
                f"{reflection_source} failed. First error: {first_error}",
                error_code=_reflection_error_code(first_error),
            ) from first_error

        optimized_prompts = gepa_result.best_candidate
        (
            initial_eval_score,
            final_eval_score,
            initial_eval_score_per_scorer,
            final_eval_score_per_scorer,
        ) = self._extract_eval_scores(gepa_result)

        return PromptOptimizerOutput(
            optimized_prompts=optimized_prompts,
            initial_eval_score=initial_eval_score,
            final_eval_score=final_eval_score,
            initial_eval_score_per_scorer=initial_eval_score_per_scorer,
            final_eval_score_per_scorer=final_eval_score_per_scorer,
        )

    def _extract_eval_scores(
        self, result: "gepa.GEPAResult"
    ) -> tuple[float | None, float | None, dict[str, float], dict[str, float]]:
        """
        Extract initial and final evaluation scores from GEPA result.

        Args:
            result: GEPA optimization result

        Returns:
            Tuple of (initial_eval_score, final_eval_score,
                      initial_eval_score_per_scorer, final_eval_score_per_scorer).
            Aggregated scores can be None if unavailable.
        """
        final_eval_score = None
        initial_eval_score = None
        initial_eval_score_per_scorer: dict[str, float] = {}
        final_eval_score_per_scorer: dict[str, float] = {}

        scores = result.val_aggregate_scores
        if scores and len(scores) > 0:
            # The first score is the initial baseline score
            initial_eval_score = scores[0]
            # The highest score is the final optimized score
            final_eval_score = max(scores)

        # Extract per-scorer scores from val_aggregate_subscores
        subscores = getattr(result, "val_aggregate_subscores", None)
        if subscores and len(subscores) > 0:
            # The first subscore dict is the initial baseline per-scorer scores
            initial_eval_score_per_scorer = subscores[0] or {}
            # Find the per-scorer scores corresponding to the best aggregate score
            if scores and len(scores) > 0:
                best_idx = scores.index(max(scores))
                if best_idx < len(subscores) and subscores[best_idx]:
                    final_eval_score_per_scorer = subscores[best_idx]

        return (
            initial_eval_score,
            final_eval_score,
            initial_eval_score_per_scorer,
            final_eval_score_per_scorer,
        )
