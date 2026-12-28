import copy
import inspect
import logging
import threading
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from typing import TYPE_CHECKING, Any

import mlflow
from mlflow.entities.assessment import Assessment, Feedback
from mlflow.entities.assessment_source import AssessmentSource, AssessmentSourceType
from mlflow.entities.trace import Trace
from mlflow.environment_variables import MLFLOW_GENAI_EVAL_MAX_WORKERS
from mlflow.exceptions import MlflowException
from mlflow.genai.judges.base import AlignmentOptimizer, Judge, JudgeField
from mlflow.genai.judges.context import _additional_judge_instructions
from mlflow.genai.judges.instructions_judge import InstructionsJudge
from mlflow.genai.judges.optimizers.dspy_utils import (
    _check_dspy_installed,
    _get_api_base_key,
    construct_dspy_lm,
    create_dspy_signature,
    trace_to_dspy_example,
)
from mlflow.genai.judges.optimizers.memalign.prompts import (
    EXAMPLES_SECTION_HEADER,
    GUIDELINES_SECTION_HEADER,
)
from mlflow.genai.judges.optimizers.memalign.utils import (
    _ALLOWED_RETRIEVAL_FIELDS,
    Guideline,
    distill_guidelines,
    get_default_embedding_model,
    get_query_fields,
    retrieve_relevant_examples,
    truncate_to_token_limit,
    value_to_embedding_text,
)
from mlflow.genai.judges.utils import get_default_model
from mlflow.genai.scorers.base import (
    _SERIALIZATION_VERSION,
    ScorerKind,
    SerializedScorer,
)
from mlflow.genai.scorers.builtin_scorers import (
    BuiltInScorer,
    Correctness,
    Equivalence,
    ExpectationsGuidelines,
    Guidelines,
    RelevanceToQuery,
    Safety,
    _validate_required_fields,
    resolve_scorer_fields,
)
from mlflow.genai.utils.trace_utils import (
    resolve_expectations_from_trace,
    resolve_inputs_from_trace,
    resolve_outputs_from_trace,
)
from mlflow.metrics.genai.model_utils import convert_mlflow_uri_to_litellm
from mlflow.protos.databricks_pb2 import INTERNAL_ERROR, INVALID_PARAMETER_VALUE
from mlflow.utils.docstring_utils import format_docstring
from mlflow.utils.thread_utils import map_with_context

if TYPE_CHECKING:
    import dspy

_logger = logging.getLogger(__name__)

_CONFIG_FIELDS = (
    "reflection_lm",
    "retrieval_k",
    "embedding_model",
    "embedding_dim",
    "retrieval_fields",
)

# Other built-ins support optional fields or discover missing inputs through trace tools.
_BUILTIN_SCORERS_WITH_REQUIRED_FIELDS = (
    Correctness,
    Equivalence,
    ExpectationsGuidelines,
    Guidelines,
    RelevanceToQuery,
    Safety,
)

# Databricks embedding endpoints have stricter input size limits than other providers.
# Use a smaller batch size to avoid "input embedding size too large" errors.
_DEFAULT_EMBEDDING_BATCH_SIZE = 200
_DATABRICKS_EMBEDDING_BATCH_SIZE = 150


def _get_embedding_batch_size(litellm_model: str) -> int:
    if litellm_model.startswith("databricks/"):
        return _DATABRICKS_EMBEDDING_BATCH_SIZE
    return _DEFAULT_EMBEDDING_BATCH_SIZE


def _litellm_embed(texts: list[str], embedding_model: str, **kwargs: Any) -> list[list[float]]:
    try:
        import litellm
    except ImportError as e:
        raise MlflowException.invalid_parameter_value(
            "MemAlign embeddings require LiteLLM. Please install it using: `pip install litellm`"
        ) from e

    response = litellm.embedding(model=embedding_model, input=texts, **kwargs)
    return [d["embedding"] for d in response.data]


def _build_embedder(embedding_model: str, embedding_dim: int) -> "dspy.Embedder":
    """Create a ``dspy.Embedder``, routing Databricks models to the correct API surface.

    Mirrors ``construct_dspy_lm`` for embeddings: for ``databricks:/`` and ``endpoints:/``
    models we resolve the workspace ``api_base``/``api_key`` (Unity Catalog names go to the
    AI Gateway, simple names to legacy serving), so gateway-hosted embedding models resolve
    correctly instead of failing with ENDPOINT_NOT_FOUND.

    DSPy >= 3.5 breaks the model-string path for every provider (non-OpenAI providers are
    rejected, and OpenAI/Azure fail on the ``drop_params`` kwarg), so we hand it a
    LiteLLM-backed callable instead. The model and options are passed as ``Embedder`` default
    kwargs (not closed over) because DSPy keys its cache on the callable's source plus these
    kwargs.
    """
    import dspy

    litellm_embedding_model = convert_mlflow_uri_to_litellm(embedding_model)
    api_base, api_key = _get_api_base_key(embedding_model)
    extra_kwargs = {"api_base": api_base, "api_key": api_key} if api_base else {}
    return dspy.Embedder(
        _litellm_embed,
        batch_size=_get_embedding_batch_size(litellm_embedding_model),
        embedding_model=litellm_embedding_model,
        dimensions=embedding_dim,
        drop_params=True,
        **extra_kwargs,
    )


def _validate_retrieval_fields(retrieval_fields: Any) -> list[str] | None:
    if retrieval_fields is None:
        return None
    allowed = ", ".join(_ALLOWED_RETRIEVAL_FIELDS)
    if not isinstance(retrieval_fields, list) or not retrieval_fields:
        raise MlflowException(
            f"retrieval_fields must be a non-empty list of field names from: {allowed}. "
            f"Got {retrieval_fields!r}",
            error_code=INVALID_PARAMETER_VALUE,
        )
    for field in retrieval_fields:
        if field not in _ALLOWED_RETRIEVAL_FIELDS:
            raise MlflowException(
                f"retrieval_fields contains unsupported value {field!r}. Allowed values: {allowed}",
                error_code=INVALID_PARAMETER_VALUE,
            )
    if len(set(retrieval_fields)) != len(retrieval_fields):
        raise MlflowException(
            f"retrieval_fields must not contain duplicates, got {retrieval_fields!r}",
            error_code=INVALID_PARAMETER_VALUE,
        )
    return list(retrieval_fields)


def _check_retrieval_fields_referenced(judge: Judge, retrieval_fields: list[str] | None) -> None:
    if retrieval_fields is None:
        return
    referenced = [field.name for field in judge.get_input_fields()]
    for field in retrieval_fields:
        if field not in referenced:
            raise MlflowException(
                f"retrieval_fields includes {field!r} but the judge's instructions only "
                f"reference: {', '.join(referenced)}",
                error_code=INVALID_PARAMETER_VALUE,
            )


def _generate_fingerprint(
    examples: Iterable["dspy.Example"],
) -> frozenset[tuple[str | None, int | None]]:
    """Set of (assessment_id, last_update_time_ms) for a collection of resolved examples.
    Used to detect whether the in-memory representation of a trace matches its current
    state — the same shape applies whether the examples come from a fresh
    ``trace_to_dspy_example`` call or from in-memory episodic memory filtered by trace_id.
    """
    return frozenset(
        (
            getattr(ex, "_assessment_id", None),
            getattr(ex, "_last_update_time_ms", None),
        )
        for ex in examples
    )


_MODEL_API_DOC = {
    "reflection_lm": """Model to use for distilling guidelines from feedback.
Supported formats:

* `"databricks"` for a default Databricks-hosted model designed for GenAI quality assessments.
* `"databricks:/<model-name>"` for other Databricks-hosted models
  (e.g., `databricks:/databricks-gpt-5-mini`, `databricks:/databricks-claude-sonnet-4-5`).
  For a full list, see https://models.litellm.ai/ and select "databricks" as the provider.)
* `"databricks:/<endpoint-name>"` or `"endpoints:/<endpoint-name>"` for
  custom endpoints on Databricks (e.g., `databricks:/my-endpoint`).
* `<provider>:/<model-name>` for other providers (e.g.,
  `"openai:/gpt-4o-mini"`, `"anthropic:/claude-3.5-sonnet-20240620"`).
  For a full list, see https://models.litellm.ai/.

MLflow natively supports `["openai", "anthropic", "bedrock", "mistral"]`,
and more providers are supported through
`LiteLLM <https://docs.litellm.ai/docs/providers>`_.

Default model depends on the tracking URI setup:

* Databricks: `databricks` (a default Databricks-hosted model designed
  for GenAI quality assessments)
* Otherwise: `openai:/gpt-6-luna`.
""",
    "embedding_model": """Model to use for generating embeddings for
example retrieval. Must be a form of `<provider>:/<model-name>`, such as
`"openai:/text-embedding-3-small"`. Supported providers include OpenAI and
others via LiteLLM. Default: `"openai:/text-embedding-3-small"`.
""",
    "retrieval_fields": """Judge fields embedded for episodic-memory
retrieval, a non-empty list drawn from `"inputs"`, `"outputs"`, `"expectations"`,
and `"trace"`. Each field must be referenced by the judge's instructions. A `"trace"`
field embeds only the root span's request and response text, so combining it with
`"inputs"` or `"outputs"` mostly repeats them.
Defaults to the first of inputs/outputs/expectations/conversation/trace referenced by
the judge's instructions. With multiple fields, examples are ranked by the sum of
their per-field cosine similarities to the query, so the top examples are close on
all fields; a field an example lacks contributes 0.
Each field adds one embedding index and one query embedding per scoring call, so cost
scales with the number of fields.
""",
}
_MODEL_API_DOC["optimizer_retrieval_fields"] = (
    _MODEL_API_DOC["retrieval_fields"]
    + """When re-aligning an aligned judge, `None` keeps that
judge's `retrieval_fields`. If every trace is already in memory unchanged and the
retrieval fields stay the same, the judge is returned as-is; otherwise the other
settings come from the optimizer.
"""
)


class _LazyInitLock:
    """Lock that copies and pickles as a new, unlocked lock, so judges holding one still can."""

    def __init__(self) -> None:
        self._lock = threading.Lock()

    def __enter__(self) -> None:
        self._lock.acquire()

    def __exit__(self, *_: Any) -> None:
        self._lock.release()

    # Also used by copy.copy and copy.deepcopy.
    def __reduce__(self) -> tuple[type["_LazyInitLock"], tuple[()]]:
        return type(self), ()


@format_docstring(_MODEL_API_DOC)
class MemoryAugmentedJudge(Judge):
    """
    A judge augmented with dual memory systems.

    This judge enhances evaluation with:
    - Semantic Memory: Distilled guidelines from past feedback
    - Episodic Memory: Retrieved similar examples from past feedback

    The judge maintains state across evaluations and provides the exact same
    interface as the original judge. Memories are managed internally.

    Args:
        base_judge: Base judge to augment with memory systems
        reflection_lm: {{ reflection_lm }}
        retrieval_k: Number of similar examples to retrieve from episodic memory (default: 5)
        embedding_model: {{ embedding_model }}
        embedding_dim: Dimension of embeddings (default: 512)
        retrieval_fields: {{ retrieval_fields }}
    """

    def __init__(
        self,
        base_judge: Judge,
        reflection_lm: str | None = None,
        retrieval_k: int = 5,
        embedding_model: str | None = None,
        embedding_dim: int = 512,
        retrieval_fields: list[str] | None = None,
        *,
        _defer_init: bool = False,
    ):
        # Input validation
        if not isinstance(retrieval_k, int) or retrieval_k <= 0:
            raise MlflowException(
                f"retrieval_k must be a positive integer, got {retrieval_k}",
                error_code=INVALID_PARAMETER_VALUE,
            )

        if not isinstance(embedding_dim, int) or embedding_dim <= 0:
            raise MlflowException(
                f"embedding_dim must be a positive integer, got {embedding_dim}",
                error_code=INVALID_PARAMETER_VALUE,
            )

        retrieval_fields = _validate_retrieval_fields(retrieval_fields)

        effective_base_judge = (
            base_judge._base_judge if isinstance(base_judge, MemoryAugmentedJudge) else base_judge
        )
        _check_retrieval_fields_referenced(effective_base_judge, retrieval_fields)

        super().__init__(
            name=effective_base_judge.name,
            description=effective_base_judge.description,
            aggregations=effective_base_judge.aggregations,
        )

        self._base_judge = effective_base_judge
        self._retrieval_k = retrieval_k
        self._reflection_lm = reflection_lm if reflection_lm is not None else get_default_model()
        self._embedding_model = (
            embedding_model if embedding_model is not None else get_default_embedding_model()
        )
        self._embedding_dim = embedding_dim
        self._retrieval_fields = retrieval_fields
        self._lazy_init_lock = _LazyInitLock()

        # Always store trace IDs for serialization
        self._episodic_trace_ids: list[str] = []

        if _defer_init:
            # Defer creating heavyweight DSPy objects until first use (_embedder=None signals this)
            self._base_signature = None
            self._embedder = None
            self._retrievers = None
            self._episodic_memory: list["dspy.Example"] = []
            self._semantic_memory: list[Guideline] = []
        else:
            self._initialize_dspy_components(base_judge)

    def _initialize_dspy_components(self, base_judge: Judge | None = None) -> None:
        """Initialize heavyweight DSPy components (embedder, memory index)."""
        effective_base_judge = base_judge or self._base_judge

        self._base_signature = create_dspy_signature(effective_base_judge)
        self._embedder = _build_embedder(self._embedding_model, self._embedding_dim)
        self._retrievers = None

        # Inherit memory from base_judge if it's a MemoryAugmentedJudge.
        # Episodic memory index is not built here — _add_examples_to_memory() handles it.
        if isinstance(base_judge, MemoryAugmentedJudge):
            self._semantic_memory = copy.deepcopy(base_judge._semantic_memory)
            self._episodic_trace_ids = base_judge._episodic_trace_ids.copy()
            if base_judge._episodic_memory:
                self._episodic_memory = copy.deepcopy(base_judge._episodic_memory)
            elif self._episodic_trace_ids:
                self._episodic_memory = self._reconstruct_episodic_memory()
            else:
                self._episodic_memory: list["dspy.Example"] = []
        else:
            self._episodic_memory: list["dspy.Example"] = []
            self._semantic_memory: list[Guideline] = []

    def __call__(
        self,
        *,
        inputs: Any = None,
        outputs: Any = None,
        expectations: dict[str, Any] | None = None,
        trace: Trace | None = None,
    ) -> Assessment | list[Assessment]:
        self._lazy_init()

        is_builtin = isinstance(self._base_judge, BuiltInScorer)
        if isinstance(self._base_judge, _BUILTIN_SCORERS_WITH_REQUIRED_FIELDS):
            fields = resolve_scorer_fields(
                trace,
                self._base_judge,
                inputs,
                outputs,
                expectations,
                model=self.model,
                extract_expectations=True,
            )
            _validate_required_fields(
                fields, self._base_judge, f"{type(self._base_judge).__name__} scorer"
            )
            inputs = fields.inputs
            outputs = fields.outputs
            expectations = fields.expectations
        elif trace is not None:
            inputs = resolve_inputs_from_trace(inputs, trace)
            outputs = resolve_outputs_from_trace(outputs, trace)
            expectations = resolve_expectations_from_trace(expectations, trace)

        guidelines = self.guidelines
        query_kwargs = {
            "inputs": inputs,
            "outputs": outputs,
            "expectations": expectations,
            "trace": trace,
        }
        retrieved_results = retrieve_relevant_examples(
            retrievers=self._retrievers,
            examples=self._episodic_memory,
            query_kwargs=query_kwargs,
            embedding_model=self._embedding_model,
            retrieval_k=self._retrieval_k,
        )

        relevant_examples = [example for example, _ in retrieved_results]
        retrieved_trace_ids = [trace_id for _, trace_id in retrieved_results]

        instructions = self._build_augmented_instructions(
            guidelines, relevant_examples, include_base_instructions=not is_builtin
        )
        if isinstance(self._base_judge, InstructionsJudge):
            # Preserve agentic tool-calling for {{ trace }} judges. Only _instructions is
            # reassigned on the per-call copy, so memory cannot bleed across scored rows.
            scoring_judge = self._base_judge.model_copy()
            scoring_judge._instructions = instructions
            prediction = scoring_judge(**query_kwargs)
        elif is_builtin:
            scoring_judge = self._base_judge.model_copy()
            parameters = inspect.signature(scoring_judge.__call__).parameters
            # Let the scorer render its criterion, select its API, and retain span assessments.
            with _additional_judge_instructions(instructions):
                prediction = scoring_judge(**{
                    name: value for name, value in query_kwargs.items() if name in parameters
                })
        else:
            import dspy

            # Other Judges need not accept InstructionsJudge's keywords or use _instructions.
            # Score their declared fields through an augmented signature instead.
            signature = self._base_signature.with_instructions(instructions).with_updated_fields(
                "result", type_=self.feedback_value_type
            )
            model = getattr(self._base_judge, "model", None) or get_default_model()
            with dspy.context(lm=construct_dspy_lm(model)):
                response = dspy.Predict(signature)(**{
                    name: query_kwargs[name] for name in signature.input_fields
                })
            prediction = Feedback(
                name=self.name,
                value=response.result,
                rationale=response.rationale,
                source=AssessmentSource(
                    source_type=AssessmentSourceType.LLM_JUDGE, source_id=model
                ),
            )

        # Reset metadata["guideline"], which the UI renders as a short per-assertion label, to
        # the base criterion so retrieved examples aren't persisted onto every assessment.
        assessments = prediction if isinstance(prediction, list) else [prediction]
        for assessment in assessments:
            metadata = {**(assessment.metadata or {})}
            if isinstance(self._base_judge, InstructionsJudge) and "guideline" in metadata:
                metadata["guideline"] = self._base_judge.instructions
            if retrieved_trace_ids:
                metadata["retrieved_example_trace_ids"] = retrieved_trace_ids
            assessment.metadata = metadata

        return prediction

    def _build_augmented_instructions(
        self,
        guidelines: list[str],
        examples: list["dspy.Example"],
        *,
        include_base_instructions: bool = True,
    ) -> str:
        """Build instructions augmented with MemAlign guidelines and retrieved examples.

        Section order (examples, then guidelines) and header wording match the DSPy
        signature this replaced, whose fields were prepended in that order.
        """
        parts = [self._base_judge.instructions] if include_base_instructions else []

        if examples:
            parts.append(f"\n\nExample Judgements ({len(examples)}):")
            parts.append(EXAMPLES_SECTION_HEADER)
            for i, example in enumerate(examples, 1):
                example_dict = {
                    k: v for k, v in example.items() if not k.startswith("dspy_") and k != "trace"
                }
                if hasattr(example, "trace") and example.trace is not None:
                    example_dict["trace"] = value_to_embedding_text(example.trace)
                parts.append(f"  Example {i}: {example_dict}")

        if guidelines:
            parts.append(f"\n\nDistilled Guidelines ({len(guidelines)}):")
            parts.append(GUIDELINES_SECTION_HEADER)
            parts.extend(f"  - {guideline}" for guideline in guidelines)

        return "\n".join(parts)

    @property
    def name(self) -> str:
        return self._base_judge.name

    @property
    def instructions(self) -> str:
        instructions = self._base_judge.instructions
        if self._semantic_memory:
            instructions += f"\n\nDistilled Guidelines ({len(self._semantic_memory)}):\n"
            for guideline in self._semantic_memory:
                instructions += f"  - {guideline.guideline_text}\n"
        return instructions

    @property
    def guidelines(self) -> list[str]:
        """
        The distilled guidelines in this judge's semantic memory, in order.

        Use the positions in this list as the ``guideline_indices`` for :py:meth:`unalign`.

        Example:
            .. code-block:: python

                aligned_judge = judge.align(traces=traces, optimizer=MemAlignOptimizer())
                for i, guideline in enumerate(aligned_judge.guidelines):
                    print(i, guideline)
        """
        return [g.guideline_text for g in self._semantic_memory]

    @property
    def model(self) -> str | None:
        return getattr(self._base_judge, "model", None)

    @property
    def feedback_value_type(self) -> Any:
        return self._base_judge.feedback_value_type

    def get_input_fields(self) -> list[JudgeField]:
        return self._base_judge.get_input_fields()

    @property
    def kind(self) -> ScorerKind:
        return ScorerKind.MEMORY_AUGMENTED

    def model_dump(self, **kwargs) -> dict[str, Any]:
        base_judge_data = self._base_judge.model_dump(**kwargs)

        memory_augmented_data = {
            "base_judge": base_judge_data,
            "episodic_trace_ids": self._episodic_trace_ids,
            "semantic_memory": [g.model_dump() for g in self._semantic_memory],
            **{field: getattr(self, f"_{field}") for field in _CONFIG_FIELDS},
        }

        serialized = SerializedScorer(
            name=self.name,
            description=self.description,
            aggregations=self.aggregations,
            mlflow_version=mlflow.__version__,
            serialization_version=_SERIALIZATION_VERSION,
            memory_augmented_judge_data=memory_augmented_data,
        )
        return asdict(serialized)

    @classmethod
    def _from_serialized(
        cls,
        serialized: SerializedScorer,
    ) -> "MemoryAugmentedJudge":
        # Import here to avoid circular dependency: base.py imports MemoryAugmentedJudge
        from mlflow.genai.scorers.base import Scorer

        data = serialized.memory_augmented_judge_data

        base_judge_serialized = SerializedScorer(**data["base_judge"])
        base_judge = Scorer.model_validate(base_judge_serialized)

        # Use constructor with _defer_init=True to skip heavyweight DSPy initialization
        instance = cls(
            base_judge=base_judge,
            reflection_lm=data.get("reflection_lm"),
            retrieval_k=data.get("retrieval_k", 5),
            embedding_model=data.get("embedding_model"),
            embedding_dim=data.get("embedding_dim", 512),
            retrieval_fields=data.get("retrieval_fields"),
            _defer_init=True,
        )
        # The constructor takes these from the base judge; restore the values set on this judge.
        instance.description = serialized.description
        instance.aggregations = serialized.aggregations

        # Restore semantic memory and episodic trace IDs for lazy loading
        instance._semantic_memory = [Guideline(**g) for g in data["semantic_memory"]]
        instance._episodic_trace_ids = data.get("episodic_trace_ids") or []

        return instance

    def _create_copy(self) -> "MemoryAugmentedJudge":
        """
        Override base _create_copy for Scorer.register().

        The base implementation uses model_copy(deep=True), which fails because
        DSPy objects (_embedder, _retrievers) contain thread locks that can't be
        pickled. We create a new instance with _defer_init=True and store trace
        IDs for lazy reconstruction.
        """
        judge_copy = MemoryAugmentedJudge(
            base_judge=self._base_judge,
            reflection_lm=self._reflection_lm,
            retrieval_k=self._retrieval_k,
            embedding_model=self._embedding_model,
            embedding_dim=self._embedding_dim,
            retrieval_fields=self._retrieval_fields,
            _defer_init=True,
        )
        judge_copy._semantic_memory = copy.deepcopy(self._semantic_memory)
        judge_copy._episodic_trace_ids = self._episodic_trace_ids.copy()
        self._copy_scorer_settings(judge_copy)

        return judge_copy

    def _copy_scorer_settings(self, target: "MemoryAugmentedJudge") -> None:
        # Keep settings changed on this judge (timeout, aggregations, ...) instead of the
        # base judge's. `name` is a read-only property backed by the base judge. Registration
        # state (backend, version, sampling config) is not copied, matching a fresh judge.
        for field in type(self).model_fields.keys() - {"name"}:
            setattr(target, field, copy.deepcopy(getattr(self, field)))
        target._pass_if = self._pass_if

    def _reconstruct_episodic_memory(self) -> list["dspy.Example"]:
        # Judges registered before IDs were deduped hold one entry per example.
        trace_ids = list(dict.fromkeys(self._episodic_trace_ids))
        if not trace_ids:
            return []

        examples = []
        missing_ids = []
        # Sequential fetches dominate load time for large memories (one REST round trip each).
        # Same knob and default as the parallel get_trace refresh in the genai evaluation harness.
        max_workers = max(1, min(len(trace_ids), MLFLOW_GENAI_EVAL_MAX_WORKERS.get()))
        with ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="MLflowMemAlignTraceFetch"
        ) as executor:
            # map yields in input order, so examples stay in trace_ids order. Keep the iterator
            # inline so an error while converting closes it and cancels the pending fetches.
            for trace_id, trace in zip(
                trace_ids,
                map_with_context(
                    executor, lambda tid: mlflow.get_trace(tid, silent=True), trace_ids
                ),
                strict=True,
            ):
                if trace is not None:
                    examples.extend(trace_to_dspy_example(trace, self._base_judge))
                else:
                    missing_ids.append(trace_id)

        if missing_ids:
            _logger.warning(
                f"Could not find {len(missing_ids)} traces for episodic memory reconstruction. "
                f"Missing trace IDs: {missing_ids[:5]}"
                f"{'...' if len(missing_ids) > 5 else ''}. "
                f"Judge will operate with partial memory "
                f"({len(trace_ids) - len(missing_ids)}/{len(trace_ids)} traces)."
            )

        return examples

    def _lazy_init(self) -> None:
        """
        Lazily initialize DSPy components and episodic memory from stored trace IDs.

        This method is called on first use (e.g., __call__) when the judge was created
        with _defer_init=True. It:
        1. Creates the embedder
        2. Fetches traces by ID and reconstructs episodic memory
        3. Builds the episodic memory search index

        No-op if already initialized (checked via _embedder not being None). Concurrent callers
        wait for the load. If it fails, the error is raised and the next call retries.
        """
        # Check _embedder only under the lock: it is set before the memory is loaded.
        with self._lazy_init_lock:
            if self._embedder is not None:
                return

            self._base_signature = create_dspy_signature(self._base_judge)
            self._embedder = _build_embedder(self._embedding_model, self._embedding_dim)
            try:
                # Non-empty when a previous attempt fetched the traces but failed to embed them;
                # reuse them so each retry does not fetch every trace again.
                if not self._episodic_memory:
                    self._episodic_memory = self._reconstruct_episodic_memory()

                if self._episodic_memory:
                    self._build_episodic_memory()
            except BaseException:  # includes KeyboardInterrupt, e.g. an interrupted notebook cell
                self._embedder = None
                raise

    def unalign(
        self,
        traces: list[Trace] | None = None,
        guideline_indices: list[int] | None = None,
    ) -> "MemoryAugmentedJudge":
        """
        Remove feedback traces or distilled guidelines from memory and return an updated judge.

        Pass ``guideline_indices`` when the feedback examples are still useful but some distilled
        guidelines are wrong, too broad, or contradictory: exactly those guidelines are dropped,
        and episodic memory (examples and trace IDs) is kept.

        Pass ``traces`` when the feedback on those traces is incorrect or outdated. Their
        examples are removed from episodic memory, and guidelines are dropped based on
        ``source_trace_ids``:

        - Guidelines where all source traces were removed are deleted
        - Guidelines with at least one remaining source trace are retained

        Both can be passed in one call. ``guideline_indices`` always refer to
        :py:attr:`guidelines` as it was before the call. This judge is not modified, and the
        returned judge keeps its MemAlign settings and scorer settings such as ``timeout`` and
        ``aggregations``. As with other judges, ``register()`` persists the name, description,
        and aggregations; ``timeout`` set on this judge is kept only in memory. An empty
        ``traces`` or ``guideline_indices`` list removes nothing, and if nothing is left to
        remove, a warning is logged and this judge is returned.

        Args:
            traces: Traces containing feedback to remove from memory. Only traces with
                feedback matching this judge's name will be removed.
            guideline_indices: 0-based positions in :py:attr:`guidelines` of the guidelines to
                remove.

        Returns:
            Updated MemoryAugmentedJudge with the specified traces and guidelines removed.

        Example:
            .. code-block:: python

                import mlflow
                from mlflow.genai.judges import make_judge
                from mlflow.genai.judges.optimizers import MemAlignOptimizer

                # Assuming `all_traces` contains human feedback for the judge
                aligned_judge = judge.align(traces=all_traces, optimizer=MemAlignOptimizer())

                # Drop feedback that was incorrect
                aligned_judge_v2 = aligned_judge.unalign(traces=bad_traces)

                # Drop specific distilled guidelines, keeping all feedback examples
                for i, guideline in enumerate(aligned_judge.guidelines):
                    print(i, guideline)
                aligned_judge_v3 = aligned_judge.unalign(guideline_indices=[3, 17])
        """
        if traces is None and guideline_indices is None:
            raise MlflowException.invalid_parameter_value(
                "unalign requires `traces`, `guideline_indices`, or both."
            )
        # Like an empty `traces` list, an empty `guideline_indices` list removes nothing.
        if guideline_indices:
            self._validate_guideline_indices(guideline_indices)
        indices_to_remove = set(guideline_indices or ())
        if traces is None and not indices_to_remove:
            _logger.warning("No guideline indices provided; nothing to remove")
            return self

        # An empty `traces` list (e.g. a search that matched nothing) only warns, without
        # loading memory, so it can be combined with an index-only removal.
        if traces is not None:
            # A judge loaded from the registry holds only trace IDs until its episodic memory is
            # reconstructed. Without this, the check below would find nothing to remove and
            # silently return an unchanged judge that still contains the retracted feedback.
            if traces:
                self._lazy_init()

            trace_ids_to_remove = {trace.info.trace_id for trace in traces}

            if any(
                getattr(ex, "_trace_id", None) in trace_ids_to_remove
                for ex in self._episodic_memory
            ):
                new_judge = MemoryAugmentedJudge(
                    base_judge=self._base_judge,
                    reflection_lm=self._reflection_lm,
                    retrieval_k=self._retrieval_k,
                    embedding_model=self._embedding_model,
                    embedding_dim=self._embedding_dim,
                    retrieval_fields=self._retrieval_fields,
                )
                self._copy_scorer_settings(new_judge)
                new_judge._episodic_memory = list(self._episodic_memory)
                new_judge._episodic_trace_ids = list(self._episodic_trace_ids)
                new_judge._semantic_memory = [
                    copy.deepcopy(g)
                    for i, g in enumerate(self._semantic_memory)
                    if i not in indices_to_remove
                ]

                new_judge._apply_unalign_inplace(trace_ids_to_remove)
                new_judge._build_episodic_memory()

                _logger.debug(
                    f"Removed {len(traces)} traces and {len(indices_to_remove)} guidelines from "
                    f"memory. Episodic memory size: {len(new_judge._episodic_memory)} examples, "
                    f"Semantic memory size: {len(new_judge._semantic_memory)} guidelines."
                )
                return new_judge

            _logger.warning("No feedback records found for the provided traces")
            if not indices_to_remove:
                return self

        # Guideline-only removal. Deferred judges stay deferred (no trace fetch or embedding).
        # Fully initialized judges share the embedder and retrievers, which __call__ only reads,
        # so nothing is re-embedded. Share only when init is known complete: the retrievers are
        # built, or there were no trace IDs to load. Otherwise (e.g. another thread is
        # mid-_lazy_init) the copy initializes itself.
        new_judge = self._create_copy()
        if self._retrievers is not None or (
            self._embedder is not None and not self._episodic_trace_ids
        ):
            new_judge._base_signature = self._base_signature
            new_judge._embedder = self._embedder
            new_judge._retrievers = self._retrievers
            new_judge._episodic_memory = list(self._episodic_memory)
        new_judge._semantic_memory = [
            g for i, g in enumerate(new_judge._semantic_memory) if i not in indices_to_remove
        ]
        return new_judge

    def _validate_guideline_indices(self, guideline_indices: Any) -> None:
        count = len(self._semantic_memory)
        if count == 0:
            raise MlflowException(
                "This judge has no guidelines to remove.",
                error_code=INVALID_PARAMETER_VALUE,
            )
        valid_range = f"0 to {count - 1}"
        if not isinstance(guideline_indices, list) or not guideline_indices:
            raise MlflowException(
                f"guideline_indices must be a non-empty list of integers in the range "
                f"{valid_range}, got {guideline_indices!r}",
                error_code=INVALID_PARAMETER_VALUE,
            )
        for i in guideline_indices:
            if isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < count:
                raise MlflowException(
                    f"Invalid guideline index {i!r}. Indices must be integers in the range "
                    f"{valid_range}.",
                    error_code=INVALID_PARAMETER_VALUE,
                )
        if len(set(guideline_indices)) != len(guideline_indices):
            raise MlflowException(
                f"guideline_indices must not contain duplicates, got {guideline_indices!r}",
                error_code=INVALID_PARAMETER_VALUE,
            )

    def _in_memory_fingerprint(self, trace_id: str) -> frozenset[tuple[str | None, int | None]]:
        return _generate_fingerprint(
            ex for ex in self._episodic_memory if getattr(ex, "_trace_id", None) == trace_id
        )

    def _apply_unalign_inplace(self, trace_ids_to_remove: set[str]) -> None:
        # Mutates self; does not rebuild the episodic search index (caller's responsibility).
        self._episodic_memory = [
            ex
            for ex in self._episodic_memory
            if getattr(ex, "_trace_id", None) not in trace_ids_to_remove
        ]
        self._episodic_trace_ids = [
            tid for tid in self._episodic_trace_ids if tid not in trace_ids_to_remove
        ]
        # Drop a guideline only when ALL of its source traces are being removed —
        # i.e., retain ``g`` if ``source_trace_ids`` has at least one tid outside the
        # remove set, or if it has no recorded sources (user-provided guidelines).
        # A cross-trace guideline aggregates signal from each of its source traces,
        # so refreshing one source doesn't invalidate the signal that came from the
        # others.
        self._semantic_memory = [
            g
            for g in self._semantic_memory
            if g.source_trace_ids is None
            or any(tid not in trace_ids_to_remove for tid in g.source_trace_ids)
        ]

    def _distill_new_guidelines(self, new_examples: list["dspy.Example"]) -> None:
        """
        Distill new guidelines from newly added examples and add to semantic memory.

        Args:
            new_examples: The examples that were just added (not all examples)
        """
        existing_guideline_texts = self.guidelines
        new_guidelines = distill_guidelines(
            examples=new_examples,
            judge_instructions=self._base_judge.instructions,
            reflection_lm=self._reflection_lm,
            existing_guidelines=existing_guideline_texts,
        )
        self._semantic_memory.extend(new_guidelines)
        _logger.debug(
            f"Distilled {len(new_guidelines)} new guidelines from {len(new_examples)} new "
            f"examples. Semantic memory now has {len(self._semantic_memory)} guidelines."
        )

    def _build_episodic_memory(self) -> None:
        """Build episodic memory search index from examples."""
        import dspy.retrievers

        query_fields = get_query_fields(self._base_signature, self._retrieval_fields)
        if not query_fields:
            raise MlflowException(
                "Unable to build episodic memory: no suitable input field found in judge "
                "instructions. Please ensure the judge instructions reference at least one of "
                "the following fields: inputs, outputs, expectations, conversation, trace.",
                error_code=INTERNAL_ERROR,
            )

        # Read fields with .get(): getattr(example, "inputs") is the bound Example.inputs method.
        # Drop examples with no value for any query field; they can never be retrieved.
        episodic_memory = [
            example
            for example in self._episodic_memory
            if any(example.get(field) for field in query_fields)
        ]

        # One index per field. positions maps each corpus entry back to its episodic index.
        retrievers = {}
        for field in query_fields:
            corpus = []
            positions = []
            for i, example in enumerate(episodic_memory):
                if value := example.get(field):
                    corpus.append(
                        truncate_to_token_limit(
                            value_to_embedding_text(value),
                            self._embedding_model,
                            model_type="embedding",
                        )
                    )
                    positions.append(i)
            retriever = dspy.retrievers.Embeddings(
                embedder=self._embedder,
                corpus=corpus,
                k=self._retrieval_k,
            )
            retrievers[field] = (retriever, positions)

        _logger.debug(
            "Built episodic memory for %d examples; corpus sizes by field: %s",
            len(episodic_memory),
            {field: len(positions) for field, (_, positions) in retrievers.items()},
        )

        # Publish after all indexes are built. These are two separate assignments; that is safe
        # because rebuilds only run on judges not yet shared, or during lazy init.
        self._episodic_memory = episodic_memory
        self._retrievers = retrievers

    def _add_examples_to_memory(self, examples: list["dspy.Example"]) -> None:
        """Add examples by updating both episodic memory and semantic memory.

        Args:
            examples: Examples to add
        """
        # Update episodic memory and trace IDs
        self._episodic_memory.extend(examples)
        # One trace can yield several examples; store each trace ID once, in first-seen order.
        new_ids = (ex._trace_id for ex in examples if hasattr(ex, "_trace_id"))
        self._episodic_trace_ids = list(dict.fromkeys([*self._episodic_trace_ids, *new_ids]))
        self._build_episodic_memory()

        # Update semantic memory
        self._distill_new_guidelines(examples)


@format_docstring(_MODEL_API_DOC)
class MemAlignOptimizer(AlignmentOptimizer):
    """
    MemAlign alignment optimizer using dual memory systems.

    This optimizer creates a memory-augmented judge that learns from feedback
    through two complementary mechanisms:

    **Semantic Memory** - Distills general guidelines from feedback:
        - LLM extracts patterns from feedback records
        - Guidelines describe user preferences and expectations
        - Applied as context to all future evaluations

    **Episodic Memory** - Retrieves similar past examples:
        - Stores feedback records with embeddings
        - Finds most similar examples during evaluation
        - Provides concrete examples as evaluation context

    The returned judge is a MemoryAugmentedJudge that maintains memory state.

    Args:
        reflection_lm: {{ reflection_lm }}
        retrieval_k: Number of similar examples to retrieve from episodic memory (default: 5)
        embedding_model: {{ embedding_model }}
        embedding_dim: Dimension of embeddings (default: 512)
        retrieval_fields: {{ optimizer_retrieval_fields }}

    Note:
        The number of parallel threads for LLM calls during guideline distillation can be
        configured via the ``MLFLOW_GENAI_OPTIMIZE_MAX_WORKERS`` environment variable
        (default: 8). Increasing this value can speed up alignment when processing many
        feedback examples, but may increase API rate limit errors. A judge loaded from the
        registry fetches its episodic-memory traces in parallel on first use, with up to
        ``MLFLOW_GENAI_EVAL_MAX_WORKERS`` threads (default: 10).

    Example:
        .. code-block:: python

            import mlflow
            from mlflow.genai.judges import make_judge
            from mlflow.genai.judges.optimizers import MemAlignOptimizer

            judge = make_judge(name="quality", instructions="...", model="openai:/gpt-4")
            optimizer = MemAlignOptimizer(
                reflection_lm="openai:/gpt-4o-mini",
                retrieval_k=3,
                embedding_model="openai:/text-embedding-3-small",
            )

            # Assuming `traces` contains human feedback for the judge
            optimized_judge = judge.align(traces=traces, optimizer=optimizer)
            result = optimized_judge(inputs="...", outputs="...")
    """

    def __init__(
        self,
        reflection_lm: str | None = None,
        retrieval_k: int = 5,
        embedding_model: str | None = None,
        embedding_dim: int = 512,
        retrieval_fields: list[str] | None = None,
    ):
        _check_dspy_installed()
        self._reflection_lm = reflection_lm if reflection_lm is not None else get_default_model()
        self._retrieval_k = retrieval_k
        self._embedding_model = (
            embedding_model if embedding_model is not None else get_default_embedding_model()
        )
        self._embedding_dim = embedding_dim
        self._retrieval_fields = _validate_retrieval_fields(retrieval_fields)

    def align(self, judge: Judge, traces: list[Trace]) -> MemoryAugmentedJudge:
        """
        Align a judge with human feedback from traces.

        When ``judge`` is already a :py:class:`MemoryAugmentedJudge` (e.g., the
        result of a prior ``align`` call), per-trace behavior is:

        - Traces whose human assessments are byte-identical to what is already
          in memory are skipped — no LM call, no index rebuild.
        - Traces in memory whose assessments have been edited, added, or
          partially removed are refreshed: stale episodes are dropped and
          replaced with examples derived from the current trace state.
        - Traces not yet in memory are added.
        - Traces whose human assessments have been *fully* removed raise
          :py:class:`MlflowException`. To remove a trace's contribution to
          memory, call :py:meth:`MemoryAugmentedJudge.unalign` directly —
          re-aligning with empty assessments is not a supported retraction
          path. Likewise, traces that have never had any human assessments
          for ``judge.name`` raise rather than being silently skipped.

        Args:
            judge: Judge to align (or re-align if already a
                :py:class:`MemoryAugmentedJudge`).
            traces: Traces containing human feedback.

        Returns:
            Memory-augmented judge aligned with feedback.
        """
        # Re-aligning with a default optimizer (e.g. Judge.align) keeps the judge's fields.
        retrieval_fields = self._retrieval_fields
        if retrieval_fields is None and isinstance(judge, MemoryAugmentedJudge):
            retrieval_fields = judge._retrieval_fields
        # Checked before the try so the error is not rewrapped as INTERNAL_ERROR.
        _check_retrieval_fields_referenced(judge, retrieval_fields)

        try:
            if not traces:
                raise MlflowException(
                    "No traces provided for alignment", error_code=INVALID_PARAMETER_VALUE
                )

            _logger.debug(f"Starting MemAlign alignment with {len(traces)} traces")

            memory_judge = MemoryAugmentedJudge(
                base_judge=judge,
                reflection_lm=self._reflection_lm,
                retrieval_k=self._retrieval_k,
                embedding_model=self._embedding_model,
                embedding_dim=self._embedding_dim,
                retrieval_fields=retrieval_fields,
            )

            # Build resolved examples once per incoming trace; reused for both change
            # detection and memory updates. Last-write-wins on duplicate trace_ids gives
            # us in-batch dedup for free (handles align(judge, [t, t])).
            examples_by_trace = {
                trace.info.trace_id: trace_to_dspy_example(trace, judge) for trace in traces
            }

            # Classify each trace as: emptied-from-memory (retraction attempt),
            # never-had-feedback (user error), skip (identical to memory), refresh
            # (in memory but assessments changed), or new (not in memory).
            trace_ids_with_empty_assessments: set[str] = set()
            trace_ids_with_no_feedback: set[str] = set()
            trace_ids_to_refresh: set[str] = set()
            examples_to_align: list["dspy.Example"] = []
            for tid, examples in examples_by_trace.items():
                new_fp = _generate_fingerprint(examples)
                old_fp = memory_judge._in_memory_fingerprint(tid)
                if not examples:
                    # Any trace that resolves to zero examples blocks the call. We
                    # split the two cases so the error message points at the right
                    # remediation: unalign() for retraction, log_feedback() for
                    # missing feedback. Both are loud rather than silently dropped
                    # because mixing one with valid traces would otherwise hide a
                    # likely user bug (wrong trace IDs / missing feedback / etc.).
                    if old_fp:
                        trace_ids_with_empty_assessments.add(tid)
                    else:
                        trace_ids_with_no_feedback.add(tid)
                elif not old_fp:
                    examples_to_align.extend(examples)
                elif old_fp != new_fp:
                    trace_ids_to_refresh.add(tid)
                    examples_to_align.extend(examples)

            if trace_ids_with_empty_assessments:
                raise MlflowException(
                    f"Cannot retract feedback by re-aligning with empty assessments. "
                    f"{len(trace_ids_with_empty_assessments)} trace(s) had their human "
                    f"assessments removed: {sorted(trace_ids_with_empty_assessments)}. "
                    f"Use unalign(traces=...) to remove traces from memory.",
                    error_code=INVALID_PARAMETER_VALUE,
                )

            if trace_ids_with_no_feedback:
                raise MlflowException(
                    f"No valid feedback records found for {len(trace_ids_with_no_feedback)} "
                    f"trace(s): {sorted(trace_ids_with_no_feedback)}. Ensure traces contain "
                    f"human assessments with name '{judge.name}'.",
                    error_code=INVALID_PARAMETER_VALUE,
                )

            if not examples_to_align:
                # Reachable only when every incoming trace was a no-op skip; the
                # raises above already cover all empty-example paths. Skip can
                # only fire when ``judge`` is already a MemoryAugmentedJudge — a
                # vanilla Judge has no in-memory fingerprints to match against.
                assert isinstance(judge, MemoryAugmentedJudge)
                if get_query_fields(memory_judge._base_signature, judge._retrieval_fields) == (
                    get_query_fields(memory_judge._base_signature, retrieval_fields)
                ):
                    _logger.debug("MemAlign alignment skipped: all traces unchanged in memory.")
                    return judge
                # Memory is unchanged but the retrieval fields are not: rebuild the index.
                memory_judge._build_episodic_memory()
                _logger.debug("MemAlign rebuilt episodic memory index for new retrieval_fields.")
                return memory_judge

            if trace_ids_to_refresh:
                memory_judge._apply_unalign_inplace(trace_ids_to_refresh)

            memory_judge._add_examples_to_memory(examples_to_align)

            _logger.debug(
                f"MemAlign alignment completed: "
                f"refreshed={len(trace_ids_to_refresh)}, "
                f"added={len(examples_to_align)} examples."
            )
            return memory_judge

        except Exception as e:
            _logger.error(f"MemAlign alignment failed: {e}", exc_info=True)
            raise MlflowException(
                f"Alignment optimization failed: {e!s}", error_code=INTERNAL_ERROR
            ) from e
