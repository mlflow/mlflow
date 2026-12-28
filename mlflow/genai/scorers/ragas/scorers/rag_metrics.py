from __future__ import annotations

from typing import ClassVar

from ragas.embeddings.base import Embeddings

from mlflow.genai.judges.builtin import _MODEL_API_DOC
from mlflow.genai.scorers.ragas import RagasScorer
from mlflow.utils.annotations import experimental
from mlflow.utils.docstring_utils import format_docstring

_EMBEDDINGS_API_DOC = {
    "embeddings": """Embeddings to use. Must be a subclass of
        ``ragas.embeddings.base.Embeddings``. Default embeddings are OpenAI embeddings.""",
}


@format_docstring(_MODEL_API_DOC)
class ContextPrecision(RagasScorer):
    """
    Evaluates whether relevant nodes in the retrieval context are ranked higher than
    irrelevant ones.

    Args:
        model: {{ model }}
        **metric_kwargs: Additional metric-specific parameters

    Examples:
        .. code-block:: python

            from mlflow.genai.scorers.ragas import ContextPrecision

            scorer = ContextPrecision(model="openai:/gpt-4")
            feedback = scorer(trace=trace)
    """

    metric_name: ClassVar[str] = "ContextPrecision"


@experimental(version="3.14.0")
@format_docstring(_MODEL_API_DOC)
class ContextUtilization(RagasScorer):
    """
    Evaluates how effectively the retrieved context is utilized in the generated response.

    Args:
        model: {{ model }}
        **metric_kwargs: Additional metric-specific parameters

    Examples:
        .. code-block:: python

            from mlflow.genai.scorers.ragas import ContextUtilization

            scorer = ContextUtilization(model="openai:/gpt-4")
            feedback = scorer(trace=trace)
    """

    metric_name: ClassVar[str] = "ContextUtilization"


class NonLLMContextPrecisionWithReference(RagasScorer):
    """
    Deterministic metric that evaluates context precision using non-LLM methods using expectations.

    The retrieved contexts are taken from the retriever spans of the trace and compared against
    the documents given in ``expectations["expected_retrieved_context"]``.

    Args:
        **metric_kwargs: Additional metric-specific parameters

    Examples:
        .. code-block:: python

            from mlflow.genai.scorers.ragas import NonLLMContextPrecisionWithReference

            scorer = NonLLMContextPrecisionWithReference()
            feedback = scorer(
                trace=trace,
                expectations={
                    "expected_retrieved_context": [{"content": "Expected document text"}]
                },
            )
    """

    metric_name: ClassVar[str] = "NonLLMContextPrecisionWithReference"


@format_docstring(_MODEL_API_DOC)
class ContextRecall(RagasScorer):
    """
    Evaluates whether the retrieval context contains all necessary information.

    Args:
        model: {{ model }}
        **metric_kwargs: Additional metric-specific parameters

    Examples:
        .. code-block:: python

            from mlflow.genai.scorers.ragas import ContextRecall

            scorer = ContextRecall(model="openai:/gpt-4")
            feedback = scorer(trace=trace)
    """

    metric_name: ClassVar[str] = "ContextRecall"


class NonLLMContextRecall(RagasScorer):
    """
    Deterministic metric that evaluates context recall without using an LLM.

    The retrieved contexts are taken from the retriever spans of the trace and compared against
    the documents given in ``expectations["expected_retrieved_context"]``.

    Args:
        **metric_kwargs: Additional metric-specific parameters

    Examples:
        .. code-block:: python

            from mlflow.genai.scorers.ragas import NonLLMContextRecall

            scorer = NonLLMContextRecall()
            feedback = scorer(
                trace=trace,
                expectations={
                    "expected_retrieved_context": [{"content": "Expected document text"}]
                },
            )
    """

    metric_name: ClassVar[str] = "NonLLMContextRecall"


@format_docstring(_MODEL_API_DOC)
class ContextEntityRecall(RagasScorer):
    """
    Evaluates entity recall in the retrieval context.

    Args:
        model: {{ model }}
        **metric_kwargs: Additional metric-specific parameters

    Examples:
        .. code-block:: python

            from mlflow.genai.scorers.ragas import ContextEntityRecall

            scorer = ContextEntityRecall(model="openai:/gpt-4")
            feedback = scorer(trace=trace)
    """

    metric_name: ClassVar[str] = "ContextEntityRecall"


@format_docstring(_MODEL_API_DOC)
class NoiseSensitivity(RagasScorer):
    """
    Evaluates how sensitive the model is to noise in the retrieval context.

    Scores range from 0.0 to 1.0, and lower is better.

    Args:
        model: {{ model }}
        **metric_kwargs: Additional metric-specific parameters. If ``threshold`` is set, it is
            the maximum passing score: the feedback value is ``"yes"`` when the score is less
            than or equal to ``threshold`` and ``"no"`` otherwise.

    Examples:
        .. code-block:: python

            from mlflow.genai.scorers.ragas import NoiseSensitivity

            scorer = NoiseSensitivity(model="openai:/gpt-4")
            feedback = scorer(trace=trace)
    """

    metric_name: ClassVar[str] = "NoiseSensitivity"


@format_docstring(_MODEL_API_DOC)
class Faithfulness(RagasScorer):
    """
    Evaluates whether the output is factually consistent with the retrieval context.

    Args:
        model: {{ model }}
        **metric_kwargs: Additional metric-specific parameters

    Examples:
        .. code-block:: python

            from mlflow.genai.scorers.ragas import Faithfulness

            scorer = Faithfulness(model="openai:/gpt-4")
            feedback = scorer(trace=trace)
    """

    metric_name: ClassVar[str] = "Faithfulness"


@format_docstring(_MODEL_API_DOC | _EMBEDDINGS_API_DOC)
class AnswerRelevancy(RagasScorer):
    """
    Evaluates how relevant the response is to the input question.

    Note: This metric requires embeddings.

    Args:
        model: {{ model }}
        embeddings: {{ embeddings }}
        **metric_kwargs: Additional metric-specific parameters

    Examples:
        .. code-block:: python

            from mlflow.genai.scorers.ragas import AnswerRelevancy

            scorer = AnswerRelevancy(model="openai:/gpt-4")
            feedback = scorer(
                inputs="What is MLflow?",
                outputs="MLflow is an open-source platform for managing ML workflows.",
            )
    """

    metric_name: ClassVar[str] = "AnswerRelevancy"

    # override to have embeddings as a required parameter
    def __init__(
        self,
        model: str | None = None,
        embeddings: Embeddings | None = None,
        **metric_kwargs,
    ):
        super().__init__(
            metric_name=self.metric_name,
            model=model,
            embeddings=embeddings,
            **metric_kwargs,
        )


@format_docstring(_EMBEDDINGS_API_DOC)
class SemanticSimilarity(RagasScorer):
    """
    Evaluates the semantic similarity between the output and expected output.

    Note: This metric requires embeddings

    Args:
        embeddings: {{ embeddings }}
        **metric_kwargs: Additional metric-specific parameters

    Examples:
        .. code-block:: python

            from mlflow.genai.scorers.ragas import SemanticSimilarity

            scorer = SemanticSimilarity()
            feedback = scorer(trace=trace)
    """

    metric_name: ClassVar[str] = "SemanticSimilarity"

    # override to have embeddings as a required parameter
    def __init__(self, embeddings: Embeddings | None = None, **metric_kwargs):
        super().__init__(metric_name=self.metric_name, embeddings=embeddings, **metric_kwargs)
