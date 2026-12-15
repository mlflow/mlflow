"""Dev-only: check whether the registered aligned judge keeps its MemAlign memory."""

import mlflow
from mlflow.genai.judges.alignment.evaluate import _ensure_active_experiment
from mlflow.genai.scorers.registry import get_scorer

EXP = "4099758989278055"

_ensure_active_experiment(EXP)
judge = get_scorer(name="correctness", experiment_id=EXP)
print("get_scorer type:", type(judge).__name__)
print("episodic trace ids stored:", len(judge._episodic_trace_ids))

# reconstruct like the judge does on first use, then count examples
examples = judge._reconstruct_episodic_memory()
print("episodic examples reconstructed:", len(examples))
sem = judge._semantic_memory
print("semantic memory entries:", len(sem) if hasattr(sem, "__len__") else "?")
if sem and isinstance(sem, list):
    print("first guideline:", str(sem[0])[:120])
