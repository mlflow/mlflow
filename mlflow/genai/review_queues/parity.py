from mlflow.environment_variables import MLFLOW_ENABLE_REVIEW_QUEUE_PARITY


def is_review_queue_parity_enabled() -> bool:
    return MLFLOW_ENABLE_REVIEW_QUEUE_PARITY.get()
