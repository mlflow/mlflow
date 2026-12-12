from mlflow.entities.secret_info import SecretInfo

# Secrets were originally scoped to the AI Gateway; keep the old name importable.
GatewaySecretInfo = SecretInfo

__all__ = ["GatewaySecretInfo"]
