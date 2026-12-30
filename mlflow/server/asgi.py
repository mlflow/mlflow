"""Default ASGI application for the MLflow tracking server."""

from mlflow.server.fastapi_app import create_fastapi_app

app = create_fastapi_app()
