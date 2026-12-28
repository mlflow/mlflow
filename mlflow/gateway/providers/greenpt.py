from mlflow.gateway.config import _OpenAICompatibleConfig
from mlflow.gateway.providers.openai_compatible import OpenAICompatibleProvider


class GreenPTProvider(OpenAICompatibleProvider):
    DISPLAY_NAME = "GreenPT"
    CONFIG_TYPE = _OpenAICompatibleConfig
    DEFAULT_API_BASE = "https://api.greenpt.ai/v1"
