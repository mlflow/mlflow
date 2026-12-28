from mlflow.gateway.config import _OpenAICompatibleConfig
from mlflow.gateway.providers.openai_compatible import OpenAICompatibleProvider
from mlflow.gateway.utils import parse_sse_lines


class GroqProvider(OpenAICompatibleProvider):
    DISPLAY_NAME = "Groq"
    CONFIG_TYPE = _OpenAICompatibleConfig
    DEFAULT_API_BASE = "https://api.groq.com/openai/v1"

    def _extract_streaming_token_usage(self, chunk: bytes) -> dict[str, int]:
        if token_usage := super()._extract_streaming_token_usage(chunk):
            return token_usage
        # Unless the client sets `stream_options.include_usage`, Groq reports the usage of a
        # stream only in `x_groq.usage` of the last chunk.
        for data in parse_sse_lines(chunk):
            if x_groq := data.get("x_groq"):
                if token_usage := self._extract_passthrough_token_usage(None, x_groq):
                    return token_usage
        return {}
