from unittest.mock import patch

import pytest

from mlflow.assistant.config import AssistantConfig, PermissionsConfig
from mlflow.assistant.providers import OllamaProvider
from mlflow.assistant.providers.base import clear_config_cache


@pytest.fixture(autouse=True)
def config_file(tmp_path):
    config_path = tmp_path / "config.json"
    clear_config_cache()
    with patch("mlflow.assistant.config.CONFIG_PATH", config_path):
        yield config_path
    clear_config_cache()


def test_update_provider_preserves_selection():
    ollama = OllamaProvider.OLLAMA_PROVIDER_NAME
    config = AssistantConfig()
    config.set_provider("claude_code", "claude-4", base_url=None)
    assert config.providers["claude_code"].selected is True

    config.update_provider(ollama, model="llama3.2", base_url="http://localhost:11434")

    assert config.providers["claude_code"].selected is True
    assert config.providers[ollama].selected is False
    assert config.providers[ollama].model == "llama3.2"
    assert config.providers[ollama].base_url == "http://localhost:11434"


def test_update_provider_creates_entry_when_missing():
    ollama = OllamaProvider.OLLAMA_PROVIDER_NAME
    config = AssistantConfig()
    assert ollama not in config.providers

    config.update_provider(ollama, model="llama3.2", base_url="http://localhost:11434")

    assert ollama in config.providers
    assert config.providers[ollama].model == "llama3.2"
    assert config.providers[ollama].selected is False


def test_update_provider_does_not_deselect_existing():
    ollama = OllamaProvider.OLLAMA_PROVIDER_NAME
    config = AssistantConfig()
    config.set_provider(ollama, "llama3.2")
    assert config.providers[ollama].selected is True

    config.update_provider(ollama, base_url="http://newhost:11434")

    assert config.providers[ollama].selected is True
    assert config.providers[ollama].base_url == "http://newhost:11434"


def test_set_provider_deselects_others():
    ollama = OllamaProvider.OLLAMA_PROVIDER_NAME
    config = AssistantConfig()
    config.set_provider("claude_code", "claude-4")
    config.update_provider(ollama, model="llama3.2")

    config.set_provider(ollama, "llama3.2")

    assert config.providers["claude_code"].selected is False
    assert config.providers[ollama].selected is True


def test_get_selected_provider_returns_none_when_empty():
    config = AssistantConfig()
    assert config.get_selected_provider() is None


def test_config_round_trip(config_file):
    ollama = OllamaProvider.OLLAMA_PROVIDER_NAME
    config = AssistantConfig()
    config.set_provider(ollama, "llama3.2", base_url="http://localhost:11434")
    config.save()

    loaded = AssistantConfig.load()
    assert loaded.providers[ollama].model == "llama3.2"
    assert loaded.providers[ollama].selected is True
    assert loaded.providers[ollama].base_url == "http://localhost:11434"


def test_update_provider_preserves_permissions():
    ollama = OllamaProvider.OLLAMA_PROVIDER_NAME
    config = AssistantConfig()
    config.set_provider(ollama, "llama3.2")
    new_perms = PermissionsConfig(allow_edit_files=False, full_access=False)

    config.update_provider(ollama, permissions=new_perms)

    assert config.providers[ollama].permissions.allow_edit_files is False


def test_provider_base_url_rejects_private_ip_literals():
    config = AssistantConfig()
    for name, url in [
        ("imds", "http://169.254.169.254"),
        ("loopback", "http://127.0.0.1"),
        ("rfc1918", "http://10.0.0.1:8080"),
        ("rfc1918", "http://192.168.1.1"),
        ("loopback-v6", "http://[::1]"),
    ]:
        with pytest.raises(ValueError, match="not a public IP address"):
            config.set_provider(name, "model", base_url=url)
    ollama = OllamaProvider.OLLAMA_PROVIDER_NAME
    config.set_provider(ollama, "llama3.2")
    with pytest.raises(ValueError, match="not a public IP address"):
        config.update_provider(ollama, base_url="http://169.254.169.254")


def test_provider_base_url_rejects_non_http_schemes_and_missing_host():
    config = AssistantConfig()
    for url in ("ftp://example.com", "http://", "https://", "http://:8080"):
        with pytest.raises(ValueError):
            config.set_provider("bad", "model", base_url=url)


def test_provider_base_url_accepts_public_url_and_hostnames():
    config = AssistantConfig()
    for name, url in [
        ("public-https", "https://api.example.com/v1"),
        ("public-hostname", "http://newhost:11434"),
        ("localhost-ollama", "http://localhost:11434"),
    ]:
        config.set_provider(name, "model", base_url=url)
        assert config.providers[name].base_url == url
    config.set_provider("unset", "model")
    assert config.providers["unset"].base_url is None
