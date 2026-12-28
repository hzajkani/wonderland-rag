import pytest

from src import provider


def test_every_provider_is_fully_configured() -> None:
    for settings in provider.PROVIDERS.values():
        assert settings["key_name"].endswith("_API_KEY")
        assert settings["base_url"].startswith("https://")
        assert isinstance(settings["extra_args"], dict)


def test_api_key_is_read_from_the_environment(monkeypatch) -> None:
    key_name = provider.PROVIDERS[provider.LLM_PROVIDER]["key_name"]
    monkeypatch.setenv(key_name, "test-key")

    assert provider.get_api_key() == "test-key"


def test_missing_api_key_names_the_variable(monkeypatch) -> None:
    key_name = provider.PROVIDERS[provider.LLM_PROVIDER]["key_name"]
    monkeypatch.delenv(key_name, raising=False)

    with pytest.raises(ValueError, match=key_name):
        provider.get_api_key()
