"""Codex model selection without network access or real credentials."""
import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from dialeng.services import dialeng_config, openai_codex_auth
from dialeng.services.codex_models import CodexModelCatalog, selectable_models
from dialeng.services.dialeng_config import DEFAULT_CONFIG, _parse_config
from dialeng.services.llm.providers.openai_codex_provider import OpenAICodexProvider
from dialeng.services.settings_service import commit_settings, settings_snapshot


def test_list_uses_subscription_headers_filters_and_orders(monkeypatch):
    async def get(client, url, *, headers, params):
        assert url == "https://chatgpt.com/backend-api/codex/models"
        assert params["client_version"]
        assert headers["Authorization"] == "Bearer test-token"
        assert headers["chatgpt-account-id"] == "test-account"
        assert headers["accept"] == "application/json"
        return httpx.Response(200, request=httpx.Request("GET", url), json={"models": [
            None, {}, {"slug": "reserve", "visibility": "hide", "priority": 0},
            {"slug": "disabled", "visibility": "list", "disabled": True},
            {"slug": "late", "visibility": "list", "priority": 5},
            {"slug": "first", "display_name": "First", "visibility": "list", "priority": 1},
            {"slug": "first", "visibility": "list", "priority": 2},
            {"slug": "preferred", "visibility": "list", "is_default": True},
        ]})

    provider = OpenAICodexProvider()
    provider.auth = SimpleNamespace(get_valid_credentials=AsyncMock(
        return_value=SimpleNamespace(access="test-token", account_id="test-account")
    ))
    monkeypatch.setattr(httpx.AsyncClient, "get", get)
    assert list(asyncio.run(provider.list_models()).items()) == [
        ("preferred", "preferred"), ("first", "First"), ("late", "late")
    ]
    with pytest.raises(ValueError):
        selectable_models({"models": [{"visibility": "hide", "slug": "reserve"}]})


def test_cache_coalesces_requests_retains_same_account_and_clears_on_change(monkeypatch):
    now = 0
    monkeypatch.setattr("dialeng.services.codex_models.time", SimpleNamespace(monotonic=lambda: now))
    status = dict(authenticated=True, account_id="first", source="oauth")
    provider = SimpleNamespace(auth=SimpleNamespace(status=lambda: status),
                               list_models=AsyncMock(side_effect=[{"one": "One"}, TimeoutError, TimeoutError]))
    catalog = CodexModelCatalog()

    async def check():
        nonlocal now
        await asyncio.gather(catalog.refresh(provider), catalog.refresh(provider))
        assert provider.list_models.await_count == 1
        assert catalog.models == {"one": "One"}
        now += 901
        await catalog.refresh(provider)
        assert catalog.models == {"one": "One"} and not catalog.due
        status["account_id"] = "second"
        await catalog.refresh(provider)
        assert not catalog.models and provider.list_models.await_count == 3
        status["authenticated"] = False
        await catalog.refresh(provider)
        assert catalog.due and provider.list_models.await_count == 3

    asyncio.run(check())


def test_logout_discards_inflight_list():
    catalog = CodexModelCatalog()

    async def fetch():
        catalog.clear()
        return {"stale": "Stale"}

    auth = SimpleNamespace(status=lambda: dict(authenticated=True, account_id="old", source="oauth"))
    asyncio.run(catalog.refresh(SimpleNamespace(auth=auth, list_models=fetch)))
    assert not catalog.models and catalog.due


@pytest.fixture
def catalog(monkeypatch):
    monkeypatch.delenv("DIALENG_E2E", raising=False)
    catalog = CodexModelCatalog()
    monkeypatch.setattr(openai_codex_auth.get_openai_codex_auth_service(), "model_catalog", catalog)
    monkeypatch.setattr(dialeng_config, "_config", None)
    monkeypatch.setattr(dialeng_config, "_config_path", None)
    return catalog


def test_supported_saved_model_and_config_alias_win_over_rank(catalog):
    config = _parse_config(DEFAULT_CONFIG)
    bedrock = config.get_model_choices("bedrock")
    catalog.models = {"new": "New model", "saved": "Saved model"}
    assert config.get_default_model("openai_codex") == "new"
    assert config.validate_model("openai_codex", "obsolete") == "new"
    assert config.validate_model("openai_codex", "saved") == "saved"
    config.openai_codex_map["gpt-5.4"] = "saved"
    assert config.get_default_model("openai_codex") == "saved"
    assert config.validate_model("openai_codex", "gpt-5.4") == "saved"
    assert config.get_model_choices("bedrock") == bedrock
    catalog.clear()
    assert config.get_default_model("openai_codex") == "gpt-5.4"


def test_settings_distinguish_effective_and_persisted_default(tmp_path, catalog):
    path = tmp_path / "dialeng_config.json"
    path.write_text(json.dumps(DEFAULT_CONFIG))
    catalog.models = {"new": "New model", "other": "Other model"}
    snapshot = settings_snapshot(path)
    field = snapshot["fields"]["models.defaults.openai_codex"]
    assert field["choices"] == ["new", "other"]
    assert field["configured_value"] == "gpt-5.4"
    assert field["effective_value"] == field["value"] == "new"
    _, snapshot, _ = commit_settings(path, {"display.font_size": 18}, snapshot["revision"])
    assert json.loads(path.read_text())["models"]["defaults"]["openai_codex"] == "gpt-5.4"
    config, _, _ = commit_settings(path, {"models.defaults.openai_codex": "other"}, snapshot["revision"])
    assert config.get_default_model("openai_codex") == "other"


def test_discovery_updates_open_idle_notebooks_only(catalog, monkeypatch):
    import dialeng.app as app
    from dialeng.services.credential_service import CredentialInventory, ProviderStatus

    provider = ProviderStatus("openai_codex", "openai_codex", "openai_codex",
                              "Codex", True, "test", "", [], [])
    notebooks = {
        key: SimpleNamespace(model=model, llm_provider="openai_codex", modified=False)
        for key, model in (("old", "obsolete"), ("active", "obsolete"), ("kept", "saved"))
    }
    monkeypatch.setattr(app, "notebooks", notebooks)
    monkeypatch.setattr(app, "prompt_cancel_events", {"active:cell": asyncio.Event()})
    monkeypatch.setattr(app, "CREDENTIAL_INVENTORY", CredentialInventory({"openai_codex": provider}))
    monkeypatch.setattr(app, "DEFAULT_LLM_PROVIDER", "openai_codex")
    monkeypatch.setattr(app, "DEFAULT_MODEL", "obsolete")
    monkeypatch.setattr(app, "DIALENG_CONFIG", _parse_config(DEFAULT_CONFIG))
    app._sync_codex_models()
    assert provider.validation_state == "validating" and not provider.models
    assert app._notebook_model_choices(notebooks["old"])[0][0] == ""
    catalog.models = {"new": "New model", "saved": "Saved model"}
    app._sync_codex_models()
    assert provider.validation_state == "ready"
    assert [model["id"] for model in provider.models] == ["new", "saved"]
    assert notebooks["old"].model == app.DEFAULT_MODEL == "new"
    assert notebooks["old"].modified
    assert notebooks["kept"].model == "saved" and not notebooks["kept"].modified
    assert notebooks["active"].model == "obsolete" and not notebooks["active"].modified
