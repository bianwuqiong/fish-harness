from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from fish_harness.config import HarnessConfig
from fish_harness.gui.settings import register_settings


@pytest.mark.parametrize("initial", ["", '[chat]\nmodel = "old"\napi_key = "old-secret"\n'])
def test_settings(tmp_path, monkeypatch, initial):
    path = tmp_path / "custom.toml"
    path.write_text("# keep comment\n" + initial)
    app = FastAPI()
    cfg = HarnessConfig.load(path)
    monkeypatch.delenv("FISH_GUI_EDIT_TOKEN", raising=False)
    register_settings(app, cfg)
    client = TestClient(app, base_url="http://localhost:18002", client=("127.0.0.1", 4567))
    read, save = "/api/settings/read", "/api/settings/save"
    assert client.post(read, json={}).status_code == 404
    token = "a" * 40
    monkeypatch.setenv("FISH_GUI_EDIT_TOKEN", token)
    register_settings(app, cfg)
    assert client.post(read, json={}).status_code == 403
    client.headers.update({"Origin": "http://localhost:18002", "Authorization": "Bearer " + token})
    assert client.post(read, json={}, headers={"Origin": "http://example.org"}).status_code == 403
    response = client.post(read, json={})
    assert "old-secret" not in response.text
    data = response.json()
    data.pop("has_key")
    data.update(model="new", api_key="", persona_core="鱼" * 1200)
    assert client.post(save, json=dict(data, persona_core="鱼" * 9000)).status_code == 422
    assert client.post(save, json=dict(data, base_url="https://other.test")).status_code == 422
    assert client.post(save, json=data).status_code == 200
    assert client.post(save, json=data).status_code == 409
    loaded = HarnessConfig.load(path)
    assert loaded.chat.model == "new"
    assert loaded.chat.get_api_key() == cfg.chat.get_api_key()
    assert loaded.persona_core == data["persona_core"]
    assert "# keep comment" in path.read_text(encoding="utf8")
    data.update(revision=client.post(read, json={}).json()["revision"],
                api_key="new-secret", base_url="https://other.test/v1")
    assert client.post(save, json=data).status_code == 200
    assert HarnessConfig.load(path).chat.get_api_key() == "new-secret"
    assert "new-secret" not in client.post(read, json={}).text


def test_restart(tmp_path, monkeypatch):
    path = tmp_path / "config.toml"
    path.write_text("")
    app = FastAPI()
    token = "b" * 40
    monkeypatch.setenv("FISH_GUI_EDIT_TOKEN", token)
    register_settings(app, HarnessConfig.load(path))
    host = "http://localhost:18002"
    calls = []
    with TestClient(app, base_url=host, client=("127.0.0.1", 4567)) as client:
        restart = "/api/settings/restart"
        instance = client.get("/api/settings-instance").json()
        assert not instance["can_restart"]
        assert client.post(restart, json={}).status_code == 403
        client.headers.update({"Origin": host, "Authorization": "Bearer " + token})
        app.state.request_restart = lambda: calls.append(True)
        assert client.post(restart, json={}).status_code == 409
        client.headers.update({"X-Confirm-Restart": instance["instance"]})
        path.write_text("[")
        assert client.post(restart, json={}).status_code == 422
        path.write_text("")
        assert client.post(restart, json={}).status_code == 202
        assert client.post(restart, json={}).status_code == 409
        import time
        time.sleep(0.8)
        assert calls == [True]
