"""Run the hosted web boundary without a Modal account or a GPU."""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from groundwork.cloud_web import ORIGIN, create_app


@pytest.fixture
def demo():
    calls = []

    async def invoke(operation, payload):
        calls.append(operation)
        return 200, {"generated_note": "Cough.", "seconds": 1}

    app = create_app(invoke, Path("src/groundwork/web"))
    with TestClient(app, base_url=ORIGIN, headers={"Origin": ORIGIN}) as client:
        yield client, calls


def test_cloud_mode_and_benchmarks(demo):
    client, calls = demo
    for path in ("/", "/index.html"):
        page = client.get(path)
        assert 'data-mode="hosted"' in page.text
        assert "Text and files are sent to Modal" in page.text
        assert "Text stays on this device" not in page.text
        assert page.headers["cache-control"] == "no-store"
    assert client.get("/research.json").json()["cases"]
    assert client.get("/docs").status_code == 404
    assert not calls


def test_public_icons(demo):
    client, calls = demo
    html = client.get("/").text
    for name in ("favicon.svg", "favicon.ico", "apple-touch-icon.png"):
        assert f'href="{name}"' in html
        icon = client.get("/" + name)
        assert icon.status_code == 200
        assert icon.headers["content-type"].startswith("image/")
    assert not calls


def test_reject_before_inference(demo):
    client, calls = demo
    path = "/api/generate"
    data = {"source": "Cough."}
    for headers in [{"Origin": "https://example.com"}, {"Sec-Fetch-Site": "cross-site"}]:
        assert client.post(path, headers=headers, json=data).status_code == 403
    assert client.post(path, json={"source": "a" * 1201}).status_code == 422
    assert client.post(path, json={**data, "model": "something"}).status_code == 422
    assert client.post("/api/check", json=data).status_code == 422
    assert client.post(path, json={"source": "a" * 17000}).status_code == 413
    assert client.post(path, content=b"{}").status_code == 415
    assert not calls


def test_hosted_limits_and_import(demo):
    client, calls = demo
    result = client.post("/api/import/txt", content=b"Cough.",
                         headers={"content-type": "application/octet-stream"})
    assert result.json() == {"source": "Cough."}
    assert not calls
    for _ in range(11):
        assert client.post("/api/generate", json=result.json()).status_code == 200
    assert client.post("/api/generate", json=result.json()).status_code == 429
    assert calls == ["generate"] * 11


def test_hosted_check_follows_the_verifier_contract(demo, monkeypatch):
    from groundwork import checker
    from groundwork.contract import IDS_V2

    client, calls = demo
    note = {"source": "Cough.", "generated_note": "Seen by Dr. Smith today. Cough."}
    assert client.post("/api/check", json=note).status_code == 200  # copy-v1 never splits
    assert calls == ["check"]
    monkeypatch.setenv("GROUNDWORK_VERIFIER", IDS_V2)
    result = client.post("/api/check", json=note)  # No pinned ids-v2 adapter: fail closed.
    assert result.status_code == 503 and "not available" in result.json()["error"]
    pinned = {**checker.verifiers(), IDS_V2: checker.Release(Path("/x"), Path("/y"), dict.fromkeys(
        ["adapters.safetensors", "adapter_config.json"], "0" * 64), 112)}
    monkeypatch.setattr(checker, "verifiers", lambda: pinned)
    result = client.post("/api/check", json=note)
    assert result.status_code == 422 and result.json()["stage"] == "split"
    assert result.json()["error"].startswith("Groundwork could not split this draft")
    assert client.post("/api/check", json={**note, "generated_note": "Cough. Fever."}).status_code == 200
    assert calls == ["check", "check"]
    assert client.post("/api/check", json={"source": "a" * 2990, "generated_note": "a b c d e f g h i j k."}).status_code == 422
