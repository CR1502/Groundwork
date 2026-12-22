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
