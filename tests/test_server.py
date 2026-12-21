"""Exercise the local HTTP boundary without loading weights."""
import json
from fastapi.testclient import TestClient

import pytest

from groundwork import checker, server


@pytest.fixture
def request_local():
    with TestClient(server.app, base_url=f"http://127.0.0.1:{server.PORT}") as client:
        def call(path="/api/check", data=None, **headers):
            response = client.request("GET" if data is None else "POST", path, content=data,
                                      headers={"Content-Type": "application/json", **headers})
            return response.status_code, response.content
        yield call


def test_only_serve_local_demo(request_local):
    assert b'data-mode="local"' in request_local("/")[1]
    assert request_local("/../server.py")[0] == 404
    assert request_local("/", Host="example.com")[0] == 403
    assert request_local(data="{}", Origin="https://example.com")[0] == 403
    assert request_local(data="{}")[0] == 422
    assert request_local(data="x" * 17000)[0] == 413


def test_prediction_and_failures(request_local, monkeypatch):
    note = json.dumps({"source": "Cough.", "generated_note": "Cough."})
    answer = dict(status="ok", supported_claims=["Cough."], contradicted_claims=[],
                  unsupported_claims=[], confidence="high")
    monkeypatch.setattr(checker, "infer", lambda _: (json.dumps(answer), 1.25))
    code, result = request_local(data=note)
    assert code == 200
    assert json.loads(result) == {"output": answer, "seconds": 1.25}
    for bad in ["{", "{}", json.dumps(dict(answer, supported_claims=["Rewritten."]))]:
        monkeypatch.setattr(checker, "infer", lambda _: (bad, 1))
        code, result = request_local(data=note)
        assert code == 422
        assert list(json.loads(result)) == ["error"]
