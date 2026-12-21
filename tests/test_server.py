"""Exercise the local HTTP boundary without loading weights."""
import json
from http.client import HTTPConnection
from threading import Thread

import pytest

from groundwork import checker, server


@pytest.fixture
def request_local():
    with server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler) as http:
        thread = Thread(target=http.serve_forever, kwargs={"poll_interval": 0.02})
        thread.start()

        def call(path="/api/check", data=None, **headers):
            conn = HTTPConnection(*http.server_address)
            conn.request("GET" if data is None else "POST", path, body=data,
                         headers={"Content-Type": "application/json", **headers})
            response = conn.getresponse()
            content = response.read()
            conn.close()
            return response.status, content

        try:
            yield call
        finally:
            http.shutdown()
            thread.join()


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
