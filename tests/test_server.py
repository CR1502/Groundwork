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


def test_file_imports(request_local, monkeypatch):
    from io import BytesIO
    from zipfile import ZipFile
    from groundwork import documents

    text = "The patient denies nausea."
    data = BytesIO()
    with ZipFile(data, "w") as archive:
        archive.writestr("word/document.xml",
                         f'<w:document xmlns:w="{documents.WORD[1:-1]}"><w:p><w:r>'
                         f'<w:t>{text}</w:t></w:r></w:p></w:document>')
    monkeypatch.setattr(documents, "pdf_text", lambda data: text)
    for kind, raw in [("txt", text.encode()), ("docx", data.getvalue()), ("pdf", b"%PDF-test")]:
        code, result = request_local("/api/import/" + kind, raw)
        assert code == 200
        assert json.loads(result) == {"source": text}
    for kind, raw in [("txt", b" "), ("txt", b"\xff"), ("docx", b"broken"),
                      ("pdf", b"wrong"), ("exe", b"test")]:
        assert request_local("/api/import/" + kind, raw)[0] == 422
    assert request_local("/api/import/txt", b"x" * (documents.MAX_FILE + 1))[0] == 413


def test_draft_passes_to_verifier_unchanged(request_local, monkeypatch):
    from groundwork import generator

    def local(path, payload=None):
        if path == "/api/ps":
            return {"models": []}
        assert path == "/api/chat"
        assert payload["model"] == "gemma4:12b" and payload["keep_alive"] == 0
        assert payload["messages"][-1]["content"] == "Cough. No nausea."
        return {"message": {"content": '{"sentences":["Cough.", "No nausea."]}'}}

    monkeypatch.setattr(generator, "ollama", local)
    source = {"source": "Cough. No nausea."}
    code, reply = request_local("/api/generate", json.dumps(source))
    assert code == 200
    draft = json.loads(reply)["generated_note"]
    assert draft == source["source"]

    def infer(note):
        assert note.generated_note == draft and note.source == source["source"]
        return json.dumps(dict(status="ok", supported_claims=["Cough.", "No nausea."],
                               contradicted_claims=[], unsupported_claims=[], confidence="high")), 0.1

    monkeypatch.setattr(checker, "infer", infer)
    assert request_local(data=json.dumps({**source, "generated_note": draft}))[0] == 200


@pytest.mark.parametrize("bad", ["", "x" * 1201, None])
def test_invalid_source_never_loads_model(request_local, monkeypatch, bad):
    from groundwork import generator
    monkeypatch.setattr(generator, "ollama", lambda *args: pytest.fail("unexpected request"))
    assert request_local("/api/generate", json.dumps({"source": bad}))[0] == 422


@pytest.mark.parametrize("reply", ["{}", "{", '{"sentences":[]}', '{"sentences":[42]}'])
def test_invalid_draft(request_local, monkeypatch, reply):
    from groundwork import generator
    monkeypatch.setattr(generator, "ollama", lambda *args: {
        "message": {"content": reply}, "models": []
    })
    code, data = request_local("/api/generate", '{"source":"Cough."}')
    assert code == 422 and "generated_note" not in json.loads(data)
