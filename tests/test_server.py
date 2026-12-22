"""Exercise the local HTTP boundary without loading weights."""
import json
from fastapi.testclient import TestClient

import pytest

from groundwork import checker, server


@pytest.fixture
def request_local():
    with TestClient(server.app, client=("127.0.0.1", 50000), base_url=f"http://127.0.0.1:{server.PORT}") as client:
        def call(path="/api/check", data=None, **headers):
            media = "application/octet-stream" if path.startswith("/api/import/") else "application/json"
            response = client.request("GET" if data is None else "POST", path, content=data,
                                      headers={"Content-Type": media, **headers})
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
        if path == "/api/tags":
            return {"models": [{"name": generator.MODEL, "digest": generator.MODEL_DIGEST}]}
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


def mock_draft(monkeypatch, response):
    from groundwork import generator

    def local(path, payload=None):
        if path == "/api/tags":
            return {"models": [{"name": generator.MODEL, "digest": generator.MODEL_DIGEST}]}
        if path == "/api/ps":
            return {"models": []}
        return response

    monkeypatch.setattr(generator, "ollama", local)


@pytest.mark.parametrize("reply", ["{}", "{", '{"sentences":[]}', '{"sentences":[42]}'])
def test_invalid_draft(request_local, monkeypatch, reply):
    mock_draft(monkeypatch, {"message": {"content": reply}})
    code, data = request_local("/api/generate", '{"source":"Cough."}')
    assert code == 422 and "generated_note" not in json.loads(data)


def test_busy_server_recovers_without_running_second_model(request_local):
    with server.inference:
        for path in ("/api/import/txt", "/api/check", "/api/generate"):
            assert request_local(path, "example")[0] == 409
    assert request_local("/api/import/txt", "example")[0] == 200


def test_private_headers_and_error_redaction(request_local, monkeypatch):
    with TestClient(server.app, client=("127.0.0.1", 50000), base_url=f"http://localhost:{server.PORT}") as client:
        assert client.get("/").headers["cache-control"] == "no-store"
        assert client.get("/docs").status_code == 404
        assert client.get("/openapi.json").status_code == 404
        assert client.post("/api/check", content=b"missing type").status_code == 415
        assert client.post("/api/import/txt", content=b"example",
                           headers={"Origin": "null"}).status_code == 403

    def fail(payload):
        raise RuntimeError(payload.decode())

    monkeypatch.setattr(server, "check", fail)
    code, body = request_local(data="synthetic marker")
    assert code == 503 and b"synthetic marker" not in body
    assert not server.inference.locked()


def test_docx_preserves_breaks_and_rejects_malformed_xml(request_local):
    from io import BytesIO
    from zipfile import ZipFile
    from groundwork.documents import WORD

    def upload(xml):
        buf = BytesIO()
        with ZipFile(buf, "w") as archive:
            archive.writestr("word/document.xml", xml)
        return request_local("/api/import/docx", buf.getvalue())

    code, data = upload(f'<w:document xmlns:w="{WORD[1:-1]}"><w:p><w:r><w:t>No</w:t>'
                        '<w:tab/><w:t>cough.</w:t><w:br/><w:t>Fatigue.</w:t>'
                        '</w:r></w:p></w:document>')
    assert code == 200
    assert json.loads(data)["source"] == "No\tcough.\nFatigue."
    for xml in ("<corrupt", "<wrong/>", "<!DOCTYPE document><document/>"):
        assert upload(xml)[0] == 422
    assert request_local("/api/import/txt", b"binary\x01data")[0] == 422


def test_memory_handoff_waits_for_release(monkeypatch):
    from groundwork import generator
    events = []
    replies = iter([{"models": [{"name": generator.MODEL}]}, {"models": []}])
    monkeypatch.setattr(generator, "ollama", lambda path: next(replies))
    monkeypatch.setattr(generator, "sleep", events.append)
    generator.wait_for_release()
    assert events == [0.25]


@pytest.mark.parametrize("status", [{}, {"models": [None]}, {"models": [{"name": "gemma4:12b"}]}])
def test_invalid_or_busy_memory_status_blocks_handoff(status, monkeypatch):
    from groundwork import generator
    monkeypatch.setattr(generator, "ollama", lambda path: status)
    monkeypatch.setattr(generator, "sleep", lambda _: None)
    with pytest.raises(checker.CheckError) as error:
        generator.wait_for_release()
    assert error.value.code == 503


def test_truncated_generation_is_not_verified(request_local, monkeypatch):
    mock_draft(monkeypatch, {"done_reason": "length", "message": {"content": '{"sentences":["Partial."]}'}})
    code, result = request_local("/api/generate", '{"source":"Cough."}')
    assert code == 422 and "generated_note" not in json.loads(result)


def test_remote_peer_cannot_use_local_host_header():
    with TestClient(server.app, client=("192.0.2.1", 50000),
                    base_url=f"http://127.0.0.1:{server.PORT}") as client:
        assert client.get("/").status_code == 403
        assert client.post("/api/check", json={}).status_code == 403


def test_browser_request_boundary(request_local):
    for site in ("same-site", "cross-site", "none"):
        assert request_local(data="{}", **{"Sec-Fetch-Site": site})[0] == 403
    assert request_local("/api/import/txt", b"ok", **{"Content-Type": "text/plain"})[0] == 415
    assert request_local("/api/import/txt", b"ok", **{"Sec-Fetch-Site": "same-origin"})[0] == 200


def test_release_integrity(tmp_path):
    import hashlib
    file = tmp_path / "adapters.safetensors"
    expected = {file.name: hashlib.sha256(b"original").hexdigest()}
    file.write_bytes(b"original")
    (tmp_path / ".cache").mkdir()
    checker.verify_files(tmp_path, expected)
    file.write_bytes(b"tampered")
    with pytest.raises(checker.CheckError):
        checker.verify_files(tmp_path, expected)
    file.write_bytes(b"original")
    (tmp_path / "model-extra.safetensors").write_bytes(b"extra")
    with pytest.raises(checker.CheckError):
        checker.verify_files(tmp_path, expected)


def test_modified_adapter_stops_before_loading(tmp_path, monkeypatch):
    import hashlib
    base = tmp_path / "base"
    base.mkdir()
    monkeypatch.setattr(checker, "MODEL", base)
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    monkeypatch.setattr(checker, "ADAPTER", adapter)
    (base / "config.json").write_text("{}")
    (adapter / "adapters.safetensors").write_bytes(b"altered")
    monkeypatch.setattr(checker, "MODEL_FILES", {"config.json": hashlib.sha256(b"{}").hexdigest()})
    checker.load_local.cache_clear()
    with pytest.raises(checker.CheckError, match="integrity"):
        checker.load_local()


@pytest.mark.parametrize("models", [None, [], [{"name": "gemma4:12b", "digest": "other"}]])
def test_untrusted_gemma_never_receives_source(request_local, monkeypatch, models):
    from groundwork import generator

    def local(path, payload=None):
        assert path == "/api/tags" and payload is None
        return {"models": models}

    monkeypatch.setattr(generator, "ollama", local)
    assert request_local("/api/generate", '{"source":"Cough."}')[0] == 503
