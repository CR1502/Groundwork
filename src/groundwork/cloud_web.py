"""Public synthetic demo. Only the private Modal worker runs inference."""
import asyncio
import json
import subprocess
from collections import deque
from pathlib import Path
from time import monotonic

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from groundwork.checker import CheckError, error_body, selected, validate
from groundwork.documents import MAX_FILE, extract
from groundwork.schemas import NoteInput

ORIGIN = "https://cr1502--groundwork.us-east.modal.run"


def read_pdf(data):
    # Bound CPU, address space and page count in a separate Linux process.
    try:
        result = subprocess.run(
            ["prlimit", "--as=402653184", "--cpu=8", "--", "pdftotext",
             "-l", "21", "-enc", "UTF-8", "-", "-"],
            input=data, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=10,
            check=True, env={"PATH": "/usr/bin:/bin"},
        )
        pages = result.stdout.decode().removesuffix("\f").split("\f")
        if len(pages) <= 20 and all(p.strip() for p in pages):
            return "\n".join(pages)
    except (OSError, subprocess.SubprocessError, UnicodeError):
        pass
    raise CheckError("Use an unlocked text PDF of up to 20 pages without blank pages.")


def create_app(invoke, web=Path("/site")):
    app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)
    busy = asyncio.Lock()
    recent = deque()

    @app.middleware("http")
    async def headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; "
            "object-src 'none'; form-action 'none'"
        )
        return response

    @app.get("/")
    @app.get("/index.html")
    def home():
        html = (web / "index.html").read_text()
        return HTMLResponse(html.replace('data-mode="examples"', 'data-mode="hosted"')
                            .replace("Local processing", "Processed on Modal")
                            .replace("Text stays on this device.", "Text and files are sent to Modal. Never submit patient information."))

    @app.exception_handler(CheckError)
    async def error(request, exc):
        return JSONResponse(error_body(exc), status_code=exc.code)

    @app.post("/api/generate")
    @app.post("/api/check")
    @app.post("/api/import/{kind}")
    async def handle(request: Request):
        if (request.headers.get("origin") != ORIGIN or
                request.headers.get("sec-fetch-site") not in (None, "same-origin")):
            raise CheckError("Use the Groundwork website.", 403)
        kind = request.path_params.get("kind")
        expected = "application/octet-stream" if kind else "application/json"
        if request.headers.get("content-type", "").split(";")[0] != expected:
            raise CheckError("Unexpected content type.", 415)
        if kind and kind not in ("pdf", "txt", "docx"):
            raise CheckError("Select PDF, DOCX or TXT.")
        now = monotonic()
        while recent and now - recent[0] >= 60:
            recent.popleft()
        if len(recent) >= 12:
            raise CheckError("Demo request limit reached. Try again in one minute.", 429)
        recent.append(now)
        payload = bytearray()
        async for block in request.stream():
            if len(payload) + len(block) > (MAX_FILE if kind else 16384):
                raise CheckError("File or note is too large.", 413)
            payload.extend(block)
        if busy.locked():
            raise CheckError("The demo is processing another request. Try again shortly.", 429)
        async with busy:
            if kind:
                return await run_in_threadpool(extract, kind, bytes(payload), pdf_reader=read_pdf)
            operation = request.url.path.split("/")[-1]
            try:
                if operation == "generate":
                    body = json.loads(payload)
                    source = body["source"]
                    if set(body) != {"source"} or not isinstance(source, str) or not 0 < len(source.strip()) <= 1200:
                        raise ValueError
                else:
                    note = NoteInput.model_validate_json(payload)
                    if len(note.source) + len(note.generated_note) > 3000:
                        raise ValueError
            except (TypeError, ValueError, KeyError, RecursionError):
                raise CheckError("Use a short synthetic source and the required fields.") from None
            if operation == "check":
                # Fail closed and reject unsplittable drafts before a GPU starts. The worker repeats both.
                validate(bytes(payload), selected())
            try:
                code, result = await asyncio.wait_for(invoke(operation, bytes(payload)), timeout=285)
            except Exception:
                raise CheckError("The model is unavailable. Try again shortly.", 503) from None
            return JSONResponse(result, status_code=code)

    app.mount("/", StaticFiles(directory=web))
    return app
