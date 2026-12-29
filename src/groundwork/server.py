"""Serve the local demo on loopback with a single supervised MLX model."""

from pathlib import Path
from threading import Lock

import uvicorn
from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from groundwork.checker import CheckError, check, error_body
from groundwork.documents import MAX_FILE, extract
from groundwork.generator import generate

WEB = Path(__file__).with_name("web")
PORT = 8765
app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)
inference = Lock()


@app.middleware("http")
async def local_only(request: Request, call_next):
    if not request.client or request.client.host not in ("127.0.0.1", "::1"):
        return JSONResponse({"error": "Local requests only."}, status_code=403)
    host = request.headers.get("host")
    if host not in (f"localhost:{PORT}", f"127.0.0.1:{PORT}") or request.headers.get(
        "origin"
    ) not in (None, f"http://{host}"):
        return JSONResponse({"error": "Local requests only."}, status_code=403)
    if request.method == "POST" and request.headers.get("sec-fetch-site") not in (None, "same-origin"):
        return JSONResponse({"error": "Same-origin requests only."}, status_code=403)
    response = await call_next(request)
    response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; object-src 'none'; form-action 'none'"
    )
    return response


@app.get("/")
@app.get("/index.html")
def index():
    html = (WEB / "index.html").read_text(encoding="utf-8")
    return HTMLResponse(html.replace('data-mode="examples"', 'data-mode="local"'))


@app.post("/api/check")
@app.post("/api/generate")
@app.post("/api/import/{kind}")
async def process(request: Request):
    kind = request.path_params.get("kind")
    operation = generate if request.url.path == "/api/generate" else check
    expected = "application/octet-stream" if kind else "application/json"
    if request.headers.get("content-type", "").split(";")[0].strip().lower() != expected:
        return JSONResponse({"error": f"Expected {expected}."}, status_code=415)
    payload = bytearray()
    limit = MAX_FILE if kind else 16384
    async for chunk in request.stream():
        if len(payload) + len(chunk) > limit:
            message = "Select a file up to 5 MB." if kind else "Shorten the source and note."
            return JSONResponse({"error": message}, status_code=413)
        payload.extend(chunk)
    if not inference.acquire(blocking=False):
        return JSONResponse({"error": "Another task is running. Try again shortly."}, status_code=409)
    try:
        if kind:
            return await run_in_threadpool(extract, kind, bytes(payload))
        return await run_in_threadpool(operation, bytes(payload))
    except CheckError as error:
        return JSONResponse(error_body(error), status_code=error.code)
    except Exception:
        return JSONResponse({"error": "Local inference failed. Check the weights and available memory."},
                            status_code=503)
    finally:
        inference.release()


app.mount("/", StaticFiles(directory=WEB), name="preview")

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=PORT, access_log=False, proxy_headers=False)
