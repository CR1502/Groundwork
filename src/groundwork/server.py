"""Serve the local demo on loopback with a single supervised MLX model."""

from pathlib import Path
from threading import Lock

import uvicorn
from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from groundwork.checker import CheckError, check

WEB = Path(__file__).with_name("web")
PORT = 8765
app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)
inference = Lock()


@app.middleware("http")
async def local_only(request: Request, call_next):
    host = request.headers.get("host")
    if host not in (f"localhost:{PORT}", f"127.0.0.1:{PORT}") or request.headers.get(
        "origin"
    ) not in (None, f"http://{host}"):
        return JSONResponse({"error": "Local requests only."}, status_code=403)
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; object-src 'none'"
    )
    return response


@app.get("/")
@app.get("/index.html")
def index():
    html = (WEB / "index.html").read_text(encoding="utf-8")
    return HTMLResponse(html.replace('data-mode="examples"', 'data-mode="local"'))


@app.post("/api/check")
async def check_note(request: Request):
    if request.headers.get("content-type", "").split(";")[0] != "application/json":
        return JSONResponse({"error": "Expected JSON."}, status_code=415)
    payload = bytearray()
    async for chunk in request.stream():
        if len(payload) + len(chunk) > 16384:
            return JSONResponse({"error": "Shorten the source and note."}, status_code=413)
        payload.extend(chunk)
    if not inference.acquire(blocking=False):
        return JSONResponse({"error": "Another check is running. Try again shortly."}, status_code=409)
    try:
        return await run_in_threadpool(check, bytes(payload))
    except CheckError as error:
        return JSONResponse({"error": str(error)}, status_code=error.code)
    except Exception:
        return JSONResponse({"error": "Local inference failed. Check the weights and available memory."},
                            status_code=503)
    finally:
        inference.release()


app.mount("/", StaticFiles(directory=WEB), name="preview")

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=PORT, access_log=False, proxy_headers=False)
