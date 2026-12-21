"""Serve only the demo assets and a loopback-only synthetic note checker."""

import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit

from groundwork.checker import CheckError, check

WEB = Path(__file__).with_name("web")
PORT = 8765
inference = Lock()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        # Do not persist request paths or input text.
        pass

    def send(self, code, content, mime="application/json"):
        if isinstance(content, dict):
            content = json.dumps(content).encode()
        self.send_response(code)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; object-src 'none'")
        self.end_headers()
        self.wfile.write(content)

    def local(self):
        port = self.server.server_port
        host = self.headers.get("Host")
        return (host in (f"localhost:{port}", f"127.0.0.1:{port}")
                and self.headers.get("Origin") in (None, f"http://{host}"))

    def do_GET(self):
        if not self.local():
            return self.send(403, {"error": "Local requests only."})
        name = urlsplit(self.path).path.removeprefix("/") or "index.html"
        if "/" in name or name.startswith(".") or not (WEB / name).is_file():
            return self.send(404, {"error": "Unknown resource."})
        content = (WEB / name).read_bytes()
        if name == "index.html":
            content = content.replace(b'data-mode="examples"', b'data-mode="local"')
        self.send(200, content, mimetypes.guess_type(name)[0] or "text/plain")

    def do_POST(self):
        if not self.local():
            return self.send(403, {"error": "Local requests only."})
        if self.path != "/api/check":
            return self.send(404, {"error": "Unknown resource."})
        if self.headers.get_content_type() != "application/json":
            return self.send(415, {"error": "Expected JSON."})
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            return self.send(400, {"error": "Invalid payload size."})
        if not 0 < size <= 16384:
            return self.send(413, {"error": "Shorten the source and note."})
        payload = self.rfile.read(size)
        if not inference.acquire(blocking=False):
            return self.send(409, {"error": "Another local check is running. Try again shortly."})
        try:
            result = check(payload)
        except CheckError as error:
            return self.send(error.code, {"error": str(error)})
        except Exception:
            return self.send(503, {"error": "Local inference failed. Check the weights and available memory."})
        finally:
            inference.release()
        self.send(200, result)


if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", PORT), Handler) as server:
        print(f"Groundwork at http://127.0.0.1:{PORT}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
