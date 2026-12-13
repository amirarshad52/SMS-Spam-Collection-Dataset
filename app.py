"""Local-only SMS classifier and JSON API."""
import json
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Timer
from model import ROOT, load, predict

MODEL = load()
PAGE = (ROOT / "index.html").read_bytes().replace(b'<script src="weights.js"></script>', b"")


class Handler(BaseHTTPRequestHandler):
    timeout = 10

    def log_message(self, *args):
        pass  # Keep message content and request paths out of logs.

    def reply(self, data, status=200):
        html = isinstance(data, bytes)
        body = data if html else json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8" if html else "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            return self.reply(PAGE)
        if self.path == "/api/health":
            return self.reply({"status": "ok"})
        self.reply({"error": "Route not found"}, 404)

    def do_POST(self):
        if self.path != "/api/predict":
            return self.reply({"error": "Route not found"}, 404)
        if self.headers.get_content_type() != "application/json":
            return self.reply({"error": "Send JSON"}, 415)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 32768:
                return self.reply({"error": "Invalid request size"}, 413)
            data = json.loads(self.rfile.read(size).decode())
            msg = data.get("message") if isinstance(data, dict) else None
            if not isinstance(msg, str) or not msg.strip() or len(msg) > 2000:
                raise ValueError
        except (ValueError, RecursionError):
            return self.reply({"error": "Enter a message of 1–2000 characters."}, 400)
        self.reply({"label": predict(msg, MODEL)})


if __name__ == "__main__":
    try:
        server = ThreadingHTTPServer(("127.0.0.1", 8000), Handler)
    except OSError:
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    with server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"Open {url}   Press Ctrl+C to stop.", flush=True)
        Timer(.6, webbrowser.open, args=(url,)).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
