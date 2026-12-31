"""Serves the page. The site is static files; the only setting is where the browser finds the API."""

import json
import os
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

SITE = Path(__file__).resolve().parent / "site"
PORT = int(os.getenv("PORT", "8501"))


class Handler(SimpleHTTPRequestHandler):
    def end_headers(self):
        # the files are small and change with every release, so the browser always asks again
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        super().end_headers()

    def log_message(self, format, *args):
        pass


if __name__ == "__main__":
    api_url = os.getenv("API_PUBLIC_URL", "http://localhost:8000").rstrip("/")
    (SITE / "config.js").write_text(f"window.MOT_CONFIG = {json.dumps({'apiUrl': api_url})};\n", encoding="utf-8")
    print(f"Serving the page on port {PORT}; the browser will call the API at {api_url}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), partial(Handler, directory=str(SITE))).serve_forever()
