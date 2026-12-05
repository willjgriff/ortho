#!/usr/bin/env python
"""Serves the env-DoM page so that its means box works: python env_dom_serve.py <address> <port>, from the repo root.
GET / is figures/2026-11-23_env-dom-similarity.html as it is on disk, gzipped (59 MB to 28 MB). POST /means writes the body to env_dom_means.txt and reruns env_dom.py's auroc and page stages
(about a minute and a half, local GPU); the reply is 'ok', or the failing stage's last error lines with status 400."""
import gzip
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

PAGE, MEANS = Path("figures/2026-11-23_env-dom-similarity.html"), Path("env_dom_means.txt")

class Handler(BaseHTTPRequestHandler):
    def reply(self, code: int, body: bytes, kind: str):
        body = gzip.compress(body, 1)
        self.send_response(code); self.send_header("Content-Type", kind); self.send_header("Content-Encoding", "gzip"); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        if self.path == "/": self.reply(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        else: self.reply(404, b"", "text/plain")
    def do_POST(self):
        assert self.path == "/means"
        MEANS.write_text(self.rfile.read(int(self.headers["Content-Length"])).decode())
        for stage in ("auroc", "page"):
            run = subprocess.run([sys.executable, "env_dom.py", stage], capture_output=True, text=True)
            if run.returncode: print(run.stderr[-3000:], file=sys.stderr, flush=True)
            if run.returncode: return self.reply(400, f"{stage} stage failed:\n{run.stderr[-1500:]}".encode(), "text/plain; charset=utf-8")
        self.reply(200, b"ok", "text/plain")

HTTPServer((sys.argv[1], int(sys.argv[2])), Handler).serve_forever()
