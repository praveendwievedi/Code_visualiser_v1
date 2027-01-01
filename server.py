#!/usr/bin/env python3
"""Run Code Flow Visualiser locally. Standard library only.

Claude:  ANTHROPIC_API_KEY=... python3 server.py
Ollama:  OLLAMA_MODEL=qwen2.5-coder:7b python3 server.py   (code stays on your machine)
"""
import json
import os
import re
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PORT = int(os.environ.get("PORT", "8000"))
KEY = os.environ.get("GROQ_API_KEY", "")
MODEL = os.environ.get("LLAMA_MODEL", "llama-3.1-8b-instant")
OLLAMA = os.environ.get("OLLAMA_MODEL", "")
PAGE = Path(__file__).with_name("index.html")

# Stands in for the claude.ai feature the hosted page uses.
SHIM = """<script>
window.claude={use:async()=>({json:async(prompt,opts={})=>{
  let res;
  try{res=await fetch("/api",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({prompt}),signal:opts.signal})}
  catch(e){throw{code:e.name==="AbortError"?"cancelled":"upstream_error"}}
  const body=await res.json();
  if(!res.ok)throw{code:body.code};
  return body.result;
}})};
</script>
"""


def post(url, payload, headers):
    req = urllib.request.Request(url, json.dumps(payload).encode(),
                                 {"content-type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=600) as res:
        return json.load(res)


def ask(prompt):
    """Send the prompt to the model and return its text."""
    if OLLAMA:
        data = post("http://127.0.0.1:11434/api/chat", {
            "model": OLLAMA, "stream": False, "format": "json",
            "options": {"num_ctx": 32768},
            "messages": [{"role": "user", "content": prompt}]}, {})
        return data["message"]["content"]
    data = post("https://api.groq.com/openai/v1/chat/completions", {
        "model": MODEL, "max_tokens": 16000,
        "messages": [{"role": "user", "content": prompt}]},
        {"x-api-key": KEY, "llm-version": "2023-06-01"})
    return "".join(b["text"] for b in data["content"] if b["type"] == "text")


def parse(text):
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        raise ValueError("no JSON in the reply")
    return json.loads(match.group())


class Handler(BaseHTTPRequestHandler):
    def send(self, status, body, kind="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def local(self):
        return self.headers.get("Host") in (f"localhost:{PORT}", f"127.0.0.1:{PORT}")

    def do_GET(self):
        if not self.local() or self.path != "/":
            return self.send(404, b"Not found", "text/plain")
        html = PAGE.read_text(
            encoding="utf-8").replace("<script>", SHIM + "<script>", 1)
        if OLLAMA:
            html = html.replace("sends your code to Claude on your account",
                                "sends your code to Ollama on this machine")
        self.send(200, html.encode(), "text/html")

    def do_POST(self):
        # The JSON content type stops other websites from calling this server.
        if not self.local() or self.path != "/api" or self.headers.get("Content-Type") != "application/json":
            return self.send(403, b'{"code":"upstream_error"}')
        try:
            length = int(self.headers["Content-Length"])
            prompt = json.loads(self.rfile.read(length))["prompt"]
            self.send(200, json.dumps({"result": parse(ask(prompt))}).encode())
        except urllib.error.HTTPError as e:
            print("API error:", e.code, e.read().decode(errors="replace"))
            code = "rate_limited" if e.code == 429 else "upstream_error"
            self.send(502, json.dumps({"code": code}).encode())
        except ValueError as e:
            print("Bad reply:", e)
            self.send(502, b'{"code":"invalid_json"}')
        except Exception as e:
            print("Error:", repr(e))
            self.send(502, b'{"code":"upstream_error"}')

if __name__ == "__main__":
    if not (KEY or OLLAMA):
        raise SystemExit(
            "Set LLM_MODEL_KEY or OLLAMA_MODEL first. See README.md.")
    print(f"Open http://localhost:{PORT}  (using {OLLAMA or MODEL})")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
