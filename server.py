#!/usr/bin/env python3
"""Run Code Flow Visualiser locally. Standard library only.

Groq:    GROQ_API_KEY=... python3 server.py
Ollama:  OLLAMA_MODEL=qwen2.5-coder:7b python3 server.py   (code stays on your machine)
"""
import json, os, re, urllib.error, urllib.request
from dotenv import load_dotenv
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

load_dotenv(Path(__file__).with_name(".env"))

env_path = Path(__file__).with_name(".env")
print("Looking for:", env_path)
print("File exists:", env_path.exists())
print("Loaded:", load_dotenv(env_path, override=True))

# KEY = os.getenv("GROQ_API_KEY", "")
# print("Key length:", len(KEY))   # never print the key itself

PORT = int(os.environ.get("PORT", "8000"))
KEY = os.getenv("GROQ_API_KEY")
print("Key length:", KEY)
MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")
# Tokens per minute your Groq plan allows (free plan: 8000).
TPM = int(os.environ.get("GROQ_TPM", "8000"))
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

class TooLarge(Exception):
    pass

def tokens(text):
    return len(text) // 3  # rough, errs on the high side

def shrink(prompt):
    """For a line explanation, send only the code around the chosen lines."""
    head, mark, code = prompt.partition("=== FILE ===\n")
    picked = re.search(r"Explain only lines (\d+) to (\d+)", head)
    if not (mark and picked) or tokens(prompt) <= TPM // 2:
        return prompt
    first, last = int(picked[1]), int(picked[2])
    keep = []
    for line in code.split("\n"):
        number = line.split("|", 1)[0]
        if number.isdigit() and first - 40 <= int(number) <= last + 40:
            keep.append(line)
    return head + mark + "\n".join(keep)

def ask(prompt):
    """Send the prompt to the model and return its text."""
    if OLLAMA:
        data = post("http://127.0.0.1:11434/api/chat", {
            "model": OLLAMA, "stream": False, "format": "json",
            "options": {"num_ctx": 32768},
            "messages": [{"role": "user", "content": prompt}]}, {})
        return data["message"]["content"]
    prompt = shrink(prompt)
    # Groq counts the prompt and the reply budget against one limit.
    room = TPM - tokens(prompt) - 300
    if room < 1500:
        raise TooLarge(f"about {tokens(prompt)} prompt tokens, limit {TPM} per request")
    payload = {"model": MODEL, "max_completion_tokens": min(room, 16000),
               "response_format": {"type": "json_object"},
               "messages": [{"role": "user", "content": prompt}]}
    if "gpt-oss" in MODEL:
        payload["reasoning_effort"] = "low"
    data = post("https://api.groq.com/openai/v1/chat/completions", payload,
                {"authorization": f"Bearer {KEY}",
                 # Groq's firewall rejects Python's default user agent.
                 "user-agent": "code-flow-visualiser/1.0"})
    choice = data["choices"][0]
    if choice.get("finish_reason") == "length":
        raise ValueError("reply was cut off, try a smaller file")
    return choice["message"]["content"]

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
        html = PAGE.read_text(encoding="utf-8").replace("<script>", SHIM + "<script>", 1)
        who = "Ollama on this machine" if OLLAMA else "Groq using your API key"
        html = html.replace("sends your code to Claude on your account", "sends your code to " + who)
        html = html.replace("Claude", "the AI model")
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
            code = {429: "rate_limited", 413: "prompt_too_large"}.get(e.code, "upstream_error")
            self.send(502, json.dumps({"code": code}).encode())
        except TooLarge as e:
            print("Too large:", e)
            self.send(502, b'{"code":"prompt_too_large"}')
        except ValueError as e:
            print("Bad reply:", e)
            self.send(502, b'{"code":"invalid_json"}')
        except Exception as e:
            print("Error:", repr(e))
            self.send(502, b'{"code":"upstream_error"}')

if __name__ == "__main__":
    if not (KEY or OLLAMA):
        raise SystemExit("Set GROQ_API_KEY or OLLAMA_MODEL first. See README.md.")
    print(f"Open http://localhost:{PORT}  (using {OLLAMA or MODEL})")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()