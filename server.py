#!/usr/bin/env python3
"""Run Code Flow Visualiser locally: python3 server.py (settings come from .env, see .env.example)."""
import json
import os
import threading
from collections import defaultdict
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from dotenv import load_dotenv

import llm
from store import Store, digest

HERE = Path(__file__).parent
MAX_BODY = 30_000_000
STATUS = {"bad_request": 400, "not_configured": 400,
          "prompt_too_large": 413, "rate_limited": 429}


def need(ok, what):
    if not ok:
        raise ValueError(what)


def text_field(body, key):
    need(isinstance(body.get(key), str), f"{key} must be text")
    return body[key]


def warned(response, warnings):
    """Add "warning": {code, message} for problems that did not stop the request."""
    if warnings:
        response["warning"] = {"code": warnings[0][0],
                               "message": " ".join(m for _, m in warnings)}
    return response


def upload_root(body):
    """The upload id is stateless, so it still works after a restart: 'f' or 'd/<folder>'."""
    upload = text_field(body, "upload")
    need(upload == "f" or upload.startswith("d/"),
         "unknown upload, please upload again")
    return None if upload == "f" else upload[2:]


def clean_analysis(analysis, path):
    """Make sure the model's reply has the shape the store relies on."""
    if not isinstance(analysis, dict) or not isinstance(analysis.get("functions"), list):
        raise llm.LLMError(
            "invalid_json", "The model's reply was not a usable analysis.")
    out = {"summary": str(analysis.get("summary", "")),
           "scenario": str(analysis.get("scenario", ""))}
    for key in ("state", "steps", "lines"):
        value = analysis.get(key)
        out[key] = [x for x in value if isinstance(
            x, dict)] if isinstance(value, list) else []
    out["functions"], seen = [], set()
    for entry in analysis["functions"]:
        if not isinstance(entry, dict) or not str(entry.get("name") or "").strip():
            continue
        base = name = str(entry["name"]).strip()
        n = 1
        while name in seen:
            n += 1
            name = f"{base}_{n}"
        seen.add(name)
        out["functions"].append({**entry, "name": name, "file": path})
    return out


class App:
    def __init__(self, client, cfg, data_dir):
        self.client, self.cfg, self.store = client, cfg, Store(data_dir)
        # stops two requests paying for the same work
        self.busy = defaultdict(threading.Lock)

    def status(self):
        return {"ready": bool(self.cfg.ready), "provider": self.cfg.provider, "model": self.cfg.model}

    def upload(self, body):
        root, files = body.get("root"), body.get("files")
        need(isinstance(files, list) and files and all(isinstance(f, dict)
             for f in files), "no files")
        files = {text_field(f, "path"): text_field(f, "text") for f in files}
        need(len(files) == len(body["files"]), "the same path appears twice")
        need(root is None or isinstance(root, str), "root must be text")
        loose = root is None and len(files) > 1
        if loose:
            root = "files"
        folders = {path: self.store.file_dir(root, path) for path in files}
        need(len({str(f).lower() for f in folders.values()})
             == len(files), "two paths share one folder")
        upload = "f" if root is None else "d/" + root
        with self.busy[upload]:
            return self._upload(upload, root, files, folders, loose)

    def _upload(self, upload, root, files, folders, loose):
        store = self.store
        with store.lock:
            warnings = [w for folder in folders.values()
                        for w in store.repair(folder)]
        hashes = {path: digest(text) for path, text in files.items()}
        set_hash = digest(json.dumps(sorted(hashes.items())))
        saved = {path: store.overview(folders[path]) for path in files}
        changed = {p for p in files if saved[p].get("brief_hash") != hashes[p]}
        top = saved[next(iter(files))] if root is None else store.read(
            store.root_file(root)) or {}
        calls, stale = 0, changed or top.get("set_hash") != set_hash
        # "files" is shared by unrelated selections, so its old overview is never built on.
        overview = "" if loose and stale else top.get("overview", "")

        if stale:
            # With an older folder overview, only the changed files need sending.
            send = [{"path": p, "text": t}
                    for p, t in files.items() if p in changed or not overview]
            result = {"overview": overview}
            try:
                if send:
                    name = root if root is not None else next(iter(files))
                    previous = {"previous": overview} if len(
                        send) < len(files) else {}
                    result, calls = self.client.describe(
                        name, send, **previous)
            except llm.LLMError as e:
                calls = getattr(e, "calls", 0)
                warnings.append((e.code, str(e.message)))
            else:
                briefs = result.get("files") or {}
                skipped = [
                    p for p in files if p in changed and not briefs.get(p)]
                if skipped:
                    warnings.append(
                        ("invalid_json", f"No description came back for: {', '.join(skipped)}."))
                overview = str(result.get("overview") or "") or overview
                complete = bool(result.get("overview")) and not skipped
                self._save_briefs(root, folders, hashes, changed, briefs, overview,
                                  set_hash if complete else None, saved)

        listing = [{"path": p, "brief": saved[p].get("brief", ""),
                    "opened": store.load_analysis(folders[p], hashes[p]) is not None} for p in files]
        return self.scrubbed(warned({"upload": upload, "overview": overview, "files": listing,
                                     "calls": calls}, warnings))

    def _save_briefs(self, root, folders, hashes, changed, briefs, overview, set_hash, saved):
        store = self.store
        with store.lock:
            for path, folder in folders.items():
                data = saved[path] = store.overview(folder)
                data["path"] = path
                if path in changed:
                    data["brief"] = str(briefs.get(path) or "")
                    data.pop("brief_hash", None)
                    if data["brief"]:  # without one, try again next upload
                        data["brief_hash"] = hashes[path]
                if root is None:
                    data["overview"] = overview
                    data.pop("set_hash", None)
                    if set_hash:
                        data["set_hash"] = set_hash
                store.save_overview(folder, data)
            if root is not None:
                top = {"overview": overview, "files": {
                    p: saved[p].get("brief", "") for p in folders}}
                if set_hash:
                    top["set_hash"] = set_hash
                store.save_root(root, top)

    def scrub(self, message):
        key = self.cfg.api_key
        return message.replace(key, "***") if key else message

    def scrubbed(self, response):
        if "warning" in response:
            response["warning"]["message"] = self.scrub(
                response["warning"]["message"])
        return response

    def open(self, body):
        root, path, text = upload_root(body), text_field(
            body, "path"), text_field(body, "text")
        scenario, retrace = str(body.get("scenario")
                                or ""), body.get("retrace") is True
        folder, sha, store = self.store.file_dir(
            root, path), digest(text), self.store
        with self.busy[str(folder)]:
            with store.lock:
                warnings = store.repair(folder)
                analysis = store.load_analysis(folder, sha)
            cached, calls = analysis is not None and not retrace, 0
            if analysis is None:
                reply, calls = self.client.analyse(path, text, scenario)
                with store.lock:
                    store.save_analysis(folder, path, sha,
                                        clean_analysis(reply, path))
            elif retrace:  # only the walkthrough is redone
                reply, calls = self.client.trace(path, text, scenario)
                if not isinstance(reply, dict) or not isinstance(reply.get("steps"), list):
                    raise llm.LLMError(
                        "invalid_json", "The model's reply had no steps.")
                with store.lock:
                    store.save_trace(folder, {"scenario": str(reply.get("scenario", "")),
                                              "steps": [s for s in reply["steps"] if isinstance(s, dict)]})
            with store.lock:
                if not cached:
                    analysis = store.load_analysis(folder, sha)
                return self.scrubbed(warned({"cached": cached, "calls": calls, "analysis": analysis,
                                             "qa": store.qa(folder)}, warnings))

    def ask(self, body):
        root, path, text = upload_root(body), text_field(
            body, "path"), text_field(body, "text")
        question, function = text_field(
            body, "question").strip(), body.get("function")
        first, last = body.get("from"), body.get("to")
        need(question, "the question is empty")
        need(function is None or isinstance(
            function, str), "function must be text")
        need(type(first) is int and type(last) is int,
             "from and to must be line numbers")
        folder = self.store.file_dir(root, path)
        with self.store.lock:
            warnings = self.store.repair(folder)
            file, data = self.store.target(folder, function)
            context = [self.store.overview(folder).get("brief", "")]
            if file:
                context.append(json.dumps(data.get("entry", {}))[:1500])
            context += [f"Q: {e['question']}\nA: {e['answer']}"[:600]
                        for e in data.get("qa", [])[-3:]]
        answer, calls = self.client.ask(path, text, first, last, function, question,
                                        "\n".join(filter(None, context)))
        if not answer.strip():
            raise llm.LLMError(
                "upstream_error", "The model returned an empty answer.")
        entry = {"function": function, "from": first, "to": last,
                 "time": datetime.now().astimezone().isoformat(" ", "seconds"),
                 "question": question, "answer": answer}
        try:
            self.store.add_qa(folder, path, entry)
        except OSError as e:  # the answer is paid for, so it is still returned
            warnings.insert(0, ("storage_error", f"The answer could not be saved to data/ ({e.strerror}). "
                                "Copy it if you want to keep it."))
        return self.scrubbed(warned({"entry": entry, "calls": calls}, warnings))


class Handler(BaseHTTPRequestHandler):
    def send(self, status, body, kind="application/json"):
        try:
            self.send_response(status)
            self.send_header("Content-Type", kind + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except ConnectionError:  # the browser stopped waiting
            self.close_connection = True

    def reply(self, status, data):
        self.send(status, json.dumps(data).encode())

    def fail(self, code, message, status=None):
        message = self.server.app.scrub(message)
        print("Error:", code, message)
        self.reply(status or STATUS.get(code, 502), {
                   "code": code, "message": message})

    def local(self):
        port = self.server.server_port
        return self.headers.get("Host") in (f"localhost:{port}", f"127.0.0.1:{port}")

    def do_GET(self):
        if self.local() and self.path == "/":
            return self.send(200, (HERE / "index.html").read_bytes(), "text/html")
        if self.local() and self.path == "/api/status":
            return self.reply(200, self.server.app.status())
        self.send(404, b"Not found", "text/plain")

    def do_POST(self):
        # The JSON content type stops other websites from calling this server.
        if not self.local() or self.headers.get("Content-Type") != "application/json":
            return self.fail("forbidden", "Request refused.", 403)
        app = self.server.app
        action = {"/api/upload": app.upload, "/api/open": app.open,
                  "/api/ask": app.ask}.get(self.path)
        if not action:
            return self.fail("not_found", "No such address.", 404)
        try:
            length = int(self.headers.get("Content-Length") or 0)
            need(0 < length <= MAX_BODY, "the upload is empty or too big")
            body = json.loads(self.rfile.read(length))
            need(isinstance(body, dict), "the request must be a JSON object")
            self.reply(200, action(body))
        except llm.LLMError as e:
            self.fail(e.code, str(e.message))
        except ValueError as e:
            self.fail("bad_request", str(e))
        except ConnectionError:
            self.close_connection = True
        except OSError as e:
            self.fail("storage_error",
                      f"Could not read or write data/: {e.strerror}")
        except Exception as e:
            # The detail could hold request headers, so only the type is shown.
            self.fail("upstream_error",
                      f"Unexpected error ({type(e).__name__}).")


def make_server(client, cfg, data_dir, port):
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.app = App(client, cfg, data_dir)
    return server


def main():
    load_dotenv(HERE / ".env", override=True)
    cfg = llm.load_config(os.environ)
    server = make_server(llm.Client(cfg), cfg, HERE / "data",
                         int(os.environ.get("PORT", "8000")))
    if not cfg.ready:
        print("No model configured: saved descriptions can be read, nothing new generated. See .env.example.")
    print(
        f"Open http://localhost:{server.server_port}  (using {cfg.provider}: {cfg.model})")
    server.serve_forever()


if __name__ == "__main__":
    main()
