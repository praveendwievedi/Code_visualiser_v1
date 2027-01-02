import json, sys, tempfile, threading, types, unittest, urllib.error, urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import llm
import server

class Fake:
    def __init__(self):
        self.skip = set()
        self.log, self.error, self.names = [], None, ["main", "Box.get", "main", "<top level>"]

    def check(self, *item):
        self.log.append(item)
        if self.error:
            raise llm.LLMError(*self.error)

    def describe(self, root, files, previous=""):
        self.check("describe", files, previous)
        briefs = {f["path"]: "brief " + f["path"] for f in files if f["path"] not in self.skip}
        return {"overview": "about " + root, "files": briefs}, 1

    def analyse(self, path, text, scenario):
        self.check("analyse", path)
        return {"summary": "s", "scenario": scenario, "state": [], "steps": [], "lines": [],
                "functions": [{"name": n, "line": 1, "does": "--> <!-- cfv-data", "calls": ["get"]}
                              for n in self.names]}, 1

    def trace(self, path, text, scenario):
        self.check("trace", path)
        return {"scenario": scenario, "steps": [{"line": 1, "what": "new step"}]}, 1

    def ask(self, path, text, first, last, function, question, context):
        self.check("ask", context)
        return "answer to " + question, 1

class Tests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.data = Path(temp.name) / "data"
        self.fake = Fake()
        cfg = types.SimpleNamespace(ready=True, provider="fake", model="m", api_key="sekret")
        self.server = server.make_server(self.fake, cfg, self.data, 0)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.app = self.server.app

    def upload(self, root="proj", **files):
        files = files or {"a.py": "A", "b.py": "B"}
        return self.app.upload({"root": root, "files": [{"path": p, "text": t} for p, t in files.items()]})

    def open(self, text="A", path="a.py", upload="d/proj", **extra):
        return self.app.open({"upload": upload, "path": path, "text": text, **extra})

    def ask(self, function="main", question="why?"):
        return self.app.ask({"upload": "d/proj", "path": "a.py", "text": "A", "function": function,
                             "from": 1, "to": 1, "question": question})

    def test_upload_layout_and_cache(self):
        first = self.upload(**{"a.py": "A", "sub/b.py": "B"})
        self.assertEqual(first["calls"], 1)
        for name in ("proj/proj_overview.md", "proj/a.py/overview.md", "proj/sub/b.py/overview.md"):
            self.assertTrue((self.data / name).is_file(), name)
        again = self.upload(**{"a.py": "A", "sub/b.py": "B"})
        self.assertEqual((again["calls"], again["overview"]), (0, "about proj"))
        self.upload(**{"a.py": "A2", "sub/b.py": "B"})
        self.assertEqual(self.fake.log[-1][1:], ([{"path": "a.py", "text": "A2"}], "about proj"))
        removed = self.upload(**{"a.py": "A2"})  # a removal alone costs nothing
        self.assertEqual((removed["calls"], len(self.fake.log)), (0, 2))

    def test_single_file(self):
        result = self.upload(None, **{"x.py": "X"})
        self.assertEqual(result["upload"], "f")
        self.open("X", "x.py", "f")
        self.assertTrue((self.data / "x.py" / "main.md").is_file())
        self.assertEqual(self.upload(None, **{"x.py": "X"})["calls"], 0)
        self.assertTrue(self.upload(None, **{"x.py": "X"})["files"][0]["opened"])

    def test_open_once_and_duplicates(self):
        first, second = self.open(), self.open()
        self.assertEqual((first["cached"], second["cached"], second["calls"]), (False, True, 0))
        self.assertEqual(first["analysis"], second["analysis"])
        self.assertEqual([f["name"] for f in second["analysis"]["functions"]],
                         ["main", "Box.get", "main_2", "<top level>"])
        self.assertEqual(sorted(p.name for p in (self.data / "proj/a.py").iterdir()),
                         ["Box.get.md", "main.md", "main_2.md", "overview.md"])
        third = self.open(retrace=True, scenario="again")
        self.assertEqual((third["cached"], self.fake.log[-1][0]), (False, "trace"))
        self.assertEqual(third["analysis"], {**first["analysis"], "scenario": "again",
                                             "steps": [{"line": 1, "what": "new step"}]})

    def test_qa_survives_change_and_removal(self):
        self.open()
        self.ask()
        self.ask(None, "outside?")
        self.assertIn("## Notes / Q&A", (self.data / "proj/a.py/main.md").read_text())
        self.assertIn("outside?", (self.data / "proj/a.py/overview.md").read_text())
        self.fake.names = ["Main", "overview"]
        result = self.open("A2")
        self.assertEqual({e["question"] for e in result["qa"]}, {"why?", "outside?"})
        names = sorted(p.name for p in (self.data / "proj/a.py").iterdir())
        self.assertEqual(names, ["Main_3.md", "main.md", "overview.md", "overview_2.md"])
        self.upload(**{"a.py": "A2"})
        self.assertEqual(len(self.open("A2")["qa"]), 2)

    def test_failed_describe_still_uploads(self):
        self.fake.error = ("rate_limited", "slow down sekret")
        result = self.upload()
        self.assertEqual((result["upload"], result["warning"]),
                         ("d/proj", {"code": "rate_limited", "message": "slow down ***"}))
        self.assertFalse(self.data.exists())
        with self.assertRaises(llm.LLMError):
            self.open()
        self.fake.error = None
        self.assertFalse(self.open()["cached"])
        self.assertNotIn("warning", self.upload())
        self.fake.error = ("upstream_error", "down")
        changed = self.upload(**{"a.py": "A2", "b.py": "B"})
        self.assertEqual([f["brief"] for f in changed["files"]], ["brief a.py", "brief b.py"])
        self.assertTrue(self.open()["cached"])
        self.fake.error = None
        self.assertEqual(self.upload(**{"a.py": "A2", "b.py": "B"})["calls"], 1)

    def test_skipped_file_is_retried(self):
        self.fake.skip = {"b.py"}
        first = self.upload()
        self.assertIn("b.py", first["warning"]["message"])
        again = self.upload()
        self.assertEqual((again["upload"], again["calls"], "warning" in again), ("d/proj", 1, True))
        self.assertEqual([f["path"] for f in self.fake.log[-1][1]], ["b.py"])
        self.fake.error = ("invalid_json", "none described")
        self.assertEqual(self.upload()["files"][0]["brief"], "brief a.py")
        self.fake.error, self.fake.skip = None, set()
        self.assertNotIn("warning", self.upload())
        self.assertEqual(self.upload()["calls"], 0)

    def test_loose_files_ignore_old_overview(self):
        self.upload(None, **{"a.py": "A", "b.py": "B"})
        self.upload(None, **{"a.py": "A", "c.py": "C"})
        self.assertEqual(self.fake.log[-1][2], "")
        self.assertEqual([f["path"] for f in self.fake.log[-1][1]], ["a.py", "c.py"])
        self.assertEqual(self.upload(None, **{"a.py": "A", "c.py": "C"})["calls"], 0)

    def test_failed_write_is_not_cached(self):
        self.open()
        real = self.app.store.write
        def broken(path, body, data):
            if path.name == "Box.get.md":
                raise OSError(28, "disk full")
            real(path, body, data)
        self.app.store.write = broken
        with self.assertRaises(OSError):
            self.open("A2")
        self.app.store.write = real
        self.assertFalse(self.open("A")["cached"])
        self.assertEqual(list(self.data.rglob("*.tmp")), [])

    def test_damaged_file_keeps_qa(self):
        self.open()
        self.ask(question="first?")
        self.ask(None, "second?\nmore")
        main, overview = self.data / "proj/a.py/main.md", self.data / "proj/a.py/overview.md"
        main.write_text(main.read_text().rsplit("<!-- cfv-data", 1)[0])  # block gone: read the text
        overview.write_text(overview.read_text().replace('"path"', 'path'))  # block broken elsewhere
        result = self.open()
        self.assertCountEqual([e["question"] for e in result["qa"]], ["first?", "second?\nmore"])
        self.assertNotIn("warning", result)
        self.assertTrue((self.data / "proj/a.py/main.md.1.bak").is_file())

    def test_unrecoverable_file_warns(self):
        self.open()
        (self.data / "proj/a.py/main.md").write_text("my notes")
        result = self.open()
        self.assertEqual((result["cached"], result["warning"]["code"]), (False, "damaged_file"))
        self.assertEqual((self.data / "proj/a.py/main.md.1.bak").read_text(), "my notes")

    def test_unsaved_answer_is_still_returned(self):
        def broken(*args):
            raise OSError(28, "disk full")
        self.app.store.write = broken
        result = self.ask()
        self.assertEqual((result["entry"]["answer"], result["warning"]["code"]),
                         ("answer to why?", "storage_error"))

    def test_browser_gone(self):
        handler = object.__new__(server.Handler)
        def gone(*args):
            raise BrokenPipeError
        handler.send_response = gone
        handler.send(200, b"{}")
        self.assertTrue(handler.close_connection)

    def test_paths_stay_inside(self):
        for root, path in (("proj", "../x"), ("proj", "/etc/x"), ("proj", "a//b"), ("..", "x"), ("a/..", "x")):
            if root == "a/..":
                self.upload(root, x="1")  # slashes in a folder name are replaced
                continue
            with self.assertRaises(ValueError, msg=(root, path)):
                self.upload(root, **{path: "1"})
        self.upload("p", **{"p_overview.md": "1", "..\\..\\x": "2"})
        inside = self.data.resolve()
        self.assertTrue(all(p.resolve().is_relative_to(inside) for p in self.data.parent.rglob("*")
                            if p.resolve() != inside))

    def request(self, path, body=None, **headers):
        url = f"http://127.0.0.1:{self.server.server_port}{path}"
        data = None if body is None else json.dumps(body).encode()
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data, headers)) as res:
                return res.status, json.load(res)
        except urllib.error.HTTPError as e:
            raw = e.read()
            return e.code, json.loads(raw) if raw.startswith(b"{") else raw

    def test_http(self):
        json_type = {"Content-Type": "application/json"}
        body = {"root": None, "files": [{"path": "x.py", "text": "X"}]}
        self.assertEqual(self.request("/api/status")[1], {"ready": True, "provider": "fake", "model": "m"})
        self.assertEqual(self.request("/api/status", Host="evil.example")[0], 404)
        self.assertEqual(self.request("/api/upload", body)[0], 403)
        self.assertEqual(self.request("/api/upload", body, **json_type, Host="evil.example")[0], 403)
        self.assertEqual(self.request("/api/upload", body, **json_type)[0], 200)
        self.assertEqual(self.request("/api/open", {"upload": "zz"}, **json_type)[0], 400)
        self.fake.error = ("rate_limited", "slow down sekret")
        status, reply = self.request("/api/open", {"upload": "f", "path": "x.py", "text": "X"}, **json_type)
        self.assertEqual((status, reply), (429, {"code": "rate_limited", "message": "slow down ***"}))

if __name__ == "__main__":
    unittest.main()
