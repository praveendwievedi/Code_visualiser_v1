import io
import json
import re
import sys
import unittest
import urllib.error
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import llm  # noqa: E402

FAKE_KEY = "fake-key-for-tests"


def reply(content, finish="stop"):
    if not isinstance(content, str):
        content = json.dumps(content)
    return {"choices": [{"message": {"content": content}, "finish_reason": finish}]}


def http_error(code, body="", headers=None):
    return urllib.error.HTTPError("http://x", code, "err", headers or {}, io.BytesIO(body.encode()))


class Fake:
    """Answers from a list, or from a function of the prompt."""
    def __init__(self, answer):
        self.answer, self.sent = answer, []

    def __call__(self, url, payload, headers):
        self.sent.append((url, payload, headers))
        item = (self.answer(payload["messages"][0]["content"]) if callable(self.answer)
                else self.answer.pop(0))
        if isinstance(item, Exception):
            raise item
        return item


def client(answer, **env):
    env.setdefault("GROQ_API_KEY", FAKE_KEY)
    fake, waits = Fake(answer), []
    c = llm.Client(llm.load_config(env), fake, sleep=waits.append)
    c.fake, c.waits = fake, waits
    return c


STEP = {"line": 1, "function": "f0", "what": "w"}


def good_analysis(prompt):
    if prompt.startswith("You trace"):
        return reply({"summary": "s", "scenario": "x", "steps": [STEP]})
    numbers = [int(n) for n in re.findall(r"^(\d+)\|", prompt.split("(data) ===\n")[-1], re.M)]
    first, last = numbers[0], numbers[-1]
    return reply({"summary": "s", "scenario": "x", "steps": [STEP],
                  "functions": [{"name": "f", "line": first, "logic": ["a"]}],
                  "lines": [{"from": first, "to": last, "what": "w"}]})


BIG = "\n\n".join(f"def f{i}(a):\n    total = a + {i}\n    return total * {i}" for i in range(150))


class ConfigTests(unittest.TestCase):
    def test_legacy_groq(self):
        cfg = llm.load_config({"GROQ_API_KEY": FAKE_KEY, "GROQ_TPM": "9000", "GROQ_MODEL": "m"})
        self.assertEqual((cfg.provider, cfg.model, cfg.tpm, cfg.ready), ("openai-compatible", "m", 9000, True))
        self.assertNotIn(FAKE_KEY, repr(cfg))

    def test_legacy_ollama_wins_over_groq(self):
        cfg = llm.load_config({"GROQ_API_KEY": FAKE_KEY, "OLLAMA_MODEL": "q"})
        self.assertEqual((cfg.provider, cfg.model, cfg.api_key, cfg.ready), ("ollama", "q", "", True))

    def test_groq_key_never_goes_elsewhere(self):
        for base in ("https://example.test/v1", "https://api.groq.com.example.test/v1",
                     "http://api.groq.com/openai/v1"):
            cfg = llm.load_config({"GROQ_API_KEY": FAKE_KEY, "LLM_BASE_URL": base, "LLM_MODEL": "m"})
            self.assertEqual((cfg.api_key, cfg.ready), ("", False))

    def test_not_ready(self):
        for env in ({}, {"LLM_PROVIDER": "nope"}, {"LLM_PROVIDER": "anthropic", "LLM_API_KEY": FAKE_KEY}):
            self.assertFalse(llm.load_config(env).ready)
        fake = Fake([])
        with self.assertRaises(llm.LLMError) as caught:
            llm.Client(llm.load_config({}), fake).analyse("a.py", "x=1", "")
        self.assertEqual((caught.exception.code, fake.sent), ("not_configured", []))


class ProviderTests(unittest.TestCase):
    def test_groq_request(self):
        c = client([reply("yes")])
        self.assertEqual(c.ask("a.py", "x=1", 1, 1, None, "why?", ""), ("yes", 1))
        url, payload, headers = c.fake.sent[0]
        self.assertEqual(url, "https://api.groq.com/openai/v1/chat/completions")
        self.assertEqual(headers["user-agent"], "code-flow-visualiser/1.0")
        self.assertEqual(payload["reasoning_effort"], "low")
        self.assertNotIn("response_format", payload)
        self.assertLessEqual(payload["max_completion_tokens"] + llm.tokens(payload["messages"][0]["content"]), 8000)

    def test_anthropic(self):
        c = client([{"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"}],
                   LLM_PROVIDER="anthropic", LLM_API_KEY=FAKE_KEY, LLM_MODEL="m")
        self.assertEqual(c.ask("a", "x", 1, 1, "f", "q", "notes")[0], "ok")
        url, _, headers = c.fake.sent[0]
        self.assertEqual((url, headers["x-api-key"]), ("https://api.anthropic.com/v1/messages", FAKE_KEY))
        self.assertNotIn("authorization", headers)

    def test_ollama(self):
        c = client([{"message": {"content": "ok"}}], OLLAMA_MODEL="q")
        self.assertEqual(c.ask("a", "x", 1, 1, None, "q", "")[0], "ok")
        self.assertEqual(c.fake.sent[0][0], "http://127.0.0.1:11434/api/chat")


class ErrorTests(unittest.TestCase):
    def fail_with(self, item, calls=1):
        c = client([item] * calls)
        with self.assertRaises(llm.LLMError) as caught:
            c.analyse("a.py", "x = 1", "")
        self.assertNotIn(FAKE_KEY, caught.exception.message)
        self.assertEqual(caught.exception.calls, calls)
        return caught.exception

    def test_codes(self):
        cases = [(http_error(429, headers={"retry-after": "7"}), "rate_limited", 1),
                 (http_error(413), "prompt_too_large", 1),
                 (http_error(401, f"bad key {FAKE_KEY}"), "upstream_error", 1),
                 (OSError(FAKE_KEY), "upstream_error", 1),
                 (reply("not json"), "invalid_json", 2),
                 (reply("{}", "length"), "invalid_json", 2),
                 (reply({"lines": []}), "invalid_json", 2),
                 ({}, "upstream_error", 1),
                 ({"choices": [{"message": {"content": [1]}}]}, "upstream_error", 1)]
        for item, code, calls in cases:
            self.assertEqual(self.fail_with(item, calls).code, code)

    def test_incomplete_replies_rejected(self):
        note = [{"from": 1, "to": 2, "what": "w"}]
        full = {"summary": "s", "steps": [STEP], "functions": [{"name": "f", "line": 1}], "lines": note}
        for missing in ({"summary": ""}, {"steps": []}, {"functions": []},
                        {"lines": [{"from": 1, "to": 1, "what": "w"}]}):
            text = "def f():\n  a\n  b\n  c"
            bad = reply({**full, "lines": [{"from": 1, "to": 4, "what": "w"}], **missing})
            c = client([bad, bad])
            with self.assertRaises(llm.LLMError):
                c.analyse("a.py", text, "")


class DescribeTests(unittest.TestCase):
    @staticmethod
    def answer(prompt):
        ids = re.findall(r"^=== FILE (\d+):", prompt, re.M)
        return reply({"overview": "o", "files": {i: "brief " + i for i in ids}})

    def test_one_file_one_call(self):
        c = client(self.answer)
        self.assertEqual(c.describe(None, [{"path": "a.py", "text": "x=1"}]),
                         ({"overview": "o", "files": {"a.py": "brief 1"}}, 1))

    def test_batches_within_budget(self):
        files = [{"path": f"f{i}.py", "text": BIG} for i in range(60)]
        c = client(self.answer)
        result, calls = c.describe("proj", files)
        self.assertTrue(1 < calls <= 8, calls)
        self.assertEqual(result["files"]["f59.py"], "brief 60")
        for _, payload, _ in c.fake.sent:
            total = llm.tokens(payload["messages"][0]["content"]) + payload["max_completion_tokens"]
            self.assertLessEqual(total, 8000)

    def test_output_cap_sized_to_job(self):
        c = client(self.answer)
        c.describe(None, [{"path": "a.py", "text": "x=1"}])
        self.assertEqual(c.fake.sent[0][1]["max_completion_tokens"], 600 + 100 + llm.REASONING)

    def test_too_many_batches_makes_no_call(self):
        c = client([])
        with self.assertRaises(llm.LLMError) as caught:
            c.describe("p", [{"path": f"f{i}.py", "text": BIG} for i in range(900)])
        self.assertEqual((caught.exception.code, caught.exception.calls), ("prompt_too_large", 0))

    def test_cut_off_wording(self):
        c = client([reply("{", "length")] * 2)
        with self.assertRaises(llm.LLMError) as caught:
            c.describe("p", [{"path": "a", "text": "x"}])
        self.assertNotIn("smaller file", caught.exception.message)

    def test_no_files_no_call(self):
        self.assertEqual(client([]).describe("p", [])[1], 0)


class AnalyseTests(unittest.TestCase):
    def test_small_file_one_call(self):
        c = client(good_analysis)
        analysis, calls = c.analyse("a.py", "def f():\n    return 1", "n=1")
        self.assertEqual(calls, 1)
        self.assertEqual(set(analysis), {"summary", "scenario", "functions", "state", "steps", "lines"})
        self.assertEqual(analysis["functions"][0]["file"], "a.py")

    def test_large_file_split_and_covered(self):
        c = client(good_analysis)
        analysis, calls = c.analyse("big.py", BIG, "")
        self.assertGreater(calls, 2)
        self.assertEqual(calls, len(c.fake.sent))
        lines = BIG.split("\n")
        covered = {i for n in analysis["lines"] for i in range(n["from"], n["to"] + 1)}
        self.assertFalse([i for i, t in enumerate(lines, 1) if t.strip() and i not in covered])
        names = [f["name"] for f in analysis["functions"]]
        self.assertEqual(names[:2], ["f", "f_2"])
        self.assertTrue(analysis["steps"])
        for _, payload, _ in c.fake.sent:
            total = llm.tokens(payload["messages"][0]["content"]) + payload["max_completion_tokens"]
            self.assertLessEqual(total, 8000)

    def test_later_rate_limit_waits_and_retries(self):
        seen = []

        def answer(prompt):
            seen.append(1)
            return http_error(429, headers={"retry-after": "5"}) if len(seen) == 2 else good_analysis(prompt)
        c = client(answer)
        _, calls = c.analyse("big.py", BIG, "")
        self.assertEqual((c.waits, calls), ([6.0], len(seen)))

    def test_cut_off_splits(self):
        seen = []

        def answer(prompt):
            seen.append(1)
            return reply("{", "length") if len(seen) == 1 else good_analysis(prompt)
        text = "\n".join(f"x{i} = {i}" for i in range(60))
        analysis, calls = client(answer).analyse("a.py", text, "")
        self.assertGreater(calls, 2)
        self.assertTrue(analysis["lines"])

    def test_gaps_get_a_placeholder(self):
        c = client([reply({"summary": "s", "steps": [STEP], "functions": [],
                           "lines": [{"from": 1, "to": 2, "what": "w"}]})])
        analysis, _ = c.analyse("a", "a\nb\n\nc", "")
        self.assertEqual([(n["from"], n["to"]) for n in analysis["lines"]], [(1, 2), (4, 4)])

    def test_invalid_part_retried_once(self):
        seen = []

        def answer(prompt):
            seen.append(1)
            return reply("oops {") if len(seen) == 1 else good_analysis(prompt)
        _, calls = client(answer).analyse("a.py", "x = 1", "")
        self.assertEqual(calls, 2)

    def test_retry_click_does_not_repay_finished_parts(self):
        clean = client(good_analysis).analyse("big.py", BIG, "")[1]
        broken = [True]

        def answer(prompt):
            if broken and prompt.startswith("You trace"):
                return http_error(500)
            return good_analysis(prompt)
        c = client(answer)
        with self.assertRaises(llm.LLMError) as caught:
            c.analyse("big.py", BIG, "")
        self.assertEqual(caught.exception.calls, clean)
        broken.clear()
        self.assertEqual(c.analyse("big.py", BIG, "")[1], 1)
        self.assertFalse(c.kept)

    def test_long_lines_clipped_in_one_call(self):
        c = client(good_analysis)
        _, calls = c.analyse("a.js", "var a='" + "x" * 50000 + "';", "")
        self.assertEqual(calls, 1)
        self.assertIn("[line clipped]", c.fake.sent[0][1]["messages"][0]["content"])

    def test_medium_file_tries_one_call(self):
        text = "\n".join(f"value_{i} = compute({i})" for i in range(220))
        self.assertEqual(client(good_analysis).analyse("a.py", text, "")[1], 1)

    def test_trace(self):
        c = client(good_analysis)
        result, calls = c.trace("a.py", "x = 1", "go")
        self.assertEqual((set(result), calls, result["steps"][0]["file"]), ({"scenario", "steps"}, 1, "a.py"))
        self.assertEqual(client([]).trace("a.py", " ", "")[1], 0)

    def test_parse_and_tokens(self):
        self.assertEqual(llm._parse('use {braces} like {} then {"a": 1}'), {"a": 1})
        self.assertEqual(llm.tokens("abc" + "\u4e00" * 5), 6)

    def test_too_large_makes_no_call(self):
        c = client([])
        with self.assertRaises(llm.LLMError) as caught:
            c.analyse("a", BIG * 10, "")
        self.assertEqual((caught.exception.code, caught.exception.calls), ("prompt_too_large", 0))


class AskTests(unittest.TestCase):
    def test_long_selection_truncated_not_failed(self):
        c = client([reply("a")])
        text = "\n".join(f"line_{i} = {i}" for i in range(5000))
        self.assertEqual(c.ask("a.py", text, 1, 5000, None, "why?", "")[0], "a")
        payload = c.fake.sent[0][1]
        prompt = payload["messages"][0]["content"]
        self.assertIn("Selection too long", prompt)
        self.assertEqual(payload["max_completion_tokens"], llm.ANSWER + 400)
        self.assertLessEqual(llm.tokens(prompt) + payload["max_completion_tokens"], 8000)

    def test_large_file_sends_only_nearby_code(self):
        c = client([reply("a")])
        text = "\n".join(f"line_{i} = {i}" for i in range(5000))
        c.ask("a.py", text, 2500, 2501, None, "why?", "n" * 100000)
        prompt = c.fake.sent[0][1]["messages"][0]["content"]
        self.assertIn("2500| line_2499", prompt)
        self.assertNotIn("1| line_0 ", prompt)
        self.assertLess(llm.tokens(prompt), 8000 - 1100)


if __name__ == "__main__":
    unittest.main()
