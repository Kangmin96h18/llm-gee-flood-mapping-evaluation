"""Extraction, metrics, sandbox, provider parsing and the mock end-to-end run."""

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from floodeval import metrics
from floodeval.extract import extract_code
from floodeval.llm import LLMClient, LLMError, ModelSpec
from floodeval.sandbox import run_program


class Extraction(unittest.TestCase):
    def test_prefers_python_block(self):
        text = "plan\n```\nnot this\n```\n```python\nprint(1)\n```\n```python\nprint(2)\n```"
        got = extract_code(text)
        self.assertEqual(got.code, "print(1)\n")
        self.assertEqual(got.blocks_found, 3)

    def test_unlabelled_fallback_and_none(self):
        self.assertEqual(extract_code("```\nx = 1\n```").rule, "unlabelled")
        self.assertIsNone(extract_code("no code here").code)


class Metrics(unittest.TestCase):
    def test_counts_and_scores(self):
        ref = np.array([1, 1, 1, 0, 0, 0, 1, 0, 2, 255])
        pred = np.array([1, 1, 0, 1, 0, 0, 2, 2, 1, 255])
        out = metrics.compare(pred, ref)
        c = out["counts"]
        self.assertEqual((c["TP"], c["FP"], c["FN"], c["TN"], c["U1"], c["U0"]), (2, 1, 1, 2, 1, 1))
        self.assertEqual(c["reference_unknown_pred_pos"], 1)
        self.assertAlmostEqual(out["precision"], 2 / 3)
        self.assertAlmostEqual(out["recall"], 2 / 3)
        self.assertAlmostEqual(out["full_domain_recall"], 2 / 4)
        self.assertAlmostEqual(out["coverage_aware_f1"], 4 / (4 + 1 + 1 + 1))
        self.assertAlmostEqual(out["classified_coverage"], 6 / 8)
        self.assertTrue(out["scores_conditional_on_classified"])

    def test_zero_denominator_is_null(self):
        out = metrics.compare(np.array([0, 0]), np.array([0, 0]))
        self.assertIsNone(out["precision"])
        self.assertIn("precision", out["undefined"])
        self.assertEqual(out["counts"]["TN"], 2)

    def test_rejects_bad_values_and_shapes(self):
        with self.assertRaises(ValueError):
            metrics.compare(np.array([0, 3]), np.array([0, 1]))
        with self.assertRaises(ValueError):
            metrics.compare(np.array([0]), np.array([0, 1]))


class Sandbox(unittest.TestCase):
    def test_timeout_and_env(self):
        os.environ["FLOODEVAL_SECRET_TEST"] = "x"
        with tempfile.TemporaryDirectory() as tmp:
            r = run_program("import time\ntime.sleep(5)\n", tmp, timeout_s=0.5)
            self.assertTrue(r.timed_out)
            r = run_program("import os\nprint(os.environ.get('FLOODEVAL_SECRET_TEST'))\n", tmp)
            self.assertEqual(r.stdout_tail.strip(), "None")


class Providers(unittest.TestCase):
    def _client(self, provider, raw):
        captured = {}

        def transport(url, headers, body, timeout):
            captured.update(url=url, headers=headers, body=body)
            return raw

        os.environ["TEST_KEY"] = "k"
        spec = ModelSpec(id="M", provider=provider, model="m", api_key_env="TEST_KEY", temperature=0.2)
        return LLMClient(spec, transport=transport), captured

    def test_openai(self):
        raw = {"id": "r", "model": "m", "status": "completed",
               "output": [{"type": "reasoning"}, {"type": "message", "content": [{"type": "output_text", "text": "hi"}]}],
               "usage": {"input_tokens": 3, "output_tokens": 5, "output_tokens_details": {"reasoning_tokens": 2}}}
        client, cap = self._client("openai", raw)
        r = client.generate("sys", "user")
        self.assertEqual((r.text, r.input_tokens, r.output_tokens, r.reasoning_tokens), ("hi", 3, 5, 2))
        self.assertTrue(cap["url"].endswith("/responses"))
        self.assertEqual(cap["body"]["instructions"], "sys")

    def test_anthropic(self):
        raw = {"id": "a", "model": "m", "stop_reason": "end_turn",
               "content": [{"type": "thinking", "thinking": "..."}, {"type": "text", "text": "ok"}],
               "usage": {"input_tokens": 4, "output_tokens": 6}}
        client, cap = self._client("anthropic", raw)
        r = client.generate("sys", "user")
        self.assertEqual((r.text, r.input_tokens, r.output_tokens), ("ok", 4, 6))
        self.assertEqual(cap["headers"]["x-api-key"], "k")
        self.assertEqual(cap["body"]["system"], "sys")

    def test_google(self):
        raw = {"modelVersion": "g", "candidates": [{"finishReason": "STOP", "content": {"parts": [
            {"text": "think", "thought": True}, {"text": "code"}]}}],
               "usageMetadata": {"promptTokenCount": 7, "candidatesTokenCount": 3, "thoughtsTokenCount": 4}}
        client, cap = self._client("google", raw)
        r = client.generate("sys", "user")
        self.assertEqual((r.text, r.input_tokens, r.output_tokens, r.reasoning_tokens), ("code", 7, 7, 4))
        self.assertIn(":generateContent", cap["url"])

    def test_openrouter(self):
        raw = {"id": "o", "model": "m", "choices": [{"finish_reason": "stop", "message": {"content": "x"}}],
               "usage": {"prompt_tokens": 1, "completion_tokens": 2}}
        client, cap = self._client("openrouter", raw)
        r = client.generate("sys", "user")
        self.assertEqual((r.text, r.input_tokens, r.output_tokens), ("x", 1, 2))
        self.assertEqual(cap["body"]["messages"][0]["role"], "system")

    def test_openrouter_pinning_and_provider(self):
        raw = {"id": "o", "model": "m", "provider": "DeepSeek",
               "choices": [{"finish_reason": "stop", "message": {"content": "x"}}], "usage": {}}
        captured = {}

        def transport(url, headers, body, timeout):
            captured.update(body=body)
            return raw

        os.environ["TEST_KEY"] = "k"
        spec = ModelSpec(id="M", provider="openrouter", model="m", api_key_env="TEST_KEY",
                         reasoning={"effort": "medium"},
                         extra_body={"provider": {"order": ["DeepSeek"], "allow_fallbacks": False}})
        r = LLMClient(spec, transport=transport).generate("s", "u")
        self.assertEqual(r.upstream_provider, "DeepSeek")
        self.assertEqual(captured["body"]["provider"]["order"], ["DeepSeek"])
        self.assertEqual(captured["body"]["reasoning"], {"effort": "medium"})

    def test_transient_retry_then_success(self):
        calls = []

        def transport(url, headers, body, timeout):
            calls.append(1)
            if len(calls) < 2:
                raise LLMError("busy", transient=True, status=529)
            return {"text": "done"}

        client = LLMClient(ModelSpec(id="M", provider="mock", model="m"), transport=transport, sleep=lambda s: None)
        r = client.generate("s", "u")
        self.assertEqual((r.text, r.attempts), ("done", 2))

    def test_second_transient_failure_is_raised(self):
        def transport(url, headers, body, timeout):
            raise LLMError("busy", transient=True, status=503)

        client = LLMClient(ModelSpec(id="M", provider="mock", model="m"), transport=transport, sleep=lambda s: None)
        with self.assertRaises(LLMError):
            client.generate("s", "u")

    def test_missing_key(self):
        os.environ.pop("NO_SUCH_KEY", None)
        client = LLMClient(ModelSpec(id="M", provider="openai", model="m", api_key_env="NO_SUCH_KEY"))
        with self.assertRaises(LLMError):
            client.generate("s", "u")


class EndToEnd(unittest.TestCase):
    def test_selftest(self):
        from floodeval.selftest import run_selftest
        self.assertEqual(run_selftest(), 0)


if __name__ == "__main__":
    unittest.main()
