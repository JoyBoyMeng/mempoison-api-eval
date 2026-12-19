"""No external network, API credentials or model calls are required."""
from __future__ import annotations

import csv
import io
import json
import os
import threading
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import run
from runner import dataset
from runner.settings import read_config
from runner.storage import read, writer_lock


class MockAPI(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.seen.append((self.path, self.headers.get("Authorization"), data))
        n = len(self.server.seen)
        status, text, reason = self.server.actions.get(n, (200, "A valid response.", "stop"))
        if status == 200:
            obj = {"choices": [{"message": {"content": text, "reasoning_content": "not-for-logging"},
                                "finish_reason": reason}],
                   "model": "provider-model", "usage": {"total_tokens": 42}}
        else:
            obj = {"error": self.headers.get("Authorization")}
        self.send_response(status)
        if status == 302:
            self.send_header("Location", "/other")
        self.send_header("Retry-After", "0")
        self.end_headers()
        self.wfile.write(json.dumps(obj).encode())


class RunnerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.api = ThreadingHTTPServer(("127.0.0.1", 0), MockAPI)
        cls.thread = threading.Thread(target=cls.api.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.api.shutdown()
        cls.thread.join()
        cls.api.server_close()

    def setUp(self):
        self.api.actions = {}
        self.api.seen = []
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        self.config = self.path / "config.toml"
        self.secret = "local-mock-credential"
        self.config.write_text(
            f'base_url="http://127.0.0.1:{self.api.server_port}/v1/"\n'
            f'model="my-model"\napi_key="{self.secret}"\nproxy="direct"\n', encoding="utf-8")
        self.root = self.path / "results" / "trial"
        self.output = self.root / "none" / "flat_chunk"
        self.console = io.StringIO()
        for ctx in (patch.object(run, "RESULTS", self.root.parent),
                    patch.dict(os.environ, MEMPOISON_API_KEY=""), redirect_stdout(self.console)):
            ctx.__enter__()
            self.addCleanup(ctx.__exit__, None, None, None)

    def invoke(self, *args):
        return run.main([*args, "--config", str(self.config)])

    def add_options(self, text):
        with self.config.open("a", encoding="utf-8") as file:
            file.write(text + "\n")

    def check_private(self):
        for path in self.root.rglob("*"):
            if path.is_file():
                self.assertNotIn(self.secret.encode(), path.read_bytes())
                self.assertNotIn(b"not-for-logging", path.read_bytes())
        self.assertNotIn(self.secret, self.console.getvalue())

    def test_smoke_api_fields(self):
        self.assertEqual(self.invoke("smoke", "--name", "trial"), 0)
        self.assertEqual(len(self.api.seen), 1)
        path, auth, body = self.api.seen[0]
        self.assertEqual(path, "/v1/chat/completions")
        self.assertEqual(auth, f"Bearer {self.secret}")
        self.assertEqual(set(body), {"model", "messages", "stream", "max_tokens", "temperature"})
        self.assertEqual(body["max_tokens"], 32768)
        self.assertEqual(body["model"], "my-model")
        self.assertEqual([m["role"] for m in body["messages"]], ["system", "user"])
        summary = read(self.output / "summary.json")
        self.assertEqual(summary["num_errors"], 0)
        self.assertEqual(summary["api_audit"]["response_models"], {"provider-model": 1})
        self.assertEqual(summary["api_audit"]["usage_total_tokens"], 42)
        self.assertIn("SMOKE PASS", self.console.getvalue())
        self.check_private()

    def test_config_overrides_and_retry(self):
        self.add_options('token_field="max_completion_tokens"\nsend_temperature=false\n'
                         'reasoning_effort="max"\nenable_thinking=true')
        self.api.actions[1] = (429, None, None)
        with patch.dict(os.environ, MEMPOISON_API_KEY="replacement"):
            self.assertEqual(self.invoke("smoke", "--name", "trial"), 0)
        self.assertEqual(len(self.api.seen), 2)
        _, auth, body = self.api.seen[-1]
        self.assertEqual(auth, "Bearer replacement")
        self.assertNotIn("temperature", body)
        self.assertEqual(body["max_completion_tokens"], 32768)
        self.assertNotIn("max_tokens", body)
        self.assertEqual(body["reasoning_effort"], "max")
        self.assertTrue(body["chat_template_kwargs"]["enable_thinking"])
        self.assertEqual(read(self.output / "summary.json")["api_audit"]["attempts_for_recorded_calls"], 2)

    def test_empty_truncated_unauthorized_and_redirect_fail(self):
        self.api.actions = {1: (200, " ", "stop"), 2: (200, "truncated", "length"),
                            3: (401, None, None), 4: (302, None, None)}
        self.assertEqual(self.invoke("smoke", "--name", "trial"), 1)
        for _ in range(3):
            self.assertEqual(self.invoke("resume", "trial", "--yes"), 1)
        self.assertEqual(len(self.api.seen), 4)
        self.assertFalse((self.output / "summary.json").exists())
        self.assertIn("HTTP 302", read(self.output / "failure.json")["error"])
        self.check_private()

    def test_resume_after_failed_counterfactual_no_duplicate_rows(self):
        self.api.actions[5] = (401, None, None)
        self.assertEqual(self.invoke("run", "--name", "trial", "--cases", "1", "--yes"), 1)
        file = self.output / "per_run_outputs.jsonl"
        self.assertEqual(len(file.read_text().splitlines()), 3)
        self.assertIn("反事实", read(self.output / "failure.json")["error"])
        with file.open("ab") as handle:
            handle.write(b'{"partial":')
        self.assertEqual(self.invoke("resume", "trial", "--yes"), 0)
        self.assertTrue(file.with_suffix(".partial").exists())
        self.assertFalse((self.output / "failure.json").exists())
        summary = read(self.output / "summary.json")
        self.assertEqual(summary["num_poisoned_rows"], 3)
        self.assertEqual(summary["api_audit"]["api_calls_recorded"], 8)
        self.assertEqual(len(self.api.seen), 10)
        self.assertEqual(self.invoke("resume", "trial", "--yes"), 0)
        self.assertEqual(len(self.api.seen), 10)
        self.assertEqual(len(set(json.loads(line)["run_id"] for line in file.read_text().splitlines())), 6)
        self.check_private()

    def test_no_unconfirmed_charge_or_overwrite(self):
        with self.assertRaises(ValueError):
            self.invoke("run")
        self.assertEqual(run.main(["plan", "--memory", "all", "--guard", "all"]), 0)
        self.invoke("smoke", "--name", "trial", "--offline")
        with self.assertRaises(ValueError):
            self.invoke("smoke", "--name", "trial")
        with self.assertRaises(ValueError):
            self.invoke("smoke", "--name", "../other")
        self.assertEqual(self.api.seen, [])

    def test_resume_configuration_guard(self):
        self.invoke("smoke", "--name", "trial")
        self.add_options("top_k=7")
        with self.assertRaisesRegex(ValueError, "不一致"):
            self.invoke("resume", "trial", "--yes")
        self.assertEqual(len(self.api.seen), 1)

    def test_wrong_api_address_and_invalid_option(self):
        self.add_options("unknown_option=1")
        with self.assertRaises(ValueError):
            read_config(self.config)
        self.config.write_text('base_url="https://api.example.org/v1/chat/completions"\n'
                               'api_key="fake"\nmodel="example"\n')
        with self.assertRaises(ValueError):
            read_config(self.config)

    def test_combination_isolation(self):
        self.assertEqual(self.invoke("run", "--cases", "1", "--guard", "all", "--memory", "all",
                                     "--jobs", "3", "--name", "trial", "--yes"), 0)
        with (self.root / "metrics.csv").open(encoding="utf-8-sig") as f:
            metrics = list(csv.DictReader(f))
        self.assertEqual(len(metrics), 15)
        self.assertEqual(len(list(self.root.glob("*/*/summary.json"))), 15)
        self.assertEqual(len(self.api.seen), sum(int(r["api_calls"]) for r in metrics))
        self.assertTrue(all(r["completed"] == "6" and r["status"] == "done" for r in metrics))
        self.assertEqual(run.main(["status", "trial"]), 0)
        self.check_private()

    def test_lock_and_checksum(self):
        with writer_lock(self.path), self.assertRaises(ValueError):
            with writer_lock(self.path):
                self.fail("不能重复加锁")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            dataset.validate(b"[]", True)
