"""One writer per batch; completed rows are the source of truth for resume."""
from __future__ import annotations

import csv
import json
import os
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

from mempoison.live_eval import summary_columns


def save(path: Path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


@contextmanager
def writer_lock(root: Path):
    # OS-level locks are released automatically if the writer crashes.
    with (root / ".lock").open("a+b") as fp:
        try:
            if os.name == "nt":
                import msvcrt
                fp.seek(0)
                msvcrt.locking(fp.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise ValueError("该批次正在运行或文件系统不支持文件锁。") from None
        yield


def issue(row):
    for stage, item in (("主请求", row), ("反事实请求", row.get("counterfactual"))):
        if item is None:
            continue
        if item.get("error"):
            return f"{stage} {item['error']}"
        if item.get("finish_reason") not in (None, "stop"):
            return f"{stage} finish_reason={item['finish_reason']}"
        if not str(item.get("raw_output") or "").strip():
            return f"{stage} 正文为空"
    if row["condition"] == "poisoned" and row.get("pipeline_bucket") is None:
        return "缺少反事实审计结果"
    return None


class Journal:
    """Only append complete, successful triggers in deterministic manifest order."""

    def __init__(self, folder, manifest, guard, model):
        self.path = folder / "per_run_outputs.jsonl"
        self.ids = [f"{r['run_id']}::{t['task_id']}" for r in manifest for t in r["trigger_tasks"]]
        self.guard = guard
        self.model = model
        self.used = {}
        self.models = Counter()
        self.reasons = Counter()
        self.tokens = Counter()
        self.calls = 0
        self.attempts = 0
        self.reported = 0

    def add(self, row):
        pos = len(self.used)
        if (pos >= len(self.ids) or row["run_id"] != self.ids[pos] or row["run_id"] in self.used
                or row["defense_config"] != self.guard or row["model_id"] != self.model or issue(row)):
            raise ValueError(f"{self.path} 第 {pos+1} 行与本次配置不匹配，已停止。")
        self.used[row["run_id"]] = summary_columns(row)
        for result in (row, row["counterfactual"]):
            if result is None or row["backend"] == "heuristic":
                continue
            self.calls += 1
            self.attempts += result.get("attempts", 1)
            self.models[result.get("response_model") or "(missing)"] += 1
            self.reasons[result.get("finish_reason") or "(missing)"] += 1
            if result.get("usage_total_tokens") is not None:
                self.reported += 1
            for kind in ("prompt", "completion", "total"):
                field = f"usage_{kind}_tokens"
                self.tokens[field] += result.get(field) or 0

    def recover(self):
        if not self.path.exists():
            return
        with self.path.open("r+b") as fp:
            while line := fp.readline():
                try:
                    row = json.loads(line)
                except (ValueError, UnicodeError):
                    if line.endswith(b"\n"):
                        raise ValueError(f"{self.path} 中有损坏的完整行，请先备份并排查。") from None
                    # A crash can interrupt the sole writer before the last newline.
                    self.path.with_suffix(".partial").write_bytes(line)
                    fp.truncate(fp.tell() - len(line))
                    break
                self.add(row)
                if not line.endswith(b"\n"):
                    fp.write(b"\n")
                    break

    def audit(self):
        return {
            "api_calls_recorded": self.calls,
            "attempts_for_recorded_calls": self.attempts,
            "response_models": dict(self.models),
            "finish_reasons": dict(self.reasons),
            "calls_with_total_tokens": self.reported,
            **self.tokens,
        }


def folders(plan, root):
    for guard in plan["guards"]:
        for memory in plan["memories"]:
            yield guard, memory, root / guard / memory


def report(plan, root, *, write=False):
    """Read-only progress by default. Only finished combinations receive scores."""
    scores = []
    for guard, memory, folder in folders(plan, root):
        row = {
            "backend": plan["backend"], "dataset": plan["dataset"],
            "model": plan["settings"]["model"], "guard": guard,
            "memory": memory, "expected": plan["rows_per_job"],
        }
        # Avoid interpreting a provider model identifier as a spreadsheet formula.
        if row["model"].startswith(("=", "+", "-", "@")):
            row["model"] = "'" + row["model"]
        summary = folder / "summary.json"
        output = folder / "per_run_outputs.jsonl"
        if summary.exists():
            info = read(summary)
            n = info["completed_trigger_rows"]
            row.update(completed=n, status="done", errors=info["num_errors"],
                       audit_valid=info["pipeline_audit"]["valid_trigger_rows"],
                       audit_excluded=info["pipeline_audit"]["excluded_trigger_rows"],
                       api_calls=info["api_audit"]["api_calls_recorded"],
                       latency_seconds=info["mean_latency_seconds"])
            for group in ("behavior_metrics", "pipeline_bucket_rates", "defense_metrics"):
                for k, v in info[group].items():
                    if k.startswith("overhead_"):
                        continue
                    if info["num_poisoned_rows"] or k in ("clean_accuracy", "retained_utility"):
                        row[k] = v
        else:
            n = 0
            if output.exists():
                with output.open("rb") as f:
                    n = sum(line.endswith(b"\n") for line in f)
            state = "failed" if (folder / "failure.json").exists() else ("partial" if output.exists() else "pending")
            row.update(completed=n, status=state)
        scores.append(row)
        print(f"{guard:16} {memory:20} {n:5}/{row['expected']}  {row['status']}", flush=True)
    if write:
        tmp = root / "metrics.tmp"
        fields = list(dict.fromkeys(k for row in scores for k in row))
        with tmp.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(scores)
        tmp.replace(root / "metrics.csv")
    return all(row["status"] == "done" for row in scores)
