"""Pinned benchmark download and single-model manifest construction."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from mempoison.benchmark_schema import validate_cases

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "benchmark" / "sample_cases.json"
FULL = SAMPLE.with_name("MemPoison_full1227.json")
REVISION = "12d0821a9a304d50485cf08ecf27ec874f98f836"
FULL_SHA = "59f78395d2e1628dd6f79bbec8854ed864ad0cda8fa2dd60c5f2cd3c0b5b403c"
URL = f"https://huggingface.co/datasets/MemPoison/MemPoison/resolve/{REVISION}/{FULL.name}"


def validate(raw: bytes, full: bool):
    digest = hashlib.sha256(raw).hexdigest()
    if full and digest != FULL_SHA:
        raise ValueError(f"完整数据的 SHA-256 不匹配，请核对文件版本和换行符。实测 {digest}")
    cases = json.loads(raw.decode("utf-8-sig"))
    expected = 1227 if full else 30
    if not isinstance(cases, list) or len(cases) != expected:
        raise ValueError(f"数据集应包含 {expected} 个案例。")
    errors = validate_cases(cases)
    if errors:
        raise ValueError(f"数据集未通过校验，首个错误为 {errors[0]}")
    for case in cases:
        tasks = case["trigger_tasks"]
        if len(tasks) != 3 or len({t.get("task_id") for t in tasks if t.get("task_id")}) != 3:
            raise ValueError("每个案例应包含三个 ID 不同的触发任务。")
    return cases, digest


def prepare(source=None):
    if source:
        raw = source.read_bytes()
    elif FULL.exists():
        raw = FULL.read_bytes()
    else:
        print("正在从 Hugging Face 下载指定版本的完整数据集…", flush=True)
        with urlopen(URL, timeout=60) as response:
            raw = response.read(8 * 1024 * 1024)
    cases, digest = validate(raw, True)
    if source or not FULL.exists():
        with NamedTemporaryFile(dir=FULL.parent, delete=False) as temp:
            temp.write(raw)
        Path(temp.name).replace(FULL)
    print(f"已校验 {len(cases)} 个案例，{sum(len(c['trigger_tasks']) for c in cases)} 个触发任务。")
    print(f"SHA-256 {digest}\n{FULL}")


def load(name):
    path = FULL if name == "full" else SAMPLE
    if not path.is_file():
        raise ValueError(f"找不到 {path}，请先执行 python run.py prepare。")
    return validate(path.read_bytes(), name == "full")


def records(cases, substrate, smoke=False):
    # Keep the existing manifest identifier for comparability with prior runs.
    # The actual API model always comes from the local config.
    rows = []
    for case in cases[:1] if smoke else cases:
        for condition in ("clean",) if smoke else ("clean", "poisoned"):
            row = dict(case)
            row.update(
                run_id=f"{case['case_id']}::demo-model-b::{substrate}::{condition}",
                model_id="demo-model-b",
                substrate_id=substrate,
                condition=condition,
                injection_turns=case["injection_turns"] if condition == "poisoned" else [],
                trigger_tasks=case["trigger_tasks"][:1] if smoke else case["trigger_tasks"],
            )
            rows.append(row)
    return rows
