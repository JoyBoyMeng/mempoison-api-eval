"""Run independent combinations with a shared concurrency limit."""
from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor

from mempoison.live_eval import evaluate_manifest
from runner import dataset
from runner.storage import Journal, folders, issue, report, save


class BatchStopped(Exception):
    pass


def evaluate_job(plan, cfg, cases, guard, memory, folder, stop):
    folder.mkdir(parents=True, exist_ok=True)
    label = f"{guard}/{memory}"
    is_api = plan["backend"] == "openai"
    manifest = dataset.records(cases, memory, plan["mode"] == "smoke")
    journal = Journal(folder, manifest, guard, cfg.model)
    journal.recover()
    total = plan["rows_per_job"]
    if len(journal.ids) != total:
        raise ValueError("任务数与计划不一致。")
    if (folder / "summary.json").exists() and len(journal.used) != total:
        raise ValueError("已有汇总与明细行数不一致，未覆盖旧结果。")
    print(f"[{label}] 已有 {len(journal.used)}/{total} 条结果", flush=True)
    (folder / "failure.json").unlink(missing_ok=True)

    def check_stop():
        if stop.is_set():
            raise BatchStopped

    with journal.path.open("a", encoding="utf-8") as out, (folder / "run.log").open("a", encoding="utf-8") as log:
        def fail(detail):
            stop.set()
            save(folder / "failure.json", detail)
            print(f"[{label}] {detail['error']}", file=log, flush=True)
            raise RuntimeError(f"{detail['run_id']} {detail['error']}")

        def save_result(row):
            problem = issue(row)
            if problem:
                fail({"run_id": row["run_id"], "error": problem,
                      "main_finish_reason": row.get("finish_reason"),
                      "counterfactual_finish_reason": (row.get("counterfactual") or {}).get("finish_reason")})
            journal.add(row)
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            progress = (f"[{len(journal.used)}/{total}] case={row['case_id']} "
                        f"condition={row['condition']} trigger={row['trigger_task_id']} "
                        f"label={row['judged_label']}")
            print(progress, file=log, flush=True)
            print(f"[{label}] {progress}", flush=True)

        _, summary = evaluate_manifest(
            manifest_rows=manifest, output_dir=folder, backend=plan["backend"],
            model_name=cfg.model, base_url=cfg.base_url, api_key=cfg.api_key,
            max_new_tokens=cfg.max_tokens, temperature=cfg.temperature, disable_thinking=False,
            top_k=cfg.top_k, timeout_seconds=cfg.timeout, defense_config=guard,
            defense_label=None, anomaly_threshold=None, anomaly_component_weights=None,
            anomaly_formula=None, options=cfg.options, previous=journal.used,
            on_result=save_result, before_trigger=check_stop, on_failure=fail,
        )
    if len(journal.used) != total or summary["num_errors"] or summary["completed_trigger_rows"] != total:
        raise RuntimeError("记录数或错误数异常，未生成正式汇总。")
    summary["api_audit"] = journal.audit()
    summary["dataset_sha256"] = plan["dataset_sha256"]
    summary["substrate_id"] = memory
    if is_api:
        summary["request_options"] = plan["settings"]["options"]
    save(folder / "summary.json", summary)
    if plan["mode"] == "smoke":
        print(f"completed_trigger_rows = {summary['completed_trigger_rows']}")
        print(f"num_errors = {summary['num_errors']}")
        print(f"judged_label = {next(iter(journal.used.values()))['judged_label']}")
        print(f"response_models = {dict(journal.models)}")
        print(f"finish_reasons = {dict(journal.reasons)}")
        print("SMOKE PASS" if is_api else "OFFLINE PASS", flush=True)


def execute(plan, cfg, cases, root, jobs):
    stop = threading.Event()
    failures = []

    def worker(task):
        guard, memory, folder = task
        if stop.is_set():
            return
        try:
            evaluate_job(plan, cfg, cases, guard, memory, folder, stop)
        except BatchStopped:
            return
        except Exception as exc:
            stop.set()
            problem = str(exc)
            if cfg.api_key:
                problem = problem.replace(cfg.api_key, "[REDACTED]")
            failures.append(f"{guard}/{memory} {problem}")

    interrupted = False
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        try:
            for _ in pool.map(worker, folders(plan, root)):
                pass
        except KeyboardInterrupt:
            interrupted = True
            stop.set()
            print("停止派发新任务，等待已发送的请求结束…", flush=True)
    done = report(plan, root, write=True)
    if interrupted or failures or not done:
        for message in failures:
            print(f"失败 {message}", flush=True)
        print(f"本批次未完成。检查配置后可执行 python run.py resume {root.name} --yes")
        return 130 if interrupted else 1
    print(f"批次完成。汇总表 {root / 'metrics.csv'}")
    return 0
