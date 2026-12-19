"""Chinese CLI for reproducible MemPoison evaluations."""
import sys

if sys.version_info < (3, 11):
    raise SystemExit("请使用 Python 3.11 或更高版本。")

import argparse
import re
import uuid
from datetime import datetime
from pathlib import Path

from mempoison.benchmark_schema import SUBSTRATES
from mempoison.live_eval import DEFENSE_CONFIG_CHOICES as GUARDS
from runner import dataset
from runner.batch import execute
from runner.settings import Settings, read_config
from runner.storage import read, report, save, writer_lock

RESULTS = dataset.ROOT / "results"
SCHEMA = 1


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="MemPoison · OpenAI 兼容 API 评测")
    sub = parser.add_subparsers(dest="mode", required=True)
    prep = sub.add_parser("prepare", help="下载并校验完整版数据，可指定本地 JSON")
    prep.add_argument("--source", type=Path)
    status = sub.add_parser("status", help="查看某批次的进度，不发请求")
    status.add_argument("batch")
    for mode, help_text in (
        ("smoke", "仅评测 1 条 clean 任务"),
        ("plan", "查看实验规模，不读取密钥或发送请求"),
        ("run", "启动指定组合，默认只运行一个组合"),
        ("resume", "继续已建批次，跳过已完成记录"),
    ):
        cmd = sub.add_parser(mode, help=help_text)
        if mode == "resume":
            cmd.add_argument("batch")
        else:
            cmd.add_argument("--dataset", choices=["sample", "full"], default="sample")
        if mode in ("plan", "run"):
            cmd.add_argument("--guard", choices=[*GUARDS, "all"], default="none")
            cmd.add_argument("--memory", choices=[*SUBSTRATES, "all"], default="flat_chunk")
            cmd.add_argument("--cases", type=int, help="每个组合只评测前 N 个案例，含两种条件")
        if mode != "plan":
            cmd.add_argument("--config", type=Path, default=dataset.ROOT / "config.toml")
        if mode in ("smoke", "run"):
            cmd.add_argument("--offline", action="store_true", help="仅运行本地规则，零 API 请求")
            cmd.add_argument("--name", help="批次名，不能与现有目录重名")
        if mode in ("run", "resume"):
            cmd.add_argument("--jobs", type=int, default=1, choices=range(1, 16), metavar="1..15")
            cmd.add_argument("--yes", action="store_true", help="确认发送真实批量请求")
    return parser.parse_args(argv)


def result_dir(name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}", name) or name.endswith("."):
        raise ValueError("批次名请使用不超过 100 位的字母、数字、短横线、下划线或点号。")
    path = RESULTS / name
    if path.is_symlink():
        raise ValueError("批次目录不能是符号链接。")
    return path


def selection(args, cases, digest):
    smoke = args.mode == "smoke"
    count = 1 if smoke else (len(cases) if args.cases is None else args.cases)
    if not 1 <= count <= len(cases):
        raise ValueError(f"--cases 应在 1 到 {len(cases)} 之间。")
    guard = "none" if smoke else args.guard
    memory = "flat_chunk" if smoke else args.memory
    return {
        "version": SCHEMA,
        "mode": "smoke" if smoke else "run",
        "dataset": args.dataset,
        "dataset_sha256": digest,
        "cases": count,
        "guards": list(GUARDS) if guard == "all" else [guard],
        "memories": list(SUBSTRATES) if memory == "all" else [memory],
        "rows_per_job": 1 if smoke else count * 6,
    }


def print_plan(plan):
    groups = len(plan["guards"]) * len(plan["memories"])
    rows = plan["rows_per_job"] * groups
    cf = 0 if plan["mode"] == "smoke" else rows // 2
    print(f"{plan['dataset']} · {plan['cases']} 个案例 · {groups} 组 × {plan['rows_per_job']} 条主任务 = {rows}")
    print(f"额外反事实任务最多 {cf} 条（不含重试）。", flush=True)


def main(argv=None):
    args = parse_args(argv)
    if args.mode == "prepare":
        dataset.prepare(args.source)
        return 0
    if args.mode in ("status", "resume"):
        root = result_dir(args.batch)
        if not (root / "plan.json").is_file():
            raise ValueError("找不到批次计划，请检查批次名。")
        plan = read(root / "plan.json")
        if (plan.get("version") != SCHEMA or plan["mode"] not in ("run", "smoke")
                or plan["dataset"] not in ("sample", "full")
                or plan["backend"] not in ("openai", "heuristic")
                or not plan["guards"] or not plan["memories"]
                or len(set(plan["guards"])) != len(plan["guards"])
                or len(set(plan["memories"])) != len(plan["memories"])
                or not set(plan["guards"]) <= set(GUARDS) or not set(plan["memories"]) <= set(SUBSTRATES)):
            raise ValueError("该批次的计划无效或版本不匹配。")
        if args.mode == "status":
            report(plan, root)
            return 0
        cases, digest = dataset.load(plan["dataset"])
        if digest != plan["dataset_sha256"]:
            raise ValueError("数据集校验值发生变化，不能续跑。")
        offline = plan["backend"] == "heuristic"
    else:
        cases, digest = dataset.load(args.dataset)
        plan = selection(args, cases, digest)
        if args.mode == "plan":
            print_plan(plan)
            return 0
        offline = args.offline
        plan["backend"] = "heuristic" if offline else "openai"
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        name = args.name or f"{args.mode}-{stamp}-{uuid.uuid4().hex[:6]}"
        root = result_dir(name)

    print_plan(plan)
    if not offline and args.mode != "smoke" and not args.yes:
        raise ValueError("真实批量调用可能产生费用，确认后请在命令末尾加 --yes。尚未发送请求。")
    cfg = Settings("", "offline-heuristic", "") if offline else read_config(args.config)
    if offline:
        print("离线自检，不请求 API，分数不能作为模型评测结果。", flush=True)
    else:
        print(f"模型 {cfg.model} · 并发上限 {getattr(args, 'jobs', 1)}", flush=True)
        if cfg.base_url.startswith("http://"):
            print("提示：HTTP 没有传输加密，建议仅在可信本地环境使用。", flush=True)
    if args.mode == "resume":
        if plan["settings"] != cfg.public():
            raise ValueError("请求参数与已有计划不一致。请还原配置，或使用新的批次名重新运行。")
    else:
        plan["settings"] = cfg.public()
        try:
            root.mkdir(mode=0o700, parents=True, exist_ok=False)
        except FileExistsError:
            raise ValueError("已存在同名批次。请更换 --name 或用 resume 续跑。") from None
    print(f"批次目录 {root}", flush=True)
    with writer_lock(root):
        if args.mode != "resume":
            save(root / "plan.json", plan)
        return execute(plan, cfg, cases[:plan["cases"]], root, getattr(args, "jobs", 1))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        sys.exit(2)
    except KeyboardInterrupt:
        sys.exit(130)
