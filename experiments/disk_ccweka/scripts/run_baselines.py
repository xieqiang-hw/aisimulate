#!/usr/bin/env python3
"""Run and refresh the CC WEKA MiniMax scene-1 baseline matrix."""

import argparse
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import re
import select
import subprocess
import sys
from zoneinfo import ZoneInfo

import yaml

BASE = Path(__file__).resolve().parents[1]
SWE = BASE.parent / "disk_swe"
RUNNER = BASE.parent / "disk/scripts/run_experiment.py"
TEMPLATE_CONFIG = SWE / "configs/swe_minimax_h100_64gb_ep8_p256gb_read2_overlay_32x.yaml"
BUNDLE_ROOT = Path.home() / "project/data/cc-traces-weka-062126/derived/mooncake-v1"
RESULTS_ROOT = Path("/mnt/d/aisim-results")
DEFAULT_QPS = 0.05
CAPACITIES = (64, 128, 256, 384, 512, 1024, 2048)
READ_BANDWIDTHS = (1, 2, 4, 8, 16)
KV_BLOCK_BYTES = 31_744 * 64 * 8
MEMORY_BUDGET_GB = 18

sys.path.insert(0, str(SWE / "scripts"))
from refresh_model_reports import COLUMNS, LABELS, METRICS, atomic, config_info, finish_row
from refresh_h200_ep8_report import finished_cells
from throughput_capacity_data import report_header


def setup(bundle, manifest, qps_label):
    from aisimulate.config.cli import CorePredictionConfig

    cases = []
    for dram in CAPACITIES:
        for read in READ_BANDWIDTHS:
            name = f"weka_minimax_p{dram}gb_read{read}_qps{qps_label}"
            config = yaml.safe_load(TEMPLATE_CONFIG.read_text())
            config["traffic"]["source"].update(paths=[str(bundle / "requests.jsonl")], block_size=64)
            config["traffic"]["load"]["speedup"] = 1.0
            engine = config["engine"]
            engine["context_length"] = manifest["context_limit"]
            engine["systems_paths"] = [str(SWE / "configs/systems_h100_64gb"), "default"]
            cache = engine["workers"]["prefill"]["kv_cache"]
            assert cache["host_offload"]["num_host_blocks"] == 256 * 10**9 // KV_BLOCK_BYTES
            cache["host_offload"]["num_host_blocks"] = dram * 10**9 // KV_BLOCK_BYTES
            cache["g3_offload"]["read_bandwidth_gbps"] = read
            config["execution"]["resources"].update(
                memory_limit_gb=MEMORY_BUDGET_GB, initialization_timeout_seconds=3600.0)
            path = BASE / f"configs/quarter-sessions-qps{qps_label}-tail6h" / (name + ".yaml")
            atomic(path, yaml.safe_dump(config, sort_keys=False))
            CorePredictionConfig.from_yaml(str(path))
            cases.append(dict(name=name, status="pending", config=str(path), dram_gb=dram, read_gbps=read))
    return dict(bundle=str(bundle), request_count=manifest["request_count"],
                session_count=manifest["session_count"], schedule=manifest["schedule"],
                trace_sha256=manifest["files"]["requests.jsonl"]["sha256"], cases=cases)


def publish(root, plan):
    atomic(root / "sweep.json", json.dumps(plan, ensure_ascii=False, indent=2) + "\n")
    now = datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")
    schedule = plan["schedule"]
    qps = schedule.get("target_qps")
    multi_qps = qps is None
    report_name = "minimax_experiments"
    if multi_qps:
        report_name = plan["report_name"]
    elif qps != DEFAULT_QPS:
        report_name += f"_qps{qps:g}".replace(".", "p")
    info = config_info("minimax")
    info.update(name="MiniMax-M2.5 · CC WEKA", requests=plan["request_count"],
                source=f"CC WEKA 062126 四分之一会话，截尾后 {plan['session_count']} 个根会话，含子 Agent；会话错峰启动，保留会话内间隔",
                context="输入与原始输出合计 < 700,000 token；引擎上限 700,000",
                note="保留原始输出长度和 64-token 前缀哈希。700,000 token 用于 AISim 压力测试，超出 MiniMax-M2.5 原生上下文。")
    if multi_qps:
        info.update(name="MiniMax-M2.5 · CC WEKA · B200",
                    hardware="B200 SXM，单卡 HBM 上限 64 GB，算子与互联采用 B200 配置",
                    requests="各档见结果表")
    workload = ("四档 QPS 均使用四分之一会话与 tail6h。各档回放规模见结果表。"
                if multi_qps else
                workload)
    rows = []
    for case in plan["cases"]:
        cells = case.get("cells") or [LABELS[case["status"]]]
        rows.append(finish_row(dict(model="minimax", factor=case.get("target_qps", qps), speedup=1.0, budget=16384,
                                    dram_gb=case["dram_gb"], read_gbps=case["read_gbps"],
                                    source=case.get("run", case["config"]), cells=list(cells))))
    payload = dict(model="minimax", info=info, generated=now, columns=COLUMNS,
                   metrics=[dict(key=k,label=l,unit=u) for k,l,u in METRICS], rows=rows)
    template = (SWE / "scripts/model_report_dashboard.html").read_text()
    template, count = re.subn(r'<label id="outputControl".*?</label>',
                              '<input type="hidden" id="outputMode" value="original">', template, count=1)
    assert count == 1
    template = template.replace("$('outputControl').hidden=DATA.model!=='minimax';", "")
    template = template.replace("SWE-chat · 场景 1", "CC WEKA · 场景 1")
    template = template.replace("标称叠加倍率", "回放 QPS").replace("标称倍率", "回放 QPS")
    template = template.replace("× 叠加", " QPS").replace("v+'×'", "v+' QPS'").replace("r.factor+'×'", "r.factor+' QPS'")
    template = template.replace("'overlay_factor'", "'arrival_qps'")
    template = template.replace("会话叠加保留会话内间隔。speedup 小于 1 时，请求间隔按 1 ÷ speedup 放大。",
        workload)
    template = template.replace("回放沿用 GLM tokenizer 的长度与前缀关系，算子耗时按 MiniMax 模型估算。",
                                "沿用 WEKA 的长度和 64-token 前缀块，按 MiniMax 算子耗时仿真。")
    atomic(BASE / f"{report_name}.html", template.replace(
        "__DATA__", json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\\\/")))

    counts = Counter(row["status"] for row in rows)
    dimensions = ("目标 QPS", "计划请求数") if multi_qps else ()
    text = [
        "# " + info["name"] + " 场景 1 基线" if multi_qps else "# CC WEKA · MiniMax-M2.5 场景 1 基线", "",
        f"更新时间 {now}。共 {len(rows)} 组。"+ "，".join(f"{k} {n} 组" for k,n in counts.items())+"。", "",
        "## 配置与数据", "",
        "| 项目 | 配置 |", "|---|---|",
    ]
    for key,title in (("model","模型"),("hardware","GPU"),("precision","精度"),("deployment","部署"),
                      ("parallelism","并行"),("cache","缓存"),("hbm","HBM KV"),("ssd","SSD"),
                      ("transfer","传输"),("token_budget","单轮预算"),("scheduler","序列上限"),
                      ("context","上下文"),("source","数据集"),("sla","联合 SLA")):
        text.append(f"| {title} | {info[key]} |")
    parallel_budget = plan.get("outside_in_memory_gb")
    execution = (f"双路并行，按 DRAM、SSD 读带宽从两端向中间取组，每组进程树内存预算 {parallel_budget:g} GB。"
                 if parallel_budget is not None else f"串行进程树内存预算 {MEMORY_BUDGET_GB} GB。")
    if multi_qps:
        execution = f"两组并行，每组进程树内存预算 {parallel_budget:g} GB。"
    description = workload if multi_qps else (f"每组回放 {plan['request_count']:,} 条请求，目标 {qps:g} QPS，"
                  f"全程平均 {schedule['full_span_qps']:.6f} QPS。最后一个会话启动后保留 6 小时。")
    text += ["", description + "speedup=1，保留原始输出长度。"
                  + execution, "",
             info["note"], "",
             "## 实验结果", "",
             "| " + " | ".join((*dimensions, "P 侧 DRAM", "SSD 读带宽（GB/s/TP）", *COLUMNS)) + " |",
             "| " + " | ".join(["---"] * (len(COLUMNS) + 2 + len(dimensions))) + " |"]
    for row, case in zip(rows, plan["cases"]):
        detail = (f"{row['factor']:g}", f"{case['request_count']:,}") if multi_qps else ()
        text.append("| " + " | ".join((*detail, f"{row['dram_gb']} GB", str(row["read_gbps"]), *row["cells"])) + " |")
    text += ["", "联合 SLA 达标率以全部回放请求为分母。扣排队后 TTFT 只扣 P 首次准入前的调度等待。", ""]
    atomic(BASE / f"{report_name}.md", "\n".join(text))


def collect_case(folder, count, bundle):
    run = max((folder / "runs").glob("*/run.json"))
    meta = json.loads(run.read_text())
    if meta["status"] != "completed" or meta["selected_requests"] != count or meta["bundle"] != bundle:
        raise ValueError(f"Expected a completed run for this bundle: {run}")
    cells = finished_cells(run.parent.parent, run_path=run)
    metrics = report_header(run.parent / "prediction")
    cells[2] = f'{metrics["goodput_completed_requests"] * 100 / count:.3f}%'
    return dict(status="completed", cells=cells, run=str(run))


def run_case(root, case, count, bundle, memory_budget=None):
    folder = root / case["name"]
    folder.mkdir(exist_ok=True)
    config_path = case["config"]
    if memory_budget is not None:
        config = yaml.safe_load(Path(config_path).read_text())
        config["execution"]["resources"]["memory_limit_gb"] = memory_budget
        config_path = folder / "parallel.yaml"
        atomic(config_path, yaml.safe_dump(config, sort_keys=False))
    with (folder / "runner.log").open("a") as log:
        subprocess.run([sys.executable, "-u", str(RUNNER), "--config", str(config_path),
                        "--bundle", bundle, "--output-root", str(folder / "runs"),
                        "--speedup", "1", "--max-requests", "0",
                        "--progress-interval-seconds", "30"], stdout=log, stderr=subprocess.STDOUT, check=True)
    return collect_case(folder, count, bundle)


def adopt_case(root, case, count, bundle, pid):
    try:
        fd = os.pidfd_open(pid)
    except ProcessLookupError:
        fd = None
    if fd is not None:
        try:
            try:
                argv = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
            except FileNotFoundError:
                argv = []
            if argv and os.fsencode(case["config"]) not in argv:
                raise ValueError(f"PID {pid} is not the expected runner for {case['name']}")
            poll = select.poll()
            poll.register(fd, select.POLLIN)
            poll.poll()
        finally:
            os.close(fd)
    return collect_case(root / case["name"], count, bundle)


def record_result(root, plan, case, result):
    try:
        case.update(result())
    except Exception as error:
        case.update(status="failed", error=str(error))
        print(f"{case['name']} failed: {error}", flush=True)
    publish(root, plan)
    print(f"{case['name']}: {case['status']}", flush=True)


def run_parallel_pair(root, plan, args):
    original, = (c for c in plan["cases"] if c["status"] == "running")
    extra, = (c for c in plan["cases"] if [c["dram_gb"], c["read_gbps"]] == args.prioritize)
    if extra["status"] != "pending":
        raise ValueError("Prioritized case is already active or completed")
    extra.update(status="running")
    publish(root, plan)
    print(f"Continuing {original['name']} (existing runner PID {args.adopt_runner})", flush=True)
    print(f"Running {extra['name']} in parallel ({args.parallel_memory_gb:g} GB budget)", flush=True)
    count = plan["request_count"]
    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks = {
            pool.submit(adopt_case, root, original, count, plan["bundle"], args.adopt_runner): original,
            pool.submit(run_case, root, extra, count, plan["bundle"], args.parallel_memory_gb): extra,
        }
        for task in as_completed(tasks):
            record_result(root, plan, tasks[task], task.result)


def run_outside_in(root, plan, budget):
    pending = deque(sorted(
        (case for case in plan["cases"] if case["status"] != "completed"),
        key=lambda case: (case["dram_gb"], case["read_gbps"]),
    ))
    plan["outside_in_memory_gb"] = budget
    publish(root, plan)
    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks = {}

        def launch(high):
            case = pending.pop() if high else pending.popleft()
            case.update(status="running")
            case.pop("error", None)
            publish(root, plan)
            label = "high" if high else "low"
            print(f"[{label}] Running {case['name']} ({budget:g} GB budget)", flush=True)
            future = pool.submit(run_case, root, case, plan["request_count"], plan["bundle"], budget)
            tasks[future] = (case, high)

        for high in (True, False):
            if pending:
                launch(high)
        while tasks:
            done, _ = wait(tasks, return_when=FIRST_COMPLETED)
            available = []
            for task in done:
                case, high = tasks.pop(task)
                record_result(root, plan, case, task.result)
                available.append(high)
            for high in sorted(available, reverse=True):
                if pending:
                    launch(high)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qps", type=float, choices=(0.05, 0.1, 0.15), default=DEFAULT_QPS)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--prioritize", type=int, nargs=2, metavar=("DRAM_GB", "READ_GBPS"))
    parser.add_argument("--adopt-runner", type=int)
    parser.add_argument("--parallel-memory-gb", type=float, default=12)
    parser.add_argument("--outside-in", action="store_true", help="Run two cases from opposite ends of the configuration matrix")
    args = parser.parse_args()
    if args.outside_in and args.prioritize:
        parser.error("--outside-in and --prioritize cannot be combined")
    if not 0 < args.parallel_memory_gb < float("inf"):
        parser.error("--parallel-memory-gb must be finite and positive")
    if (args.prioritize is None) != (args.adopt_runner is None):
        parser.error("--prioritize and --adopt-runner must be supplied together")
    qps_label = f"{args.qps:g}".replace(".", "p")
    bundle = BUNDLE_ROOT / f"cc-traces-weka-062126-lt700000-quarter-sessions-qps{args.qps:g}-tail6h"
    default_root = RESULTS_ROOT / f"ccweka-minimax-h100-baseline-quarter-sessions-qps{qps_label}-tail6h"
    root = (args.output_root or default_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((bundle / "manifest.json").read_text())
    assert manifest["trace_block_size"] == 64 and manifest["context_limit"] == 700000
    assert manifest["schedule"]["target_qps"] == args.qps
    with (root / ".sweep.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        file = root / "sweep.json"
        plan = json.loads(file.read_text()) if file.exists() else setup(bundle, manifest, qps_label)
        if plan["bundle"] != str(bundle) or plan.get("trace_sha256") != manifest["files"]["requests.jsonl"]["sha256"]:
            parser.error("existing sweep is for a different trace; choose a new output root")
        publish(root, plan)
        if args.plan_only:
            print(f"Validated {len(plan['cases'])} configurations", flush=True)
            return
        if args.outside_in:
            run_outside_in(root, plan, args.parallel_memory_gb)
            return
        plan.pop("outside_in_memory_gb", None)
        if args.prioritize:
            run_parallel_pair(root, plan, args)
        for index, case in enumerate(plan["cases"], 1):
            if case["status"] == "completed":
                continue
            case.update(status="running")
            case.pop("error", None)
            publish(root, plan)
            print(f"[{index}/{len(plan['cases'])}] Running {case['name']}", flush=True)
            record_result(root, plan, case, lambda: run_case(root, case, plan["request_count"], plan["bundle"]))


if __name__ == "__main__":
    main()
