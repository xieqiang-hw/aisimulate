#!/usr/bin/env python3
"""Refresh chat experiment MD/HTML from full baseline runs; never run simulations."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import fcntl
import hashlib
import json
import math
from pathlib import Path
import re
from zoneinfo import ZoneInfo

import yaml

from prepare_chat import DATASETS, sha256
from build_chat_dashboard import render as render_dashboard

BASE = Path(__file__).resolve().parents[1]
ROOT = Path.home() / "project/results/chat-glm52-h200-baseline"
SWEEP_ROOT = Path.home() / "project/results/chat-glm52-h200-sweep"
MINIMAX_ROOT = Path.home() / "project/results/chat-minimax-h100-64gb-sweep"
MINIMAX_WARMUP_ROOT = MINIMAX_ROOT.with_name("chat-minimax-h100-64gb-warmup-sweep")
WARMUP_FRACTIONS = (0.1, 0.3)
MODEL_IDS = {"glm52": "zai-org/GLM-5.2-FP8", "minimax": "MiniMaxAI/MiniMax-M2.5"}
LABELS = {"completed": "已完成", "pending": "待启动", "running": "运行中",
          "failed": "失败", "interrupted": "已中断", "skipped_completed": "复用已完成",
          "invalid": "结果校验失败"}
FIELDS = {
    "hbm": "first_admission_g1_reused_input_tokens",
    "dram": "first_admission_g2_direct_reused_input_tokens",
    "ssd": "first_admission_g3_reused_input_tokens",
}
METRICS = [
    ("sla", "联合 SLA 达标率", "%"), ("p99_ttft", "P99 TTFT", "秒"),
    ("mean_ttft", "平均 TTFT", "秒"), ("tpot", "平均 TPOT", "ms"),
    ("adjusted_mean", "扣排队后平均 TTFT", "秒"), ("adjusted_p99", "扣排队后 P99 TTFT", "秒"),
    ("hbm", "HBM 复用率", "%"), ("dram", "DRAM 直接复用率", "%"),
    ("ssd", "SSD 恢复复用率", "%"), ("reuse", "总前缀复用率", "%"),
    ("ssd_read", "SSD 累计读", "TB"), ("wall_seconds", "实际耗时", "秒"),
    ("memory", "内存峰值", "GB"), ("rps", "完成请求吞吐", "请求/秒"),
]
COLUMNS = [("dataset", "数据集"), ("status", "状态"), ("completed", "完成请求"),
           *[(key, f"{label}（{unit}）") for key, label, unit in METRICS[:13]]]


def atomic(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def summary_prefix(path):
    """The engine emits a summary followed by a potentially huge per_request list."""
    text = ""
    with path.open(encoding="utf-8") as stream:
        while chunk := stream.read(65536):
            text += chunk
            match = re.search(r'"per_request"\s*:', text)
            if match:
                return json.loads(text[:match.start()].rstrip().rstrip(",") + "}")
            if len(text) > 4_000_000:
                raise ValueError("prediction summary prefix exceeds 4 MB")
    return json.loads(text)


def percentile99(values):
    ordered = sorted(values)
    return ordered[math.floor((len(ordered) - 1) * 0.99 + 0.5)] if ordered else None


def request_metrics(path, expected):
    totals, coverage = Counter(), Counter()
    adjusted = []
    count = 0
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("terminal_status", "completed") != "completed":
                raise ValueError("per-request output contains non-completed requests")
            length = row["input_length"]
            if type(length) is not int or length <= 0:
                raise ValueError("invalid per-request input_length")
            totals["input"] += length
            for key, field in FIELDS.items():
                if field in row:
                    value = row[field]
                    if type(value) is not int or not 0 <= value <= length:
                        raise ValueError(f"invalid {field}")
                    totals[key] += value
                    coverage[key] += 1
            value = row.get("prefill_wait", {}).get("ttft_excluding_prefill_scheduling_ms")
            if value is not None:
                if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                    raise ValueError("invalid adjusted TTFT")
                adjusted.append(value)
            count += 1
    if count != expected:
        raise ValueError(f"request detail count {count} != completed count {expected}")
    result = {key: 100 * totals[key] / totals["input"] if coverage[key] == count else None for key in FIELDS}
    result["reuse"] = sum(result[key] for key in FIELDS) if all(result[key] is not None for key in FIELDS) else None
    if result["reuse"] is not None and result["reuse"] > 100 + 1e-9:
        raise ValueError("first-admission reuse layers exceed input tokens")
    result.update(input_tokens=totals["input"], adjusted_coverage=len(adjusted),
                  adjusted_mean=math.fsum(adjusted) / count / 1000 if len(adjusted) == count else None,
                  adjusted_p99=percentile99(adjusted) / 1000 if len(adjusted) == count else None)
    return result


def completed_metrics(run_path, expected, cache_dir):
    run = read_json(run_path)
    if run.get("dry_run") or run.get("status") != "completed" or run.get("returncode") != 0:
        raise ValueError("not a successful real replay")
    if run.get("max_requests") != 0 or run.get("selected_requests") != expected:
        raise ValueError("not a full dataset replay")
    prediction = run_path.parent / "prediction"
    summary_path = prediction / "prediction.json"
    details = prediction / "requests.jsonl"
    resource_path = prediction / "resource-runtime.json"
    paths = [run_path, summary_path, details, resource_path, Path(__file__)]
    signature = [[str(path), path.stat().st_size, path.stat().st_mtime_ns]
                 for path in paths if path != details or details.is_file()]
    key = hashlib.sha256(str(run_path).encode()).hexdigest()[:24]
    cache_path = cache_dir / f"{key}.json"
    cache = read_json(cache_path) if cache_path.exists() else {}
    if details.is_file() and cache.get("signature") == signature:
        return cache["metrics"]
    summary = summary_prefix(summary_path)
    count = summary["completed_requests"]
    if count != expected or count <= 0:
        raise ValueError(f"completed {count} != full dataset size {expected}")
    resource = read_json(resource_path)
    if resource.get("status") != "completed" or resource.get("exit_code") != 0:
        raise ValueError("resource monitor did not report successful termination")
    peak = resource.get("peak_observed_rss_bytes")
    memory_budget = resource.get("budget", {}).get("memory_limit_bytes")
    read_bytes = summary.get("g3_offload", {}).get("read", {}).get("completed_bytes")
    duration_ms = summary.get("duration_ms")
    aggregates = dict(
        completed=count, sla=100 * summary["goodput_completed_requests"] / count,
        p99_ttft=summary["p99_ttft_ms"] / 1000,
        mean_ttft=summary["mean_ttft_ms"] / 1000, tpot=summary["mean_tpot_ms"],
        ssd_read=None if read_bytes is None else read_bytes / 1e12,
        wall_seconds=run.get("wall_seconds"), memory=None if peak is None else peak / 1e9,
        memory_budget_gb=None if memory_budget is None else memory_budget / 1e9,
        memory_budget_mode=resource.get("requested_resources", {}).get("memory_limit_gb"),
        rps=summary.get("request_throughput_rps"),
        simulation_seconds=None if duration_ms is None else duration_ms / 1000,
    )
    if not details.is_file():
        # Detail files can be pruned after aggregation. Bind their cached
        # metrics to the same run and resource record, plus the retained summary.
        saved = {entry[0]: entry for entry in cache.get("signature", [])}
        current = {entry[0]: entry for entry in signature}
        metrics = cache.get("metrics", {})
        reuse_ratio = summary.get("first_admission_prefix_cache_reused_ratio")
        summary_checks = {key: aggregates[key] for key in
                          ("completed", "sla", "p99_ttft", "mean_ttft", "tpot", "ssd_read")}
        if reuse_ratio is not None and metrics.get("reuse") is not None:
            summary_checks["reuse"] = 100 * reuse_ratio

        def agrees(key, value):
            cached = metrics.get(key)
            if isinstance(cached, (int, float)) and isinstance(value, (int, float)):
                return math.isclose(cached, value, rel_tol=1e-9, abs_tol=1e-9)
            return cached == value

        if (all(saved.get(str(path)) == current[str(path)] for path in (run_path, resource_path))
                and str(summary_path) in saved and str(details) in saved
                and all(agrees(key, value) for key, value in summary_checks.items())):
            return {**metrics, **aggregates}
        return {**aggregates, "reuse": None if reuse_ratio is None else 100 * reuse_ratio}

    result = request_metrics(details, count)
    result.update(aggregates)
    atomic(cache_path, json.dumps({"signature": signature, "metrics": result}, indent=2) + "\n")
    return result


def warmup_metrics(run_path, expected, span_seconds, cache_dir, fractions=WARMUP_FRACTIONS):
    """Summarize measured suffixes of one continuous original-timing replay."""
    run = read_json(run_path)
    if (run.get("dry_run") or run.get("status") != "completed" or run.get("returncode") != 0
            or run.get("speedup") != 1 or run.get("max_requests") != 0
            or run.get("selected_requests") != expected):
        raise ValueError("expected a successful full 1x replay for warmup")
    prediction = run_path.parent / "prediction"
    summary = prediction / "prediction.json"
    details = prediction / "requests.jsonl"
    resource = prediction / "resource-runtime.json"
    paths = [run_path, summary, resource, Path(__file__)]
    signature = [[str(path), path.stat().st_size, path.stat().st_mtime_ns] for path in paths]
    detail_stat = details.stat() if details.is_file() else None
    detail_signature = [detail_stat.st_size, detail_stat.st_mtime_ns] if detail_stat else None
    key = hashlib.sha256(str(run_path).encode()).hexdigest()[:24]
    cache_path = cache_dir / f"{key}-warmup.json"
    if cache_path.is_file():
        cache = read_json(cache_path)
        if (cache["signature"] == signature and cache["span_seconds"] == span_seconds
                and tuple(cache.get("fractions", WARMUP_FRACTIONS)) == fractions
                and (detail_signature is None or cache["details"] == detail_signature)):
            return cache["windows"]

    resource_data = read_json(resource)
    if resource_data.get("status") != "completed" or resource_data.get("exit_code") != 0:
        raise ValueError("resource monitor did not report successful termination")
    if summary_prefix(summary)["completed_requests"] != expected or not details.is_file():
        raise ValueError("full replay with per-request details is required for warmup statistics")
    thresholds = [round(span_seconds * 1000 * fraction, 6) for fraction in fractions]
    windows = [(Counter(), [], [], []) for _ in thresholds]
    count = 0
    with details.open(encoding="utf-8") as stream:
        for count, line in enumerate(stream, 1):
            row = json.loads(line)
            if row["terminal_status"] != "completed":
                raise ValueError("warmup replay contains a non-completed request")
            arrival_ms = row["arrival_time_ms"]
            input_length = row["input_length"]
            ttft = row["ttft_ms"]
            adjusted = row.get("prefill_wait", {}).get("ttft_excluding_prefill_scheduling_ms")
            gaps = row["output_length"] - 1
            tpot = max(0, row["last_token_ms"] - row["first_token_ms"]) / gaps if gaps > 0 else None
            sla = ttft <= 1000 and (tpot is None or tpot <= 30)
            layers = {key: row[field] for key, field in FIELDS.items()}
            if input_length <= 0 or any(v < 0 for v in layers.values()) or sum(layers.values()) > input_length:
                raise ValueError("invalid first-admission reuse totals")
            for threshold, (counts, ttfts, adjusted_ttfts, tpots) in zip(thresholds, windows):
                if arrival_ms < threshold:
                    break
                counts.update(layers)
                counts["tokens"] += input_length
                counts["sla"] += sla
                ttfts.append(ttft)
                if adjusted is not None:
                    adjusted_ttfts.append(adjusted)
                if tpot is not None:
                    tpots.append(tpot)
    if count != expected or any(not window[1] for window in windows):
        raise ValueError("incorrect replay count or empty measurement window")

    results = []
    for counts, ttfts, adjusted, tpots in windows:
        measured = len(ttfts)
        reuse = {key: 100 * counts[key] / counts["tokens"] for key in FIELDS}
        results.append(dict(reuse, reuse=sum(reuse.values()), completed=measured,
                            input_tokens=counts["tokens"], sla=100 * counts["sla"] / measured,
                            p99_ttft=percentile99(ttfts) / 1000, mean_ttft=math.fsum(ttfts) / measured / 1000,
                            tpot=math.fsum(tpots) / len(tpots) if tpots else None,
                            adjusted_mean=math.fsum(adjusted) / measured / 1000 if len(adjusted) == measured else None,
                            adjusted_p99=percentile99(adjusted) / 1000 if len(adjusted) == measured else None))
    atomic(cache_path, json.dumps({"signature": signature, "details": detail_signature,
                                   "span_seconds": span_seconds, "fractions": fractions, "windows": results}) + "\n")
    return results


def child_path(case, sweep_path):
    if case.get("status") == "skipped_completed":
        return Path(case["prior_run_json"])
    if case.get("run_json"):
        return Path(case["run_json"])
    candidates = sorted((sweep_path.parent / "cases" / case["name"]).glob("*/run.json"))
    return candidates[-1] if candidates else None


def collect(paths, cache_dir, model=None, *, warmup_fractions=(), include_full=True):
    chosen, warnings, sources = {}, [], []
    for sweep_path in sorted(paths):
        try:
            plan = read_json(sweep_path)
            if plan.get("schema") != "chat-baseline-v1" or plan.get("dry_run") or plan.get("max_requests") != 0:
                continue
            sources.append(str(sweep_path))
            for case in plan["cases"]:
                if case["dataset"] not in DATASETS:
                    continue
                config_path = Path(case["config_path"])
                config = yaml.safe_load(config_path.read_text()) if config_path.exists() else {}
                if model is not None and config.get("engine", {}).get("model") != MODEL_IDS[model]:
                    continue
                budget = config.get("engine", {}).get("workers", {}).get("prefill", {}).get("scheduler", {}).get("max_batched_tokens")
                key = (case["dataset"], case["p_dram_gb"], case["read_gbps_per_tp"], plan["speedup"],
                       plan.get("overlay_factor", 1), budget, config.get("engine", {}).get("context_length"))
                stamp = plan.get("created_utc", sweep_path.parent.name)
                if key not in chosen or stamp >= chosen[key][1].get("created_utc", chosen[key][0].parent.name):
                    chosen[key] = (sweep_path, plan, case)
        except (OSError, ValueError, KeyError) as error:
            warnings.append(f"{sweep_path}: {error}")
    rows = []
    for sweep_path, plan, case in chosen.values():
        row = {"dataset": case["dataset"], "status_code": case["status"],
               "status": LABELS.get(case["status"], case["status"]),
               "expected": case["request_count"], "sessions": case.get("session_count"),
               "span_seconds": case.get("span_seconds"), "p_dram_gb": case["p_dram_gb"],
               "read_gbps": case["read_gbps_per_tp"], "speedup": plan["speedup"],
               "factor": plan.get("overlay_factor", 1), "context_limit": None,
               "sweep": str(sweep_path), "bundle": case["bundle"], "error": case.get("error"),
               "run_json": None, "values": {}, "config_path": case.get("config_path")}
        window_values = None
        try:
            manifest_path = Path(case["bundle"]) / "manifest.json"
            manifest = read_json(manifest_path)
            if sha256(manifest_path) != case["manifest_sha256"]:
                raise ValueError("source manifest changed since the run")
            overlay = manifest.get("overlay", {})
            if overlay.get("factor", 1) != row["factor"]:
                raise ValueError("overlay factor differs from sweep plan")
            row.update(arrival_kind=manifest["arrival_kind"], source_block_size=manifest["source_block_size"],
                       effective_density=overlay.get("effective_density_multiplier", 1),
                       source_requests=manifest["diagnostics"]["source_requests"],
                       filtered_requests=manifest["diagnostics"]["source_requests"] - manifest["request_count"])
            config = yaml.safe_load(Path(case["config_path"]).read_text())
            row["context_limit"] = config["engine"]["context_length"]
            if manifest["context_limit"] > row["context_limit"]:
                raise ValueError("bundle context cap exceeds the engine context cap")
            row["budget"] = config["engine"]["workers"]["prefill"]["scheduler"]["max_batched_tokens"]
            run_path = child_path(case, sweep_path)
            if run_path and run_path.exists():
                run = read_json(run_path)
                row["run_json"] = str(run_path)
                if run.get("dry_run"):
                    raise ValueError("dry-run cannot supply full experiment results")
                if run.get("status") == "completed":
                    if include_full:
                        row["values"] = completed_metrics(run_path, case["request_count"], cache_dir)
                    if warmup_fractions:
                        window_values = warmup_metrics(run_path, case["request_count"], row["span_seconds"],
                                                       cache_dir, warmup_fractions)
                    row.update(status_code="completed", status="已完成")
                elif run.get("status") in LABELS:
                    row.update(status_code=run["status"], status=LABELS[run["status"]])
            elif case["status"] in ("completed", "skipped_completed"):
                raise ValueError("completed case has no run.json")
        except (OSError, ValueError, KeyError) as error:
            row.update(status_code="invalid", status=LABELS["invalid"], error=str(error))
            row["values"] = {}
        if include_full:
            rows.append({**row, "warmup_fraction": 0})
        for index, fraction in enumerate(warmup_fractions):
            values = window_values[index] if window_values is not None else {}
            rows.append({**row, "warmup_fraction": fraction, "values": values,
                         "warmup_seconds": row["span_seconds"] * fraction,
                         "measured_requests": values.get("completed")})
    rank = {name: index for index, name in enumerate(DATASETS)}
    rows.sort(key=lambda row: (rank[row["dataset"]], row["budget"] if "budget" in row else 0,
                               row["factor"], row["speedup"], row["p_dram_gb"], row["read_gbps"]))
    return rows, warnings, sources


def fmt(value, digits=2):
    if value is None:
        return "—"
    if isinstance(value, str):
        return value.replace("|", "\\|").replace("\n", " ")
    if type(value) is int:
        return f"{value:,}"
    return f"{value:,.{digits}f}"


def table(headers, rows):
    return "| " + " | ".join(headers) + " |\n| " + " | ".join(["---"] * len(headers)) + " |\n" + "".join(
        "| " + " | ".join(fmt(value) for value in row) + " |\n" for row in rows)


def result_cell(row, key):
    if key in ("dataset", "status"):
        return row[key]
    value = row["values"].get(key)
    if value is not None and key in ("sla", "hbm", "dram", "ssd", "reuse", "ssd_read", "memory"):
        return f"{value:,.3f}"
    return value


def markdown(data):
    model = data.get("model", "glm52")
    title = "MiniMax-M2.5 · Chat · DRAM 与 SSD 场景 1 实验" if model == "minimax" else "GLM-5.2 · Chat 数据集 baseline 实验"
    report_name = f"{model}_experiments"
    rows = data["rows"]
    counts = Counter(row["status"] for row in rows)
    text = f"# {title}\n\n更新时间：{data['generated']}。" + "，".join(f"{key} {value} 组" for key, value in counts.items()) + "。\n\n"
    text += "## 1. 配置与统计口径\n\n"
    text += table(["项目", "配置"], data["config_info"])
    text += "\n仅读取正式全量 baseline；排除 smoke、dry-run 和 max-requests 非零的回放。每个数据集、上下文上限、叠加倍率、DRAM、读带宽、speedup 组合采用最新一次正式尝试，不用旧成功值填补新的待运行或失败记录。\n\n"
    text += "扣排队 TTFT 只扣除 P 首次准入前调度等待，保留 KV 恢复、后续 chunk、交接与 D 等待；P99 沿用 SWE 的最近秩口径。分层复用为首次准入各层复用 token 总数 ÷ 输入 token 总数。GB/TB 为十进制，SSD 累计读包含重复恢复。内存峰值取 resource-runtime.json 的实测进程树 RSS，不是模拟的 DRAM 容量。缺失指标记为 —。\n\n"
    text += "## 2. 数据集与负载\n\n"
    text += table(["数据集", "上下文上限（token）", "标称叠加", "实际平均密度倍率", "会话数", "输入请求", "原始记录", "过滤请求", "跨度（秒）", "到达时间", "源块（token）"], [
        [row["dataset"], row["context_limit"], row["factor"], row.get("effective_density"), row["sessions"], row["expected"], row.get("source_requests"), row.get("filtered_requests"),
         row["span_seconds"], "窗口叠加" if row["factor"] != 1 else {"synthetic_poisson": "合成 Poisson"}.get(row.get("arrival_kind"), "真实观测"), row.get("source_block_size")]
        for row in {(row["dataset"], row["context_limit"], row["factor"]): row for row in rows if not row.get("warmup_fraction")}.values()])
    if model == "minimax":
        text += "\n各档均用 speedup=1。同一配置的预热窗口取自一次连续回放，按到达时间切分。1× 有 0.1、0.3 两档。汇总只覆盖切点后的请求，切点时在途的请求可继续运行。全程 SSD 读量、耗时、内存峰值和吞吐不填入预热窗口。Qwen Chat 以会话首条请求所在窗口为基准叠加，保留会话内间隔。跨窗口的长会话可以延长回放尾部。Mooncake Chat 按单条请求所在窗口叠加。各档保留请求数、源 token 长度与输入前缀，最多四组并行。\n"
    text += "\nQwen 包保留原文件的请求类型，以发布的 token 长度模拟；不同数据集的请求量、长度及持续时间不同，跨数据集图表是描述性比较。Mooncake 未提供显式会话 ID。所有包均无真实 output_token_ids，不能等同于 SWE 的 D 输出 token 级复用。\n\n"
    text += "## 3. 实验结果\n\n"
    grouped = {}
    for row in rows:
        key = (row["context_limit"] or 0, row.get("budget") or 0, row["factor"], row["speedup"], row.get("warmup_fraction", 0), row["p_dram_gb"], row["read_gbps"])
        grouped.setdefault(key, []).append(row)
    for (context, budget, factor, speed, warmup, dram, read), selected in sorted(grouped.items()):
        text += f"### 上限 {fmt(context)} token · 预算 {fmt(budget)} token · 叠加 {factor}× · speedup={speed:g} · 预热 {warmup:g} · DRAM {dram} GB · SSD 读 {read:g} GB/s/TP\n\n"
        text += table([label for _, label in COLUMNS], [
            [result_cell(row, key) for key, _ in COLUMNS] for row in selected]) + "\n"
    text += "## 4. 运行资源\n\n"
    text += table(["数据集", "上下文上限（token）", "内存预算模式", "实际预算（GB）", "RSS 峰值（GB）", "虚拟时长（秒）", "实际耗时（秒）"], [
        [row["dataset"], row["context_limit"], *[row["values"].get(key) for key in ("memory_budget_mode", "memory_budget_gb", "memory", "simulation_seconds", "wall_seconds")]] for row in rows if not row.get("warmup_fraction")])
    text += "\n## 5. 更新与来源\n\n"
    text += f"- [交互 HTML]({report_name}.html) · [机器可读快照](analysis/model_reports/{model}_rows.json)。\n"
    text += f"- 更新命令：`~/.venvs/aisim/bin/python /home/xieqiang/project/aisimulate/experiments/disk_chat/scripts/refresh_experiments.py --model {model}`。刷新只读取结果，不启动仿真。\n"
    for source in data["sources"]:
        text += f"- 正式 sweep：`{source}`。\n"
    for row in rows:
        text += f"- {row['dataset']}：`{row['run_json'] or row['sweep']}`。\n"
        if row.get("error"):
            text += f"  - 状态说明：{fmt(row['error'])}。\n"
    for warning in data["warnings"]:
        text += f"- 读取警告：{fmt(warning)}。\n"
    return text


def refresh(results_root=None, sweeps=None, output_dir=BASE, model="glm52"):
    state = output_dir / "analysis/model_reports"
    state.mkdir(parents=True, exist_ok=True)
    cache_dir = state / "metrics_cache"
    cache_dir.mkdir(exist_ok=True)
    with (state / "refresh.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        default_roots = [MINIMAX_ROOT] if model == "minimax" else [ROOT, SWEEP_ROOT]
        roots = [results_root] if results_root is not None else default_roots
        paths = sweeps or [path for root in roots for path in root.glob("*/sweep.json")]
        rows, warnings, sources = collect(paths, cache_dir, model)
        if model == "minimax" and results_root is None and sweeps is None:
            extra_rows, extra_warnings, extra_sources = collect(
                MINIMAX_WARMUP_ROOT.glob("*/sweep.json"), cache_dir, model,
                warmup_fractions=WARMUP_FRACTIONS, include_full=False)
            rows.extend(extra_rows)
            warnings.extend(extra_warnings)
            sources.extend(extra_sources)
        if not rows:
            raise ValueError("no formal full baseline cases found; smoke/dry-run are excluded")
        info = [
            ["模型 / GPU", "zai-org/GLM-5.2-FP8 / H200 SXM"],
            ["部署 / 并行", "1P1D，P/D 各 8 卡；Attention TP8/DP1，MoE TP1/EP8"],
            ["性能模型", "vLLM 0.24.0，op_level，fallback=deny"],
            ["HBM KV", "自动容量，memory_fraction=0.9，64-token 块，FP8 DSA"],
            ["缓存", "P：HBM + 本地 DRAM + worker_local SSD；D：仅 HBM"],
            ["本地 SSD", "约 56 TB；baseline 读写各 8 GB/s/TP"],
            ["传输", "H2D/D2H 各 25 GB/s/TP；P→D 50 GB/s/TP，destination_missing"],
            ["调度", "Chunked Prefill；baseline P/D 预算均 16,384 token；序列上限 32/256"],
            ["联合 SLA", "TTFT ≤ 1 秒且单请求平均 TPOT ≤ 30 ms"],
            ["负载", "128K 输入+输出上限；冷缓存，零预热；原始时间轴 1×，baseline speedup=1"],
            ["运行内存", "默认自动预算；实际预算和 RSS 单独列出"],
        ]
        if model == "minimax":
            info[0][1] = "MiniMaxAI/MiniMax-M2.5 / H100 SXM（每卡 HBM 64 GB）"
            info[3][1] = "自动容量，memory_fraction=0.9，64-token 块，BF16 KV"
            info[5][1] = "约 56 TB，读 1/2/4/8/16 GB/s/TP，写 8 GB/s/TP"
            info[7][1] = "Chunked Prefill，P/D 预算均 16,384 token，序列上限 32/256"
            info[9][1] = "原始时间轴 1× 或窗口叠加，speedup=1，冷缓存启动，128K 上限；1× 支持预热比例 0.1 / 0.3 的后缀统计"
            info.insert(3, ["精度", "FP8 block 计算，BF16 Attention / KV"])
        data = {"model": model, "generated": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
                "rows": rows, "warnings": warnings, "sources": sources,
                "config_info": info, "metrics": METRICS, "columns": COLUMNS}
        atomic(state / f"{model}_rows.json", json.dumps(data, ensure_ascii=False, indent=2) + "\n")
        atomic(output_dir / f"{model}_experiments.md", markdown(data))
        atomic(output_dir / f"{model}_experiments.html", render_dashboard(data))
    print(json.dumps({"rows": len(rows), "statuses": dict(Counter(row["status"] for row in rows)),
                      "markdown": str(output_dir / f"{model}_experiments.md"),
                      "html": str(output_dir / f"{model}_experiments.html")}, ensure_ascii=False))
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_IDS, default="glm52")
    parser.add_argument("--results-root", type=Path, help="override default baseline + sweep discovery")
    parser.add_argument("--sweep", type=Path, action="append", help="explicit formal sweep.json; repeatable")
    parser.add_argument("--output-dir", type=Path, default=BASE)
    args = parser.parse_args()
    try:
        refresh(args.results_root.expanduser().resolve() if args.results_root else None,
                [path.expanduser().resolve() for path in args.sweep] if args.sweep else None,
                args.output_dir.expanduser().resolve(), args.model)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"report: {error}\n")


if __name__ == "__main__":
    main()
