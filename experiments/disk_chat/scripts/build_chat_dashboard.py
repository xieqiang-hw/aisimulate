"""Adapt the repository's shared SWE report template for per-dataset chat scans.

The Chat template preserves the adapted SWE layout and includes dataset filters.
"""
from __future__ import annotations

import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
CHAT_TEMPLATE = Path(__file__).with_name("chat_experiments_dashboard.html")
COLUMNS = [
    ("status", "状态"), ("completed", "完成请求"), ("sla", "联合 SLA 达标率"),
    ("p99_ttft", "P99 TTFT（秒）"), ("mean_ttft", "平均 TTFT（秒）"), ("tpot", "TPOT（ms）"),
    ("hbm", "HBM 复用"), ("dram", "DRAM 直接复用"), ("ssd", "SSD 恢复复用"),
    ("reuse", "总复用率"), ("ssd_read", "SSD 累计读"), ("wall_seconds", "实际耗时"),
    ("adjusted_mean", "扣排队后平均 TTFT（秒）"), ("adjusted_p99", "扣排队后 P99 TTFT（秒）"),
    ("memory", "内存峰值（GB）"),
]


def cell(row, key):
    if key == "status":
        return row["status"]
    value = row["values"].get(key)
    if value is None:
        return "—"
    if key == "completed":
        return f"{value:,}"
    if key in ("sla", "hbm", "dram", "ssd", "reuse"):
        return f"{value:.3f}%"
    if key == "ssd_read":
        return f"{value:.3f} TB"
    if key == "wall_seconds":
        seconds = round(value)
        return f"{seconds // 60} 分 {seconds % 60} 秒"
    return f"{value:.{3 if key == 'memory' else 2}f}"


def payload(data):
    rows, datasets = [], {}
    for row in data["rows"]:
        rows.append({**row, "dram_gb": row["p_dram_gb"], "factor": row.get("factor", 1),
                     "source": row.get("run_json") or row["sweep"],
                     "cells": [cell(row, key) for key, _ in COLUMNS]})
        datasets.setdefault(row["dataset"], {
            "requests": row["expected"], "sessions": row.get("sessions"),
            "span_seconds": row.get("span_seconds"), "arrival_kind": row.get("arrival_kind"),
            "source_block_size": row.get("source_block_size"),
        })
    model = data.get("model", "glm52")
    result = {
        "model": model, "generated": data["generated"], "rows": rows,
        "datasets": datasets, "warnings": data["warnings"],
        "columns": [label for _, label in COLUMNS],
        "metrics": [{"key": key, "label": label, "unit": unit} for key, label, unit in data["metrics"]],
        "info": {
            "name": "GLM-5.2 · Chat", "model": "zai-org/GLM-5.2-FP8",
            "hardware": "H200 SXM；使用 H200 性能模型",
            "precision": "GLM-5.2-FP8；KV 使用框架解析的 FP8 DSA 布局",
            "deployment": "1P1D；P/D 各 8 卡，共 16 卡",
            "parallelism": "Attention TP8 / DP1；MoE TP1 / EP8",
            "hbm": "P/D 自动 KV 容量，memory_fraction=0.9；块大小 64 token",
            "cache": "P：HBM + 本地 DRAM + worker_local SSD；D：仅 HBM",
            "ssd": "约 56 TB；写 8 GB/s/TP 分片",
            "transfer": "H2D / D2H 各 25 GB/s/TP；P→D 50 GB/s/TP，destination_missing",
            "scheduler": "P/D 序列上限 32/256；开启 Chunked Prefill",
            "sla": "TTFT ≤ 1 秒，且单请求平均 TPOT ≤ 30 ms",
            "context": "128K 输入+输出上限；保留源 token 长度，无真实 output_token_ids",
            "source": "Qwen / Mooncake 各文件独立回放，数据集单独筛选",
            "requests": 0,
            "note": "只记录正式全量回放。不同数据集独立筛选；无真实输出 token ID，不能等同于 SWE 的 D 输出 token 级复用。运行内存默认自动，实测 RSS 与模拟 DRAM 容量分开。",
        },
    }

    if model == "minimax":
        result["info"].update(
            name="MiniMax-M2.5 · Chat",
            model="MiniMaxAI/MiniMax-M2.5",
            hardware="H100 SXM，每卡 HBM 64 GB",
            precision="FP8 block 计算，BF16 Attention / KV",
        )
    return result


def replace_once(page, before, after):
    if page.count(before) != 1:
        raise ValueError(f"shared SWE template anchor changed: {before[:90]!r}")
    return page.replace(before, after, 1)


def template():
    page = CHAT_TEMPLATE.read_text()
    if page.count("__REPORT_DATA__") != 1:
        raise ValueError("Chat HTML template must have exactly one data placeholder")
    return page


def render(data):
    encoded = json.dumps(payload(data), ensure_ascii=False).replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    return template().replace("__REPORT_DATA__", encoded)
