#!/usr/bin/env python3
"""Run the four CC-WEKA QPS cases on a 64 GB B200 profile."""

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from collections import deque
import fcntl
import json
from pathlib import Path

import yaml

from run_baselines import BASE, BUNDLE_ROOT, atomic, publish, record_result, run_case

ROOT = Path("/mnt/d/aisim-results/ccweka-minimax-b200-64gb-quarter-sessions")
QPS = (0.2, 0.05, 0.6, 0.1)
MEMORY_GB = 9


def main():
    from aisimulate.config.cli import CorePredictionConfig

    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / ".sweep.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan_path = ROOT / "sweep.json"
        previous = json.loads(plan_path.read_text()) if plan_path.exists() else {}
        cases = []
        template = BASE / "configs/quarter-sessions-qps0p05-tail6h/weka_minimax_p128gb_read2_qps0p05.yaml"
        for rate in QPS:
            bundle = BUNDLE_ROOT / f"cc-traces-weka-062126-lt700000-quarter-sessions-qps{rate:g}-tail6h"
            manifest = json.loads((bundle / "manifest.json").read_text())
            assert manifest["schedule"]["target_qps"] == rate
            assert manifest["session_count"] == 97
            name = "weka_b200_p128gb_read2_qps" + f"{rate:g}".replace(".", "p")
            path = ROOT / (name + ".yaml")
            config = yaml.safe_load(template.read_text())
            config["traffic"]["source"]["paths"] = [str(bundle / "requests.jsonl")]
            config["engine"].update(hardware="b200_sxm", systems_paths=[
                str(BASE / "configs/systems_b200_64gb"), "default"])
            config["execution"]["resources"]["memory_limit_gb"] = MEMORY_GB
            atomic(path, yaml.safe_dump(config, sort_keys=False))
            CorePredictionConfig.from_yaml(str(path))
            case = dict(name=name, config=str(path), status="pending", target_qps=rate,
                        request_count=manifest["request_count"], bundle=str(bundle),
                        trace_sha256=manifest["files"]["requests.jsonl"]["sha256"],
                        dram_gb=128, read_gbps=2)
            for old in previous.get("cases", []):
                if (old["name"] == name and old["status"] == "completed"
                        and old["trace_sha256"] == case["trace_sha256"]):
                    case.update(old)
            cases.append(case)
        plan = dict(report_name="minimax_experiments_b200_64gb", schedule={},
                    request_count="各档见结果表", session_count=97, cases=cases,
                    outside_in_memory_gb=MEMORY_GB)
        publish(ROOT, plan)
        pending = deque(case for case in cases if case["status"] != "completed")
        with ThreadPoolExecutor(max_workers=2) as pool:
            active = {}
            while pending or active:
                while pending and len(active) < 2:
                    case = pending.popleft()
                    case["status"] = "running"
                    publish(ROOT, plan)
                    print(f"Running {case['name']}", flush=True)
                    task = pool.submit(run_case, ROOT, case, case["request_count"],
                                       case["bundle"], MEMORY_GB)
                    active[task] = case
                done, _ = wait(active, return_when=FIRST_COMPLETED)
                for task in done:
                    record_result(ROOT, plan, active.pop(task), task.result)


if __name__ == "__main__":
    main()
