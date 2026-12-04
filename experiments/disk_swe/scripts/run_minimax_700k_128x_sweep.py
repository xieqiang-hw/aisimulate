"""Generate a SWE-chat 700k overlay and run the MiniMax DRAM and SSD sweep."""
import argparse
from collections import Counter
import fcntl
import json
from pathlib import Path
import re
import subprocess
import sys
import time

import yaml

from run_minimax_budget_supplement import BASE, REPO, RUNNER, compact, prune, save
from refresh_model_reports import refresh

DATA_ROOT = Path("/mnt/d/aisim-data/swe_chat/derived/verified_interleave_mooncake_v1")
SOURCE = Path.home() / "project/data/swe_chat/derived/verified_interleave_mooncake_v1/claude-code-main-minimax-m25-shape700k"
RESULTS_ROOT = Path("/mnt/d/aisim-results")
DRAMS = (64, 128, 256, 384, 512, 1000, 2048)
READS = (1, 2, 4, 8, 16)
EXPECTED = 709301
CONTEXT = 700000
MEMORY_GB = 20
LENGTHS = re.compile(rb'^\{"input_length":\s*(\d+),\s*"output_length":\s*(\d+),')


def configurations(output, bundle, factor, speedup):
    from aisimulate.config.cli import CorePredictionConfig

    directory = output / "configs"
    directory.mkdir(exist_ok=True)
    cases = []
    for dram in DRAMS:
        for read in READS:
            template_dram = min(dram, 1000)
            template = BASE / "configs" / f"swe_minimax_h100_64gb_ep8_p{template_dram}gb_read{read}_overlay_32x.yaml"
            cfg = yaml.safe_load(template.read_text())
            cfg["traffic"]["source"]["paths"] = [str(bundle / "requests.jsonl")]
            cfg["traffic"]["load"]["speedup"] = speedup
            cfg["engine"]["context_length"] = CONTEXT
            if dram == 2048:
                blocks = -(-dram * 10**9 // (31_744 * 64 * 8))
                cfg["engine"]["workers"]["prefill"]["kv_cache"]["host_offload"]["num_host_blocks"] = blocks
            cfg["execution"]["resources"].update(memory_limit_gb=MEMORY_GB, initialization_timeout_seconds=3600)
            name = f"minimax_700k_{factor}x_speed{speedup:g}_p{dram}gb_read{read}".replace(".", "p")
            path = directory / (name + ".yaml")
            path.write_text(yaml.safe_dump(cfg, sort_keys=False))
            CorePredictionConfig.from_yaml(str(path))
            cases.append(dict(name=name, config=str(path), factor=factor, speedup=speedup, budget=16384,
                              context_limit=CONTEXT, expected_requests=EXPECTED, dram_gb=dram,
                              read_gbps=read, status="pending"))
    return cases


def prepare_bundle(bundle, factor, pid):
    if not (bundle / "manifest.json").is_file() and pid is None:
        subprocess.run([sys.executable, "-u", BASE / "scripts/prepare_swe_chat_overlay.py",
                        "--bundle", SOURCE, "--output-root", DATA_ROOT, "--factors", str(factor)],
                       cwd=REPO, check=True)
    while not (bundle / "manifest.json").is_file():
        try:
            args = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        except FileNotFoundError:
            args = []
        if not any(arg.endswith(b"/prepare_swe_chat_overlay.py") for arg in args):
            if (bundle / "manifest.json").is_file():
                break
            raise RuntimeError(f"{factor}x converter exited before publication")
        time.sleep(10)
    manifest = json.loads((bundle / "manifest.json").read_text())
    assert manifest["request_count"] == EXPECTED and manifest["context_limit"] == CONTEXT
    assert manifest["overlay"]["factor"] == factor
    assert manifest["model_mapping"]["target_model"] == "MiniMaxAI/MiniMax-M2.5"
    # The exporter hashes the files while writing. The full runner verifies the trace again.
    for name, info in manifest["files"].items():
        assert (bundle / name).stat().st_size == info["size"]


def smoke(output, bundle, case):
    folder = output / "smoke"
    folder.mkdir(exist_ok=True)
    longest = None
    max_length = 0
    first = []
    with (bundle / "requests.jsonl").open("rb") as trace:
        for index, line in enumerate(trace):
            if index < 12:
                first.append(line)
            match = LENGTHS.match(line)
            assert match, index
            length = sum(map(int, match.groups()))
            if length > max_length:
                longest, max_length = line, length
    assert max_length <= CONTEXT and longest is not None
    if longest not in first:
        first.append(longest)
    sample = folder / "requests.jsonl"
    sample.write_bytes(b"".join(first))
    cfg = yaml.safe_load(Path(case["config"]).read_text())
    cfg["traffic"]["source"]["paths"] = [str(sample)]
    config = folder / "config.yaml"
    config.write_text(yaml.safe_dump(cfg, sort_keys=False))
    with (folder / "run.log").open("w") as log:
        subprocess.run([Path(sys.executable).with_name("aisim"), "predict", "--stack", "engine",
                        "-c", config, "--output-dir", folder / "prediction", "--capture-per-request",
                        "--overwrite"], stdout=log, stderr=subprocess.STDOUT, cwd=REPO, check=True)
    result = json.loads((folder / "prediction/prediction.json").read_text())
    assert result["completed_requests"] == result["num_requests"] == len(first)
    print(f"Smoke passed: {len(first)} requests, longest {max_length:,} tokens", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("converter_pid", type=int, nargs="?")
    parser.add_argument("--factor", type=int, choices=(16, 32, 128), default=128)
    parser.add_argument("--speedup", type=float, choices=(0.25, 1.0), default=0.25)
    args = parser.parse_args()
    factor, speedup = args.factor, args.speedup
    bundle = DATA_ROOT / f"{SOURCE.name}-overlay-{factor}x"
    output = RESULTS_ROOT / f"swe-chat-minimax-{CONTEXT // 1000 if CONTEXT == 700000 else CONTEXT // 1024}k-{factor}x-speed{speedup:g}".replace(".", "p")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = output / "sweep.json"
        plan = json.loads(path.read_text()) if path.exists() else dict(cases=configurations(output, bundle, factor, speedup))
        save(path, plan)
        refresh("minimax", budget_root=output)
        print(f"Preparing or reusing {bundle}", flush=True)
        prepare_bundle(bundle, factor, args.converter_pid)
        if not plan.get("smoke_passed"):
            smoke(output, bundle, plan["cases"][0])
            plan["smoke_passed"] = True
            save(path, plan)
        for index, case in enumerate(plan["cases"], 1):
            if case["status"] == "completed":
                continue
            root = output / case["name"]
            # Keep each attempt's artifacts and logs distinct.
            attempt = root / time.strftime("%Y%m%dT%H%M%S")
            attempt.mkdir(parents=True)
            case.update(status="running", attempt=str(attempt))
            case.pop("error", None)
            save(path, plan)
            refresh("minimax")
            print(f"[{index}/{len(plan['cases'])}] Running {case['name']}", flush=True)
            try:
                with (attempt / "runner.log").open("w") as log:
                    subprocess.run([sys.executable, "-u", RUNNER, "--config", case["config"], "--bundle", bundle,
                                    "--output-root", attempt / "runs", "--speedup", str(speedup),
                                    "--progress-interval-seconds", "30"],
                                   cwd=REPO, stdout=log, stderr=subprocess.STDOUT, check=True)
                cells, prediction = compact(attempt, EXPECTED)
                case.update(status="completed", metrics_cells=cells, summary=str(attempt/"summary.json"))
                save(path, plan)
                prune(output, prediction)
                case["details_pruned"] = True
            except Exception as error:
                case.update(status="failed", error=f"{error}; log {attempt/'runner.log'}")
            save(path, plan)
            refresh("minimax")
            print(f"{case['name']}: {case['status']}", flush=True)
        print(dict(Counter(c["status"] for c in plan["cases"])), flush=True)


if __name__ == "__main__":
    main()
