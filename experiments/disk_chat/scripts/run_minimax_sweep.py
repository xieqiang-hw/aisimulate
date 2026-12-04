#!/usr/bin/env python3
"""Run the MiniMax SWE hardware/capacity matrix on original or overlaid Chat traces."""
import argparse
from copy import deepcopy
import importlib.metadata
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import yaml

from aisimulate import _runtime
from aisimulate.config.cli import CorePredictionConfig
from prepare_chat import sha256
from prepare_chat_overlay import FACTORS
from run_baselines import BASE, REPO, RUNNER, canonical_hash, execute
from validate_chat_bundle import validate

SWE = BASE.parent / "disk_swe"
REFERENCE = SWE / "minimax_experiments.html"
TEMPLATE = SWE / "configs/swe_minimax_h100_64gb_ep8_p384gb_read8_overlay_32x.yaml"
SYSTEMS = SWE / "configs/systems_h100_64gb"
DATA = Path.home() / "project/data/chat/derived"
OUTPUT = Path.home() / "project/results/chat-minimax-h100-64gb-sweep"
MODEL = "MiniMaxAI/MiniMax-M2.5"
DATASETS = ("qwen-chat", "mooncake-chat")
# 16,252,928 bytes per 64-token block across the TP8 instance.
KV_BLOCK_BYTES = 16_252_928


def model_bundle(name):
    source = DATA / "mooncake-v1" / name
    validate(source)
    original = source / "manifest.json"
    manifest = json.loads(original.read_text())
    manifest["model_mapping"]["target_model"] = MODEL
    manifest["model_mapping_policy"] = "MiniMax workload shape replay; source token counts and prefix hashes retained without retokenization"
    manifest["parent_bundle"] = {"path": str(source), "manifest_sha256": sha256(original)}
    target = DATA / "minimax-m25-shape128k" / name
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        with TemporaryDirectory(dir=target.parent, prefix=".minimax-bundle-") as temporary:
            stage = Path(temporary) / "bundle"
            stage.mkdir()
            for filename in manifest["files"]:
                (stage / filename).symlink_to(source / filename)
            (stage / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
            stage.rename(target)
    if json.loads((target / "manifest.json").read_text()) != manifest:
        raise ValueError(f"Existing derived bundle differs from source: {target}")
    for filename in manifest["files"]:
        if (target / filename).resolve() != (source / filename).resolve():
            raise ValueError(f"Derived bundle file points to the wrong source: {target / filename}")
    return target, manifest


def cases_for(args):
    document = REFERENCE.read_text()
    match = re.search(r'<script id="data" type="application/json">(.*?)</script>', document, re.S)
    reference = json.loads(match[1])
    if reference["info"]["model"] != MODEL or {row["budget"] for row in reference["rows"]} != {16384}:
        raise ValueError("Reference no longer describes the expected MiniMax model and budget")
    pairs = sorted({(row["dram_gb"], row["read_gbps"]) for row in reference["rows"]})
    base = yaml.safe_load(TEMPLATE.read_text())
    engine = base["engine"]
    if (engine["model"], engine["hardware"], engine["kvcache_quant_mode"]) != (MODEL, "h100_sxm", "bfloat16"):
        raise ValueError("Unexpected MiniMax template")
    engine["systems_paths"] = [str(SYSTEMS), "default"]
    offload = engine["workers"]["prefill"]["kv_cache"]
    if (offload["host_offload"]["num_host_blocks"], offload["g3_offload"]["num_g3_blocks"]) != (
        round(384e9 / KV_BLOCK_BYTES), round(56e12 / KV_BLOCK_BYTES)
    ):
        raise ValueError("BF16 block capacity no longer matches MiniMax template")
    identity = {
        "git_revision": subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip(),
        "aisim_version": importlib.metadata.version("aisim"),
        "runtime_sha256": sha256(Path(_runtime.__file__)),
        "hardware_profile_sha256": sha256(SYSTEMS / "h100_sxm.yaml"),
    }
    cases = []
    for dataset in DATASETS:
        bundle, manifest = model_bundle(dataset)
        if args.overlay_factor != 1:
            parent_digest = sha256(bundle / "manifest.json")
            bundle = bundle.with_name(f"{bundle.name}-overlay-{args.overlay_factor}x")
            validate(bundle)
            manifest = json.loads((bundle / "manifest.json").read_text())
            overlay = manifest["overlay"]
            if (overlay["factor"] != args.overlay_factor
                    or overlay["parent_manifest_sha256"] != parent_digest
                    or overlay["replay_speedup"] != 1
                    or manifest["model_mapping"]["target_model"] != MODEL
                    or manifest["dataset"] != dataset):
                raise ValueError(f"Unexpected overlay bundle: {bundle}")
        digest = sha256(bundle / "manifest.json")
        for dram, read in pairs:
            if args.smoke and (dram, read) not in {(64, 1), (384, 8)}:
                continue
            config = deepcopy(base)
            config["traffic"]["source"]["paths"] = [str(bundle / "requests.jsonl")]
            config["traffic"]["load"]["speedup"] = 1.0
            kv = config["engine"]["workers"]["prefill"]["kv_cache"]
            kv["host_offload"]["num_host_blocks"] = round(dram * 10**9 / KV_BLOCK_BYTES)
            kv["g3_offload"]["read_bandwidth_gbps"] = read
            CorePredictionConfig.model_validate(config)
            fingerprint = canonical_hash({
                "bundle": str(bundle), "manifest_sha256": digest, "config": config,
                "max_requests": args.max_requests, "runtime_identity": identity,
                "runner_sha256": sha256(RUNNER),
            })
            cases.append({
                "name": f"{dataset}_minimax_h100_64gb_p{dram}gb_read{read:g}_{args.overlay_factor}x",
                "dataset": dataset, "bundle": str(bundle), "request_count": manifest["request_count"],
                "session_count": manifest["session_count"],
                "span_seconds": manifest["time_range"]["selected_span_seconds"],
                "p_dram_gb": dram, "read_gbps_per_tp": read, "config": config,
                "manifest_sha256": digest, "runtime_identity": identity,
                "fingerprint": fingerprint, "status": "pending",
            })
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--overlay-factor", type=int, choices=(1, *FACTORS), default=1)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--skip-completed-from", type=Path, action="append", default=[])
    args = parser.parse_args()
    if args.jobs <= 0:
        parser.error("--jobs must be positive")
    args.output_root = args.output_root or (OUTPUT.with_name(OUTPUT.name + "-smoke") if args.smoke else OUTPUT)
    args.template, args.reference = TEMPLATE, REFERENCE
    args.speedup, args.max_requests = 1, 12 if args.smoke else 0
    args.dry_run = args.capture_scheduler_trace = args.export_html = args.fail_fast = False
    cases = cases_for(args)
    if args.plan:
        print(json.dumps({"jobs": args.jobs, "speedup": 1, "overlay_factor": args.overlay_factor,
                          "cases": [case["name"] for case in cases]}, indent=2))
        return 0
    return execute(cases, args)


if __name__ == "__main__":
    raise SystemExit(main())
