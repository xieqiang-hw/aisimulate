#!/usr/bin/env python3
"""Fold a Chat replay into time segments while preserving its requests."""
import argparse
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

from prepare_chat import sha256
from validate_chat_bundle import validate

FACTORS = (4, 16)
TRACE = "requests.jsonl"
SIDECAR = "source_requests.jsonl"
TIMESTAMP = re.compile(rb'"timestamp"\s*:\s*(\d+)(?=\s*[,}])')


def overlay(bundle, target, factor, source_manifest):
    manifest_path = bundle / "manifest.json"
    parent_hash = sha256(manifest_path)
    if target.exists():
        existing = json.loads((target / "manifest.json").read_text())
        meta = existing["overlay"]
        if meta["factor"] != factor or meta["parent_manifest_sha256"] != parent_hash:
            raise ValueError(f"Existing overlay differs from source: {target}")
        validate(target)
        return existing

    raw_requests = (bundle / TRACE).read_bytes().splitlines(keepends=True)
    sources = [json.loads(raw) for raw in (bundle / SIDECAR).read_bytes().splitlines()]
    span = sources[-1]["timestamp"] + 1
    width = (span + factor - 1) // factor
    starts, ordered = {}, []
    overflow_requests = 0
    for row in sources:
        timestamp, session = row["timestamp"], row["session_id"]
        if type(timestamp) is not int:
            raise ValueError("Overlay expects integer milliseconds")
        start = timestamp if session is None else starts.setdefault(session, timestamp)
        shifted = timestamp - (start // width) * width
        ordered.append((shifted, row["trace_row"]))
        overflow_requests += shifted >= width
    ordered.sort()

    with TemporaryDirectory(dir=target.parent, prefix=".chat-overlay-") as temporary:
        stage = Path(temporary) / "bundle"
        stage.mkdir()
        with (stage / TRACE).open("wb") as requests, (stage / SIDECAR).open("w", encoding="utf-8") as sidecar:
            for index, (timestamp, parent) in enumerate(ordered):
                raw = raw_requests[parent]
                row = sources[parent]
                match = TIMESTAMP.search(raw)
                if match is None or int(match[1]) != row["timestamp"]:
                    raise ValueError(f"Invalid replay timestamp at parent row {parent}")
                requests.write(raw[:match.start(1)] + str(timestamp).encode() + raw[match.end(1):])
                sidecar.write(json.dumps({**row, "trace_row": index, "parent_trace_row": parent,
                                          "timestamp": timestamp}, separators=(",", ":"), ensure_ascii=False) + "\n")
        for name in source_manifest["files"].keys() - {TRACE, SIDECAR}:
            shutil.copyfile(bundle / name, stage / name)

        last = ordered[-1][0]
        manifest = {**source_manifest,
                    "files": {p.name: {"size": p.stat().st_size, "sha256": sha256(p)} for p in sorted(stage.iterdir())},
                    "time_range": {**source_manifest["time_range"], "selected_span_seconds": last / 1000},
                    "timestamp_policy": "Relative milliseconds folded by start segment. Sidecar source_timestamp remains unchanged.",
                    "overlay": {"factor": factor, "segment_ms": width, "replay_speedup": 1,
                                "parent_bundle": str(bundle), "parent_manifest_sha256": parent_hash,
                                "session_assignment": "first retained request" if starts else "individual request",
                                "source_span_ms": span, "replay_span_ms": last + 1,
                                "effective_density_multiplier": span / (last + 1),
                                "overflow_requests": overflow_requests}}
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        validate(stage)
        stage.rename(target)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundles", nargs="+", type=Path)
    parser.add_argument("--factors", nargs="+", type=int, choices=FACTORS, default=FACTORS)
    args = parser.parse_args()
    for source in args.bundles:
        bundle = source.resolve()
        manifest = json.loads((bundle / "manifest.json").read_text())
        if "overlay" in manifest:
            parser.error(f"expected an original bundle: {bundle}")
        validate(bundle)
        for factor in dict.fromkeys(args.factors):
            target = bundle.with_name(f"{bundle.name}-overlay-{factor}x")
            result = overlay(bundle, target, factor, manifest)
            print(json.dumps({"bundle": str(target), "requests": result["request_count"],
                              "sessions": result["session_count"], **result["overlay"]}), flush=True)


if __name__ == "__main__":
    main()
