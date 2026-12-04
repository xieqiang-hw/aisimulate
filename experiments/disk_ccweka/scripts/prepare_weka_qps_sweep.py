#!/usr/bin/env python3
"""Build whole-span QPS bundles from an existing CC WEKA Mooncake bundle."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from hashlib import sha256 as new_digest
from itertools import zip_longest
import json
import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from prepare_weka import DATA, DATASET, dump, milliseconds, sha256

MS_PER_HOUR = 3_600_000
DEFAULT_SOURCE = DATA / DATASET / "derived/mooncake-v1" / f"{DATASET}-lt700000"


def index_bundle(source_dir, manifest):
    rows = []
    timelines = defaultdict(list)
    requests_digest = new_digest()
    sidecar_digest = new_digest()
    offset = 0
    with (source_dir / "requests.jsonl").open("rb") as requests, (
        source_dir / "source_requests.jsonl"
    ).open("rb") as sidecar:
        for index, (request, source) in enumerate(zip_longest(requests, sidecar)):
            if request is None or source is None:
                raise ValueError("Input bundle request and sidecar lengths differ")
            requests_digest.update(request)
            sidecar_digest.update(source)
            info = json.loads(source)
            timestamp = round(milliseconds(info["source_t_seconds"], 1000))
            if info["trace_row"] != index or info["timestamp"] != timestamp or "session_start_ms" in info:
                raise ValueError(f"Input row {index + 1} is not aligned on its original root-relative clock")
            session_index = info["source_row"]
            timelines[session_index].append(timestamp)
            rows.append((timestamp, session_index, info["source_request"], offset, len(request), info))
            offset += len(request)
    if len(rows) != manifest["request_count"]:
        raise ValueError("Input bundle request count differs from its manifest")
    for name, digest in (("requests.jsonl", requests_digest), ("source_requests.jsonl", sidecar_digest)):
        if digest.hexdigest() != manifest["files"][name]["sha256"]:
            raise ValueError(f"Input bundle checksum mismatch: {name}")
    for times in timelines.values():
        times.sort()
    return rows, timelines


def shuffled_clock(timelines, seed, fast_gaps, fast_factor):
    order = sorted(timelines)
    if len(order) < 2:
        raise ValueError("Staggered replay requires at least two sessions")
    rng = random.Random(seed)
    rng.shuffle(order)
    clock = [0.0]
    for index in range(len(order) - 1):
        factor = fast_factor if index < fast_gaps else 1
        clock.append(clock[-1] + rng.expovariate(1) * factor)
    units = [tick * (len(order) - 1) / clock[-1] for tick in clock]
    return order, units


def calibrate(timelines, order, units, target_qps, tail_ms):
    def evaluate(mean_gap_ms):
        starts = {index: round(unit * mean_gap_ms) for index, unit in zip(order, units)}
        latest_start = starts[order[-1]]
        cutoff = latest_start + tail_ms
        count, first, last = 0, cutoff, 0
        for index, times in timelines.items():
            start = starts[index]
            retained = bisect_right(times, cutoff - start)
            if retained:
                count += retained
                first = min(first, start + times[0])
                last = max(last, start + times[retained - 1])
        duration = last - first
        return count * 1000 / duration if duration > 0 else 0, count, first, last, cutoff, starts

    # Preserve the original bracket for existing targets, expanding it for lower rates.
    lo, hi = 1000, 2_000_000
    low_gap_rate = evaluate(lo)[0]
    high_gap_rate = evaluate(hi)[0]
    while high_gap_rate > target_qps and hi < 2**48:
        hi *= 2
        high_gap_rate = evaluate(hi)[0]
    if not high_gap_rate <= target_qps <= low_gap_rate:
        raise ValueError(f"Target {target_qps:g} QPS is outside the calibration bracket")
    best = None
    for _ in range(45):
        gap = (lo + hi) / 2
        trial = evaluate(gap)
        if best is None or abs(trial[0] - target_qps) < abs(best[0] - target_qps):
            best = trial
        if trial[0] > target_qps:
            lo = gap
        else:
            hi = gap
    if abs(best[0] - target_qps) > 0.0003:
        raise ValueError(f"Target {target_qps:g} QPS did not converge; closest found {best[0]:.6f}")
    return best


def export_bundle(input_dir, manifest, rows, plan, options, target, output, session_sample=None):
    rate, count, first, last, cutoff, starts = plan
    retained = sorted(
        (timestamp + starts[index], index, ordinal, offset, size, info)
        for timestamp, index, ordinal, offset, size, info in rows
        if timestamp + starts[index] <= cutoff
    )
    if len(retained) != count or retained[0][0] != first or retained[-1][0] != last:
        raise ValueError("Export selection differs from calibrated schedule")

    diagnostics = Counter()
    models = Counter()
    sessions = set()
    with TemporaryDirectory(prefix=".weka-qps-", dir=output.parent) as tmp:
        bundle = Path(tmp) / "bundle"
        bundle.mkdir()
        with (input_dir / "requests.jsonl").open("rb") as original, (
            bundle / "requests.jsonl"
        ).open("wb") as requests, (bundle / "source_requests.jsonl").open("w", encoding="utf-8") as sources:
            for row, (timestamp, index, _, offset, size, info) in enumerate(retained):
                original.seek(offset)
                payload, separator, suffix = original.read(size).rpartition(b',"timestamp":')
                if not separator or suffix != f"{info['timestamp']}}}\n".encode():
                    raise ValueError(f"Input request and sidecar timestamps differ at byte {offset}")
                requests.write(payload + separator + f"{timestamp}}}\n".encode())
                sources.write(dump(dict(info, timestamp=timestamp, trace_row=row, session_start_ms=starts[index])) + "\n")
                sessions.add(index)
                kind = "subagent" if "agent_id" in info else "main"
                diagnostics["emitted_" + kind] += 1
                diagnostics["emitted_zero_output"] += info["output_length"] == 0
                diagnostics["max_total_tokens"] = max(
                    diagnostics["max_total_tokens"], info["input_length"] + info["output_length"]
                )
                models[info["model"]] += 1
        diagnostics["emitted_requests"] = count
        diagnostics["filtered_global_tail"] = len(rows) - count
        result = dict(
            manifest,
            request_count=count,
            session_count=len(sessions),
            first_timestamp_ms=first,
            last_timestamp_ms=last,
            timestamp_policy="session startup offset plus original relative milliseconds, with a global tail cutoff",
            diagnostics=dict(diagnostics),
            source_models_by_emitted_call=dict(models),
            input_bundle={
                "path": str(input_dir),
                "request_count": manifest["request_count"],
                "files": manifest["files"],
            },
            schedule={
                "scope": "full",
                "target_qps": target,
                "full_span_qps": rate,
                "seed": options.seed,
                "frontload_gap_count": options.frontload_gaps,
                "frontload_gap_factor": options.frontload_factor,
                "tail_after_last_start_hours": options.tail_hours,
                "last_session_start_ms": max(starts.values()),
                "global_cutoff_ms": cutoff,
                "mean_session_gap_seconds": max(starts.values()) / (len(starts) - 1) / 1000,
            },
            files={p.name: {"size": p.stat().st_size, "sha256": sha256(p)} for p in bundle.iterdir()},
        )
        if session_sample is not None:
            result["session_sample"] = session_sample
        (bundle / "manifest.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        bundle.rename(output)
    print(f"{target:g} QPS: {count:,} requests, {(last-first)/MS_PER_HOUR:.2f} h, "
          f"actual {rate:.8f} QPS, {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-bundle", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--target-qps", type=float, nargs="+", required=True)
    parser.add_argument("--tail-hours", type=float, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--half-sessions", action="count", default=0,
        help="Halve the root sessions with the given seed. Pass twice to halve the same sample again.",
    )
    parser.add_argument("--frontload-gaps", type=int, default=72)
    parser.add_argument("--frontload-factor", type=float, default=.5)
    args = parser.parse_args()
    if any(not math.isfinite(qps) or qps <= 0 for qps in args.target_qps):
        parser.error("QPS values must be finite and positive")
    if not math.isfinite(args.tail_hours) or args.tail_hours < 0:
        parser.error("Tail hours must be finite and nonnegative")
    if args.frontload_gaps < 0 or not 0 < args.frontload_factor <= 1:
        parser.error("Opening gap count must be nonnegative and its factor in (0, 1]")
    input_dir = args.source_bundle.expanduser().resolve()
    manifest = json.loads((input_dir / "manifest.json").read_text(encoding="utf-8"))
    sample_suffixes = ("", "-half-sessions", "-quarter-sessions")
    if args.half_sessions >= len(sample_suffixes):
        parser.error("--half-sessions can be applied at most twice")
    name = input_dir.name + sample_suffixes[args.half_sessions]
    outputs = [input_dir.with_name(f"{name}-qps{qps:g}-tail{args.tail_hours:g}h") for qps in args.target_qps]
    if len(set(outputs)) != len(outputs):
        parser.error("QPS targets must have distinct output paths")
    for output in outputs:
        if output.exists() or output.is_symlink():
            parser.error(f"Output already exists: {output}")

    rows, timelines = index_bundle(input_dir, manifest)
    print(f"Indexed {len(rows):,} requests across {len(timelines):,} sessions", flush=True)
    session_sample = None
    if args.half_sessions:
        session_count = len(timelines)
        if session_count // (2 ** args.half_sessions) < 2:
            parser.error("Session sampling must leave at least two source sessions")
        retained = sorted(timelines)
        rng = random.Random(args.seed)
        for _ in range(args.half_sessions):
            retained = sorted(rng.sample(retained, len(retained) // 2))
        retained = set(retained)
        timelines = {index: times for index, times in timelines.items() if index in retained}
        rows = [row for row in rows if row[1] in retained]
        session_sample = {
            "policy": "uniform without replacement by root source row",
            "seed": args.seed,
            "input_sessions": session_count,
            "halving_rounds": args.half_sessions,
            "selected_sessions": len(retained),
            "selected_requests_before_global_tail": len(rows),
        }
        print(f"Selected {len(retained):,}/{session_count:,} sessions with {len(rows):,} requests", flush=True)
    order, units = shuffled_clock(timelines, args.seed, args.frontload_gaps, args.frontload_factor)
    tail_ms = round(args.tail_hours * MS_PER_HOUR)
    plans = [calibrate(timelines, order, units, qps, tail_ms) for qps in args.target_qps]
    for target, output, plan in zip(args.target_qps, outputs, plans):
        export_bundle(input_dir, manifest, rows, plan, args, target, output, session_sample)


if __name__ == "__main__":
    main()
