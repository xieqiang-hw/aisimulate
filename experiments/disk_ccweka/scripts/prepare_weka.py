#!/usr/bin/env python3
"""Flatten published Claude Code WEKA traces into an open-loop Mooncake bundle."""

import argparse
from bisect import bisect_left
from collections import Counter
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
import random
import sqlite3
from tempfile import TemporaryDirectory

DATA = Path.home() / "project/data"
DATASET = "cc-traces-weka-062126"
SOURCE_URL = "https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126/blob/23f152f/traces.jsonl"
BLOCK_SIZE = 64


def dump(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def milliseconds(value, multiplier):
    if type(value) not in (int, float):
        raise ValueError("timestamp must be a nonnegative number")
    result = Decimal(str(value)) * multiplier
    if not result.is_finite() or result < 0:
        raise ValueError("timestamp must be finite and nonnegative")
    return result


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def model_requests(rows, group=None):
    for position, row in enumerate(rows):
        if row["type"] == "subagent":
            yield from model_requests(row["requests"], row)
        else:
            yield position, row, group


def import_trace(stream, db, limit, session_horizon_ms=None):
    counts, models, seen = Counter(), Counter(), set()
    timelines = {}
    digest = hashlib.sha256()
    next_id = 1
    for index, raw in enumerate(stream):
        digest.update(raw)
        trace = json.loads(raw)
        session = trace["id"]
        if not isinstance(session, str) or not session or session in seen:
            raise ValueError(f"missing or repeated trace ID in source row {index + 1}")
        seen.add(session)
        if trace["block_size"] != BLOCK_SIZE or trace["hash_id_scope"] != "local":
            raise ValueError(f"expected local 64-token hashes in source row {index + 1}")
        counts["source_sessions"] += 1
        ids = {}
        for ordinal, (position, request, group) in enumerate(model_requests(trace["requests"])):
            counts["source_requests"] += 1
            kind = "subagent" if group is not None else "main"
            counts["source_" + kind] += 1
            input_length = integer(request["in"], "in")
            output_length = integer(request["out"], "out")
            if input_length + output_length >= limit:
                counts["filtered_context"] += 1
                continue
            hashes = request["hash_ids"]
            if len(hashes) * BLOCK_SIZE != input_length:
                raise ValueError(f"hash coverage mismatch in source row {index + 1}, request {ordinal + 1}")
            timestamp = round(milliseconds(request["t"], 1000))
            if group is not None and timestamp < round(milliseconds(group["t"], 1000)):
                raise ValueError(f"subagent request precedes its marker in source row {index + 1}")
            if session_horizon_ms is not None and milliseconds(request["t"], 1000) >= session_horizon_ms:
                counts["filtered_session_time"] += 1
                continue
            mapped = []
            for block in hashes:
                key = integer(block, "hash_id")
                if key not in ids:
                    if next_id >= 2**32:
                        raise ValueError("too many distinct hash IDs for u32")
                    ids[key] = next_id
                    next_id += 1
                mapped.append(ids[key])
            replay = dict(input_length=input_length, output_length=output_length, hash_ids=mapped)
            source = dict(session_id=session, source_row=index, source_request=ordinal, group_position=position,
                          source_t_seconds=request["t"], model=request["model"], type=request["type"],
                          input_length=input_length, output_length=output_length)
            for name in ("api_time", "ttft", "think_time"):
                if name in request:
                    source[name] = request[name]
            if group is not None:
                source.update(agent_id=group["agent_id"], subagent_t_seconds=group["t"])
            db.execute("INSERT INTO replay VALUES (?, ?, ?, ?, ?)",
                       (timestamp, index, ordinal, dump(replay), dump(source)))
            timelines.setdefault(index, []).append(timestamp)
            counts["emitted_requests"] += 1
            counts["emitted_" + kind] += 1
            counts["emitted_zero_output"] += output_length == 0
            counts["max_total_tokens"] = max(counts["max_total_tokens"], input_length + output_length)
            models[request["model"]] += 1
        if (index + 1) % 50 == 0:
            print(f"Scanned {index + 1} sessions, retained {counts['emitted_requests']:,} requests", flush=True)
    counts["unique_hash_ids"] = next_id - 1
    return digest.hexdigest(), counts, models, timelines


def session_schedule(timelines, target_qps, seed, scope="window"):
    order = sorted(timelines)
    if len(order) < 2:
        raise ValueError("QPS calibration requires at least two retained sessions")
    for times in timelines.values():
        times.sort()
    rng = random.Random(seed)
    rng.shuffle(order)
    start_units = [0.0]
    for _ in range(len(order) - 1):
        start_units.append(start_units[-1] + rng.expovariate(1))

    request_count = sum(map(len, timelines.values()))
    initial_gap_ms = request_count / len(order) / target_qps * 1000
    schedule = {
        "target_qps": target_qps,
        "seed": seed,
        "scope": scope,
        "session_arrivals": "seeded shuffled sessions with scaled exponential gaps",
        "initial_mean_session_gap_seconds": initial_gap_ms / 1000,
    }
    if scope == "full":
        target_span_ms = request_count * 1000 / target_qps
        longest_offset_ms = max(times[-1] for times in timelines.values())
        if target_span_ms <= longest_offset_ms:
            max_qps = request_count * 1000 / longest_offset_ms
            raise ValueError(
                f"target {target_qps:g} QPS is infeasible with preserved session timing "
                f"and staggered starts; simultaneous-start upper bound is {max_qps:.6f} QPS"
            )
        # For every session, scale * start_units + its last request must fit the span.
        scale = min(
            (target_span_ms - timelines[index][-1]) / units
            for index, units in zip(order[1:], start_units[1:])
        )
        starts = {index: round(units * scale) for index, units in zip(order, start_units)}
        span_ms = max(starts[index] + times[-1] for index, times in timelines.items())
        schedule.update(
            mean_session_gap_seconds=starts[order[-1]] / (len(order) - 1) / 1000,
            scheduled_qps=request_count * 1000 / span_ms,
        )
        return starts, schedule

    def evaluate(mean_gap_ms):
        scale = mean_gap_ms * (len(order) - 1) / start_units[-1]
        starts = {index: round(units * scale) for index, units in zip(order, start_units)}
        admission_span_ms = starts[order[-1]]
        # The central 60% of admissions excludes startup and the post-admission tail.
        start_ms = round(admission_span_ms * 0.2)
        end_ms = round(admission_span_ms * 0.8)
        calls = sum(
            bisect_left(times, end_ms - starts[index]) - bisect_left(times, start_ms - starts[index])
            for index, times in timelines.items()
        )
        return starts, start_ms, end_ms, calls, calls * 1000 / (end_ms - start_ms)

    low = max(100.0, initial_gap_ms / 16)
    high = max(low, initial_gap_ms * 16)
    best = evaluate(max(low, initial_gap_ms))
    for _ in range(40):
        gap = (low + high) / 2
        trial = evaluate(gap)
        if abs(trial[-1] - target_qps) < abs(best[-1] - target_qps):
            best = trial
        if trial[-1] > target_qps:
            low = gap
        else:
            high = gap
    starts, start_ms, end_ms, calls, achieved = best
    if abs(achieved / target_qps - 1) > 0.001:
        raise ValueError(f"QPS calibration did not converge: target {target_qps:g}, achieved {achieved:g}")
    schedule.update(
        mean_session_gap_seconds=max(starts.values()) / (len(starts) - 1) / 1000,
        measurement_start_ms=start_ms,
        measurement_end_ms=end_ms,
        measurement_request_count=calls,
        scheduled_qps=achieved,
    )
    return starts, schedule


def scheduled_rows(db, starts):
    if not starts:
        yield from db.execute(
            "SELECT timestamp, request, source FROM replay ORDER BY timestamp, session_index, ordinal"
        )
        return
    # Sort small keys in memory and read large request payloads one at a time.
    keys = sorted(
        (timestamp + starts[index], index, ordinal, rowid)
        for rowid, timestamp, index, ordinal in db.execute(
            "SELECT rowid, timestamp, session_index, ordinal FROM replay"
        )
    )
    for timestamp, _, _, rowid in keys:
        request, source = db.execute("SELECT request, source FROM replay WHERE rowid = ?", (rowid,)).fetchone()
        yield timestamp, request, source


def export(db, bundle, starts):
    sessions = set()
    last_timestamp = 0
    with (bundle / "requests.jsonl").open("w", encoding="utf-8") as replay, (
        bundle / "source_requests.jsonl"
    ).open("w", encoding="utf-8") as sources:
        for offset, (timestamp, row, source) in enumerate(scheduled_rows(db, starts)):
            request = json.loads(row)
            source = json.loads(source)
            request["timestamp"] = timestamp
            source.update(timestamp=timestamp, trace_row=offset)
            if starts:
                source["session_start_ms"] = starts[source["source_row"]]
            replay.write(dump(request) + "\n")
            sources.write(dump(source) + "\n")
            sessions.add(source["session_id"])
            last_timestamp = timestamp
    return len(sessions), last_timestamp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATA / DATASET / "traces.jsonl")
    parser.add_argument("--context-limit", type=int, default=700_000, help="Exclusive input + output token bound")
    parser.add_argument("--target-model", default="MiniMaxAI/MiniMax-M2.5")
    parser.add_argument("--target-qps", type=float, help="Stagger sessions and calibrate scheduled calls per second")
    parser.add_argument("--session-horizon-hours", type=Decimal,
                        help="Exclusive root-relative cutoff in hours, before offsetting sessions")
    parser.add_argument("--qps-scope", choices=("window", "full"), default="window",
                        help="Calibrate QPS to the admission window or the full replay span")
    parser.add_argument("--seed", type=int, default=42, help="Seed for session order and startup gaps")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.context_limit < 1:
        parser.error("--context-limit must be positive")
    if args.target_qps is not None and (not math.isfinite(args.target_qps) or args.target_qps <= 0):
        parser.error("--target-qps must be finite and positive")
    horizon = args.session_horizon_hours
    if horizon is not None and (not horizon.is_finite() or horizon <= 0):
        parser.error("--session-horizon-hours must be finite and positive")
    if args.qps_scope == "full" and args.target_qps is None:
        parser.error("--qps-scope full requires --target-qps")
    horizon_ms = horizon * 3_600_000 if horizon is not None else None
    source = args.source.resolve()
    name = f"{DATASET}-lt{args.context_limit}"
    if horizon is not None:
        name += f"-tlt{horizon.normalize():f}h"
    if args.target_qps is not None:
        name += f"-qps{args.target_qps:g}"
        if args.qps_scope == "full":
            name += "-full"
    default = DATA / DATASET / "derived/mooncake-v1" / name
    output = (args.output_dir or default).resolve()
    if output.exists():
        parser.error(f"output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".weka-mooncake-", dir=output.parent) as tmp:
        work = Path(tmp)
        bundle = work / "bundle"
        bundle.mkdir()
        with sqlite3.connect(work / "staging.sqlite") as db, source.open("rb") as stream:
            db.execute("PRAGMA journal_mode=OFF")
            db.execute("CREATE TABLE replay (timestamp INTEGER, session_index INTEGER, ordinal INTEGER, "
                       "request TEXT, source TEXT, PRIMARY KEY (timestamp, session_index, ordinal))")
            source_sha, counts, models, timelines = import_trace(
                stream, db, args.context_limit, horizon_ms
            )
            if not counts["emitted_requests"]:
                parser.error("no usable requests")
            starts, schedule = {}, None
            if args.target_qps is not None:
                try:
                    starts, schedule = session_schedule(timelines, args.target_qps, args.seed, args.qps_scope)
                except ValueError as error:
                    parser.error(str(error))
            session_count, last_timestamp = export(db, bundle, starts)
        manifest = {
            "format": "mooncake", "dataset": DATASET, "trace_block_size": BLOCK_SIZE,
            "context_limit": args.context_limit, "context_limit_exclusive": True,
            "request_count": counts["emitted_requests"], "session_count": session_count,
            "includes_input_token_ids": False, "includes_output_token_ids": False,
            "model_mapping": {"target_model": args.target_model},
            "source": {"path": str(source), "sha256": source_sha, "url": SOURCE_URL,
                       "revision": "23f152f", "license": "Apache-2.0", "publisher": "SemiAnalysis",
                       "modified": "Flattened nested requests, filtered lengths and renumbered trace-local hashes"},
            "timestamp_policy": "root-relative source t in seconds rounded to milliseconds; no global offsets",
            "last_timestamp_ms": last_timestamp,
            "hash_policy": "64-token source blocks interned per root trace and numbered uniquely across traces",
            "input_length_policy": "source length from the WEKA 64-token hash block count",
            "diagnostics": dict(counts), "source_models_by_emitted_call": dict(models),
            "files": {p.name: {"size": p.stat().st_size, "sha256": sha256(p)} for p in bundle.iterdir()},
        }
        if horizon is not None:
            manifest["session_horizon_hours"] = float(horizon)
            manifest["session_horizon_exclusive"] = True
        if schedule is not None:
            manifest["timestamp_policy"] = "session startup offset plus root-relative source t rounded to milliseconds"
            manifest["schedule"] = schedule
            schedule["full_span_qps"] = counts["emitted_requests"] * 1000 / last_timestamp
        (bundle / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        bundle.rename(output)
    print(f"Created {counts['emitted_requests']:,} requests in {output}", flush=True)


if __name__ == "__main__":
    main()
