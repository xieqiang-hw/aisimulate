"""GLM-5.2-FP8 1P1D experiment using the official native engine, no Dynamo.
Adapted experiment workflow: HWACSLab/aisimulate at
4f1b31c941c4a434f66b9f23359e9259b963ec21,
experiments/pd_unified/run_baseline.py (Apache-2.0).
This modified runner uses the official CLI instead of the old Dynamo SDK.
"""
from __future__ import annotations
import argparse
import datetime as dt
import hashlib
import gzip
import importlib.metadata
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import yaml

BASE = Path(__file__).resolve().parents[1]

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')

def main(*, default_config=BASE/'configs/hbm_only.yaml',
         default_output_root=Path.home()/'project/results/glm52-1p1d'):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=default_config, help=f'Experiment YAML (default: {default_config})')
    p.add_argument('--bundle', type=Path, required=True, help='Completed converter bundle directory containing manifest.json')
    p.add_argument('--output-root', type=Path, default=default_output_root)
    p.add_argument('--speedup', type=float, default=1.0)
    p.add_argument('--output-token-limit', type=int, help='Cap output tokens per Mooncake request')
    p.add_argument('--max-requests', type=int, default=0, help='0 means all; otherwise chronological prefix, including tied boundary timestamps')
    p.add_argument('--progress-interval-seconds', type=int, help='Write periodic replay progress to run.log')
    p.add_argument('--dry-run', action='store_true', help='Verify bundle, save and validate config without running simulation')
    p.add_argument('--export-html', action='store_true', help='Capture telemetry and dashboard; can be large for 16 weeks')
    p.add_argument('--capture-scheduler-trace', action='store_true', help='Stream native vLLM/TRT-LLM P/D iteration and scheduling metrics')
    p.add_argument('--scheduler-trace-compression', choices=('gzip','none'), default='gzip')
    args=p.parse_args()
    if not math.isfinite(args.speedup) or args.speedup<=0 or args.max_requests<0:
        p.error('speedup must be finite and positive; max-requests must be nonnegative')
    if args.output_token_limit is not None and args.output_token_limit <= 0:
        p.error('--output-token-limit must be positive')
    if args.progress_interval_seconds is not None and args.progress_interval_seconds <= 0:
        p.error('--progress-interval-seconds must be positive')
    bundle=args.bundle.expanduser().resolve()
    manifest_path=bundle/'manifest.json'
    if not manifest_path.is_file():
        p.error('manifest.json missing: conversion may still be running; use only a completed bundle')
    manifest=json.loads(manifest_path.read_text())
    config_path=args.config.expanduser().resolve()
    config=yaml.safe_load(config_path.read_text())
    model=config['engine']['model']
    if manifest.get('model_mapping',{}).get('target_model') != model:
        p.error(f'bundle target_model must be {model}')
    trace_block_size = manifest.get('trace_block_size')
    if manifest.get('format') not in ('mooncake','mooncake-spooled') or trace_block_size not in (16, 64):
        p.error('expected converter Mooncake bundle with 16- or 64-token hash blocks')
    trace=bundle/'requests.jsonl'
    expected=manifest['files']['requests.jsonl']
    print('Verifying requests.jsonl SHA256 ...',flush=True)
    actual=digest(trace)
    if trace.stat().st_size!=expected['size'] or actual!=expected['sha256']:
        p.error('requests.jsonl size/SHA256 differs from manifest')
    if manifest['context_limit']>config['engine']['context_length']:
        p.error('bundle context limit exceeds configured model context')
    stamp=dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    out=args.output_root.expanduser().resolve()/stamp
    out.mkdir(parents=True,exist_ok=False)
    selected=manifest['request_count']
    if args.max_requests:
        selected=0
        boundary=None
        dest=out/'selected_requests.jsonl'
        with trace.open() as inp, dest.open('w') as output:
            for line in inp:
                row=json.loads(line)
                if boundary is not None and row['timestamp']>boundary:
                    break
                output.write(line)
                selected+=1
                if selected==args.max_requests:
                    boundary=row['timestamp']
        trace=dest
    config['traffic']['source']['paths']=[str(trace)]
    # Official engine accepts the same JSONL via mooncake (including u32 hash IDs).
    config['traffic']['source']['format']='mooncake'
    config['traffic']['source']['block_size'] = trace_block_size
    if args.output_token_limit is not None:
        config['traffic']['source']['output_token_limit']=args.output_token_limit
    config['traffic']['load']['speedup']=args.speedup
    cfg=out/'resolved.yaml'
    cfg.write_text(yaml.safe_dump(config,sort_keys=False),encoding='utf-8')
    # Public schema validation; performance/capacity is resolved by the official CLI.
    from aisimulate.config.cli import CorePredictionConfig
    CorePredictionConfig.from_yaml(str(cfg))
    command=[str(Path(sys.executable).parent/'aisim'),'predict','--stack','engine',
             '--config',str(cfg),'--output-dir',str(out/'prediction'),'--capture-per-request']
    if args.export_html:
        command.append('--export-html')
    metadata={'config_source':str(config_path),'resolved_config_sha256':digest(cfg),
              'bundle':str(bundle),'manifest_sha256':digest(manifest_path),
              'source_trace_sha256':actual,'selected_trace_sha256':digest(trace),
              'selected_requests':selected,'max_requests':args.max_requests,
              'speedup':args.speedup,'cache_initial_state':'cold','warmup_seconds':0,
              'python':sys.version,'aisim':importlib.metadata.version('aisim'),
              'command':command,'status':'prepared','dry_run':args.dry_run,
              'engine_revision':subprocess.check_output(['git','-C',str(BASE.parents[1]),'rev-parse','HEAD'],text=True).strip()}
    if (limit := config['traffic']['source'].get('output_token_limit')) is not None:
        metadata['output_token_limit']=limit
    save(out/'run.json',metadata)
    print(f'Run directory: {out}',flush=True)
    if args.dry_run:
        print('Bundle and YAML validated; no simulation executed.',flush=True)
        return 0
    child_env=os.environ.copy()
    if args.progress_interval_seconds is not None:
        child_env['AISIM_REPLAY_PROGRESS_SECONDS']=str(args.progress_interval_seconds)
    child_env.pop('AISIM_SCHEDULER_TRACE_DIR', None)
    child_env.pop('AISIM_SCHEDULER_TRACE_COMPRESSION', None)
    if args.capture_scheduler_trace:
        child_env['AISIM_SCHEDULER_TRACE_DIR']=str(out/'prediction')
        child_env['AISIM_SCHEDULER_TRACE_COMPRESSION']=args.scheduler_trace_compression
    metadata['capture_scheduler_trace']=args.capture_scheduler_trace
    metadata['scheduler_trace_compression']=args.scheduler_trace_compression
    metadata['scheduler_trace_schema']=2 if args.capture_scheduler_trace else None
    start=time.monotonic()
    metadata['status']='running'
    save(out/'run.json',metadata)
    try:
        with (out/'run.log').open('w') as log:
            result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=False,env=child_env)
        if result.returncode==0 and args.capture_scheduler_trace:
            prediction=out/'prediction'
            trace_meta=json.loads((prediction/'scheduler_trace_metadata.json').read_text())
            if trace_meta.get('schema_version')!=2 or not trace_meta.get('streams'):
                raise RuntimeError('Missing scheduler trace v2 stream metadata')
            suffix='.jsonl.gz' if args.scheduler_trace_compression=='gzip' else '.jsonl'
            for stem in ('iteration_metrics','scheduler_states','scheduling_events'):
                record=prediction/(stem+suffix)
                if not record.is_file() or record.stat().st_size==0:
                    raise RuntimeError(f'Scheduler observation file missing: {record}')
                with (gzip.open(record,'rt') if suffix.endswith('.gz') else record.open()) as stream:
                    first=stream.readline()
                if not first:
                    raise RuntimeError(f'Empty scheduler observation: {record}')
                row=json.loads(first)
                if stem=='iteration_metrics' and (not isinstance(row,list) or len(row)!=13):
                    raise RuntimeError(f'Invalid iteration schema: {record}')
                if stem=='scheduler_states' and (not isinstance(row,list) or len(row)!=4):
                    raise RuntimeError(f'Invalid state-change schema: {record}')
                if stem=='scheduling_events' and row.get('schema_version')!=2:
                    raise RuntimeError(f'Invalid event schema: {record}')
        metadata.update(status='completed' if result.returncode==0 else 'failed',returncode=result.returncode)
    except BaseException as exc:
        metadata.update(status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',error=repr(exc))
        raise
    finally:
        metadata['wall_seconds']=time.monotonic()-start
        save(out/'run.json',metadata)
    print(f"{metadata['status']}; see {out/'run.log'}",flush=True)
    return result.returncode

if __name__=='__main__':
    raise SystemExit(main())
