#!/usr/bin/env python3
"""Run the Phase 1 matrix on an existing multi-GPU host. Never provisions cloud GPUs.

For each (map, schedule) case, in this order:
  1. verification: brute-force oracle every step (VERIFY=1) when the snapshot has
     at most --oracle-limit vehicles, otherwise invariants only (VERIFY=2);
  2. one trace run (LPSIM_PHASE1_TRACE=1): per-stage GPU events, boundary
     messages, migrations and membership for the cost model;
  3. timing runs, shuffled across cases, warmups excluded.
A case that fails verification is not traced or timed. Because the physics does
not depend on the partition, every run of one snapshot must end in the same
final state; the receipt records that check.

Example:
  run_matrix.py --binary build/baseline --model model.txt --snapshot snapshot.bin \
      --map grow_3=maps/grow_3.txt --map random_3=maps/random_3.txt \
      --output runs/sf-3gpu --steps 240
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import time

OPTIMIZATION_ENV = ('LPSIM_LEADER_INDEX', 'LPSIM_LEADER_SORT', 'LPSIM_COMPACT_MOTION', 'LPSIM_MOTION_CONTEXT',
                    'LPSIM_JUNCTION_REQUEST_INDEX', 'LPSIM_INDEX_POLICY', 'LPSIM_SLOT_REBUILD', 'LPSIM_EXCHANGE_MODE')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def snapshot_vehicles(path):
    with open(path, 'rb') as f:
        return int.from_bytes(f.read(4), 'little', signed=True)


def map_ranks(path):
    owners = [int(line) for line in Path(path).read_text().split()]
    if not owners or min(owners) < 0:
        raise ValueError(f'{path}: invalid ownership map')
    return max(owners) + 1


def parse_maps(values):
    maps = {}
    for value in values:
        name, sep, path = value.partition('=')
        if not sep or not name or name in maps:
            raise ValueError(f'--map must be NAME=PATH with unique names: {value}')
        maps[name] = Path(path)
    return maps


def plan(args, maps):
    """Ordered list of runs: verification and trace per case, then shuffled timing."""
    cases = [(name, schedule) for name in maps for schedule in args.schedules]
    runs = []
    verify = 1 if snapshot_vehicles(args.snapshot) <= args.oracle_limit else 2
    for name, schedule in cases:
        runs.append({'kind': 'verify', 'map': name, 'schedule': schedule, 'verify': verify,
                     'steps': min(args.steps, args.verify_steps), 'trace': False})
        runs.append({'kind': 'trace', 'map': name, 'schedule': schedule, 'verify': 0,
                     'steps': args.steps, 'trace': True})
    if not args.logical:
        timing = [(name, schedule, repeat) for name, schedule in cases
                  for repeat in range(args.warmups + args.repeats)]
        random.Random(args.seed).shuffle(timing)
        for name, schedule, repeat in timing:
            runs.append({'kind': 'warmup' if repeat < args.warmups else 'timing', 'map': name,
                         'schedule': schedule, 'verify': 0, 'steps': args.steps, 'trace': False})
    for index, run in enumerate(runs):
        run['label'] = f"{index:04d}-{run['kind']}-{run['map']}-{run['schedule']}"
        run['ranks'] = map_ranks(maps[run['map']])
    return runs


def command(args, maps, run):
    return [str(args.binary), str(args.model), str(args.snapshot), str(maps[run['map']]), str(run['steps']),
            str(args.output / run['label']), str(run['ranks']), str(run['verify']), run['schedule'],
            str(args.capacity)]


def environment(args, run):
    env = {k: v for k, v in os.environ.items() if k not in OPTIMIZATION_ENV and k not in
           ('LPSIM_PHASE1_TRACE', 'LPSIM_LOGICAL')}
    if run['trace']:
        env['LPSIM_PHASE1_TRACE'] = '1'
    if args.logical:
        env['LPSIM_LOGICAL'] = '1'
    return env


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--binary', type=Path, required=True)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--snapshot', type=Path, required=True)
    p.add_argument('--map', action='append', required=True, help='NAME=PATH (repeatable)')
    p.add_argument('--output', type=Path, required=True, help='new directory')
    p.add_argument('--schedules', nargs='+', choices=('barrier', 'neighbor'), default=['barrier', 'neighbor'])
    p.add_argument('--steps', type=int, default=240)
    p.add_argument('--verify-steps', type=int, default=120)
    p.add_argument('--oracle-limit', type=int, default=20000,
                   help='largest snapshot checked against the O(n^2) brute-force oracle')
    p.add_argument('--repeats', type=int, default=5)
    p.add_argument('--warmups', type=int, default=1)
    p.add_argument('--capacity', type=int, default=0)
    p.add_argument('--timeout', type=int, default=3600)
    p.add_argument('--seed', type=int, default=2710)
    p.add_argument('--logical', action='store_true', help='all ranks on device 0: verification and traces only')
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()
    if min(args.steps, args.verify_steps, args.repeats, args.timeout) < 1 or args.warmups < 0:
        p.error('steps, verify-steps, repeats and timeout must be positive')
    maps = parse_maps(args.map)
    runs = plan(args, maps)
    if args.dry_run:
        for run in runs:
            print(' '.join(command(args, maps, run)), '# trace' if run['trace'] else '')
        return
    args.output.mkdir(parents=True, exist_ok=False)
    receipt = {'binary': {str(args.binary.resolve()): sha(args.binary)},
               'inputs': {str(f.resolve()): sha(f) for f in (args.model, args.snapshot, *maps.values())},
               'mobil': os.environ.get('LPSIM_MOBIL', '0'), 'logical': args.logical,
               'arguments': {k: str(v) for k, v in vars(args).items()}, 'runs': [], 'complete': False}
    manifest = args.binary.resolve().parent / 'manifest.json'
    if manifest.exists():
        receipt['build_manifest'] = json.loads(manifest.read_text())
    path = args.output / 'receipt.json'
    failed = set()
    finals = {}
    for run in runs:
        case = (run['map'], run['schedule'])
        if case in failed:
            run['status'] = 'skipped_after_failure'
            receipt['runs'].append(run)
            continue
        out = args.output / run['label']
        began = time.time()
        with open(args.output / f"{run['label']}.log", 'w') as log:
            try:
                result = subprocess.run(command(args, maps, run), env=environment(args, run), stdout=log,
                                        stderr=subprocess.STDOUT, timeout=args.timeout)
                code = result.returncode
            except subprocess.TimeoutExpired:
                code = 'timeout'
        run['seconds'] = time.time() - began
        run['status'] = 'pass' if code == 0 else f'fail:{code}'
        if code == 0:
            metrics = json.loads((out / 'metrics.json').read_text())
            run['wall_ms'] = metrics['wall_ms']
            run['final_sha256'] = sha(out / 'final.bin')
            finals.setdefault(run['steps'], set()).add(run['final_sha256'])
        elif run['kind'] in ('verify', 'trace'):
            failed.add(case)
        receipt['runs'].append(run)
        path.write_text(json.dumps(receipt, indent=2) + '\n')
    receipt['final_state_identical'] = {str(k): len(v) == 1 for k, v in finals.items()}
    receipt['complete'] = not failed and all(r['status'] == 'pass' for r in receipt['runs'])
    path.write_text(json.dumps(receipt, indent=2) + '\n')
    print(f"{path}: complete={receipt['complete']} final_state_identical={receipt['final_state_identical']}")


if __name__ == '__main__':
    main()
