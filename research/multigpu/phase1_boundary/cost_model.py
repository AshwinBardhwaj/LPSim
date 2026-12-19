#!/usr/bin/env python3
"""Phase 1 cost model: does exchange time scale with boundary traffic?

Reads trace runs written by run_matrix.py (stages.csv, exchange.csv,
membership.csv, metrics.json) and fits, over all traced steps:

  exchange_ms = a + b*boundary_records + c*migrations + d*reservation_keys
  step_ms     = a + b*boundary_records + c*migrations + d*reservation_keys
                  + e*max_owned_active + f*max_slots

Per step, a stage's time is the slowest rank's time (every schedule ends a step
with all ranks done). Exchange stages are pack/pull for each state phase and the
reservation pack/pull; everything else is compute. Confidence intervals resample
whole runs, because consecutive steps of one run are not independent.

The exit criterion for Phase 1 is reported, with thresholds given on the command
line before looking at the data: exchange R^2 >= --min-r2 and fixed share
(intercept / mean exchange time) <= --max-fixed-share.
Timing runs are summarised separately (median wall time per case); trace runs
include event overhead and are used for attribution, not for headline timing.
"""
import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path
import statistics

import numpy as np

EXCHANGE_STAGES = {'pack0', 'pull0', 'reservation_pack', 'reservation_pull', 'pack1', 'pull1', 'pack2', 'pull2'}
EXCHANGE_FEATURES = ['boundary_records', 'migrations', 'reservation_keys']
STEP_FEATURES = EXCHANGE_FEATURES + ['max_owned_active', 'max_slots']


def read_csv(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def load_run(directory, skip_steps=0):
    """One row per traced step with times (ms) and boundary features."""
    directory = Path(directory)
    metrics = json.loads((directory / 'metrics.json').read_text())
    stage = defaultdict(lambda: defaultdict(float))     # (step) -> rank -> ms, split below
    exchange = defaultdict(lambda: defaultdict(float))
    for row in read_csv(directory / 'stages.csv'):
        step, rank, ms = int(row['step']), int(row['rank']), float(row['ms'])
        stage[step][rank] += ms
        if row['stage'] in EXCHANGE_STAGES:
            exchange[step][rank] += ms
    records, migrations = defaultdict(int), defaultdict(int)
    for row in read_csv(directory / 'exchange.csv'):
        records[int(row['step'])] += int(row['messages'])
        migrations[int(row['step'])] += int(row['migrations'])
    active, visible = defaultdict(int), defaultdict(int)
    for row in read_csv(directory / 'membership.csv'):
        step = int(row['step'])
        active[step] = max(active[step], int(row['owned_active']))
        visible[step] = max(visible[step], int(row['owned']) + int(row['ghosts']))
    reservation_keys = sum(r['reservation_keys_out'] for r in metrics['per_rank'])
    max_slots = max(r['slots'] for r in metrics['per_rank'])
    rows = []
    for step in sorted(stage):
        if step < skip_steps:
            continue
        rows.append({'run': directory.name, 'step': step, 'ranks': metrics['ranks'],
                     'schedule': metrics['schedule'], 'step_ms': max(stage[step].values()),
                     'exchange_ms': max(exchange[step].values()) if exchange[step] else 0.,
                     'boundary_records': records[step], 'migrations': migrations[step],
                     'reservation_keys': reservation_keys, 'max_owned_active': active[step],
                     'max_visible': visible[step], 'max_slots': max_slots})
    return rows


def fit(rows, target, features):
    X = np.column_stack([np.ones(len(rows))] + [[r[f] for r in rows] for f in features]).astype(float)
    y = np.array([r[target] for r in rows], dtype=float)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    residual = y - X @ coef
    total = ((y - y.mean()) ** 2).sum()
    r2 = 1. - (residual ** 2).sum() / total if total > 0 else float('nan')
    means = X.mean(axis=0)
    contributions = {f: coef[k + 1] * means[k + 1] for k, f in enumerate(features)}
    return {'intercept_ms': coef[0], 'coefficients_ms_per_unit': dict(zip(features, coef[1:])),
            'r2': r2, 'mean_ms': y.mean(), 'fixed_share': coef[0] / y.mean() if y.mean() else float('nan'),
            'mean_contribution_ms': contributions,
            'condition_number': float(np.linalg.cond(X / np.maximum(np.abs(X).max(axis=0), 1e-12)))}


def bootstrap(rows, target, features, samples, seed):
    runs = sorted({r['run'] for r in rows})
    by_run = defaultdict(list)
    for r in rows:
        by_run[r['run']].append(r)
    rng = np.random.default_rng(seed)
    draws = defaultdict(list)
    for _ in range(samples):
        chosen = rng.choice(len(runs), size=len(runs), replace=True)
        sample = [row for k in chosen for row in by_run[runs[k]]]
        try:
            result = fit(sample, target, features)
        except np.linalg.LinAlgError:
            continue
        draws['intercept_ms'].append(result['intercept_ms'])
        draws['fixed_share'].append(result['fixed_share'])
        for f, value in result['coefficients_ms_per_unit'].items():
            draws[f].append(value)
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in draws.items() if v}


def timing_summary(receipt_dir):
    receipt = json.loads((Path(receipt_dir) / 'receipt.json').read_text())
    cases = defaultdict(list)
    for run in receipt['runs']:
        if run['kind'] == 'timing' and run['status'] == 'pass':
            cases[(run['map'], run['schedule'], run['ranks'], run['steps'])].append(run['wall_ms'])
    return [{'map': m, 'schedule': s, 'ranks': r, 'steps': n, 'repeats': len(v),
             'median_wall_ms': statistics.median(v), 'median_ms_per_step': statistics.median(v) / n,
             'min_wall_ms': min(v), 'max_wall_ms': max(v)} for (m, s, r, n), v in sorted(cases.items())]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('matrices', type=Path, nargs='+', help='run_matrix.py output directories')
    p.add_argument('--output', type=Path, required=True, help='new directory')
    p.add_argument('--skip-steps', type=int, default=4, help='initial steps excluded as warm-up')
    p.add_argument('--schedule', choices=('barrier', 'neighbor'), help='fit one schedule only')
    p.add_argument('--bootstrap', type=int, default=1000)
    p.add_argument('--seed', type=int, default=2710)
    p.add_argument('--min-r2', type=float, default=0.8)
    p.add_argument('--max-fixed-share', type=float, default=0.5)
    args = p.parse_args()
    rows, timing = [], []
    for matrix in args.matrices:
        receipt = json.loads((matrix / 'receipt.json').read_text())
        for run in receipt['runs']:
            if run['kind'] != 'trace' or run['status'] != 'pass':
                continue
            if args.schedule and run['schedule'] != args.schedule:
                continue
            loaded = load_run(matrix / run['label'], args.skip_steps)
            for row in loaded:
                row['run'] = f"{matrix.name}/{row['run']}"
            rows.extend(loaded)
        timing.extend(timing_summary(matrix))
    if len({r['run'] for r in rows}) < 3:
        p.error('need at least three passing trace runs with different boundary sizes to fit the model')
    args.output.mkdir(parents=True, exist_ok=False)
    with open(args.output / 'steps.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with open(args.output / 'timing.csv', 'w', newline='') as f:
        if timing:
            writer = csv.DictWriter(f, fieldnames=list(timing[0]))
            writer.writeheader()
            writer.writerows(timing)
    exchange = fit(rows, 'exchange_ms', EXCHANGE_FEATURES)
    step = fit(rows, 'step_ms', STEP_FEATURES)
    report = {
        'runs': len({r['run'] for r in rows}), 'steps': len(rows), 'schedule': args.schedule or 'all',
        'exchange_model': exchange,
        'exchange_interval_95': bootstrap(rows, 'exchange_ms', EXCHANGE_FEATURES, args.bootstrap, args.seed),
        'step_model': step,
        'step_interval_95': bootstrap(rows, 'step_ms', STEP_FEATURES, args.bootstrap, args.seed),
        'mean_exchange_share_of_step': float(np.mean([r['exchange_ms'] for r in rows]) /
                                             np.mean([r['step_ms'] for r in rows])),
        'thresholds': {'min_r2': args.min_r2, 'max_fixed_share': args.max_fixed_share},
    }
    report['phase1_exit_criterion_met'] = bool(exchange['r2'] >= args.min_r2 and
                                               exchange['fixed_share'] <= args.max_fixed_share)
    (args.output / 'cost_model.json').write_text(json.dumps(report, indent=2, default=float) + '\n')
    print(f"exchange: R2={exchange['r2']:.3f} fixed share={exchange['fixed_share']:.2%} "
          f"records={exchange['coefficients_ms_per_unit']['boundary_records'] * 1e3:.4f} us/record")
    print(f"step: R2={step['r2']:.3f}; exchange is {report['mean_exchange_share_of_step']:.1%} of step time")
    print(f"Phase 1 exit criterion met: {report['phase1_exit_criterion_met']}")


if __name__ == '__main__':
    main()
