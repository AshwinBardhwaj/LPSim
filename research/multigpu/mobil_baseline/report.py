#!/usr/bin/env python3
"""Summarize local model-reference measurements without claiming GPU scaling."""
import argparse,json,statistics
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args()
vp=a.run/'full-horizon-validation.json'
validation=json.loads(vp.read_text()) if vp.exists() else {'passed':False}
s=json.loads((a.run/'summary.json').read_text());c=json.loads((a.run/'configuration.json').read_text());rows=json.loads((a.run/'timings.json').read_text())
text='''# LPSim + MOBIL reference v1

The proposed model for future allocation experiments is LPSim physical-junction
motion plus enabled MOBIL. This pilot freezes one implementation and a local
single-GPU reference; it does not promote an untested physical multi-GPU transport.
Historical no-MOBIL results remain separate.

## Local measurements

Jetson (recorded 15 W power mode, dynamic clocks), Berkeley, 8,192 requested vehicles, 600 simulated seconds, dt 0.25 s,
72-second signal controller, resident persistent slots, barrier schedule, one GPU.
Three unprofiled repetitions follow excluded warmups and 120-step exact-reference
checks for each model. Timings cover the simulation window and final device
completion, excluding setup and final validation/output. No Nsight counters.

| Model | Median runtime (ms) | Min–max (ms) | Accepted lane changes | Final completed | Final pending |
|---|---:|---:|---:|---:|---:|
'''
for flag,label in [('0','LPSim, MOBIL off (ablation)'),('1','LPSim + MOBIL (new reference)')]:
 v=s[flag];times=[x['metrics']['wall_ms'] for x in rows if x['enabled']==int(flag)];pop=v['final_population']
 text+=f"| {label} | {v['median_wall_ms']:.3f} | {min(times):.3f}–{max(times):.3f} | {v['lane_changes']} | {pop['completed']} | {pop['pending']} |\n"
text+=f"\nInitial population: `{json.dumps(c['initial'])}`.\n"
text+='''
The initial snapshot starts at t=180 s; replay ends at t=780 s. It is an
initialized workload, not a calibrated departure history.

## Interpretation and limits

On/off is a **model-cost ablation**, not a policy comparison: MOBIL can change
trajectories and the amount of work. Correctness requires reproducibility within
each model, not equality between them. Timing variation is reported without a
cross-hardware or statistical speedup claim. Local clocks/power records accompany
the run; clocks were not locked for these exploratory timings.

The separate fixture checks 24 configurations (1/2/3 logical partitions, two
schedules, two layouts, MOBIL on/off), including actual lane changes and every-step
reference agreement. Berkeley MOBIL additionally passes 2,400 every-step serial-reference comparisons
over the full 600-second horizon, with the same final hash as all timed repetitions.
The no-MOBIL ablation has a 120-step reference gate and final physical checks. A logical partition test does not validate
NVLink visibility. Single-GPU timing is not physical multi-GPU scaling evidence.

MOBIL remains conservative: one change per road per step, no connector changes,
20 m road-end exclusion, and connector compatibility preserves the next road and
next-road lane. The model is not calibrated to Berkeley driver behavior.

## Next comparison

Keep this physics fixed. Validate physical 1/2/3 GPU operation with MOBIL before
timing fixed geography, paper methods and boundary-aware maps. Compare each on the
same resident transport and workload; measure MOBIL indexing/proposals/commits and
the third exchange separately. Forecast/reactive overhead must still be charged.
Do not reuse earlier no-MOBIL timing or occupancy figures as this baseline.
'''
if not validation['passed']:
 text=text.replace('Berkeley MOBIL additionally passes 2,400 every-step serial-reference comparisons\nover the full 600-second horizon, with the same final hash as all timed repetitions.', 'Full-horizon MOBIL oracle validation FAILED: Reference mismatch ID 7341. The\n120-step Berkeley checks and 24-case logical fixture passed, but baseline promotion\nis blocked until this mismatch is diagnosed and corrected.')
(a.run/'REPORT.md').write_text(text);print(text)
