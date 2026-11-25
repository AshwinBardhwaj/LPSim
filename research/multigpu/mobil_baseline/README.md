# LPSim + MOBIL reference v1

The new **model reference** is frozen LPSim physical-junction dynamics plus MOBIL.
Historical no-MOBIL results remain archived; do not splice their runtime figures
into the new baseline or require identical trajectories across model versions.

## Fixed configuration

- Resident backend, persistent slots (`LPSIM_SLOT_REBUILD=0`), barrier schedule.
- MOBIL enabled; politeness 0.3, safe braking 4 m/s², incentive 0.2 m/s²,
  road-end margin 20 m, at most one accepted change per road per timestep.
- Original IDM, controller mode 0 (72-second cycle), conflict and receiving-space
  protection, dt 0.25 s. No new allocation or forecasting policy.
- One GPU owns all junctions for the first reference. Future multi-GPU comparisons
  must use this same physics and transport, identical demand, and explicit fixed maps.
- Berkeley archived 8,192-request snapshot; 600-second horizon. Initial populations
  and final populations are recorded, not inferred from requested demand.

`run.py` freezes sources/inputs, compiles a new binary, performs 120 every-step
Berkeley reference checks for each model, an excluded warmup, and three shuffled
600-second timing repetitions for each model. Timed hashes must match within each
model; on/off differences are expected. A separate 24-case MOBIL fixture validates
lane changes across 1/2/3 logical partitions. GPU verification runs are never used
as performance samples. A local result is not an A100 or NVLink result.

```bash
python3 research/multigpu/mobil_baseline/run.py --output artifacts/mobil-baseline-NEW
python3 research/multigpu/mobil_baseline/verify_horizon.py artifacts/mobil-baseline-NEW
python3 research/multigpu/mobil_baseline/report.py artifacts/mobil-baseline-NEW
```

Output includes source/input/binary hashes, exact commands, environment and hardware
records, initial/final populations, raw metrics, and a summary. Retain the complete
artifact directory; build preparation currently needs the archived physics closure
under artifacts/multigpu-preparation-20261027/source.

## Promotion rules

This is a model-reference freeze, not promotion of the experimental resident
transport as a validated physical multi-GPU backend. Before policy conclusions:
validate 1/2/3 physical GPUs with MOBIL, time matched fixed-map runs, measure its
index/proposal/commit and third-exchange costs, and regenerate policy comparisons.
No existing allocator benefit or hardware-counter result transfers automatically.
The default environment setting for unrelated historical runs remains unchanged.

Require the full-horizon verification receipt before declaring the local MOBIL reference validated. The archived snapshot starts at t=180 s with 8,192 on-road moving vehicles and no pending vehicles; the replay ends at t=780 s. This is an initialized workload, not a calibrated departure history.

## Recorded outcome (November 18 run; reviewed November 25, 2026)

**Candidate only: full-horizon exact equivalence failed for vehicle 7341.**
The log does not identify the first failing timestep or differing fields. This
is not evidence of a collision; it is also not a validated model reference.

Jetson, 15 W, dynamic clocks, three 600-second timing repetitions:

| Metric | MOBIL off | MOBIL on |
|---|---:|---:|
| Median runtime | 6.81524 s | 12.9096 s |
| Accepted lane changes | 0 | 44 |
| Completed | 866 | 870 |
| Final road-stopped | 6,383 | 6,380 |
| Final road-moving | 935 | 934 |
| Final connectors | 8 | 8 |
| Final pending | 0 | 0 |

Added runtime is 89.4%; this is a model-cost ablation, not an allocator regression.
All three final hashes agree within each model. The 24-case fixture passed 1,920
exact logical-partition timesteps; the initial 120 Berkeley timesteps passed for
both models. The full-horizon MOBIL reference comparison failed. No A100 timing,
physical multi-GPU validation or new Nsight counters are claimed here.

Local evidence: `artifacts/mobil-baseline-20261118-local/`, including
`REPORT.md`, `timings.json`, `configuration.json`, the frozen build, and
`full-horizon-validation.json`. These generated files are intentionally not in Git.
Preserve the old validated reference while using MOBIL for exploratory work.
