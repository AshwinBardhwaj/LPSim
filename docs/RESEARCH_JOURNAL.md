# Research journal

Use dated entries to record implementation changes, evidence, limitations and next
steps. Dates below are journal dates, not inferred experiment dates. Link source
commits and artifact locations; keep generated binaries and raw outputs outside
Git. Preserve failed checks alongside successful runs. Do not combine speedups
from different workloads or confuse backend improvements with allocation gains.

## 2026-12-11 — consolidated checkpoint and next steps

This entry summarizes existing work; no new simulation or cloud experiment was
run for this checkpoint. Source checkpoint: `c5ec56e`. The repository's canonical
write/push target is `main` on https://github.com/AshwinBardhwaj/LPSim.

### Completed work

| Area | Record | Source checkpoint |
|---|---|---|
| Single-GPU baseline and profiling | Frozen scenarios, controlled snapshots and matched traffic populations; source-level profiling identified receiving-space/connector scans. Indexing and compact state addressed measured costs. Allocation/layout experiments included maintenance costs and did not establish a general prior-driven gain. | See the commit-by-commit table in [README](../README.md) |
| Multi-GPU execution | Explicit ownership, ghosts, reservations and partition policies; three-A100 experiments, exchange studies, static priors and shadow-mode feedback. | `37ef932`, `c6eca4a` |
| MOBIL model | IDM-based lane-change incentives and safety; selectable model, frozen on/off experiment and reference-check runner. | `751f3ab` |
| Research documentation | Findings, limitations, evidence locations and historical commit references consolidated. | `621feaf` |
| Full RL option | Common launcher for base/MOBIL/full RL; isolated pinned upstream dynamics with acceleration offsets and 3-second lateral maneuvers, source hashes and smoke tests. | `c5ec56e` |

### Findings and evidence

**Multi-GPU:** historical SF, 98,304 initially active vehicles, 60 steps, three A100
SXM4 GPUs on one NVLink host: exchange optimization reduced runtime from 187.432
to 154.626 ms (17.5%). Separately, boundary-aware versus paper-balanced mapping
reduced ghost records from 350 to 104 (70.3%) and wire volume from 20.128 to 6.693 MB;
runtime changed from 154.626 to 152.588 ms (about 1.3%, uncertain). The communication
reduction is not a demonstrated proportional runtime gain. Study sources:
[exchange study](../research/multigpu/exchange_study/README.md) and
[cost policies](../research/multigpu/cost_policies/README.md).

**Shadow adaptation:** 12 windows over four demand cases. Reactive maps improved
raw replay time by 9.38% on average; the simple causal forecast improved it by
3.86%. Recurring prototype costs, even excluding topology startup, made these
9.74% and 17.43% slower respectively. No live ownership migration was applied.
These previously inspected cases are exploratory, not fresh held-out evidence.
Source: [shadow study](../research/multigpu/shadow_study/README.md).
Local evidence: `artifacts/shadow-study-20261104/` and
`reports/shadow-study-20261104/`.

**MOBIL candidate:** Berkeley replay with 8,192 initially active vehicles,
600 simulated seconds: median runtime 6,815.24 ms without MOBIL versus
12,909.6 ms with MOBIL, across three repeats. MOBIL made 44 lane changes;
completed vehicles were 866 versus 870. These are model-cost measurements,
not allocation gains. The full 2,400-step reference comparison failed at vehicle
ID 7341; the first differing step/fields and cause remain unknown. The candidate
has not been promoted to a validated replacement baseline.
Source: [baseline protocol](../research/multigpu/mobil_baseline/README.md).
Local evidence: `artifacts/mobil-baseline-20261118-local/`.

**RL integration:** five launcher/source tests passed. Local synthetic Jetson
108-second runs recorded 45 freeway lane-change starts and 81 signal-network
starts; the latter recorded 42 crossings and zero reported stop-line violations,
conflict-zone overlaps or list overflows. Sampled actions included longitudinal
acceleration offsets and in-progress lateral maneuvers. The small base/MOBIL
fixture passed its invariants but induced no lane changes.
Evidence: `artifacts/rl-integration-20261202/validation.json`.
Scope and reproduction: [traffic models](TRAFFIC_MODELS.md).

The RL backend includes upstream physics/intersection differences and is not a
matched-physics lane-policy ablation. It is not integrated into resident multi-GPU
exchange. Small smoke tests do not establish full Berkeley safety or performance.
The pinned upstream snapshot has no license file; attribution is preserved and
its contents are not relicensed under this repository's MIT license.

### Next steps, in order

1. **Diagnose the MOBIL reference mismatch.** Record the first differing timestep,
   vehicle fields and stage. Distinguish arithmetic/bookkeeping differences from
   physical behavior differences before changing any tolerance. Repeat long-horizon
   checks before promoting the model baseline.
2. **Validate full RL behavior on larger scenarios.** Exercise maneuver completion,
   aborts, dual-lane occupancy, receiving space and intersections; record active,
   stopped, pending and completed populations. Keep results separate from the
   physical-junction backend unless model semantics are deliberately reconciled.
3. **Choose and freeze the model for allocation experiments.** Hold physics,
   routes, demand, timestep and validation rules constant across policies. Validate
   physical-device ownership/ghost exchange for any newly enabled model; RL requires
   an explicit state/dependency integration before multi-GPU comparisons.
4. **Reduce measured adaptation overhead.** Cache topology and measure a lightweight
   observer, partition construction, migration and synchronization independently.
   Compare fixed boundary-aware maps with a cheap reactive rule on the same backend.
5. **Re-test the allocation opportunity on independent workloads.** Use separate
   calibration and held-out demand/networks, repeated timings and complete runtime.
   Charge all switching costs and test useful retention horizons. Proceed to a
   learned forecast only if there is repeatable net opportunity beyond the reactive
   baseline; learning or publication-level gains are not established yet.

No new paid cloud runs are authorized or launched by this documentation checkpoint.

### Entry template

For subsequent entries, record: date; source commit(s); question; changes; frozen
inputs/seeds/hardware; commands and artifact paths; tests; numeric results;
limitations/failures; decision; next action. Label planned work separately from
completed measurements.
