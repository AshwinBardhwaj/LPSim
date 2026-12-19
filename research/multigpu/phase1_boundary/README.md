# Phase 1: make exchange cost scale with boundary traffic

Started 2026-12-18. **Implemented and CPU-tested; not yet compiled with nvcc or run
on GPUs.** No speedup, correctness-on-GPU or cost-model result exists yet.

Goal: test whether, once the multi-GPU exchange is GPU-resident, per-step exchange
time grows with boundary traffic (ghost refreshes, ownership migrations,
reservations) and the fixed per-step term is small. That is the precondition for
traffic-aware priors and demand-driven allocation to matter. Scope is multi-GPU
only; no single-GPU result is part of this study.

## What the baseline contains

The baseline is base LPSim's simulation structure plus **our traffic-model features
only**. It contains **none of our performance optimizations**.

| Included (model features) | Source |
|---|---|
| Physical junctions: stop lines, lane-to-lane connectors, conflict arbitration, receiving-space reservations, protected lefts, right-on-red with safety checks | `src/simulator/scalable_junction_simulator.cu` (feature introduced in `e57a562`) |
| Fixed-time 72 s signal plan (through 20+3+1 s, left 8+3+1 s per axis) | same file, `indication()` / `clearance()` |
| IDM car following with physical spacing (4.5 m vehicle + 2 m gap) | same file, `advance()` arithmetic copied verbatim |
| Parallel per-junction arbitration with deterministic priority (green first, then stable vehicle ID) | same file, `admitJunctionRequest()` called unchanged |
| MOBIL lane changing (optional, `LPSIM_MOBIL=1`): IDM incentives, politeness 0.3, safe braking 4 m/s², threshold 0.2, 20 m junction margin, one change per road per step | `src/simulator/mobil.cuh`, incentive and commit code unchanged |

| Used for neighbour lookups | Why |
|---|---|
| LPSim-style **lane map**: each visible lane and owned connector is a row of 1 m cells holding the vehicle's slot; cleared and re-scattered each step | Base LPSim's own mechanism (`laneMap` in `src/simulator/cuda_traffic_sim.cu`). Without it the feature code scans every vehicle for every vehicle (O(n²)) |
| Per-lane **stop-line cell** for junction requests (one request per incoming lane, ordered by pass then stable ID) | Same lane-map idea applied to the stop line; reproduces the visiting order of the original full request scan |

| **Excluded** (our optimizations on top of LPSim) | Commit that introduced it |
|---|---|
| Motion-context connector/availability indexes | `4ab1d4e` |
| Junction request sort/index | `c3fdb91` |
| Comparator lane-leader sort / radix (CUB) leader keys | `80ba153` / `4379029` |
| Compact hot motion state | `89cb7c2` |
| Lane-layout reordering, memory policies, regional caches | `a8de4d3`, `3c1b5b1` |
| Request gating, multi-rate stepping | `8a31602` |
| Incremental leader maintenance | `37ef932` |
| Sorted slot-view rebuild after each exchange | resident ablation (`LPSIM_SLOT_REBUILD`) |
| MOBIL's sorted lane order (`mobil::Engine`) | replaced by lane-map neighbours |

`baseline.cu` refuses to start if any optimization switch is set
(`LPSIM_LEADER_INDEX`, `LPSIM_LEADER_SORT`, `LPSIM_COMPACT_MOTION`,
`LPSIM_MOTION_CONTEXT`, `LPSIM_JUNCTION_REQUEST_INDEX`, `LPSIM_INDEX_POLICY`,
`LPSIM_SLOT_REBUILD`, `LPSIM_EXCHANGE_MODE`), and `test_phase1.py` fails if baseline
sources reference any of them. The optimization headers are still *compiled in*
because the feature source includes them; they are never called.

Multi-GPU structure (the thing Phase 1 measures):

- Whole-junction ownership. A road vehicle belongs to the owner of the road's
  downstream junction and is ghosted to the upstream junction's owner.
- Per-GPU vehicle slots with a stable-ID lookup. Kernels launch over local slots,
  not over the global population.
- GPU-resident exchange from `gpu_resident_exchange/` (`slots.cuh`, reused
  unchanged): device-side message counts, epoch-checked envelopes, peer reads of
  the sender's outbox, no count readback to the CPU. There are two schedules:
  `barrier` (host barrier after each phase) and `neighbor` (CUDA events only between
  ranks that share a boundary, with interior spawn overlapping the reservation exchange).
- Exchange phases per step: post-motion state (0), reservations, post-spawn state
  (1), and post-MOBIL state (2, MOBIL only). Messages carry the full 428-byte Car record.
- Ranks 1 to 8 on one node with CUDA peer access. `LPSIM_LOGICAL=1` puts every rank on
  device 0 for correctness checks only.

## How the baseline physics is produced and checked

`generate_physics.py` copies `advance()`, `summarizeJunctions()` and MOBIL's
`propose()` from the feature source and replaces only the neighbour scans with
lane-map calls and the tie-breaks with stable IDs. Each replacement must match
exactly once, so a change to the feature source stops generation. The test suite
reverses the replacements and requires byte-identical source.

| Check | Where | Status |
|---|---|---|
| Lane-map lookups equal brute force (leader, connector rear and ties, availability, MOBIL front/back incl. equal positions, junction order) | `lanemap_host_test.cpp` | **Pass** (≈990k randomized cases, CPU) |
| Generated kernels differ from feature code only in lookups/IDs; no all-vehicle loops remain | `test_phase1.py` | **Pass** |
| No optimization referenced by baseline sources; switches refused | `test_phase1.py` | **Pass** |
| Host-side CUDA syntax of `baseline.cu` with CUDA 12.4 headers | clang, see below | **Pass** |
| Device compilation | `build.sh` with nvcc | Not run (no nvcc here) |
| Exact equality with the brute-force oracle every step, on GPUs | `VERIFY=1` | Not run |

The oracle in `baseline.cu` is the original feature pipeline on one device with
dense global storage: `advance()` with all-vehicle scans, full-scan
`arbitrateJunctions()`, and the serial `mobil::reference()`. It is O(n²), so
`run_matrix.py` uses it only up to `--oracle-limit` vehicles (default 20,000). Larger
cases are checked for unique authority, exact ghost membership and physical
invariants every step (`VERIFY=2`). Final states must also be identical across all
maps, schedules and GPU counts, because the physics does not depend on the partition.

## Measurements recorded

Timing runs record only the full wall time (`metrics.json`). Trace runs
(`LPSIM_PHASE1_TRACE=1`) record:

- `stages.csv`: per step, rank and stage, the CUDA-event time. Stages are lanemap,
  motion, pack0, pull0, junction, reservation_pack, reservation_pull, spawn, pack1,
  pull1, mobil_lanemap, mobil, pack2 and pull2. Pull stages include waiting for
  neighbours. In barrier mode, host-barrier idle time is counted in the stage after
  the barrier.
- `exchange.csv`: messages and ownership migrations for each (step, phase, source,
  destination).
- `membership.csv`: per (step, rank), owned, ghost, owned-active and owned-pending
  vehicles.

Counters run after each step's last event, outside every stage interval.

## Cost model and exit criterion

`cost_model.py` fits, over all traced steps of all maps and GPU counts:

    exchange_ms = a + b·boundary_records + c·migrations + d·reservation_keys
    step_ms     = … + e·max_owned_active + f·max_slots

Confidence intervals resample whole runs. Phase 1 passes when exchange R² ≥ 0.8
and the fixed share (a / mean exchange time) is ≤ 0.5. These thresholds are command-line
defaults. Change them **before** looking at data if you want different ones.

The model can separate fixed cost from boundary cost only if runs differ widely in
boundary size at similar load. `make_maps.py` provides that range. On the Berkeley
model (1,672 junctions), cut lanes range from 124 (`grow`) to 1,940 (`blocks`),
3,021 (`random`) and 3,714 (`round_robin`) at two ranks, all with equal junction
counts.

## Run it on a multi-GPU host

```bash
# from the repository root, on a machine with nvcc and >= 2 peer-capable GPUs
bash research/multigpu/phase1_boundary/build.sh /tmp/p1-build sm_80
python3 research/multigpu/phase1_boundary/make_maps.py MODEL /tmp/p1-maps --ranks 2 3 4 8
python3 research/multigpu/phase1_boundary/run_matrix.py --binary /tmp/p1-build/baseline \
    --model MODEL --snapshot SNAPSHOT --output /tmp/p1-runs-3gpu --steps 240 \
    --map grow_3=/tmp/p1-maps/grow_3.txt --map blocks_3=/tmp/p1-maps/blocks_3.txt \
    --map random_3=/tmp/p1-maps/random_3.txt --map round_robin_3=/tmp/p1-maps/round_robin_3.txt
python3 research/multigpu/phase1_boundary/cost_model.py /tmp/p1-runs-* --output /tmp/p1-model
```

Add `LPSIM_MOBIL=1` to the environment for the MOBIL baseline. Earlier paper or
boundary-aware maps can be passed as additional `--map NAME=PATH` entries. To
validate on a single GPU (such as the Jetson) first, add `--logical` to
`run_matrix.py`. That runs verification and traces only, never timing.

The snapshot format is the existing research snapshot (`int n`, `float t`, `n` Car
records), for example the Berkeley 8,192 and SF 98,304 snapshots from earlier
studies. Those artifacts live outside Git.

## Development checks without a GPU

```bash
python3 -m unittest discover -s research/multigpu/phase1_boundary -p 'test_*.py' -v
```

Host-side CUDA syntax check with clang. It needs CUDA 12.4 headers, for example
from the `nvidia-cuda-runtime-cu12`, `nvidia-cuda-cccl-cu12` and
`nvidia-cuda-nvcc-cu12` wheels merged into `CUDA/include`:

```bash
clang++ -x cuda --cuda-host-only -fsyntax-only --cuda-path=CUDA -nocudalib -std=c++17 \
    -Xclang -target-sdk-version=12.4 -D_VSTD=std research/multigpu/phase1_boundary/baseline.cu
```

## Known limitations

- Not compiled with nvcc and not run on a GPU. The first GPU step is `VERIFY=1`
  on Berkeley 8,192 with `--logical`, then on physical GPUs.
- The lane map assumes vehicles in one lane are at least 1 m apart. This follows
  from the 6.5 m spacing invariant. A violation is reported as an error, never
  resolved silently.
- The feature junction summary arrays are still network-sized on every rank and
  cleared every step. That is a fixed term the cost model will expose.
- Messages carry full Car records (436 bytes with header). Payload compression is
  deliberately left out, so the first measurement isolates the transport.
- CUDA peer access within one node only. Multi-node transport (NVSHMEM/NCCL) is a
  later phase.
