# LPSim: traffic-aware GPU simulation research

This fork studies how traffic state, network structure and demand can guide GPU
work and memory organization. It contains exactness-checked single-GPU
optimizations, multi-GPU partition/exchange experiments, and a new MOBIL
lane-changing model. Research authors: **Ashwin Bardhwaj, Alexander A.
Kurzhanskiy, and Hao Liu** (UC Berkeley / California PATH).

**Research status — November 25, 2026:** three-A100 experiments established
transport and workload-dependent partitioning benefits, but not a general net
benefit from learned or forecast-driven allocation. LPSim + MOBIL is the proposed
next model reference; its full-horizon serial comparison currently fails, so it
remains a **baseline candidate**, not a validated replacement. Historical
validated no-MOBIL checkpoints are preserved.

This fork: [AshwinBardhwaj/LPSim](https://github.com/AshwinBardhwaj/LPSim).
Commit links below identify implementations/checkpoints, not dates of every run.
Generated reports and raw artifacts remain local and are not bundled in Git.

Ongoing work and the ordered next steps are recorded in the
[research journal](docs/RESEARCH_JOURNAL.md), started December 11, 2026.
The current multi-GPU work is [Phase 1](research/multigpu/phase1_boundary/README.md):
a lane-map baseline with our model features but none of our optimizations, on
the GPU-resident exchange, to test whether exchange cost scales with boundary
traffic. It is implemented and CPU-tested but has not run on GPUs yet.

## Research changes and checkpoints

| Work | Implementation / finding | Commit |
|---|---|---|
| Matched baseline | Frozen inputs, traffic populations/actions, separate timing and Nsight samples; controllers and free-flow controls distinguished | [1082079](https://github.com/AshwinBardhwaj/LPSim/commit/1082079), [31b69cb](https://github.com/AshwinBardhwaj/LPSim/commit/31b69cb) |
| Controlled snapshots | Isolate movement, active population, inactive padding and storage order; speed alone is not a causal explanation of GPU cost | [a1ab82b](https://github.com/AshwinBardhwaj/LPSim/commit/a1ab82b), [8c0cc08](https://github.com/AshwinBardhwaj/LPSim/commit/8c0cc08) |
| Full Berkeley and scan audit | Enable scalable junction studies; relate source-level memory waits to receiving-space and connector scans | [80ba153](https://github.com/AshwinBardhwaj/LPSim/commit/80ba153) |
| Motion context indexes | Index connector vehicles and share queried movement availability from the correct pre-motion snapshot | [4ab1d4e](https://github.com/AshwinBardhwaj/LPSim/commit/4ab1d4e) |
| Junction request index | Group requests by junction while preserving priority; measure genuinely local arbitration work | [c3fdb91](https://github.com/AshwinBardhwaj/LPSim/commit/c3fdb91) |
| Scheduling opportunity | Oracle junction ordering, cooperative arbitration, common vehicle-task assignments and locality-preserving tiles; include construction/synchronization cost | [90bbb63](https://github.com/AshwinBardhwaj/LPSim/commit/90bbb63), [66497c5](https://github.com/AshwinBardhwaj/LPSim/commit/66497c5), [9cabdf5](https://github.com/AshwinBardhwaj/LPSim/commit/9cabdf5), [6f9d75e](https://github.com/AshwinBardhwaj/LPSim/commit/6f9d75e) |
| Index reconstruction | Stable radix keys and reusable scratch replace comparator-based leader reconstruction | [4379029](https://github.com/AshwinBardhwaj/LPSim/commit/4379029) |
| Hot-state storage | Compact frequently accessed motion state while preserving immutable routes | [89cb7c2](https://github.com/AshwinBardhwaj/LPSim/commit/89cb7c2) |
| Layout / memory policies | Physical lane reordering, persistent storage, selective caches and regional staging; maintenance costs can exceed access savings | [a8de4d3](https://github.com/AshwinBardhwaj/LPSim/commit/a8de4d3), [3c1b5b1](https://github.com/AshwinBardhwaj/LPSim/commit/3c1b5b1) |
| Gating / time horizons | Exact request gating, guarded multi-rate work, incremental indexes and regional/deferred execution investigations; no general prior-driven win established | [8a31602](https://github.com/AshwinBardhwaj/LPSim/commit/8a31602), [c6eca4a](https://github.com/AshwinBardhwaj/LPSim/commit/c6eca4a) |
| Partition correctness | Independent buffers, explicit ownership/ghost/reservation dependencies, fixed policies and reproducible A100 preflight | [37ef932](https://github.com/AshwinBardhwaj/LPSim/commit/37ef932) |
| Multi-GPU studies | Hardware probe, concurrent/local execution, paper-style partitions, exchange optimization, static priors and shadow-mode feedback | [c6eca4a](https://github.com/AshwinBardhwaj/LPSim/commit/c6eca4a) |
| Resident exchange | Persistent local/ghost slots, GPU-side message consumption, explicit epochs and neighbor dependencies; CUDA P2P, not NVSHMEM; physical validation outstanding for this newer backend | [c6eca4a](https://github.com/AshwinBardhwaj/LPSim/commit/c6eca4a) |
| Traffic / visualization | IDM-based MOBIL incentives and safety, deterministic road arbitration, vehicle-profile/playback tools, route audit and browser demos | [c6eca4a](https://github.com/AshwinBardhwaj/LPSim/commit/c6eca4a) |
| MOBIL reference candidate | Frozen source/input/binary hashes, on/off model-cost ablation, full-horizon validation runner and recorded mismatch | [751f3ab](https://github.com/AshwinBardhwaj/LPSim/commit/751f3ab) |

Physical-junction behavior includes approach stop lines, lane-to-lane connectors,
car following, conflict arbitration, receiving-space reservations and protected
left turns; right-on-red remains subject to safety/arbitration. See
[physical junctions](docs/PHYSICAL_JUNCTIONS.md), [parallel junctions](docs/PARALLEL_JUNCTIONS.md),
[MOBIL](docs/MOBIL.md), [vehicle profiles and playback](docs/VEHICLE_TYPES_AND_PLAYBACK.md),
and [active rerouting audit](docs/ACTIVE_REROUTING_AUDIT.md). Features belong to
specific backends: the legacy simulator, frozen research kernels and resident
prototype must not be treated as interchangeable executables.

## What the experiments show

- **Optimize measured work, not utilization percentages.** Indexed lookups and
  compact hot state address actual work/access costs. A high long-scoreboard
  fraction locates dependency waiting; it is not a wall-time decomposition or
  proof of memory-bandwidth saturation. Low occupancy and low eligible warps are
  distinct measurements.
- **Congestion does not uniquely determine cost.** Active population, queried
  movements, topology, storage order, inactive records and index maintenance all
  matter. A prior needs a mechanism with recoverable savings after its overhead.
- **Single-GPU allocation tests did not establish a robust net prior-driven
  advantage.** Reordering or queues can cost more than the imbalance they remove.
  These negative experiments are retained alongside successful implementation
  optimizations; do not compound gains from different workloads into one speedup.
- **Multi-GPU communication creates a measurable target.** Historical tests used
  three A100 SXM4 GPUs on one host with NVLink, not a multi-node cluster. In the SF
  98,304-initially-active, 60-step experiment, exchange optimization reduced
  runtime from **187.432 to 154.626 ms (17.5%)**. This is a backend improvement,
  not an allocation-policy gain.
- **Reducing ghosts is not the same as reducing runtime.** In that SF experiment,
  boundary-aware versus paper-balanced mapping reduced reported ghost records
  **350 → 104 (70.3%)** and wire bytes **20.128 → 6.693 MB (66.8%)**; runtime was
  **154.626 → 152.588 ms (~1.3%, uncertain)**. Ghosts are copies of neighboring
  vehicles required for local updates; they are distinct from ownership transfers.
- **Static selection has not justified forecasting yet.** In the longer prior
  study, measured-cost selection averaged **4.68% slower** and the prior selector
  **7.30% slower** than fixed boundary-aware mapping after charged costs; hindsight
  opportunity was **3.72%**. Policy winners depend on demand and workload.
- **Shadow feedback exposes opportunity but not net deployment gains.** Across
  12 windows/four demand cases, reactive maps reduced replay runtime **9.38%**
  and a simple causal forecast **3.86%**, before adaptation overhead. Even omitting
  topology startup, recurring prototype costs made them **9.74% and 17.43% slower**
  on average. With all charged costs, no window retained positive migration budget.
  Actual live migration was not implemented. The cases were previously inspected,
  so this is exploratory evidence, not fresh held-out confirmation.

Paper-style policies are documented implementations, not claimed bit-for-bit
reproductions of the paper: `paper_balanced` uses traffic-weighted multilevel
partitioning (PyMetis); `paper_community` uses Leiden communities plus geographic
clustering. Our static `boundary_aware` map weights estimated residents,
reservation traffic and transitions from routes/free-flow residence times.
It is **not a learned congestion model**, and can underestimate queue residency.
See [policy implementation](research/multigpu/cost_policies/policies.py),
[prior study](research/multigpu/prior_study/PROTOCOL.md), and
[shadow study](research/multigpu/shadow_study/README.md).

## LPSim + MOBIL: proposed new model reference

MOBIL is an actual simulation change, not an allocation policy. Future policy
comparisons should enable the same model on every candidate. Historical
no-MOBIL measurements remain separate. Enable explicitly with `LPSIM_MOBIL=1`;
the default remains off for historical reproduction.

| Berkeley local ablation | MOBIL off | MOBIL on |
|---|---:|---:|
| Median runtime, three repeats | 6.815 s | 12.910 s |
| Accepted lane changes | 0 | 44 |
| Completed vehicles | 866 | 870 |
| Final stopped road vehicles | 6,383 | 6,380 |

Scope: **one Jetson, 15 W, dynamic clocks**, 8,192 initially moving road vehicles,
600 simulated seconds from snapshot t=180 to t=780, dt=0.25 s, 72-second signals,
fixed resident/barrier backend. The 89.4% runtime increase measures model cost,
not allocator quality. The initialized demand is not calibrated Berkeley demand.

**Validation status:** 24 logical-partition fixtures passed 1,920 exact timesteps;
120-step Berkeley checks passed for each model; repeated final hashes matched
within each model. The full-horizon MOBIL comparison then failed with
`Reference mismatch ID 7341`. Its timestep/fields and root cause are not yet known.
Repeatability does not override this failure. Keep the old validated baseline;
label MOBIL work exploratory until resolved. No physical multi-GPU MOBIL timings
or new Nsight counters have been collected.

[Baseline configuration, commands and recorded outcome](research/multigpu/mobil_baseline/README.md).
MOBIL currently allows one change per road/step, excludes road ends by 20 m, and
requires connector compatibility with the planned next road and lane. These
restrictions and the extra lane-change state exchange matter for future profiling.

## Reproduction and artifacts

- [Research retention rules](docs/RESEARCH_RETENTION.md) and
  [milestone catalog](research/milestones/catalog.json): preserve original inputs,
  source/build hashes, seeds, timing scopes, correctness evidence and reports.
- `research/multigpu/`: committed protocols, generators, runners and analysis.
  [Study index](research/multigpu/README.md) distinguishes historical and current backends.
- `data/networks/`: network inputs. Large generated SF scaling files remain local;
  their [provenance](data/networks/sf_partial_local_scaling/provenance.json) and
  [generator](research/multigpu/local_scaling/prepare_network.py) are committed.
- `artifacts/` and `reports/`: ignored generated evidence, not deleted. A fresh clone
  needs the corresponding frozen input/source bundle for research reproduction.
  Some runners depend on the archived October 27 physics closure; Git alone is
  not a complete dataset distribution.
- Local report locations: `reports/prior-study-20261103/`,
  `reports/shadow-study-20261104/`, and
  `artifacts/mobil-baseline-20261118-local/REPORT.md`. Do not relaunch Modal jobs
  without a current budget and refreshed launch/billing record.

## Next steps

1. Retain the MOBIL candidate and its measurements; when validating it, capture
   the first differing timestep/fields for vehicle 7341 and isolate motion versus
   lane-change/reference discrepancies. Do not silently loosen comparison tolerances.
2. Establish matched physical **1/2/3-GPU MOBIL** correctness and fixed-map timing
   on the resident transport before claiming scaling or comparing policies.
3. Separate per-GPU motion, MOBIL index/proposal/commit, packing, transfer,
   membership maintenance and waiting; include the third lane-change exchange.
4. Keep topology cached and test lightweight observers and partition retention
   horizons against a reactive rule. Count construction, synchronization and actual
   migration costs; only pursue forecasts if they beat that rule on unseen demand.
5. Scale actual active populations and network size, preserve training/test splits,
   and report complete runtime plus communication and traffic outcomes. Higher
   occupancy, fewer ghosts, or a better predictor alone is not a speedup result.

## Inherited upstream interfaces and usage

The sections below retain upstream build, RL/UAM and visualization documentation.
They are not evidence that those interfaces or historical performance claims were
validated by this fork's traffic-allocation experiments. Use the research protocols
above for the modified physical-junction and multi-GPU backends.

<img width="1200" alt="LPSim Bay Area" src="https://github.com/Xuan-1998/LPSim/assets/58761221/1c41f659-aee0-4887-99e0-39b0133154ce">

---

## Key Features

| Feature | Description |
|---------|-------------|
| **Multi-GPU** | Graph-partitioned simulation across 1-8 GPUs with ghost-zone vehicle migration |
| **Large-scale** | 223K+ nodes, 540K+ edges in seconds on a single GPU |
| **Multi-modal** | Cars + UAM (urban air mobility) with vertiport queueing |
| **RL-ready** | Gymnasium environment wrapper for training dispatch/pricing policies |
| **LLM-ready** | Structured state API compatible with OpenAI/Anthropic tool-use |
| **Web Viz** | Browser-based 3D network visualization via deck.gl |

---

## Quick Start

```bash
# Clone and build
git clone https://github.com/AshwinBardhwaj/LPSim.git && cd LPSim
docker run -it --rm --gpus all -v "$PWD":/lpsim -w /lpsim yibo123/lpsim:cuda12.4 bash

# Inside container:
apt-get install -y cmake
mkdir build && cd build
cmake .. -DCMAKE_CUDA_ARCHITECTURES=80
make -j
cd .. && build/lpsim
```

### GPU architecture compatibility

Without an explicit architecture option, LPSim builds a portable CUDA binary.
CUDA 12.8+ includes native code for A100, L40/L40S, H100/H200, and B100/B200,
plus PTX fallbacks. Older toolkits retain PTX so Blackwell GPUs can use driver
JIT compilation. A machine-specific build can still use, for example,
`-DCMAKE_CUDA_ARCHITECTURES="90-real;90-virtual"`.

See [Portable NVIDIA GPU builds](docs/gpu-builds.md) for architecture profiles,
artifact inspection, and native/JIT validation commands.

## Web Visualizer

```bash
python3 viz/server.py --network data/networks/sf_bay_area
# Open http://localhost:8080
```

## Generate a Custom OpenStreetMap Network

With Python 3.9 or newer, install the optional network-generation dependencies,
then export a place directly to LPSim's current CSV schema:

```bash
pip install -e ".[network]"
python3 tools/generate_network.py \
    --place "Berkeley, California, USA" \
    --output data/networks/berkeley
```

For reproducible or offline conversion, pass an existing OSMnx GraphML file:

```bash
python3 tools/generate_network.py \
    --graphml berkeley.graphml \
    --output data/networks/berkeley
```

The exporter keeps the largest strongly connected component by default,
normalizes missing lane/speed attributes, reduces parallel OSM edges to the
fastest free-flow edge, and writes dense sequential node/edge identifiers.
Generate demand and optional GPU partitions with the existing tools below.

## Generate Synthetic Demand

```bash
python3 tools/generate_demand.py \
    --network data/networks/sf_bay_area \
    --num-trips 10000 --model poisson --seed 42
```

---

## Project Structure

```
src/
  simulator/     CUDA kernels + multi-GPU orchestration
  routing/       Contraction hierarchies shortest path
  io/            Network and demand CSV loaders
include/lpsim/  Public headers (vehicle, edge, intersection structs)
data/           Network data + configuration
tools/          Python utilities (demand gen, partitioner, profiler)
lpsim_env/      RL (Gymnasium) + LLM playground interfaces
viz/            Web-based traffic visualizer
tests/          Unit tests
```

---

## Historical upstream performance (not this fork’s benchmark)

| Scale | Vehicles | GPU Sim Time | Total Steps |
|-------|----------|-------------|-------------|
| Small | 5,000 | 15.5s | — |
| Large | 500,000 | 24.3s | 5.29 billion |

These inherited figures have different/unspecified workload scopes and do not establish a scaling law or an improvement from the research changes above.

| Metric | Value |
|--------|-------|
| Network | SF Bay Area: 223K nodes, 540K edges |
| Routing | 500K paths via CH in 2.4s (192 threads) |
| GPU Memory | ~2.4 GB for full network |

## Live Demo

[**Open the interactive network visualizer →**](https://xuan-1998.github.io/LPSim/)

---

## LLM Integration

```python
from lpsim_env.llm_interface import LPSimPlayground, TOOL_DEFINITION

playground = LPSimPlayground(network="sf_bay_area", num_trips=5000)
state = playground.get_state()
print(state.to_prompt_context())  # Natural language for LLM context

# Use TOOL_DEFINITION with OpenAI/Anthropic function calling
```

## RL Environment

```python
from lpsim_env import LPSimEnv

env = LPSimEnv(network_path="data/networks/sf_bay_area", reward_type="travel_time")
obs, info = env.reset()
obs, reward, done, trunc, info = env.step(action)
```

---

## Citing LPSim

If LPSim contributes to your work, please cite the relevant paper(s):

**Multi-GPU Traffic Simulation (Transportation Research Part C, 2024)**
> Jiang, X., Sengupta, R., Demmel, J., & Williams, S. (2024). *Large scale multi-GPU based parallel traffic simulation for accelerated traffic assignment and propagation.* Transportation Research Part C: Emerging Technologies, 169, 104873. [link](https://www.sciencedirect.com/science/article/pii/S0968090X24003942)

**Deep RL for Ride-Hailing Dispatch (ICML 2026)**
> Tang, Y., Cui, K., Park, J. H., Zhao, Y., Jiang, X.†, He, H., Zhuang, D., Wang, S., Yu, J., Koutsopoulos, H., & Zhao, J. (2026). *RAST-MoE-RL: A Regime-Aware Spatio-Temporal MoE Framework for Deep Reinforcement Learning in Ride-Hailing.* International Conference on Machine Learning (ICML). [arXiv:2512.13727](https://arxiv.org/abs/2512.13727)
>
> † Corresponding author

**Urban Air Mobility Integration (Journal of Air Transportation, 2023)**
> Jiang, X., Tang, Y., Cao, J., Bulusu, V., Yang, H., Peng, X., Zheng, Y., Zhao, J., & Sengupta, R. (2023). *Simulating Integration of Urban Air Mobility into Existing Transportation Systems: Survey.* Journal of Air Transportation, 32(3), 97-107. [link](https://arc.aiaa.org/doi/10.2514/1.D0431)

**Time-Driven Simulation Framework (ACM SIGSIM, 2024)**
> Jiang, X. (2024). *Designing a Time-Driven Simulation Framework for Large-Scale Networks.* Proceedings of the 38th ACM SIGSIM Conference on Principles of Advanced Discrete Simulation (PADS).

---

## License

MIT

## Choose base LPSim, MOBIL, or full RL

[`tools/traffic_model.py`](tools/traffic_model.py) provides explicit `base`, `mobil`,
and `rl` build/run options. The RL option integrates the pinned full controller
from [st03liuhao/gpu-accelerated-traffic-sim](https://github.com/st03liuhao/gpu-accelerated-traffic-sim),
including acceleration offsets and timed lateral maneuvers. It builds the upstream
patch in isolation; base/MOBIL retain our physical-junction backend.

These backends have different intersection and motion semantics and input schemas;
this is not yet a matched-physics or multi-GPU RL comparison. See
[traffic model setup and scope](docs/TRAFFIC_MODELS.md) for commands and provenance.
