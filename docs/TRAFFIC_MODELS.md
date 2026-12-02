# Selectable traffic models

Use `python3 tools/traffic_model.py build|run --model base|mobil|rl ...`.
All output directories must be new. The runner records binary/input/config hashes,
cleans inherited model-selection environment variables, captures a log, and records
failure instead of silently selecting a different policy.

| Option | Implementation | Input |
|---|---|---|
| `base` | Current physical-junction LPSim; no discretionary MOBIL changes | Physical-junction scenario |
| `mobil` | Same physical backend plus our MOBIL implementation | Same scenario |
| `rl` | Pinned upstream **full** RL integration, with its longitudinal and lateral dynamics | CSV network and OD demand |

## Full RL scope

Source: https://github.com/st03liuhao/gpu-accelerated-traffic-sim at
`c8823b9600fc3a6401498d6dce0f221ef8f88b6c`. Its supplied patch targets LPSim
`2fc388a4f638144e92f870f1acfa9f6e48c57ea5`. We apply that patch to an isolated
build-directory export of that commit. A small fail-closed host compatibility patch rounds static routing windows up and
clamps the final batch to the requested end time. This prevents the upstream
fractional-minute run from accidentally creating a second routing batch. No policy
or physics kernel is changed. No checkout/branch switch or overwrite of
our current simulator is involved. The upstream patch includes its exported policy
weights. `third_party/lcrl/UPSTREAM.json` hashes the vendored sources.

This preserves the upstream controller's three lateral actions and five IDM
acceleration offsets, 0.5-second decisions, 0.1-second physics, 3-second lateral
maneuvers, abort/continuation handling, dual-lane occupancy and safety checks.
The supplied full integration also changes vehicle lengths, driver traits,
intersection control, route/lane geometry and car-following parameters. The runner
uses the upstream training kinematics: a=1.5, b=2.0, T=1.2, s0=1.38.

**This is an optional full-model backend, not a drop-in matched-physics policy
comparison.** It is not yet integrated into our resident multi-GPU state/ghost
protocol. Do not claim RL-vs-MOBIL differences isolate lane-choice quality, or use
historical multi-GPU timings as the RL baseline. The earlier MOBIL full-horizon
reference mismatch also remains unresolved.

The abandoned lateral-only adapter is not included. The upstream learned
acceleration action is actually applied, and lateral maneuvers are not replaced
by instantaneous MOBIL commits.

## Build

Requires the existing LPSim CMake/CUDA, Qt/Boost and Pandana routing dependencies.
Use architecture 87 for Jetson, 80 for A100. Build the shared base/MOBIL binary once:

```bash
python3 tools/traffic_model.py build --model base --arch 87 --output build/models-physical
python3 tools/traffic_model.py build --model rl --arch 87 --output build/models-rl
```

The RL build uses the local Git object for the pinned LPSim base; shallow clones
may need to fetch it from AshwinBardhwaj/LPSim. No Modal job is launched.

## Run base or MOBIL

```bash
python3 tools/traffic_model.py run --model base \
  --binary build/models-physical/lpsim-physical \
  --scenario /absolute/path/scenario.txt --output artifacts/base-run
python3 tools/traffic_model.py run --model mobil \
  --binary build/models-physical/lpsim-physical \
  --scenario /absolute/path/scenario.txt --output artifacts/mobil-run
```

These scenarios use the format in `docs/PHYSICAL_JUNCTIONS.md`; their header names
the model file, vehicle count, horizon, timestep and controller. Relative model
paths are resolved against the repository root before changing working directory.

## Run full RL

Generate a small reproducible freeway network, or supply an existing compatible
CSV network containing `nodes.csv`, `edges.csv`, and `od_demand.csv`:

```bash
python3 third_party/lcrl/tools/make_fwy_network.py data/networks/rl_freeway \
  --vph 900 --ramp-vph 150 --hours .03 --seed 1
python3 tools/traffic_model.py run --model rl \
  --binary build/models-rl/bin/lpsim --network data/networks/rl_freeway \
  --vehicles 100 --start-hour 5 --end-hour 5.03 --output artifacts/rl-run
```

For intersection networks, first generate the upstream intersection tables:

```bash
python3 third_party/lcrl/tools/lpsim_intersections.py data/networks/YOUR_NETWORK
```

This preprocessing writes network sidecars. Review its lane/control heuristics
before interpreting a real city's behavior. See the vendored upstream
`docs/LPSIM_INTEGRATION.md` and `docs/INTERSECTIONS.md` for model semantics and
upstream-known limitations. Upstream performance and safety results are not
validation of our local build.

## Provenance and tests

`python3 tests/test_traffic_model.py` checks pinned-source integrity, full-RL config,
input requirements and removal of conflicting inherited model flags. Build/run
receipts and smoke-test results belong under `artifacts/`, not source control.
The upstream snapshot has no license file; its vendored files are attributed to
upstream and are not relicensed under this repository's MIT license.

### Local integration checks — December 2, 2026

- Five launcher/source-integrity tests passed. A fresh scripted source preparation
  matched the tested RL policy, kernels and patched host sources.
- Fresh base and MOBIL physical binaries ran the same four-vehicle fixture for 80
  steps, confirmed the requested enabled flag, and reported zero gap/conflict/state
  invariant failures. This fixture did not induce MOBIL changes; earlier MOBIL
  behavior tests and its known long-horizon reference limitation still apply.
- Full RL freeway smoke: 108 simulated seconds, 45 lane changes started, no aborts.
  Eleven sampled observations included longitudinal actions 2/3/4 (offsets
  0/+0.75/+1.5 m/s²) and one in-progress lateral maneuver.
- Full RL signal smoke: one intersection, 16 paths, 104 conflict entries;
  81 lane changes started, 42 crossings, and zero reported missed movements,
  stop-line violations, conflict-zone overlaps or near/far list overflows.
- These are small synthetic Jetson smoke tests, **not** full Berkeley validation,
  a calibrated behavior result, a speedup comparison, or multi-GPU RL support.
- Evidence: `artifacts/rl-integration-20261202/validation.json`, per-run hashes,
  sampled action CSVs, logs and build records. The initial failed upstream
  fractional-minute batch run and stale-binary attempts are retained explicitly;
  successful runs are `base-current`, `mobil-current`, `rl-fixed-smoke`, `rl-signal`.
