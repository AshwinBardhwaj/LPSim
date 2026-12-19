"""CPU-side checks for the Phase 1 baseline. Run: python3 -m unittest test_phase1 -v"""
import csv
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parent


def module(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f'{name}.py')
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


generate = module('generate_physics')
maps = module('make_maps')
matrix = module('run_matrix')
cost = module('cost_model')


def strip_comments(text):
    text = re.sub(r'/\*.*?\*/', '', text, flags=re.S)
    return re.sub(r'//[^\n]*', '', text)


class GeneratedPhysics(unittest.TestCase):
    def test_committed_file_is_current(self):
        self.assertEqual((HERE / 'generated_physics.cuh').read_text(), generate.generate())

    def test_advance_differs_only_in_neighbour_lookups(self):
        sim = generate.SIMULATOR.read_text()
        restored = generate.advance(sim)
        for old, new in [(generate.ADVANCE_SIGNATURE, generate.ADVANCE_LANEMAP_SIGNATURE),
                         (generate.OPEN_SCAN, generate.OPEN_LANEMAP),
                         (generate.LEADER_SCAN, generate.LEADER_LANEMAP),
                         (generate.CONNECTOR_SCAN, generate.CONNECTOR_LANEMAP),
                         (generate.CONNECTOR_TIE, generate.CONNECTOR_TIE_ID)]:
            restored = restored.replace(new, old)
        self.assertEqual(restored, generate.function(sim, 'advance'))

    def test_summary_and_mobil_differ_only_in_ids_and_neighbours(self):
        sim, mobil = generate.SIMULATOR.read_text(), generate.MOBIL.read_text()
        summary = generate.summarize(sim).replace('summarizeSlots(const int* ids,', 'summarizeJunctions(') \
            .replace('c.lanes[0],ids[i])', 'c.lanes[0],i)')
        self.assertEqual(summary, generate.function(sim, 'summarizeJunctions'))
        propose = generate.propose(mobil)
        for old, new in [(generate.PROPOSE_SIGNATURE, generate.PROPOSE_LANEMAP_SIGNATURE),
                         (generate.OLD_NEIGHBORS, generate.OLD_NEIGHBORS_LANEMAP),
                         (generate.NEW_NEIGHBORS, generate.NEW_NEIGHBORS_LANEMAP)]:
            propose = propose.replace(new, old)
        self.assertEqual(propose, generate.function(mobil, 'propose'))

    def test_no_all_vehicle_scans_remain(self):
        text = (HERE / 'generated_physics.cuh').read_text()
        self.assertNotIn('for(int j=0;j<n;++j)', text)
        self.assertNotIn('leaders', text)
        self.assertNotIn('connectorHead', text)

    def test_source_drift_fails_closed(self):
        with self.assertRaises(ValueError):
            generate.replace_once('scan scan', 'scan', 'map')


class NoOptimizations(unittest.TestCase):
    FORBIDDEN = ['LeaderIndex', 'leaderIndex', 'makeLeaderKeys', 'DeviceRadixSort', 'cub::', 'thrust::sort',
                 'CompactState', 'extractCompact', 'advanceCompact', 'MotionContext', 'JunctionRequestIndex',
                 'arbitrateIndexedJunctions', 'makeJunctionRequestKeys', 'IncrementalLeaders', 'rebuildView',
                 'gatherSlotView', 'installSlotView', 'makeSlotRequestKeys', 'SlotLaneLess', 'StableSlotLess',
                 'mobil::Engine', 'Partition', 'Transport', 'requestIndex', '.build(']

    def test_baseline_sources_never_reference_optimizations(self):
        for name in ('baseline.cu', 'lanemap.cuh', 'generated_physics.cuh'):
            code = strip_comments((HERE / name).read_text())
            for token in self.FORBIDDEN:
                self.assertNotIn(token, code, f'{name} uses {token}')

    def test_optimization_environment_is_refused(self):
        code = (HERE / 'baseline.cu').read_text()
        for name in matrix.OPTIMIZATION_ENV:
            self.assertIn(f'"{name}"', code)


@unittest.skipUnless(shutil.which('c++'), 'no host C++ compiler')
class LaneMapHost(unittest.TestCase):
    def test_lanemap_matches_brute_force(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / 'lanemap'
            subprocess.run(['c++', '-std=c++17', '-O2', str(HERE / 'lanemap_host_test.cpp'), '-o', str(binary)],
                           check=True)
            result = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('PASS lanemap', result.stdout)


def tiny_model(path):
    # Ring of 8 junctions plus chords; roads: from to lanes length speed.
    roads = [(j, (j + 1) % 8, 2) for j in range(8)] + [((j + 1) % 8, j, 1) for j in range(8)] + [(0, 4, 1), (2, 6, 1)]
    lines = [f'{len(roads)} 0 8'] + [f'{f} {t} {l} 100 13.9' for f, t, l in roads]
    path.write_text('\n'.join(lines) + '\nSPARSE 0\n')


class Maps(unittest.TestCase):
    def test_policies_are_valid_balanced_and_ordered_by_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / 'model.txt'
            tiny_model(model)
            nj, roads = maps.read_model(model)
            stats = {}
            for name in ('grow', 'blocks', 'random', 'round_robin'):
                owner = maps.policy(name, nj, roads, 2, 7)
                self.assertEqual(len(owner), nj)
                self.assertEqual(sorted(set(owner)), [0, 1])
                self.assertEqual(maps.policy(name, nj, roads, 2, 7), owner)   # deterministic
                stats[name] = maps.summary(owner, roads, 2)
                self.assertLessEqual(stats[name]['junction_max_over_mean'], 1.25)
            self.assertLess(stats['grow']['cut_lanes'], stats['round_robin']['cut_lanes'])


class Matrix(unittest.TestCase):
    def test_plan_orders_verification_before_trace_and_shuffles_timing(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            snapshot = tmp / 'snapshot.bin'
            snapshot.write_bytes((100).to_bytes(4, 'little') + b'\0' * 4)
            for name in ('a', 'b'):
                (tmp / f'{name}.txt').write_text('0\n1\n0\n')
            args = type('Args', (), dict(snapshot=snapshot, oracle_limit=1000, schedules=['barrier', 'neighbor'],
                                         steps=60, verify_steps=30, logical=False, warmups=1, repeats=2, seed=1))
            runs = matrix.plan(args, {'a': tmp / 'a.txt', 'b': tmp / 'b.txt'})
            kinds = [r['kind'] for r in runs]
            self.assertEqual(kinds[:8], ['verify', 'trace'] * 4)
            self.assertEqual(kinds.count('timing'), 2 * 2 * 2)
            self.assertTrue(all(r['verify'] == 1 for r in runs if r['kind'] == 'verify'))
            self.assertTrue(all(r['ranks'] == 2 for r in runs))
            args.logical = True
            self.assertNotIn('timing', [r['kind'] for r in matrix.plan(args, {'a': tmp / 'a.txt'})])

    def test_environment_strips_optimizations(self):
        args = type('Args', (), dict(logical=False))
        import os
        os.environ['LPSIM_COMPACT_MOTION'] = '1'
        try:
            env = matrix.environment(args, {'trace': True})
        finally:
            del os.environ['LPSIM_COMPACT_MOTION']
        self.assertNotIn('LPSIM_COMPACT_MOTION', env)
        self.assertEqual(env['LPSIM_PHASE1_TRACE'], '1')


def synthetic_run(directory, records, migrations, active, fixed, per_record, per_migration, per_active):
    directory.mkdir()
    ranks = 2
    (directory / 'metrics.json').write_text(json.dumps({'ranks': ranks, 'schedule': 'neighbor', 'per_rank': [
        {'rank': r, 'slots': 1000, 'reservation_keys_out': 10} for r in range(ranks)]}))
    with open(directory / 'stages.csv', 'w', newline='') as s, open(directory / 'exchange.csv', 'w', newline='') as e, \
            open(directory / 'membership.csv', 'w', newline='') as m:
        stages, exchange, members = csv.writer(s), csv.writer(e), csv.writer(m)
        stages.writerow(['step', 'rank', 'stage', 'ms'])
        exchange.writerow(['step', 'phase', 'source', 'destination', 'messages', 'migrations'])
        members.writerow(['step', 'rank', 'owned', 'ghosts', 'owned_active', 'owned_pending'])
        for step, (rec, mig, act) in enumerate(zip(records, migrations, active)):
            exchange_ms = fixed + per_record * rec + per_migration * mig
            for rank in range(ranks):
                stages.writerow([step, rank, 'pull0', exchange_ms])
                stages.writerow([step, rank, 'motion', 0.1 + per_active * act])
                members.writerow([step, rank, act, 5, act, 0])
            exchange.writerow([step, 0, 0, 1, rec, mig])


class CostModel(unittest.TestCase):
    def test_recovers_known_linear_costs(self):
        import numpy as np
        rng = np.random.default_rng(3)
        with tempfile.TemporaryDirectory() as tmp:
            matrix_dir = Path(tmp) / 'matrix'
            matrix_dir.mkdir()
            runs = []
            for k, scale in enumerate((100, 1000, 5000, 20000)):
                label = f'000{k}-trace-m{k}-neighbor'
                records = (scale * (1 + 0.1 * rng.random(30))).astype(int)
                migrations = (records * (0.05 + 0.05 * rng.random(30))).astype(int)
                active = (3000 + 500 * rng.random(30)).astype(int)
                synthetic_run(matrix_dir / label, records, migrations, active, 0.2, 2e-4, 1e-3, 1e-5)
                runs.append({'kind': 'trace', 'status': 'pass', 'label': label, 'map': f'm{k}',
                             'schedule': 'neighbor', 'ranks': 2, 'steps': 30})
            (matrix_dir / 'receipt.json').write_text(json.dumps({'runs': runs}))
            rows = []
            for run in runs:
                rows.extend(cost.load_run(matrix_dir / run['label']))
            result = cost.fit(rows, 'exchange_ms', ['boundary_records', 'migrations'])
            self.assertAlmostEqual(result['intercept_ms'], 0.2, places=6)
            self.assertAlmostEqual(result['coefficients_ms_per_unit']['boundary_records'], 2e-4, places=8)
            self.assertAlmostEqual(result['coefficients_ms_per_unit']['migrations'], 1e-3, places=7)
            self.assertGreater(result['r2'], 0.999)
            out = Path(tmp) / 'report'
            import sys
            argv = sys.argv
            sys.argv = ['cost_model.py', str(matrix_dir), '--output', str(out), '--skip-steps', '0',
                        '--bootstrap', '50']
            try:
                cost.main()
            finally:
                sys.argv = argv
            report = json.loads((out / 'cost_model.json').read_text())
            self.assertTrue(report['phase1_exit_criterion_met'])
            self.assertEqual(report['runs'], 4)


if __name__ == '__main__':
    unittest.main()
