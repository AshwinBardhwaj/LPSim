import importlib.util
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('traffic_model',ROOT/'tools/traffic_model.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
class TrafficModelTests(unittest.TestCase):
    def args(self,**changes):
        d=dict(model='rl',network=None,scenario=None,binary=Path('/tmp/example'),vehicles=10,start_hour=5.,end_hour=5.1);d.update(changes);return SimpleNamespace(**d)
    def test_static_horizon_compatibility(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'src/simulator').mkdir(parents=True)
            cli=root/'src/simulator/cli_runner.cpp';sim=root/'src/simulator/traffic_simulator.cpp'
            cli.write_text('#include <string>\nrerouteIncrementMins = int(totalMinsSimulation);')
            sim.write_text('float currentBatchEndTimeSecs = startTimeSecs + (increment_index + 1) * rerouteIncrementMins * 60;')
            module.apply_compatibility(root)
            self.assertIn('std::ceil(totalMinsSimulation)',cli.read_text())
            self.assertIn('std::min(endTimeSecs,',sim.read_text())
            with self.assertRaises(ValueError):module.apply_compatibility(root)
    def test_pinned_sources(self):
        self.assertEqual(module.verify_vendor()['revision'],'c8823b9600fc3a6401498d6dce0f221ef8f88b6c')
    def test_full_rl_not_lateral_only_and_no_inherited_rule(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name in ['nodes.csv','edges.csv','od_demand.csv']:(root/name).write_text('fixture\n')
            with patch.dict(os.environ,{'LPSIM_LC_RULE':'1','LPSIM_MOBIL':'1'}):
                env,config,cmd,inputs=module.run_config(self.args(network=root))
            self.assertNotIn('LPSIM_LC_RULE',env);self.assertNotIn('LPSIM_MOBIL',env)
            self.assertIn('RL_LANE_CHANGE=true',config);self.assertIn('TIME_STEP=0.1',config)
            self.assertEqual(len(inputs),3)
    def test_models_require_correct_inputs(self):
        for model in ['base','mobil','rl']:
            with self.assertRaises(ValueError):module.run_config(self.args(model=model))
    def test_base_mobil_differ_only_by_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);model=root/'model.txt';model.write_text('fixture');scenario=root/'scenario.txt';scenario.write_text(f'{model} 1 30 .25 0\n')
            base=module.run_config(self.args(model='base',scenario=scenario));mobil=module.run_config(self.args(model='mobil',scenario=scenario))
            self.assertEqual(base[1:],mobil[1:]);self.assertEqual(base[0]['LPSIM_MOBIL'],'0');self.assertEqual(mobil[0]['LPSIM_MOBIL'],'1')
if __name__=='__main__':unittest.main()
