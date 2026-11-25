#!/usr/bin/env python3
"""Check every MOBIL timestep over the timed horizon against serial reference."""
import argparse,hashlib,json,os,subprocess
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args();root=a.run.resolve()
c=json.loads((root/'configuration.json').read_text());binary=root/'build/resident'
if hashlib.sha256(binary.read_bytes()).hexdigest()!=c['binary_sha256']:raise RuntimeError('Binary hash mismatch')
env={k:v for k,v in os.environ.items() if not k.startswith('LPSIM_')};env.update(c['environment']);env['LPSIM_MOBIL']='1'
i=root/'inputs';out=root/'full-horizon-reference'
cmd=[str(binary),str(i/'model.txt'),str(i/'snapshot.bin'),str(i/'owners.txt'),'2400',str(out),'1','1','barrier','0']
try:
    with (root/'full-horizon-reference.log').open('w') as log:subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=1800)
except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
    failure={'passed':False,'status':'failed','attempted_steps':2400,'command':cmd,'error':(root/'full-horizon-reference.log').read_text(),'first_failed_step':None}
    (root/'full-horizon-validation.json').write_text(json.dumps(failure,indent=2)+'\n')
    raise
digest=hashlib.sha256((out/'final.bin').read_bytes()).hexdigest();rows=json.loads((root/'timings.json').read_text())
if any(r['final_sha256']!=digest for r in rows if r['enabled']==1):raise RuntimeError('Full-reference/timing final states differ')
receipt={'passed':True,'steps':2400,'command':cmd,'final_sha256':digest,'metrics':json.loads((out/'metrics.json').read_text())}
(root/'full-horizon-validation.json').write_text(json.dumps(receipt,indent=2)+'\n');print('PASS: 2,400 exact MOBIL timestep comparisons; timed final hashes match')
