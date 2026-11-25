#!/usr/bin/env python3
"""Freeze and measure a single-device MOBIL model reference; no cloud launches."""
import argparse, hashlib, json, os, random, shutil, statistics, struct, subprocess
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p, obj): p.write_text(json.dumps(obj, indent=2)+'\n')
def population(p):
    data=p.read_bytes(); n,t=struct.unpack_from('<if',data); counts=[0]*4; stopped=0
    for i in range(n):
        v=struct.unpack_from('<102i5f',data,8+i*428); counts[v[0]]+=1
        stopped+=int(v[0]==1 and v[104]<.5)
    return dict(requested=n,time_s=t,pending=counts[0],road_stopped=stopped,
                road_moving=counts[1]-stopped,connector=counts[2],completed=counts[3])
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--prepared-build',type=Path);a=ap.parse_args()
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False); commands=[]
    def run(cmd, name, env=None):
        commands.append(dict(name=name,argv=list(map(str,cmd))))
        save(out/'commands.json',commands)
        with (out/(name+'.log')).open('w') as log:
            subprocess.run(list(map(str,cmd)),cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=1800)
    build=out/'build'
    if a.prepared_build:
        source=a.prepared_build.resolve()
        manifest=json.loads((source/'manifest.json').read_text())
        for name,digest in manifest.items():
            if sha(source/name)!=digest: raise RuntimeError('Prepared source hash mismatch: '+name)
        shutil.copytree(source,build)
        save(out/'prepared-build.json',dict(path=str(source),binary_sha256=sha(source/'resident')))
    else:
        run(['python3',ROOT/'research/multigpu/gpu_resident_exchange/prepare.py',build],'freeze')
        run(['/usr/local/cuda/bin/nvcc','-O3','--use_fast_math','-lineinfo','-std=c++17','-arch=sm_87','-Xcompiler','-pthread',build/'study/resident.cu','-o',build/'resident'],'compile')
    shutil.copy2(__file__,out/'runner.py')
    inp=out/'inputs';inp.mkdir()
    base=ROOT/'artifacts/exchange-study-20261029/inputs'
    for source,name in [(base/'models/berkeley_junction_study/model.txt','model.txt'),(base/'berkeley_8192/snapshot.bin','snapshot.bin'),(base/'berkeley_8192/geography_1.txt','owners.txt')]: shutil.copy2(source,inp/name)
    env={k:v for k,v in os.environ.items() if not k.startswith('LPSIM_')}
    env.update(LPSIM_SLOT_REBUILD='0',LPSIM_MOBIL_POLITENESS='0.3',LPSIM_MOBIL_SAFE_BRAKING='4',LPSIM_MOBIL_THRESHOLD='0.2',LPSIM_MOBIL_JUNCTION_MARGIN='20')
    receipt=dict(source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),runner_sha256=sha(Path(__file__)),binary_sha256=sha(build/'resident'),inputs={p.name:sha(p) for p in inp.iterdir()},initial=population(inp/'snapshot.bin'),environment={k:v for k,v in env.items() if k.startswith('LPSIM_')},dt=.25,horizon_s=600,device='local Jetson; not A100',schedule='barrier',repeats=3)
    save(out/'configuration.json',receipt)
    for name,cmd in [('hardware',['uname','-a']),('cuda',['/usr/local/cuda/bin/nvcc','--version']),('power',['nvpmodel','-q'])]:
        try: run(cmd,name)
        except (FileNotFoundError,subprocess.CalledProcessError): pass
    run(['python3',ROOT/'tests/test_mobil_integration.py','--binary',build/'resident','--output',out/'logical-validation','--logical'],'logical-validation',env)
    def sim(enabled,steps,verify,label):
        e=dict(env,LPSIM_MOBIL=str(enabled));dest=out/label
        run([build/'resident',inp/'model.txt',inp/'snapshot.bin',inp/'owners.txt',steps,dest,1,verify,'barrier',0],label,e)
        return dict(enabled=enabled,label=label,metrics=json.loads((dest/'metrics.json').read_text()),final_sha256=sha(dest/'final.bin'),population=population(dest/'final.bin'))
    for enabled in (0,1):
        sim(enabled,120,1,f'checked-{enabled}')
        sim(enabled,120,0,f'warmup-{enabled}')
    jobs=[(enabled,rep) for enabled in (0,1) for rep in range(3)];random.Random(1811).shuffle(jobs);rows=[]
    for enabled,rep in jobs:
        rows.append(sim(enabled,2400,0,f'timed-{enabled}-{rep}'));save(out/'timings.json',rows)
    summary={}
    for enabled in (0,1):
        selected=[x for x in rows if x['enabled']==enabled]
        if len({x['final_sha256'] for x in selected})!=1: raise RuntimeError('Non-deterministic final state')
        summary[str(enabled)]={'median_wall_ms':statistics.median(x['metrics']['wall_ms'] for x in selected),'lane_changes':selected[0]['metrics']['mobil_changes'],'final_population':selected[0]['population'],'final_sha256':selected[0]['final_sha256']}
    summary['scope']='Single Jetson GPU; on/off is a model-cost ablation, not an allocation improvement. 120-step reference gate and final physical checks; no full-horizon oracle comparison.'
    save(out/'summary.json',summary);print(json.dumps(summary,indent=2))
if __name__=='__main__': main()
