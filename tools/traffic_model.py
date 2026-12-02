#!/usr/bin/env python3
"""Build/run base LPSim, MOBIL, or the pinned full upstream RL controller.

RL has a separate full-dynamics backend; this does not claim matched physics.
"""
import argparse, hashlib, io, json, os, subprocess, tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
VENDOR=ROOT/'third_party/lcrl'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,obj): p.write_text(json.dumps(obj,indent=2)+'\n')
def checked(cmd,**kw): subprocess.run(list(map(str,cmd)),check=True,**kw)
def verify_vendor():
    meta=json.loads((VENDOR/'UPSTREAM.json').read_text())
    for name,digest in meta['files'].items():
        if sha(VENDOR/name)!=digest: raise RuntimeError('Upstream source changed: '+name)
    return meta

def apply_compatibility(source):
    # Preserve one routing batch for fractional-minute static horizons, and do
    # not simulate past the requested end time. Physics/policy kernels unchanged.
    edits=[('src/simulator/cli_runner.cpp','#include <string>','#include <string>\n#include <cmath>'),
           ('src/simulator/cli_runner.cpp','rerouteIncrementMins = int(totalMinsSimulation);','rerouteIncrementMins = std::max(1, int(std::ceil(totalMinsSimulation)));'),
           ('src/simulator/traffic_simulator.cpp','float currentBatchEndTimeSecs = startTimeSecs + (increment_index + 1) * rerouteIncrementMins * 60;','float currentBatchEndTimeSecs = std::min(endTimeSecs, startTimeSecs + (increment_index + 1) * rerouteIncrementMins * 60);')]
    for name,old,new in edits:
        p=source/name;text=p.read_text()
        if text.count(old)!=1: raise ValueError('Upstream compatibility contract changed: '+name)
        p.write_text(text.replace(old,new))

def prepare_rl(build):
    meta=verify_vendor();source=build/'source'
    if source.exists(): raise ValueError('Use a new build directory; existing sources are never overwritten')
    source.mkdir(parents=True)
    archive=subprocess.check_output(['git','archive',meta['lpsim_base']],cwd=ROOT)
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        for member in tar.getmembers():
            if not (source/member.name).resolve().is_relative_to(source): raise ValueError('Unsafe archive path')
            if member.issym() or member.islnk(): raise ValueError('Unexpected archive link')
        tar.extractall(source)
    # git apply from a nested checkout silently filters paths: apply from root instead.
    relative=source.relative_to(ROOT)
    checked(['git','apply','--check',f'--directory={relative}',VENDOR/'tools/patches/lpsim.patch'],cwd=ROOT)
    checked(['git','apply',f'--directory={relative}',VENDOR/'tools/patches/lpsim.patch'],cwd=ROOT)
    apply_compatibility(source)
    write(build/'source-manifest.json',{'upstream':meta,'files':{str(p.relative_to(source)):sha(p) for p in source.rglob('*') if p.is_file()}})
    return source

def run_config(args):
    env={k:v for k,v in os.environ.items() if not k.startswith(('LPSIM_','RL_LANE'))}
    env['QT_QPA_PLATFORM']='offscreen'
    if args.model=='rl':
        if not args.network or args.scenario: raise ValueError('rl requires --network (CSV + OD), not --scenario')
        if getattr(args,'rl_diagnostics',False): env['LPSIM_RL_DUMP']='1'
        network=args.network.resolve()
        for name in ['nodes.csv','edges.csv','od_demand.csv']:
            if not (network/name).is_file(): raise ValueError('Missing network input: '+name)
        if not (0<=args.start_hour<args.end_hour<=24): raise ValueError('Require 0 <= start-hour < end-hour <= 24')
        if args.vehicles<1: raise ValueError('vehicles must be positive')
        text=f'''[General]
GUI=false
USE_CPU=false
NETWORK_PATH={network}/
USE_JOHNSON_ROUTING=false
USE_SP_ROUTING=true
USE_PREV_PATHS=false
LIMIT_NUM_PEOPLE={args.vehicles}
ADD_RANDOM_PEOPLE=false
NUM_PASSES=1
TIME_STEP=0.1
START_HR={args.start_hour}
END_HR={args.end_hour}
OD_DEMAND_FILENAME=od_demand.csv
SHOW_BENCHMARKS=true
REROUTE_INCREMENT=0
NUM_GPUS=1
RL_LANE_CHANGE=true
a=1.5
b=2.0
T=1.2
s_0=1.38
'''
        return env,text,[str(args.binary.resolve())],{str(p.relative_to(network)):sha(p) for p in network.rglob('*.csv')}
    if not args.scenario or args.network: raise ValueError('base/mobil require --scenario (physical-junction format), not --network')
    scenario=args.scenario.resolve()
    # Resolve the model path now so changing the output working directory is safe.
    lines=scenario.read_text().splitlines();header=lines[0].split();model=Path(header[0])
    if not model.is_absolute():model=(ROOT/model).resolve()
    if not model.is_file(): raise ValueError('Scenario model not found: '+str(model))
    header[0]=str(model);lines[0]=' '.join(header)
    env['LPSIM_MOBIL']='1' if args.model=='mobil' else '0'
    return env,'\n'.join(lines)+'\n',[str(args.binary.resolve()),'scenario.txt'],{str(scenario):sha(scenario),str(model):sha(model)}

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    b=sub.add_parser('build');b.add_argument('--model',choices=['base','mobil','rl'],required=True);b.add_argument('--arch',choices=['80','87','89','90'],required=True);b.add_argument('--output',type=Path,required=True);b.add_argument('--jobs',type=int,default=2)
    r=sub.add_parser('run');r.add_argument('--model',choices=['base','mobil','rl'],required=True);r.add_argument('--binary',type=Path,required=True);r.add_argument('--output',type=Path,required=True);r.add_argument('--network',type=Path);r.add_argument('--scenario',type=Path);r.add_argument('--vehicles',type=int,default=1000);r.add_argument('--start-hour',type=float,default=5);r.add_argument('--end-hour',type=float,default=5.1);r.add_argument('--timeout',type=int,default=1800);r.add_argument('--rl-diagnostics',action='store_true',help='Save sampled full RL observations/actions; excludes timing claims')
    a=p.parse_args();out=a.output.resolve()
    if out.exists():p.error('Use a new output directory; existing runs/builds are never overwritten')
    if a.command=='build':
        if a.jobs<1:p.error('jobs must be positive')
        if not out.is_relative_to(ROOT):p.error('Build output must be inside the repository')
        out.mkdir(parents=True)
        if a.model=='rl':
            source=prepare_rl(out)
            checked(['cmake','-S',source,'-B',out/'bin','-DCMAKE_BUILD_TYPE=Release',f'-DCMAKE_CUDA_ARCHITECTURES={a.arch}','-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc'])
            checked(['cmake','--build',out/'bin','-j',a.jobs]);binary=out/'bin/lpsim'
        else:
            binary=out/'lpsim-physical'
            checked(['/usr/local/cuda/bin/nvcc','-O3','--use_fast_math','-lineinfo','-std=c++17',f'-arch=sm_{a.arch}',ROOT/'src/simulator/scalable_junction_simulator.cu','-o',binary])
        write(out/'binary.json',{'model':a.model,'sha256':sha(binary),'binary':str(binary),'architecture':a.arch})
        print(binary);return
    if not a.binary.is_file():p.error('Binary does not exist')
    if a.timeout<1:p.error('timeout must be positive')
    env,config,cmd,inputs=run_config(a);out.mkdir(parents=True)
    name='command_line_options.ini' if a.model=='rl' else 'scenario.txt';(out/name).write_text(config)
    receipt={'model':a.model,'backend':'upstream-full-rl' if a.model=='rl' else 'physical-junction','command':cmd,'binary_sha256':sha(a.binary),'inputs':inputs,'config_sha256':sha(out/name),'environment':{k:v for k,v in env.items() if k.startswith(('LPSIM_','QT_'))},'upstream_revision':verify_vendor()['revision'] if a.model=='rl' else None,'status':'running'}
    write(out/'run.json',receipt)
    try:
        with (out/'run.log').open('w') as log:checked(cmd,cwd=out,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=a.timeout)
        log_text=(out/'run.log').read_text(errors='replace')
        if a.model=='rl':
            if '[rl] RL lane-change policy enabled (68 observation features)' not in log_text:
                raise RuntimeError('Binary did not confirm the full RL policy was enabled')
        else:
            metrics=json.loads((out/'metrics.json').read_text())
            if 'mobil_enabled' not in metrics or bool(metrics['mobil_enabled'])!=(a.model=='mobil'):
                raise RuntimeError('Binary did not confirm the requested model; rebuild the physical backend')
        receipt['status']='completed'
    except (subprocess.CalledProcessError,subprocess.TimeoutExpired,RuntimeError) as error:
        receipt['status']='failed';receipt['error']=str(error);raise
    finally: write(out/'run.json',receipt)
    print(out)
if __name__=='__main__':main()
