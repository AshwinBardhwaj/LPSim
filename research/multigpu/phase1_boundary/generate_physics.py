#!/usr/bin/env python3
"""Generate the Phase 1 baseline kernels from the physical-junction feature source.

The arithmetic (IDM, signals, stop lines, bounds, state transitions, MOBIL
incentives) is copied verbatim from src/simulator/. Only three things change:

1. All-vehicle scans for the road leader, connector traffic and movement
   availability become lane-map lookups (lanemap.cuh).
2. Tie-breaks and spawn priority use stable global vehicle IDs, because vehicles
   live in per-GPU slots rather than at their global index.
3. MOBIL neighbours come from the lane map instead of a sorted lane order.

Every replacement must match exactly once, so any change to the feature source
fails generation instead of silently producing different physics.
Usage: generate_physics.py [--check]
"""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
SIMULATOR = ROOT / 'src/simulator/scalable_junction_simulator.cu'
MOBIL = ROOT / 'src/simulator/mobil.cuh'
OUTPUT = HERE / 'generated_physics.cuh'


def function(text, name):
    start = text.index('__global__ void ' + name + '(')
    brace = text.index('{', text.index(')', start))
    depth, end = 1, brace + 1
    while depth:
        depth += (text[end] == '{') - (text[end] == '}')
        end += 1
    return text[start:end]


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f'Feature source changed; expected one match for: {old[:80]!r}')
    return text.replace(old, new)


ADVANCE_SIGNATURE = (
    'advance(const Car* old,Car* next,int n,const Road* roads,\n'
    '                        const Movement* moves,const int* conflict,int nm,float t,float dt,int mode,'
    'bool exclusive,const int* leaders=nullptr,const int* work=nullptr,int region=-1,'
    'const int* connectorHead=nullptr,const int* connectorNext=nullptr,const int* movementOpen=nullptr){')
ADVANCE_LANEMAP_SIGNATURE = (
    'advanceLaneMap(const int* ids,lanemap::Map map,const Car* old,Car* next,int n,const Road* roads,\n'
    '                        const Movement* moves,const int* conflict,int nm,float t,float dt,int mode,'
    'bool exclusive,const int* work,int region){')
OPEN_SCAN = (
    '   if(movementOpen)open=movementOpen[mid];\n'
    '   else if(open)for(int j=0;j<n;++j){const Car& d=old[j];\n'
    '    if((d.state==2&&conflictsWith(conflict,nm,mid,d.mid)&&(exclusive||mid!=d.mid))||\n'
    '       (d.state==1&&d.edges[d.k]==m.out&&d.lanes[d.k]==m.outLane&&d.pos<SPACING+8.f)){open=false;break;}}\n')
OPEN_LANEMAP = '   if(open)open=lanemap::movementOpen(map,old,conflict,nm,mid,m,exclusive,SPACING);\n'
LEADER_SCAN = (
    '  if(leaders){if(leaders[i]>=0){const Car& d=old[leaders[i]];float g=d.pos-c.pos-4.5f;'
    'if(g<gap){gap=g;leaderV=d.v;}bound=fminf(bound,d.pos-SPACING);}}'
    'else for(int j=0;j<n;++j){if(j==i)continue;const Car& d=old[j];'
    'if(d.state==1&&d.edges[d.k]==edge&&d.lanes[d.k]==lane&&d.pos>c.pos){float g=d.pos-c.pos-4.5f;'
    'if(g<gap){gap=g;leaderV=d.v;}bound=fminf(bound,d.pos-SPACING);}}\n')
LEADER_LANEMAP = (
    '  {int ahead=lanemap::leader(map,old,edge*8+lane,c.pos);if(ahead>=0){const Car& d=old[ahead];'
    'float g=d.pos-c.pos-4.5f;if(g<gap){gap=g;leaderV=d.v;}bound=fminf(bound,d.pos-SPACING);}}\n')
CONNECTOR_SCAN = ('for(int j=connectorHead?connectorHead[edge*8+lane]:0;j>=0&&j<n;'
                  'j=connectorHead?connectorNext[j]:j+1){const Car& d=old[j];')
# Only the rearmost vehicle of each connector leaving this lane can be nearest.
CONNECTOR_LANEMAP = ('for(int q=map.laneMoveBegin[edge*8+lane];q<map.laneMoveBegin[edge*8+lane+1];++q)'
                     '{int j=lanemap::connectorRear(map,map.laneMoves[q]);if(j<0)continue;const Car& d=old[j];')
CONNECTOR_TIE = 'j<chosenConnector'
CONNECTOR_TIE_ID = 'ids[j]<ids[chosenConnector]'

PROPOSE_SIGNATURE = (
    'propose(const Car* cars, int n, const Road* roads, const Movement* moves,\n'
    '        const int* legal, const int* ids, const int* owners, int rank, Config cfg, float t, int mode,\n'
    '        const int* order, const int* begin, const int* end, Proposal* proposals, int* winners) {')
PROPOSE_LANEMAP_SIGNATURE = (
    'proposeLaneMap(const Car* cars, int n, const Road* roads, const Movement* moves,\n'
    '        const int* legal, const int* ids, const int* owners, int rank, Config cfg, float t, int mode,\n'
    '        lanemap::Map map, Proposal* proposals, int* winners) {')
OLD_NEIGHBORS = 'indexed(cars, i, lane, order, begin, end)'
OLD_NEIGHBORS_LANEMAP = 'lanemap::neighbors<Car, Neighbors>(map, cars, i, c.edges[c.k] * 8 + lane)'
NEW_NEIGHBORS = 'indexed(cars, i, target, order, begin, end)'
NEW_NEIGHBORS_LANEMAP = 'lanemap::neighbors<Car, Neighbors>(map, cars, i, c.edges[c.k] * 8 + target)'


def advance(sim):
    body = function(sim, 'advance')
    body = replace_once(body, ADVANCE_SIGNATURE, ADVANCE_LANEMAP_SIGNATURE)
    body = replace_once(body, OPEN_SCAN, OPEN_LANEMAP)
    body = replace_once(body, LEADER_SCAN, LEADER_LANEMAP)
    body = replace_once(body, CONNECTOR_SCAN, CONNECTOR_LANEMAP)
    return replace_once(body, CONNECTOR_TIE, CONNECTOR_TIE_ID)


def summarize(sim):
    body = function(sim, 'summarizeJunctions')
    body = replace_once(body, 'summarizeJunctions(', 'summarizeSlots(const int* ids,')
    return replace_once(body, 'c.lanes[0],i)', 'c.lanes[0],ids[i])')


def propose(mobil):
    body = function(mobil, 'propose')
    body = replace_once(body, PROPOSE_SIGNATURE, PROPOSE_LANEMAP_SIGNATURE)
    body = replace_once(body, OLD_NEIGHBORS, OLD_NEIGHBORS_LANEMAP)
    return replace_once(body, NEW_NEIGHBORS, NEW_NEIGHBORS_LANEMAP)


def generate():
    sim, mobil = SIMULATOR.read_text(), MOBIL.read_text()
    return ('// GENERATED by generate_physics.py from src/simulator/scalable_junction_simulator.cu\n'
            '// and src/simulator/mobil.cuh. Do not edit; regenerate. Only neighbour lookups and\n'
            '// stable-ID handling differ from the feature source; see generate_physics.py.\n'
            '#pragma once\n\n'
            + advance(sim) + '\n\n' + summarize(sim) + '\n\n'
            + 'namespace mobil {\n' + propose(mobil) + '\n}  // namespace mobil\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true', help='fail if the committed file is stale')
    args = parser.parse_args()
    text = generate()
    if args.check:
        if OUTPUT.read_text() != text:
            sys.exit('generated_physics.cuh is stale; run generate_physics.py')
        return
    OUTPUT.write_text(text)
    print(OUTPUT)


if __name__ == '__main__':
    main()
