#!/usr/bin/env python3
"""Junction ownership maps with deliberately different boundary sizes.

The cost model needs runs whose boundary traffic differs a lot while the per-GPU
load stays balanced, so it can separate boundary cost from fixed cost. These
policies span that range without METIS:

  grow         balanced region growing over the road graph (small boundary)
  blocks       contiguous junction-ID blocks (boundary depends on ID locality)
  random       seeded uniform assignment, balanced counts (large boundary)
  round_robin  junction j -> j mod R (large boundary, deterministic)

Existing maps (paper_balanced, boundary_aware, ...) can be passed to
run_matrix.py directly. Output: one owner per junction, one per line.
"""
import argparse
from collections import deque
import json
from pathlib import Path
import random


def read_model(path):
    with open(path) as f:
        nr, nm, nj = map(int, f.readline().split())
        roads = []
        for _ in range(nr):
            frm, to, lanes, length, speed = f.readline().split()
            roads.append((int(frm), int(to), int(lanes)))
    return nj, roads


def grow(nj, roads, ranks, seed):
    adjacency = [[] for _ in range(nj)]
    for frm, to, _ in roads:
        if frm != to:
            adjacency[frm].append(to)
            adjacency[to].append(frm)
    rng = random.Random(seed)
    owner = [-1] * nj
    target = -(-nj // ranks)
    sizes = [0] * ranks
    queues = [deque() for _ in range(ranks)]
    # Seeds spread by repeated farthest-first BFS from a random start.
    seeds = [rng.randrange(nj)]
    while len(seeds) < ranks:
        distance = [-1] * nj
        frontier = deque(seeds)
        for s in seeds:
            distance[s] = 0
        while frontier:
            u = frontier.popleft()
            for v in adjacency[u]:
                if distance[v] < 0:
                    distance[v] = distance[u] + 1
                    frontier.append(v)
        far = max(range(nj), key=lambda j: (distance[j], -j))
        seeds.append(far if far not in seeds else next(j for j in range(nj) if j not in seeds))
    for part, s in enumerate(seeds):
        owner[s] = part
        sizes[part] += 1
        queues[part].append(s)
    unassigned = nj - ranks
    while unassigned:
        part = min((p for p in range(ranks) if sizes[p] < target), key=lambda p: sizes[p])
        grown = False
        while queues[part] and not grown:
            u = queues[part][0]
            for v in adjacency[u]:
                if owner[v] < 0:
                    owner[v] = part
                    sizes[part] += 1
                    queues[part].append(v)
                    unassigned -= 1
                    grown = True
                    break
            else:
                queues[part].popleft()
        if not grown:   # region enclosed: restart it at any unassigned junction
            v = next(j for j in range(nj) if owner[j] < 0)
            owner[v] = part
            sizes[part] += 1
            queues[part].append(v)
            unassigned -= 1
    return owner


def policy(name, nj, roads, ranks, seed):
    if name == 'grow':
        return grow(nj, roads, ranks, seed)
    if name == 'blocks':
        return [min(ranks - 1, j * ranks // nj) for j in range(nj)]
    if name == 'random':
        owner = [j % ranks for j in range(nj)]
        random.Random(seed).shuffle(owner)
        return owner
    if name == 'round_robin':
        return [j % ranks for j in range(nj)]
    raise ValueError(f'Unknown policy {name}')


def summary(owner, roads, ranks):
    cut_roads = sum(owner[f] != owner[t] for f, t, _ in roads)
    cut_lanes = sum(lanes for f, t, lanes in roads if owner[f] != owner[t])
    counts = [owner.count(p) for p in range(ranks)]
    return {'junctions_per_rank': counts, 'cut_roads': cut_roads, 'cut_lanes': cut_lanes,
            'cut_road_fraction': cut_roads / max(1, len(roads)),
            'junction_max_over_mean': max(counts) * ranks / max(1, sum(counts))}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('model', type=Path)
    parser.add_argument('output', type=Path, help='new directory')
    parser.add_argument('--ranks', type=int, nargs='+', required=True)
    parser.add_argument('--policies', nargs='+', default=['grow', 'blocks', 'random', 'round_robin'])
    parser.add_argument('--seed', type=int, default=2710)
    args = parser.parse_args()
    if any(r < 1 or r > 8 for r in args.ranks):
        parser.error('ranks must be 1..8')
    nj, roads = read_model(args.model)
    args.output.mkdir(parents=True, exist_ok=False)
    report = {}
    for ranks in args.ranks:
        for name in args.policies:
            owner = policy(name, nj, roads, ranks, args.seed)
            path = args.output / f'{name}_{ranks}.txt'
            path.write_text(''.join(f'{o}\n' for o in owner))
            report[path.name] = summary(owner, roads, ranks)
    (args.output / 'maps.json').write_text(json.dumps(report, indent=2) + '\n')
    for name, stats in report.items():
        print(f"{name}: cut lanes {stats['cut_lanes']}, junction balance {stats['junction_max_over_mean']:.3f}")


if __name__ == '__main__':
    main()
