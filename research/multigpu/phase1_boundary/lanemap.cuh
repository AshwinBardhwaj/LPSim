#pragma once
// LPSim-style lane map for the Phase 1 baseline.
//
// Upstream LPSim finds leaders through a per-lane cell array (laneMap in
// src/simulator/cuda_traffic_sim.cu), not by sorting vehicles. This header keeps
// that structure for the physical-junction model: every visible road lane and
// every owned connector is a row of 1 m cells, and a cell holds the local slot
// of the vehicle whose position falls in it (or -1). Rows are rebuilt each step
// by clearing and scattering. There is no sort, radix key, compact state copy or
// request index anywhere in this file.
//
// Exactness argument (checked against brute force in lanemap_host_test.cpp and
// on the GPU by the brute-force oracle in baseline.cu):
// - Physical invariants keep vehicles in one lane/connector at least SPACING
//   (6.5 m) apart, so a 1 m cell never holds two vehicles. A second write to a
//   cell is reported as an error instead of being resolved silently.
// - The nearest vehicle ahead is the first occupied cell above the vehicle's own
//   cell; float positions are compared exactly where the original code does.
// The helpers are __host__ __device__ so the same code is unit-tested on a CPU.

#ifndef LPSIM_HD
#ifdef __CUDACC__
#define LPSIM_HD __host__ __device__
#else
#define LPSIM_HD
#endif
#endif

namespace lanemap {
// Error codes share the device error word with resident::Error (values 1..6).
enum Code : int { Collision = 21, Invisible = 22, StopLineCollision = 23,
                  StopLineMissing = 24 };

LPSIM_HD inline void fail(int* error, int code) {
#ifdef __CUDA_ARCH__
    atomicCAS(error, 0, code);
#else
    if (!*error) *error = code;
#endif
}

// Device pointers; passed to kernels by value.
struct Map {
    const int* laneOffset;   // global lane key (road*8+lane) -> first cell, -1 if not visible
    const int* laneCells;    // global lane key -> number of cells (0 if not visible)
    const int* moveOffset;   // movement -> first connector cell, -1 if junction not owned
    const int* moveCells;    // movement -> number of connector cells
    const int* laneMoveBegin;// CSR over global lane keys: movements leaving that lane
    const int* laneMoves;
    int* cells;              // road-lane cells, slot or -1
    int* connectorCells;     // connector cells, slot or -1
    int* busy;               // movement -> 1 while any vehicle occupies the connector
    int* error;
};

LPSIM_HD inline int cellOf(float pos, int count) {
    int cell = static_cast<int>(pos);
    return cell < 0 ? 0 : (cell >= count ? count - 1 : cell);
}
// Cells for a row of the given length: positions run from 0 to length inclusive.
inline int cellsFor(float length) { return static_cast<int>(length) + 2; }

// Nearest road vehicle strictly ahead of `pos` in lane `key`; -1 if none.
template <class CarT>
LPSIM_HD inline int leader(const Map& map, const CarT* cars, int key, float pos) {
    (void)cars;
    int off = map.laneOffset[key];
    if (off < 0) { fail(map.error, Invisible); return -1; }
    int count = map.laneCells[key];
    for (int cell = cellOf(pos, count) + 1; cell < count; ++cell) {
        int j = map.cells[off + cell];
        if (j >= 0) return j;
    }
    return -1;
}

// Rearmost vehicle on connector `mid` (smallest position); -1 if empty.
LPSIM_HD inline int connectorRear(const Map& map, int mid) {
    if (!map.busy[mid]) return -1;
    int off = map.moveOffset[mid];
    if (off < 0) { fail(map.error, Invisible); return -1; }
    int count = map.moveCells[mid];
    for (int cell = 0; cell < count; ++cell) {
        int j = map.connectorCells[off + cell];
        if (j >= 0) return j;
    }
    return -1;
}

// Same predicate as the brute-force scan in advance(): a green movement stays
// open unless a conflicting connector is occupied or a vehicle sits within
// SPACING+8 m of the start of the receiving lane.
template <class CarT, class MovementT>
LPSIM_HD inline bool movementOpen(const Map& map, const CarT* cars, const int* conflict, int nm,
                                  int mid, const MovementT& m, bool exclusive, float spacing) {
    for (int k = conflict[mid]; k < conflict[mid + 1]; ++k) {
        int other = conflict[nm + 1 + k];
        if ((exclusive || other != mid) && map.busy[other]) return false;
    }
    int key = m.out * 8 + m.outLane, off = map.laneOffset[key];
    if (off < 0) { fail(map.error, Invisible); return false; }
    int count = map.laneCells[key], last = static_cast<int>(spacing + 8.f);
    for (int cell = 0; cell < count && cell <= last; ++cell) {
        int j = map.cells[off + cell];
        if (j >= 0 && cars[j].pos < spacing + 8.f) return false;
    }
    return true;
}

// MOBIL neighbours on lane `key` around vehicle i, matching the sorted-lane
// lookup in mobil.cuh: front is the nearest vehicle with pos >= c.pos (other
// than i), back the nearest with pos < c.pos.
template <class CarT, class NeighborsT>
LPSIM_HD inline NeighborsT neighbors(const Map& map, const CarT* cars, int i, int key) {
    NeighborsT out;
    int off = map.laneOffset[key];
    if (off < 0) { fail(map.error, Invisible); return out; }
    int count = map.laneCells[key];
    float pos = cars[i].pos;
    int home = cellOf(pos, count);
    int j = map.cells[off + home];
    if (j >= 0 && j != i) { if (cars[j].pos >= pos) out.front = j; else out.back = j; }
    if (out.front < 0) for (int cell = home + 1; cell < count; ++cell) {
        j = map.cells[off + cell]; if (j >= 0) { out.front = j; break; } }
    if (out.back < 0) for (int cell = home - 1; cell >= 0; --cell) {
        j = map.cells[off + cell]; if (j >= 0) { out.back = j; break; } }
    return out;
}

// Junction priority order: green pass before right-on-red, then stable global
// vehicle ID. Insertion into a per-junction list of at most one request per
// incoming lane; this is the order arbitrateJunctions() visits requests in.
template <class Before>
LPSIM_HD inline int insertOrdered(int* list, int count, int value, Before before) {
    int p = count;
    while (p > 0 && before(value, list[p - 1])) { list[p] = list[p - 1]; --p; }
    list[p] = value;
    return count + 1;
}
}  // namespace lanemap

#ifdef __CUDACC__
namespace lanemap {
template <class CarT>
__global__ void scatter(const CarT* cars, int n, Map map) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const CarT& c = cars[i];
    if (c.state == 1) {
        int key = c.edges[c.k] * 8 + c.lanes[c.k], off = map.laneOffset[key];
        if (off < 0) { fail(map.error, Invisible); return; }
        int cell = cellOf(c.pos, map.laneCells[key]);
        if (atomicCAS(map.cells + off + cell, -1, i) != -1) fail(map.error, Collision);
    } else if (c.state == 2) {
        int off = map.moveOffset[c.mid];
        if (off < 0) { fail(map.error, Invisible); return; }
        int cell = cellOf(c.pos, map.moveCells[c.mid]);
        if (atomicCAS(map.connectorCells + off + cell, -1, i) != -1) fail(map.error, Collision);
        map.busy[c.mid] = 1;
    }
}
}  // namespace lanemap
#endif
