// Host-only check that lane-map lookups reproduce the brute-force scans of the
// physical-junction feature code. Build: c++ -std=c++17 -O2 lanemap_host_test.cpp
// Each brute-force function below mirrors the scan it replaces in
// src/simulator/scalable_junction_simulator.cu or src/simulator/mobil.cuh.
#include "lanemap.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
constexpr float SPACING = 6.5f;
struct Car { int state = -1, k = 0, n = 2, mid = -1; int edges[2]{}, lanes[2]{}, moves[2]{}; float pos = 0, v = 0; };
struct Road { int lanes; float length; };
struct Movement { int in, out, inLane, outLane; float length; };
struct Neighbors { int front = -1, back = -1; };

struct World {
    std::vector<Road> roads; std::vector<Movement> moves; std::vector<int> csr; std::vector<Car> cars;
    std::vector<int> laneOffset, laneCells, moveOffset, moveCells, laneMoveBegin, laneMoves, cells, connectorCells, busy;
    int error = 0;
    lanemap::Map map() {
        return {laneOffset.data(), laneCells.data(), moveOffset.data(), moveCells.data(), laneMoveBegin.data(),
                laneMoves.data(), cells.data(), connectorCells.data(), busy.data(), &error};
    }
};

void require(bool ok, const char* what) { if (!ok) throw std::runtime_error(what); }

World build(std::mt19937& rng) {
    World w; std::uniform_real_distribution<float> unit(0.f, 1.f);
    int nr = 4 + rng() % 4;
    for (int r = 0; r < nr; ++r) w.roads.push_back({1 + int(rng() % 3), 20.f + 180.f * unit(rng)});
    // Movements leave every lane of road r toward road (r+1)%nr or (r+2)%nr.
    for (int r = 0; r < nr; ++r) for (int l = 0; l < w.roads[r].lanes; ++l) for (int d = 1; d <= 2; ++d) {
        int out = (r + d) % nr;
        if (rng() % 3) w.moves.push_back({r, out, l, int(rng() % w.roads[out].lanes), 8.f + 25.f * unit(rng)});
    }
    int nm = w.moves.size();
    std::vector<std::vector<int>> rows(nm);
    for (int a = 0; a < nm; ++a) for (int b = 0; b < nm; ++b) if (rng() % 4 == 0) rows[a].push_back(b);
    w.csr.assign(nm + 1, 0);
    for (int a = 0; a < nm; ++a) w.csr[a + 1] = w.csr[a] + rows[a].size();
    for (auto& row : rows) w.csr.insert(w.csr.end(), row.begin(), row.end());
    // Place vehicles with physical spacing; some positions sit exactly on cell edges.
    auto place = [&](float length, auto emit) {
        float pos = (rng() % 4 == 0) ? 0.f : 3.f * unit(rng);
        while (pos <= length) {
            if (rng() % 3) emit(pos);
            pos += SPACING + ((rng() % 4 == 0) ? float(rng() % 3) : 20.f * unit(rng));
            if (rng() % 5 == 0) pos = std::ceil(pos);
        }
    };
    for (int r = 0; r < nr; ++r) for (int l = 0; l < w.roads[r].lanes; ++l)
        place(w.roads[r].length, [&](float p) { Car c; c.state = 1; c.edges[0] = r; c.lanes[0] = l; c.pos = p;
            c.v = 15.f * unit(rng); w.cars.push_back(c); });
    for (int m = 0; m < nm; ++m) if (rng() % 2)
        place(w.moves[m].length, [&](float p) { Car c; c.state = 2; c.mid = m; c.pos = p; c.v = 4.f + 3.f * unit(rng);
            w.cars.push_back(c); });
    // Cross-lane ties: copy some road positions onto the neighbouring lane if spacing allows.
    int count = w.cars.size();
    for (int i = 0; i < count; ++i) {
        Car c = w.cars[i]; if (c.state != 1 || w.roads[c.edges[0]].lanes < 2 || rng() % 3) continue;
        c.lanes[0] = (c.lanes[0] + 1) % w.roads[c.edges[0]].lanes;
        bool clear = true;
        for (const auto& d : w.cars) if (d.state == 1 && d.edges[0] == c.edges[0] && d.lanes[0] == c.lanes[0] &&
            std::fabs(d.pos - c.pos) < SPACING) clear = false;
        if (clear) w.cars.push_back(c);
    }
    std::shuffle(w.cars.begin(), w.cars.end(), rng);
    // Static rows and CSR; then the scatter step the GPU kernel performs.
    w.laneOffset.assign(nr * 8, -1); w.laneCells.assign(nr * 8, 0);
    int cells = 0;
    for (int r = 0; r < nr; ++r) for (int l = 0; l < w.roads[r].lanes; ++l) {
        w.laneOffset[r * 8 + l] = cells; w.laneCells[r * 8 + l] = lanemap::cellsFor(w.roads[r].length);
        cells += w.laneCells[r * 8 + l]; }
    w.cells.assign(cells, -1);
    int connectorCells = 0;
    for (int m = 0; m < nm; ++m) { w.moveOffset.push_back(connectorCells);
        w.moveCells.push_back(lanemap::cellsFor(w.moves[m].length)); connectorCells += w.moveCells.back(); }
    w.connectorCells.assign(connectorCells, -1); w.busy.assign(nm, 0);
    w.laneMoveBegin.assign(nr * 8 + 1, 0);
    for (const auto& m : w.moves) w.laneMoveBegin[m.in * 8 + m.inLane + 1]++;
    for (int k = 0; k < nr * 8; ++k) w.laneMoveBegin[k + 1] += w.laneMoveBegin[k];
    w.laneMoves.assign(nm, -1); std::vector<int> fill(w.laneMoveBegin.begin(), w.laneMoveBegin.end() - 1);
    for (int m = 0; m < nm; ++m) w.laneMoves[fill[w.moves[m].in * 8 + w.moves[m].inLane]++] = m;
    for (int i = 0; i < int(w.cars.size()); ++i) {
        const Car& c = w.cars[i];
        if (c.state == 1) { int key = c.edges[0] * 8 + c.lanes[0];
            int& slot = w.cells[w.laneOffset[key] + lanemap::cellOf(c.pos, w.laneCells[key])];
            require(slot < 0, "road cell collision"); slot = i; }
        if (c.state == 2) { int& slot = w.connectorCells[w.moveOffset[c.mid] + lanemap::cellOf(c.pos, w.moveCells[c.mid])];
            require(slot < 0, "connector cell collision"); slot = i; w.busy[c.mid] = 1; }
    }
    return w;
}

// Mirrors the brute-force leader loop in advance().
void bruteLeader(const World& w, int i, float& gap, float& leaderV, float& bound) {
    const Car& c = w.cars[i];
    for (int j = 0; j < int(w.cars.size()); ++j) { if (j == i) continue; const Car& d = w.cars[j];
        if (d.state == 1 && d.edges[0] == c.edges[0] && d.lanes[0] == c.lanes[0] && d.pos > c.pos) {
            float g = d.pos - c.pos - 4.5f; if (g < gap) { gap = g; leaderV = d.v; } bound = std::fmin(bound, d.pos - SPACING); } }
}
void mapLeader(World& w, int i, float& gap, float& leaderV, float& bound) {
    const Car& c = w.cars[i]; auto map = w.map();
    int ahead = lanemap::leader(map, w.cars.data(), c.edges[0] * 8 + c.lanes[0], c.pos);
    if (ahead >= 0) { const Car& d = w.cars[ahead]; float g = d.pos - c.pos - 4.5f;
        if (g < gap) { gap = g; leaderV = d.v; } bound = std::fmin(bound, d.pos - SPACING); }
}
// Mirrors the connector loop in advance(); IDs are the storage index here.
int bruteConnector(const World& w, int i, float& gap, float& leaderV, float& bound) {
    const Car& c = w.cars[i]; int edge = c.edges[0], lane = c.lanes[0], chosen = -1; float length = w.roads[edge].length;
    for (int j = 0; j < int(w.cars.size()); ++j) { const Car& d = w.cars[j];
        if (d.state == 2 && w.moves[d.mid].in == edge && w.moves[d.mid].inLane == lane) {
            float distance = length - c.pos + d.pos; float g = distance - 4.5f;
            if (g < gap || (g == gap && chosen >= 0 && j < chosen)) { gap = g; leaderV = d.v; chosen = j; }
            bound = std::fmin(bound, length + d.pos - SPACING); } }
    return chosen;
}
int mapConnector(World& w, int i, float& gap, float& leaderV, float& bound) {
    const Car& c = w.cars[i]; int edge = c.edges[0], lane = c.lanes[0], chosen = -1; float length = w.roads[edge].length;
    auto map = w.map();
    for (int q = map.laneMoveBegin[edge * 8 + lane]; q < map.laneMoveBegin[edge * 8 + lane + 1]; ++q) {
        int j = lanemap::connectorRear(map, map.laneMoves[q]); if (j < 0) continue; const Car& d = w.cars[j];
        if (d.state == 2 && w.moves[d.mid].in == edge && w.moves[d.mid].inLane == lane) {
            float distance = length - c.pos + d.pos; float g = distance - 4.5f;
            if (g < gap || (g == gap && chosen >= 0 && j < chosen)) { gap = g; leaderV = d.v; chosen = j; }
            bound = std::fmin(bound, length + d.pos - SPACING); } }
    return chosen;
}
bool conflictsWith(const int* csr, int nm, int a, int b) {
    for (int k = csr[a]; k < csr[a + 1]; ++k) if (csr[nm + 1 + k] == b) return true; return false;
}
// Mirrors the movement availability scan in advance().
bool bruteOpen(const World& w, int mid, bool exclusive) {
    const Movement& m = w.moves[mid]; int nm = w.moves.size();
    for (const auto& d : w.cars)
        if ((d.state == 2 && conflictsWith(w.csr.data(), nm, mid, d.mid) && (exclusive || mid != d.mid)) ||
            (d.state == 1 && d.edges[0] == m.out && d.lanes[0] == m.outLane && d.pos < SPACING + 8.f)) return false;
    return true;
}
// Mirrors mobil.cuh: sort by lane, position, ID; binary search on position.
Neighbors bruteNeighbors(const World& w, int i, int key) {
    std::vector<int> order;
    for (int j = 0; j < int(w.cars.size()); ++j) { const Car& d = w.cars[j];
        if (d.state == 1 && d.edges[0] * 8 + d.lanes[0] == key) order.push_back(j); }
    std::sort(order.begin(), order.end(), [&](int a, int b) { return w.cars[a].pos != w.cars[b].pos ?
        w.cars[a].pos < w.cars[b].pos : a < b; });
    int lo = 0, hi = order.size(); float pos = w.cars[i].pos;
    while (lo < hi) { int mid = (lo + hi) / 2; if (w.cars[order[mid]].pos < pos) lo = mid + 1; else hi = mid; }
    int front = lo; if (front < int(order.size()) && order[front] == i) ++front;
    return {front < int(order.size()) ? order[front] : -1, lo > 0 ? order[lo - 1] : -1};
}
}  // namespace

int main() { try {
    std::mt19937 rng(2710);
    long leaders = 0, connectors = 0, opens = 0, neighbors = 0, ties = 0;
    for (int trial = 0; trial < 3000; ++trial) {
        World w = build(rng);
        for (int i = 0; i < int(w.cars.size()); ++i) {
            const Car& c = w.cars[i]; if (c.state != 1) continue;
            float initial = (rng() % 2) ? 1.e6f : w.roads[c.edges[0]].length - c.pos + 2;
            float g1 = initial, v1 = 0, b1 = w.roads[c.edges[0]].length, g2 = g1, v2 = 0, b2 = b1;
            bruteLeader(w, i, g1, v1, b1); mapLeader(w, i, g2, v2, b2);
            require(g1 == g2 && v1 == v2 && b1 == b2, "leader mismatch"); ++leaders;
            int c1 = bruteConnector(w, i, g1, v1, b1), c2 = mapConnector(w, i, g2, v2, b2);
            require(c1 == c2 && g1 == g2 && v1 == v2 && b1 == b2, "connector mismatch"); ++connectors;
            int roadLanes = w.roads[c.edges[0]].lanes;
            for (int lane = 0; lane < roadLanes; ++lane) {
                int key = c.edges[0] * 8 + lane; auto map = w.map();
                Neighbors a = bruteNeighbors(w, i, key), b = lanemap::neighbors<Car, Neighbors>(map, w.cars.data(), i, key);
                require(a.front == b.front && a.back == b.back, "MOBIL neighbour mismatch"); ++neighbors;
                if (a.front >= 0 && w.cars[a.front].pos == c.pos) ++ties;
            }
        }
        auto map = w.map();
        for (int mid = 0; mid < int(w.moves.size()); ++mid) for (bool exclusive : {false, true}) {
            require(bruteOpen(w, mid, exclusive) == lanemap::movementOpen(map, w.cars.data(), w.csr.data(),
                int(w.moves.size()), mid, w.moves[mid], exclusive, SPACING), "movement availability mismatch");
            ++opens;
        }
        require(w.error == 0, "lane map reported an error on valid input");
        // Junction priority order: (pass, stable ID), regardless of lane visiting order.
        std::vector<std::pair<int,int>> requests; std::vector<int> list(16), ids;
        int count = 0, m = rng() % 16;
        for (int k = 0; k < m; ++k) { requests.push_back({int(rng() % 2), int(rng() % 1000)}); ids.push_back(k); }
        for (int k : ids) count = lanemap::insertOrdered(list.data(), count, k, [&](int a, int b) {
            return requests[a].first != requests[b].first ? requests[a].first < requests[b].first
                                                          : requests[a].second < requests[b].second; });
        std::vector<int> expected = ids;
        std::stable_sort(expected.begin(), expected.end(), [&](int a, int b) { return requests[a] < requests[b]; });
        for (int k = 0; k < m; ++k) require(requests[list[k]] == requests[expected[k]], "request order mismatch");
    }
    // Invalid input must be reported, not resolved silently.
    { World w; w.laneOffset = {-1}; w.laneCells = {0}; Car c; c.state = 1; w.cars = {c};
      auto map = w.map(); lanemap::leader(map, w.cars.data(), 0, 0.f);
      require(w.error == lanemap::Invisible, "invisible lane not reported"); }
    std::printf("PASS lanemap: %ld leaders, %ld connector scans, %ld availability checks, %ld MOBIL neighbour sets (%ld equal-position ties)\n",
                leaders, connectors, opens, neighbors, ties);
    return 0;
} catch (const std::exception& e) { std::fprintf(stderr, "FAIL %s\n", e.what()); return 1; } }
