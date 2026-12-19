// Phase 1 multi-GPU baseline: physical junctions, signals and optional MOBIL on
// per-GPU vehicle slots, with LPSim-style lane maps instead of any of our
// single-GPU optimizations, and the GPU-resident boundary exchange.
//
// Not used here (and refused if requested through the environment): radix or
// comparator leader sorting, compact motion state, motion-context indexes,
// junction request sorting, incremental leaders, slot-view rebuilding.
// See README.md for the full contents of the baseline and the measurement plan.
//
// CLI: baseline MODEL SNAPSHOT OWNERS STEPS NEW_OUT RANKS VERIFY barrier|neighbor CAPACITY
//   RANKS 1..8. VERIFY 0 = none, 1 = brute-force oracle + invariants every step,
//   2 = invariants every step without the oracle. CAPACITY 0 = 2x initial visible.
//   LPSIM_PHASE1_TRACE=1 records per-stage GPU events and boundary counters.
//   LPSIM_LOGICAL=1 places every rank on device 0 (correctness only).
#define main partitioned_reference_main
#include "../partitioned.cu"
#undef main
#include "../gpu_resident_exchange/slots.cuh"
#include "lanemap.cuh"
#include "generated_physics.cuh"
#include <filesystem>

namespace phase1 {
using resident::Envelope;
using resident::Message;
using resident::Phase;
using resident::Slots;
constexpr int MAX_RANKS = 8;
constexpr int PHASES = 3;
enum Stage { LaneMapBuild, Motion, Pack0, Pull0, Junction, ReservationPack, ReservationPull, Spawn,
             Pack1, Pull1, MobilMap, Mobil, Pack2, Pull2, STAGES };
const char* stageNames[STAGES] = {"lanemap", "motion", "pack0", "pull0", "junction", "reservation_pack",
    "reservation_pull", "spawn", "pack1", "pull1", "mobil_lanemap", "mobil", "pack2", "pull2"};
const Stage packStage[PHASES] = {Pack0, Pack1, Pack2}, pullStage[PHASES] = {Pull0, Pull1, Pull2};

template <class T> T* deviceAtLeastOne(std::vector<T> values) {
    if (values.empty()) values.resize(1);
    return device(values);
}

// One thread per owned junction. Each incoming lane holds at most one stop-line
// request (vehicles are >= SPACING apart), so the junction's requests are read
// from its stop-line cells and visited in (green before right-on-red, stable ID)
// order: the order arbitrateJunctions() visits them. Admission is the unchanged
// feature function.
struct RequestBefore {
    const EntryRequest* requests; const int* ids;
    __host__ __device__ bool operator()(int a, int b) const {
        return requests[a].pass != requests[b].pass ? requests[a].pass < requests[b].pass : ids[a] < ids[b];
    }
};
__global__ void postStopLineRequests(const Car* cars, int n, const EntryRequest* requests,
                                     const int* stopIndex, int* stopLine, int* error) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || requests[i].pass < 0) return;
    const Car& c = cars[i];
    int index = stopIndex[c.edges[c.k] * 8 + c.lanes[c.k]];
    if (index < 0) { lanemap::fail(error, lanemap::StopLineMissing); return; }
    if (atomicCAS(stopLine + index, -1, i) != -1) lanemap::fail(error, lanemap::StopLineCollision);
}
__global__ void arbitrateStopLines(Car* cars, const int* ids, const Road* roads, const Movement* moves,
        const int* conflict, int nm, bool exclusive, JunctionSummary* s, const EntryRequest* requests,
        const int* junctions, int junctionCount, const int* inBegin, const int* stopLine, int* scratch) {
    int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= junctionCount) return;
    int junction = junctions[slot], begin = inBegin[slot], end = inBegin[slot + 1], count = 0;
    int* list = scratch + begin;
    RequestBefore before{requests, ids};
    for (int k = begin; k < end; ++k) if (stopLine[k] >= 0)
        count = lanemap::insertOrdered(list, count, stopLine[k], before);
    int* granted = s->granted + s->junctionOffsets[junction]; int grantedCount = 0;
    for (int k = 0; k < count; ++k) {
        int i = list[k]; const EntryRequest r = requests[i];
        admitJunctionRequest(cars, i, r.pass, roads, moves, conflict, nm, exclusive, s, r, granted, grantedCount);
    }
}
__global__ void resetWinners(int* winners, int nr) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nr) winners[i] = INT_MAX;
}
// Trace-only counters, launched after a step's last stage mark.
__global__ void logOutbox(const Envelope* heads, int ranks, unsigned long long* out) {
    int d = threadIdx.x;
    if (d < ranks) out[d] = heads[d].count;
}
__global__ void countMigrations(const Message* out, const Envelope* heads, int cap, int ranks,
                                unsigned long long* log) {
    int k = blockIdx.x * blockDim.x + threadIdx.x, d = blockIdx.y;
    if (d >= ranks || k >= min(heads[d].count, cap)) return;
    if (out[d * cap + k].owner == d) atomicAdd(log + d, 1ULL);   // message carries authority to d
}
__global__ void countMembership(const Car* cars, Slots slots, int* log) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= slots.capacity || slots.ids[i] < 0) return;
    if (slots.owners[i] != slots.rank) { atomicAdd(log + 1, 1); return; }
    atomicAdd(log, 1);
    int state = cars[i].state;
    if (state == 1 || state == 2) atomicAdd(log + 2, 1);
    else if (state == 0) atomicAdd(log + 3, 1);
}

struct Rank {
    int rank, gpu, ranks, cap, total, nr, nm, nj, phases;
    bool trace;
    Car *a, *b; Road* roads; Movement* moves; int *csr, *jo;
    JunctionSummary summary{}; JunctionSummary* ds; EntryRequest* requests;
    Slots slots;
    lanemap::Map map{}; int roadCells = 0, connectorCells = 0;
    int *junctions, *inBegin, *stopIndex, *stopLine, *scratch; int junctionCount = 0, stopLineCount = 0;
    Message* messages[PHASES]{}; Envelope* heads[PHASES]{};
    cudaEvent_t published[PHASES]{}, consumed[PHASES]{}, reservationReady, reservationConsumed;
    ReservationMessage* reservations; int* reservationKeys; int reservationCount = 0;
    std::vector<int> offsets, lengths, neighbors;
    int *interiorLanes, *boundaryLanes; int interiorCount = 0, boundaryCount = 0;
    mobil::Config mobilConfig = mobil::Config::environment();
    int *legal = nullptr, *winners = nullptr; mobil::Proposal* proposals = nullptr; unsigned long long* changes = nullptr;
    std::vector<cudaEvent_t> marks; unsigned long long *sendLog = nullptr, *migrationLog = nullptr; int* membershipLog = nullptr;

    void select() const { check(cudaSetDevice(gpu)); }
    Rank(int rank_, int gpu_, int ranks_, const Model& model, const std::vector<Car>& initial,
         const std::vector<int>& junctionOwners, int capacityOverride, int steps, bool trace_)
        : rank(rank_), gpu(gpu_), ranks(ranks_), total(initial.size()), nr(model.nr), nm(model.nm), nj(model.nj),
          trace(trace_) {
        select();
        phases = mobilConfig.enabled ? 3 : 2;
        std::vector<Car> visible; std::vector<int> ids, owners, lookup(total, -1);
        for (int id = 0; id < total; ++id) {
            const Car& c = initial[id];
            int owner = authority(c, model.roads.data(), model.moves.data(), junctionOwners.data());
            if (owner == rank || (c.state == 1 && junctionOwners[model.roads[c.edges[c.k]].from] == rank)) {
                lookup[id] = ids.size(); ids.push_back(id); owners.push_back(owner); visible.push_back(c);
            }
        }
        int live = ids.size();
        cap = capacityOverride ? capacityOverride : std::min(total, std::max(256, 2 * live));
        if (cap < live || cap < 1) throw std::runtime_error("Insufficient slot capacity");
        visible.resize(cap); ids.resize(cap, -1); owners.resize(cap, rank);
        for (int i = live; i < cap; ++i) visible[i].state = -1;
        std::vector<int> freeSlots(cap, -1);
        for (int i = live; i < cap; ++i) freeSlots[i - live] = i;
        roads = device(model.roads); moves = device(model.moves); csr = device(model.csr); jo = device(junctionOwners);
        a = device(visible); b = device(visible);
        slots = {cap, total, rank, ranks, device(ids), device(lookup), device(owners), device(freeSlots),
                 device(std::vector<int>{cap - live}), device(std::vector<int>{0}),
                 device(std::vector<unsigned long long>(cap, 0))};
        // Feature junction summary, exactly as the single-device pipeline allocates it.
        summary.capacity = std::max(nr * 8, nm);
        summary.nearest = device(std::vector<float>(summary.capacity)); summary.arrival = device(std::vector<float>(summary.capacity));
        summary.tail = device(std::vector<float>(summary.capacity)); summary.busy = device(std::vector<int>(summary.capacity));
        summary.reserved = device(std::vector<int>(summary.capacity)); summary.owner = device(std::vector<int>(summary.capacity));
        summary.spawn = device(std::vector<int>(summary.capacity)); summary.granted = device(std::vector<int>(nm));
        summary.junctionOffsets = device(model.offsets);
        ds = device(std::vector<JunctionSummary>{summary});
        requests = device(std::vector<EntryRequest>(cap));
        buildLaneMap(model, junctionOwners);
        buildStopLines(model, junctionOwners);
        buildExchange(model, junctionOwners);
        if (mobilConfig.enabled) {
            legal = device(mobil::legalMovements(model.moves)); winners = device(std::vector<int>(nr));
            proposals = device(std::vector<mobil::Proposal>(cap)); changes = device(std::vector<unsigned long long>{0});
        }
        if (trace) {
            marks.resize(size_t(steps) * (STAGES + 1));
            for (auto& e : marks) check(cudaEventCreate(&e));
            sendLog = device(std::vector<unsigned long long>(size_t(steps) * PHASES * ranks));
            migrationLog = device(std::vector<unsigned long long>(size_t(steps) * PHASES * ranks));
            membershipLog = device(std::vector<int>(size_t(steps) * 4));
        }
    }
    // Rows for every lane this rank can see (owned or ghost) and every connector of
    // an owned junction, following upstream LPSim's per-GPU lane maps.
    void buildLaneMap(const Model& model, const std::vector<int>& jo_) {
        std::vector<int> laneOffset(nr * 8, -1), laneCells(nr * 8, 0), moveOffset(nm, -1), moveCells(nm, 0);
        for (int r = 0; r < nr; ++r) {
            const Road& road = model.roads[r];
            if (jo_[road.to] != rank && jo_[road.from] != rank) continue;
            for (int l = 0; l < road.lanes; ++l) {
                laneOffset[r * 8 + l] = roadCells; laneCells[r * 8 + l] = lanemap::cellsFor(road.length);
                roadCells += laneCells[r * 8 + l];
            }
        }
        for (int m = 0; m < nm; ++m) if (jo_[model.moves[m].junction] == rank) {
            moveOffset[m] = connectorCells; moveCells[m] = lanemap::cellsFor(model.moves[m].length);
            connectorCells += moveCells[m];
        }
        std::vector<int> begin(nr * 8 + 1, 0), list(nm, -1);
        for (const auto& m : model.moves) begin[m.in * 8 + m.inLane + 1]++;
        for (int k = 0; k < nr * 8; ++k) begin[k + 1] += begin[k];
        std::vector<int> fill(begin.begin(), begin.end() - 1);
        for (int m = 0; m < nm; ++m) list[fill[model.moves[m].in * 8 + model.moves[m].inLane]++] = m;
        map.laneOffset = device(laneOffset); map.laneCells = device(laneCells);
        map.moveOffset = device(moveOffset); map.moveCells = device(moveCells);
        map.laneMoveBegin = device(begin); map.laneMoves = device(list);
        map.cells = deviceAtLeastOne(std::vector<int>(roadCells, -1));
        map.connectorCells = deviceAtLeastOne(std::vector<int>(connectorCells, -1));
        map.busy = device(std::vector<int>(nm)); map.error = slots.error;
    }
    // One stop-line cell per incoming lane of each owned junction.
    void buildStopLines(const Model& model, const std::vector<int>& jo_) {
        std::vector<std::vector<int>> incoming(nj);
        for (int r = 0; r < nr; ++r) incoming[model.roads[r].to].push_back(r);
        std::vector<int> owned, begin{0}, stop(nr * 8, -1);
        for (int j = 0; j < nj; ++j) if (jo_[j] == rank) {
            owned.push_back(j);
            for (int r : incoming[j]) for (int l = 0; l < model.roads[r].lanes; ++l) stop[r * 8 + l] = stopLineCount++;
            begin.push_back(stopLineCount);
        }
        junctionCount = owned.size();
        junctions = deviceAtLeastOne(owned); inBegin = device(begin); stopIndex = device(stop);
        stopLine = deviceAtLeastOne(std::vector<int>(stopLineCount, -1));
        scratch = deviceAtLeastOne(std::vector<int>(stopLineCount, -1));
    }
    // Neighbour sets, reservation keys, spawn lane split and outboxes (resident design).
    void buildExchange(const Model& model, const std::vector<int>& jo_) {
        offsets.resize(ranks); lengths.resize(ranks);
        std::vector<int> keys;
        for (int d = 0; d < ranks; ++d) {
            offsets[d] = keys.size(); bool neighbor = false;
            for (int e = 0; e < nr; ++e) {
                int from = jo_[model.roads[e].from], to = jo_[model.roads[e].to];
                if (d != rank && ((from == rank && to == d) || (from == d && to == rank))) neighbor = true;
                if (d != rank && from == rank && to == d)
                    for (int lane = 0; lane < model.roads[e].lanes; ++lane) keys.push_back(e * 8 + lane);
            }
            lengths[d] = keys.size() - offsets[d];
            if (neighbor) neighbors.push_back(d);
        }
        reservationCount = keys.size();
        reservationKeys = deviceAtLeastOne(keys);
        check(cudaMalloc(&reservations, std::max(1, reservationCount) * sizeof(ReservationMessage)));
        std::vector<int> local, remote;
        for (int r = 0; r < nr; ++r) if (jo_[model.roads[r].to] == rank)
            for (int lane = 0; lane < model.roads[r].lanes; ++lane)
                (jo_[model.roads[r].from] == rank ? local : remote).push_back(r * 8 + lane);
        interiorCount = local.size(); boundaryCount = remote.size();
        interiorLanes = deviceAtLeastOne(local); boundaryLanes = deviceAtLeastOne(remote);
        for (int phase = 0; phase < phases; ++phase) {
            check(cudaMalloc(&messages[phase], size_t(ranks) * cap * sizeof(Message)));
            check(cudaMalloc(&heads[phase], ranks * sizeof(Envelope)));
            check(cudaEventCreateWithFlags(&published[phase], cudaEventDisableTiming));
            check(cudaEventCreateWithFlags(&consumed[phase], cudaEventDisableTiming));
        }
        check(cudaEventCreateWithFlags(&reservationReady, cudaEventDisableTiming));
        check(cudaEventCreateWithFlags(&reservationConsumed, cudaEventDisableTiming));
    }
    void markStart(int step) { if (trace) check(cudaEventRecord(marks[size_t(step) * (STAGES + 1)])); }
    void mark(int step, Stage stage) { if (trace) check(cudaEventRecord(marks[size_t(step) * (STAGES + 1) + stage + 1])); }
    void scatter(const Car* cars) {
        check(cudaMemsetAsync(map.cells, 0xFF, std::max(1, roadCells) * sizeof(int)));
        check(cudaMemsetAsync(map.connectorCells, 0xFF, std::max(1, connectorCells) * sizeof(int)));
        check(cudaMemsetAsync(map.busy, 0, nm * sizeof(int)));
        lanemap::scatter<<<(cap + 127) / 128, 128>>>(cars, cap, map);
    }
    void motion(float t, int step) {
        select(); markStart(step);
        scatter(a); mark(step, LaneMapBuild);
        check(cudaMemcpyAsync(b, a, cap * sizeof(Car), cudaMemcpyDeviceToDevice));
        advanceLaneMap<<<(cap + 127) / 128, 128>>>(slots.ids, map, a, b, cap, roads, moves, csr, nm, t, .25f, 0, false,
                                                   slots.owners, rank);
        prepareJunctions<<<(std::max(cap, summary.capacity) + 127) / 128, 128>>>(b, cap, moves, .25f, ds);
        check(cudaGetLastError()); mark(step, Motion);
    }
    void junction(float t, int step) {
        select();
        // Post-motion exchange changed visible cars; reset summaries without moving connectors again.
        prepareJunctions<<<(std::max(cap, summary.capacity) + 127) / 128, 128>>>(b, cap, moves, 0, ds);
        resident::resetSpawnIDs<<<(summary.capacity + 127) / 128, 128>>>(ds);
        summarizeSlots<<<(cap + 127) / 128, 128>>>(slots.ids, b, cap, roads, moves, t, 0, ds);
        requestJunctionEntry<<<(cap + 127) / 128, 128>>>(b, cap, roads, moves, csr, nm, t, 0, false, ds, requests);
        filterRequests<<<(cap + 127) / 128, 128>>>(requests, cap, slots.owners, rank, nm);
        if (stopLineCount) {
            check(cudaMemsetAsync(stopLine, 0xFF, stopLineCount * sizeof(int)));
            postStopLineRequests<<<(cap + 127) / 128, 128>>>(b, cap, requests, stopIndex, stopLine, slots.error);
        }
        if (junctionCount) arbitrateStopLines<<<(junctionCount + 127) / 128, 128>>>(b, slots.ids, roads, moves, csr, nm,
            false, ds, requests, junctions, junctionCount, inBegin, stopLine, scratch);
        check(cudaGetLastError()); mark(step, Junction);
    }
    void mobilStep(float t, int step) {
        select(); scatter(b); mark(step, MobilMap);
        resetWinners<<<(nr + 127) / 128, 128>>>(winners, nr);
        mobil::proposeLaneMap<<<(cap + 127) / 128, 128>>>(b, cap, roads, moves, legal, slots.ids, slots.owners, rank,
                                                          mobilConfig, t, 0, map, proposals, winners);
        mobil::commit<<<(cap + 127) / 128, 128>>>(b, cap, slots.ids, proposals, winners, changes);
        check(cudaGetLastError()); mark(step, Mobil);
    }
    // After the step's last mark, so counting is outside every stage duration.
    void logStep(int step) {
        if (!trace) return;
        select();
        for (int phase = 0; phase < phases; ++phase) {
            size_t at = (size_t(step) * PHASES + phase) * ranks;
            logOutbox<<<1, 32>>>(heads[phase], ranks, sendLog + at);
            countMigrations<<<dim3((cap + 127) / 128, ranks), 128>>>(messages[phase], heads[phase], cap, ranks,
                                                                    migrationLog + at);
        }
        countMembership<<<(cap + 127) / 128, 128>>>(b, slots, membershipLog + size_t(step) * 4);
        check(cudaGetLastError());
    }
    unsigned long long laneChanges() const {
        unsigned long long out = 0;
        if (changes) { select(); check(cudaMemcpy(&out, changes, sizeof(out), cudaMemcpyDeviceToHost)); }
        return out;
    }
};

void synchronize(std::vector<std::unique_ptr<Rank>>& ranks) {
    for (auto& r : ranks) { r->select(); check(cudaDeviceSynchronize()); }
}

// Publish/consume protocol from the resident backend; a stream waits only on the
// neighbours whose data it consumes.
void stateExchange(std::vector<std::unique_ptr<Rank>>& ranks, int step, int phase) {
    auto epoch = resident::sequence(step, Phase(phase));
    int count = ranks.size();
    for (auto& r : ranks) {
        r->select();
        if (step) for (int d : r->neighbors) check(cudaStreamWaitEvent(0, ranks[d]->consumed[phase], 0));
        resident::resetOutboxes<<<1, 32>>>(r->heads[phase], count, r->rank, epoch, phase, r->slots.error);
        resident::packSlotsState<<<(r->cap + 127) / 128, 128>>>(r->b, r->slots, r->roads, r->moves, r->jo,
                                                                 r->messages[phase], r->heads[phase], phase);
        resident::finalizeOutboxes<<<1, 32>>>(r->heads[phase], count, r->slots.error);
        check(cudaEventRecord(r->published[phase]));
        r->mark(step, packStage[phase]);
    }
    for (auto& r : ranks) {
        r->select();
        for (int s : r->neighbors) {
            auto& src = ranks[s];
            check(cudaStreamWaitEvent(0, src->published[phase], 0));
            resident::pullState<<<(src->cap + 127) / 128, 128>>>(src->heads[phase], src->messages[phase], src->cap,
                                                                 r->b, r->slots, s, epoch, phase);
        }
        resident::retireSlots<<<(r->cap + 127) / 128, 128>>>(r->b, r->slots, epoch);
        check(cudaEventRecord(r->consumed[phase]));
        check(cudaGetLastError());
        r->mark(step, pullStage[phase]);
    }
}

void reservationExchange(std::vector<std::unique_ptr<Rank>>& ranks, int step, bool overlap) {
    for (auto& r : ranks) {
        r->select();
        if (step) for (int d : r->neighbors) if (r->lengths[d])
            check(cudaStreamWaitEvent(0, ranks[d]->reservationConsumed, 0));
        if (r->reservationCount) packReservations<<<(r->reservationCount + 127) / 128, 128>>>(
            r->ds, r->reservationKeys, r->roads, r->jo, r->reservationCount, r->rank, step, r->reservations);
        check(cudaEventRecord(r->reservationReady));
        // Interior receiving lanes have no remote reservation authority; their spawn
        // writes are disjoint from boundary spawn and can precede peer dependencies.
        if (overlap && r->interiorCount) resident::spawnSlots<<<(r->interiorCount + 127) / 128, 128>>>(
            r->b, r->slots, r->nr, r->ds, r->interiorLanes, r->interiorCount);
        r->mark(step, ReservationPack);
    }
    for (auto& r : ranks) {
        r->select();
        for (int s : r->neighbors) {
            auto& src = ranks[s]; int n = src->lengths[r->rank];
            if (!n) continue;
            check(cudaStreamWaitEvent(0, src->reservationReady, 0));
            unpackReservations<<<(n + 127) / 128, 128>>>(r->ds, src->reservations + src->offsets[r->rank], n);
        }
        check(cudaEventRecord(r->reservationConsumed));
        check(cudaGetLastError());
        r->mark(step, ReservationPull);
    }
}

// Brute-force single-device oracle: the original feature kernels with every
// all-vehicle scan, dense global storage and the serial MOBIL reference.
struct Oracle {
    const Model& model; int n, gpu; Car *a, *b; Road* roads; Movement* moves; int* csr;
    JunctionSummary summary{}; JunctionSummary* ds; EntryRequest* requests; std::vector<Car> host;
    mobil::Config config;
    Oracle(const Model& m, const std::vector<Car>& initial, int gpu_, mobil::Config c)
        : model(m), n(initial.size()), gpu(gpu_), host(initial), config(c) {
        check(cudaSetDevice(gpu));
        a = device(initial); b = device(initial); roads = device(m.roads); moves = device(m.moves); csr = device(m.csr);
        summary.capacity = std::max(m.nr * 8, m.nm);
        summary.nearest = device(std::vector<float>(summary.capacity)); summary.arrival = device(std::vector<float>(summary.capacity));
        summary.tail = device(std::vector<float>(summary.capacity)); summary.busy = device(std::vector<int>(summary.capacity));
        summary.reserved = device(std::vector<int>(summary.capacity)); summary.owner = device(std::vector<int>(summary.capacity));
        summary.spawn = device(std::vector<int>(summary.capacity)); summary.granted = device(std::vector<int>(m.nm));
        summary.junctionOffsets = device(m.offsets);
        ds = device(std::vector<JunctionSummary>{summary}); requests = device(std::vector<EntryRequest>(n));
    }
    void step(float t) {
        check(cudaSetDevice(gpu));
        advance<<<(n + 127) / 128, 128>>>(a, b, n, roads, moves, csr, model.nm, t, .25f, 0, false);
        prepareJunctions<<<(std::max(n, summary.capacity) + 127) / 128, 128>>>(b, n, moves, .25f, ds);
        summarizeJunctions<<<(n + 127) / 128, 128>>>(b, n, roads, moves, t, 0, ds);
        requestJunctionEntry<<<(n + 127) / 128, 128>>>(b, n, roads, moves, csr, model.nm, t, 0, false, ds, requests);
        arbitrateJunctions<<<(model.nj + 127) / 128, 128>>>(b, n, roads, moves, csr, model.nm, model.nj, false, ds, requests);
        spawnJunctionVehicles<<<(model.nr * 8 + 127) / 128, 128>>>(b, n, model.nr, ds);
        check(cudaGetLastError());
        check(cudaMemcpy(host.data(), b, n * sizeof(Car), cudaMemcpyDeviceToHost));
        if (config.enabled) {
            mobil::reference(host, model.roads, model.moves, config, t + .25f, 0);
            check(cudaMemcpy(b, host.data(), n * sizeof(Car), cudaMemcpyHostToDevice));
        }
        std::swap(a, b);
    }
};

std::string describe(int error) {
    switch (error) {
        case lanemap::Collision: return "lane-map cell collision (vehicles closer than 1 m)";
        case lanemap::Invisible: return "vehicle on a lane or connector not mapped on its rank";
        case lanemap::StopLineCollision: return "two stop-line requests on one lane";
        case lanemap::StopLineMissing: return "stop-line request on a lane of an unowned junction";
        default: return "resident protocol error " + std::to_string(error);
    }
}

// Gathers authoritative vehicles by stable ID and checks unique authority, exact
// ghost membership, oracle equality (if given) and physical invariants.
std::vector<Car> inspect(std::vector<std::unique_ptr<Rank>>& ranks, const Model& model, const std::vector<int>& jo,
                         int total, const std::vector<Car>* oracle) {
    std::vector<Car> result(total); std::vector<int> seen(total);
    std::vector<std::vector<int>> ids(ranks.size()); std::vector<std::vector<Car>> local(ranks.size());
    for (auto& r : ranks) {
        r->select(); int error;
        check(cudaMemcpy(&error, r->slots.error, sizeof(int), cudaMemcpyDeviceToHost));
        if (error) throw std::runtime_error("Rank " + std::to_string(r->rank) + ": " + describe(error));
        auto& cars = local[r->rank]; cars.resize(r->cap);
        check(cudaMemcpy(cars.data(), r->b, r->cap * sizeof(Car), cudaMemcpyDeviceToHost));
        auto& localIDs = ids[r->rank]; localIDs.resize(r->cap); std::vector<int> owners(r->cap);
        check(cudaMemcpy(localIDs.data(), r->slots.ids, r->cap * sizeof(int), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(owners.data(), r->slots.owners, r->cap * sizeof(int), cudaMemcpyDeviceToHost));
        for (int slot = 0; slot < r->cap; ++slot) {
            int id = localIDs[slot]; if (id < 0) continue;
            if (id >= total) throw std::runtime_error("Invalid stable ID");
            const Car& c = cars[slot];
            if (owners[slot] != authority(c, model.roads.data(), model.moves.data(), jo.data()))
                throw std::runtime_error("Authority mismatch for vehicle " + std::to_string(id));
            if (owners[slot] == r->rank) { ++seen[id]; result[id] = c; }
        }
    }
    for (int id = 0; id < total; ++id) {
        if (seen[id] != 1) throw std::runtime_error("Missing/duplicate authoritative vehicle " + std::to_string(id));
        if (oracle && std::memcmp(&result[id], &(*oracle)[id], sizeof(Car)))
            throw std::runtime_error("Reference mismatch ID " + std::to_string(id));
    }
    for (auto& r : ranks) {
        std::vector<int> present(total);
        for (int slot = 0; slot < r->cap; ++slot) {
            int id = ids[r->rank][slot]; if (id < 0) continue;
            if (++present[id] != 1 || std::memcmp(&result[id], &local[r->rank][slot], sizeof(Car)))
                throw std::runtime_error("Duplicate slot or stale ghost for vehicle " + std::to_string(id));
        }
        for (int id = 0; id < total; ++id) {
            const Car& c = result[id];
            bool visible = authority(c, model.roads.data(), model.moves.data(), jo.data()) == r->rank ||
                (c.state == 1 && jo[model.roads[c.edges[c.k]].from] == r->rank);
            if (present[id] != int(visible)) throw std::runtime_error("Missing/extra ghost membership");
        }
    }
    validatePhysical(result, model);
    return result;
}

void refuseOptimizations() {
    for (const char* name : {"LPSIM_LEADER_INDEX", "LPSIM_LEADER_SORT", "LPSIM_COMPACT_MOTION", "LPSIM_MOTION_CONTEXT",
                             "LPSIM_JUNCTION_REQUEST_INDEX", "LPSIM_INDEX_POLICY", "LPSIM_SLOT_REBUILD",
                             "LPSIM_EXCHANGE_MODE"})
        if (std::getenv(name)) throw std::runtime_error(std::string(name) +
            " is set; the Phase 1 baseline has no optional optimizations. Unset it.");
}

void writeTrace(std::vector<std::unique_ptr<Rank>>& ranks, const std::filesystem::path& out, int steps) {
    std::ofstream stages(out / "stages.csv"), exchange(out / "exchange.csv"), membership(out / "membership.csv");
    stages << "step,rank,stage,ms\n";
    exchange << "step,phase,source,destination,messages,migrations\n";
    membership << "step,rank,owned,ghosts,owned_active,owned_pending\n";
    int count = ranks.size();
    for (auto& r : ranks) {
        r->select();
        for (int step = 0; step < steps; ++step) for (int s = 0; s < STAGES; ++s) {
            float ms;
            check(cudaEventElapsedTime(&ms, r->marks[size_t(step) * (STAGES + 1) + s],
                                       r->marks[size_t(step) * (STAGES + 1) + s + 1]));
            stages << step << ',' << r->rank << ',' << stageNames[s] << ',' << ms << '\n';
        }
        std::vector<unsigned long long> sends(size_t(steps) * PHASES * count), moved(sends.size());
        std::vector<int> members(size_t(steps) * 4);
        check(cudaMemcpy(sends.data(), r->sendLog, sends.size() * sizeof(sends[0]), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(moved.data(), r->migrationLog, moved.size() * sizeof(moved[0]), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(members.data(), r->membershipLog, members.size() * sizeof(int), cudaMemcpyDeviceToHost));
        for (int step = 0; step < steps; ++step) {
            for (int phase = 0; phase < r->phases; ++phase) for (int d = 0; d < count; ++d) if (d != r->rank) {
                size_t at = (size_t(step) * PHASES + phase) * count + d;
                exchange << step << ',' << phase << ',' << r->rank << ',' << d << ',' << sends[at] << ',' << moved[at] << '\n';
            }
            const int* m = members.data() + size_t(step) * 4;
            membership << step << ',' << r->rank << ',' << m[0] << ',' << m[1] << ',' << m[2] << ',' << m[3] << '\n';
        }
    }
    if (!stages || !exchange || !membership) throw std::runtime_error("Trace write failed");
}
}  // namespace phase1

#ifndef LPSIM_PHASE1_LIBRARY
int main(int argc, char** argv) { try {
    using namespace phase1;
    if (argc != 10) throw std::runtime_error(
        "baseline MODEL SNAPSHOT OWNERS STEPS NEW_OUT RANKS VERIFY(0|1|2) barrier|neighbor CAPACITY(0=auto)");
    refuseOptimizations();
    Model model(argv[1]); std::ifstream input(argv[2], std::ios::binary);
    int n = 0; float start = 0;
    input.read(reinterpret_cast<char*>(&n), 4); input.read(reinterpret_cast<char*>(&start), 4);
    if (!input || n < 1 || !std::isfinite(start)) throw std::runtime_error("Invalid snapshot header");
    std::vector<Car> initial(n); input.read(reinterpret_cast<char*>(initial.data()), size_t(n) * sizeof(Car));
    if (!input) throw std::runtime_error("Truncated snapshot");
    int steps = std::stoi(argv[4]), ranksCount = std::stoi(argv[6]), verify = std::stoi(argv[7]), capacity = std::stoi(argv[9]);
    std::string schedule = argv[8];
    if (ranksCount < 1 || ranksCount > MAX_RANKS || steps < 1 || capacity < 0 || verify < 0 || verify > 2 ||
        (schedule != "barrier" && schedule != "neighbor")) throw std::runtime_error("Invalid options");
    std::vector<int> jo(model.nj); std::ifstream map(argv[3]);
    for (int& owner : jo) if (!(map >> owner) || owner < 0 || owner >= ranksCount)
        throw std::runtime_error("Invalid ownership map");
    int extra; if (map >> extra) throw std::runtime_error("Excess ownership entries");
    for (const auto& c : initial) {
        if (c.n < 2 || c.n > MAX_ROUTE || c.k < 0 || c.k >= c.n || c.state < 0 || c.state > 3)
            throw std::runtime_error("Invalid vehicle route/state");
        for (int k = 0; k < c.n; ++k) if (c.edges[k] < 0 || c.edges[k] >= model.nr ||
            c.lanes[k] < 0 || c.lanes[k] >= model.roads[c.edges[k]].lanes) throw std::runtime_error("Invalid route edge/lane");
        for (int k = 0; k < c.n - 1; ++k) if (c.moves[k] < 0 || c.moves[k] >= model.nm)
            throw std::runtime_error("Invalid route movement");
        if (c.state == 2 && (c.mid < 0 || c.mid >= model.nm)) throw std::runtime_error("Invalid connector");
    }
    validatePhysical(initial, model);
    std::filesystem::path out(argv[5]);
    if (!std::filesystem::create_directory(out)) throw std::runtime_error("Output must be a new directory");
    bool logical = std::getenv("LPSIM_LOGICAL") != nullptr;
    bool trace = std::getenv("LPSIM_PHASE1_TRACE") && std::string(std::getenv("LPSIM_PHASE1_TRACE")) == "1";
    int deviceCount = 0; check(cudaGetDeviceCount(&deviceCount));
    if (!logical && deviceCount < ranksCount) throw std::runtime_error("Fewer CUDA devices than ranks");
    for (int d = 0; d < ranksCount && !logical; ++d) {
        check(cudaSetDevice(d));
        for (int s = 0; s < ranksCount; ++s) if (s != d) {
            int access; check(cudaDeviceCanAccessPeer(&access, d, s));
            if (!access) throw std::runtime_error("CUDA peer access unavailable between devices");
            auto e = cudaDeviceEnablePeerAccess(s, 0);
            if (e == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError(); else check(e);
        }
    }
    std::vector<std::unique_ptr<Rank>> ranks;
    for (int r = 0; r < ranksCount; ++r)
        ranks.emplace_back(new Rank(r, logical ? 0 : r, ranksCount, model, initial, jo, capacity, steps, trace));
    bool mobilEnabled = ranks[0]->mobilConfig.enabled;
    std::unique_ptr<Oracle> oracle;
    if (verify == 1) oracle.reset(new Oracle(model, initial, 0, ranks[0]->mobilConfig));
    synchronize(ranks);
    bool barrier = schedule == "barrier";
    auto begin = std::chrono::steady_clock::now(); double verificationMs = 0;
    std::vector<Car> result;
    for (int step = 0; step < steps; ++step) {
        float t = start + step * .25f;
        for (auto& r : ranks) r->motion(t, step);
        if (barrier) synchronize(ranks);
        stateExchange(ranks, step, 0);
        if (barrier) synchronize(ranks);
        for (auto& r : ranks) r->junction(t, step);
        if (barrier) synchronize(ranks);
        reservationExchange(ranks, step, !barrier);
        if (barrier) synchronize(ranks);
        for (auto& r : ranks) {
            r->select();
            if (!barrier) {
                if (r->boundaryCount) resident::spawnSlots<<<(r->boundaryCount + 127) / 128, 128>>>(
                    r->b, r->slots, model.nr, r->ds, r->boundaryLanes, r->boundaryCount);
            } else resident::spawnSlots<<<(model.nr * 8 + 127) / 128, 128>>>(r->b, r->slots, model.nr, r->ds);
            check(cudaGetLastError()); r->mark(step, Spawn);
        }
        stateExchange(ranks, step, 1);
        if (mobilEnabled) {
            for (auto& r : ranks) r->mobilStep(t + .25f, step);
            // Lane changes alter full-Car state; publish before any neighbour's next motion.
            stateExchange(ranks, step, 2);
        } else for (auto& r : ranks) {   // keep one mark per stage for uniform traces
            r->select(); for (Stage s : {MobilMap, Mobil, Pack2, Pull2}) r->mark(step, s);
        }
        for (auto& r : ranks) r->logStep(step);
        if (barrier || verify) synchronize(ranks);
        if (verify) {
            auto v = std::chrono::steady_clock::now();
            if (oracle) oracle->step(t);
            result = inspect(ranks, model, jo, n, oracle ? &oracle->host : nullptr);
            verificationMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - v).count();
        }
        if (step + 1 < steps) for (auto& r : ranks) std::swap(r->a, r->b);
    }
    synchronize(ranks);
    double wallMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
    if (!verify) result = inspect(ranks, model, jo, n, nullptr);
    std::ofstream final(out / "final.bin", std::ios::binary); float end = start + steps * .25f;
    final.write(reinterpret_cast<char*>(&n), 4); final.write(reinterpret_cast<char*>(&end), 4);
    final.write(reinterpret_cast<const char*>(result.data()), size_t(n) * sizeof(Car));
    if (trace) writeTrace(ranks, out, steps);
    unsigned long long laneChanges = 0; for (auto& r : ranks) laneChanges += r->laneChanges();
    std::ofstream metrics(out / "metrics.json");
    metrics << "{\"backend\":\"phase1_lanemap_resident\",\"schedule\":\"" << schedule << "\",\"ranks\":" << ranksCount
        << ",\"steps\":" << steps << ",\"vehicles\":" << n << ",\"logical\":" << (logical ? "true" : "false")
        << ",\"verify\":" << verify << ",\"oracle\":" << (oracle ? "\"brute_force_feature_kernels\"" : "null")
        << ",\"trace\":" << (trace ? "true" : "false") << ",\"wall_ms\":" << wallMs
        << ",\"verification_ms\":" << verificationMs << ",\"message_bytes\":" << sizeof(Message)
        << ",\"reservation_message_bytes\":" << sizeof(ReservationMessage)
        << ",\"neighbour_lookup\":\"lanemap_1m_cells\",\"optimizations\":[]"
        << ",\"mobil_enabled\":" << (mobilEnabled ? "true" : "false") << ",\"mobil_changes\":" << laneChanges
        << ",\"per_rank\":[";
    for (int r = 0; r < ranksCount; ++r) {
        auto& k = *ranks[r];
        metrics << (r ? "," : "") << "{\"rank\":" << r << ",\"slots\":" << k.cap << ",\"lanemap_road_cells\":" << k.roadCells
            << ",\"lanemap_connector_cells\":" << k.connectorCells << ",\"owned_junctions\":" << k.junctionCount
            << ",\"stop_lines\":" << k.stopLineCount << ",\"neighbours\":" << k.neighbors.size()
            << ",\"reservation_keys_out\":" << k.reservationCount << "}";
    }
    metrics << "]}\n";
    if (!final || !metrics) throw std::runtime_error("Output write failed");
    std::cout << "PASS phase1 baseline " << steps << " steps, " << ranksCount << " ranks; wall_ms=" << wallMs
              << " verify=" << verify << '\n';
    return 0;
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; } }
#endif
