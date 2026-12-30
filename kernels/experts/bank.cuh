// SPDX-License-Identifier: Apache-2.0
// One bank for all that a layer's rows miss. The quarters come beside the
// layer's own attention, some with each piece: first the ones that the rows
// routed so far ask for, most rows first, then the ones this chat used most.
// What is still absent after the last routing comes beside the first product.
#pragma once

namespace {
namespace bank {
using Choose = experts_bank_choose_t;
using Bring = experts_bank_bring_t;
using Call = experts_bank_sweep_t;
using sweep::Bands;
using sweep::Limit;
using sweep::Strip;
constexpr int Pieces = 9;

struct Arrival {
  int expert, place;
};

// Whoever changes `at` lets no copy of an earlier list start after its own.
// A list stays as it is from the choice to the copy, which another queue
// may begin only when the next piece is under way. So each has its own.
struct Table {
  int tag, at[E];                      // the layer's number plus one, 0: empty. An expert's place, -1: none
  int counted, visits[E];              // so many rows are in `visits`
  int size[Pieces + 1];
  Arrival list[Pieces + 1][E];         // the last one: after all routing
};
static_assert(sizeof(Table) == 8460 * sizeof(int));

template<class A>
__device__ __forceinline__ void fault(const A& a, unsigned code = placed::BadPlacement) {
  atomicCAS(static_cast<unsigned*>(a.status), 0u, code);
}

// From `count` quarters in four planes to `places` of them.
__host__ __device__ inline keeper::Request planes(const void* source, int count, void* to, int places) {
  const auto* gate = static_cast<const uint8_t*>(source);
  const auto* down = gate + count * placed::GateBytes;
  keeper::Request r{};
  r.slots = places;
  r.cache = to;
  r.up = gate;
  r.up_scale = gate + count * placed::Gate;
  r.down = down;
  r.down_scale = down + count * placed::Down;
  return r;
}

// One thread per expert. A writer of another chat may have changed the
// directory since the last piece: what it brought in gives its place back,
// what it threw out is absent now. `Last`: all that a row asks for and no more.
struct Wanted {
  Choose a;
  const unsigned* processor;
};
template<bool Last>
__global__ void choose(Wanted w) {
  const auto& a = w.a;
  const int t = threadIdx.x;
  auto* table = static_cast<Table*>(a.table);
  const auto* ids = static_cast<const int*>(a.ids);
  const bool opens = !Last && a.piece == 0;
  __shared__ int visits[E], taken[E];
  __shared__ uint64_t keys[E];
  visits[t] = opens ? 0 : table->visits[t];
  taken[t] = 0;
  bool bad = !opens && (table->tag != a.layer + 1 || table->counted != a.first);
  __syncthreads();
  for (int i = a.first * TOP + t; i < a.routed * TOP; i += E) {
    const int id = ids[i];
    if (unsigned(id) >= E) bad = true;
    else atomicAdd(visits + id, 1);
  }
  const int slot = placed::slot(a, t);
  int here = opens || slot >= 0 ? -1 : table->at[t];
  if (here < -1 || here >= a.width || (here >= 0 && atomicExch(taken + here, 1))) bad = true;
  if (__syncthreads_or(bad)) {
    if (!t) fault(a), table->tag = 0;
    return;
  }
  const bool wanted = slot < 0 && here < 0 && (!Last || (visits[t] && !(w.processor && w.processor[t])));
  const uint64_t key = !wanted ? 0 :
      uint64_t(visits[t]) << 40 | uint64_t(static_cast<const unsigned*>(a.history)[t]) << 9 | uint64_t(E - t);
  keys[t] = key;
  __syncthreads();
  int rank = 0;
#pragma unroll 8
  for (int i = 0; i < E; ++i) rank += keys[i] > key;
  const bool comes = wanted && rank < (Last ? a.width : a.quota);
  if (comes) {
    for (int i = 0, before = rank; i < a.width; ++i)
      if (!taken[i] && before-- == 0) {
        here = i;
        break;
      }
    // There are as many places as experts that a layer can miss.
    if (here < 0) fault(a), here = 0;
    table->list[a.piece][rank] = {t, here};
  }
  table->at[t] = here;
  table->visits[t] = visits[t];
  const int size = __syncthreads_count(comes);
  if (!t) {
    if (opens)
      for (int i = 1; i <= Pieces; ++i) table->size[i] = 0;
    table->size[a.piece] = size;
    table->counted = a.routed;
    table->tag = a.layer + 1;
  }
}

__device__ __forceinline__ void copy(const Table* table, int piece, const keeper::Request& r) {
  const int at = blockIdx.x * blockDim.x + threadIdx.x;
  for (int i = 0; i < table->size[piece]; ++i) {
    const Arrival next = table->list[piece][i];
    keeper::copy(r, {next.place, -1, next.expert, keeper::Phase::Arriving}, at, ahead::CopyThreads);
  }
}

__global__ void bring(Bring a) {
  const auto* table = static_cast<const Table*>(a.table);
  if (table->tag != a.layer + 1 || unsigned(table->size[a.piece]) > unsigned(a.width)) return fault(a);
  copy(table, a.piece, planes(a.source, E, a.pool, a.width));
}

// A queue of tiles for the gates of what is there, one for the gates of what
// the first product brings, and one for each band of the second product.
struct Schedule {
  int present, tiles, next[2 + Bands];
  Tile tile[E + Limit * TOP / Strip::Tall];
};
static_assert(sizeof(Schedule) <= 5760 * 16);

// One thread per expert assigns a consecutive run of tiles. The order within
// a run is immaterial. The permutation holds the processor's routes too, so
// that a route's number is its place in the group.
__global__ void arrange(Call a) {
  const int t = threadIdx.x;
  const auto* ids = static_cast<const int*>(a.ids);
  auto* plan = static_cast<Schedule*>(a.plan);
  auto* order = static_cast<unsigned*>(a.order);
  auto* table = static_cast<Table*>(a.table);
  __shared__ int counts[E], cursor[E], tiles[E], late[E];
  if (!t) plan->present = plan->tiles = 0;
  if (t < 2 + Bands) plan->next[t] = 0;
  late[t] = 0;
  __syncthreads();
  if (table->tag != a.layer + 1) return;  // the choice has said why
  if (t < table->size[Pieces]) late[table->list[Pieces][t].expert] = 1;
  const int slot = placed::slot(a, t), place = slot >= 0 ? slot : table->at[t];
  const int routes = table->visits[t];
  const bool skipped = a.selected && static_cast<const unsigned*>(a.selected)[t];
  counts[t] = routes;
  tiles[t] = skipped ? 0 : (routes + Strip::Tall - 1) / Strip::Tall;
  if (__syncthreads_or(tiles[t] && (place < 0 || place >= (slot >= 0 ? a.slots : a.width)))) {
    if (!t) fault(a);
    return;
  }
  int row = 0, before = 0, present = 0;
  for (int i = 0; i < E; ++i) {
    if (i < t) row += counts[i];
    if (i < t && late[i] == late[t]) before += tiles[i];
    if (!late[i]) present += tiles[i];
  }
  if (late[t]) before += present;
  cursor[t] = row;
  for (int i = 0; i < tiles[t]; ++i)
    plan->tile[before + i] = {place, row + i * Strip::Tall, min(Strip::Tall, routes - i * Strip::Tall), slot >= 0};
  int all = 0;
  if (!t)
    for (int i = 0; i < E; ++i) all += tiles[i];
  if (!t) plan->present = present, plan->tiles = all, table->tag = 0;
  __syncthreads();
  for (int i = t; i < a.rows * TOP; i += E) order[atomicAdd(cursor + ids[i], 1)] = i;
}

struct Product {
  Call a;
  keeper::Request pool, arrivals;
  int band;
};

enum class Stage { There, Late, Down };

// No block waits for another one. The arrivals' own gates are a launch behind.
template<Stage S>
__global__ void __launch_bounds__(Strip::Threads, 2) product(Product p) {
  constexpr bool Second = S == Stage::Down;
  constexpr int Parts = Second ? sweep::Width / 128 : INTER / 64;
  const auto& a = p.a;
  if (S == Stage::There && blockIdx.x < ahead::CopyThreads / Strip::Threads)
    return copy(static_cast<const Table*>(a.table), Pieces, p.arrivals);
  auto* plan = static_cast<Schedule*>(a.plan);
  const auto* perm = static_cast<const unsigned*>(a.order);
  __shared__ Item item;
  __shared__ int local;
  __shared__ Shared<Strip, std::conditional_t<Second, Down, Up>> shared;
  const volatile Item& now = item;
  for (;;) {
    if (!threadIdx.x) {
      const int first = S == Stage::Late ? plan->present : 0, end = S == Stage::There ? plan->present : plan->tiles;
      const int number = first * Parts + atomicAdd(plan->next + (Second ? 2 + p.band : int(S)), 1);
      item.part = -1;
      if (number < end * Parts) {
        const Tile tile = plan->tile[number / Parts];
        item = {tile.expert, tile.first, tile.rows, number % Parts};
        local = tile.pad;
      }
    }
    __syncthreads();
    if (now.part < 0) return;
    const auto* code = static_cast<const uint2*>(Second ? p.pool.down : p.pool.up);
    const auto* scale = static_cast<const uint8_t*>(Second ? p.pool.down_scale : p.pool.up_scale);
    if (local) placed::planes<Second>(a, code, scale);
    auto work = [&](auto groups) {
      constexpr int G = decltype(groups)::value;
      if constexpr (Second) {
        down_tile<Strip, G, sweep::Width>(code, scale, static_cast<const uint4*>(a.mid), perm,
                                          static_cast<half*>(a.band), now, p.band * Parts + now.part, shared);
      } else {
        up_tile<Strip, G>(code, scale, static_cast<const uint4*>(a.hidden), perm, static_cast<half*>(a.mid), now, shared);
      }
    };
    if (now.rows <= 16) work(std::integral_constant<int, 2>{});
    else if (now.rows <= 40) work(std::integral_constant<int, 5>{});
    else work(std::integral_constant<int, Strip::Tall / 8>{});
    __syncthreads();
  }
}

// flash_join's six fused additions and its first rounding, without the
// processor's routes: their band holds what an earlier layer left there.
struct Join {
  Call a;
  int band;
};
__global__ void join(Join from) {
  const auto& a = from.a;
  constexpr int Across = sweep::Width / 4;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = i / Across, col = i % Across;
  if (row >= a.rows) return;
  const auto* selected = static_cast<const unsigned*>(a.selected);
  float x = 0, y = 0, z = 0, w = 0;
#pragma unroll
  for (int j = 0; j < TOP; ++j) {
    const int route = row * TOP + j;
    if (selected && selected[static_cast<const int*>(a.ids)[route]]) continue;
    const uint2 v = static_cast<const uint2*>(a.band)[route * Across + col];
    const float gain = static_cast<const float*>(a.gains)[route];
    const float2 lo = __half22float2(*reinterpret_cast<const half2*>(&v.x));
    const float2 hi = __half22float2(*reinterpret_cast<const half2*>(&v.y));
    x = __fmaf_rn(gain, lo.x, x);
    y = __fmaf_rn(gain, lo.y, y);
    z = __fmaf_rn(gain, hi.x, z);
    w = __fmaf_rn(gain, hi.y, w);
  }
  static_cast<uint2*>(a.hidden)[row * (H / 4) + from.band * Across + col] =
      make_uint2(as_bits(__floats2half2_rn(x, y)), as_bits(__floats2half2_rn(z, w)));
}

// The keeper lets in only experts that a card's tiles used, all of which lie
// in the bank. Its list has their numbers.
struct Kept {
  Call a;
  keeper::Request to;
};
__global__ void promote(Kept k) {
  const auto& a = k.a;
  const auto* table = static_cast<const Table*>(a.table);
  const auto* batch = static_cast<const keeper::Batch*>(a.mid);
  for (int i = 0; i < batch->count; ++i) {
    auto move = batch->list[i];
    move.next_id = table->at[move.next_id];
    if (unsigned(move.next_id) >= unsigned(a.width)) return fault(a);
    keeper::copy(k.to, move, blockIdx.x * blockDim.x + threadIdx.x, blockDim.x * gridDim.x);
  }
}

honeypot::Kernels programs(choose<false>, choose<true>, bring, arrange, product<Stage::There>, product<Stage::Late>,
                           product<Stage::Down>, join, promote);

int32_t run(const char* name, const Call& a, void* queue) {
  using honeypot::launch;
  if (a.first >= a.rows || a.width < E - a.slots) return honeypot::refuse(name, "invalid rows or bank");
  const auto* processor = static_cast<const unsigned*>(a.selected);
  const Choose rest{a.status, a.layer, Pieces, a.rows, a.first, a.rows, a.ids, a.slots, a.places, a.history,
                    E, a.width, a.table};
  if (int e = launch(name, choose<true>, 1, E, {rest, processor}, queue)) return e;
  if (int e = launch(name, arrange, 1, E, a, queue)) return e;
  Product p{a, planes(a.pool, a.width, nullptr, 0), planes(a.source, E, a.pool, a.width), 0};
  constexpr int Threads = Strip::Threads, Blocks = Units * 2, Copies = ahead::CopyThreads / Threads;
  if (int e = launch(name, product<Stage::There>, Blocks + Copies, Threads, p, queue)) return e;
  if (int e = launch(name, product<Stage::Late>, Blocks, Threads, p, queue)) return e;
  for (int& b = p.band; b < Bands; ++b) {
    if (int e = launch(name, product<Stage::Down>, Blocks, Threads, p, queue)) return e;
    if (int e = launch(name, join, (a.rows * (sweep::Width / 4) + 255) / 256, 256, {a, b}, queue)) return e;
  }
  auto keep = planes(a.pool, a.width, a.cache, a.slots);
  keep.status = a.status;
  keep.rows = a.rows;
  keep.ids = a.ids;
  keep.places = a.places;
  keep.history = a.history;
  keep.moves = a.mid;
  if (int e = keeper::withdraw(name, keep, queue, processor)) return e;
  if (int e = launch(name, promote, 160, 128, {a, keep}, queue)) return e;
  return keeper::finish(name, keep, queue);
}
}  // namespace bank
}  // namespace

int32_t experts_bank_choose(const experts_bank_choose_t* d, void* queue) {
  if (d->first > d->routed || d->routed > d->rows || (d->piece == 0) != (d->routed == 0) || d->width < E - d->slots)
    return honeypot::refuse(__func__, "invalid rows or bank");
  return honeypot::launch(__func__, bank::choose<false>, 1, E, {*d, nullptr}, queue);
}

int32_t experts_bank_bring(const experts_bank_bring_t* d, void* queue) {
  return honeypot::launch(__func__, bank::bring, ahead::CopyThreads / 128, 128, *d, queue);
}

int32_t experts_bank_sweep(const experts_bank_sweep_t* d, void* queue) { return bank::run(__func__, *d, queue); }
