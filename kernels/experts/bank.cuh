// SPDX-License-Identifier: Apache-2.0
// One bank for all that a layer's rows miss. Its quarters travel on a queue
// beside the main one. The rows of a large group ask for nearly every expert,
// so all absent ones of the next layer come as soon as this layer's products
// have used their places: gate and up behind the first products, down behind
// the second ones. Of a small group some come with each piece's attention,
// first the ones that the rows routed so far ask for, most rows first. What is
// still absent after the last routing comes beside the products of the rest.
#pragma once
#include "bank_tile.cuh"

namespace {
namespace bank {
using keeper::Half;
constexpr int Width = 256, Bands = H / Width, Limit = 33252;  // a band's columns; the rows of eight pieces and a prompt's end
using Strip = bank_tile::Form;
static_assert(Strip::Tall % 8 == 0 && H % Width == 0);

struct Arrival {
  int expert, place;
};
// What a choice sends for. The host reads it and does the copying.
struct Arrivals {
  int size, pad;
  Arrival list[E];
};
static_assert(sizeof(Arrivals) == 770 * sizeof(int));

struct Table {
  int tag, at[E];                      // the layer's number plus one, 0: empty. An expert's place, -1: none
  int counted, visits[E];              // so many rows are in `visits`
  int pad[2];
  keeper::Batch moves;                 // what the keeper takes over
};
static_assert(sizeof(Table) == 2312 * sizeof(int));

template<class A>
__device__ __forceinline__ void fault(const A& a, unsigned code = placed::BadPlacement) {
  atomicCAS(static_cast<unsigned*>(a.status), 0u, code);
}

// One thread per expert. A writer of another chat may have changed the
// directory since the last choice: what it brought in gives its place back,
// what it threw out is absent now. A layer's first choice begins with an empty
// bank, or with what was sent for it before the group had come so far.
// `Last`: all that a row asks for and the processor does not compute.
struct Wanted {
  experts_bank_choose_t a;
  const unsigned* processor;
};
template<bool Last>
__global__ void choose(Wanted w) {
  const auto& a = w.a;
  const int t = threadIdx.x;
  auto* table = static_cast<Table*>(a.table);
  auto* arrivals = static_cast<Arrivals*>(a.arrivals);
  const auto* ids = static_cast<const int*>(a.ids);
  const bool opens = !Last && a.piece == 0, ours = table->tag == a.layer + 1;
  __shared__ int visits[E], taken[E], coming[E];
  __shared__ uint64_t keys[E];
  visits[t] = opens ? 0 : table->visits[t];
  taken[t] = 0;
  bool bad = !opens && (!ours || table->counted != a.first);
  if (!t) arrivals->size = 0;
  __syncthreads();
  for (int i = a.first * TOP + t; i < a.routed * TOP; i += E) {
    const int id = ids[i];
    if (unsigned(id) >= E) bad = true;
    else atomicAdd(visits + id, 1);
  }
  const int slot = placed::slot(a, t);
  int here = (opens && !ours) || slot >= 0 ? -1 : table->at[t];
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
  // In the order of their numbers, so that neighbours can travel in one copy.
  coming[t] = comes;
  __syncthreads();
  if (comes) {
    int number = 0;
    for (int i = 0; i < t; ++i) number += coming[i];
    for (int i = 0, before = number; i < a.width; ++i)
      if (!taken[i] && before-- == 0) {
        here = i;
        break;
      }
    // There are as many places as experts that a layer can miss.
    if (here < 0) fault(a), here = 0;
    arrivals->list[number] = {t, here};
  }
  table->at[t] = here;
  table->visits[t] = visits[t];
  const int size = __syncthreads_count(comes);
  if (!t) {
    arrivals->size = size;
    table->counted = a.routed;
    table->tag = a.layer + 1;
  }
}

// The host's copies say the same as this.
template<Half H>
__global__ void bring(experts_bank_bring_t a) {
  const auto* arrivals = static_cast<const Arrivals*>(a.arrivals);
  if (unsigned(arrivals->size) > unsigned(a.width)) return fault(a);
  const int at = blockIdx.x * blockDim.x + threadIdx.x;
  for (int i = 0; i < arrivals->size; ++i) {
    const Arrival next = arrivals->list[i];
    keeper::copy<H>(placed::among(a.source, E, next.expert), placed::among(a.pool, a.width, next.place), at, blockDim.x * gridDim.x);
  }
}

// Tiles grouped by expert: first what is already there, then late arrivals.
struct Schedule {
  int present, tiles;
  Tile tile[E + Limit * TOP / Strip::Tall];
};
static_assert(sizeof(Schedule) <= 5760 * 16);

// One thread per expert assigns a consecutive run of tiles. The order within
// a run is immaterial. The permutation holds the processor's routes too, so
// that a route's number is its place in the group.
__global__ void arrange(experts_bank_rest_t a) {
  const int t = threadIdx.x;
  const auto* ids = static_cast<const int*>(a.ids);
  auto* plan = static_cast<Schedule*>(a.plan);
  auto* order = static_cast<unsigned*>(a.order);
  auto* table = static_cast<Table*>(a.table);
  const auto* arrivals = static_cast<const Arrivals*>(a.arrivals);
  __shared__ int counts[E], cursor[E], tiles[E], late[E];
  if (!t) plan->present = plan->tiles = 0;
  late[t] = 0;
  __syncthreads();
  if (table->tag != a.layer + 1) return;  // the choice has said why
  if (t < arrivals->size) late[arrivals->list[t].expert] = 1;
  const int slot = placed::slot(a, t), place = slot >= 0 ? slot : table->at[t];
  const int routes = table->visits[t];
  const bool skipped = a.selected && static_cast<const unsigned*>(a.selected)[t];
  counts[t] = routes;
  tiles[t] = skipped ? 0 : (routes + Strip::Tall - 1) / Strip::Tall;
  if (__syncthreads_or(tiles[t] && slot < 0 && unsigned(place) >= unsigned(a.width))) {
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
  void* status;
  const void* in;                      // the rows, or what the first products made of them for each route
  void* out;
  void* plan;
  const void* order;
  const void* cache;                   // the places of all layers
  const void* pool;                    // the bank
  int width;
  int number;                          // of a band, or 1 for the gates of the last arrivals
};

// No block waits for another one, nor for an arrival. Direct blockIdx dispatch
// keeps an expert's parts and tiles in hardware wave lockstep for L2 reuse.
template<bool Second>
__global__ void __launch_bounds__(Strip::Threads, 2) product(Product p) {
  constexpr int Parts = Second ? 1 : (INTER + 127) / 128;
  const auto* plan = static_cast<const Schedule*>(p.plan);
  const auto* perm = static_cast<const unsigned*>(p.order);
  using M = std::conditional_t<Second, Down, Up>;
  __shared__ Item item;
  __shared__ int place;                // of a resident, or -1: the item names a place in the bank
  __shared__ bank_tile::Scratch<M> scratch;
  const volatile Item& now = item;
  if (!threadIdx.x) {
    const int first = !Second && p.number ? plan->present : 0, end = Second || p.number ? plan->tiles : plan->present;
    const int count = end - first;
    const int idx = int(blockIdx.x);
    item.part = -1;
    if (idx < count * Parts) {
      const Tile tile = plan->tile[first + idx / Parts];
      place = tile.pad ? tile.expert : -1;
      item = {tile.pad ? 0 : tile.expert, tile.first, tile.rows, idx % Parts};
    }
  }
  __syncthreads();
  if (now.part < 0) return;
  const auto bank = placed::among(p.pool, p.width, 0);
  const auto* code = reinterpret_cast<const uint2*>(Second ? bank.down : bank.gate);
  const auto* scale = reinterpret_cast<const uint2*>(Second ? bank.down_scale : bank.gate_scale);
  if (place >= 0) placed::planes<Second>(p, place, code, scale);
  auto work = [&](auto groups) {
    constexpr int G = decltype(groups)::value;
    if constexpr (Second) {
      bank_tile::down<G, Width>(code, scale, static_cast<const uint4*>(p.in), perm,
                                static_cast<half*>(p.out), now, p.number, scratch);
    } else {
      bank_tile::gate_up<G>(code, scale, static_cast<const uint4*>(p.in), perm,
                            static_cast<half*>(p.out), now, scratch);
    }
  };
  if (now.rows <= 16) work(std::integral_constant<int, 2>{});
  else if (now.rows <= 32) work(std::integral_constant<int, 4>{});
  else work(std::integral_constant<int, Strip::Tall / 8>{});
}

// flash_join's six fused additions and its first rounding, without the
// processor's routes: their band holds what an earlier layer left there.
struct Join {
  experts_bank_down_t a;
  int band;
};
template<bool Split>
__global__ void join(Join from) {
  const auto& a = from.a;
  constexpr int Across = Width / 4;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = i / Across, col = i % Across;
  if (row >= a.rows) return;
  const auto* band = static_cast<const uint2*>(a.band) + (row * TOP) * Across + col;
  const auto* gains = static_cast<const float*>(a.gains) + row * TOP;
  float x = 0, y = 0, z = 0, w = 0;
  if constexpr (!Split) {
    uint2 v[TOP];
    float g[TOP];
#pragma unroll
    for (int j = 0; j < TOP; ++j) {
      v[j] = __ldcs(band + j * Across);
      g[j] = __ldg(gains + j);
    }
#pragma unroll
    for (int j = 0; j < TOP; ++j) {
      const float2 lo = __half22float2(*reinterpret_cast<const half2*>(&v[j].x));
      const float2 hi = __half22float2(*reinterpret_cast<const half2*>(&v[j].y));
      x = __fmaf_rn(g[j], lo.x, x);
      y = __fmaf_rn(g[j], lo.y, y);
      z = __fmaf_rn(g[j], hi.x, z);
      w = __fmaf_rn(g[j], hi.y, w);
    }
  } else {
    const auto* selected = static_cast<const unsigned*>(a.selected);
    const auto* ids = static_cast<const int*>(a.ids) + row * TOP;
#pragma unroll
    for (int j = 0; j < TOP; ++j) {
      if (selected[ids[j]]) continue;
      const uint2 v = __ldcs(band + j * Across);
      const float gain = __ldg(gains + j);
      const float2 lo = __half22float2(*reinterpret_cast<const half2*>(&v.x));
      const float2 hi = __half22float2(*reinterpret_cast<const half2*>(&v.y));
      x = __fmaf_rn(gain, lo.x, x);
      y = __fmaf_rn(gain, lo.y, y);
      z = __fmaf_rn(gain, hi.x, z);
      w = __fmaf_rn(gain, hi.y, w);
    }
  }
  __stcs(static_cast<uint2*>(a.hidden) + row * (H / 4) + from.band * Across + col,
         make_uint2(as_bits(__floats2half2_rn(x, y)), as_bits(__floats2half2_rn(z, w))));
}

// The keeper lets in only experts that a card's tiles used, all of which lie
// in the bank. Its list has their numbers.
template<Half H>
__global__ void promote(experts_bank_keep_t a) {
  const auto* table = static_cast<const Table*>(a.table);
  const auto& batch = table->moves;
  for (int i = 0; i < batch.count; ++i) {
    const auto& move = batch.list[i];
    const int from = table->at[move.next_id];
    if (unsigned(from) >= unsigned(a.width)) return fault(a);
    keeper::copy<H>(placed::among(a.pool, a.width, from), placed::in_place(a.cache, move.slot),
                    blockIdx.x * blockDim.x + threadIdx.x, blockDim.x * gridDim.x);
  }
}

honeypot::Kernels programs(choose<false>, choose<true>, bring<Half::Gate>, bring<Half::Down>, bring<Half::Both>, arrange,
                           product<false>, product<true>, join<false>, join<true>, promote<Half::Gate>, promote<Half::Down>);
inline int max_tiles(int rows) { return min(E + rows * TOP / Strip::Tall, E + Limit * TOP / Strip::Tall); }
}  // namespace bank
}  // namespace

int32_t experts_bank_choose(const experts_bank_choose_t* d, void* queue) {
  if (d->first > d->routed || d->routed > d->rows || (d->piece == 0) != (d->routed == 0) )
    return honeypot::refuse(__func__, "invalid rows");
  return honeypot::launch(__func__, bank::choose<false>, 1, E, {*d, nullptr}, queue);
}

int32_t experts_bank_bring(const experts_bank_bring_t* d, void* queue) {
  using bank::bring;
  const auto kernel = d->half == 0 ? bring<keeper::Half::Gate> : d->half == 1 ? bring<keeper::Half::Down> : bring<keeper::Half::Both>;
  return honeypot::launch(__func__, kernel, Units, 128, *d, queue);
}

int32_t experts_bank_rest(const experts_bank_rest_t* d, void* queue) {
  if (d->first >= d->rows) return honeypot::refuse(__func__, "invalid rows");
  const experts_bank_choose_t rest{d->status, d->layer, 1, d->rows, d->first, d->rows, d->ids, d->slots, d->places, d->history,
                                   E, d->width, d->table, d->arrivals};
  if (int e = honeypot::launch(__func__, bank::choose<true>, 1, E, {rest, static_cast<const unsigned*>(d->selected)}, queue)) return e;
  return honeypot::launch(__func__, bank::arrange, 1, E, *d, queue);
}

int32_t experts_bank_gate(const experts_bank_gate_t* d, void* queue) {
  constexpr int UpParts = (INTER + 127) / 128;
  const bank::Product p{d->status, d->hidden, d->mid, d->plan, d->order, d->cache, d->pool, d->width, d->late};
  return honeypot::launch(__func__, bank::product<false>, bank::max_tiles(d->rows) * UpParts, bank::Strip::Threads, p, queue);
}

int32_t experts_bank_down(const experts_bank_down_t* d, void* queue) {
  bank::Product p{d->status, d->mid, d->band, d->plan, d->order, d->cache, d->pool, d->width, 0};
  const int tiles = bank::max_tiles(d->rows);
  for (int& b = p.number; b < bank::Bands; ++b) {
    if (int e = honeypot::launch(__func__, bank::product<true>, tiles, bank::Strip::Threads, p, queue)) return e;
    if (int e = honeypot::launch(__func__, d->selected ? bank::join<true> : bank::join<false>,
                                 (d->rows * (bank::Width / 4) + 255) / 256, 256, {*d, b}, queue)) return e;
  }
  return 0;
}

int32_t experts_bank_keep(const experts_bank_keep_t* d, void* queue) {
  using honeypot::launch;
  auto* table = static_cast<bank::Table*>(d->table);
  const keeper::Request keep{d->status, d->rows, d->ids, d->slots, d->places, d->history, &table->moves, d->cache,
                             nullptr, nullptr, nullptr, nullptr};
  if (!d->half) {
    if (int e = keeper::withdraw(__func__, keep, queue, d->selected)) return e;
    return launch(__func__, bank::promote<keeper::Half::Gate>, 160, 128, *d, queue);
  }
  if (int e = launch(__func__, bank::promote<keeper::Half::Down>, 160, 128, *d, queue)) return e;
  return keeper::finish(__func__, keep, queue);
}
