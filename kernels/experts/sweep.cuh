// SPDX-License-Identifier: Apache-2.0
// A layer's routed products share one permutation. The last use of
// the packed input is in gate/up, before any band can overwrite it.
#pragma once

namespace {
namespace sweep {
using Call = experts_sweep_t;
using Pull = experts_sweep_pull_t;
constexpr int Width = 256, Bands = H / Width, Limit = 33252;
struct Strip {
  static constexpr int Tall = 80, Strips = 1, Threads = 128;
};
struct Schedule {
  int tiles, next[1 + Bands];
  Tile tile[E + Limit * TOP / Strip::Tall];
};
static_assert(sizeof(Schedule) <= 5760 * 16);
static_assert(Strip::Tall % 8 == 0 && H % Width == 0);

struct Start {
  ahead::Group group;
  const unsigned* selected;
};

__global__ void begin(Start a) { ahead::prepare<true>(a.group, a.selected); }

// The products pay for the first two thirds of the transfers. Attention
// in the following layer pays for the remainder, by actual row count.
__device__ __forceinline__ int during_products(int n) { return 2 * n / 3; }

__device__ __forceinline__ ahead::Table* arriving(Pull a) {
  auto* table = static_cast<ahead::Table*>(a.tables) + (a.layer & 1);
  if (table->tag != -(a.layer + 1) || table->through != a.start ||
      unsigned(table->size) > unsigned(a.width)) {
    atomicCAS(static_cast<unsigned*>(a.status), 0u, placed::BadPlacement);
    return nullptr;
  }
  return table;
}

__global__ void pull(Pull a) {
  const auto* table = arriving(a);
  if (!table) return;
  const int first = during_products(table->size), rest = table->size - first;
  const int lo = first + a.start * rest / a.total;
  const int hi = first + (a.start + a.rows) * rest / a.total;
  ahead::Group g{};
  g.pool = a.pool;
  g.width = a.width;
  g.slots = a.width;
  g.cache = ahead::bank(g, a.layer).data;
  const auto r = ahead::planes(g, a.source, E);
  const int at = blockIdx.x * blockDim.x + threadIdx.x;
  for (int i = lo; i < hi; ++i)
    keeper::copy(r, {i, -1, table->id[i], keeper::Phase::Arriving}, at, ahead::CopyThreads);
}

// A separate launch orders publication after all copy blocks, including
// the final one. No block waits for a peer or a later launch.
__global__ void advance(Pull a) {
  if (auto* table = arriving(a)) {
    table->through = a.start + a.rows;
    if (table->through == a.total) table->tag = a.layer + 1;
  }
}

// One thread per expert assigns a consecutive run of tiles. The
// order within a run is immaterial. The inverse store uses all 32
// bits of the original route, including its place among the six.
__global__ void arrange(Call a) {
  const int t = threadIdx.x;
  const auto* ids = static_cast<const int*>(a.ids);
  auto* plan = static_cast<Schedule*>(a.plan);
  auto* order = static_cast<unsigned*>(a.order);
  const auto* bank = static_cast<const ahead::Table*>(a.tables) + (a.layer & 1);
  __shared__ int counts[E], cursor[E];
  counts[t] = 0;
  if (!t) plan->tiles = 0;
  if (t <= Bands) plan->next[t] = 0;
  __syncthreads();
  bool bad = false;
  for (int i = t; i < a.rows * TOP; i += E) {
    const int id = ids[i];
    if (unsigned(id) >= E) bad = true;
    else atomicAdd(counts + id, 1);
  }
  if (__syncthreads_or(bad)) {
    if (!t) atomicCAS(static_cast<unsigned*>(a.status), 0u, 22u);
    return;
  }
  const int slot = placed::slot(a, t);
  const int location = slot >= 0 ? slot : bank->at[t];
  // Keep the full permutation. The omitted routes have neither a
  // product nor a read from the reused band at the join.
  const auto* selected = static_cast<const unsigned*>(a.selected);
  const int visits = selected && selected[t] ? 0 : counts[t];
  if (__syncthreads_or(visits && slot < 0 && unsigned(location) >= unsigned(a.width))) {
    if (!t) atomicCAS(static_cast<unsigned*>(a.status), 0u, placed::BadPlacement);
    return;
  }
  int row = 0, before = 0;
  for (int i = 0; i < t; ++i) {
    row += counts[i];
    if (!selected || !selected[i]) before += (counts[i] + Strip::Tall - 1) / Strip::Tall;
  }
  cursor[t] = row;
  for (int i = 0; i < visits; i += Strip::Tall)
    plan->tile[before++] = {location, row + i, min(Strip::Tall, visits - i), slot >= 0};
  if (t == E - 1) plan->tiles = before;
  __syncthreads();
  for (int i = t; i < a.rows * TOP; i += E) order[atomicAdd(cursor + ids[i], 1)] = i;
}

struct Product {
  Call a;
  keeper::Request current, transfer;
  const ahead::Table* next;
  int band;
};

// The gate does twice the dot products of down. Give it two thirds
// of the arrivals, then spread the rest over the shorter launches.
template<bool Second>
__device__ __forceinline__ void bring(const Product& p) {
  if (!p.next) return;
  const int n = during_products(p.next->size);
  const int first = Second ? 2 * Bands + p.band : 0;
  const int end = Second ? first + 1 : 2 * Bands;
  const int at = blockIdx.x * blockDim.x + threadIdx.x;
  for (int i = first * n / (3 * Bands); i < end * n / (3 * Bands); ++i)
    keeper::copy(p.transfer, {i, -1, p.next->id[i], keeper::Phase::Arriving}, at, ahead::CopyThreads);
}

template<bool Second>
__global__ void __launch_bounds__(Strip::Threads, 2) product(Product p) {
  if (blockIdx.x < ahead::CopyThreads / Strip::Threads) return bring<Second>(p);
  constexpr int Parts = Second ? Width / 128 : INTER / 64;
  const auto& a = p.a;
  auto* plan = static_cast<Schedule*>(a.plan);
  const auto* perm = static_cast<const unsigned*>(a.order);
  __shared__ Item item;
  __shared__ int local;
  __shared__ Shared<Strip, std::conditional_t<Second, Down, Up>> shared;
  const volatile Item& now = item;
  for (;;) {
    if (!threadIdx.x) {
      const int number = atomicAdd(&plan->next[Second ? 1 + p.band : 0], 1);
      item.part = -1;
      if (number < plan->tiles * Parts) {
        const Tile tile = plan->tile[number / Parts];
        item = {tile.expert, tile.first, tile.rows, number % Parts};
        local = tile.pad;
      }
    }
    __syncthreads();
    if (now.part < 0) return;
    const auto* code = static_cast<const uint2*>(Second ? p.current.down : p.current.up);
    const auto* scale = static_cast<const uint8_t*>(Second ? p.current.down_scale : p.current.up_scale);
    if (local) placed::planes<Second>(a, code, scale);
    auto work = [&](auto groups) {
      constexpr int G = decltype(groups)::value;
      if constexpr (Second) {
        down_tile<Strip, G, Width>(code, scale, static_cast<const uint4*>(a.mid), perm,
                                    static_cast<half*>(a.band), now, p.band * Parts + now.part, shared);
      } else {
        up_tile<Strip, G>(code, scale, static_cast<const uint4*>(a.hidden), perm,
                          static_cast<half*>(a.mid), now, shared);
      }
    };
    if (now.rows <= 16) work(std::integral_constant<int, 2>{});
    else if (now.rows <= 40) work(std::integral_constant<int, 5>{});
    else work(std::integral_constant<int, Strip::Tall / 8>{});
    __syncthreads();
  }
}

struct Join {
  const uint2* band;
  const float* gains;
  uint2* result;
  int rows, start;
  const int* ids;
  const unsigned* selected;
};

// Match flash_join's six fused additions and its first rounding.
// The shared expert is still computed on each piece's original input.
template<bool Split>
__global__ void join(Join a) {
  constexpr int Across = Width / 4;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = i / Across, col = i % Across;
  if (row >= a.rows) return;
  float x = 0, y = 0, z = 0, w = 0;
#pragma unroll
  for (int j = 0; j < TOP; ++j) {
    const int route = row * TOP + j;
    if constexpr (Split) {
      if (unsigned(a.ids[route]) >= E || a.selected[a.ids[route]]) continue;
    }
    const uint2 v = a.band[route * Across + col];
    const float gain = a.gains[route];
    const float2 lo = __half22float2(*reinterpret_cast<const half2*>(&v.x));
    const float2 hi = __half22float2(*reinterpret_cast<const half2*>(&v.y));
    x = __fmaf_rn(gain, lo.x, x);
    y = __fmaf_rn(gain, lo.y, y);
    z = __fmaf_rn(gain, hi.x, z);
    w = __fmaf_rn(gain, hi.y, w);
  }
  a.result[row * (H / 4) + a.start + col] =
      make_uint2(as_bits(__floats2half2_rn(x, y)), as_bits(__floats2half2_rn(z, w)));
}

honeypot::Kernels programs(begin, arrange, product<false>, product<true>, join<false>, join<true>, pull, advance);

int32_t run(const char* name, Call a, void* queue) {
  using honeypot::launch;
  if (a.rows < 14 || a.rows > Limit || a.layer < 0 || a.layer > 19 ||
      a.slots < 193 || a.slots >= E || a.width < E - a.slots || a.width > 191)
    return honeypot::refuse(name, "invalid sweep or bank size");
  if ((a.future != nullptr) != (a.future_places != nullptr))
    return honeypot::refuse(name, "the following layer needs both weights and places");
  const ahead::Group g{a.status, a.rows, a.hidden, a.ids, a.plan, a.order, a.mid, a.band,
                       a.slots, a.places, a.cache, a.history, a.layer, 0, 1, a.rows, a.ids,
                       a.source, a.width, a.tables, a.pool, a.future_places, a.future};
  const auto now = ahead::bank(g, a.layer);
  const auto next = ahead::bank(g, a.layer + 1);
  const auto* selected = static_cast<const unsigned*>(a.selected);
  if (int e = launch(name, begin, 1, E, Start{g, selected}, queue)) return e;
  if (int e = launch(name, ahead::complete, dim3(16, E), 128, g, queue)) return e;
  if (int e = launch(name, arrange, 1, E, a, queue)) return e;
  const auto current = ahead::planes(g, now.data, a.width);
  auto transfer = ahead::planes(g, a.future ? a.future : a.source, E);
  transfer.slots = a.width;
  transfer.cache = next.data;
  constexpr int Threads = Strip::Threads, Blocks = Units * 2 + ahead::CopyThreads / Threads;
  static_assert(ahead::CopyThreads % Threads == 0);
  Product p{a, current, transfer, a.future ? next.table : nullptr, 0};
  if (int e = launch(name, product<false>, Blocks, Threads, p, queue)) return e;
  for (int b = 0; b < Bands; ++b) {
    p.band = b;
    if (int e = launch(name, product<true>, Blocks, Threads, p, queue)) return e;
    Join sum{static_cast<const uint2*>(a.band), static_cast<const float*>(a.gains),
             static_cast<uint2*>(a.hidden), a.rows, b * (Width / 4), static_cast<const int*>(a.ids), selected};
    if (int e = launch(name, selected ? join<true> : join<false>,
                       (a.rows * (Width / 4) + 255) / 256, 256, sum, queue)) return e;
  }
  if (int e = keeper::withdraw(name, current, queue, selected)) return e;
  if (int e = launch(name, ahead::promote, 160, 128, g, queue)) return e;
  return keeper::finish(name, current, queue);
}
}  // namespace sweep
}  // namespace

int32_t experts_sweep(const experts_sweep_t* d, void* queue) {
  return sweep::run(__func__, *d, queue);
}

int32_t experts_sweep_pull(const experts_sweep_pull_t* d, void* queue) {
  if (d->start < 0 || d->rows < 7 || d->rows > 4092 || d->total < 14 || d->total > sweep::Limit ||
      d->start > d->total - d->rows || d->width < 1 || d->width > 191 || d->layer < 1 || d->layer > 19)
    return honeypot::refuse(__func__, "invalid attention span or bank");
  if (int e = honeypot::launch(__func__, sweep::pull, ahead::CopyThreads / 128, 128, *d, queue)) return e;
  return honeypot::launch(__func__, sweep::advance, 1, 1, *d, queue);
}
