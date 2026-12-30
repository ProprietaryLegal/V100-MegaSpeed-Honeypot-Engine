// SPDX-License-Identifier: Apache-2.0
// PLI Labs. From our dcp_prompt_pair.cu, Nemo 3891324fc1. Local TP4
// queries and replicated FP16 pages instead of striped K/V and peer traffic.
#include "nano_read_index.cuh"
#include "nano_read_rank.cuh"
#include "tiles.cuh"
#include "../links/exchange.cuh"
#include <cfloat>

namespace honeypot::nano_attention {
constexpr int Picks = K, Words = 2 * Picks + 1, ListThreads = 256;

__device__ int physical(Desc d, int slot, int pos) {
  return ints(d.table)[slot * d.pages + pos / 16] * 16 + pos % 16;
}

__device__ bool dense(Desc d, int first) {
  const int* at = ints(d.where_at) + 2 * first;
  if (at[0] < 0) return false;
  for (int i = 0; i < 8 && first + i < d.rows; ++i)
    if (at[2*i] != at[0] || at[2*i+1] != at[1]+i || at[2*i+1] >= K) return false;
  return true;
}

// Only the first row enters the table. At most 2048 entries in 4096 slots
// guarantee a vacant slot. Probe the immutable table for the second row.
// Compact by input order, never by arrival order of atomics.
__global__ __launch_bounds__(ListThreads, 2) void pair_lists(Desc d) {
  __shared__ int table[4096], packed[4096], prefix[128];
  int t = 2 * blockIdx.x, tid = threadIdx.x, lane = tid % 32;
  const int a = ints(d.where_at)[2 * t];
  const int b = t + 1 < d.rows ? ints(d.where_at)[2 * t + 2] : -1;
  int* dst = ints(d.scratch) + blockIdx.x * Words;
  // Eight contiguous rows below the selection limit use one dense tile.
  // Classify each pair the same way, even in a short last group.
  const int begin = t & ~7;
  if (dense(d, begin)) {
    if (t != begin) return;
    const int last = min(d.rows, begin + 8);
    const int n = ints(d.where_at)[2 * last - 1] + 1;
    if (tid == 0) dst[0] = n;
    for (int j = tid; j < n; j += ListThreads) {
      int mask = 0;
#pragma unroll
      for (int r = 0; r < 8; ++r)
        if (begin + r < last && j <= ints(d.where_at)[2 * (begin + r) + 1]) mask |= 1 << r;
      dst[1 + j] = (physical(d, a, j) << 8) | mask;
    }
    return;
  }
  const bool share = a == b && a >= 0;
  const auto* first = ints(d.picked) + int64_t(t) * Picks;
  for (int j = tid; j < 4096; j += ListThreads) table[j] = -1;
  __syncthreads();
#pragma unroll
  for (int row = 0; row < 2; ++row) {
    int s = row ? b : a;
    int limit = s < 0 ? 0 : ints(d.where_at)[2 * (t + row) + 1] + 1;
    for (int j = tid; j < Picks; j += ListThreads) {
      const int pos = limit > 0 ? first[row * Picks + j] : -1;
      int sl = pos < 0 || pos >= limit ? -1 : physical(d, s, pos);
      if (share && sl >= 0) {
        unsigned h = (unsigned(pos) * 2654435769u) >> 20;
        if (!row) {
          while (atomicCAS(table + h, -1, j) != -1) h = (h + 1) & 4095;
        } else {
          for (int idx = table[h]; idx >= 0; idx = table[h]) {
            if (first[idx] == pos) {
              atomicOr(packed + idx, 2);
              sl = -1;
              break;
            }
            h = (h + 1) & 4095;
          }
        }
      }
      packed[row * Picks + j] = sl < 0 ? 0 : ((sl << 8) | (1 << row));
    }
    __syncthreads();
  }
  for (int j = tid; j < 4096; j += ListThreads) {
    unsigned bits = __ballot_sync(~0u, packed[j] != 0);
    if (!lane) prefix[j / 32] = __popc(bits);
  }
  __syncthreads();
  if (tid < 32) {
    const int i = tid * 4;
    int x = prefix[i], y = prefix[i + 1], z = prefix[i + 2], w = prefix[i + 3];
    int n = x + y + z + w, end = n;
#pragma unroll
    for (int k = 1; k < 32; k *= 2) {
      int v = __shfl_up_sync(~0u, end, k);
      if (lane >= k) end += v;
    }
    if (lane == 31) dst[0] = end;
    prefix[i] = end - n;
    prefix[i + 1] = end - n + x;
    prefix[i + 2] = end - z - w;
    prefix[i + 3] = end - w;
  }
  __syncthreads();
  for (int j = tid; j < 4096; j += ListThreads) {
    int v = packed[j];
    unsigned bits = __ballot_sync(~0u, v != 0);
    if (v) dst[1 + prefix[j / 32] + __popc(bits & ((1u << lane) - 1))] = v;
  }
}

template<int N>
struct alignas(16) Shared {
  half q[N*4][264];
  half kv[32][256];
  float other[N*4][36];
  half p[2][N*4][36];
  float alpha[N*4], mass[N*4];
  int mask[32];
};
static_assert(sizeof(Shared<8>) <= 48 * 1024);

template<int N>
struct CacheTile {
  static constexpr int Iterations = 32 / N;
  uint4 data[Iterations];

  __device__ __forceinline__ void fetch(const half* cache, int entry) {
    const int tid = threadIdx.x;
#pragma unroll
    for (int i = 0; i < Iterations; ++i) {
      const int row = tid / 32 + i * N;
      const int sl = __shfl_sync(~0u, entry, row) >> 8;
      data[i] = sl < 0 ? make_uint4(0, 0, 0, 0)
                       : __ldg(reinterpret_cast<const uint4*>(cache + sl * 640) + tid % 32);
    }
  }

  __device__ __forceinline__ void publish(Shared<N>& sm) const {
    const int tid = threadIdx.x;
#pragma unroll
    for (int i = 0; i < Iterations; ++i) {
      int row = tid / 32 + i * N;
      uint4 x = data[i];
      int col = staggered(row, (tid % 32) * 2);
      // The two adjacent four-half fragments share an aligned vector.
      // Staggering exchanges their order on odd rows.
      reinterpret_cast<uint4*>(sm.kv[row])[col / 2] =
          col & 1 ? make_uint4(x.z, x.w, x.x, x.y) : x;
    }
  }
};

// Use the same two 128-wide dot products and HMMA fragments as the one-row
// kernel. Each half sends the four scores owned by its partner through SMEM.
template<int N>
__device__ __forceinline__ void scores(Shared<N>& sm, int half_id, int group,
                                       int re, int ro, int c,
                                       float (&local)[4]) {
  int lane = threadIdx.x % 32, row = (lane & 3) + ((lane & 16) >> 2);
  int key = ((lane >> 2) & 3) * 8 + row;
  auto* q =
      reinterpret_cast<const uint4*>(sm.q[group * 8 + row] + half_id * 128);
  auto* k = reinterpret_cast<const uint2*>(sm.kv[key]);
  int flip = staggered(key, half_id * 32);
  Tile even, odd;
  even.clear();
  odd.clear();
#pragma unroll 4
  for (int j = 0; j < 16; ++j) {
    auto v = q[j];
    uint2 x = k[flip ^ (j * 2)], y = k[flip ^ (j * 2 + 1)];
    even.add_row_column(make_uint2(v.x, v.y), x);
    odd.add_row_column(make_uint2(v.z, v.w), y);
  }
  float2 a = make_float2(even.v0 + odd.v0, even.v1 + odd.v1);
  float2 b = make_float2(even.v2 + odd.v2, even.v3 + odd.v3);
  float2 u = make_float2(even.v4 + odd.v4, even.v5 + odd.v5);
  float2 v = make_float2(even.v6 + odd.v6, even.v7 + odd.v7);
  float* other = sm.other[half_id ? re : ro] + c;
  *reinterpret_cast<float2*>(other) = half_id ? a : b;
  *reinterpret_cast<float2*>(other + 4) = half_id ? u : v;
  local[0] = half_id ? b.x : a.x;
  local[1] = half_id ? b.y : a.y;
  local[2] = half_id ? v.x : u.x;
  local[3] = half_id ? v.y : u.y;
}

template<int N>
__device__ __forceinline__ void softmax(Shared<N>& sm, int row, int c,
                                        float (&local)[4], float& peak,
                                        float& mass) {
  const int bit = 1 << (row / 4);
  float maxval = -FLT_MAX;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    int j = c + (i / 2) * 4 + i % 2;
    float s = (local[i] + sm.other[row][j]) * (1.4426950408889634f / 16.f);
    local[i] = (sm.mask[j] & bit) ? s : -FLT_MAX;
    maxval = fmaxf(maxval, local[i]);
  }
  const float next = fmaxf(peak, row_max(maxval));
  float factor = next > peak ? exp2_fast(peak - next) : 1.f;
  float sum = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    int j = c + (i / 2) * 4 + i % 2;
    float p = local[i] > -FLT_MAX ? exp2_fast(local[i] - next) : 0.f;
    sum += p;
    // Keep the rounding residual. This makes a change in tile boundaries
    // substantially less visible than one FP16 probability per key.
    float scaled = p;
    half hi = __float2half_rn(scaled);
    sm.p[0][row][j] = hi;
    sm.p[1][row][j] = __float2half_rn(scaled - float(hi));
  }
  mass = fmaf(mass, factor, row_sum(sum));
  peak = next;
  if ((threadIdx.x & 14) == 0) sm.alpha[row] = factor;
}

template<int N>
__device__ __forceinline__ void values(Shared<N>& sm, int half_id, int group,
                                       int re, int ro, Tile (&out)[4]) {
  int lane = threadIdx.x % 32,
      row = group * 8 + (lane & 3) + ((lane & 16) >> 2);
  int col = half_id * 32 + ((lane >> 2) & 3) * 2 + (lane >> 4);
#pragma unroll
  for (int i = 0; i < 4; ++i) out[i].scale(sm.alpha[re], sm.alpha[ro]);
#pragma unroll 2
  for (int t = 0; t < 32; t += 4) {
    uint2 p = *reinterpret_cast<const uint2*>(sm.p[0][row] + t);
    uint2 lo = *reinterpret_cast<const uint2*>(sm.p[1][row] + t);
    int v = t + (lane & 3);
    auto* base = reinterpret_cast<const uint2*>(sm.kv[v]);
    int k = staggered(v, col);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      auto b = base[k ^ (i * 8)];
      out[i].add_row_row(p, b);
      out[i].add_row_row(lo, b);
    }
  }
}

template<int N>
__global__ __launch_bounds__(32*N, 2) void pair_attention(Desc d) {
  __shared__ Shared<N> sm;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const int first = N * blockIdx.x;
  if (dense(d, first & ~7) != (N == 8)) return;
  const int active = min(N, d.rows - first) * 4;
  const int* list = ints(d.scratch) + (first / 2) * Words;
  const int n = *list++;
  const int group = warp / 2, half_id = warp % 2;
  const int re = group * 8 + ((lane & 16) >> 2) + (lane & 1), ro = re + 2;
  const int my = half_id ? ro : re, col = ((lane >> 2) & 3) * 8 + (lane & 2);
  const auto* query = static_cast<const uint4*>(d.q) + first * 128;
#pragma unroll
  for (int j = tid; j < N * 128; j += N * 32) {
    int head = j / 32;
    auto q = head < active ? __ldg(query + j) : make_uint4(0, 0, 0, 0);
    reinterpret_cast<uint4*>(sm.q[head])[lane] = q;
  }
  Tile out[4];
#pragma unroll
  for (auto& o : out) o.clear();
  float peak = -FLT_MAX, mass = 0.f;
  CacheTile<N> k, v;
  // Each lane holds one position for the tile. The key, mask and
  // value all use that same position, even in a short last tile.
  int entry = lane < n ? list[lane] : -1;
  k.fetch(h(d.cache), entry);
  for (int t = 0; t < n; t += 32) {
    k.publish(sm);
    if (tid < 32) sm.mask[tid] = entry >= 0 ? entry & 255 : 0;
    v.fetch(h(d.cache) + 256, entry);
    __syncthreads();
    float raw[4];
    scores(sm, half_id, group, re, ro, col, raw);
    __syncthreads();
    v.publish(sm);
    if (t + 32 < n) {
      entry = t + 32 + lane < n ? list[t + 32 + lane] : -1;
      k.fetch(h(d.cache), entry);
    }
    softmax(sm, my, col, raw, peak, mass);
    __syncthreads();
    values(sm, half_id, group, re, ro, out);
    __syncthreads();
  }
  if ((lane & 14) == 0) sm.mass[my] = mass;
  __syncthreads();
  float a = sm.mass[re], b = sm.mass[ro];
  float ae = a > 0 ? 1.f / a : 0.f;
  float ao = b > 0 ? 1.f / b : 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    auto& o = out[i];
    int at = half_id * 128 + i * 32 + col;
    auto store = [&](int r, int c, float x, float y, float scale) {
      *reinterpret_cast<half2*>(&sm.q[r][at + c]) = __floats2half2_rn(x * scale, y * scale);
    };
    store(re, 0, o.v0, o.v1, ae);
    store(ro, 0, o.v2, o.v3, ao);
    store(re, 4, o.v4, o.v5, ae);
    store(ro, 4, o.v6, o.v7, ao);
  }
  __syncthreads();
#pragma unroll
  for (int j = tid; j < N * 128; j += N * 32) {
    if (j / 32 < active)
      static_cast<uint4*>(d.output)[first * 128 + j] =
          reinterpret_cast<const uint4*>(sm.q[j / 32])[lane];
  }
}

// The index is replicated, the attention queries are sharded. Interleave
// ownership so the four cards do nearly equal work at the causal boundary.
struct Shard {
  Desc d;
  links::Group g;
  uint4 shape;
};

__global__ __launch_bounds__(Threads) void select_quarter(Shard s) {
  const int r = blockIdx.x * 4 + s.g.rank;
  if (r >= s.d.rows || ints(s.d.where_at)[2*r] < 0 || ints(s.d.where_at)[2*r+1] < K) return;
  select_row(s.d, r);
  static_assert(K == Threads * 4);
  const uint4 picks = static_cast<uint4*>(s.d.picked)[r * Threads + threadIdx.x];
  rank::share_picks(s.g, picks);
}

__global__ void take_quarters(Shard s) {
  __shared__ links::Epoch ready;
  if (!threadIdx.x) ready = links::meet(s.g, s.shape, blockIdx.x, gridDim.x);
  __syncthreads();
  if (!ready) return;
  const int r = blockIdx.x, owner = r % 4;
  if (ints(s.d.where_at)[2*r] < 0) return;
  const int count = ints(s.d.where_at)[2*r+1] + 1;
  if (count <= K) {
    // No index work and no traffic for a dense row.
    for (int j = threadIdx.x; j < K; j += blockDim.x)
      ints(s.d.picked)[r*K + j] = j < count ? j : -1;
  } else if (owner != s.g.rank) {
    auto src = s.g.slot(s.g.rank, owner, ready) + (r / 4) * Threads;
    for (int j = threadIdx.x; j < Threads; j += blockDim.x)
      static_cast<uint4*>(s.d.picked)[r * Threads + j] = src[j];
  }
}

static Kernels brought(select_keys, select_quarter, take_quarters, pair_lists, pair_attention<2>, pair_attention<8>);

static int32_t attend(const char* name, const Desc& d, void* queue) {
  const int pairs = (d.rows + 1) / 2;
  if (int rc = launch(name, pair_lists, pairs, ListThreads, d, queue)) return rc;
  if (int rc = launch(name, pair_attention<8>, (d.rows + 7) / 8, 256, d, queue)) return rc;
  return launch(name, pair_attention<2>, pairs, 64, d, queue);
}
}  // namespace honeypot::nano_attention

int32_t attention_nano_read(const attention_nano_read_t* d, void* queue) {
  using namespace honeypot::nano_attention;
  constexpr char name[] = "attention_nano_read";
  if (d->rows < 65 || d->rows > 4096) return honeypot::refuse(name, "requires 65 to 4096 rows");
  if (int rc = honeypot::launch(name, select_keys, d->rows, Threads, *d, queue)) return rc;
  return attend(name, *d, queue);
}

int32_t attention_nano_read_tp(const attention_nano_read_tp_t* d, void* queue) {
  using namespace honeypot::nano_attention;
  namespace links = honeypot::links;
  constexpr char name[] = "attention_nano_read_tp";
  if (d->cards != 4 || d->rows < 65 || d->rows > 4096 || (uintptr_t(d->picked) & 15))
    return honeypot::refuse(name, "requires TP4, 65 to 4096 rows and 16-byte aligned picks");
  const int share = (d->rows + 3) / 4;
  if (auto why = links::invalid(*d, share * K * sizeof(int))) return honeypot::refuse(name, why);
  const auto g = links::group(*d);
  const Shard s{{d->rows, d->pages, d->slots, d->chats, d->where_at, d->table, d->q,
                 d->iq, d->raw, d->cache, d->picked, d->scores, d->scratch, d->output},
                g, links::described(g, {links::Job::Stage, d->rows, K, d->pages, d->chats})};
  if (int rc = honeypot::launch(name, select_quarter, share, Threads, s, queue)) return rc;
  if (int rc = honeypot::launch(name, take_quarters, d->rows, 256, s, queue)) return rc;
  return attend(name, s.d, queue);
}

int32_t attention_nano_read_long(const attention_nano_read_long_t* d, void* queue) {
  using namespace honeypot::nano_attention;
  namespace links = honeypot::links;
  constexpr char name[] = "attention_nano_read_long";
  if (d->cards != 4 || d->rows < 512 || d->rows > 4096 || (uintptr_t(d->picked) & 15))
    return honeypot::refuse(name, "requires TP4, 512 to 4096 rows and 16-byte aligned picks");
  const int share = (d->rows + 3) / 4;
  if (auto why = links::invalid(*d, share * K * sizeof(int))) return honeypot::refuse(name, why);
  const auto g = links::group(*d);
  const Shard s{{d->rows, d->pages, d->slots, d->chats, d->where_at, d->table, d->q,
                 d->iq, d->raw, d->cache, d->picked, d->scores, d->scratch, d->output},
                g, links::described(g, {links::Job::Stage, d->rows, K, d->pages, d->chats})};
  if (int rc = rank::run(name, s.d, g, d->sheet, queue)) return rc;
  if (int rc = honeypot::launch(name, take_quarters, d->rows, 256, s, queue)) return rc;
  return attend(name, s.d, queue);
}
