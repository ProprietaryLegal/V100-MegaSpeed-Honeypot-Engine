// SPDX-License-Identifier: Apache-2.0
// Multi-chat 4-rank index selection (up to 4 chats, 8 rows) in one launch per stage
// (from latent_select.cu and latent_best.cu): eight_own, eight_share, eight_send, eight_best, eight_wide.
// Blocks in eight_own/eight_share and eight_send are distributed proportional to each row's visible places so
// mixed-length chats (e.g. 2,000 vs 500,000) stay load-balanced. eight_best and eight_wide fuse optional
// layer-20 block remapping.
#include "../common/door.hpp"
#include "../include/attention_doors.h"
#include "eight_mail.cuh"
#include <cooperative_groups.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {
using namespace honeypot::search8;

constexpr int OwnBlocks = 160, SendBlocks = 80;
constexpr int OwnThreads = 256, SendThreads = 512, BestThreads = 1024;
constexpr int BestWarps = BestThreads / 32, BestEach = Cards * Room / BestThreads, BestApart = BestThreads / Cards;
constexpr int BestDeal = Bins / BestThreads, Coarse = 5;
constexpr int Lowest = 65536, Highest = 131071, Group = 64, Widest = 524800, Last = (1 << 20) - 1;
constexpr unsigned Full = 0xffffffffu;
constexpr uint64_t Patience = 60000000000ull;

struct Parts {
  uint16_t* box[Cards];
  int rank, pitch;
};

struct Args {
  unsigned* status;
  Parts parts;
  Mail8* mail[Cards];
  uint16_t* sum;  // [8, pitch / 4]
  Work8* work;
  const int64_t* pos;  // [8]
  const bool* valid;   // [8]
  const int* blocks;   // optional [8, 2048] for fused remap in eight_best / eight_wide
  int* out;            // [8, 512]
  int places, ratio, rows, chats;
  int chat_first[MaxChats];
  int chat_rows[MaxChats];
  int row_chat[Rows];
  bool told;

  __device__ __forceinline__ int n(int row) const {
    return (row < rows && valid[row]) ? max(0, min(int(pos[row] + 1) / ratio, places)) : 0;
  }
};

struct Tables {
  uint16_t* row[Cards];
};
struct Shared {
  Args a;
  Tables tables;
};

__device__ __forceinline__ half2 pairbits(unsigned v) {
  return __halves2half2(__ushort_as_half(v & 65535), __ushort_as_half(v >> 16));
}
__device__ __forceinline__ bool expired(long long start) { return clock64() - start > 46000000000ll; }
__device__ __forceinline__ uint64_t now() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ uint2 look(const void* p) {
  uint2 v;
  asm volatile("ld.volatile.global.v2.b32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void post(void* p, unsigned a, unsigned b) {
  asm volatile("st.volatile.global.v2.b32 [%0], {%1,%2};" : : "l"(p), "r"(a), "r"(b) : "memory");
}
__device__ __forceinline__ void clear_slot(void* p) { post(p, 0, 0); }

__host__ __device__ __forceinline__ unsigned order(unsigned u) { return (u & 32768u) ? 65535u - u : u | 32768u; }
__device__ __forceinline__ unsigned larger(unsigned two) {
  const unsigned a = two & 65535u, b = two >> 16;
  return max(order(a & 32767u ? a : 0u), order(b & 32767u ? b : 0u));
}
__device__ __forceinline__ int warp_sum(int v) {
#pragma unroll
  for (int i = 16; i; i /= 2) v += __shfl_xor_sync(Full, v, i);
  return v;
}
__device__ __forceinline__ int before(int v) {
  int all = v;
#pragma unroll
  for (int i = 1; i < 32; i *= 2) {
    const int t = __shfl_up_sync(Full, all, i);
    if (int(threadIdx.x & 31) >= i) all += t;
  }
  return all - v;
}
__device__ __forceinline__ unsigned add4(unsigned a, unsigned b, unsigned c, unsigned d) {
  const float2 x = __half22float2(pairbits(a)), y = __half22float2(pairbits(b));
  const float2 z = __half22float2(pairbits(c)), v = __half22float2(pairbits(d));
  const half2 r = __floats2half2_rn(((x.x + y.x) + z.x) + v.x, ((x.y + y.y) + z.y) + v.y);
  return __half_as_ushort(r.x) | (unsigned(__half_as_ushort(r.y)) << 16);
}
__device__ __forceinline__ bool missing(uint2 v, unsigned low, unsigned high) {
  const unsigned x = ~v.x, y = ~v.y;
  return ((low & 1) && !(x & 65535)) || ((low & 2) && !(x >> 16)) || ((high & 1) && !(y & 65535)) || ((high & 2) && !(y >> 16));
}
__device__ __forceinline__ int maybe_remap(const int* blocks, int row, int p) {
  if (!blocks || p < 0) return p;
  return blocks[row * 2048 + (p >> 3)] * 8 + (p & 7);
}

template <bool Share>
__device__ __forceinline__ void own_body(const Args& a, Tables tables = {}) {
  const int t = threadIdx.x, rank = a.parts.rank;

  __shared__ int chat_end[MaxChats], weight[Rows], min_b[Rows], alloc[Rows];
  __shared__ uint64_t active_w;
  if (!t) {
    for (int c = 0; c < MaxChats; ++c) {
      int e = 0;
      if (c < a.chats) {
        const int f = a.chat_first[c], cn = a.chat_rows[c];
        for (int r = f; r < f + cn; ++r) e = max(e, a.n(r));
      }
      chat_end[c] = e;
    }
    for (int r = 0; r < Rows; ++r) {
      const int e = r < a.rows ? chat_end[a.row_chat[r]] : 0;
      weight[r] = e > Top ? e : 0;
      min_b[r] = weight[r] ? 1 : 0;
    }
    active_w = distribute_blocks<Rows>(a.rows, gridDim.x, weight, min_b, alloc);
  }
  __syncthreads();
  if (!active_w) return;

  int row = 0, local = 0, row_blocks = 0;
  if (!locate_block<Rows>(blockIdx.x, a.rows, alloc, row, local, row_blocks)) return;

  const int end = chat_end[a.row_chat[row]];
  const int n = a.n(row);
  __shared__ int size[Bins];
#pragma unroll
  for (int i = t; i < Bins; i += OwnThreads) size[i] = 0;
  __syncthreads();
  const bool counted = owned(n, rank) > Room;
  constexpr int Four = 4, Tile = OwnThreads * Four;
  uint16_t* const mine = a.parts.box[rank] + row * a.parts.pitch;

  for (int i = local * Tile + t * Four;; i += row_blocks * Tile) {
    const int group = i / Stripe * Top, k = i % Stripe, first = group + rank * Stripe + k;
    const int live = end - first;
    if (group >= end) break;
    if (live <= 0) continue;
    const unsigned low = live > 1 ? 3 : 1, high = live > 3 ? 3 : live > 2 ? 1 : 0;
    uint2 v[Cards];
    bool wait;
    const auto start = clock64();
    do {
#pragma unroll
      for (int c = 0; c < Cards; ++c) v[c] = look(mine + group + c * Stripe + k);
      wait = false;
#pragma unroll
      for (int c = 0; c < Cards; ++c) wait |= missing(v[c], low, high);
      if (wait && expired(start)) {
        atomicCAS(a.status, 0u, 19u);
#pragma unroll
        for (int c = 0; c < Cards; ++c) v[c] = make_uint2(0, 0);
        break;
      }
    } while (wait);
#pragma unroll
    for (int c = 0; c < Cards; ++c) post(mine + group + c * Stripe + k, Full, Full);
    const unsigned two[2] = {add4(v[0].x, v[1].x, v[2].x, v[3].x), add4(v[0].y, v[1].y, v[2].y, v[3].y)};
    if constexpr (Share) {
      const uint16_t most = max(larger(two[0]), larger(two[1]));
#pragma unroll
      for (int c = 0; c < Cards; ++c) tables.row[c][row * (a.parts.pitch / Four) + first / Four] = most;
    }
    *reinterpret_cast<uint2*>(a.sum + row * (a.parts.pitch / Cards) + i) = make_uint2(two[0], two[1]);
    if (counted)
#pragma unroll
      for (int j = 0; j < Four; ++j)
        if (first + j < n) atomicAdd(size + (order(two[j / 2] >> (16 * (j & 1)) & 65535) >> Shift), 1);
  }
  __syncthreads();
  if (!counted) return;
#pragma unroll
  for (int i = t; i < Bins; i += OwnThreads)
    if (const int c = size[i]) atomicAdd(a.work->size[row] + i, c);
}

template <int Threads, int Count>
__device__ __forceinline__ void find_bin(const int* bins, int want, int* warps, int2* found) {
  constexpr int Each = Count / Threads;
  const int t = threadIdx.x, top = Count - 1 - t * Each;
  int x[Each], all = 0;
#pragma unroll
  for (int j = 0; j < Each; ++j) all += x[j] = bins[top - j];
  int above = before(all);
  if (!t) *found = make_int2(-1, 0);
  if ((t & 31) == 31) warps[t / 32] = above + all;
  __syncthreads();
#pragma unroll
  for (int w = 0; w < Threads / 32; ++w)
    if (w < t / 32) above += warps[w];
#pragma unroll
  for (int j = 0; j < Each; ++j) {
    if (above < want && above + x[j] >= want) *found = make_int2(top - j, above + x[j]);
    above += x[j];
  }
  __syncthreads();
}

struct SendShared {
  int warps[SendThreads / 32], low[1 << Shift];
  int2 found;
};

__device__ __forceinline__ void tell(const Args& a, int row, int slot, int n, unsigned u) {
#pragma unroll
  for (int c = 0; c < Cards; ++c)
    if (a.mail[c]) post(a.mail[c]->place[a.parts.rank][row] + slot, n + 1, u | 65536u);
}

template <int Each>
__device__ __forceinline__ void append(const Args& a, int row, const unsigned (&mask)[Each], int place, const unsigned (&u)[Each]) {
  const int lane = threadIdx.x & 31;
  int all = 0;
#pragma unroll
  for (int j = 0; j < Each; ++j) all += __popc(mask[j]);
  if (!all) return;
  int slot = lane ? 0 : atomicAdd(a.work->sent + row, all);
  slot = __shfl_sync(Full, slot, 0);
#pragma unroll
  for (int j = 0; j < Each; ++j) {
    if (mask[j] >> lane & 1) tell(a, row, slot + __popc(mask[j] & ((1u << lane) - 1)), place + j, u[j]);
    slot += __popc(mask[j]);
  }
}

__device__ __noinline__ void crowded(const Args& a, int row, int own, int bin, int want, SendShared& s) {
  const int t = threadIdx.x, warp = t / 32, lane = t & 31;
  const uint16_t* sums = a.sum + row * (a.parts.pitch / Cards);
  if (t < 1 << Shift) s.low[t] = 0;
  __syncthreads();
  for (int i = t; i < own; i += SendThreads) {
    const unsigned u = order(sums[i]);
    if (int(u >> Shift) == bin) atomicAdd(s.low + (u & ((1 << Shift) - 1)), 1);
  }
  __syncthreads();
  int value = 0, ties = 0;
  for (int j = (1 << Shift) - 1, above = 0; j >= 0; above += s.low[j--])
    if (above < want && above + s.low[j] >= want) value = bin << Shift | j, ties = want - above;
  __syncthreads();
  for (int first = 0, seen = 0; first < own; first += SendThreads) {
    const int i = first + t;
    const unsigned u[1] = {i < own ? order(sums[i]) : 0u};
    const bool in = i < own && int(u[0] >> Shift) == bin;
    const unsigned more = __ballot_sync(Full, in && int(u[0]) > value);
    const unsigned same = __ballot_sync(Full, in && int(u[0]) == value);
    if (!lane) s.warps[warp] = __popc(same);
    __syncthreads();
    int rank = seen;
#pragma unroll
    for (int w = 0; w < SendThreads / 32; ++w) {
      if (w < warp) rank += s.warps[w];
      seen += s.warps[w];
    }
    __syncthreads();
    rank += __popc(same & ((1u << lane) - 1));
    const bool goes = (more >> lane & 1) || ((same >> lane & 1) && rank < ties);
    const unsigned mask[1] = {__ballot_sync(Full, goes)};
    append(a, row, mask, i / Stripe * Top + a.parts.rank * Stripe + i % Stripe, u);
  }
}

__global__ void __launch_bounds__(OwnThreads) eight_own_kernel(const __grid_constant__ Args a) { own_body<false>(a); }
__global__ void __launch_bounds__(OwnThreads) eight_share_kernel(const __grid_constant__ Shared s) { own_body<true>(s.a, s.tables); }

template <bool Share>
__global__ void __launch_bounds__(SendThreads, 1) eight_contend_kernel(const __grid_constant__ Shared sh) {
  const Args& a = sh.a;
  const int t = threadIdx.x, rank = a.parts.rank;
  __shared__ union {
    int size[Bins];
    SendShared send;
  } smem;
  __shared__ int chat_end[MaxChats], weight[Rows], min_b[Rows], alloc[Rows];
  __shared__ uint64_t active_w;

  // Phase 1: own/share (80 blocks x 512 threads = 2048 places/tile).
  if (!t) {
    for (int c = 0; c < MaxChats; ++c) {
      int e = 0;
      if (c < a.chats) {
        const int f = a.chat_first[c], cn = a.chat_rows[c];
        for (int r = f; r < f + cn; ++r) e = max(e, a.n(r));
      }
      chat_end[c] = e;
    }
    for (int r = 0; r < Rows; ++r) {
      const int e = r < a.rows ? chat_end[a.row_chat[r]] : 0;
      weight[r] = e > Top ? e : 0;
      min_b[r] = weight[r] ? 1 : 0;
    }
    active_w = distribute_blocks<Rows>(a.rows, gridDim.x, weight, min_b, alloc);
  }
  __syncthreads();

  if (active_w) {
    int row = 0, local = 0, row_blocks = 0;
    if (locate_block<Rows>(blockIdx.x, a.rows, alloc, row, local, row_blocks)) {
      const int end = chat_end[a.row_chat[row]];
      const int n = a.n(row);
#pragma unroll
      for (int i = t; i < Bins; i += SendThreads) smem.size[i] = 0;
      __syncthreads();
      const bool counted = owned(n, rank) > Room;
      constexpr int Four = 4, Tile = SendThreads * Four;
      uint16_t* const mine = a.parts.box[rank] + row * a.parts.pitch;
      for (int i = local * Tile + t * Four;; i += row_blocks * Tile) {
        const int group = i / Stripe * Top, k = i % Stripe, first = group + rank * Stripe + k;
        const int live = end - first;
        if (group >= end) break;
        if (live <= 0) continue;
        const unsigned low = live > 1 ? 3 : 1, high = live > 3 ? 3 : live > 2 ? 1 : 0;
        uint2 v[Cards];
        bool wait;
        const auto start = clock64();
        do {
#pragma unroll
          for (int c = 0; c < Cards; ++c) v[c] = look(mine + group + c * Stripe + k);
          wait = false;
#pragma unroll
          for (int c = 0; c < Cards; ++c) wait |= missing(v[c], low, high);
          if (wait && expired(start)) {
            atomicCAS(a.status, 0u, 19u);
#pragma unroll
            for (int c = 0; c < Cards; ++c) v[c] = make_uint2(0, 0);
            break;
          }
        } while (wait);
#pragma unroll
        for (int c = 0; c < Cards; ++c) post(mine + group + c * Stripe + k, Full, Full);
        const unsigned two[2] = {add4(v[0].x, v[1].x, v[2].x, v[3].x), add4(v[0].y, v[1].y, v[2].y, v[3].y)};
        if constexpr (Share) {
          const uint16_t most = max(larger(two[0]), larger(two[1]));
#pragma unroll
          for (int c = 0; c < Cards; ++c) sh.tables.row[c][row * (a.parts.pitch / Four) + first / Four] = most;
        }
        *reinterpret_cast<uint2*>(a.sum + row * (a.parts.pitch / Cards) + i) = make_uint2(two[0], two[1]);
        if (counted)
#pragma unroll
          for (int j = 0; j < Four; ++j)
            if (first + j < n) atomicAdd(smem.size + (order(two[j / 2] >> (16 * (j & 1)) & 65535) >> Shift), 1);
      }
      __syncthreads();
      if (counted) {
#pragma unroll
        for (int i = t; i < Bins; i += SendThreads)
          if (const int c = smem.size[i]) atomicAdd(a.work->size[row] + i, c);
      }
    }
  }

  // Grid barrier: all sums and Work8 histograms are globally visible across all 80 blocks.
  cooperative_groups::this_grid().sync();

  // Phase 2: send (proportional to owned(n(r), rank)).
  if (!t) {
    for (int r = 0; r < Rows; ++r) {
      const int n = a.n(r);
      weight[r] = n > Top ? owned(n, rank) : 0;
      min_b[r] = weight[r] ? 1 : 0;
    }
    active_w = distribute_blocks<Rows>(a.rows, gridDim.x, weight, min_b, alloc);
  }
  __syncthreads();
  if (!active_w) return;

  int row = 0, local = 0, row_blocks = 0;
  if (!locate_block<Rows>(blockIdx.x, a.rows, alloc, row, local, row_blocks)) return;

  constexpr int Four = 4, Tile = SendThreads * Four;
  const int n = a.n(row), own = owned(n, rank);
  const uint16_t* sums = a.sum + row * (a.parts.pitch / Cards);
  int i = local * Tile + t * Four;
  uint2 v = i < own ? *reinterpret_cast<const uint2*>(sums + i) : make_uint2(0, 0);
  int bin = 0, total = own;
  if (own > Room) {
    find_bin<SendThreads, Bins>(a.work->size[row], Top, smem.send.warps, &smem.send.found);
    bin = smem.send.found.x, total = smem.send.found.y;
  }
  const bool crowd = total > Room;
  if (!t && !local) {
    if constexpr (Share) asm volatile("fence.acq_rel.sys;" ::: "memory");
#pragma unroll
    for (int c = 0; c < Cards; ++c)
      if (a.mail[c]) *const_cast<volatile unsigned*>(&a.mail[c]->count[rank][row]) = (crowd ? Top : total) + 1;
  }
  if (bin < 0) return;
  while (i - t * Four < own) {
    unsigned u[Four], mask[Four];
#pragma unroll
    for (int j = 0; j < Four; ++j) {
      u[j] = order((j < 2 ? v.x : v.y) >> (16 * (j & 1)) & 65535);
      mask[j] = __ballot_sync(Full, i + j < own && int(u[j] >> Shift) >= bin + crowd);
    }
    append(a, row, mask, i / Stripe * Top + rank * Stripe + i % Stripe, u);
    i += row_blocks * Tile;
    if (i < own) v = *reinterpret_cast<const uint2*>(sums + i);
  }
  if (crowd && !local) {
    int above = 0;
#pragma unroll 1
    for (int k = bin + 1 + t; k < Bins; k += SendThreads) above += a.work->size[row][k];
    above = warp_sum(above);
    if (!(t & 31)) smem.send.warps[t / 32] = above;
    __syncthreads();
    above = warp_sum((t & 31) < SendThreads / 32 ? smem.send.warps[t & 31] : 0);
    __syncthreads();
    crowded(a, row, own, bin, Top - above, smem.send);
  }
}

__global__ void __launch_bounds__(SendThreads) eight_send_kernel(const __grid_constant__ Args a) {
  __shared__ __align__(16) char data[sizeof(SendShared)];
  SendShared& s = *reinterpret_cast<SendShared*>(data);
  __shared__ int weight[Rows], min_b[Rows], alloc[Rows];
  __shared__ uint64_t active_w;
  constexpr int Four = 4, Tile = SendThreads * Four;
  const int t = threadIdx.x;

  if (!t) {
    for (int r = 0; r < Rows; ++r) {
      const int n = a.n(r);
      weight[r] = n > Top ? owned(n, a.parts.rank) : 0;
      min_b[r] = weight[r] ? 1 : 0;
    }
    active_w = distribute_blocks<Rows>(a.rows, gridDim.x, weight, min_b, alloc);
  }
  __syncthreads();
  if (!active_w) return;

  int row = 0, local = 0, row_blocks = 0;
  if (!locate_block<Rows>(blockIdx.x, a.rows, alloc, row, local, row_blocks)) return;

  const int n = a.n(row), own = owned(n, a.parts.rank);
  const uint16_t* sums = a.sum + row * (a.parts.pitch / Cards);
  int i = local * Tile + t * Four;
  uint2 v = i < own ? *reinterpret_cast<const uint2*>(sums + i) : make_uint2(0, 0);
  int bin = 0, total = own;
  if (own > Room) {
    find_bin<SendThreads, Bins>(a.work->size[row], Top, s.warps, &s.found);
    bin = s.found.x, total = s.found.y;
  }
  const bool crowd = total > Room;
  if (!t && !local) {
    if (a.told) asm volatile("fence.acq_rel.sys;" ::: "memory");
#pragma unroll
    for (int c = 0; c < Cards; ++c)
      if (a.mail[c]) *const_cast<volatile unsigned*>(&a.mail[c]->count[a.parts.rank][row]) = (crowd ? Top : total) + 1;
  }
  if (bin < 0) return;
  while (i - t * Four < own) {
    unsigned u[Four], mask[Four];
#pragma unroll
    for (int j = 0; j < Four; ++j) {
      u[j] = order((j < 2 ? v.x : v.y) >> (16 * (j & 1)) & 65535);
      mask[j] = __ballot_sync(Full, i + j < own && int(u[j] >> Shift) >= bin + crowd);
    }
    append(a, row, mask, i / Stripe * Top + a.parts.rank * Stripe + i % Stripe, u);
    i += row_blocks * Tile;
    if (i < own) v = *reinterpret_cast<const uint2*>(sums + i);
  }
  if (crowd && !local) {
    int above = 0;
#pragma unroll 1
    for (int k = bin + 1 + t; k < Bins; k += SendThreads) above += a.work->size[row][k];
    above = warp_sum(above);
    if (!(t & 31)) s.warps[t / 32] = above;
    __syncthreads();
    above = warp_sum((t & 31) < SendThreads / 32 ? s.warps[t & 31] : 0);
    __syncthreads();
    crowded(a, row, own, bin, Top - above, s);
  }
}

struct MergeShared {
  int count[Cards], warps[SendThreads / 32], bins[Bins], chosen[2][Top], used;
  int2 found;
};

__global__ void __launch_bounds__(SendThreads) eight_wide_kernel(const __grid_constant__ Args a) {
  __shared__ __align__(16) char data[sizeof(MergeShared)];
  MergeShared& s = *reinterpret_cast<MergeShared*>(data);
  const int row = blockIdx.x, t = threadIdx.x, n = a.n(row);
  int* const out = a.out + row * Top;
  if (n <= Top) {
    out[t] = maybe_remap(a.blocks, row, t < n ? t : -1);
    return;
  }
  Mail8& mail = *a.mail[0];
  bool bad = false;
  if (!t) s.used = 0;
  if (t < Cards) {
    volatile unsigned* flag = &mail.count[t][row];
    unsigned c;
    const auto start = clock64();
    do {
      c = *flag;
      if (!c && expired(start)) break;
    } while (!c);
    *flag = 0;
    bad = !valid_count(c, n, t);
    s.count[t] = bad ? 0 : int(c) - 1;
  }
  if (__syncthreads_or(bad)) {
    if (!t) atomicCAS(a.status, 0u, 18u);
    out[t] = -1;
    return;
  }
  constexpr int Each = Cards * Room / SendThreads;
  uint2* at[Each];
  uint2 e[Each]{};
  unsigned open = 0, taken = 0;
#pragma unroll
  for (int j = 0; j < Each; ++j) {
    int i = j * SendThreads + t;
    at[j] = nullptr;
#pragma unroll
    for (int c = 0; c < Cards; ++c) {
      if (i >= 0 && i < s.count[c]) at[j] = mail.place[c][row] + i;
      i -= s.count[c];
    }
    if (at[j]) e[j] = look(at[j]), open |= 1u << j;
  }
#pragma unroll
  for (int j = 0; j < Each; ++j)
    if (at[j]) {
      const auto start = clock64();
      while (!e[j].x || !e[j].y) {
        if (expired(start)) {
          bad = true;
          break;
        }
        e[j] = look(at[j]);
      }
      bad |= e[j].x > unsigned(n) || (e[j].y >> 16) != 1;
      clear_slot(at[j]);
    }
  if (__syncthreads_or(bad)) {
    if (!t) atomicCAS(a.status, 0u, 18u);
    out[t] = -1;
    return;
  }
  int want = Top;
#pragma unroll 1
  for (int digit = 0; digit < 4; ++digit) {
    int d[Each];
#pragma unroll
    for (int j = 0; j < Each; ++j) {
      const int u = int(e[j].y & 65535u), low = Last - int(e[j].x - 1);
      d[j] = digit == 0 ? u >> Shift : digit == 1 ? u & ((1 << Shift) - 1) : digit == 2 ? low >> 9 : low & 511;
    }
#pragma unroll
    for (int i = t; i < Bins; i += SendThreads) s.bins[i] = 0;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < Each; ++j)
      if (open >> j & 1) atomicAdd(s.bins + d[j], 1);
    __syncthreads();
    find_bin<SendThreads, Bins>(s.bins, want, s.warps, &s.found);
    const int bin = s.found.x, with = s.found.y;
    if (bin < 0) {
      if (!t) atomicCAS(a.status, 0u, 18u);
      out[t] = -1;
      return;
    }
    const int here = s.bins[bin];
#pragma unroll
    for (int j = 0; j < Each; ++j)
      if (open >> j & 1) {
        if (d[j] > bin || (d[j] == bin && with == want)) taken |= 1u << j;
        if (d[j] != bin) open &= ~(1u << j);
      }
    if (with == want) break;
    want -= with - here;
    __syncthreads();
  }
  __syncthreads();
  const int mine = __popc(taken), lower = before(mine);
  int slot = 0;
  if ((t & 31) == 31) slot = atomicAdd(&s.used, lower + mine);
  slot = __shfl_sync(Full, slot, 31) + lower;
#pragma unroll
  for (int j = 0; j < Each; ++j)
    if (taken >> j & 1) s.chosen[0][slot++] = int(e[j].x) - 1;
  __syncthreads();
  int v = s.chosen[0][t], turn = 1;
#pragma unroll 1
  for (int k = 1; k < Top; k *= 2)
#pragma unroll 1
    for (int j = k; j; j /= 2) {
      int other;
      if (j < 32) {
        other = __shfl_sync(Full, v, (t ^ j) & 31);
      } else {
        s.chosen[turn][t] = v;
        __syncthreads();
        other = s.chosen[turn][t ^ j];
        turn ^= 1;
      }
      v = !(t & j) == !(t & (2 * k)) ? min(v, other) : max(v, other);
    }
  out[t] = maybe_remap(a.blocks, row, v);
}

struct alignas(16) Few {
  int bins[Bins];
  int4 border;
  int fall[Cards], warps[BestWarps];
};
__host__ __device__ constexpr int map_groups(int places) { return (places + Group - 1) / Group; }
constexpr int best_shared_bytes(int places) { return sizeof(Few) + (map_groups(places) * int(sizeof(uint2) + sizeof(uint16_t)) + 15) / 16 * 16; }
static_assert(best_shared_bytes(Widest) <= 96 * 1024);

__device__ __forceinline__ int threads_below(int v, int* warps) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int own = v;
#pragma unroll
  for (int i = 1; i < 32; i *= 2) {
    const int t = __shfl_up_sync(Full, own, i);
    if (lane >= i) own += t;
  }
  if (lane == 31) warps[warp] = own;
  __syncthreads();
  int all = lane < warp ? warps[lane] : 0;
#pragma unroll
  for (int d = 16; d; d /= 2) all += __shfl_xor_sync(Full, all, d);
  return own - v + all;
}

struct BestArgs {
  unsigned* status;
  Mail8* mail;
  const int64_t* pos;
  const bool* valid;
  const int* blocks;
  int* out;
  int places, second;
};

__global__ void __launch_bounds__(BestThreads) eight_best_kernel(const __grid_constant__ BestArgs a) {
  extern __shared__ __align__(16) uint8_t shared[];
  Few& s = *reinterpret_cast<Few*>(shared);
  const int row = blockIdx.x, t = threadIdx.x, card = t & (Cards - 1), first = t / Cards;
  const int n = a.valid[row] ? max(0, min(int(a.pos[row] + 1) >> a.second, a.places)) : 0;
  int* const out = a.out + row * Top;
  if (n <= Top) {
    if (t < Top) out[t] = maybe_remap(a.blocks, row, t < n ? t : -1);
    return;
  }
  uint2* const map = reinterpret_cast<uint2*>(shared + sizeof(Few));
  uint16_t* const below = reinterpret_cast<uint16_t*>(map + map_groups(a.places));
  const int all_groups = map_groups(n), per = (all_groups + BestThreads - 1) / BestThreads;
  const uint2 none = make_uint2(0, 0);
#pragma unroll
  for (int i = t; i < Bins / 2; i += BestThreads) reinterpret_cast<uint2*>(s.bins)[i] = none;
#pragma unroll 1
  for (int g = t; g < all_groups; g += BestThreads) map[g] = none;
  if (t < Cards) s.fall[t] = 0;
  if (!t) s.border = make_int4(0, 0, 0, 0);

  uint2* const from = a.mail->place[card][row] + first;
  volatile unsigned* const flag = &a.mail->count[card][row];
  uint2 e[BestEach];
  int sent = 0;
  bool bad = false;
  uint64_t until = 0;
#pragma unroll 1
  for (;;) {
#pragma unroll
    for (int j = 0; j < BestEach; ++j) e[j] = look(from + j * BestApart);
    const unsigned count = *flag;
    if (count && !valid_count(count, n, card)) {
      bad = true;
      break;
    }
    sent = int(count) - 1;
    bool there = sent >= 0;
#pragma unroll
    for (int j = 0; j < BestEach; ++j) there &= first + j * BestApart >= sent || (e[j].x && e[j].y);
    if (there) break;
    const uint64_t time = now();
    if (!until) until = time + Patience;
    if (time > until) {
      bad = true;
      break;
    }
  }
#pragma unroll
  for (int j = 0; j < BestEach; ++j)
    if (first + j * BestApart < sent) bad |= e[j].x > unsigned(n) || (e[j].y >> 16) != 1;
  if (__syncthreads_or(bad)) {
    if (!t) atomicCAS(a.status, 0u, 18u);
    if (t < Top) out[t] = -1;
    return;
  }
  if (t < Cards) *flag = 0;
  int u[BestEach], fall = 0;
#pragma unroll
  for (int j = 0; j < BestEach; ++j) {
    const bool is = first + j * BestApart < sent;
    if (is) clear_slot(from + j * BestApart), fall = max(fall, Highest - int(e[j].y));
    u[j] = is ? int(e[j].y) : 0, e[j].x -= 1;
  }

  int base = Lowest;
  const bool cut_by_size = n > Cards * Room;
  if (cut_by_size) {
#pragma unroll
    for (int d = Cards; d < 32; d *= 2) fall = max(fall, __shfl_xor_sync(Full, fall, d));
    if ((t & 31) < Cards) atomicMax(s.fall + card, fall);
    __syncthreads();
    base = Highest - min(min(s.fall[0], s.fall[1]), min(s.fall[2], s.fall[3]));
  }
  int4 border;
#pragma unroll 1
  for (int turn = cut_by_size ? 0 : 1;; ++turn) {
    const int shift = turn == 1 ? Coarse : 0;
#pragma unroll
    for (int j = 0; j < BestEach; ++j)
      if (u[j] >= base) atomicAdd(s.bins + max((Bins - 1) - ((u[j] - base) >> shift), 0), 1);
    __syncthreads();
    int x[BestDeal], sum = 0;
#pragma unroll
    for (int i = 0; i < BestDeal; ++i) sum += x[i] = s.bins[t * BestDeal + i];
    int above = threads_below(sum, s.warps);
#pragma unroll
    for (int i = 0; i < BestDeal; ++i) {
      s.bins[t * BestDeal + i] = 0;
      if (above < Top && above + x[i] >= Top) s.border = make_int4(t * BestDeal + i, above + x[i], x[i], 0);
      above += x[i];
    }
    __syncthreads();
    border = s.border;
    if (turn == 2 || (!turn && border.x)) break;
    base = turn ? base + (((Bins - 1) - border.x) << Coarse) : Lowest;
  }
  base += (Bins - 1) - border.x;

  bool cut = border.y > Top;
  const int keep = border.z - (border.y - Top);
#pragma unroll 1
  for (;;) {
    const int high = cut ? base : Highest;
#pragma unroll
    for (int j = 0; j < BestEach; ++j)
      if (u[j] >= base && u[j] <= high) atomicOr(reinterpret_cast<unsigned*>(map) + e[j].x / 32, 1u << (e[j].x & 31));
    __syncthreads();
    int bits = 0;
    const int begin = t * per, end = min(begin + per, all_groups);
#pragma unroll 1
    for (int g = begin; g < end; ++g) {
      below[g] = uint16_t(bits);
      bits += __popc(map[g].x) + __popc(map[g].y);
    }
    const int under = threads_below(bits, s.warps);
#pragma unroll 1
    for (int g = begin; g < end; ++g) below[g] = uint16_t(below[g] + under);
    __syncthreads();
#pragma unroll
    for (int j = 0; j < BestEach; ++j)
      if (u[j] >= base && u[j] <= high) {
        const unsigned p = e[j].x, g = p / Group;
        const uint64_t lower = (1ull << (p % Group)) - 1;
        const int rank = below[g] + __popc(map[g].x & unsigned(lower)) + __popc(map[g].y & unsigned(lower >> 32));
        if (!cut)
          out[rank] = maybe_remap(a.blocks, row, int(p));
        else if (rank >= keep)
          u[j] = 0;
      }
    if (!cut) return;
    cut = false;
    __syncthreads();
#pragma unroll 1
    for (int g = t; g < all_groups; g += BestThreads) map[g] = none;
    __syncthreads();
  }
}

const char* fill_chats(const int* counts_chat, int rows, Args& a) {
  if (rows < 1 || rows > Rows) return "rows must be 1..8";
  int sum = 0, chats = 0;
  bool ended = false;
  for (int c = 0; c < MaxChats; ++c) {
    const int n = counts_chat[c];
    if (n < 0 || n > 6) return "chat row count must be 0..6";
    if (n == 0) {
      if (c == 0) return "first chat must have at least one row";
      ended = true;
      continue;
    }
    if (ended) return "nonzero chat count after zero";
    a.chat_first[c] = sum;
    a.chat_rows[c] = n;
    for (int r = 0; r < n; ++r) a.row_chat[sum + r] = c;
    sum += n;
    chats = c + 1;
  }
  if (sum != rows) return "sum of chat counts must equal rows";
  a.rows = rows;
  a.chats = chats;
  return nullptr;
}
}  // namespace

static honeypot::Kernels ready_select(eight_own_kernel, eight_share_kernel, eight_send_kernel, eight_wide_kernel, eight_contend_kernel<false>, eight_contend_kernel<true>);
static honeypot::Kernels ready_best(best_shared_bytes(Widest), eight_best_kernel);

int32_t attention_eight_own(const attention_eight_own_t* d, void* queue) {
  if (unsigned(d->rank) >= 4 || d->groups < 1 || d->groups > 1048576 || d->ratio < 1 || d->ratio > 2)
    return honeypot::refuse(__func__, "invalid rank, group count or ratio");
  Args a{};
  if (const char* err = fill_chats(d->counts_chat, d->rows, a)) return honeypot::refuse(__func__, err);
  a.status = static_cast<unsigned*>(d->status);
  a.pos = static_cast<const int64_t*>(d->positions);
  a.valid = static_cast<const bool*>(d->valid);
  a.places = d->groups;
  a.ratio = d->ratio;
  a.parts.rank = d->rank;
  a.parts.pitch = (d->groups + Top - 1) / Top * Top;
  a.work = static_cast<Work8*>(d->counts);
  a.parts.box[d->rank] = static_cast<uint16_t*>(d->inbox);
  a.sum = static_cast<uint16_t*>(d->sums);
  return honeypot::launch(__func__, eight_own_kernel, OwnBlocks, OwnThreads, a, queue);
}

int32_t attention_eight_share(const attention_eight_share_t* d, void* queue) {
  if (unsigned(d->rank) >= 4 || d->groups < 1 || d->groups > 1048576 || d->ratio < 1 || d->ratio > 2)
    return honeypot::refuse(__func__, "invalid rank, group count or ratio");
  Args a{};
  if (const char* err = fill_chats(d->counts_chat, d->rows, a)) return honeypot::refuse(__func__, err);
  a.status = static_cast<unsigned*>(d->status);
  a.pos = static_cast<const int64_t*>(d->positions);
  a.valid = static_cast<const bool*>(d->valid);
  a.places = d->groups;
  a.ratio = d->ratio;
  a.parts.rank = d->rank;
  a.parts.pitch = (d->groups + Top - 1) / Top * Top;
  a.work = static_cast<Work8*>(d->counts);
  a.parts.box[d->rank] = static_cast<uint16_t*>(d->inbox);
  a.sum = static_cast<uint16_t*>(d->sums);
  const Shared s{a, {{static_cast<uint16_t*>(d->table0), static_cast<uint16_t*>(d->table1),
                      static_cast<uint16_t*>(d->table2), static_cast<uint16_t*>(d->table3)}}};
  return honeypot::launch(__func__, eight_share_kernel, OwnBlocks, OwnThreads, s, queue);
}

int32_t attention_eight_send(const attention_eight_send_t* d, void* queue) {
  if (unsigned(d->rank) >= 4 || d->rows < 1 || d->rows > Rows || d->groups < 1 || d->groups > 1048576 || d->ratio < 1 || d->ratio > 2)
    return honeypot::refuse(__func__, "invalid rank, rows, group count or ratio");
  Args a{};
  a.rows = d->rows;
  a.pos = static_cast<const int64_t*>(d->positions);
  a.valid = static_cast<const bool*>(d->valid);
  a.places = d->groups;
  a.ratio = d->ratio;
  a.told = d->told;
  a.parts.rank = d->rank;
  a.parts.pitch = (d->groups + Top - 1) / Top * Top;
  a.work = static_cast<Work8*>(d->counts);
  a.mail[0] = static_cast<Mail8*>(d->mail0);
  a.mail[1] = static_cast<Mail8*>(d->mail1);
  a.mail[2] = static_cast<Mail8*>(d->mail2);
  a.mail[3] = static_cast<Mail8*>(d->mail3);
  a.sum = const_cast<uint16_t*>(static_cast<const uint16_t*>(d->sums));
  return honeypot::launch(__func__, eight_send_kernel, SendBlocks, SendThreads, a, queue);
}

int32_t attention_eight_best(const attention_eight_best_t* d, void* queue) {
  if (d->rows < 1 || d->rows > Rows || d->groups < 1 || d->groups > Widest || d->ratio < 1 || d->ratio > 2)
    return honeypot::refuse(__func__, "eight_best requires 1..8 rows, 1..524800 groups and ratio 1 or 2");
  const BestArgs a{static_cast<unsigned*>(d->status), static_cast<Mail8*>(d->mail), static_cast<const int64_t*>(d->positions),
                   static_cast<const bool*>(d->valid), static_cast<const int*>(d->blocks), static_cast<int*>(d->chosen),
                   d->groups, d->ratio - 1};
  eight_best_kernel<<<d->rows, BestThreads, best_shared_bytes(d->groups), static_cast<cudaStream_t>(queue)>>>(a);
  return honeypot::answer(__func__, cudaGetLastError());
}

int32_t attention_eight_wide(const attention_eight_wide_t* d, void* queue) {
  if (d->rows < 1 || d->rows > Rows || d->groups <= Widest || d->groups > 1048576 || d->ratio < 1 || d->ratio > 2)
    return honeypot::refuse(__func__, "eight_wide requires 1..8 rows, 524801..1048576 groups and ratio 1 or 2");
  Args a{};
  a.rows = d->rows;
  a.status = static_cast<unsigned*>(d->status);
  a.pos = static_cast<const int64_t*>(d->positions);
  a.valid = static_cast<const bool*>(d->valid);
  a.blocks = static_cast<const int*>(d->blocks);
  a.places = d->groups;
  a.ratio = d->ratio;
  a.mail[0] = static_cast<Mail8*>(d->mail);
  a.out = static_cast<int*>(d->chosen);
  return honeypot::launch(__func__, eight_wide_kernel, d->rows, SendThreads, a, queue);
}

int32_t attention_eight_contend(const attention_eight_contend_t* d, void* queue) {
  if (unsigned(d->rank) >= 4 || d->groups < 1 || d->groups > 1048576 || d->ratio < 1 || d->ratio > 2)
    return honeypot::refuse(__func__, "invalid rank, group count or ratio");
  const bool share = d->table0 != nullptr;
  if (share != (d->table1 != nullptr) || share != (d->table2 != nullptr) || share != (d->table3 != nullptr))
    return honeypot::refuse(__func__, "eight_contend wants all four tables or none");
  Args a{};
  if (const char* err = fill_chats(d->counts_chat, d->rows, a)) return honeypot::refuse(__func__, err);
  a.status = static_cast<unsigned*>(d->status);
  a.pos = static_cast<const int64_t*>(d->positions);
  a.valid = static_cast<const bool*>(d->valid);
  a.places = d->groups;
  a.ratio = d->ratio;
  a.told = share;
  a.parts.rank = d->rank;
  a.parts.pitch = (d->groups + Top - 1) / Top * Top;
  a.work = static_cast<Work8*>(d->counts);
  a.parts.box[d->rank] = static_cast<uint16_t*>(d->inbox);
  a.sum = static_cast<uint16_t*>(d->sums);
  a.mail[0] = static_cast<Mail8*>(d->mail0);
  a.mail[1] = static_cast<Mail8*>(d->mail1);
  a.mail[2] = static_cast<Mail8*>(d->mail2);
  a.mail[3] = static_cast<Mail8*>(d->mail3);
  const Shared s{a, {{static_cast<uint16_t*>(d->table0), static_cast<uint16_t*>(d->table1),
                      static_cast<uint16_t*>(d->table2), static_cast<uint16_t*>(d->table3)}}};
  return honeypot::launch_together(__func__, share ? eight_contend_kernel<true> : eight_contend_kernel<false>, SendBlocks, SendThreads, s, queue);
}
