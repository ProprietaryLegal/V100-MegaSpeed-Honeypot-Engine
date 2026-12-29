// SPDX-License-Identifier: Apache-2.0
// PLI Labs. Tensor cores screen a prefix. Only the original FP32 score
// and the logical position decide whether a key survives the cut.
#include "nano_read_index.cuh"
#include "../links/exchange.cuh"
#include "../multiply/nano_read_tn.cuh"

namespace honeypot::nano_attention::rank {
constexpr int Group = 32, Warps = 6, Blocks = 128;
constexpr int Capacity = 8192 - K;
static_assert(Blocks * Warps <= 8192 - Capacity);

struct Search {
  Desc d;
  links::Group group;
  int blocks;
  half* sheet;

  __device__ int row(int local) const { return 4 * local + group.rank; }
  __device__ int* candidates(int local) const { return ints(d.scratch) + local * 8192; }
  __device__ float* norms(int local) const {
    return reinterpret_cast<float*>(candidates(local / Group * Group) + Capacity);
  }
};

// One warp keeps 32 keys. Each of its four products covers eight keys
// and two rows, with the heads permuted so a lane owns all four terms.
struct alignas(16) Queries {
  uint4 q[Group][4][17];
  float4 gain[Group];
  int slot[Group];
};

__device__ __forceinline__ float combine(const float* sums, float4 w) {
  float x = w.x * fmaxf(sums[0], 0.f);
  x = fmaf(w.y, fmaxf(sums[1], 0.f), x);
  x = fmaf(w.z, fmaxf(sums[4], 0.f), x);
  return fmaf(w.w, fmaxf(sums[5], 0.f), x) * rsqrtf(512.f);
}

__global__ __launch_bounds__(Warps * 32, 2) void screen(Search a) {
  __shared__ Queries query;
  const int t = threadIdx.x, w = t / 32, l = lane(), first = blockIdx.y * Group;
  const int row = a.row(first + l);
  const int slot = row < a.d.rows ? ints(a.d.where_at)[2 * row] : -1;
  const int length = slot < 0 ? 0 : ints(a.d.where_at)[2 * row + 1] + 1;
  unsigned pending = __ballot_sync(~0u, length > K);
  if (!pending) return;
  if (!__any_sync(~0u, length > blockIdx.x * Warps * 32)) {
    if (!l) a.norms(first)[blockIdx.x * Warps + w] = 0;
    return;
  }
  if (!w) {
    query.slot[l] = length > K ? slot : -1;
    const half* weight = h(a.d.raw) + (row < a.d.rows ? row : 0) * 132 + 128;
    query.gain[l] = make_float4(float(weight[0]), float(weight[1]), float(weight[2]), float(weight[3]));
  }
#pragma unroll
  for (int i = 0; i + t < Group * 64; i += 32 * Warps) {
    int j = i + t, r = a.row(first + j / 64);
    query.q[j / 64][(j / 16) % 4][j % 16] = r < a.d.rows
        ? static_cast<const uint4*>(a.d.iq)[r * 64 + j % 64] : make_uint4(0, 0, 0, 0);
  }
  __syncthreads();
  const int fragment = (l & 3) + (l >> 4) * 4;
  const int key = (l & 12) * 2 + (fragment & 4) + (l & 1) * 2 + ((l & 2) >> 1);
  const int head = (l & 1) + ((l & 16) >> 3);
  const int pair = (l & 2) >> 1;
  float largest = 0;
  // A group can cross a chat boundary. Reuse keys only within a chat.
  while (pending) {
    int chat = __shfl_sync(~0u, slot, __ffs(pending) - 1);
    pending &= ~__ballot_sync(~0u, slot == chat);
    int count = int(warp_max(float(slot == chat ? length : 0)));
    for (int start = (blockIdx.x * Warps + w) * 32; start < count; start += a.blocks * Warps * 32) {
      const half* base = lookup(a.d, chat, min(start + key, count - 1)) + 512;
      uint4 keys[16];
#pragma unroll
      for (int j = 0; j < 16; ++j) keys[j] = __ldg(reinterpret_cast<const uint4*>(base) + j);
      // The diagonal of each eight-key Gram matrix contains the squared
      // norms. Off-diagonal entries cannot lower the maximum.
      float gram[8]{};
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        uint4 v = keys[j];
        nano_tn::dot(gram, v.x, v.y, v.x, v.y);
        nano_tn::dot(gram, v.z, v.w, v.z, v.w);
      }
#pragma unroll
      for (float x : gram) largest = fmaxf(largest, x);
#pragma unroll 1
      for (int tile = 0; tile < Group; tile += 8) {
        float sums[4][8]{};
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          uint4 q[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) q[i] = query.q[tile + i * 2 + pair][head][j];
#pragma unroll
          for (int i = 0; i < 4; ++i) nano_tn::dot(sums[i], keys[j].x, keys[j].y, q[i].x, q[i].y);
#pragma unroll
          for (int i = 0; i < 4; ++i) nano_tn::dot(sums[i], keys[j].z, keys[j].w, q[i].z, q[i].w);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          int r = tile + 2 * i + pair, pos = start + (key & ~1);
          float4 weight = query.gain[r];
          float x = combine(sums[i], weight), y = combine(sums[i] + 2, weight);
          if (query.slot[r] == chat && pos < ((count + 7) & ~7))
            reinterpret_cast<half2*>(a.sheet + (first + r) * a.d.pages * 16)[pos / 2] =
                __floats2half2_rn(x, y);
        }
      }
    }
  }
  largest = warp_max(largest);
  if (!l) a.norms(first)[blockIdx.x * Warps + w] = largest;
}

// Smaller codes are better. The last code of a bin is its lower score.
__device__ unsigned code(half x) {
  unsigned bits = __half_as_ushort(x);
  return bits & 32768 ? bits : bits ^ 32767;
}

union Work {
  unsigned bins[8192];
  Pool pool;
};

__device__ __forceinline__ unsigned threshold(Search a, Work& work, int local, int row, int count,
                                               const half* scores) {
  const int t = threadIdx.x;
  // Expand 256 of the original 4096 bins to single half values near
  // the observed upper tail. Sampling affects only bin widths. Every
  // score is counted and both tails still have a conservative bound.
  __shared__ unsigned bound, split;
  if (t < 32) {
    float high = warp_max(float(scores[t * (count / 32)]));
    int start = int(code(__float2half_rn(high))) - 1024;
    if (!t) split = min(61440, max(0, start)) >> 4;
  }
  for (int i = t; i < 8192; i += Threads) work.bins[i] = 0;
  __syncthreads();
  for (int first = t * 8; first < count; first += Threads * 8) {
    uint4 words = *reinterpret_cast<const uint4*>(scores + first);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      unsigned c = code(reinterpret_cast<const half*>(&words)[i]);
      unsigned bin = c >> 4;
      if (bin >= split)
        bin = bin >= split + 256 ? bin + 3840 : c - 15 * split;
      if (first + i < count) atomicAdd(work.bins + bin, 1u);
    }
  }
  __syncthreads();
  unsigned bins[16], sum = 0;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    bins[i] = work.bins[t * 16 + i];
    sum += bins[i];
  }
  unsigned at = before(sum);
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    if (at < K && at + bins[i] >= K) {
      unsigned bin = t * 16 + i;
      bound = bin < split ? bin * 16 + 15 : bin < split + 4096
          ? bin + 15 * split : (bin - 3840) * 16 + 15;
    }
    at += bins[i];
  }
  __syncthreads();

  // A Volta MMA aligns four products and one accumulator. Allow six
  // discarded units of 2^-23 per step, 32 steps, plus the FP32 tree and
  // the four gains. Cauchy bounds the absolute products, including when
  // signs cancel. 2*(32*6 + 32) < 512 units of 2^-23. The 32
  // include the reduction tree, both final scores and norm rounding.
  float peak = 0;
  for (int i = t; i < a.blocks * Warps; i += Threads) peak = fmaxf(peak, a.norms(local)[i]);
  peak = warp_max(peak);
  if (!lane()) work.bins[t / 32] = __float_as_uint(peak);
  __syncthreads();
  peak = warp_max(lane() < Threads / 32 ? __uint_as_float(work.bins[lane()]) : 0.f);
  float scale = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float sq = 0;
#pragma unroll
    for (int k = 0; k < 128; k += 32) {
      float x = float(h(a.d.iq)[row * 512 + j * 128 + k + lane()]);
      sq += x * x;
    }
    scale += fabsf(float(h(a.d.raw)[row * 132 + 128 + j])) * sqrtf(warp_sum(sq));
  }
  // One lower half value encloses the rounding cell of the last
  // possible winner. Round down again after subtracting the gap.
  unsigned next = bound + 1;
  float low = float(__ushort_as_half(next & 32768 ? next : next ^ 32767));
  float gap = sqrtf(peak) * scale * (0x1p-14f * rsqrtf(512.f));
  __syncthreads();
  return isfinite(low) ? code(__float2half_rd(low - gap)) : 65535;
}

__device__ void share_picks(links::Group g, uint4 picks) {
  const auto next = g.here()->generation + 1;
#pragma unroll
  for (int i = 1; i < 4; ++i)
    g.slot((g.rank + i) & 3, g.rank, next)[blockIdx.x * Threads + threadIdx.x] = picks;
}

__global__ __launch_bounds__(Threads) void finish(Search a) {
  __shared__ Work work;
  __shared__ int total;
  const int local = blockIdx.x, r = a.row(local), t = threadIdx.x;
  if (a.group.cards && r >= a.d.rows) return;
  const int output = a.group.cards ? r : local;
  int* dest = ints(a.d.picked) + output * K;
  float* saved = f(a.d.scores) + output * K;
  int slot = r < a.d.rows ? ints(a.d.where_at)[2 * r] : -1;
  int count = slot < 0 ? 0 : ints(a.d.where_at)[2 * r + 1] + 1;
  if (count <= K) {
    if (a.group.cards) return;  // take_quarters supplies dense rows locally.
    for (int i = t; i < K; i += Threads) dest[i] = i < count ? i : -1;
    return;
  }
  const half* scores = a.sheet + local * a.d.pages * 16;
  unsigned limit = threshold(a, work, local, r, count, scores);
  int* candidates = a.candidates(local);
  int have = 0, kept = 0;
  // Append in position order. Even a million equal scores fit: each
  // full pool keeps the earliest K best keys before accepting more.
  constexpr int Span = 32;
  for (int base = 0; base < count; base += Threads * Span) {
    const int first = base + t * Span;
    unsigned live = 0;
#pragma unroll
    for (int j = 0; j < Span; j += 8) {
      if (first + j >= count) break;
      uint4 words = *reinterpret_cast<const uint4*>(scores + first + j);
#pragma unroll
      for (int i = 0; i < 8; ++i)
        if (first + j + i < count && code(reinterpret_cast<const half*>(&words)[i]) <= limit)
          live |= 1u << (j + i);
    }
    int num = __popc(live), offset = have + before(num);
    if (t == Threads - 1) total = offset + num;
    __syncthreads();
    have = total;
    for (;;) {
      for (; live && offset < Capacity; live &= live - 1)
        candidates[offset++] = first + __ffs(live) - 1;
      __syncthreads();
      if (have < Capacity && base + Threads * Span < count) break;
      reduce(a.d, work.pool, r, slot, 0, kept, kept + min(have, Capacity), dest, saved, candidates);
      kept = K;
      have = max(0, have - Capacity);
      if (!have) break;
      offset -= Capacity;
    }
  }
  // Send a completed row while other blocks continue their search.
  if (a.group.cards) share_picks(a.group, reinterpret_cast<const uint4*>(dest)[t]);
}

static Kernels ready(screen, finish);

int run(const char* name, Desc d, links::Group group, void* sheet, void* queue) {
  const int n = (d.rows + 3) / 4;
  const int blocks = min(Blocks, (d.pages + 2 * Warps - 1) / (2 * Warps));
  Search a{d, group, blocks, static_cast<half*>(sheet)};
  if (int rc = launch(name, screen, dim3(blocks, (n + Group - 1) / Group), 32 * Warps, a, queue)) return rc;
  return launch(name, finish, n, Threads, a, queue);
}
}  // namespace honeypot::nano_attention::rank

int32_t attention_nano_read_rank(const attention_nano_read_rank_t* d, void* queue) {
  using namespace honeypot::nano_attention;
  constexpr char name[] = "attention_nano_read_rank";
  if (d->rank < 0 || d->rank >= 4 || d->rows < 512 || d->rows > 4096 || d->pages < 1 || d->pages > 65536)
    return honeypot::refuse(name, "requires a quarter of 512 to 4096 rows and 1 to 65536 pages");
  Desc a{d->rows, d->pages, d->slots, d->chats, d->where_at, d->table, nullptr, d->iq, d->raw,
         d->cache, d->picked, d->scores, d->scratch, nullptr};
  honeypot::links::Group local{};
  local.rank = d->rank;
  return rank::run(name, a, local, d->sheet, queue);
}
