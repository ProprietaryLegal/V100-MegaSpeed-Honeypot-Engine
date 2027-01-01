// SPDX-License-Identifier: Apache-2.0
// PLI Labs. From Nano's prefix screen and stable radix pool at af10bae5.
// Qwen ranks groups of four. Only original FP32 scores and logical
// positions decide membership in the top 512. The cards take the bands of 32
// rows by turns: a later row has more groups to rank, and behind a short text
// the last quarter of the rows had nearly all of that work.
#pragma once
namespace screen {
constexpr int K = 512, Group = 32, Warps = 6, Blocks = 128;
constexpr int Capacity = 4096 - K;

// Keep the row's index queries intact. Between them and the local heads
// there is room for the group maxima and 512 survivors.
constexpr int Norms = 2048;
static_assert(Norms + Blocks * Warps <= 4096 - K);
template <int Cards>
struct Search {
  A all;
  Peers peers;
  int blocks;
  // This card's bands and rows, and the row of the pass that one of them is.
  __host__ __device__ int bands() const {
    if constexpr (Cards == 1) return (all.rows + Group - 1) / Group;
    const auto& g = peers.group;
    return ((all.rows + Group - 1) / Group - g.rank + g.cards - 1) / g.cards;
  }
  __host__ __device__ int row(int own) const {
    if constexpr (Cards == 1) return own;
    return (own / Group * peers.group.cards + peers.group.rank) * Group + own % Group;
  }
  __host__ __device__ int rows() const {
    if constexpr (Cards == 1) return all.rows;
    const int full = bands() * Group;
    return full - max(0, row(full - 1) + 1 - all.rows);
  }
  __device__ float* norms(int r) const {
    if constexpr (Cards == 1) return f(all.sums) + size_t(all.rows) * stride + size_t(r / Group) * (Blocks * Warps);
    return f(all.sums) + (r / Group * Group) * stride + Norms;
  }
  __device__ float* saved(int r) const {
    if constexpr (Cards == 1)
      return f(all.sums) + size_t(all.rows) * stride + size_t((all.rows + Group - 1) / Group) * (Blocks * Warps) + size_t(r) * K;
    return f(all.sums) + r * stride + 4096 - K;
  }
  // Half scores, a row behind the other. On four cards there is room for a quarter of the
  // rows as floats: enough for the 31 more that the last band may bring, as
  // no fewer than 128 rows a card and 513 groups are ever ranked. On one card `all.scores`
  // holds every row as floats (twice the width of half), and only rows `< all.rows` are
  // written, not the whole band of 32 — so 9 to 15 rows are safe too.
  __device__ half* sheet(int own) const {
    const auto base = (uintptr_t(all.scores) + 15) & ~uintptr_t(15);
    return reinterpret_cast<half*>(base) + size_t(own) * ((all.slots / 4 + 7) & ~7);
  }
};

__device__ __forceinline__ const half* lookup(const A& a, int g) {
  return h(a.index) + (ints(a.table)[g / 4] * 4 + g % 4) * 128;
}

__device__ __forceinline__ void mma(float* v, unsigned a, unsigned b, unsigned c, unsigned d) {
  asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7},{%8,%9},{%10,%11},{%0,%1,%2,%3,%4,%5,%6,%7};"
      :"+f"(v[0]),"+f"(v[1]),"+f"(v[2]),"+f"(v[3]),"+f"(v[4]),"+f"(v[5]),"+f"(v[6]),"+f"(v[7])
      :"r"(a),"r"(b),"r"(c),"r"(d));
}

// One warp keeps 32 keys. A lane owns all four terms of two scores.
struct alignas(16) Queries {
  uint4 q[Group][4][17];
  int length[Group];
};

__device__ __forceinline__ float combine(const float* dots) {
  const float lo = fmaxf(dots[0], 0.f) + fmaxf(dots[1], 0.f);
  return (lo + fmaxf(dots[4], 0.f) + fmaxf(dots[5], 0.f)) * rsqrtf(128.f);
}

template <int Cards>
__global__ __launch_bounds__(Warps * 32, 2) void score(Search<Cards> a) {
  __shared__ Queries query;
  const A& d = a.all;
  const int t = threadIdx.x, w = t / 32, l = lane();
  const int stripe = Cards == 1 ? int(blockIdx.y) : int(blockIdx.x);
  const int band_idx = Cards == 1 ? int(blockIdx.x) : int(blockIdx.y);
  const int own = band_idx * Group, first = a.row(own);
  const int r = first + l;
  const int length = r < d.rows && ints(d.places)[r] != -2 ? (*ints(d.first) + r + 1) / 4 : 0;
  const int count = int(warp_max(float(length)));
  if (count <= K) return;
  if (count <= stripe * Warps * 32) {
    if (!l) a.norms(first)[stripe * Warps + w] = 0;
    return;
  }
  if (!w) query.length[l] = length;
  __syncthreads();
  for (int j = t; j < Group * 64; j += Warps * 32) {
    uint4 packed{};
    if (query.length[j / 64] > K) {
      const float* q = f(d.sums) + (first + j / 64) * stride + 4096 + (j % 64) * 8;
      packed = make_uint4(as_bits(__floats2half2_rn(q[0], q[1])), as_bits(__floats2half2_rn(q[2], q[3])),
                          as_bits(__floats2half2_rn(q[4], q[5])), as_bits(__floats2half2_rn(q[6], q[7])));
    }
    query.q[j / 64][(j / 16) % 4][j % 16] = packed;
  }
  __syncthreads();
  const int fragment = (l & 3) + (l >> 4) * 4;
  const int key = (l & 12) * 2 + (fragment & 4) + (l & 1) * 2 + ((l & 2) >> 1);
  const int head = (l & 1) + ((l & 16) >> 3);
  const int pair = (l & 2) >> 1;
  float largest = 0;
  for (int start = (stripe * Warps + w) * 32; start < count; start += a.blocks * Warps * 32) {
    const half* base = lookup(d, min(start + key, count - 1));
    uint4 keys[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) keys[j] = __ldg(reinterpret_cast<const uint4*>(base) + j);
    // The diagonal of each eight-key Gram matrix contains the squared
    // norms. Off-diagonal entries cannot lower the maximum.
    float gram[8]{};
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      uint4 v = keys[j];
      mma(gram, v.x, v.y, v.x, v.y);
      mma(gram, v.z, v.w, v.z, v.w);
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
        for (int i = 0; i < 4; ++i) mma(sums[i], keys[j].x, keys[j].y, q[i].x, q[i].y);
#pragma unroll
        for (int i = 0; i < 4; ++i) mma(sums[i], keys[j].z, keys[j].w, q[i].z, q[i].w);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        int r = tile + 2 * i + pair, pos = start + (key & ~1);
        int end = query.length[r];
        if (end > K && pos < ((end + 7) & ~7))
          reinterpret_cast<half2*>(a.sheet(own + r))[pos / 2] =
              __floats2half2_rn(combine(sums[i]), combine(sums[i] + 2));
      }
    }
  }
  largest = warp_max(largest);
  if (!l) a.norms(first)[stripe * Warps + w] = largest;
}

// The low keys come first, including lower positions at a tie. Signed
// zeros compare equal. Relative order of surviving positions never changes.
__device__ unsigned ordered(float x) {
  unsigned bits = __float_as_uint(x == 0.f ? 0.f : x);
  return bits & 0x80000000u ? bits : bits ^ 0x7fffffffu;
}

__device__ float score_of(unsigned key) {
  return __uint_as_float(key & 0x80000000u ? key : key ^ 0x7fffffffu);
}

constexpr int Threads = 512;
constexpr int Run = 4096 / Threads;

// Exclusive prefix over the block. The two counts used for compaction
// fit side by side, since neither can exceed 4096.
__device__ unsigned before(unsigned n) {
  __shared__ unsigned totals[Threads / 32];
  unsigned sum = n;
  int w = threadIdx.x / 32;
#pragma unroll
  for (int d = 1; d < 32; d *= 2) {
    unsigned x = __shfl_up_sync(~0u, sum, d);
    if (lane() >= d) sum += x;
  }
  if (lane() == 31) totals[w] = sum;
  __syncthreads();
  if (w == 0) {
    unsigned block = lane() < Threads / 32 ? totals[lane()] : 0;
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
      unsigned x = __shfl_up_sync(~0u, block, d);
      if (lane() >= d) block += x;
    }
    if (lane() < Threads / 32) totals[lane()] = block;
  }
  __syncthreads();
  if (w) sum += totals[w - 1];
  __syncthreads();
  return sum - n;
}

struct Pool {
  // Padding after each 32 keys spreads consecutive runs over all banks.
  unsigned keys[128][33];
  unsigned hist[256], bound, left;
  int prior[K], candidates[Capacity];
  float q[4][128];

  __device__ unsigned& at(int i) { return keys[i / 32][i % 32]; }

  __device__ void cut(int n) {
    const int t = threadIdx.x;
    unsigned prefix = 0, mask = 0, want = K;
    for (int shift = 24; shift >= 0; shift -= 8) {
      if (t < 256) hist[t] = 0;
      __syncthreads();
      for (int base = 0; base < n; base += Threads) {
        const int i = base + t;
        const unsigned key = i < n ? at(i) : 0;
        const bool live = i < n && (key & mask) == prefix;
        const unsigned voters = __ballot_sync(~0u, live);
        if (live) {
          // Most first bytes are alike. Send one count per distinct byte.
          const unsigned bin = (key >> shift) & 255;
          const unsigned peers = __match_any_sync(voters, bin);
          if (lane() == __ffs(peers) - 1) atomicAdd(hist + bin, unsigned(__popc(peers)));
        }
      }
      __syncthreads();
      const unsigned start = before(t < 256 ? hist[t] : 0);
      if (t < 256 && start < want && want <= start + hist[t]) {
        bound = prefix | (unsigned(t) << shift);
        left = want - start;
      }
      __syncthreads();
      prefix = bound;
      want = left;
      mask |= 255u << shift;
      __syncthreads();
    }
  }

  __device__ void keep(int n, int kept, int* positions, float* scores) {
    int t = threadIdx.x;
    unsigned ahead = 0, ties = 0;
#pragma unroll
    for (int i = 0; i < Run; ++i) {
      if (t * Run + i >= n) continue;
      unsigned key = at(t * Run + i);
      if (key < bound) ahead |= 1u << i;
      if (key == bound) ties |= 1u << i;
    }
    unsigned counts = before(__popc(ahead) + (unsigned(__popc(ties)) << 16));
    unsigned equal = min(left, counts >> 16);
    unsigned out = (counts & 65535) + equal;
    for (unsigned bits = ahead | ties; bits; bits &= bits - 1) {
      int i = __ffs(bits) - 1;
      if ((ties & (1u << i)) && equal++ >= left) continue;
      int j = t * Run + i;
      positions[out] = j < kept ? prior[j] : candidates[j - kept];
      scores[out++] = score_of(at(j));
    }
    __syncthreads();
  }
};

__device__ __forceinline__ void reduce(const A& a, Pool& pool, int r, int kept, int n,
                                       int* dest, float* saved) {
  for (int i = threadIdx.x; i < kept; i += Threads) {
    pool.prior[i] = dest[i];
    pool.at(i) = ordered(saved[i]);
  }
  pool.q[threadIdx.x / 128][threadIdx.x & 127] = f(a.sums)[r * stride + 4096 + threadIdx.x];
  __syncthreads();
  // A half warp scores one key. Keep both columns sixteen apart
  // together and add them before the four shorter butterfly steps.
  const int col = lane() & 15;
  const unsigned mask = 0xffffu << (lane() & 16);
  for (int j = kept + threadIdx.x / 16; j < n; j += Threads / 16) {
    const half* index = lookup(a, pool.candidates[j - kept]);
    float sums[4][2] = {};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const int c = i * 32 + side * 16 + col;
        const float x = float(index[c]);
#pragma unroll
        for (int k = 0; k < 4; ++k)
          sums[k][side] = fmaf(pool.q[k][c], x, sums[k][side]);
      }
    }
    float score = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float v = sums[k][0] + sums[k][1];
#pragma unroll
      for (int off = 8; off; off >>= 1)
        v += __shfl_xor_sync(mask, v, off, 16);
      score += fmaxf(v, 0.f);
    }
    if (!col) pool.at(j) = ordered(score * rsqrtf(128.f));
  }
  __syncthreads();
  pool.cut(n);
  pool.keep(n, kept, dest, saved);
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

template <int Cards>
__device__ __forceinline__ unsigned threshold(Search<Cards> a, Work& work, int r, int count,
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
  for (int base = 0; base < count; base += Threads * 8) {
    const int first = base + t * 8;
    const uint4 words = first < count ? *reinterpret_cast<const uint4*>(scores + first) : uint4{};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const bool live = first + i < count;
      unsigned bin = 0;
      if (live) {
        unsigned c = code(reinterpret_cast<const half*>(&words)[i]);
        bin = c >> 4;
        if (bin >= split)
          bin = bin >= split + 256 ? bin + 3840 : c - 15 * split;
      }
      const unsigned voters = __ballot_sync(~0u, live);
      if (live) {
        const unsigned peers = __match_any_sync(voters, bin);
        if (lane() == __ffs(peers) - 1) atomicAdd(work.bins + bin, unsigned(__popc(peers)));
      }
    }
  }
  __syncthreads();
  unsigned sum = 0;
#pragma unroll
  for (int i = 0; i < 16; ++i) sum += work.bins[t * 16 + i];
  unsigned at = before(sum);
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const unsigned b = work.bins[t * 16 + i];
    if (at < K && at + b >= K) {
      unsigned bin = t * 16 + i;
      bound = bin < split ? bin * 16 + 15 : bin < split + 4096
          ? bin + 15 * split : (bin - 3840) * 16 + 15;
    }
    at += b;
  }
  __syncthreads();

  // A Volta MMA aligns four products and one accumulator. Allow six
  // discarded units of 2^-23 per step, 32 steps, plus the FP32 tree and
  // the four heads. Cauchy bounds the absolute products, including when
  // signs cancel. 2*(32*6 + 32) < 512 units of 2^-23. The 32
  // include the reduction tree, both final scores and norm rounding.
  float peak = 0;
  for (int i = t; i < a.blocks * Warps; i += Threads) peak = fmaxf(peak, a.norms(r)[i]);
  peak = warp_max(peak);
  if (!lane()) work.bins[t / 32] = __float_as_uint(peak);
  __syncthreads();
  peak = warp_max(lane() < Threads / 32 ? __uint_as_float(work.bins[lane()]) : 0.f);
  // Bound both sides of the cut. For the rounded query use its actual
  // L2 error, including subnormals, with extra room for FP32 reduction.
  float scale = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float sq = 0, residual = 0;
#pragma unroll
    for (int k = 0; k < 128; k += 32) {
      float x = f(a.all.sums)[r * stride + 4096 + j * 128 + k + lane()];
      float e = x - float(__float2half_rn(x));
      sq += x * x;
      residual += e * e;
    }
    scale += sqrtf(warp_sum(sq)) * 0x1p-14f + 2.001f * sqrtf(warp_sum(residual));
  }
  // One lower half value encloses the rounding cell of the last
  // possible winner. Round down again after subtracting the gap.
  unsigned next = bound + 1;
  float low = float(__ushort_as_half(next & 32768 ? next : next ^ 32767));
  float gap = sqrtf(peak) * scale * rsqrtf(128.f);
  __syncthreads();
  return isfinite(low) && isfinite(gap) ? code(__float2half_rd(low - gap)) : 65535;
}

template <int Cards>
__global__ __launch_bounds__(Threads, Cards == 1 ? 2 : 1) void finish(Search<Cards> a) {
  __shared__ Work work;
  __shared__ int total;
  const A& d = a.all;
  const int r = a.row(blockIdx.x), t = threadIdx.x, count = (*ints(d.first) + r + 1) / 4;
  if (count <= K || ints(d.places)[r] == -2) return;
  int* dest = ints(d.chosen) + r * K;
  float* saved = a.saved(r);
  const half* scores = a.sheet(blockIdx.x);
  unsigned limit = threshold<Cards>(a, work, r, count, scores);
  int* candidates = work.pool.candidates;
  int have = 0, kept = 0;
  // Append in position order. At a tie spanning several pools,
  // keep the earliest K best keys before accepting more.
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
      reduce(d, work.pool, r, kept, kept + min(have, Capacity), dest, saved);
      kept = K;
      have = max(0, have - Capacity);
      if (!have) break;
      offset -= Capacity;
    }
  }
  if constexpr (Cards > 1) {
    if (!a.peers.state->fault && t < 128) {
      const uint4 choices = reinterpret_cast<const uint4*>(dest)[t];
      const int i = r * 128 + t;
      a.peers.one[i] = choices;
      if (a.peers.group.cards == 4) {
        a.peers.two[i] = choices;
        a.peers.three[i] = choices;
      }
    }
  }
}
}  // namespace screen
