// SPDX-License-Identifier: Apache-2.0
// PLI Labs' twelve-card build e1bc3acc3a2a355b, v41dk23_ops/tokens.cu. Changed for Honeypot.
// The drafter's five picks in one launch. Pick s is the argmax over the vocabulary of
//   (logits[s][v] + w[v] . e(previous token)) / T + G(key, position, v)        (T = 0: no / T, no G)
// lowest id on a tie: the tokens of markov_shard.py and markov_coupled.py. They need the
// previous pick, so the engine runs block scan, shard maximum, four-card sum and pick five
// times over, 20 launches, and reads the whole 16.5 MB table each time.
//
// Here one thread owns one vocabulary row and the blocks stay on the card for all five picks.
// A 4-bit copy of the table (4.1 MB) ranks the rows, and only those that may still win get the
// exact product from their BF16 row:
//   w . e = scale (q . e8) se + error,  |error| <= |w - scale q| |e| + |scale q| |e - se e8|.
// The two errors are rounding noise over 256 terms, so they stay near a sixteenth of that
// limit: 5.3 sixteenths was the largest of 19 million rows of the real table. kSure takes 6.4.
// A row left out wrongly would be a different guess for the target to check, not a different
// text; test_tokens.py counts none. `floor` holds the card's best lower bound, for all blocks.
// Between two picks: the last block to arrive reduces the card's maxima, exchanges them with
// the other three cards (pick.cuh), and raises the flag the other blocks wait on.
//
// So every block of a card must be in before a pick can end, on all four cards at once, and a
// second worker on the same cards may be waiting there the same way (the programs that settle the
// streams: 60 blocks that each fill a unit, for their twins on the other cards). Hence 43
// blocks that each fill a unit too, not 127 small ones that leave no unit empty: where these are
// in, 37 units stay empty, and a settling program, which needs 20 at once, goes on and ends.
// THAT IS NOT ENOUGH beside a launch with much shared memory. Units come in pairs with one split
// of their memory; these blocks have little, so only 4 units are open to the attention of six rows,
// which needs ten: such a pair of launches has stood still that way. Two workers on a card need the context to
// prefer shared memory (cuCtxSetCacheConfig), or 72 KB asked for here (broken.py: hp, hs).
//
// Live rows (a.trust set): the confidence head gives each draft's chance p of being confirmed
// if the ones before it are. A round that checks n drafts keeps 1 + p1 + p1 p2 + ... tokens and
// takes 1 - row_cost (5 - n) of a full round; the n with the best ratio stays, later drafts
// become `dead`, whose rows the target's router gives no experts of their own.
#include "../common/door.hpp"
#include "../include/draft_doors.h"
#include <cuda_fp16.h>

#include <climits>

#include "few.cuh"
#include "spark_pick.cuh"

namespace dk {
constexpr int kHidden = 5120;
constexpr int kDraftRows = 5, kMarkovRank = 256;
struct TokensArgs {
  PickBox* box[4];  // its own, not accept's
  int rank, start, count, stride, vocab;
  const half* logits;       // [5, >= count]
  const uint4* code;        // [count, 8]: 4-bit rows, value + 8
  const float4* row;        // [count]: scale, |w - scale q|, max(|w|, |scale q|), unused
  const uint16_t* weight;   // [count, 256], BF16
  const half* embed;        // [vocab, 256]
  const float4* token;      // [vocab]: se, 1 / se, |e|, sum of e8
  const float* token_error;  // [vocab]: |e - se e8|
  const int64_t* anchor;    // [1]
  const float* temperature;  // [1], 0: greedy
  float temperature_scale;
  const int64_t *key, *positions;  // [1], [5]: the position each pick is for
  int* floor;                      // [5], INT_MIN between launches
  int2* best;                      // [blocks]
  int *arrived, *flag;             // zero between launches; [2], free running
  int64_t* tokens;                 // [5]
  // Live rows: drafts not worth their row in the next round become `dead`. Null: keep all.
  float* trust;              // [10]: the confidence head on each draft row; the same with the token before it
  const float* trust_embed;  // [256], the head's part on that token's embedding
  const float* row_cost;             // [1], the part of a full round that one row takes; < 0: keep all
  int dead;                          // a token id no pick returns
};
}  // namespace dk

namespace {
constexpr int kThreads = 256, kWarps = kThreads / 32, kRank = dk::kMarkovRank;
constexpr int kWide = 3 * kThreads, kWideWarps = kWide / 32;  // of tokens_kernel
constexpr float kLow = -INFINITY, kSure = 0.4f;

// Floats as integers in the same order, for atomicMax.
__device__ __forceinline__ int ordered(float v) {
  const int i = __float_as_int(v);
  return i < 0 ? i ^ 0x7fffffff : i;
}
__device__ __forceinline__ float unordered(int i) {
  return __int_as_float(i < 0 ? i ^ 0x7fffffff : i);
}
__device__ __forceinline__ float bf16(uint32_t bits) { return __uint_as_float(bits << 16); }

constexpr int kIdBits = 20, kIdMask = (1 << kIdBits) - 1;
// How many drafts to check: most tokens per time.
__device__ __forceinline__ int worth(const float* trust, float cost) {
  if (cost < 0.f) return dk::kDraftRows;  // this request's drafts are checked elsewhere
  float chain = 1.f, tokens = 1.f, best = 1.f / (1.f - dk::kDraftRows * cost);
  int n = 0;
#pragma unroll
  for (int i = 0; i < dk::kDraftRows; ++i) {
    chain /= 1.f + expf(-trust[i]);
    tokens += chain;
    const float rate = tokens / (1.f - (dk::kDraftRows - 1 - i) * cost);
    if (rate > best) best = rate, n = i + 1;
  }
  return n;
}

template <bool Sharded>
__global__ void __launch_bounds__(kWide, 1)
    tokens_kernel(const __grid_constant__ dk::TokensArgs a) {
  __shared__ float e[kRank];
  __shared__ union { signed char byte[kRank]; int word[kRank / 4]; } e8;
  __shared__ Best part[kWideWarps];
  __shared__ int token, turn, lift[kWideWarps];
  __shared__ float bar;  // no row below this can win
  __shared__ uint32_t begin;
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31, blocks = gridDim.x;
  const int local = blockIdx.x * kWide + t;
  volatile int* const flag = a.flag;

  const float given = *a.temperature;
  const bool noisy = given > 0.f;
  const float temperature = noisy ? given * a.temperature_scale : 1.f;
  if (!t) {
    begin = uint32_t(flag[0]);  // before this block's first arrival, so before anyone can raise it
    const int64_t first = *a.anchor;
    token = int(first < 0 ? 0 : first >= a.vocab ? a.vocab - 1 : first);
  }
  __syncthreads();

#pragma unroll 1
  for (int s = 0; s < dk::kDraftRows; ++s) {
    const float4 prev = a.token[token];  // se, 1 / se, |e|, sum of e8
    if (t < kRank) {
      const float value = __half2float(a.embed[int64_t(token) * kRank + t]);
      e[t] = value;
      e8.byte[t] = static_cast<signed char>(__float2int_rn(value * prev.y));
    }
    Best best{kLow, 0x7fffffff};
    // A vocabulary quarter fits in 43 resident blocks. On one card
    // those blocks also handle the other quarters before advancing.
#pragma unroll 1
    for (int stripe = 0; stripe < (Sharded ? 1 : 4); ++stripe) {
      const int offset = stripe * blocks * kWide;
      const int v = offset + local;
      const bool live = v < a.count;
      const float logit = live ? __half2float(a.logits[s * a.stride + v]) : kLow;
      const float4 row = live ? a.row[v] : make_float4(0.f, 0.f, 0.f, 0.f);
      const float noise = noisy && live ? keyed_noise(row_seed(*a.key, a.positions[s]), uint32_t(a.start + v)) : 0.f;
      const auto score = [&](float logit) { return logit / temperature + noise; };
      float high = kLow, low = kLow;
      __syncthreads();
      if (live) {
        const uint4* code = a.code + size_t(v) * (kRank / 32);
        int sum = 0;
#pragma unroll
        for (int i = 0; i < kRank / 32; ++i) {
          const uint4 q = __ldg(code + i);
          const uint32_t w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            sum = dot4(w[j] & 0x0f0f0f0fu, e8.word[8 * i + 2 * j], sum);
            sum = dot4((w[j] >> 4) & 0x0f0f0f0fu, e8.word[8 * i + 2 * j + 1], sum);
          }
        }
        // The nibbles are q + 8. The last term: the exact sum is FP32 as well.
        const float near = logit + row.x * prev.x * float(sum - 8 * __float2int_rn(prev.w));
        const float bound = kSure * (row.y * prev.z + row.z * a.token_error[token]) + row.z * prev.z * 3e-5f;
        high = score(near + bound), low = score(near - bound);
      }
#pragma unroll
      for (int i = 16; i; i >>= 1) low = fmaxf(low, __shfl_xor_sync(~0u, low, i));
      if (!lane) lift[warp] = ordered(low);
      __syncthreads();
      if (!t) {
        int m = lift[0];
#pragma unroll
        for (int i = 1; i < kWideWarps; ++i) m = max(m, lift[i]);
        bar = unordered(max(m, atomicMax(a.floor + s, m)));
      }
      __syncthreads();
      // Exact products, one row a warp at a time, most promising first.
      bool again;
      do {
        __syncthreads();
        const float limit = bar;
        const Best top = warp_best({high >= limit ? high : kLow, lane});
        if (top.value > kLow) {
          const int at = offset + blockIdx.x * kWide + warp * 32 + top.id;
          const uint4 w = *reinterpret_cast<const uint4*>(a.weight + size_t(at) * kRank + lane * 8);
          const uint32_t h[4] = {w.x, w.y, w.z, w.w};
          float sum = 0.f;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            sum = fmaf(bf16(h[j] & 0xffffu), e[lane * 8 + 2 * j], sum);
            sum = fmaf(bf16(h[j] >> 16), e[lane * 8 + 2 * j + 1], sum);
          }
#pragma unroll
          for (int i = 16; i; i >>= 1) sum += __shfl_xor_sync(~0u, sum, i);
          const float exact = __shfl_sync(~0u, score(logit + sum), top.id);
          best = better(best, {exact, a.start + at});
          if (lane == top.id) high = kLow;
        }
        if (!lane) part[warp] = best;
        __syncthreads();
        float m = limit;
#pragma unroll
        for (int i = 0; i < kWideWarps; ++i) m = fmaxf(m, part[i].value);
        again = __syncthreads_or(high > kLow && high >= m);
        if (!t) bar = fmaxf(m, unordered(static_cast<volatile int*>(a.floor)[s]));
      } while (again);
    }
    if (!t) {
      best = part[0];
#pragma unroll
      for (int i = 1; i < kWideWarps; ++i) best = better(best, part[i]);
      a.best[blockIdx.x] = {__float_as_int(best.value), best.id};
      __threadfence();
      turn = atomicAdd(a.arrived, 1);
    }
    __syncthreads();
    if (turn == blocks - 1) {
      best = {kLow, 0x7fffffff};
#pragma unroll 1
      for (int b = t; b < blocks; b += kWide) {
        const int2 one = __ldcg(a.best + b);
        best = better(best, {__int_as_float(one.x), one.y});
      }
      best = warp_best(best);
      float sure = a.trust && t < kRank ? e[t] * a.trust_embed[t] : 0.f;
#pragma unroll
      for (int i = 16; i; i >>= 1) sure += __shfl_xor_sync(~0u, sure, i);
      if (!lane) part[warp] = best, lift[warp] = __float_as_int(sure);
      __syncthreads();
      if (!t) {
#pragma unroll
        for (int i = 1; i < kWideWarps; ++i) best = better(best, part[i]), sure += __int_as_float(lift[i]);
        if (a.trust) {
          float* const sum = a.trust + dk::kDraftRows;  // the last block is another one each time
          sum[s] = sure + a.trust[s];
          // The winner's count goes with its id, so the four cards cannot disagree.
          if (s == dk::kDraftRows - 1) best.id = (best.id & kIdMask) | worth(sum, *a.row_cost) << kIdBits;
        }
        part[0] = best;
      }
      __syncthreads();
      if constexpr (Sharded) exchange(a.box, a.rank, part, 1);
      __syncthreads();
      if (!t) {
        int id = part[0].id;
        if (a.trust) {
          const int live_rows = s == dk::kDraftRows - 1 ? id >> kIdBits : dk::kDraftRows;
          id &= kIdMask;
          a.tokens[s] = id == a.dead ? 0 : id;
          for (int i = live_rows; i < dk::kDraftRows; ++i) a.tokens[i] = a.dead;
        } else {
          a.tokens[s] = id;
        }
        token = min(id, a.vocab - 1);  // no number at all in the logits: the engine's reserved id
        *a.arrived = 0;
        if (s == dk::kDraftRows - 1)
          for (int i = 0; i < dk::kDraftRows; ++i) a.floor[i] = INT_MIN;
        flag[1] = token;
        __threadfence();
        flag[0] = int(begin + s + 1);
      }
    } else if (s + 1 < dk::kDraftRows && !t) {
      for (auto since = now(); uint32_t(flag[0]) != begin + s + 1;) look(since, "Markov step", flag[0]);
      __threadfence();
      token = flag[1];
    }
    __syncthreads();
  }
}

// x * rsqrt(mean(x * x) + 1e-20) * w, FP32 in, FP16 out: the drafter's last norm, one block a row. Woven: as few.cuh says; else row by row.
__global__ void __launch_bounds__(kThreads, 2)
    head_input_kernel(const float* __restrict__ x, const float* __restrict__ w, half* __restrict__ y,
                      const float* __restrict__ trust_w, float* __restrict__ trust, bool woven) {
  constexpr int kEach = dk::kHidden / kThreads;
  __shared__ float part[kWarps];
  const int t = threadIdx.x, lane = t & 31;
  x += blockIdx.x * dk::kHidden;
  float v[kEach], sum = 0.f;
#pragma unroll
  for (int i = 0; i < kEach; ++i) v[i] = __ldg(x + i * kThreads + t), sum = fmaf(v[i], v[i], sum);
#pragma unroll
  for (int i = 16; i; i >>= 1) sum += __shfl_xor_sync(~0u, sum, i);
  if (!lane) part[t >> 5] = sum;
  __syncthreads();
  sum = part[0];
#pragma unroll
  for (int i = 1; i < kWarps; ++i) sum += part[i];
  const float r = rsqrtf(sum / dk::kHidden + 1e-20f);
  if (trust) {
    float sure = 0.f;
    float* const to = trust + blockIdx.x;
#pragma unroll
    for (int i = 0; i < kEach; ++i) sure = fmaf(v[i], __ldg(trust_w + i * kThreads + t), sure);
#pragma unroll
    for (int i = 16; i; i >>= 1) sure += __shfl_xor_sync(~0u, sure, i);
    __syncthreads();
    if (!lane) part[t >> 5] = sure;
    __syncthreads();
    if (!t) {
#pragma unroll
      for (int i = 1; i < kWarps; ++i) sure += part[i];
      *to = sure;
    }
  }
#pragma unroll
  for (int i = 0; i < kEach; ++i) {
    const int row = blockIdx.x, input = i * kThreads + t;
    y[woven ? honeypot::few::woven(row, input) : row * dk::kHidden + input] = __float2half_rn(v[i] * r * __ldg(w + input));
  }
}
}  // namespace

static honeypot::Kernels ready(tokens_kernel<false>, tokens_kernel<true>, head_input_kernel);

int32_t draft_spark_head(const draft_spark_head_t* d, void* queue) {
  if (bool(d->projection) != bool(d->trust))
    return honeypot::refuse(__func__, "supply both confidence operands together");
  if (bool(d->woven) == bool(d->output) || (d->woven && d->rows > honeypot::few::Lines)) return honeypot::refuse(__func__, "either rows one after the other or eight woven");
  head_input_kernel<<<d->rows, kThreads, 0, static_cast<cudaStream_t>(queue)>>>(
      static_cast<const float*>(d->input), static_cast<const float*>(d->norm), static_cast<half*>(d->woven ? d->woven : d->output),
      static_cast<const float*>(d->projection), static_cast<float*>(d->trust), bool(d->woven));
  return honeypot::answer(__func__, cudaGetLastError());
}

template <bool Sharded, class T>
static int32_t chain(const char* name, const T& d, void* queue) {
  dk::TokensArgs a{};
  if constexpr (Sharded) {
    a.rank = d.rank;
    a.box[0] = static_cast<dk::PickBox*>(d.box0);
    a.box[1] = static_cast<dk::PickBox*>(d.box1);
    a.box[2] = static_cast<dk::PickBox*>(d.box2);
    a.box[3] = static_cast<dk::PickBox*>(d.box3);
  }
  if (bool(d.trust) != bool(d.trust_embed) || bool(d.trust) != bool(d.row_cost))
    return honeypot::refuse(name, "supply all three confidence operands together");
  a.vocab = 129280;
  a.count = a.stride = Sharded ? 32320 : a.vocab;
  a.start = a.rank * a.count;
  a.logits = static_cast<const half*>(d.logits);
  a.code = static_cast<const uint4*>(d.code);
  a.row = static_cast<const float4*>(d.bounds);
  a.weight = static_cast<const uint16_t*>(d.markov);
  a.embed = static_cast<const half*>(d.embed);
  a.token = static_cast<const float4*>(d.token);
  a.token_error = static_cast<const float*>(d.error);
  a.anchor = static_cast<const int64_t*>(d.anchor);
  a.temperature = static_cast<const float*>(d.temperature);
  a.temperature_scale = 1.f;
  a.key = static_cast<const int64_t*>(d.key);
  a.positions = static_cast<const int64_t*>(d.positions);
  a.floor = static_cast<int*>(d.floor);
  a.best = static_cast<int2*>(d.best);
  a.arrived = static_cast<int*>(d.arrived);
  a.flag = static_cast<int*>(d.flag);
  a.tokens = static_cast<int64_t*>(d.tokens);
  a.trust = static_cast<float*>(d.trust);
  a.trust_embed = static_cast<const float*>(d.trust_embed);
  a.row_cost = static_cast<const float*>(d.row_cost);
  a.dead = d.dead;
  return honeypot::launch_together(name, tokens_kernel<Sharded>, 43, kWide, a, queue);
}

int32_t draft_spark_chain(const draft_spark_chain_t* d, void* queue) {
  return chain<false>(__func__, *d, queue);
}

int32_t draft_spark_chain_four(const draft_spark_chain_four_t* d, void* queue) {
  return chain<true>(__func__, *d, queue);
}
