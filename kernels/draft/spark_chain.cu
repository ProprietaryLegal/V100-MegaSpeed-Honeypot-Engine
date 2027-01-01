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

#include "../common/deepseek.cuh"
#include "few.cuh"
#include "note.cuh"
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
struct TokensManyArgs {
  PickBox* box[4];
  int chats, rank, start, count, vocab, dead;
  const half* logits;
  const uint4* code;
  const float4* row;
  const uint16_t* weight;
  const half* embed;
  const float4* token;
  const float* token_error;
  int* control[4];
  const int64_t* positions[4];
  int2* best;
  int64_t* tokens[4];
  float* trust[4];
  const float* trust_embed;
  int* report[4];
  float* confidence;
};
}  // namespace dk

namespace {
constexpr int kThreads = 256, kWarps = kThreads / 32, kRank = dk::kMarkovRank;
// 80 blocks (one per V100 SM) x 512 threads (16 warps): 404 rows/block (4 warps x 26 + 12 warps x 25 = 404, 80 x 404 = 32,320).
// Each warp reads one 128-byte Q4 row per whole cache line (32 lanes x 4 bytes). For spark_chain_four (Sharded = true), all 26
// rows stay in registers across all five Markov steps so the 4.14 MB Q4 table is read from HBM once instead of five times.
constexpr int kChainBlocks = 80, kChainThreads = 512, kChainWarps = kChainThreads / 32;
constexpr int kBlockRows = 404;
static_assert(kChainBlocks * kBlockRows == 32320 && 4 * 26 + 12 * 25 == kBlockRows);
constexpr float kLow = -INFINITY, kSure = 0.4f;

// Floats as integers in the same order, for atomicMax.
__device__ __forceinline__ int ordered(float v) {
  const int i = __float_as_int(v);
  return i < 0 ? i ^ 0x7fffffff : i;
}
__device__ __forceinline__ float unordered(int i) {
  return __int_as_float(i < 0 ? i ^ 0x7fffffff : i);
}
__device__ __forceinline__ unsigned long long as_key(Best b) {
  if (b.value != b.value) return 0ull;
  const int bits = __float_as_int(__fadd_rn(b.value, 0.f));  // no -0
  return (static_cast<unsigned long long>(bits < 0 ? ~unsigned(bits) : unsigned(bits) | 0x80000000u) << 32) | ~unsigned(b.id);
}
__device__ __forceinline__ Best of_key(unsigned long long key) {
  if (!key) return {kLow, 0x7fffffff};
  const unsigned order = static_cast<unsigned>(key >> 32);
  return {__uint_as_float(order & 0x80000000u ? order & 0x7fffffffu : ~order), int(~static_cast<unsigned>(key))};
}
__device__ __forceinline__ float bf16(uint32_t bits) { return __uint_as_float(bits << 16); }

__device__ __forceinline__ int dot_q4_u4(uint4 u, const int* e_lo, const int* e_hi, int s) {
  s = dot4(u.x & 0x0f0f0f0fu, e_lo[0], s);
  s = dot4((u.x >> 4) & 0x0f0f0f0fu, e_hi[0], s);
  s = dot4(u.y & 0x0f0f0f0fu, e_lo[1], s);
  s = dot4((u.y >> 4) & 0x0f0f0f0fu, e_hi[1], s);
  s = dot4(u.z & 0x0f0f0f0fu, e_lo[2], s);
  s = dot4((u.z >> 4) & 0x0f0f0f0fu, e_hi[2], s);
  s = dot4(u.w & 0x0f0f0f0fu, e_lo[3], s);
  return dot4((u.w >> 4) & 0x0f0f0f0fu, e_hi[3], s);
}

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
__global__ void __launch_bounds__(kChainThreads, 1)
    tokens_kernel(const __grid_constant__ dk::TokensArgs a) {
  __shared__ float e[kRank];
  __shared__ union { signed char byte[kRank]; int word[kRank / 4]; } e8;
  __shared__ Best part[kChainWarps];
  __shared__ int token, turn, lift[kChainWarps];
  __shared__ float bar;  // no row below this can win
  __shared__ uint32_t begin;
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31, blocks = gridDim.x;
  const int q = lane & 3, g = lane >> 2;
  const int v_local = q * 8 + g;
  const int warp_rows = warp < 4 ? 26 : 25;
  const int warp_off = blockIdx.x * kBlockRows + (warp < 4 ? warp * 26 : 104 + (warp - 4) * 25);
  const uint4* const code_u4 = a.code;
  unsigned long long* const winner = reinterpret_cast<unsigned long long*>(a.best);
  volatile int* const flag = a.flag;

  const float given = *a.temperature;
  const bool noisy = given > 0.f;
  const float temperature = noisy ? given * a.temperature_scale : 1.f;
  if (!t) {
    begin = uint32_t(flag[0]);  // before this block's first arrival, so before anyone can raise it
    const int64_t first = *a.anchor;
    token = int(first < 0 ? 0 : first >= a.vocab ? a.vocab - 1 : first);
  }
  if (blockIdx.x == 0) {
    if (t < dk::kDraftRows) winner[t] = 0ull;
    __threadfence();
    __syncthreads();
    if (!t) atomicAdd(a.arrived, 1);
  }
  __syncthreads();

  // Keep row bounds in registers once for all five steps; for Sharded = true, 4.14 MB Q4 fits in V100's 6 MB L2 via __ldg.
  float4 row_reg{};
  if constexpr (Sharded) {
    if (v_local < warp_rows) row_reg = __ldg(a.row + warp_off + v_local);
  }

#pragma unroll 1
  for (int s = 0; s < dk::kDraftRows; ++s) {
    const float4 prev = a.token[token];  // se, 1 / se, |e|, sum of e8
    if (t < kRank) {
      const float value = __half2float(a.embed[int64_t(token) * kRank + t]);
      e[t] = value;
      e8.byte[t] = static_cast<signed char>(__float2int_rn(value * prev.y));
    }
    __syncthreads();
    int e_lo[8], e_hi[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      e_lo[k] = e8.word[2 * (8 * q + k)];
      e_hi[k] = e8.word[2 * (8 * q + k) + 1];
    }
    const int sum_e8 = 8 * __float2int_rn(prev.w);
    const float tok_err = a.token_error[token];
    const uint32_t step_seed = noisy ? row_seed(*a.key, a.positions[s]) : 0u;
    Best best{kLow, 0x7fffffff};
#pragma unroll 1
    for (int stripe = 0; stripe < (Sharded ? 1 : 4); ++stripe) {
      const int base = stripe * (kChainBlocks * kBlockRows) + warp_off;
      const int v = base + v_local;
      const bool live = v_local < warp_rows;
      const float logit = live ? __half2float(a.logits[s * a.stride + v]) : kLow;
      const float4 row = Sharded ? row_reg : (live ? __ldg(a.row + v) : make_float4(0.f, 0.f, 0.f, 0.f));
      const float noise = noisy && live ? keyed_noise(step_seed, uint32_t(a.start + v)) : 0.f;
      const auto score = [&](float l) { return l / temperature + noise; };
      int my_sum = 0;
      if constexpr (Sharded) {
#pragma unroll
        for (int it = 0; it < 4; ++it) {
          const int rl = it * 8 + g;
          int sum = 0;
          if (rl < warp_rows) {
            const uint4* const rp = code_u4 + size_t(base + rl) * 8;
            const uint4 u0 = __ldg(rp + 2 * q);
            const uint4 u1 = __ldg(rp + 2 * q + 1);
            sum = dot_q4_u4(u0, e_lo, e_hi, 0);
            sum = dot_q4_u4(u1, e_lo + 4, e_hi + 4, sum);
          }
          sum += __shfl_xor_sync(~0u, sum, 1);
          sum += __shfl_xor_sync(~0u, sum, 2);
          if (q == it) my_sum = sum;
        }
      } else {
#pragma unroll
        for (int it = 0; it < 4; ++it) {
          const int rl = it * 8 + g;
          int sum = 0;
          if (rl < warp_rows) {
            const uint4* const rp = code_u4 + size_t(base + rl) * 8;
            const uint4 u0 = __ldcs(rp + 2 * q);
            const uint4 u1 = __ldcs(rp + 2 * q + 1);
            sum = dot_q4_u4(u0, e_lo, e_hi, 0);
            sum = dot_q4_u4(u1, e_lo + 4, e_hi + 4, sum);
          }
          sum += __shfl_xor_sync(~0u, sum, 1);
          sum += __shfl_xor_sync(~0u, sum, 2);
          if (q == it) my_sum = sum;
        }
      }
      float high = kLow, low = kLow;
      if (live) {
        const float near = logit + row.x * prev.x * float(my_sum - sum_e8);
        const float bound = kSure * (row.y * prev.z + row.z * tok_err) + row.z * prev.z * 3e-5f;
        high = score(near + bound), low = score(near - bound);
      }
      if (!Sharded && stripe > 0) __syncthreads();
#pragma unroll
      for (int i = 16; i; i >>= 1) low = fmaxf(low, __shfl_xor_sync(~0u, low, i));
      if (!lane) lift[warp] = ordered(low);
      __syncthreads();
      if (!t) {
        int m = lift[0];
#pragma unroll
        for (int i = 1; i < kChainWarps; ++i) m = max(m, lift[i]);
        int cur = static_cast<volatile int*>(a.floor)[s];
        if (m > cur) cur = max(m, atomicMax(a.floor + s, m));
        bar = unordered(cur);
      }
      __syncthreads();
      // Exact products, only if any row in this block can beat the floor.
      if (__syncthreads_or(high >= bar)) {
        bool again = true;
        while (again) {
          const float limit = bar;
          const Best top = warp_best({high >= limit ? high : kLow, lane});
          if (top.value > kLow) {
            const int rl = (top.id & 3) * 8 + (top.id >> 2);
            const int at = base + rl;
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
          for (int i = 0; i < kChainWarps; ++i) m = fmaxf(m, part[i].value);
          again = __syncthreads_or(high > kLow && high >= m);
          if (!t) {
            int floor_now = static_cast<volatile int*>(a.floor)[s];
            if (m > limit && ordered(m) > floor_now) floor_now = max(floor_now, atomicMax(a.floor + s, ordered(m)));
            bar = fmaxf(m, unordered(floor_now));
          }
          if (again) __syncthreads();
        }
      }
    }
    if (!lane) part[warp] = best;
    __syncthreads();
    if (!t) {
      best = part[0];
#pragma unroll
      for (int i = 1; i < kChainWarps; ++i) best = better(best, part[i]);
      if (s == 0) {
        for (auto since = now(); *static_cast<volatile int*>(a.arrived) == 0;) look(since, "Markov init", 0);
        __threadfence();
      }
      if (best.value > kLow) {
        atomicMax(winner + s, as_key(best));
        __threadfence();
      }
      turn = atomicAdd(a.arrived, 1);
    }
    __syncthreads();
    if (turn == (s + 1) * blocks) {
      best = of_key(__ldcg(winner + s));
      float sure = a.trust && t < kRank ? e[t] * a.trust_embed[t] : 0.f;
#pragma unroll
      for (int i = 16; i; i >>= 1) sure += __shfl_xor_sync(~0u, sure, i);
      if (!lane) lift[warp] = __float_as_int(sure);
      __syncthreads();
      if (!t) {
#pragma unroll
        for (int i = 1; i < kChainWarps; ++i) sure += __int_as_float(lift[i]);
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
          if (s == dk::kDraftRows - 1) {
            const float* const sum = a.trust + dk::kDraftRows;
            bool bad = false;
            for (int i = 0; i < dk::kDraftRows; ++i) {
              bad |= !isfinite(sum[i]);
              if (i >= live_rows) {
                a.tokens[i] = honeypot::draft::mark_cut_draft(a.tokens[i], bad, a.dead);
              }
            }
          }
        } else {
          a.tokens[s] = id;
        }
        token = min(id, a.vocab - 1);  // no number at all in the logits: the engine's reserved id
        if (s == dk::kDraftRows - 1) {
          *a.arrived = 0;
          for (int i = 0; i < dk::kDraftRows; ++i) a.floor[i] = INT_MIN;
        }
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

__device__ __forceinline__ int dot_q4_u4_smem(uint4 u, const int* e_word, int q, int s) {
  const int* const b = e_word + 16 * q;
  s = dot4(u.x & 0x0f0f0f0fu, b[0], s);
  s = dot4((u.x >> 4) & 0x0f0f0f0fu, b[1], s);
  s = dot4(u.y & 0x0f0f0f0fu, b[2], s);
  s = dot4((u.y >> 4) & 0x0f0f0f0fu, b[3], s);
  s = dot4(u.z & 0x0f0f0f0fu, b[4], s);
  s = dot4((u.z >> 4) & 0x0f0f0f0fu, b[5], s);
  s = dot4(u.w & 0x0f0f0f0fu, b[6], s);
  return dot4((u.w >> 4) & 0x0f0f0f0fu, b[7], s);
}

__global__ void __launch_bounds__(kChainThreads, 1)
    tokens_many_kernel(const __grid_constant__ dk::TokensManyArgs a) {
  __shared__ float e[4][kRank];
  __shared__ union { signed char byte[kRank]; int word[kRank / 4]; } e8[4];
  __shared__ Best part[kChainWarps];
  __shared__ Best chat_best[4];
  __shared__ float4 prev_s[4];
  __shared__ int sum_e8_s[4];
  __shared__ float tok_err_s[4];
  __shared__ int token[4], turn, lift[kChainWarps];
  __shared__ float bar;
  __shared__ uint32_t begin;
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31, blocks = gridDim.x;
  const int q = lane & 3, g = lane >> 2;
  const int v_local = q * 8 + g;
  const int warp_rows = warp < 4 ? 26 : 25;
  const int warp_off = blockIdx.x * kBlockRows + (warp < 4 ? warp * 26 : 104 + (warp - 4) * 25);
  const int v = warp_off + v_local;
  const bool live = v_local < warp_rows;
  const uint4* const code_u4 = a.code;
  unsigned long long* const winner = reinterpret_cast<unsigned long long*>(a.best);
  volatile int* const next_tok = reinterpret_cast<volatile int*>(winner + 20);
  int* const arrived = a.control[0] + 11;
  volatile int* const flag = a.control[0] + 12;

  if (!t) {
    begin = uint32_t(flag[0]);
    for (int c = 0; c < a.chats; ++c) {
      const int64_t first = *reinterpret_cast<const int64_t*>(a.control[c]);
      token[c] = int(first < 0 ? 0 : first >= a.vocab ? a.vocab - 1 : first);
    }
  }
  if (blockIdx.x == 0) {
    if (t < a.chats * dk::kDraftRows) winner[t] = 0ull;
    __threadfence();
    __syncthreads();
    if (!t) atomicAdd(arrived, 1);
  }
  __syncthreads();

  float4 row_reg{};
  if (live) row_reg = __ldg(a.row + v);

#pragma unroll 1
  for (int s = 0; s < dk::kDraftRows; ++s) {
    for (int c = 0; c < a.chats; ++c) {
      const int tc = token[c];
      const float4 p = a.token[tc];
      if (!t) {
        prev_s[c] = p;
        sum_e8_s[c] = 8 * __float2int_rn(p.w);
        tok_err_s[c] = a.token_error[tc];
      }
      if (t < kRank) {
        const float value = __half2float(a.embed[int64_t(tc) * kRank + t]);
        e[c][t] = value;
        e8[c].byte[t] = static_cast<signed char>(__float2int_rn(value * p.y));
      }
    }
    __syncthreads();

    // Read the 4.14 MB Q4 table ONCE per step across all active chats.
    int my_sum0 = 0, my_sum1 = 0, my_sum2 = 0, my_sum3 = 0;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int rl = it * 8 + g;
      uint4 u0 = make_uint4(0u, 0u, 0u, 0u), u1 = make_uint4(0u, 0u, 0u, 0u);
      if (rl < warp_rows) {
        const uint4* const rp = code_u4 + size_t(warp_off + rl) * 8;
        u0 = __ldg(rp + 2 * q);
        u1 = __ldg(rp + 2 * q + 1);
      }
      auto eval_chat = [&](int c, int& dst) {
        int sm = 0;
        if (rl < warp_rows) {
          sm = dot_q4_u4_smem(u0, e8[c].word, q, 0);
          sm = dot_q4_u4_smem(u1, e8[c].word + 8, q, sm);
        }
        sm += __shfl_xor_sync(~0u, sm, 1);
        sm += __shfl_xor_sync(~0u, sm, 2);
        if (q == it) dst = sm;
      };
      eval_chat(0, my_sum0);
      eval_chat(1, my_sum1);
      if (a.chats > 2) eval_chat(2, my_sum2);
      if (a.chats > 3) eval_chat(3, my_sum3);
    }

    // Per-chat floor update, exact BF16 candidate scoring, and card-level winner atomicMax.
#pragma unroll 1
    for (int c = 0; c < a.chats; ++c) {
      const float given = *reinterpret_cast<const float*>(a.control[c] + 4);
      const bool noisy = given > 0.f;
      const float temperature = noisy ? given : 1.f;
      const int64_t key = *reinterpret_cast<const int64_t*>(a.control[c] + 2);
      const uint32_t step_seed = noisy ? row_seed(key, a.positions[c][s]) : 0u;
      const float logit = live ? __half2float(a.logits[(c * dk::kDraftRows + s) * a.count + v]) : kLow;
      const float noise = noisy && live ? keyed_noise(step_seed, uint32_t(a.start + v)) : 0.f;
      const auto score = [&](float l) { return l / temperature + noise; };
      const int my_sum = c == 0 ? my_sum0 : c == 1 ? my_sum1 : c == 2 ? my_sum2 : my_sum3;
      const float4 pc = prev_s[c];
      const int se8 = sum_e8_s[c];
      const float terr = tok_err_s[c];
      float high = kLow, low = kLow;
      if (live) {
        const float near = logit + row_reg.x * pc.x * float(my_sum - se8);
        const float bound = kSure * (row_reg.y * pc.z + row_reg.z * terr) + row_reg.z * pc.z * 3e-5f;
        high = score(near + bound), low = score(near - bound);
      }
      int* const floor_c = a.control[c] + 6;
      if (c > 0) __syncthreads();
#pragma unroll
      for (int i = 16; i; i >>= 1) low = fmaxf(low, __shfl_xor_sync(~0u, low, i));
      if (!lane) lift[warp] = ordered(low);
      __syncthreads();
      if (!t) {
        int m = lift[0];
#pragma unroll
        for (int i = 1; i < kChainWarps; ++i) m = max(m, lift[i]);
        int cur = static_cast<volatile int*>(floor_c)[s];
        if (m > cur) cur = max(m, atomicMax(floor_c + s, m));
        bar = unordered(cur);
      }
      __syncthreads();
      Best best{kLow, 0x7fffffff};
      if (__syncthreads_or(high >= bar)) {
        bool again = true;
        while (again) {
          const float limit = bar;
          const Best top = warp_best({high >= limit ? high : kLow, lane});
          if (top.value > kLow) {
            const int rl = (top.id & 3) * 8 + (top.id >> 2);
            const int at = warp_off + rl;
            const uint4 w = *reinterpret_cast<const uint4*>(a.weight + size_t(at) * kRank + lane * 8);
            const uint32_t h[4] = {w.x, w.y, w.z, w.w};
            float sum = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              sum = fmaf(bf16(h[j] & 0xffffu), e[c][lane * 8 + 2 * j], sum);
              sum = fmaf(bf16(h[j] >> 16), e[c][lane * 8 + 2 * j + 1], sum);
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
          for (int i = 0; i < kChainWarps; ++i) m = fmaxf(m, part[i].value);
          again = __syncthreads_or(high > kLow && high >= m);
          if (!t) {
            int floor_now = static_cast<volatile int*>(floor_c)[s];
            if (m > limit && ordered(m) > floor_now) floor_now = max(floor_now, atomicMax(floor_c + s, ordered(m)));
            bar = fmaxf(m, unordered(floor_now));
          }
          if (again) __syncthreads();
        }
      }
      if (!lane) part[warp] = best;
      __syncthreads();
      if (!t) {
        best = part[0];
#pragma unroll
        for (int i = 1; i < kChainWarps; ++i) best = better(best, part[i]);
        if (s == 0 && c == 0) {
          for (auto since = now(); *static_cast<volatile int*>(arrived) == 0;) look(since, "Markov many init", 0);
          __threadfence();
        }
        if (best.value > kLow) atomicMax(winner + c * dk::kDraftRows + s, as_key(best));
      }
    }

    __syncthreads();
    if (!t) {
      __threadfence();
      turn = atomicAdd(arrived, 1);
    }
    __syncthreads();
    if (turn == (s + 1) * blocks) {
      // Single last block computes confidence for every chat, then runs ONE 4-card exchange for all chats.
      for (int c = 0; c < a.chats; ++c) {
        float sure = t < kRank ? e[c][t] * a.trust_embed[t] : 0.f;
#pragma unroll
        for (int i = 16; i; i >>= 1) sure += __shfl_xor_sync(~0u, sure, i);
        if (!lane) lift[warp] = __float_as_int(sure);
        __syncthreads();
        if (!t) {
#pragma unroll
          for (int i = 1; i < kChainWarps; ++i) sure += __int_as_float(lift[i]);
          float* const sum = a.trust[c] + dk::kDraftRows;
          sum[s] = sure + a.trust[c][s];
          Best best = of_key(__ldcg(winner + c * dk::kDraftRows + s));
          if (s == dk::kDraftRows - 1) {
            const float cost = *reinterpret_cast<const float*>(a.control[c] + 5);
            best.id = (best.id & kIdMask) | (worth(sum, cost) << kIdBits);
          }
          chat_best[c] = best;
        }
        __syncthreads();
      }
      exchange(a.box, a.rank, chat_best, a.chats);
      __syncthreads();
      if (!t) {
        for (int c = 0; c < a.chats; ++c) {
          int id = chat_best[c].id;
          const int live_rows = s == dk::kDraftRows - 1 ? id >> kIdBits : dk::kDraftRows;
          id &= kIdMask;
          a.tokens[c][s] = id == a.dead ? 0 : id;
          if (s == dk::kDraftRows - 1) {
            const float* const sum = a.trust[c] + dk::kDraftRows;
            bool bad = false;
            for (int i = 0; i < dk::kDraftRows; ++i) {
              bad |= !isfinite(sum[i]);
              if (i >= live_rows) {
                a.tokens[c][i] = honeypot::draft::mark_cut_draft(a.tokens[c][i], bad, a.dead);
              }
            }
          }
          token[c] = min(id, a.vocab - 1);
          next_tok[c] = token[c];
          if (s == dk::kDraftRows - 1) {
            int* const floor_c = a.control[c] + 6;
            for (int i = 0; i < dk::kDraftRows; ++i) floor_c[i] = INT_MIN;
            if (a.report[c]) honeypot::draft::write_chat_note(a.report[c], a.confidence, a.tokens[c], a.trust[c], a.vocab);
          }
        }
        if (s == dk::kDraftRows - 1) *arrived = 0;
        __threadfence();
        flag[0] = int(begin + s + 1);
      }
    } else if (s + 1 < dk::kDraftRows && !t) {
      for (auto since = now(); uint32_t(flag[0]) != begin + s + 1;) look(since, "Markov many step", flag[0]);
      __threadfence();
      for (int c = 0; c < a.chats; ++c) token[c] = next_tok[c];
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
// Fused spark_flat + spark_head: optional 4-stream collapse in registers, control/positions/trust setup, and final RMS + optional confidence.
__global__ void __launch_bounds__(kThreads, 2)
    flat_head_kernel(const __grid_constant__ draft_spark_flat_head_t a) {
  constexpr int kEach = dk::kHidden / kThreads;
  __shared__ float part[kWarps];
  const int t = threadIdx.x, lane = t & 31, row = blockIdx.x;
  if (row == 0) {
    const int* const m = static_cast<const int*>(a.meta);
    const int* const dice = static_cast<const int*>(a.dice);
    const int* const anchor = static_cast<const int*>(a.anchor);
    if (t < 10 && (!a.projection || t >= a.rows)) static_cast<float*>(a.trust)[t] = 0.f;
    if (t < 16)
      static_cast<int*>(a.control)[t] = !t && anchor ? *anchor
                                        : t >= 2 && t <= 5 ? dice[t - 2]
                                        : t >= 6 && t <= 10 ? INT_MIN
                                                            : 0;
    if (t < a.rows)
      static_cast<uint64_t*>(a.positions)[t] = uint64_t(m[1] + m[7] - a.rows + t + (anchor ? 1 : 0));
  }
  const float* const wide = a.wide ? static_cast<const float*>(a.wide) + row * 4 * dk::kHidden : nullptr;
  const float* const pre = a.pre ? static_cast<const float*>(a.pre) + row * 4 : nullptr;
  const float* const x = a.input ? static_cast<const float*>(a.input) + row * dk::kHidden : nullptr;
  const float* const w = static_cast<const float*>(a.norm);
  const float* const trust_w = static_cast<const float*>(a.projection);
  half* const y = static_cast<half*>(a.woven ? a.woven : a.output);
  const bool woven = bool(a.woven);
  float v[kEach], sum = 0.f;
  if (wide) {
    const float p0 = pre[0], p1 = pre[1], p2 = pre[2], p3 = pre[3];
#pragma unroll
    for (int i = 0; i < kEach; ++i) {
      const int k = i * kThreads + t;
      const float c = honeypot::flash::round_b(
          __ldg(wide + k) * p0 + __ldg(wide + k + dk::kHidden) * p1 +
          __ldg(wide + k + 2 * dk::kHidden) * p2 + __ldg(wide + k + 3 * dk::kHidden) * p3);
      v[i] = c;
      sum = fmaf(c, c, sum);
    }
  } else {
#pragma unroll
    for (int i = 0; i < kEach; ++i) v[i] = __ldg(x + i * kThreads + t), sum = fmaf(v[i], v[i], sum);
  }
#pragma unroll
  for (int i = 16; i; i >>= 1) sum += __shfl_xor_sync(~0u, sum, i);
  if (!lane) part[t >> 5] = sum;
  __syncthreads();
  sum = part[0];
#pragma unroll
  for (int i = 1; i < kWarps; ++i) sum += part[i];
  const float r = rsqrtf(sum / dk::kHidden + 1e-20f);
  if (trust_w) {
    float sure = 0.f;
    float* const to = static_cast<float*>(a.trust) + row;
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
    const int input = i * kThreads + t;
    y[woven ? honeypot::few::woven(row, input) : row * dk::kHidden + input] = __float2half_rn(v[i] * r * __ldg(w + input));
  }
}

__global__ void __launch_bounds__(kThreads, 2)
    flat_head_multi_kernel(const __grid_constant__ draft_spark_flat_head_multi_t a) {
  constexpr int kEach = dk::kHidden / kThreads;
  __shared__ float part[kWarps];
  const int t = threadIdx.x, lane = t & 31, row = blockIdx.x;
  if (row < a.chats) {
    const int rc = row == 0 ? a.rows0 : row == 1 ? a.rows1 : row == 2 ? a.rows2 : a.rows3;
    const int* const m = static_cast<const int*>(row == 0 ? a.meta0 : row == 1 ? a.meta1 : row == 2 ? a.meta2 : a.meta3);
    const int* const dice = static_cast<const int*>(row == 0 ? a.dice0 : row == 1 ? a.dice1 : row == 2 ? a.dice2 : a.dice3);
    auto* const trust = static_cast<float*>(row == 0 ? a.trust0 : row == 1 ? a.trust1 : row == 2 ? a.trust2 : a.trust3);
    auto* const control = static_cast<int*>(row == 0 ? a.control0 : row == 1 ? a.control1 : row == 2 ? a.control2 : a.control3);
    auto* const pos = static_cast<uint64_t*>(row == 0 ? a.positions0 : row == 1 ? a.positions1 : row == 2 ? a.positions2 : a.positions3);
    if (t < 10) trust[t] = 0.f;
    if (t < 16) control[t] = t >= 2 && t <= 5 ? dice[t - 2] : t >= 6 && t <= 10 ? INT_MIN : 0;
    if (t < rc) pos[t] = uint64_t(m[1] + m[7] - rc + t);
  }
  const float* const wide = static_cast<const float*>(a.wide) + row * 4 * dk::kHidden;
  const float* const pre = static_cast<const float*>(a.pre) + row * 4;
  const float* const w = static_cast<const float*>(a.norm);
  half* const y = static_cast<half*>(a.woven);
  const float p0 = pre[0], p1 = pre[1], p2 = pre[2], p3 = pre[3];
  float v[kEach], sum = 0.f;
#pragma unroll
  for (int i = 0; i < kEach; ++i) {
    const int k = i * kThreads + t;
    const float c = honeypot::flash::round_b(
        __ldg(wide + k) * p0 + __ldg(wide + k + dk::kHidden) * p1 +
        __ldg(wide + k + 2 * dk::kHidden) * p2 + __ldg(wide + k + 3 * dk::kHidden) * p3);
    v[i] = c;
    sum = fmaf(c, c, sum);
  }
#pragma unroll
  for (int i = 16; i; i >>= 1) sum += __shfl_xor_sync(~0u, sum, i);
  if (!lane) part[t >> 5] = sum;
  __syncthreads();
  sum = part[0];
#pragma unroll
  for (int i = 1; i < kWarps; ++i) sum += part[i];
  const float r = rsqrtf(sum / dk::kHidden + 1e-20f);
#pragma unroll
  for (int i = 0; i < kEach; ++i) {
    const int input = i * kThreads + t;
    y[honeypot::few::woven(row, input)] = __float2half_rn(v[i] * r * __ldg(w + input));
  }
}

__global__ void __launch_bounds__(kThreads, 2)
    chain_head_multi_kernel(const __grid_constant__ draft_spark_chain_head_multi_t a) {
  constexpr int kEach = dk::kHidden / kThreads;
  constexpr int kBandHalves = 640 * 8 * 8;
  __shared__ float part[kWarps];
  const int t = threadIdx.x, lane = t & 31, row = blockIdx.x;
  const int c = row / 5, local = row - c * 5;
  auto* const trust = static_cast<float*>(c == 0 ? a.trust0 : c == 1 ? a.trust1 : c == 2 ? a.trust2 : a.trust3);
  if (local == 0) {
    const int* const m = static_cast<const int*>(c == 0 ? a.meta0 : c == 1 ? a.meta1 : c == 2 ? a.meta2 : a.meta3);
    const int* const dice = static_cast<const int*>(c == 0 ? a.dice0 : c == 1 ? a.dice1 : c == 2 ? a.dice2 : a.dice3);
    const int* const anchor = static_cast<const int*>(c == 0 ? a.anchor0 : c == 1 ? a.anchor1 : c == 2 ? a.anchor2 : a.anchor3);
    auto* const control = static_cast<int*>(c == 0 ? a.control0 : c == 1 ? a.control1 : c == 2 ? a.control2 : a.control3);
    auto* const pos = static_cast<uint64_t*>(c == 0 ? a.positions0 : c == 1 ? a.positions1 : c == 2 ? a.positions2 : a.positions3);
    if (t >= 5 && t < 10) trust[t] = 0.f;
    if (t < 16)
      control[t] = !t ? *anchor : t >= 2 && t <= 5 ? dice[t - 2] : t >= 6 && t <= 10 ? INT_MIN : 0;
    if (t < 5) pos[t] = uint64_t(m[1] + m[7] - 5 + t + 1);
  }
  const float* const x = static_cast<const float*>(a.input) + row * dk::kHidden;
  const float* const w = static_cast<const float*>(a.norm);
  const float* const trust_w = static_cast<const float*>(a.projection);
  half* const y = static_cast<half*>(a.woven) + (row >> 3) * kBandHalves;
  const int in_band = row & 7;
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
  {
    float sure = 0.f;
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
      trust[local] = sure;
    }
  }
#pragma unroll
  for (int i = 0; i < kEach; ++i) {
    const int input = i * kThreads + t;
    y[honeypot::few::woven(in_band, input)] = __float2half_rn(v[i] * r * __ldg(w + input));
  }
}
}  // namespace

static honeypot::Kernels ready_plain(tokens_kernel<false>, tokens_kernel<true>, tokens_many_kernel, head_input_kernel, flat_head_kernel, flat_head_multi_kernel, chain_head_multi_kernel);

int32_t draft_spark_flat_head(const draft_spark_flat_head_t* d, void* queue) {
  if (bool(d->wide) != bool(d->pre)) return honeypot::refuse(__func__, "supply both wide and pre together");
  if (bool(d->wide) == bool(d->input)) return honeypot::refuse(__func__, "supply either wide+pre or input");
  if (bool(d->woven) == bool(d->output) || (d->woven && d->rows > honeypot::few::Lines))
    return honeypot::refuse(__func__, "either rows one after the other or eight woven");
  return honeypot::launch(__func__, flat_head_kernel, d->rows, kThreads, *d, queue);
}

int32_t draft_spark_chain_head_multi(const draft_spark_chain_head_multi_t* d, void* queue) {
  if (d->chats < 2 || d->chats > 4) return honeypot::refuse(__func__, "chats must lie in 2..=4");
  const void* ms[4] = {d->meta0, d->meta1, d->meta2, d->meta3};
  const void* ds[4] = {d->dice0, d->dice1, d->dice2, d->dice3};
  const void* as[4] = {d->anchor0, d->anchor1, d->anchor2, d->anchor3};
  void* ps[4] = {d->positions0, d->positions1, d->positions2, d->positions3};
  void* ts[4] = {d->trust0, d->trust1, d->trust2, d->trust3};
  void* cs[4] = {d->control0, d->control1, d->control2, d->control3};
  for (int c = 0; c < 4; ++c) {
    if (c < d->chats) {
      if (!ms[c] || !ds[c] || !as[c] || !ps[c] || !ts[c] || !cs[c])
        return honeypot::refuse(__func__, "missing active chat operand");
    } else if (ms[c] || ds[c] || as[c] || ps[c] || ts[c] || cs[c]) {
      return honeypot::refuse(__func__, "extra inactive chat operand");
    }
  }
  return honeypot::launch(__func__, chain_head_multi_kernel, d->chats * 5, kThreads, *d, queue);
}

int32_t draft_spark_flat_head_multi(const draft_spark_flat_head_multi_t* d, void* queue) {
  if (d->chats < 2 || d->chats > 4 || d->rows < d->chats || d->rows > honeypot::few::Lines)
    return honeypot::refuse(__func__, "invalid multi-chat row or chat count");
  const int rs[4] = {d->rows0, d->rows1, d->rows2, d->rows3};
  const void* ms[4] = {d->meta0, d->meta1, d->meta2, d->meta3};
  const void* ds[4] = {d->dice0, d->dice1, d->dice2, d->dice3};
  void* ps[4] = {d->positions0, d->positions1, d->positions2, d->positions3};
  void* ts[4] = {d->trust0, d->trust1, d->trust2, d->trust3};
  void* cs[4] = {d->control0, d->control1, d->control2, d->control3};
  int sum = 0;
  for (int c = 0; c < 4; ++c) {
    if (c < d->chats) {
      if (rs[c] < 1 || rs[c] > 6 || !ms[c] || !ds[c] || !ps[c] || !ts[c] || !cs[c])
        return honeypot::refuse(__func__, "missing active chat operand");
      sum += rs[c];
    } else if (rs[c] != 0 || ms[c] || ds[c] || ps[c] || ts[c] || cs[c]) {
      return honeypot::refuse(__func__, "extra inactive chat operand");
    }
  }
  if (sum != d->rows) return honeypot::refuse(__func__, "chat rows do not sum to total rows");
  return honeypot::launch(__func__, flat_head_multi_kernel, d->rows, kThreads, *d, queue);
}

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
  return honeypot::launch_together(name, tokens_kernel<Sharded>, kChainBlocks, kChainThreads, a, queue);
}

int32_t draft_spark_chain(const draft_spark_chain_t* d, void* queue) {
  return chain<false>(__func__, *d, queue);
}

int32_t draft_spark_chain_four(const draft_spark_chain_four_t* d, void* queue) {
  return chain<true>(__func__, *d, queue);
}

int32_t draft_spark_chain_four_many(const draft_spark_chain_four_many_t* d, void* queue) {
  if (d->chats < 2 || d->chats > 4) return honeypot::refuse(__func__, "chats must lie in 2..=4");
  dk::TokensManyArgs a{};
  a.chats = d->chats;
  a.rank = d->rank;
  a.vocab = 129280;
  a.count = 32320;
  a.start = a.rank * a.count;
  a.dead = d->dead;
  a.box[0] = static_cast<dk::PickBox*>(d->box0);
  a.box[1] = static_cast<dk::PickBox*>(d->box1);
  a.box[2] = static_cast<dk::PickBox*>(d->box2);
  a.box[3] = static_cast<dk::PickBox*>(d->box3);
  a.logits = static_cast<const half*>(d->logits);
  a.code = static_cast<const uint4*>(d->code);
  a.row = static_cast<const float4*>(d->bounds);
  a.weight = static_cast<const uint16_t*>(d->markov);
  a.embed = static_cast<const half*>(d->embed);
  a.token = static_cast<const float4*>(d->token);
  a.token_error = static_cast<const float*>(d->error);
  a.control[0] = static_cast<int*>(d->control0);
  a.control[1] = static_cast<int*>(d->control1);
  a.control[2] = static_cast<int*>(d->control2);
  a.control[3] = static_cast<int*>(d->control3);
  a.positions[0] = static_cast<const int64_t*>(d->positions0);
  a.positions[1] = static_cast<const int64_t*>(d->positions1);
  a.positions[2] = static_cast<const int64_t*>(d->positions2);
  a.positions[3] = static_cast<const int64_t*>(d->positions3);
  a.best = static_cast<int2*>(d->best);
  a.tokens[0] = static_cast<int64_t*>(d->tokens0);
  a.tokens[1] = static_cast<int64_t*>(d->tokens1);
  a.tokens[2] = static_cast<int64_t*>(d->tokens2);
  a.tokens[3] = static_cast<int64_t*>(d->tokens3);
  a.trust[0] = static_cast<float*>(d->trust0);
  a.trust[1] = static_cast<float*>(d->trust1);
  a.trust[2] = static_cast<float*>(d->trust2);
  a.trust[3] = static_cast<float*>(d->trust3);
  a.trust_embed = static_cast<const float*>(d->trust_embed);
  a.report[0] = static_cast<int*>(d->report0);
  a.report[1] = static_cast<int*>(d->report1);
  a.report[2] = static_cast<int*>(d->report2);
  a.report[3] = static_cast<int*>(d->report3);
  a.confidence = static_cast<float*>(d->confidence);
  const bool any_report = a.report[0] || a.report[1] || a.report[2] || a.report[3];
  for (int c = 0; c < 4; ++c) {
    if (c < d->chats) {
      if (!a.control[c] || !a.positions[c] || !a.tokens[c] || !a.trust[c])
        return honeypot::refuse(__func__, "missing active chat operand");
      if (any_report && !a.report[c]) return honeypot::refuse(__func__, "supply report for every active chat or none");
    } else if (a.control[c] || a.positions[c] || a.tokens[c] || a.trust[c] || a.report[c]) {
      return honeypot::refuse(__func__, "extra inactive chat operand");
    }
  }
  return honeypot::launch_together(__func__, tokens_many_kernel, kChainBlocks, kChainThreads, a, queue);
}
