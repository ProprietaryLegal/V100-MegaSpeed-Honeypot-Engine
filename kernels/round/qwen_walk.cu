// SPDX-License-Identifier: Apache-2.0
// The credited state and attention files own their arithmetic. In this
// translation unit only their device functions are needed.
#include "fresh.cuh"
#define HONEYPOT_QWEN_WALK
#include "../state/delta.cu"
#include "../attention/indexed.cu"
#undef HONEYPOT_QWEN_WALK
#include "qwen_experts.cuh"
#include "qwen_head.cuh"
#include "qwen_lexical.cuh"
#include "half_rows.cuh"
#include "mixer.cuh"
#include "../include/round_doors.h"

namespace honeypot::qwen {
namespace {
__device__ __forceinline__ void expand(const state_expand_t& a, int block) {
  const int row = block / 8, i = block % 8 * 256 + threadIdx.x;
  const int word = ints(a.words)[row];
  const float v = word < 0 ? 0.f : float(h(a.table)[2048 * word + i]);
#pragma unroll
  for (int s = 0; s < 4; ++s) f(a.wide)[8192 * row + 2048 * s + i] = v;
}

// Each warp makes four adjacent columns with the same 32 lane sums as
// state_lexical. The unpacked features stay in FP32 through the product.
__device__ __forceinline__ void project_words(state_lexical_t a, int warp) {
  float* scratch = f(a.scratch);
  for (int c = 4 * warp; c < 10240; c += 4 * 8 * Blocks) {
    const half* matrix = c < 8192 ? h(a.key) + 2048 * c : h(a.value) + 2048 * (c - 8192);
    float sums[8][4]{};
#pragma unroll 4
    for (int k = lane(); k < 2048; k += 32) {
      float weights[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) weights[j] = float(matrix[2048 * j + k]);
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const float x = scratch[(r < a.rows ? r : 0) * lexicon::stride + k];
#pragma unroll
        for (int j = 0; j < 4; ++j) sums[r][j] = fmaf(x, weights[j], sums[r][j]);
      }
    }
    float values[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) values[i] = sums[i / 4][i % 4];
    fold<16>(values);
    const int row = lane() / 4;
    if (row < a.rows) scratch[row * lexicon::stride + 2048 + c + lane() % 4] = values[0];
  }
}

__device__ __forceinline__ void inject(const state_inject_t& a, int block) {
  const int r = block / 8, i = block % 8 * 256 + threadIdx.x;
  const float x = float(h(a.result)[r * 2048 + i]);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int stream = 4 * r + j;
    f(a.wide)[stream * 2048 + i] += f(a.gains)[stream] * x;
  }
}

__device__ __forceinline__ void head(head_greedy_half_t a, int block, float* room) {
  static_assert(8 * 2048 * sizeof(half) <= sizeof(walk::Hall::room));
  auto* cached = reinterpret_cast<uint4*>(room);
  for (int r = 0; r < a.rows; ++r) {
    const int i = 256 * r + threadIdx.x;
    cached[i] = static_cast<const uint4*>(a.input)[i];
  }
  __syncthreads();
  a.input = cached;
  const int warp = block * 8 + threadIdx.x / 32;
  if (a.rows == 1) {
    for (int col = 4 * warp; col < a.columns; col += Blocks * 32) scores<1, 4, true>(a, col);
  } else if (a.rows == 2) {
    for (int col = 4 * warp; col < a.columns; col += Blocks * 32) scores<2, 4, true>(a, col);
  } else if (a.rows <= 4) {
    for (int col = 4 * warp; col < a.columns; col += Blocks * 32) scores<4, 4, true>(a, col);
  } else {
    for (int col = 4 * warp; col < a.columns; col += Blocks * 32) scores<8, 4, true>(a, col);
  }
}

// Twenty contiguous parts per row. The last 160 counter words are
// private to these two steps and return to zero before leaving Best.
__device__ __forceinline__ void shortlist(Here& here, head_greedy_half_t a, int b) {
  const int share = b % Shards;
  const int start = share * a.columns / Shards;
  const int end = (share + 1) * a.columns / Shards;
  a.scores = f(a.scores) + (b / Shards) * a.columns + start;
  a.first = start;
  a.columns = end - start;
  a.best = here.walk.counts + 3 * walk::Apart + b;
  choose_word(a, 0, here.room(), reinterpret_cast<int*>(here.room() + 256));
}

__device__ __forceinline__ void best(Here& here, const head_greedy_half_t& a, int row) {
  if (threadIdx.x >= 32) return;
  const int t = threadIdx.x;
  auto* part = here.walk.counts + 3 * walk::Apart + row * Shards;
  int id = t < Shards ? int(part[t]) : a.columns;
  if (t < Shards) part[t] = 0;
  const bool bad = __any_sync(~0u, id < 0);
  const float x = id >= 0 && id < a.columns ? f(a.scores)[row * a.columns + id] : -CUDART_INF_F;
  if (x != warp_max(x)) id = a.columns;
#pragma unroll
  for (int mask = 16; mask; mask >>= 1) id = min(id, __shfl_xor_sync(~0u, id, mask));
  if (!t) ints(a.best)[row] = bad ? -1 : a.first + id;
}

__device__ __forceinline__ void run(Here& here) {
  const auto& s = here.step();
  const int b = here.block(), w = threadIdx.x / 32;
  const Op op = static_cast<Op>(s.kind);
  switch (op) {
    case Op::Project: return project::step(here);
    case Op::Mix: return mix::step<false>(here);
    case Op::AddMix: return mix::step<true>(here);
    case Op::Route: return route(here);
    case Op::Winners: return choose(here);
    case Op::Collect: return collect(here);
    case Op::Gate: return gate_up<512>(here);
    case Op::Down: return down_warp<512>(here);
    case Op::Combine: return combine(here);
    case Op::SharedGate: return shared<true>(here);
    case Op::SharedAdd: return shared<false>(here);
    default: break;
  }
  here.wait();
  switch (op) {
    case Op::Prepare: delta::prepare_row<true>(s.as<state_delta_t>(), b % 8 * 8 + w, b / 8); break;
    case Op::Verify: delta::verify_columns<true, false>(s.as<state_delta_t>(), b * 8 + w); break;
    case Op::Norm: delta::norm_row(s.as<state_delta_t>(), b % 4 * 8 + w, b / 4); break;
    case Op::Expand: expand(s.as<state_expand_t>(), b); break;
    case Op::Unpack: lexicon::unpack(s.as<state_lexical_t>(), b % 8, b / 8); break;
    case Op::LexProject: project_words(s.as<state_lexical_t>(), b * 8 + w); break;
    case Op::LexGate: lexicon::gate(s.as<state_lexical_t>(), b % 4, b / 4); break;
    case Op::Convolve:
      for (int j = b; j < s.rows * 32; j += Blocks)
        lexicon::convolve(s.as<state_lexical_t>(), j % 32, j / 32);
      break;
    case Op::Inject: inject(s.as<state_inject_t>(), b); break;
    case Op::Cache: indexed::cache_row(s.as<attention_indexed_t>(), b % 3 * 8 + w, b / 3); break;
    case Op::Score: indexed::score_row(s.as<attention_indexed_t>(), b % 16 * 8 + w, 128, b / 16); break;
    case Op::Select: indexed::select_row(s.as<attention_indexed_t>(), b); break;
    case Op::Attend: {
      static_assert(sizeof(indexed::Scratch<1>) <= sizeof(walk::Hall::room));
      auto& scratch = *reinterpret_cast<indexed::Scratch<1>*>(here.room());
      indexed::attend_row(s.as<attention_indexed_t>(), b % 16, b / 16, scratch);
      break;
    }
    case Op::Head: head(s.as<head_greedy_half_t>(), b, here.room()); break;
    case Op::Shortlist: shortlist(here, s.as<head_greedy_half_t>(), b); break;
    case Op::Best: best(here, s.as<head_greedy_half_t>(), b); break;
    default: break;
  }
  here.block_tells();
}

}  // namespace
}  // namespace honeypot::qwen

#define HONEYPOT_QWEN_WALK
#include "qwen_cards.cuh"
#undef HONEYPOT_QWEN_WALK

namespace honeypot::qwen {
namespace {
// Only the list storage and the release/acquire counters are shared
// with Muse. Its matrix and attention programs are absent from this grid.
template <int Cards>
__global__ __launch_bounds__(walk::BlockThreads, 2) void kernel(walk::Walk work) {
  __shared__ walk::Hall hall;
  Here here(work, hall);
#pragma unroll 1
  for (int i = 0; i < work.count; ++i) {
    here.go_to(i);
    if (here.block() >= 0 && here.block() < here.step().blocks) {
      if constexpr (Cards == 1) run(here);
      else run_cards<Cards>(here);
    }
  }
  __syncthreads();
  uint32_t* through = work.counts + 2 * walk::Apart;
  if (!threadIdx.x && atomicAdd(through, 1u) == Blocks - 1)
    work.counts[0] = work.counts[walk::Apart] = *through = 0;
}

const Kernels brought(kernel<1>, kernel<2>, kernel<4>);
}  // namespace
}  // namespace honeypot::qwen

int32_t round_qwen(const round_qwen_t* d, void* queue) {
  using namespace honeypot;
  const walk::Walk work{static_cast<const walk::Step*>(d->list), static_cast<uint32_t*>(d->counts), d->steps};
  return launch_together("round_qwen", qwen::kernel<1>, dim3(walk::Blocks), walk::BlockThreads, work, queue);
}

int32_t round_qwen_cards(const round_qwen_cards_t* d, void* queue) {
  using namespace honeypot;
  if (d->cards != 2 && d->cards != 4) return refuse("round_qwen_cards", "expected two or four cards");
  const walk::Walk work{static_cast<const walk::Step*>(d->list), static_cast<uint32_t*>(d->counts), d->steps};
  return launch_together("round_qwen_cards", d->cards == 2 ? qwen::kernel<2> : qwen::kernel<4>,
                         dim3(walk::Blocks), walk::BlockThreads, work, queue);
}
