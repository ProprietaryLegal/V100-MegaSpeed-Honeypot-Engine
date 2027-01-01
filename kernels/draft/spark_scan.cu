// SPDX-License-Identifier: Apache-2.0
// The head of DeepSeek and of its drafter in few bits. A card's quarter of the full head is 331 MB, and a round reads it twice, for the
// target's rows and for the five guesses: 0.77 ms of 12.8 (MEASURED, V100, twelve cards, 128,000 places). In five bits it is 109 MB. The
// guesses are drawn from these scores as they are: a wrong guess costs a row, never a word. The target's words must be those of the full
// head: spark_sift takes these scores with a proven bound.
//
// The bound. x is a row, w a word, v the same word in five bits. The full score and the few-bit one differ by at most |x| |w - v|
// (Cauchy-Schwarz), and by what the additions lose: 1,280 steps of the tensor cores, each less than 2^-21 of |x| |w|, and 640 of the full
// score's chains, each less than 2^-24. `miss` is |w - v| + 7e-4 |w|, rounded up. The rounding of both scores to halves is spark_sift's.
#include "../common/door.hpp"
#include "../common/tensor.cuh"
#include "../include/draft_doors.h"
#include "few.cuh"

namespace {
using namespace honeypot;
using namespace honeypot::few;

template <class T>
__device__ __forceinline__ T* at(const void* p) {
  return static_cast<T*>(const_cast<void*>(p));
}

// The full head, input by input, becomes word by word, as spark_sift reads it.
__global__ void turn(const __grid_constant__ draft_spark_panel_t a) {
  const int input = blockIdx.y * blockDim.x + threadIdx.x, first = blockIdx.x * Panel;
  const half* from = at<half>(a.matrix) + size_t(input) * Words + first;
  half* to = at<half>(a.room) + size_t(first) * Inputs + chained(input);
#pragma unroll 1
  for (int w = 0; w < Panel; ++w) to[w * Inputs] = from[w];
}

// A lane makes its word's panel. For every group the scale and the codes with the least error, from a little over what holds the largest
// number down to a little over half of that.
__global__ void fit(const __grid_constant__ draft_spark_panel_t a) {
  constexpr int Tries = 16;
  __shared__ float group[Panel][Group];
  const int lane = threadIdx.x, word = blockIdx.x * Panel + word_of(lane);
  float* const x = group[lane];
  const half* own = at<half>(a.room) + size_t(word) * Inputs;
  Block* blocks = at<Block>(a.panel) + blockIdx.x * Pairs;
  float missed = 0.f, whole = 0.f;
#pragma unroll 1
  for (int g = 0; g < 2 * Pairs; ++g) {
    float top = 0.f;
#pragma unroll
    for (int k = 0; k < Group; ++k) x[k] = __half2float(own[chained(g * Group + k)]), top = fmaxf(top, fabsf(x[k]));
    // The byte whose half is the next one above top / 15.5.
    const int start = min(255, (__half_as_ushort(__float2half_rn(top / 15.5f)) >> 6) + 1);
    float least = INFINITY;
    int best = 1;
    const auto code = [](float v, float s) { return int(fminf(fmaxf(rintf(v / s + 15.5f), 0.f), 31.f)); };
    const auto pair = [&](const Scale& scale, float s, int k, int& q0, int& q1) {
      q0 = code(x[k], s), q1 = code(x[k + 1], s);
      return __half22float2(scale.numbers(0x50005000u | q0 << 5 | q1 << 21));
    };
#pragma unroll 1
    for (int t = 0; t < Tries; ++t) {
      const int byte = max(1, start - t);
      const Scale scale(byte);
      const float s = __half2float(__low2half(scale.by));
      float error = 0.f;
#pragma unroll 1
      for (int k = 0; k < Group; k += 2) {
        int q0, q1;
        const float2 v = pair(scale, s, k, q0, q1);
        error += (x[k] - v.x) * (x[k] - v.x) + (x[k + 1] - v.y) * (x[k + 1] - v.y);
      }
      if (error < least) least = error, best = byte;
    }
    const Scale scale(best);
    const float s = __half2float(__low2half(scale.by));
    unsigned low[4] = {}, high = 0;
#pragma unroll
    for (int k = 0; k < Group; k += 2) {
      int q0, q1;
      const float2 v = pair(scale, s, k, q0, q1);
      const int j = k / 8, p = k % 8 / 2;
      low[j] |= (q0 & 15) << 4 * p | (q1 & 15) << (16 + 4 * p);
      high |= (q0 >> 4) << (4 * j + p) | (q1 >> 4) << (16 + 4 * j + p);
      missed += (x[k] - v.x) * (x[k] - v.x) + (x[k + 1] - v.y) * (x[k + 1] - v.y);
      whole += x[k] * x[k] + x[k + 1] * x[k + 1];
    }
    Block& block = blocks[g / 2];
#pragma unroll
    for (int j = 0; j < 4; ++j) block.low[g % 2][lane][j] = low[j];
    block.high[lane][g % 2] = high;
    block.scale[lane][g % 2] = best;
  }
  // The sums of 5,120 squares are right to 2^-11, the roots to half of that.
  at<float>(a.miss)[word] = (sqrtf(missed) + 7e-4f * sqrtf(whole)) * (1.f + 1.f / 1024);
}

// The full numbers go to where they came from, in their new order, and the room is empty again.
__global__ void settle(const __grid_constant__ draft_spark_panel_t a) {
  constexpr size_t Lines = size_t(Words) * Inputs / 8;
  uint4 *from = at<uint4>(a.room), *to = at<uint4>(a.matrix);
#pragma unroll 1
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < Lines; i += size_t(gridDim.x) * blockDim.x) to[i] = from[i], from[i] = make_uint4(0, 0, 0, 0);
}

// A warp has a tile of 32 words over all inputs. All 1,010 are on the card at once, twelve or thirteen on a processor, each with two
// blocks of the panel asked for and not used: 2.7 MB on their way, more than the memory brings in the time that one takes.
struct Asked {
  uint4 low[2];
  uint2 high;
  unsigned scale;
  __device__ __forceinline__ void ask(const Block& block, int lane) {  // a round reads the panel once: its lines are the first to leave the second cache
#pragma unroll
    for (int h = 0; h < 2; ++h) low[h] = __ldcs(reinterpret_cast<const uint4*>(block.low[h][lane]));
    high = __ldcs(reinterpret_cast<const uint2*>(block.high[lane])), scale = __ldcs(reinterpret_cast<const uint16_t*>(block.scale[lane]));
  }
};
template <int J>
__device__ __forceinline__ void eight(Tile& sum, uint4 x, unsigned low, unsigned high, const Scale& scale) {
  const auto number = [&](unsigned codes) { return as_bits(scale.numbers(codes)); };
  sum.add_row_column(make_uint2(x.x, x.y), make_uint2(number(codes<J, 0>(low, high)), number(codes<J, 1>(low, high))));
  sum.add_row_column(make_uint2(x.z, x.w), make_uint2(number(codes<J, 2>(low, high)), number(codes<J, 3>(low, high))));
}
__global__ void __launch_bounds__(Panel) scan(const __grid_constant__ draft_spark_scan_t a) {
  const int lane = threadIdx.x;
  const Seat seat(lane);
  const uint4* rows = at<uint4>(a.input) + seat.line;
  const Block* blocks = at<Block>(a.panel) + blockIdx.x * Pairs;
  Asked cur;
  cur.ask(blocks[0], lane);
  Tile sum;
  sum.clear();
#pragma unroll 1
  for (int g = 0; g < Pairs; ++g) {
    // Request L1/L2 input vectors before the next HBM panel block so inputs do not wait behind HBM weights.
    const uint4* from0 = rows + (g * 8) * Lines;
    const uint4 x0 = __ldg(from0), x1 = __ldg(from0 + Lines), x2 = __ldg(from0 + 2 * Lines), x3 = __ldg(from0 + 3 * Lines);
    const uint4* from1 = from0 + 4 * Lines;
    const uint4 x4 = __ldg(from1), x5 = __ldg(from1 + Lines), x6 = __ldg(from1 + 2 * Lines), x7 = __ldg(from1 + 3 * Lines);
    Asked next;
    if (g + 1 < Pairs) next.ask(blocks[g + 1], lane);
    {
      const Scale scale(cur.scale & 255);
      const unsigned high = cur.high.x;
      const uint4 low = cur.low[0];
      eight<0>(sum, x0, low.x, high, scale), eight<1>(sum, x1, low.y, high, scale), eight<2>(sum, x2, low.z, high, scale), eight<3>(sum, x3, low.w, high, scale);
    }
    {
      const Scale scale(cur.scale >> 8 & 255);
      const unsigned high = cur.high.y;
      const uint4 low = cur.low[1];
      eight<0>(sum, x4, low.x, high, scale), eight<1>(sum, x5, low.y, high, scale), eight<2>(sum, x6, low.z, high, scale), eight<3>(sum, x7, low.w, high, scale);
    }
    cur = next;
  }
  float2 v[4] = {{sum.v0, sum.v1}, {sum.v2, sum.v3}, {sum.v4, sum.v5}, {sum.v6, sum.v7}};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int line = seat.row + 2 * (i & 1), word = blockIdx.x * Panel + seat.column + 4 * (i >> 1);
    if (word == a.barred) v[i].x = -INFINITY;
    if (word + 1 == a.barred) v[i].y = -INFINITY;
    if (line < a.rows) *reinterpret_cast<half2*>(at<half>(a.output) + line * Words + word) = __float22half2_rn(v[i]);
  }
}

template <int J, int Bands>
__device__ __forceinline__ void eight_many(Tile (&sum)[Bands], const uint4* base, unsigned low, unsigned high, const Scale& scale) {
  constexpr int BandVecs = (Inputs / 8) * Lines;
  const auto number = [&](unsigned c) { return as_bits(scale.numbers(c)); };
  const uint2 w0 = make_uint2(number(codes<J, 0>(low, high)), number(codes<J, 1>(low, high)));
  const uint2 w1 = make_uint2(number(codes<J, 2>(low, high)), number(codes<J, 3>(low, high)));
#pragma unroll
  for (int b = 0; b < Bands; ++b) {
    const uint4 x = __ldg(base + b * BandVecs);
    sum[b].add_row_column(make_uint2(x.x, x.y), w0);
    sum[b].add_row_column(make_uint2(x.z, x.w), w1);
  }
}

template <int Bands>
__global__ void __launch_bounds__(Panel) scan_many(const __grid_constant__ draft_spark_scan_many_t a) {
  const int lane = threadIdx.x;
  const Seat seat(lane);
  const uint4* const rows = at<uint4>(a.input) + seat.line;
  const Block* const blocks = at<Block>(a.panel) + blockIdx.x * Pairs;
  Asked cur;
  cur.ask(blocks[0], lane);
  Tile sum[Bands];
#pragma unroll
  for (int b = 0; b < Bands; ++b) sum[b].clear();
#pragma unroll 1
  for (int g = 0; g < Pairs; ++g) {
    Asked next;
    if (g + 1 < Pairs) next.ask(blocks[g + 1], lane);
    const uint4* const from0 = rows + (g * 8) * Lines;
    {
      const Scale scale(cur.scale & 255);
      const unsigned high = cur.high.x;
      const uint4 low = cur.low[0];
      eight_many<0>(sum, from0, low.x, high, scale);
      eight_many<1>(sum, from0 + Lines, low.y, high, scale);
      eight_many<2>(sum, from0 + 2 * Lines, low.z, high, scale);
      eight_many<3>(sum, from0 + 3 * Lines, low.w, high, scale);
    }
    const uint4* const from1 = from0 + 4 * Lines;
    {
      const Scale scale(cur.scale >> 8 & 255);
      const unsigned high = cur.high.y;
      const uint4 low = cur.low[1];
      eight_many<0>(sum, from1, low.x, high, scale);
      eight_many<1>(sum, from1 + Lines, low.y, high, scale);
      eight_many<2>(sum, from1 + 2 * Lines, low.z, high, scale);
      eight_many<3>(sum, from1 + 3 * Lines, low.w, high, scale);
    }
    cur = next;
  }
#pragma unroll
  for (int b = 0; b < Bands; ++b) {
    float2 v[4] = {{sum[b].v0, sum[b].v1}, {sum[b].v2, sum[b].v3}, {sum[b].v4, sum[b].v5}, {sum[b].v6, sum[b].v7}};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int line = b * Lines + seat.row + 2 * (i & 1), word = blockIdx.x * Panel + seat.column + 4 * (i >> 1);
      if (word == a.barred) v[i].x = -INFINITY;
      if (word + 1 == a.barred) v[i].y = -INFINITY;
      if (line < a.rows) *reinterpret_cast<half2*>(at<half>(a.output) + line * Words + word) = __float22half2_rn(v[i]);
    }
  }
}

Kernels brought(turn, fit, settle, scan, scan_many<1>, scan_many<2>, scan_many<3>);
}  // namespace

int32_t draft_spark_panel(const draft_spark_panel_t* d, void* queue) {
  if (const int32_t e = launch(__func__, turn, dim3(Tiles, Inputs / 256), 256, *d, queue)) return e;
  if (const int32_t e = launch(__func__, fit, Tiles, Panel, *d, queue)) return e;
  return launch(__func__, settle, 640, 256, *d, queue);
}
int32_t draft_spark_scan(const draft_spark_scan_t* d, void* queue) { return launch(__func__, scan, Tiles, Panel, *d, queue); }
int32_t draft_spark_scan_many(const draft_spark_scan_many_t* d, void* queue) {
  if (d->rows < 1 || d->rows > 24) return refuse(__func__, "rows must lie in 1..=24");
  auto kernel = d->rows <= 8 ? scan_many<1> : d->rows <= 16 ? scan_many<2> : scan_many<3>;
  return launch(__func__, kernel, Tiles, Panel, *d, queue);
}
