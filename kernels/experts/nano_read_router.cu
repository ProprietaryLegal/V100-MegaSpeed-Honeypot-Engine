// SPDX-License-Identifier: Apache-2.0
// PLI Labs. Nemo 3891324fc1 gemm/prompt_tn.cuh and prompt_tn.cu,
// specialized to the Nano prompt product with a predicated last tile.
#include <math_constants.h>
#include "nano_read_input.cuh"
#include "../multiply/nano_read_tn.cuh"
#include "../state/rows.cuh"
#include "../include/experts_doors.h"

namespace honeypot::nano_router {
using namespace honeypot::rows;

struct Gate : experts_nano_read_router_t {
  static constexpr int columns = 512;
  __device__ const half* left() const { return h(shortcut); }
  __device__ const half* right() const { return h(gate); }
  __device__ void store(int offset, float x, float y) const {
    *reinterpret_cast<float2*>(f(logits) + offset) = make_float2(x, y);
  }
};

struct Linear : experts_nano_read_linear_t {
  __device__ const half* left() const { return h(input); }
  __device__ const half* right() const { return h(matrix); }
  __device__ void store(int offset, float x, float y) const {
    *reinterpret_cast<half2*>(h(output) + offset) = __floats2half2_rn(x, y);
  }
};

template<class Job, int BM, int BN, int WM, int WN, int Pieces = 1>
__global__ __launch_bounds__(128) void product(Job d) {
  __shared__ uint4 tile[8*(BM+BN)];
  nano_tn::multiply<3072, BM, BN, WM, WN, false, Pieces>(d, tile);
}

// All input rows are present. The last multiply barrier frees both
// buffers, enough for the half tile. Exchange two 32-column
// groups on rows four through seven to keep adjacent stores in different banks.
template<int Rows>
struct Tile {
  int rows, columns;
  const half *x, *w;
  half2* pairs;
  __device__ const half* left() const { return x; }
  __device__ const half* right() const { return w; }
  __device__ void store(int row, int col, float a, float b) const {
    const int r = row & (Rows - 1), j = (col & 127) / 2;
    pairs[r * 64 + (j ^ ((r & 4) << 2))] = __floats2half2_rn(a, b);
  }
};

template<bool Paired, int Rows = 128>
__global__ __launch_bounds__(128) void aligned(Linear d) {
  static_assert(Rows == 64 || Rows == 128);
  __shared__ uint4 tile[8 * (Rows + 128)];
  Tile<Rows> p{d.rows, d.columns, d.left(), d.right(), reinterpret_cast<half2*>(tile)};
  nano_tn::multiply<3072, Rows, 128, Rows / 2, 64, true, 1, Paired>(p, tile);
  __syncthreads();
  // The last GDP tile has only three eight-half vectors per row.
  const int j = threadIdx.x & 15, col = blockIdx.y * 16 + j;
  if (col >= d.columns / 8) return;
#pragma unroll
  for (int r = threadIdx.x / 16; r < Rows; r += 8)
    static_cast<uint4*>(d.output)[(blockIdx.x * Rows + r) * (d.columns / 8) + col] =
        tile[r * 16 + (j ^ (r & 4))];
}

// One warp owns a row. A lane visits its 16 columns in ascending order.
// A tie between lanes goes to the lower id. Only the choice uses the bias.
__global__ void choose(experts_nano_read_router_t d) {
  const int r = warp();
  if (r >= d.rows) return;
  const float* logits = f(d.logits) + r * 512;
  float score[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int id = i * 32 + lane();
    score[i] = sigmoid(logits[id]) + f(d.bias)[id];
  }
  int chosen = 0;
#pragma unroll 1
  for (int j = 0; j < 10; ++j) {
    float best = -CUDART_INF_F;
    int id = 512;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      if (score[i] > best) id = i * 32 + lane();
      best = fmaxf(best, score[i]);
    }
    int winner = best == warp_max(best) ? id : 512;
#pragma unroll
    for (int mask = 16; mask; mask >>= 1)
      winner = min(winner, __shfl_xor_sync(~0u, winner, mask));
    if (lane() == j) chosen = winner;
#pragma unroll
    for (int i = 0; i < 16; ++i)
      if (winner == i * 32 + lane()) score[i] = -CUDART_INF_F;
  }
  const float s = lane() < 10 ? sigmoid(logits[chosen]) : 0.f;
  const float sum = warp_sum(s);
  if (lane() < 10) {
    ints(d.ids)[r * 10 + lane()] = chosen;
    f(d.gains)[r * 10 + lane()] = sum > 0.f ? (s / sum) * 3.16f : 0.f;
  }
}

static Kernels brought(product<Linear,64,32,32,16,16>, product<Linear,64,64,32,32,16>,
                       full_input, aligned<true>, aligned<false>, aligned<true, 64>, product<Linear,128,128,64,64>,
                       product<Gate,128,128,64,64>, product<Gate,64,32,32,16>, choose);
}  // namespace honeypot::nano_router

int32_t experts_nano_read_router(const experts_nano_read_router_t* d, void* queue) {
  using namespace honeypot::nano_router;
  constexpr char name[] = "experts_nano_read_router";
  if (d->rows < 65 || d->rows > 4096) return honeypot::refuse(name, "requires 65 to 4096 rows");
  // Extra column tiles keep more blocks busy on partial chunks.
  const bool few = d->rows <= 512;
  auto grid = few ? dim3((d->rows + 63) / 64, 16) : dim3((d->rows + 127) / 128, 4);
  auto multiply = few ? product<Gate,64,32,32,16> : product<Gate,128,128,64,64>;
  if (int rc = honeypot::launch(name, multiply, grid, 128, Gate{*d}, queue)) return rc;
  return honeypot::launch(name, choose, (d->rows + 3) / 4, 128, *d, queue);
}

int32_t experts_nano_read_down(const experts_nano_read_down_t* d, void* queue) {
  using namespace honeypot::nano_router;
  constexpr char name[] = "experts_nano_read_down";
  const Linear p{{d->rows, 768, d->input, d->matrix, d->output}};
  if (d->rows == 256)
    return honeypot::launch(name, product<Linear,64,32,32,16,16>, dim3(4, 24), 128, p, queue);
  if (d->rows == 1024)
    return honeypot::launch(name, product<Linear,64,64,32,32,16>, dim3(16, 12), 128, p, queue);
  return honeypot::refuse(name, "requires 256 or 1024 local rows");
}

int32_t experts_nano_read_linear(const experts_nano_read_linear_t* d, void* queue) {
  using namespace honeypot::nano_router;
  constexpr char name[] = "experts_nano_read_linear";
  if (d->rows < 65 || d->rows > 4096 || d->columns < 512 || d->columns > 12288 || d->columns % 8)
    return honeypot::refuse(name, "requires 65 to 4096 rows and whole groups of eight columns");
  const dim3 grid((d->rows + 127) / 128, (d->columns + 127) / 128);
  // Shapes with a measured gain on the two prompt cuts. Other products
  // keep their direct stores, including partial final row tiles.
  const int m = d->rows, n = d->columns;
  // Split the short pass's shared feed-forward and narrow attention
  // products over twice as many blocks.
  if ((m == 256 && n == 4096) || (m == 1024 && n == 512))
    return honeypot::launch(name, aligned<true, 64>, dim3(m / 64, n / 128), 128, Linear{*d}, queue);
  // Only full blocks. Step along columns first to reuse each input panel.
  if (m == 4096 && n == 1024)
    return honeypot::launch(name, full_input, dim3(grid.y, grid.x), 128, *d, queue);
  const bool paired = ((m == 4096 || m == 1024) && n == 4632) || (m == 256 && n == 12288);
  if (paired) return honeypot::launch(name, aligned<true>, grid, 128, Linear{*d}, queue);
  const bool staged = (m == 4096 && n == 512) ||
                      (m == 1024 && (n == 1024 || n == 4096 || n == 12288));
  if (staged) return honeypot::launch(name, aligned<false>, grid, 128, Linear{*d}, queue);
  return honeypot::launch(name, product<Linear,128,128,64,64>, grid, 128, Linear{*d}, queue);
}
