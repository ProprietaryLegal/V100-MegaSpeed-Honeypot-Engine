// SPDX-License-Identifier: Apache-2.0
// Index K (128 columns) and the four query gains are common to all heads.
// Each warp owns four columns on up to eight rows. Reuse inputs without
// changing which terms reach each lane or the order of the final sum.
#include "../include/attention_doors.h"
#include "../links/exchange.cuh"
#include "../state/rows.cuh"

namespace honeypot::nano_raw {
using namespace honeypot::links;
using rows::h;
constexpr int Width = 3072, Groups = 132 / 4;

struct Raw {
  Group g;
  attention_nano_read_raw_t d;
  uint4 shape;
  int count;
};

__global__ __launch_bounds__(128, 4) void product(Raw a) {
  const int lane = threadIdx.x % 32;
  const int local = blockIdx.y * 32 + (threadIdx.x / 32) * 8;
  const int row = a.g.rank * a.count + local;
  const int size = min(8, min(a.count - local, a.d.rows - row));
  if (size <= 0) return;
  const half* q = h(a.d.input) + row * Width;
  const half* w = h(a.d.matrix) + blockIdx.x * 4 * Width;
  float values[8][4]{};
#pragma unroll 2
  for (int k = lane; k < Width; k += 32) {
    float b[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) b[c] = float(w[c * Width + k]);
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      float x = float(q[(r < size ? r : 0) * Width + k]);
#pragma unroll
      for (int c = 0; c < 4; ++c) values[r][c] = fmaf(x, b[c], values[r][c]);
    }
  }
#pragma unroll
  for (int r = 0; r < 8; ++r) {
#pragma unroll
    for (int c = 0; c < 4; ++c) values[r][c] = warp_sum(values[r][c]);
    if (lane == 0 && r < size) {
      auto* out = static_cast<uint2*>(a.d.output);
      out[(row + r) * Groups + blockIdx.x] =
          make_uint2(as_bits(__floats2half2_rn(values[r][0], values[r][1])),
                     as_bits(__floats2half2_rn(values[r][2], values[r][3])));
    }
  }
}

__global__ void send_keys(Raw a) {
  const Group& g = a.g;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int j = g.rank * a.count * Groups + i;
  if (i >= a.count * Groups || j >= a.d.rows * Groups) return;
  uint2 v = static_cast<uint2*>(a.d.output)[j];
  const Epoch next = g.here()->generation + 1;
#pragma unroll
  for (int k = 1; k < 4; ++k)
    reinterpret_cast<uint2*>(g.slot((g.rank + k) & 3, g.rank, next))[i] = v;
}

__global__ void take_keys(Raw a) {
  const Group& g = a.g;
  __shared__ Epoch ready;
  if (!threadIdx.x) ready = meet(g, a.shape, blockIdx.x, gridDim.x);
  __syncthreads();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (!ready || i >= a.count * Groups) return;
#pragma unroll
  for (int k = 1; k < 4; ++k) {
    const int peer = (g.rank + k) & 3, j = peer * a.count * Groups + i;
    if (j < a.d.rows * Groups)
      static_cast<uint2*>(a.d.output)[j] = reinterpret_cast<uint2*>(g.slot(g.rank, peer, ready))[i];
  }
}

static Kernels brought(product, send_keys, take_keys);
}  // namespace honeypot::nano_raw

int32_t attention_nano_read_raw(const attention_nano_read_raw_t* d, void* queue) {
  using namespace honeypot::nano_raw;
  using honeypot::launch;
  constexpr char name[] = "attention_nano_read_raw";
  if (d->cards != 4 || d->rows < 65 || d->rows > 4096)
    return honeypot::refuse(name, "requires TP4 and 65 to 4096 rows");
  const int count = (d->rows + 3) / 4;
  if (auto why = invalid(*d, count * Groups * sizeof(uint2))) return honeypot::refuse(name, why);
  const auto g = group(*d);
  const Raw a{g, *d, described(g, {Job::Stage, d->rows, Width, 132, 4}), count};
  const int blocks = (count * Groups + 255) / 256;
  if (int rc = launch(name, product, dim3(Groups, (count + 31) / 32), 128, a, queue)) return rc;
  if (int rc = launch(name, send_keys, blocks, 256, a, queue)) return rc;
  return launch(name, take_keys, blocks, 256, a, queue);
}
