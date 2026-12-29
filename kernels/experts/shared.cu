// SPDX-License-Identifier: Apache-2.0
#include "../state/rows.cuh"
#include "../include/experts_doors.h"
#include "../multiply/half_tiles.cuh"

namespace {
using namespace honeypot::rows;
namespace dense = honeypot::dense;

// Adjacent columns compute gate and up for the same hidden unit.
// Only the product is rounded, so no second intermediate is needed.
struct Gate : experts_shared_t {
  static constexpr int width = 2048, columns = 1024;
  __device__ void side() const;
  __device__ uint4 left(int r, int k) const { return dense::eight(h(hidden) + r * width + k); }
  __device__ uint4 right(int c, int k) const {
    return dense::eight(h(c & 1 ? up : gate) + (c / 2) * width + k);
  }
  __device__ void store(int r, int c, float x, float y) const {
    h(middle)[r * 512 + c / 2] = __float2half_rn(silu(x) * y);
  }
};

// One FP32 gain fits in each pair's destination. The down projection
// can consume and replace its own copy without waiting for another block.
__device__ void write_gain(experts_shared_t a, int r) {
  const int t = threadIdx.x;
  __shared__ float gain;
  if (t < 32) {
    const float value = dot(h(a.hidden) + r * 2048, h(a.bypass), 2048);
    if (!t) gain = sigmoid(value);
  }
  __syncthreads();
#pragma unroll
  for (int i = t; i < 1024; i += blockDim.x) f(a.result)[r * 1024 + i] = gain;
}

__global__ void bypass(experts_shared_t a) { write_gain(a, blockIdx.x); }

// Eight additional blocks share the gate launch. Each owns one row.
__device__ void Gate::side() const { write_gain(*this, blockIdx.x - columns / 8); }

struct Add : experts_shared_t {
  static constexpr int width = 512, columns = 2048;
  __device__ uint4 left(int r, int k) const { return dense::eight(h(middle) + r * width + k); }
  __device__ uint4 right(int c, int k) const { return dense::eight(h(down) + c * width + k); }
  __device__ void store(int r, int c, float x, float y) const {
    const int at = r * columns + c;
    auto* p = static_cast<uint32_t*>(result) + at / 2;
    const float gain = __uint_as_float(*p);
    const float a = f(routed)[at] + gain * x;
    const float b = f(routed)[at + 1] + gain * y;
    *p = honeypot::as_bits(__floats2half2_rn(a, b));
  }
};

honeypot::Kernels brought(dense::few<Gate, 16>, dense::many<Gate, 16>, bypass, dense::few<Add, 8>, dense::many<Add, 8>);
}

int32_t experts_shared(const experts_shared_t* d, void* queue) {
  if (d->rows <= 8) {
    if (int e = honeypot::launch("experts_shared", dense::few<Gate, 16>, Gate::columns / 8 + d->rows, 128, Gate{*d}, queue)) return e;
  } else {
    if (int e = dense::run<16>("experts_shared", Gate{*d}, queue)) return e;
    if (int e = honeypot::launch("experts_shared", bypass, d->rows, 256, *d, queue)) return e;
  }
  return dense::run<8>("experts_shared", Add{*d}, queue);
}
