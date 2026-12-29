// SPDX-License-Identifier: Apache-2.0
#include "../include/attention_doors.h"
#include "../multiply/half_tiles.cuh"

namespace {
// Groups interleave within each row of both operands. One ordered
// accumulator keeps all tile hints equivalent, even for ragged edges.
struct Product : attention_latent_cut_t {
  int width;
  __device__ uint4 left(int r, int k) const {
    const auto* x = static_cast<const half*>(input);
    return k < inner ? honeypot::dense::eight(x + (r * groups + blockIdx.z) * inner + k) : uint4{};
  }
  __device__ uint4 right(int c, int k) const {
    if (k >= inner) return {};
    const auto* w = static_cast<const unsigned short*>(matrix) + blockIdx.z * columns + c;
    uint4 v;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      reinterpret_cast<unsigned short*>(&v)[i] = w[(k + i) * groups * columns];
    return v;
  }
  __device__ void store(int r, int c, float a, float b) const {
    auto* out = static_cast<half*>(output) + (r * groups + blockIdx.z) * columns + c;
    *reinterpret_cast<half2*>(out) = __floats2half2_rn(a, b);
  }
};
constexpr auto product = honeypot::dense::many<Product, 1>;
honeypot::Kernels brought(product);
}  // namespace

int32_t attention_latent_cut(const attention_latent_cut_t* d, void* queue) {
  if (d->inner % 8 || d->columns % 8 || d->tile < 0 || d->tile > 3)
    return honeypot::refuse(__func__, "expected aligned panels and tile 0..3");
  const dim3 grid((d->columns + 127) / 128, (d->rows + 127) / 128, d->groups);
  return honeypot::launch(__func__, product, grid, 256, Product{*d, (d->inner + 31) & ~31}, queue);
}
