// SPDX-License-Identifier: Apache-2.0
#include "shared.cuh"
#include "../multiply/half_tiles.cuh"
#include "../round/half_rows.cuh"

namespace honeypot::drafting {
namespace {
template <class D>
struct FcT : D {
  int width, columns;
  __device__ uint4 left(int r, int k) const { return dense::eight(read<half>(this->taps) + r * width + k); }
  __device__ uint4 right(int c, int k) const { return dense::eight(read<half>(this->weight) + c * width + k); }
  __device__ void store(int r, int c, float x, float y) const {
    write<half2>(this->output)[(r * columns + c) / 2] = __floats2half2_rn(x, y);
  }
};
using Fc = FcT<draft_half_features_t>;
using FcTen = FcT<draft_half_features_ten_t>;

// Qwen4's five 2048-wide taps fit the coalesced eight-row product.
// Each strip still adds the same sixteen partial sums in order.
struct Short : Fc { const void* matrix; };

__global__ void short_features(Short a) {
  __shared__ project::Strip<false> strip;
  const int first = 8 * blockIdx.y;
  a.rows = min(8, a.rows - first);
  a.taps = read<half>(a.taps) + first * a.width;
  a.output = write<half>(a.output) + first * a.columns;
  project::multiply<false>(a, blockIdx.x, threadIdx.x / 32, threadIdx.x % 32, strip);
}

const Kernels kernels(dense::few<Fc, 16>, dense::many<Fc, 16>, short_features, dense::few<FcTen, 16>, dense::many<FcTen, 16>);
}
}

using namespace honeypot;
using namespace honeypot::drafting;

int32_t draft_half_features(const draft_half_features_t* d, void* queue) {
  if (!rows_ok(d->rows) || d->hidden % 512 || d->hidden < 2048 || d->hidden > H)
    return refuse("draft_half_features", "expected 1 to 4096 rows and whole tiles of 512 channels");
  const Fc fc{*d, 5 * d->hidden, d->hidden};
  if (d->hidden == 2048 && d->rows <= 16)
    return launch("draft_half_features", short_features, dim3(256, (d->rows + 7) / 8), 128, Short{fc, d->weight}, queue);
  return dense::run<16>("draft_half_features", fc, queue);
}

int32_t draft_half_features_ten(const draft_half_features_ten_t* d, void* queue) {
  if (!rows_ok(d->rows) || d->hidden != 2048)
    return refuse("draft_half_features_ten", "expected 1 to 4096 rows and 2048 channels");
  if (bad_ptrs(d->taps, d->weight, d->output)) return refuse("draft_half_features_ten", "null or misaligned pointer");
  const FcTen fc{*d, 10 * d->hidden, d->hidden};
  return dense::run<16>("draft_half_features_ten", fc, queue);
}
