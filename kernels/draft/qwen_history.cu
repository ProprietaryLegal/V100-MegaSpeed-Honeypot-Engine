// SPDX-License-Identifier: Apache-2.0
#include "shared.cuh"
#include "../round/half_rows.cuh"

namespace honeypot::drafting {
namespace {
struct History {
  static constexpr int width = 2048, columns = 256;
  int rows;
  const half* input;
  const half* matrix;
  half2* output;

  __device__ uint4 left(int r, int k) const {
    return *reinterpret_cast<const uint4*>(input + r * width + k);
  }
  __device__ void store(int r, int c, float x, float y) const {
    output[(r * columns + c) / 2] = __floats2half2_rn(x, y);
  }
};

// K then V of each layer. A strip of up to eight input rows uses exactly
// the same sequence of additions as the five separate pairs of products.
__global__ void history(draft_qwen_history_t d) {
  __shared__ project::Strip<false> strip;
  const int plane = blockIdx.y, layer = plane / 2, first = blockIdx.z * 8;
  const void* pair = layer < 2 ? (layer ? d.layer1 : d.layer0) : (layer == 2 ? d.layer2 : layer == 3 ? d.layer3 : d.layer4);
  History a{min(8, d.rows - first), read<half>(d.input) + first * History::width,
            read<half>(pair) + (plane % 2) * History::columns * History::width,
            write<half2>(d.output) + (plane * d.rows + first) * (History::columns / 2)};
  project::multiply<false>(a, blockIdx.x, threadIdx.x / 32, threadIdx.x % 32, strip);
}

const Kernels kernels(history);
}
}

int32_t draft_qwen_history(const draft_qwen_history_t* d, void* queue) {
  using namespace honeypot;
  using namespace honeypot::drafting;
  if (d->rows < 1 || d->rows > 16) return refuse("draft_qwen_history", "expected one to sixteen rows");
  return launch("draft_qwen_history", history, dim3(32, 10, (d->rows + 7) / 8), 128, *d, queue);
}
