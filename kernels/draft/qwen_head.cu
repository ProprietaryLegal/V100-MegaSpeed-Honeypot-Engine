// SPDX-License-Identifier: Apache-2.0
#include "shared.cuh"
#include "qwen_pair.cuh"

namespace honeypot::drafting {
namespace {
struct HeadPair : draft_qwen_head_t {
  __device__ void store(int r, int c, float x, float y) const {
    write<half2>(output)[(r * columns + c) / 2] = __floats2half2_rn(x, y);
  }
};

__global__ void head_pair(HeadPair a) {
  __shared__ qwen::PairWarp room[4];
  qwen::pair<2048>(a, room);
}

const Kernels kernels(head_pair);
}
}

int32_t draft_qwen_head(const draft_qwen_head_t* d, void* queue) {
  using namespace honeypot;
  using namespace honeypot::drafting;
  if (d->rows < 9 || d->rows > 16 || (d->columns != 62080 && d->columns != 124160 && d->columns != 248320))
    return refuse("draft_qwen_head", "expected 9 to 16 masks and a whole, half or quarter Qwen4 vocabulary");
  return launch("draft_qwen_head", head_pair, d->columns / 8, 128, HeadPair{*d}, queue);
}
