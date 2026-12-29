// SPDX-License-Identifier: Apache-2.0
#include "../round/qwen_head.cuh"

namespace {
using namespace honeypot::qwen;
template <int Rows, int Columns>
__global__ void logits(head_greedy_half_t a) {
  const int col = honeypot::rows::warp() * Columns;
  if (col >= a.columns) return;
  if constexpr (Rows == 1) {
    float result[1];
    dots(result, h(a.input), 2048, h(a.matrix) + col * 2048, 2048, 1);
    if (!lane()) f(a.scores)[col] = result[0];
  } else {
    scores<Rows, Columns>(a, col);
  }
}

__global__ void winner(head_greedy_half_t a) {
  __shared__ float scores[256];
  __shared__ int words[256];
  choose_word(a, blockIdx.x, scores, words);
}
honeypot::Kernels brought(logits<1, 1>, logits<2, 4>, logits<4, 4>, logits<8, 4>, winner);
}

int32_t head_greedy_half(const head_greedy_half_t* d, void* queue) {
  if (d->first + d->columns > 248320) return honeypot::refuse("head_greedy_half", "outside vocabulary");
  auto project = d->rows == 1 ? logits<1, 1> : d->rows == 2 ? logits<2, 4> : d->rows <= 4 ? logits<4, 4> : logits<8, 4>;
  const int span = d->rows == 1 ? 8 : 32;
  if (int e = honeypot::launch("head_greedy_half", project, (d->columns + span - 1) / span, 256, *d, queue)) return e;
  return honeypot::launch("head_greedy_half", winner, d->rows, 256, *d, queue);
}
