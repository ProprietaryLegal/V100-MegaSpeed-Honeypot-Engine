// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "qwen_mail.cuh"

namespace honeypot::qwen {
template <int Cards>
struct Out {
  static constexpr int width = 4096 / Cards, columns = 2048;
  int rows;
  Mail mail;
  const half *input, *matrix;

  __device__ uint4 left(int r, int k) const { return fetch8(input + r * width + k); }
  __device__ uint4 right(int c, int k) const {
    return fetch8(matrix + c * 4096 + mail.rank * width + k);
  }
  __device__ void store(int r, int c, float x, float y) const {
    post_pair<Cards>(mail, r * columns + c, x, y);
  }
};
}  // namespace honeypot::qwen
