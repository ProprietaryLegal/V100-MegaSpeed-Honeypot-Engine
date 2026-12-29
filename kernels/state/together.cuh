// SPDX-License-Identifier: Apache-2.0
#pragma once

// Each group of eight rows uses the same mask reduction as the short mixer.
// Keep the masks on chip until all four streams have contributed to hidden.
__global__ void together_up(Up a) {
  __shared__ honeypot::mix::Masks masks;
  const int first = 8 * blockIdx.y;
  a.rows = min(a.rows - first, 8);
  a.wide = f(a.wide) + first * 8192;
  a.hidden = h(a.hidden) + first * channels;
  a.scratch = row(a, first);
  honeypot::mix::up(a, blockIdx.x, threadIdx.x / 32, threadIdx.x % 32, masks);
}
