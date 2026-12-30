// SPDX-License-Identifier: Apache-2.0
// Run each side of the block barrier in order. The buffers are real Muse projections.
#include "../../multiply/twelve.cuh"
#include <cassert>
#include <vector>

using namespace honeypot::twelve;

extern "C" void expand(const uint4* codes, uint16_t* output, int width, int parts, int n, int first, int gap, int eight) {
  const Expansion a{codes, output, width / parts, parts, n, first, gap, eight != 0};
  for (int strip = 0; strip < n; strip += 32) {
    for (int unit = 0; unit < width / 128; ++unit) {
      Tile tile{};
      for (int t = 0; t < 128; ++t) read(a, tile, strip, unit, t);
      for (int t = 0; t < 128; ++t) write(a, tile, strip, unit, t);
    }
  }
}

extern "C" void check_post(int cards, int rows) {
  const int wave = 128 * cards, size = (rows + wave - 1) / wave * 128 * 832;
  std::vector<bool> occupied(cards * size);
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < 832; ++c) {
      auto pos = destination(cards, r, c);
      assert(pos.owner == r / 128 % cards);
      const int row = r / wave * 128 + r % 128;
      assert(pos.at == (row & ~1) * 832 + (c & ~1) * 2 + (row & 1) * 2 + c % 2);
      const int i = size * pos.owner + pos.at;
      assert(!occupied.at(i));
      occupied.at(i) = true;
    }
  }
}
