// SPDX-License-Identifier: Apache-2.0
// Every byte of a page is written once. Each load sees precisely the
// channels and scale of its own eight values, also at the last legal page.
#include "../../common/ink_kv8.cuh"
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

int main() {
  using namespace ink::kv8;
  for (int heads : {1, 2}) {
    for (int page : {0, 1, 67108848 / 16 - 1}) {
      for (Kind kind : {Key, Value}) {
        const int64_t start = int64_t(page) * 16 * heads * 144;
        std::vector<int> owner(16 * heads * 144, -1);
        for (int i = 0; i < 16 * heads; ++i) {
          const int place = page * 16 * heads + i;
          for (int lane = 0; lane < 32; ++lane) {
            const auto offset = codes_at(kind, place, lane / 4) + 4 * (lane % 4) - start;
            const auto scale = scales_at(place) + 4 * (lane / 8) - start;
            for (int b = 0; b < 4; ++b) {
              assert(owner.at(offset + b) == -1);
              owner.at(offset + b) = 144 * i + lane * 4 + b;
              if (lane % 8 == 0) {
                assert(owner.at(scale + b) == -1);
                owner.at(scale + b) = 144 * i + 128 + lane / 8 * 4 + b;
              }
            }
          }
        }
        for (int i = 0; i < 16 * heads * 16; ++i) {
          const int at = page * 16 * heads * 16 + i;
          const int place = at / 16, piece = at % 16 / 2;
          const auto offset = codes_at(kind, place, piece) + at % 2 * 8 - start;
          const auto scale = scales_at(place) + piece / 2 * 4 - start;
          for (int b = 0; b < 8; ++b) assert(owner.at(offset + b) == 144 * (i / 16) + i % 16 * 8 + b);
          for (int b = 0; b < 4; ++b) assert(owner.at(scale + b) == 144 * (i / 16) + 128 + i % 16 / 4 * 4 + b);
        }
      }
    }
  }
  std::puts("K and V, one and two heads, pages 0, 1 and 4194302 covered");
}
