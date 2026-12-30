// SPDX-License-Identifier: Apache-2.0
// Host checks only. Link the state library and the CUDA driver, then run with CUDA_VISIBLE_DEVICES="".
// Even a broken door must have no device on which it could launch.
#include "../include/state_doors.h"
#include <cuda.h>
#include <cstdio>
#include <cstdlib>
#include <string_view>

int main() {
  const char* visible = std::getenv("CUDA_VISIBLE_DEVICES");
  if (!visible || *visible || cuInit(0) != CUDA_ERROR_NO_DEVICE) {
    std::fputs("INCONCLUSIVE: run with all CUDA devices hidden\n", stderr);
    return 3;
  }

  // One extra row, two, three, and none. The first ranks own the extra rows.
  alignas(16) static unsigned char boxes[4][352], seen[4][4096 * 3072 * 2];
  alignas(16) static float sizes[4096][32];
  int checked = 0;
  const auto refused = [&](const state_nano_final_t& d, std::string_view why) {
    if (state_nano_final(&d, nullptr) != 1 || state_why() != why) {
      std::fprintf(stderr, "%d cards, rank %d, %d rows at %d of %d: expected %s, got %s\n", d.cards, d.rank, d.own, d.first, d.rows, why.data(), state_why());
      std::exit(1);
    }
    ++checked;
  };
  constexpr auto cut = "state_nano_final: the rows are cut in four, the first cards have one more";
  constexpr auto places = "state_nano_final: a place on every card for what goes there, and no more";
  for (int rows : {65, 66, 67, 976, 3718, 4096}) {
    int counts[4]{};
    for (int row = 0; row < rows; ++row) ++counts[row % 4];
    int first = 0;
    for (int rank = 0; rank < 4; ++rank) {
      for (int cards : {1, 2, 3, 4}) {
        state_nano_final_t d{rank, cards, 16, nullptr, nullptr, nullptr, nullptr, rows, first, counts[rank], sizes, nullptr, nullptr, nullptr, nullptr};
        void** box[] = {&d.box0, &d.box1, &d.box2, &d.box3};
        void** at[] = {&d.seen0, &d.seen1, &d.seen2, &d.seen3};
        for (int k = 0; k < 4; ++k) {
          if (cards > 1 && k < cards) *box[k] = boxes[k];
          if (cards > 1 || k == rank) *at[k] = seen[k];
        }
        if (cards == 2 || cards == 3) {
          refused(d, "state_nano_final: one card or four");
          continue;
        }
        ++d.first;
        refused(d, cut);
        --d.first;
        --d.own;
        refused(d, cut);
        ++d.own;
        auto bad = d;
        bad.sizes = nullptr;
        refused(bad, "state_nano_final: missing row sizes");
        constexpr auto range = "state_nano_final: rank or rows outside the pass";
        for (int outside : {-1, 4}) {
          bad = d;
          bad.rank = outside;
          refused(bad, range);
        }
        for (int outside : {64, 4097}) {
          bad = d;
          bad.rows = outside;
          refused(bad, range);
        }
        for (int k = 0; k < 4; ++k) {
          void* keep = *at[k];
          *at[k] = keep ? nullptr : seen[k];
          refused(d, places);
          *at[k] = keep;
        }
      }
      first += counts[rank];
    }
    if (first != rows) return 1;
  }
  std::printf("%d host refusals, no visible card\n", checked);
}
