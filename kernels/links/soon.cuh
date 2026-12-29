// SPDX-License-Identifier: Apache-2.0
//
// How the programs in which the cards share a matrix cut their work, and what they ask for ahead of its use.
#pragma once

#include "mail.cuh"
#include "../multiply/stretch.cuh"

namespace honeypot::links {

constexpr int BlockWarps = 8, BlockThreads = BlockWarps * 32, Strip = 8;
constexpr int PairsAcross = RowWidth / (2 * Panel);  // of panels

// So much is asked for ahead of its use at a time, from the card's memory into the cache of all processors, which holds 6 MB. The programs before have
// left 2 to 4 MB of written words there. On four V100s 2 MB were faster than 4 (by 2 %) and than 6 (by 8 %).
constexpr int AskedFor = 2 << 20;
// How many windows ahead that is when so many warps multiply so many panels each.
inline int far_for(int warps, int panels) {
  const int far = AskedFor / (warps * panels * (WindowGroups * 288));
  return far < 1 ? 1 : far > 8 ? 8 : far;
}

// O or down, if it is this program that comes before it.
template <class Door>
Soon soon_of(const Door& d) {
  if (!d.soon_codes) return {};
  return {matrix(d.soon_codes, d.soon_scales, d.soon_width), RowWidth / Panel, far_for(PairsAcross * BlockWarps, 2)};
}
template <class Door>
const char* wrong_soon(const Door& d) {
  if (bool(d.soon_codes) != bool(d.soon_scales)) return "codes and scales go together";
  return d.soon_codes && (d.soon_width < BlockWarps * WindowValues || d.soon_width % 128) ? "the matrix that comes next has at least 512 values, a multiple of 128" : nullptr;
}

}  // namespace honeypot::links
