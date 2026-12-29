// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "exchange.cuh"

namespace honeypot::links {

constexpr int RowTile = 128, Hidden = 6656;
// In a full pass on two cards send this many eights per row during
// normalization. The next multiply carries the rest. On four cards
// the 32 send blocks beside the first 48 multiply blocks carry it all.
constexpr int Sent = 512;
int ahead(const links_own_t& d, void* queue);

template<class Door>
const char* invalid_rows(const Door& d) {
  if (const char* error = invalid(d, 0, 8192)) return error;
  if (d.rows <= 80) return "expected 81 to 8192 rows";
  const int wave = d.cards * RowTile;
  const int packed = ((d.rows + wave - 1) / wave) * RowTile;
  if (d.stride < packed * Hidden * 4) return "slot too small for owned tiles";
  return nullptr;
}

} // namespace honeypot::links
