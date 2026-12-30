// SPDX-License-Identifier: Apache-2.0
// PLI Labs. Where the 1,024 numbers go that a card's heads make of a row, on four cards. Into a table of this card, or, in a long prompt, straight into the memory of the card that keeps the
// row's streams, beside what the three others put there. Then the output projection finds a row's 4,096 numbers in one place, and nobody has to add up four shares of its result, each
// twice as long as what makes them.
#pragma once
#include "door.hpp"

namespace honeypot {
struct Inner {
  half *zero, *one, *two, *three;  // the rows from k x stripe on
  int stripe, pitch, first;        // rows a card, numbers from one row to the next, and where in a row this card's 1,024 begin
  __device__ __forceinline__ half* row(int r) const {
    const int card = r / stripe;
    half* const at = card < 2 ? (card == 0 ? zero : one) : (card == 2 ? two : three);
    return at + size_t(r - card * stripe) * pitch + first;
  }
};

// All rows on this card, one behind another.
inline Inner inner_here(void* table, int rows) {
  half* const at = static_cast<half*>(table);
  const int stripe = (rows + 3) / 4;
  return {at, at + size_t(stripe) * 1024, at + size_t(stripe) * 2048, at + size_t(stripe) * 3072, stripe, 1024, 0};
}

// Every row on its own card.
template <class Door>
Inner inner_at(const Door& d) {
  return {static_cast<half*>(d.inner0), static_cast<half*>(d.inner1), static_cast<half*>(d.inner2), static_cast<half*>(d.inner3), d.stripe, 4096, d.rank * 1024};
}
template <class Door>
const char* inner_wrong(const Door& d) {
  if (d.stripe != (d.rows + 3) / 4) return "a stripe is a quarter of the rows";
  const void* const at[] = {d.inner0, d.inner1, d.inner2, d.inner3};
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < i; ++j)
      if (at[i] == at[j]) return "two cards share a place";
  return nullptr;
}
}  // namespace honeypot
