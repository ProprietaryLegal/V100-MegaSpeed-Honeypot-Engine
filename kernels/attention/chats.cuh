// SPDX-License-Identifier: Apache-2.0
// Which rows of a round belong to which of its chats.
#pragma once

#include "round.cuh"

namespace honeypot::grouped {

struct Rounds {
  Round all;
  const int *starts, *whose;
  int pages, chats;

  // Counting the ends at or before a row skips chats without rows. For strips count the
  // end of each reserved range instead, so all strips of one chat launch together.
  template <int Rows = 1>
  __device__ __forceinline__ int owner(int at) const {
    const auto done = [&](int i) {
      if (i >= chats) return false;
      const int end = __ldg(starts + i + 1);
      if constexpr (Rows == 1) return end <= at;
      return i + 1 + end / Rows <= at;
    };
    const int lane = threadIdx.x & 31;
    int i = __popc(__ballot_sync(~0u, done(lane)));
    if (chats > 32) i += __popc(__ballot_sync(~0u, done(lane + 32)));
    return i;
  }

  template <class Form>
  __device__ __forceinline__ Round chat(int i, int first, int end) const {
    Round a = all;
    a.rows = end - first;
    a.q += first * Form::Groups * 256;
    a.k += first * Form::KvHeads * 32;
    a.v += first * Form::KvHeads * 32;
    a.gate += first * Form::Groups * 8 * Head;
    a.length += i;
    if constexpr (Form::Window) a.positions += first;
    a.places += first;
    a.family += first;
    a.first_page = __ldg(whose + i) * pages;
    a.sums += first * Form::Groups * 8 * Form::Tiles * Found::Floats;
    a.output += first * Form::Groups * 8 * Head;
    return a;
  }

  template <class Form>
  __device__ __forceinline__ Round chat(int i) const {
    return chat<Form>(i, __ldg(starts + i), __ldg(starts + i + 1));
  }
};

// K and V of a round of any number of rows to their slots: a block has eight rows and one head, and `part` counts the heads first.
template <class Form>
__device__ __forceinline__ void keep_part(Round a, int part) {
  const int first = part / Form::KvHeads * 8;
  a.rows -= first;
  a.k += first * Form::KvHeads * 32;
  a.v += first * Form::KvHeads * 32;
  if constexpr (Form::Window) a.positions += first;
  a.places += first;
  keep_rows<Form>(a, part % Form::KvHeads);
}

}  // namespace honeypot::grouped
