// SPDX-License-Identifier: Apache-2.0
// Where a chat of Nano goes on: its mixers' matrices, the rows before their filters, and the last row that the drafter saw.
//
// A chat has ten banks of each. A round of up to eight rows begins in one of the first nine and leaves what its j-th row makes in the j-th bank behind that, going round: so it never writes where it
// began, and the next round begins wherever this one was right, with nothing copied. More rows leave one bank only, the next one, with what the last row made. The tenth bank keeps the end of a prompt.
// The fourth number of a span says all this: sixteen times the bank to begin in, and one more if the end is to be kept.
#pragma once
#include <cuda_runtime.h>

namespace honeypot::nano {
struct Banks {
  static constexpr int Each = 10, Round = 9, Prompt = 9, MostRows = 8;
  int from;
  bool keeps;
  __device__ __forceinline__ explicit Banks(int word) : from(word >> 4), keeps(word & 1) {}
  // Where the j-th of so many rows, counted from nought, leaves what it makes, if it is one that does.
  __device__ __forceinline__ int behind(int j, int rows) const { return (from + (rows <= MostRows ? j + 1 : 1)) % Round; }
  static __device__ __forceinline__ bool leaves(int j, int rows) { return rows <= MostRows || j + 1 == rows; }
};
}  // namespace honeypot::nano
