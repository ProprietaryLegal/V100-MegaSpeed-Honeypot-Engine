// SPDX-License-Identifier: Apache-2.0
// Where the weights of a strip lie, which values of the rows they meet, and the places both have in a tensor step. A strip is eight columns. It goes through the width in three or four phases;
// in a phase four groups stand `span` values apart, and a step takes 32 values of each of them. What a warp reads for a step is a unit.
#pragma once
#include <cuda_runtime.h>

namespace honeypot::strips {
__host__ __device__ constexpr int eight_at(int strip, int width) {
  return strip * (width / 128) * 65;
}
// So many sixteen bytes stand before a strip whose units have `unit` of them, and `scales` more a unit behind them all.
__host__ __device__ constexpr size_t strip_from(int strip, int units, int unit, int scales) {
  return size_t(strip) * (units * (unit + scales));
}
// The first of the 32 values that a group meets in a step of its strip. The steps go through one phase after the other.
// phase = step / (span / 32) = step * parting / 65536 for all steps there can be.
__host__ __device__ constexpr int parting(int span) {
  return (65536 * 32 + span - 1) / span;
}
__host__ __device__ constexpr int value_at(int step, int span, int parting, int group) {
  return 32 * step + (3 * (step * parting >> 16) + group) * span;
}

// The lane that has a row, one of eight, for a group of the tensor step: see Seat.
__host__ __device__ constexpr int seat_at(int row, int group) {
  return (row & 3) + 4 * group + 16 * (row >> 2);
}
// Each of four groups holds eight answers per lane before reduction.
// Keep one pair from each group once all four have been added together.
__host__ __device__ constexpr int result_row(int lane) {
  return (lane >> 4) * 4 + (lane & 1) + (lane >> 2 & 1) * 2;
}
__host__ __device__ constexpr int result_pair(int lane) {
  return (lane >> 1 & 1) + (lane >> 3 & 1) * 2;
}
// The lane that then has a pair of a row.
__host__ __device__ constexpr int result_lane(int row, int pair) {
  return (row & 1) | (pair & 1) << 1 | (row >> 1 & 1) << 2 | (pair >> 1) << 3 | (row >> 2) << 4;
}

// The rows of a round come in pieces of 8 KB: four steps of eight rows (`Tall` 1) or two of sixteen (2). A piece is 16 loads of whole cache lines, two for each of eight warps. This is what a
// thread brings with the first or the second: sixteen bytes, `part` of the four that a group meets of a row in a step.
struct Bringing {
  int row, group, step, part;
};
// The rows go round with the parts, so that eight threads beside each other meet no bank of the shared memory more than twice when they lay it down.
template<int Tall>
__host__ __device__ constexpr Bringing bringing(int warp, int lane, int which) {
  return {(Tall == 1 ? warp >> 1 & 1 : warp >> 1) * 4 + (((lane >> 3) + lane) & 3), (warp & 1) * 2 + which, (Tall == 1 ? warp >> 2 : 0) * 2 + (lane >> 2 & 1), lane & 3};
}
// Where it lies in the piece, counted in sixteen bytes, for the lane that wants it: eight lanes beside each other read 128 bytes that follow each other.
template<int Tall>
__host__ __device__ constexpr int laid_at(int eight, int step, int part, int lane) {
  return ((Tall == 1 ? step >> 1 : eight) * 8 + (step & 1) * 4 + part) * 32 + lane;
}
template<int Tall>
__host__ __device__ constexpr int laid_at(const Bringing& b) {
  return laid_at<Tall>(b.row >> 3, b.step, b.part, seat_at(b.row & 7, b.group));
}
}  // namespace honeypot::strips
