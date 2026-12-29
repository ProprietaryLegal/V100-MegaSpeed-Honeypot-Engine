// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2025-2026 1CatAI and contributors. Changed by PLI Labs.
// From 1CatRT at 651a55f5cd (Apache-2.0): MmaAcc8 in csrc/sm70/kernels/common/sm70_common.cuh and MmaTile8x32 in
// csrc/sm70/kernels/attention/paged_attn_common.cuh, made one.
//
// The V100's tensor cores: 8 x 4 halves times 4 x 8 halves, added to 8 x 8 FP32. A warp does four of these at once, one
// a group of eight threads (PTX manual, mma.sync.m8n8k4), so its result is a tile of 8 rows and 32 columns.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace honeypot {

// Where a thread stands in the tile. `group`: its 8 columns. `line`: the row of the left matrix, or the column (within
// the group) of the right one, that it feeds. `row`, `column`: what it holds of the result, see Tile.
struct Seat {
  int group, line, row, column;
  __device__ __forceinline__ explicit Seat(int lane)
      : group((lane >> 2) & 3),
        line((lane & 3) + (lane >> 4) * 4),
        row((lane >> 4) * 4 + (lane & 1)),
        column(((lane >> 2) & 3) * 8 + (lane & 2)) {}
};

// Where sixteen bytes of what a group of the tile is multiplied with lie in shared memory: for every other group four such places on or back. The memory serves eight threads beside each other at
// once if no two of them meet a bank, and eight threads beside each other are four lines of two groups: without the turn a warp's load of sixteen bytes a thread takes eight steps of the clock, with
// it four (MEASURED on a V100). The lines have to be turned as well: line by line one place on, or place ^ line.
__device__ __forceinline__ int turned(int place, int group) { return place ^ (group & 1) * 4; }

// The eight results of a thread: v0 v1 v4 v5 in `row`, v2 v3 v6 v7 two rows below; each four in the columns
// `column` + 0, 1, 4, 5. Eight names and not an array, so that nothing can end in the card's memory.
struct Tile {
  float v0, v1, v2, v3, v4, v5, v6, v7;

  __device__ __forceinline__ void clear() { v0 = v1 = v2 = v3 = v4 = v5 = v6 = v7 = 0.f; }

  // Four values of a row of the left matrix, four of a column of the right one.
  __device__ __forceinline__ void add_row_column(uint2 a, uint2 b) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        : "+f"(v0), "+f"(v1), "+f"(v2), "+f"(v3), "+f"(v4), "+f"(v5), "+f"(v6), "+f"(v7)
        : "r"(a.x), "r"(a.y), "r"(b.x), "r"(b.y));
  }

  // The same with the right matrix lying in rows.
  __device__ __forceinline__ void add_row_row(uint2 a, uint2 b) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        : "+f"(v0), "+f"(v1), "+f"(v2), "+f"(v3), "+f"(v4), "+f"(v5), "+f"(v6), "+f"(v7)
        : "r"(a.x), "r"(a.y), "r"(b.x), "r"(b.y));
  }

  // The left matrix lying in columns: a thread brings the upper or the lower four values of column `lane & 3`.
  __device__ __forceinline__ void add_column_row(uint2 a, uint2 b) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.col.row.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        : "+f"(v0), "+f"(v1), "+f"(v2), "+f"(v3), "+f"(v4), "+f"(v5), "+f"(v6), "+f"(v7)
        : "r"(a.x), "r"(a.y), "r"(b.x), "r"(b.y));
  }

  __device__ __forceinline__ void add(const Tile& other) {
    v0 += other.v0;
    v1 += other.v1;
    v2 += other.v2;
    v3 += other.v3;
    v4 += other.v4;
    v5 += other.v5;
    v6 += other.v6;
    v7 += other.v7;
  }

  // As eight numbers somewhere else: v0 to v3, v4 to v7.
  __device__ __forceinline__ void store(uint4& front, uint4& back) const {
    const auto four = [](float a, float b, float c, float d) {
      return make_uint4(__float_as_uint(a), __float_as_uint(b), __float_as_uint(c), __float_as_uint(d));
    };
    front = four(v0, v1, v2, v3);
    back = four(v4, v5, v6, v7);
  }
  __device__ __forceinline__ static Tile load(uint4 front, uint4 back) {
    return {__uint_as_float(front.x), __uint_as_float(front.y), __uint_as_float(front.z), __uint_as_float(front.w),
            __uint_as_float(back.x),  __uint_as_float(back.y),  __uint_as_float(back.z),  __uint_as_float(back.w)};
  }

  // `upper` for the thread's first row, `lower` for the one two below.
  __device__ __forceinline__ void scale(float upper, float lower) {
    v0 *= upper;
    v1 *= upper;
    v4 *= upper;
    v5 *= upper;
    v2 *= lower;
    v3 *= lower;
    v6 *= lower;
    v7 *= lower;
  }
};

}  // namespace honeypot
