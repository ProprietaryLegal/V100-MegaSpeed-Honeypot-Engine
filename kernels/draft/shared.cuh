// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../common/door.hpp"
#include "../common/warp.cuh"
#include "../include/draft_doors.h"

namespace honeypot::drafting {
constexpr int H = 6656, Groups = H / 16, Mlp = 19968;
constexpr int Words = 202048, Padded = 202240, Mask = 201818;
constexpr float Epsilon = 1.e-5f;

template <typename T>
__host__ __device__ __forceinline__ const T* read(const void* ptr) { return static_cast<const T*>(ptr); }
template <typename T>
__host__ __device__ __forceinline__ T* write(void* ptr) { return static_cast<T*>(ptr); }
__device__ __forceinline__ float number(const void* ptr, size_t i) { return __half2float(read<half>(ptr)[i]); }
__device__ __forceinline__ int index_of(const void* ptr, int i) { return read<int>(ptr)[i]; }

inline bool block_ok(int n) { return n >= 2 && n <= 16; }
inline bool rows_ok(int n) { return n > 0 && n <= 4096; }
inline bool pass_rows(int n) { return n > 0 && n <= 8192; }
inline bool chats_ok(int n) { return n > 0 && n <= 16; }
}  // namespace honeypot::drafting
