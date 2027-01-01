// SPDX-License-Identifier: Apache-2.0
// A card's quarter of the head in five bits: 32,320 words of 5,120 inputs, 109 MB instead of 331. spark_panel makes it once out of the
// full numbers, spark_scan reads it.
//
// Every 32 inputs of a word share a scale s of eight bits; a number is (q - 15.5) s with q from 0 to 31, rounded to a half. The tensor
// cores want halves, and a five-bit q is one at once: the bits 0x5000 | q << 5 are the half 32 + q.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace honeypot::few {
constexpr int Words = 32320, Inputs = 5120, Panel = 32, Tiles = Words / Panel, Group = 32, Pairs = Inputs / (2 * Group);

// A warp whose lanes load 16 bytes each from 32 places gets them one after the other, 32 cycles for what takes 4 from one place (MEASURED,
// V100 and RTX 3090). So everything here lies as the lanes ask for it.
// The rows: eight inputs of row 0, the same eight of row 1, and so on to row 7: a line of the cache for a warp of the scan. A row that is not
// there may hold anything.
constexpr int Lines = 8;
__device__ __forceinline__ int woven(int line, int input) { return input / 8 * (Lines * 8) + line * 8 + input % 8; }
// A word's full numbers, and a row beside them. The full score has eight chains, every eighth input in each, 640 links long. Four lanes have a
// chain, each 80 links of either half of it, and the warp loads 32 x 16 bytes in a row ten times for each half.
constexpr int Chains = 8, Links = Inputs / Chains, Halves = 2, Loads = 10, Quarter = 8 * Loads;
static_assert(Halves * 4 * Quarter == Links);
__device__ __forceinline__ int chained(int input) {
  const int chain = input % Chains, link = input / Chains, half = link / (Links / Halves), lane = link % (Links / Halves) / Quarter * Chains + chain;
  return (half * Loads + link % Quarter / 8) * 256 + lane * 8 + link % 8;
}

// A tile's 32 words over 64 inputs. Which word a lane has: word_of. Inputs 8 j + 2 p and + 1 of a group lie in low[.][.][j], four bits each
// from bits 4 p and 16 + 4 p on; their fifth bits in high at bits 4 j + p and 16 + 4 j + p.
struct Block {
  unsigned low[2][Panel][4], high[Panel][2];
  uint8_t scale[Panel][2];  // bits 6 to 13 of a half: 2^-14 to 1.9, sixteen steps from one power of two to the next
};
static_assert(sizeof(Block) == 1344 && Tiles * Pairs * sizeof(Block) == 108595200);

__device__ __forceinline__ int word_of(int lane) { return 8 * (lane >> 2 & 3) + (lane & 3) + 4 * (lane >> 4); }

__device__ __forceinline__ half2 as_halves(unsigned bits) { return *reinterpret_cast<const half2*>(&bits); }
__device__ __forceinline__ unsigned as_bits(half2 v) { return *reinterpret_cast<const unsigned*>(&v); }

// A group's scale, and what takes the 47.5 = 32 + 15.5 off again.
struct Scale {
  half2 by, less;
  __device__ __forceinline__ explicit Scale(unsigned byte) : by(as_halves(byte * 0x00400040u)), less(__hmul2(by, __float2half2_rn(-47.5f))) {}
  // `codes`: two halves 32 + q. Both programs make a number here and nowhere else, so what is measured is what is used.
  __device__ __forceinline__ half2 numbers(unsigned codes) const { return __hfma2(as_halves(codes), by, less); }
};

template <int By>
__device__ __forceinline__ unsigned moved(unsigned v) {
  if constexpr (By >= 0) return v << By;
  else return v >> -By;
}
// Two codes as halves 32 + q: pair p of word j of a group.
template <int J, int P>
__device__ __forceinline__ unsigned codes(unsigned low, unsigned high) {
  unsigned hbit, out;
  asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(hbit) : "r"(moved<9 - 4 * J - P>(high)), "r"(0x02000200u), "r"(0x50005000u));
  asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(out) : "r"(moved<5 - 4 * P>(low)), "r"(0x01e001e0u), "r"(hbit));
  return out;
}
}  // namespace honeypot::few
