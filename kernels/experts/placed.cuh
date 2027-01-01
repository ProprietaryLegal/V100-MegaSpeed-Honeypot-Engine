// SPDX-License-Identifier: Apache-2.0
#pragma once

// All layers share one pool of places. A place holds an expert's quarter whole:
// the codes of gate and up, their scales, those of down, theirs. The codes have
// the pack's rows and warps. An invalid directory entry is a fault.
//
// The pack has a byte for each scale, here and in the host's memory twenty are one
// word (PLI Labs V-4, v41ram/scale_word.h; crates/pack/src/deepseek/words.rs makes
// them). A scale is 2^(b - 127) for 32 weights. In every stretch of twenty of a
// column, and in down's eighteen, the largest is at most six steps above the
// smallest. So: bits 0 to 3 the smallest one's b - 112, which is its exponent as a
// half, and bits 4 + 3 j to 6 + 3 j how far scale j lies above it.
namespace placed {
constexpr unsigned BadPlacement = 26;
constexpr int Gate = 1152 * 2560, Down = 5120 * 288;
constexpr int Stretch = 20, GateStretches = 160 / Stretch;  // down has one
constexpr int GateScales = 1152 * GateStretches * 8, DownScales = 5120 * 8;
constexpr int GateBytes = Gate + GateScales, Total = GateBytes + Down + DownScales;
static_assert(Total == 4538368);

// Scales `first` and following of a word, twice each as halves, for codes in the high byte of a half, which are too small by 2^14.
struct Scales {
  unsigned least;
  uint64_t rest;
  __device__ __forceinline__ Scales(uint2 word, int first)
      : least(((word.x & 15) + 14) * 0x04000400u), rest((uint64_t(word.y) << 32 | word.x) >> (4 + 3 * first)) {}
  __device__ __forceinline__ unsigned operator[](int j) const { return least + (unsigned(rest >> (3 * j)) & 7) * 0x04000400u; }
};

// Every selected expert has a unique first route after sorting. Keep
// the bytes read over PCIe there until the move to a permanent slot.
__device__ __forceinline__ uint8_t* carry(const experts_placed_six_t& a, int first) {
  return static_cast<uint8_t*>(a.carried) + first * Total;
}

__device__ __forceinline__ void retain(uint8_t* to, int group, int lane, const uint2 (&v)[2]) {
  auto* codes = reinterpret_cast<uint2*>(to) + group * 32 + lane;
  codes[0] = v[0];
  codes[32] = v[1];
}

__device__ __forceinline__ void retain_down(uint8_t* to, int group, int lane, const uint2 (&v)[5], bool full) {
  auto* codes = reinterpret_cast<uint2*>(to) + group * 32 + lane;
  codes[0] = v[0];
  if (full) {
#pragma unroll
    for (int i = 1; i < 5; ++i) codes[i * 32] = v[i];
  }
}

// Where the four planes of a quarter lie.
struct Quarter {
  uint8_t *gate, *gate_scale, *down, *down_scale;
};

// One of `count` whose planes lie together: all gates, their scales, all downs, theirs. So a layer lies in the pack, and in a group's bank.
__host__ __device__ inline Quarter among(const void* all, int count, int number) {
  auto* gate = static_cast<uint8_t*>(const_cast<void*>(all));
  auto* down = gate + int64_t(count) * GateBytes;
  return {gate + int64_t(number) * Gate, gate + int64_t(count) * Gate + int64_t(number) * GateScales,
          down + int64_t(number) * Down, down + int64_t(count) * Down + int64_t(number) * DownScales};
}

__host__ __device__ inline Quarter in_place(const void* pool, int place) {
  return among(static_cast<const uint8_t*>(pool) + int64_t(place) * Total, 1, 0);
}

template<class A>
__device__ __forceinline__ int slot(const A& a, int expert) {
  const int where = static_cast<const int*>(a.places)[expert];
  if (where < -1 || where >= a.slots) {
    atomicCAS(static_cast<unsigned*>(a.status), 0u, BadPlacement);
    return -1;
  }
  return where;
}

template<bool Second, class A>
__device__ __forceinline__ void planes(const A& a, int place, const uint2*& codes, const uint2*& scales) {
  const auto* at = static_cast<const uint8_t*>(a.cache) + int64_t(place) * Total + (Second ? GateBytes : 0);
  codes = reinterpret_cast<const uint2*>(at);
  scales = reinterpret_cast<const uint2*>(at + (Second ? Down : Gate));
}
}  // namespace placed
