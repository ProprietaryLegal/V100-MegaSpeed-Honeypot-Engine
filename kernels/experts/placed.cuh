// SPDX-License-Identifier: Apache-2.0
#pragma once

// A cached quarter keeps exactly the same row and warp order. Only the length
// of each of the four planes changes. An invalid directory entry is a fault.
namespace placed {
constexpr unsigned BadPlacement = 26;
constexpr int Gate = 1152 * 2560, Down = 5120 * 288;
constexpr int GateBytes = Gate + Gate / 16, Total = GateBytes + Down + Down / 16;
static_assert(Total == 4700160);

// Every selected expert has a unique first route after sorting. Keep
// the bytes read over PCIe there until the move to a permanent slot.
__device__ __forceinline__ uint8_t* carry(const experts_placed_six_t& a, int first) {
  return static_cast<uint8_t*>(a.carried) + first * Total;
}

template<int Bytes>
__device__ __forceinline__ void retain(uint8_t* to, int group, int lane, const uint2 (&v)[2], uint8_t scale) {
  auto* codes = reinterpret_cast<uint2*>(to) + group * 32 + lane;
  codes[0] = v[0];
  codes[32] = v[1];
  to[Bytes + (group / 2) * 32 + lane] = scale;
}

__device__ __forceinline__ void retain_down(uint8_t* to, int group, int lane,
                                            const uint2 (&v)[5], const uint32_t (&s)[3], bool full) {
  auto* codes = reinterpret_cast<uint2*>(to) + group * 32 + lane;
  codes[0] = v[0];
  // Each scale belongs to the even group in its pair. The last group
  // is odd and was covered by the previous strip.
  if (full) {
#pragma unroll
    for (int i = 1; i < 5; ++i) codes[i * 32] = v[i];
#pragma unroll
    for (int i = 0; i < 3; ++i)
      if (i || !(group & 1)) to[Down + (group / 2 + i) * 32 + lane] = s[i];
  }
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
__device__ __forceinline__ void planes(const A& a, const uint2*& codes, const uint8_t*& scales) {
  const auto* at = static_cast<const uint8_t*>(a.cache) + (Second ? GateBytes * a.slots : 0);
  codes = reinterpret_cast<const uint2*>(at);
  scales = at + (Second ? Down : Gate) * a.slots;
}
}  // namespace placed
