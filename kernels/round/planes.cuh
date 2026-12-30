// SPDX-License-Identifier: Apache-2.0
// How a warp of a round reads a panel of a matrix. The codes of `Groups` groups are on their way to its registers, and the next ones go into each register that has just been read.
//
// A matrix has two planes, codes and scales (docs/formats.md, "Panels"). If it has bases as well, a byte a column, its scales can be told from its codes ("Bases"), and the second plane is not
// read: 4 bits a weight instead of 4.5. The numbers are the same to the last bit. For up to eight rows a card waits for the matrix, and the time follows the bytes alone: MEASURED on a V100
// (185 W, 2026-12-29), a layer of Muse at one row 371 us with scales and 331 with bases, at eight rows 402 and 355.
#pragma once

#include "../multiply/panels.cuh"

namespace honeypot::walk {

// Codes and scales are read once a round. The cache of all processors throws lines out first that were asked for like this, so what the steps write stays there until it is written again:
// otherwise each written line goes back to the card's memory while the codes come, and half a megabyte of them costs a fifth of the flow (MEASURED on a V100, 72 blocks).
template <class T>
__device__ __forceinline__ T read_once(const T* p) {
#ifdef HONEYPOT_CODES_STAY
  return __ldg(p);
#else
  return __ldcs(p);
#endif
}

// A warp has so many groups of its panel brought to the cache of all processors, and does not wait for them. A thread asks for 32 bytes at a time.
template <int Groups>
__device__ __forceinline__ void bring_near(const uint2* codes) {
  const char* const c = reinterpret_cast<const char*>(codes) + (threadIdx.x & 31) * 32;
#pragma unroll
  for (int i = 0; i < Groups / 4; ++i) asm volatile("prefetch.global.L2 [%0];" ::"l"(c + i * 1024));
}
template <int Groups>
__device__ __forceinline__ void bring_near(const uint8_t* scales) {
  const int lane = threadIdx.x & 31;
  if (lane < Groups) asm volatile("prefetch.global.L2 [%0];" ::"l"(reinterpret_cast<const char*>(scales) + lane * 32));
}

// Both ways have the same functions. M is a matrix as a step has it: codes, scales, bases, and `groups` of sixteen values in its width.
// - begin(): the panel and the group of it that the warp begins with.
// - ask(): for group g of those that begin `on` groups behind the pointers. load(): for the one at `place`, counted in codes from the matrix's first.
// - turn(): another panel comes next. ready(): it is there. Between them nothing of the panel before is lost.
// - values(): the sixteen values of group g; of every four groups the first comes first, and none of them is asked for again before that.
template <int Groups>
struct WithScales {
  const uint2* codes = nullptr;
  const uint8_t* scales = nullptr;
  uint2 code[Groups] = {};  // with a value in every case: otherwise they count as in use through all other steps
  uint32_t scale[Groups] = {};

  template <class M>
  __device__ __forceinline__ void begin(const M& m, int panel, int group, int lane) {
    const size_t at = (size_t(panel) * m.groups + group) * 32 + lane;
    codes = m.codes + at;
    scales = m.scales + at;
  }
  __device__ __forceinline__ void ask(int on, int g) {
    code[g] = read_once(codes + (on + g) * 32);
    scale[g] = read_once(scales + (on + g) * 32);
  }
  template <class M>
  __device__ __forceinline__ void load(const M& m, size_t place, int g) {
    code[g] = read_once(m.codes + place);
    scale[g] = read_once(m.scales + place);
  }
  __device__ __forceinline__ void near(int on, int lane) const { bring_near<Groups>(codes - lane + on * 32), bring_near<Groups>(scales - lane + on * 32); }
  template <class M>
  __device__ __forceinline__ void turn(const M&, int, int) {}
  __device__ __forceinline__ void ready() {}
  __device__ __forceinline__ void values(int g, uint4& b0, uint4& b1) {
    const half2 factor = pack_scale_pair(scale[g]);
    b0 = eight_of_panel(code[g].x, factor), b1 = eight_of_panel(code[g].y, factor);
  }
  __device__ __forceinline__ void on() {
    codes += Groups * 32;
    scales += Groups * 32;
  }
};

template <int Groups>
struct WithBase {
  static_assert(Groups % 4 == 0);
  const uint2* codes = nullptr;
  uint2 code[Groups] = {};
  uint32_t base = 0, coming = 0, mix = 0;

  template <class M>
  __device__ __forceinline__ void begin(const M& m, int panel, int group, int lane) {
    codes = m.codes + (size_t(panel) * m.groups + group) * 32 + lane;
    turn(m, panel, lane);
  }
  __device__ __forceinline__ void ask(int on, int g) { code[g] = read_once(codes + (on + g) * 32); }
  template <class M>
  __device__ __forceinline__ void load(const M& m, size_t place, int g) {
    code[g] = read_once(m.codes + place);
  }
  __device__ __forceinline__ void near(int on, int lane) const { bring_near<Groups>(codes - lane + on * 32); }
  template <class M>
  __device__ __forceinline__ void turn(const M& m, int panel, int lane) {
    coming = __ldg(m.bases + size_t(panel) * 32 + lane);
  }
  __device__ __forceinline__ void ready() { base = ready_base(coming); }
  __device__ __forceinline__ void values(int g, uint4& b0, uint4& b1) {
    if (g % 4 == 0) mix = mix_of_four(code[g], code[g + 1], code[g + 2], code[g + 3]);
    const half2 factor = scale_of_mix(mix, g % 4, base);
    b0 = eight_of_panel(code[g].x, factor), b1 = eight_of_panel(code[g].y, factor);
  }
  __device__ __forceinline__ void on() { codes += Groups * 32; }
};

// Names of the two, for a step to choose by what its matrix has.
struct Scales {
  template <int Groups>
  using Reader = WithScales<Groups>;
};
struct Bases {
  template <int Groups>
  using Reader = WithBase<Groups>;
};

}  // namespace honeypot::walk
