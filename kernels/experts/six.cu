// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// The second half of a DeepSeek layer for a round of up to six rows, in one launch: the router, the choice of six experts a row, the plan,
// who has which rows, then the chosen experts and the shared one, gate and up, the activation, the third matrix, not yet weighted; and
// beside them the coefficients of the exchange before it.
//
// From PLI Labs' twelve-card build e1bc3acc3a2a355b: v41unit6/choose6.cu for the router and the choice, with the same instructions for the
// exponential, the root and the division; v41astra/routing.cu (`build`), v41slimx/slim_experts.cu (`slim_up`) and v41act6/act6.cu, the last
// two adapted there from the grouped SM70 MoE and QPN code in vLLM, derived from dnv2003/v100-skinny (MIT, see NOTICE); for the shared
// expert v41lean6/lean6.cu and v41downq/{downq.cu,codes.cuh}, after sm70_turbomind/ops/gguf_dp4a_sm70.cu in PLI Labs engine 4784adc3. The
// same sums in the same order, so the same bytes. Changed: one launch instead of seven, fewer rows than six, an expert lies at its own
// number, a scale becomes a half in one step, so that no expert needs a factor of its own.
//
// Why one launch: alone the router reads 3.9 MB and then nothing until the experts are chosen and planned, some ten microseconds in every
// layer, and each launch begins with nothing on its way and ends with few blocks. Here 160 blocks of 256 threads stay on the card, two on
// each processor, and the shared expert, which every row has, is under way while the choice is made. They take tasks in this order:
//   0..159    scores: twelve experts over a fifth of the places
//   160..195  the shared expert's gate and up, a tile each
//   196..198  the choice for two rows each, when all scores are there; the last of the three makes the plan
//   199       the exchange's coefficients
//   200..219  the shared expert's third matrix, eight tiles each, when its gate and up are there
//   220..     the chosen experts' gates and ups, when the plan is there, then their third matrices, each when its gate and up are there
// A block takes the next number when it begins with the one before, and a task waits only for lower numbers: so nobody waits for ever.
//
// All weights are read once a round. `ld.global.cs` makes their lines the first to leave the second cache, so that the round's
// programs stay there. A line of the first cache is needed for each read on its way, and shared memory takes that room: so there is
// little of it here.
#include "../common/balance.cuh"
#include "../common/count.cuh"
#include "../common/door.hpp"
#include "../common/five.cuh"
#include "../common/tensor.cuh"
#include "../common/warp.cuh"
#include "../include/experts_doors.h"

#include "placed.cuh"
#ifdef HONEYPOT_KEEP_SIX
#include "host.cuh"
#endif
#ifdef HONEYPOT_CREW_SIX
#include "crew_exl3.cuh"
#endif
#include <climits>
#include <type_traits>

namespace {
using namespace honeypot;
constexpr int Rows = 6, Picks = 6, Routes = Rows * Picks, Experts = 384;
constexpr int Hidden = 5120, Middle = 576, Panel = 32;
constexpr int Crew = 160, Threads = 256, Warps = Threads / 32;
constexpr int Ups = 2 * Middle / Panel, Downs = Hidden / Panel / Warps;  // an expert's tasks: 36 of a tile each, 20 of eight tiles

template <class T>
__device__ __forceinline__ const T* at(const void* p) {
  return static_cast<const T*>(p);
}

// What there is to do for an expert. The first job is the shared one's, which has every row.
struct alignas(16) Job {
  int16_t expert;
  uint8_t first, rows;  // where its rows begin in `middle`, and how many they are
  uint32_t row, pick;   // four bits for each of them: which row of the round it is, and that row's which choice the expert was
  int32_t jobs;         // how many the round has; where the processor helps, for each chosen expert: so many tiles of its gate are the cards'
  __device__ __forceinline__ int row_of(int i) const { return row >> 4 * min(i, rows - 1) & 15; }
  __device__ __forceinline__ int route_of(int i) const { return (row >> 4 * i & 15) * Picks + (pick >> 4 * i & 15); }
};
static_assert(sizeof(Job) == 16);

// The eight warps' parts of a tile, two columns in a number. Neighbouring rows turn their columns by four, so that the threads that
// read them together ask eight banks and not four.
struct Parts {
  float2 of[Warps][Rows][16];
  __device__ __forceinline__ static int turned(int row, int pair) { return pair ^ ((row & 1) * 2); }
  __device__ __forceinline__ void put(int part, const Tile& t, int rows) {
    const int lane = threadIdx.x & 31;
    const float2 v[4] = {{t.v0, t.v1}, {t.v2, t.v3}, {t.v4, t.v5}, {t.v6, t.v7}};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int row = (lane & 1) + 2 * (i & 1) + (lane >> 4) * 4, pair = (lane & 12) + (lane & 2) / 2 + (i >> 1) * 2;
      if (row < rows) of[part][row][turned(row, pair)] = v[i];
    }
  }
  // All of them, added in their order.
  __device__ __forceinline__ float2 sum(int row, int pair) const {
    float2 v{};
#pragma unroll
    for (int k = 0; k < Warps; ++k) {
      const float2 q = of[k][row][turned(row, pair)];
      v.x += q.x, v.y += q.y;
    }
    return v;
  }
};

// A block's shared memory: what its warps give each other, and the jobs.
struct Hall {
  union {
    alignas(16) half2 in[Rows][Middle / 2];
    Parts parts;
  };
  Job jobs[1 + Routes];
  int task;
#ifdef HONEYPOT_CREW_SIX
  int exl_jobs, exl_ups;
#endif
};

__device__ __forceinline__ void store_once(void* to, float2 v) {
#ifdef HONEYPOT_KEEP_SIX
  __stcs(static_cast<unsigned*>(to), as_bits(__floats2half2_rn(v.x, v.y)));
#else
  *static_cast<unsigned*>(to) = as_bits(__floats2half2_rn(v.x, v.y));
#endif
}

// Eight codes of E2M1 as the high bytes of eight halves, before their scale.
__device__ __forceinline__ void eight(uint32_t codes, uint32_t* out) {
  const uint32_t evens = ((codes << 4) & 0x80808080u) | ((codes << 1) & 0x0e0e0e0eu), odds = (codes & 0x80808080u) | ((codes >> 3) & 0x0e0e0e0eu);
  out[0] = __byte_perm(evens, 0, 0x2404), out[1] = __byte_perm(odds, 0, 0x2404);
  out[2] = __byte_perm(evens, 0, 0x3414), out[3] = __byte_perm(odds, 0, 0x3414);
}

using Scale = uint2;  // twenty in a word (placed.cuh)

// Sixteen steps of the sum over the width: four times the tensor cores' four.
__device__ __forceinline__ void sixteen(Tile& sum, uint4 a, uint4 b, uint2 codes, half2 scale) {
  uint32_t w[8];
  eight(codes.x, w), eight(codes.y, w + 4);
#pragma unroll
  for (int i = 0; i < 8; ++i) w[i] = as_bits(__hmul2(as_halves(w[i]), scale));
  sum.add_row_column(make_uint2(a.x, a.y), make_uint2(w[0], w[1]));
  sum.add_row_column(make_uint2(a.z, a.w), make_uint2(w[2], w[3]));
  sum.add_row_column(make_uint2(b.x, b.y), make_uint2(w[4], w[5]));
  sum.add_row_column(make_uint2(b.z, b.w), make_uint2(w[6], w[7]));
}
__device__ __forceinline__ void thirty_two(Tile& sum, const uint4 (&in)[4], const uint32_t (&w)[16]) {
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    sum.add_row_column(make_uint2(in[j].x, in[j].y), make_uint2(w[4 * j], w[4 * j + 1]));
    sum.add_row_column(make_uint2(in[j].z, in[j].w), make_uint2(w[4 * j + 2], w[4 * j + 3]));
  }
}

// The thread's own number, read again: what hangs on it is then worked out where it is used and not kept through all tasks, for which there
// are no registers.
__device__ __forceinline__ int self() {
  int t;
  asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t));
  return t;
}

// Which line of a tile's left side a lane feeds.
__device__ __forceinline__ int line_of(int lane) { return (lane & 3) + (lane >> 4) * 4; }

// A warp's part of a tile of a chosen expert's gate and up, one matrix of 1,152 columns: 640 of the 5,120 places.
__device__ __forceinline__ Tile routed_up(const auto& a, const Job& job, int tile) {
  constexpr int Groups = Hidden / 16;
  const int t = self(), lane = t & 31, warp = t >> 5;
#ifdef HONEYPOT_KEEP_SIX
  const uint2* codes;
  const Scale* scales;
  uint8_t* save = nullptr;
  int expert = job.expert;
#ifdef HONEYPOT_CREW_SIX
  if constexpr (std::is_same_v<decltype(a), const experts_crew_six_t&>) {
    const int place = placed::slot(a, expert);
    placed::planes<false>(a, place >= 0 ? place : 0, codes, scales), expert = 0;
  } else
#endif
  {
    codes = at<uint2>(a.up);
    scales = at<Scale>(a.up_scale);
    if constexpr (std::is_same_v<decltype(a), const experts_placed_six_t&>) {
      const int place = placed::slot(a, expert);
      if (place >= 0) placed::planes<false>(a, place, codes, scales), expert = 0;
      else save = placed::carry(a, job.first);
    }
    if constexpr (std::is_same_v<decltype(a), const experts_host_six_t&>) {
      const int place = placed::slot(a, expert);
      if (place >= 0) placed::planes<false>(a, place, codes, scales), expert = 0;
    }
  }
#else
  const uint2* codes = at<uint2>(a.up);
  const Scale* scales = at<Scale>(a.up_scale);
  int expert = job.expert;
#endif
  const int n = expert * Ups + tile;
  codes += (n * Groups + warp * 40) * 32 + lane;
  const uint4* x = at<uint4>(a.hidden) + job.row_of(line_of(lane)) * (Hidden / 8) + warp * 80;
  Tile sum;
  sum.clear();
  const uint2 word = __ldcs(scales + (n * placed::GateStretches + warp) * 32 + lane);
  const placed::Scales twenty(word, 0);
#ifdef HONEYPOT_KEEP_SIX
  if (!save) {
#endif
#pragma unroll 4
    for (int j = 0; j < 20; ++j) {
      uint2 v[2];
      uint4 in[4];
#pragma unroll
      for (int i = 0; i < 2; ++i) v[i] = __ldcs(codes + j * 64 + i * 32);
#pragma unroll
      for (int i = 0; i < 4; ++i) in[i] = x[4 * j + i];
      const half2 sc = as_halves(twenty[j]);
      sixteen(sum, in[0], in[1], v[0], sc);
      sixteen(sum, in[2], in[3], v[1], sc);
    }
#ifdef HONEYPOT_KEEP_SIX
  } else {
    reinterpret_cast<uint2*>(save + placed::Gate)[(tile * placed::GateStretches + warp) * 32 + lane] = word;
#pragma unroll 1
    for (int j = 0; j < 20; ++j) {
      uint2 v[2];
      uint4 in[4];
#pragma unroll
      for (int i = 0; i < 2; ++i) v[i] = __ldcs(codes + j * 64 + i * 32);
      placed::retain(save, tile * Groups + warp * 40 + j * 2, lane, v);
#pragma unroll
      for (int i = 0; i < 4; ++i) in[i] = x[4 * j + i];
      const half2 sc = as_halves(twenty[j]);
      sixteen(sum, in[0], in[1], v[0], sc);
      sixteen(sum, in[2], in[3], v[1], sc);
    }
  }
#endif
  return sum;
}

// A warp's part of a tile of the shared expert's gate or up, in five bits. Either half of the width has eight chains, and a chain has every
// eighth group of 128 places; the halves are added last. A warp has a chain of the lower half, then one of the upper, the chains of the
// upper from behind: five groups for each warp.
struct Halves {
  Tile lower, upper;
};
__device__ __forceinline__ Halves shared_up(const auto& a, int tile) {
  constexpr int Groups = Hidden / 128, Half = Groups / 2, Own = Groups / Warps;
  const int t = self(), lane = t & 31, warp = t >> 5, second = tile >= Ups / 2;
  const five::Plane plane{at<uint4>(second ? a.codes1 : a.codes0), at<uint4>(second ? a.high1 : a.high0), at<uint4>(second ? a.scale1 : a.scale0)};
  const uint4* x = at<uint4>(a.hidden) + min(line_of(lane), a.rows - 1) * (Hidden / 8);
  const int from = (tile - second * (Ups / 2)) * Groups, lower = warp < 4 ? 3 : 2;
  const auto group_of = [&](int k) { return k < lower ? warp + 8 * k : Half + 7 - warp + 8 * (k - lower); };
  // Half a group is on its way while one is multiplied; whole ones would need more registers than there are.
  uint4 code[2], high{}, scale{}, next[2]{}, next_high{}, next_scale{};
  const auto ask = [&](int half) {
    const int group = from + group_of(half / 2);
#pragma unroll
    for (int i = 0; i < 2; ++i) next[i] = __ldcs(plane.codes + (group * 4 + (half & 1) * 2 + i) * 32 + lane);
    if (!(half & 1)) next_high = __ldcs(plane.high + group * 32 + lane), next_scale = __ldcs(plane.scale + group * 32 + lane);
  };
  Tile sum, below;
  sum.clear(), below.clear();
  ask(0);
#pragma unroll 1
  for (int half = 0; half < 2 * Own; ++half) {
    if (half == 2 * lower) below = sum, sum.clear();
    code[0] = next[0], code[1] = next[1];
    if (half & 1) high.x = high.z, high.y = high.w, scale.x = scale.z, scale.y = scale.w;
    else high = next_high, scale = next_scale;
    if (half + 1 < 2 * Own) ask(half + 1);
    const uint4* place = x + group_of(half / 2) * 16 + (half & 1) * 8;
#pragma unroll
    for (int step = 0; step < 2; ++step) {
      uint4 in[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) in[j] = place[4 * step + j];
      uint32_t w[16];
      five::unpack(code[step], step ? high.y : high.x, step ? scale.y : scale.x, w);
      thirty_two(sum, in, w);
    }
  }
  return {below, sum};
}

__device__ __forceinline__ float activated(float g, float u) {
  g = g > 10.f ? 10.f : g;
  u = u > 10.f ? 10.f : u;
  u = u < -10.f ? -10.f : u;
  return __fmul_rn(__fdiv_rn(g, __fadd_rn(1.f, expf(-g))), u);
}

// The 576 inputs of a third matrix's rows, made by its block from what the gates and ups have left. They are asked for before the weights,
// because loads come back in their order, and are ready before the first weights are. Of a row's 288 pairs a thread has its own; the last 32
// have a warp a row, and these come first.
struct Inputs {
  static constexpr int Pairs = Middle / 2, Rest = Pairs - Threads;
  half2 gate[1 + Rows]{}, up[1 + Rows]{};
  __device__ __forceinline__ static int row_of(int k) { return k ? k - 1 : threadIdx.x / Rest; }
  __device__ __forceinline__ static int pair_of(int k) { return k ? threadIdx.x : Threads + threadIdx.x % Rest; }
  __device__ __forceinline__ void ask(const half2* from, int rows) {
#pragma unroll
    for (int k = 0; k <= Rows; ++k)
      if (row_of(k) < rows) {
        const half2* one = from + row_of(k) * Middle + pair_of(k);
        gate[k] = one[0], up[k] = one[Pairs];
      }
  }
  __device__ __forceinline__ void put(half2 (&in)[Rows][Pairs], int rows) {
#pragma unroll 1
    for (int k = 0; k <= rows; ++k) {
      const float2 g = __half22float2(gate[0]), u = __half22float2(up[0]);
      if (row_of(k) < rows) in[row_of(k)][pair_of(k)] = __floats2half2_rn(activated(g.x, u.x), activated(g.y, u.y));
#pragma unroll
      for (int i = 1; i <= Rows; ++i) gate[i - 1] = gate[i], up[i - 1] = up[i];
    }
  }
};

// How many groups of sixteen inputs a third matrix has: all, or those that the cards compute of an expert that they share with the processor.
struct AllGroups {
  static constexpr int end = Middle / 16;
};
struct FirstGroups {
  int end;
};

// A chosen expert's third matrix, a tile for a warp. The order: the steps in eight sums of five, the last with a single step,
// then these one after the other. One text serves all eight. A sum's weights are asked for while the one before it is made.
template <bool Shares>
struct RoutedDown : std::conditional_t<Shares, FirstGroups, AllGroups> {
  static constexpr int Groups = Middle / 16, Steps = 5;
  const uint2* codes;
  uint2 word;  // all of a column's scales
#ifdef HONEYPOT_KEEP_SIX
  uint8_t* save;
  int base;
#endif
  struct Five {
    uint2 code[Steps];
  } held[2];
  __device__ __forceinline__ Five asked(int begin) const {
    Five f{};
    const uint2* from = codes + begin * 32;
    f.code[0] = __ldcs(from);
    if (begin + 1 < Groups) {
#pragma unroll
      for (int i = 1; i < Steps; ++i) f.code[i] = __ldcs(from + i * 32);
    }
#ifdef HONEYPOT_KEEP_SIX
    if (save) placed::retain_down(save, base + begin, threadIdx.x & 31, f.code, begin + 1 < Groups);
#endif
    return f;
  }
#ifdef HONEYPOT_KEEP_SIX
  __device__ __forceinline__ void ask(const auto& a, int expert, int tile, int first) {
#else
  __device__ __forceinline__ void ask(const auto& a, int expert, int tile) {
#endif
    const Scale* scales;
#ifdef HONEYPOT_KEEP_SIX
#ifdef HONEYPOT_CREW_SIX
    if constexpr (std::is_same_v<decltype(a), const experts_crew_six_t&>) {
      const int place = placed::slot(a, expert);
      placed::planes<true>(a, place >= 0 ? place : 0, codes, scales), expert = 0;
    } else
#endif
    {
      codes = at<uint2>(a.down);
      scales = at<Scale>(a.down_scale);
      const int place = placed::slot(a, expert);
      if (place >= 0) placed::planes<true>(a, place, codes, scales), expert = 0;
      else if constexpr (std::is_same_v<decltype(a), const experts_placed_six_t&>) save = placed::carry(a, first) + placed::GateBytes, base = tile * Groups;
    }
#else
    codes = at<uint2>(a.down);
    scales = at<Scale>(a.down_scale);
#endif
    const int lane = threadIdx.x & 31, n = expert * (Hidden / Panel) + tile;
    codes += n * Groups * 32 + lane;
    word = __ldcs(scales + n * 32 + lane);
#ifdef HONEYPOT_KEEP_SIX
    if (save) reinterpret_cast<uint2*>(save + placed::Down)[tile * 32 + lane] = word;
#endif
    held[0] = asked(0), held[1] = asked(Steps);
  }
  __device__ __forceinline__ Tile sum(const uint4* in) {
    Tile sum;
    sum.clear();
#pragma unroll 1
    for (int begin = 0; begin < this->end; begin += Steps) {
      const placed::Scales scale(word, begin / 2);
      const half2 first = as_halves(scale[0]), second = as_halves(scale[1]), third = as_halves(scale[2]);
      const auto step = [&](Tile& t, int i, half2 scale) { sixteen(t, in[2 * (begin + i)], in[2 * (begin + i) + 1], held[0].code[i], scale); };
      const bool odd = begin % 2;
      Tile part;
      part.clear();
      step(part, 0, first);
      if (begin + 1 < Groups) step(part, 1, odd ? second : first), step(part, 2, second), step(part, 3, odd ? third : second), step(part, 4, third);
      sum.add(part);
      held[0] = held[1];
      if (begin + 2 * Steps < this->end) held[1] = asked(begin + 2 * Steps);
    }
    return sum;
  }
};

// Five bits that become FP32 before they are halves: step x 2^130 and offset lie in FP32. Places 6 w to 6 w + 5 are in word w from bit 2
// on, five bits each; places 30 and 31 in the words' lowest two bits. A code at bits 19 to 23 of a float IS the number code x 2^-130 (up to
// 2^-125 floats are evenly spaced), so one fused multiply-add gives code x step + offset, rounded once.
struct Codes {
  uint32_t word[5];
  float step, offset;
  __device__ __forceinline__ float weight(int place) const {
    uint32_t bits;
    if (place < 30) {
      const int from = 2 + 5 * (place % 6), left = 19 - from;
      bits = (left >= 0 ? word[place / 6] << (left >= 0 ? left : 0) : word[place / 6] >> (left < 0 ? -left : 0)) & 0xf80000u;
    } else if (place == 30) {
      bits = (word[0] & 3) << 19 | (word[1] & 3) << 21 | (word[2] & 1) << 23;
    } else {
      bits = (word[2] & 2) << 18 | (word[3] & 3) << 20 | (word[4] & 3) << 22;
    }
    return __fmaf_rn(__uint_as_float(bits), step, offset);
  }
};

// The shared expert's third matrix, a tile for a warp: one chain over the 576 places, three groups of 32 on their way.
struct SharedDown {
  static constexpr int Groups = Middle / 32, Ahead = 3;
  const uint4* low;
  const float2* step;
  const uint32_t* top;
  Codes held[Ahead];
  __device__ __forceinline__ Codes asked(int group) const {
    const uint4 l = __ldcs(low + group * 32);
    const float2 s = __ldcs(step + group * 32);
    return {{l.x, l.y, l.z, l.w, __ldcs(top + group * 32)}, s.x, s.y};
  }
  __device__ __forceinline__ void ask(const auto& a, int tile) {
    const int place = tile * Groups * 32 + (threadIdx.x & 31);
    low = at<uint4>(a.low) + place, step = at<float2>(a.step) + place, top = at<uint32_t>(a.top) + place;
#pragma unroll
    for (int i = 0; i < Ahead; ++i) held[i] = asked(i);
  }
  __device__ __forceinline__ Tile sum(const uint4* in) {
    Tile sum;
    sum.clear();
#pragma unroll 1
    for (int group = 0; group < Groups; ++group) {
      uint32_t w[16];
#pragma unroll
      for (int k = 0; k < 16; ++k) w[k] = as_bits(__floats2half2_rn(held[0].weight(2 * k), held[0].weight(2 * k + 1)));
#pragma unroll
      for (int i = 1; i < Ahead; ++i) held[i - 1] = held[i];
      if (group + Ahead < Groups) held[Ahead - 1] = asked(group + Ahead);
      const uint4* four = in + 4 * group;
      thirty_two(sum, {four[0], four[1], four[2], four[3]}, w);
    }
    return sum;
  }
};

constexpr unsigned Fault = 21;  // of a wait that does not end

constexpr int Fifths = 5, Set = 128, Sets = Threads / Set, Scored = Experts * Fifths / Crew, Line = Hidden / 8;  // Set: the threads of a fifth of an expert's places
constexpr int Thirds = 3, Own = Experts / Thirds / 32;
constexpr int Choices = Crew;
constexpr int Ahead = 2;  // so many experts' weights a thread has asked for and not used
static_assert(Scored == 12 && Fifths * Set * 8 == Hidden && Warps >= Thirds && Warps >= Rows);
// The counts in `work`: the next task, the gates and ups of each job that are done, and then:
enum { Ups0 = 1, Scores = 1 + 1 + Routes, Choice, Plan, Through, Counts };
static_assert(Counts <= 64);

// Wait with a brief sleep between relaxed polls so 100 waiting blocks do not saturate one L2 slice.
__device__ __forceinline__ void until_pause(const unsigned* count, unsigned wanted, void* status, unsigned fault) {
  uint64_t end = 0;
  for (unsigned looks = 1;; ++looks) {
    unsigned there;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(there) : "l"(count) : "memory");
    if (there >= wanted) {
      asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(there) : "l"(count) : "memory");
      return;
    }
    __nanosleep(32);
    if (looks & 63) continue;
    uint64_t now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    if (!end) end = now + Patience;
    if (now > end) {
      atomicCAS(static_cast<unsigned*>(status), 0u, fault);
      return;
    }
  }
}

// Six rows of a warp's chains, joined 16 8 4 2 1 apart. Two rows at a time a lane keeps the one that its number names, so that eight
// shuffles do for thirty. Lane 4 (row / 4) + 8 (row / 2 % 2) + 16 (row % 2) has the sum of `row`.
__device__ __forceinline__ float joined(const float (&d)[Rows], int lane) {
  float s[Rows / 2];
#pragma unroll
  for (int k = 0; k < Rows / 2; ++k) {
    const float keep = lane & 16 ? d[2 * k + 1] : d[2 * k], give = lane & 16 ? d[2 * k] : d[2 * k + 1];
    s[k] = __fadd_rn(keep, __shfl_xor_sync(~0u, give, 16));
  }
  const float keep = lane & 8 ? s[1] : s[0], give = lane & 8 ? s[0] : s[1];
  const float low = __fadd_rn(keep, __shfl_xor_sync(~0u, give, 8)), high = __fadd_rn(s[2], __shfl_xor_sync(~0u, s[2], 8));
  float t = __fadd_rn(lane & 4 ? high : low, __shfl_xor_sync(~0u, lane & 4 ? low : high, 4));
  t = __fadd_rn(t, __shfl_xor_sync(~0u, t, 2));
  return __fadd_rn(t, __shfl_xor_sync(~0u, t, 1));
}

struct Found {
  int order, expert;
};
// What a block has in its shared memory while it does one of the steps before the experts.
union Before {
  float sums[Scored][Rows][Set / 32];
  struct {
    float score[Experts];
    Found list[Thirds][Picks];
    float best[Picks];
    int expert[Picks];
    bool last;
  } choosing;
  struct {
    int key[Routes], sorted[Routes];
  } plan;
#ifdef HONEYPOT_KEEP_SIX
  struct {
    int key[Routes], sorted[Routes], tiles[Routes], leads[Warps][Routes], routes_left;
  } host_plan;
#endif
};
static_assert(sizeof(Before) <= sizeof(Parts));

// A fifth of twelve experts' sums for all rows. A thread has a chain of eight places, and six experts one after the other. It asks for the
// weights of the expert after the next one only when it begins with one: with all of them asked for at once the program's own next lines
// would wait behind 4 MB of weights.
__device__ __forceinline__ void score(const auto& a, float (&sums)[Scored][Rows][Set / 32], int task) {
  constexpr int Per = Scored / Sets, Chain = 8;
  const int t = threadIdx.x, lane = t & 31, set = t / Set, place = t % Set, fifth = task / (Crew / Fifths), first = task % (Crew / Fifths) * Scored;
  const uint4* from = at<uint4>(a.hidden) + fifth * Set + place;
  const uint4* w = at<uint4>(a.router) + (first + set) * Line + fifth * Set + place;
  uint4 v[Rows], b[Ahead];
#pragma unroll
  for (int r = 0; r < Rows; ++r) v[r] = from[min(r, a.rows - 1) * Line];  // a missing row is the last one again
#pragma unroll
  for (int e = 0; e < Ahead; ++e) b[e] = __ldcs(w + e * Sets * Line);
  float value[Rows][Chain];
#pragma unroll
  for (int r = 0; r < Rows; ++r)
#pragma unroll
    for (int i = 0; i < Chain; ++i) value[r][i] = __half2float(reinterpret_cast<const half*>(&v[r])[i]);
  const int row = lane >> 4 | (lane >> 3 & 1) << 1 | (lane >> 2 & 1) << 2;  // the row whose sum this lane ends with; 6 and 7 are 4 and 5 again
  const bool keeps = !(lane & 3) && row < Rows;
#pragma unroll 1
  for (int e = 0; e < Per; ++e) {
    const uint4 weight4 = b[0];
#pragma unroll
    for (int i = 0; i + 1 < Ahead; ++i) b[i] = b[i + 1];
    if (e + Ahead < Per) b[Ahead - 1] = __ldcs(w + (e + Ahead) * Sets * Line);
    float dot[Rows] = {};
#pragma unroll
    for (int i = 0; i < Chain; ++i) {
      const unsigned two = reinterpret_cast<const unsigned*>(&weight4)[i / 2];
      const float weight = __uint_as_float(i & 1 ? two & 0xffff0000u : two << 16);
#pragma unroll
      for (int r = 0; r < Rows; ++r) dot[r] = fmaf(value[r][i], weight, dot[r]);
    }
    const float sum = joined(dot, lane);
    if (keeps) sums[set + e * Sets][row][place >> 5] = sum;
  }
  __syncthreads();
  if (const int slot = t / Rows, r = t % Rows; slot < Scored) {
    const float4 q = *reinterpret_cast<const float4*>(sums[slot][r]);
    static_cast<float*>(a.scores)[(fifth * Rows + r) * Experts + first + slot] = __fadd_rn(__fadd_rn(q.x, q.z), __fadd_rn(q.y, q.w));
  }
}

// Branchless exact score_of for a single survivor. Same instructions and bits as score_of.
__device__ __forceinline__ float score_of_exact(float g) {
  float ex;
  asm("ex2.approx.f32 %0,%1;" : "=f"(ex) : "f"(__fmul_rn(fminf(g, 20.f), __uint_as_float(0x3fb8aa3bu))));
  float s = g > 20.f ? g : logf(__fadd_rn(1.f, ex));
  asm("sqrt.approx.ftz.f32 %0,%1;" : "=f"(s) : "f"(s));
  return s;
}

// One block chooses the exact six best experts for one row using 3 warps (4 experts/lane), same bits as base.
__device__ __forceinline__ void choose_one(const auto& a, decltype(Before::choosing)& in, int row) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int first = warp * (Experts / Thirds) + lane * Own;
  if (warp < Thirds) {
    const float4 bias = *reinterpret_cast<const float4*>(at<float>(a.bias) + first);
    float4 part[Fifths];
#pragma unroll
    for (int f = 0; f < Fifths; ++f) part[f] = *reinterpret_cast<const float4*>(at<float>(a.scores) + (f * Rows + row) * Experts + first);
    int order[Own], at_[Own];
#pragma unroll
    for (int i = 0; i < Own; ++i) {
      float total = 0.f;
#pragma unroll
      for (int f = 0; f < Fifths; ++f) total = __fadd_rn(total, reinterpret_cast<const float*>(&part[f])[i]);
      const float s = score_of_exact(total);
      const int o = __float_as_int(__fadd_rn(s, reinterpret_cast<const float*>(&bias)[i]));
      order[i] = o >= 0 ? o : o ^ INT_MAX, at_[i] = first + i;
      in.score[first + i] = s;
    }
#pragma unroll
    for (int step = 0; step < Own; ++step)
#pragma unroll
      for (int i = step & 1; i + 1 < Own; i += 2) {
        const bool up = order[i + 1] > order[i];
        const int o = order[i], p = at_[i];
        order[i] = up ? order[i + 1] : o, at_[i] = up ? at_[i + 1] : p;
        order[i + 1] = up ? o : order[i + 1], at_[i + 1] = up ? p : at_[i + 1];
      }
#pragma unroll 1
    for (int j = 0; j < Picks; ++j) {
      int most = order[0];
#pragma unroll
      for (int d = 16; d; d /= 2) most = max(most, __shfl_xor_sync(~0u, most, d));
      const int who = __ffs(__ballot_sync(~0u, order[0] == most)) - 1;
      const int expert = __shfl_sync(~0u, at_[0], who);
      if (!lane) in.list[warp][j] = {most, expert};
      const bool mine = lane == who;
#pragma unroll
      for (int i = 0; i + 1 < Own; ++i) order[i] = mine ? order[i + 1] : order[i], at_[i] = mine ? at_[i + 1] : at_[i];
      order[Own - 1] = mine ? INT_MIN : order[Own - 1];
    }
  }
  __syncthreads();
  if (warp < Thirds && lane < Picks) {
    const Found own = in.list[warp][lane];
    int place = lane;
#pragma unroll
    for (int other = 1; other < Thirds; ++other) {
      const int p = (warp + other) % Thirds, tie = p < warp;
#pragma unroll
      for (int j = 0; j < Picks; ++j) {
        const int o = in.list[p][j].order;
        place += o > own.order || (tie && o == own.order);
      }
    }
    if (place < Picks) in.best[place] = in.score[own.expert], in.expert[place] = own.expert;
  }
  __syncthreads();
  if (!warp && lane < Picks) {
    const float* c = in.best;
    const float total = __fadd_rn(__fadd_rn(__fadd_rn(c[0], c[4]), c[2]), __fadd_rn(__fadd_rn(c[1], c[5]), c[3]));
    const float mine = c[lane], below = __fadd_rn(total, 1e-20f);
    float part;
    asm("div.full.f32 %0,%1,%2;" : "=f"(part) : "f"(mine), "f"(below));
    static_cast<float*>(a.weights)[row * Picks + lane] = __fmul_rn(part, 1.5f);
    static_cast<int*>(a.ids)[row * Picks + lane] = in.expert[lane];
  }
  __syncthreads();
}

// Last chooser builds the sorted Job table, putting cold misses (placed_six) then multi-row jobs first while
// preserving `job.first` (expert-id rank) for `keep.cu` / `carried`.
__device__ __forceinline__ void plan_fast(const auto& a, decltype(Before::plan)& in) {
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  int routes = a.rows * Picks;
#ifdef HONEYPOT_CREW_SIX
  if constexpr (std::is_same_v<decltype(a), const experts_crew_six_t&>) {
    const int id = t < routes ? static_cast<const volatile int*>(a.ids)[t] : Experts;
    const bool bad_id = t < routes && static_cast<unsigned>(id) >= static_cast<unsigned>(Experts);
    if (bad_id) atomicCAS(static_cast<unsigned*>(a.status), 0u, crew_exl3::FaultBadExpert);
    const bool skip = t < routes && (bad_id || placed::slot(a, id) < 0);
    if (t < Routes) in.key[t] = ((t >= routes || skip ? Experts : id) << 6) + t;
    routes -= __syncthreads_count(skip);
  } else
#endif
  if (t < Routes) in.key[t] = ((t < routes ? static_cast<const volatile int*>(a.ids)[t] : Experts) << 6) + t;
  __syncthreads();
  const int k = in.key[lane], h = lane < Routes - 32 ? in.key[32 + lane] : INT_MAX;
#pragma unroll 1
  for (int i = 0; i < Routes; i += Warps) {
    const int v = in.key[min(i + warp, Routes - 1)];
    const int place = __popc(__ballot_sync(~0u, k < v)) + __popc(__ballot_sync(~0u, h < v));
    if (!lane) in.sorted[place] = v;
  }
  __syncthreads();
  if (t < 64) {
    const auto begins = [&](int p) { return p < routes && (!p || in.sorted[p - 1] >> 6 != in.sorted[p] >> 6); };
    const unsigned low = __ballot_sync(~0u, begins(lane)), high = __ballot_sync(~0u, begins(lane + 32));
    const uint64_t begin = uint64_t(high) << 32 | low;
    const auto is_miss = [&](int p) {
      if (!(begin >> p & 1)) return false;
#ifdef HONEYPOT_KEEP_SIX
      if constexpr (std::is_same_v<decltype(a), const experts_placed_six_t&>) {
        return placed::slot(a, in.sorted[p] >> 6) < 0;
      }
#endif
      return false;
    };
    const uint64_t miss = uint64_t(__ballot_sync(~0u, is_miss(lane + 32))) << 32 | __ballot_sync(~0u, is_miss(lane));
    const uint64_t rest = begin & ~miss;
    const auto is_multi = [&](int p) {
      if (!(rest >> p & 1)) return false;
      const uint64_t b = begin >> p >> 1;
      return (b ? __ffsll(b) : routes - p) > 1;
    };
    const uint64_t multi = uint64_t(__ballot_sync(~0u, is_multi(lane + 32))) << 32 | __ballot_sync(~0u, is_multi(lane));
    const uint64_t single = rest & ~multi;
    const int n_miss = __popcll(miss), n_multi = __popcll(multi);
    Job job{};
    job.jobs = 1 + __popcll(begin);
    if (begin >> t & 1) {
      const uint64_t behind = begin >> t >> 1;
      job.expert = in.sorted[t] >> 6, job.first = t, job.rows = behind ? __ffsll(behind) : routes - t;
#pragma unroll 1
      for (int i = 0; i < job.rows; ++i) {
        const int route = in.sorted[t + i] & 63;
        job.row |= route / Picks << 4 * i, job.pick |= route % Picks << 4 * i;
      }
      const uint64_t mask = (uint64_t(1) << t) - 1;
      const int slot = (miss >> t & 1) ? (1 + __popcll(miss & mask))
                     : (multi >> t & 1) ? (1 + n_miss + __popcll(multi & mask))
                                        : (1 + n_miss + n_multi + __popcll(single & mask));
      static_cast<Job*>(a.jobs)[slot] = job;
    }
    if (!t) job = {0, Routes, uint8_t(a.rows), 0x543210, 0, 1 + __popcll(begin)}, *static_cast<Job*>(a.jobs) = job;
  }
  __syncthreads();
#ifdef HONEYPOT_CREW_SIX
  if constexpr (std::is_same_v<decltype(a), const experts_crew_six_t&>) crew_exl3::plan_exl3(a, &in);
#endif
}

#if defined(HONEYPOT_KEEP_SIX) && !defined(HONEYPOT_CREW_SIX)
// Last chooser block divides misses, posts the host request, and builds the sorted Job table for experts_host_six_t.
__device__ __forceinline__ void host_plan(const experts_host_six_t& a, decltype(Before::host_plan)& in) {
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  constexpr int Kind = 512;
  const int routes0 = a.rows * Picks;
  const int* const pl = at<int>(a.places);
  const bool v0 = lane < routes0;
  const int id0 = v0 ? static_cast<const volatile int*>(a.ids)[lane] : Experts;
  const int raw0 = v0 ? pl[id0] : 0;
  const bool bad0 = v0 && (raw0 < -1 || raw0 >= a.slots);
  if (!warp && bad0) atomicCAS(static_cast<unsigned*>(a.status), 0u, placed::BadPlacement);
  const bool miss0 = v0 && (bad0 || raw0 < 0);

  const bool v1 = lane < 4 && (32 + lane) < routes0;
  const int id1 = v1 ? static_cast<const volatile int*>(a.ids)[32 + lane] : Experts;
  const int raw1 = v1 ? pl[id1] : 0;
  const bool bad1 = v1 && (raw1 < -1 || raw1 >= a.slots);
  if (!warp && bad1) atomicCAS(static_cast<unsigned*>(a.status), 0u, placed::BadPlacement);
  const bool miss1 = v1 && (bad1 || raw1 < 0);

  const unsigned miss_low = __ballot_sync(~0u, miss0);
  const unsigned miss_hi = __ballot_sync(~0u, miss1);
  int tiles0 = 0, tiles1 = 0;
  bool leads0 = false, leads1 = false;
  if (miss_low | miss_hi) {
    const int n0 = miss0 ? id0 : -1 - lane;
    const int n1 = miss1 ? id1 : -33 - lane;
    const unsigned m0_low = __match_any_sync(~0u, n0);
    int rows0 = __popc(m0_low);
    const int first0 = __ffs(m0_low) - 1;
    unsigned m1_low = 0;
    int rows1 = 0, tail_first = 35;
#pragma unroll 1
    for (int j = 0; j < 4; ++j) {
      const int nj = __shfl_sync(~0u, n1, j);
      rows0 += n0 == nj;
      const unsigned mj = __ballot_sync(~0u, n0 == nj);
      if (lane == j) m1_low = mj;
      if (n1 == nj) {
        ++rows1;
        if (32 + j < tail_first) tail_first = 32 + j;
      }
    }
    leads0 = miss0 && first0 == lane;
    const int lv0 = leads0 ? rows0 * 64 + (63 - lane) : 0;
    const int first1 = m1_low ? __ffs(m1_low) - 1 : tail_first;
    leads1 = miss1 && first1 == 32 + lane;
    const int lv1 = leads1 ? rows1 * 64 + (31 - lane) : 0;

    const unsigned lead_mask0 = __ballot_sync(~0u, leads0);
    const unsigned lead_mask1 = __ballot_sync(~0u, leads1);
    const int exp0 = __popc(lead_mask0);
    const int experts = exp0 + __popc(lead_mask1);
    const int total_routes = __popc(miss_low) + __popc(miss_hi);

    int* const lv_buf = in.leads[warp];
    if (leads0) lv_buf[__popc(lead_mask0 & ((1u << lane) - 1))] = lv0;
    if (leads1) lv_buf[exp0 + __popc(lead_mask1 & ((1u << lane) - 1))] = lv1;
    __syncwarp();

    const int mine0 = __shfl_sync(~0u, lv0, first0);
    const int lv_from_low = __shfl_sync(~0u, lv0, first1 & 31);
    const int lv_from_hi = __shfl_sync(~0u, lv1, first1 & 3);
    const int mine1 = first1 < 32 ? lv_from_low : lv_from_hi;

    int before0 = 0, before1 = 0;
#pragma unroll 1
    for (int u = 0; u < experts; ++u) {
      const int v = lv_buf[u];
      before0 += v > mine0;
      before1 += v > mine1;
    }
    const int share = at<unsigned char>(a.shares)[host_experts::kind_of(experts, total_routes)];
    const int base = share * experts / 4;
    auto calc_tiles = [&](int before) {
      const int own = base - host_experts::Tiles * before;
      return own >= host_experts::Tiles - 1 ? host_experts::Tiles : own < 3 ? 0 : (own + 2) / 5 * 5;
    };
    tiles0 = miss0 ? calc_tiles(before0) : 0;
    tiles1 = miss1 ? calc_tiles(before1) : 0;
  }

  enum { Shared, Whole, Here, Left };
  const bool asks0 = miss0 && tiles0 < host_experts::Tiles;
  const bool asks1 = miss1 && tiles1 < host_experts::Tiles;
  const int kind0 = !v0 || (miss0 && !tiles0) ? Left : !miss0 ? Here : asks0 ? Shared : Whole;
  const int kind1 = !v1 || (miss1 && !tiles1) ? Left : !miss1 ? Here : asks1 ? Shared : Whole;

  const unsigned ask0 = asks0 ? unsigned(id0) | unsigned(tiles0) << host_experts::Shift : host_experts::Nothing;
  const unsigned ask1 = asks1 ? unsigned(id1) | unsigned(tiles1) << host_experts::Shift : host_experts::Nothing;
  const unsigned without0 = __ballot_sync(~0u, asks0 && !tiles0);
  const unsigned without1 = __ballot_sync(~0u, asks1 && !tiles1);
  const unsigned sent0 = __ballot_sync(~0u, asks0);
  const unsigned sent1 = __ballot_sync(~0u, asks1);
  const int whole = (__popc(__ballot_sync(~0u, kind0 == Whole && leads0)) + __popc(__ballot_sync(~0u, kind1 == Whole && leads1))) |
                    ((__popc(__ballot_sync(~0u, kind0 == Whole)) + __popc(__ballot_sync(~0u, kind1 == Whole))) << 8);
  const int left_cnt = __popc(__ballot_sync(~0u, v0 && kind0 == Left)) + __popc(__ballot_sync(~0u, v1 && kind1 == Left));

  if (!warp) {
    const unsigned turn = *at<unsigned>(a.turn);
    if (!a.rank && (sent0 | sent1)) {
      auto* slots = reinterpret_cast<volatile uint64_t*>(static_cast<unsigned*>(a.mail) + host_experts::Asks);
      const auto* wts = static_cast<const volatile unsigned*>(a.weights);
      const uint64_t h0 = v0 ? wts[lane] : 0u;
      slots[lane] = h0 << 32 | host_experts::There | ask0;
      if (lane <= 4) {
        const unsigned head_num = turn * 64u + unsigned(a.layer) + 1u;
        const uint64_t h1 = lane < 4 ? (v1 ? wts[32 + lane] : 0u) : head_num;
        const uint64_t lo1 = lane < 4 ? ask1 : (unsigned(a.layer) | unsigned(a.rows) << 6 | unsigned(whole) << 12);
        slots[32 + lane] = h1 << 32 | host_experts::There | lo1;
      }
    }

    if (!lane) *reinterpret_cast<uint4*>(a.asked) = make_uint4(without0, without1, sent0, sent1);
    if (!a.rank) {
      int* log = static_cast<int*>(a.mail) + host_experts::Log + (turn % 4 * 40 + a.layer) * Routes;
      log[lane] = host_experts::logged(id0, turn);
      if (lane < 4) log[32 + lane] = host_experts::logged(id1, turn);
    }

    in.key[lane] = ((kind0 * Kind + id0) << 6) + lane;
    in.tiles[lane] = miss0 ? tiles0 : host_experts::Tiles;
    if (lane < 4) {
      in.key[32 + lane] = ((kind1 * Kind + id1) << 6) + (32 + lane);
      in.tiles[32 + lane] = miss1 ? tiles1 : host_experts::Tiles;
    }
    if (!lane) in.routes_left = routes0 - left_cnt;
  }
  __syncthreads();

  const int routes = in.routes_left;
  const int k = in.key[lane], h = lane < Routes - 32 ? in.key[32 + lane] : INT_MAX;
#pragma unroll 1
  for (int i = 0; i < Routes; i += Warps) {
    const int v = in.key[min(i + warp, Routes - 1)];
    const int place = __popc(__ballot_sync(~0u, k < v)) + __popc(__ballot_sync(~0u, h < v));
    if (!lane) in.sorted[place] = v;
  }
  __syncthreads();
  if (t < 64) {
    const auto begins = [&](int p) { return p < routes && (!p || in.sorted[p - 1] >> 6 != in.sorted[p] >> 6); };
    const unsigned low = __ballot_sync(~0u, begins(lane)), high = __ballot_sync(~0u, begins(lane + 32));
    const uint64_t begin = uint64_t(high) << 32 | low;
    Job job{};
    job.jobs = 1 + __popcll(begin);
    if (begin >> t & 1) {
      const uint64_t behind = begin >> t >> 1;
      job.expert = (in.sorted[t] >> 6) & (Kind - 1), job.first = t, job.rows = behind ? __ffsll(behind) : routes - t;
      job.jobs = in.tiles[in.sorted[t] & 63];
#pragma unroll 1
      for (int i = 0; i < job.rows; ++i) {
        const int route = in.sorted[t + i] & 63;
        job.row |= route / Picks << 4 * i, job.pick |= route % Picks << 4 * i;
      }
      static_cast<Job*>(a.jobs)[1 + __popcll(begin & ((uint64_t(1) << t) - 1))] = job;
    }
    if (!t) job = {0, Routes, uint8_t(a.rows), 0x543210, 0, 1 + __popcll(begin)}, *static_cast<Job*>(a.jobs) = job;
  }
}
#endif

template<class A>
__global__ void __launch_bounds__(Threads, Crew / 80) moe(const __grid_constant__ A a) {
  __shared__ Hall hall;
  Before& before = *reinterpret_cast<Before*>(&hall.parts);
  const int t = threadIdx.x, lane = t & 31;
  unsigned* const work = static_cast<unsigned*>(a.work);
  int task = blockIdx.x;
  unsigned next = 0;
  const auto take = [&] {  // asked for when a task begins, wanted when it is done
    if (!t) next = Crew + atomicAdd(work, 1u);
  };
  const auto turn = [&](int count) {  // count: the one that this task adds to
    __syncthreads();
    if (!t) {
      if (count) add_after(work + count);
      hall.task = next;
    }
    __syncthreads();
    task = hall.task;
  };
  half2* const middle = static_cast<half2*>(a.middle);
  // The processor helps: then the first of the chosen experts may be one that the cards share with it, with fewer tasks for its gate and up.
#ifdef HONEYPOT_CREW_SIX
  constexpr bool Shares = !std::is_same_v<A, experts_six_moe_t> && !std::is_same_v<A, experts_placed_six_t> && !std::is_same_v<A, experts_crew_six_t>;
#else
  constexpr bool Shares = !std::is_same_v<A, experts_six_moe_t> && !std::is_same_v<A, experts_placed_six_t>;
#endif
#ifdef HONEYPOT_KEEP_SIX
  constexpr bool HostOne = std::is_same_v<A, experts_host_six_t>;
#else
  constexpr bool HostOne = false;
#endif
  constexpr int MyLate = Choices + Rows;
  constexpr int MySharedUps = MyLate + 1;
  constexpr int MyChosen = MySharedUps + Ups;

  take();
  score(a, before.sums, task);
  if (!t) hall.jobs[0] = {0, Routes, uint8_t(a.rows), 0x543210, 0, 0};
  turn(Scores);
  // The shared expert's tasks and the chosen ones' go through the same text: a processor keeps 128 KB of it, and a layer's programs together
  // are not to take more.
  bool planned = false;
  int shdn = 0, ups = 0, all = 0;  // where SharedDown, the chosen experts' gates and ups end, and everything; known with the plan
  int lacks = 0;                   // so many tasks fewer has the first of them
  for (;;) {
    const bool routed = task >= MyChosen;
    if (routed && !planned) {
      if (!t) {
        if constexpr (HostOne) until(work + Plan, 1, a.status, Fault);
        else until_pause(work + Plan, 1, a.status, Fault);
      }
      __syncthreads();
      if (t <= Routes) hall.jobs[t] = at<Job>(a.jobs)[t];
#ifdef HONEYPOT_CREW_SIX
      if constexpr (std::is_same_v<A, experts_crew_six_t>) {
        if (!t) {
          const crew_exl3::Header* const hdr = crew_exl3::room_of(a).hdr;
          hall.exl_jobs = hdr->jobs;
          hall.exl_ups = hdr->up_tasks;
        }
      }
#endif
      __syncthreads();
      const int jobs = hall.jobs[0].jobs - 1;
      if constexpr (Shares) lacks = jobs ? Ups - 2 * hall.jobs[1].jobs : 0;
#ifdef HONEYPOT_CREW_SIX
      if constexpr (std::is_same_v<A, experts_crew_six_t>) {
        const int ej = hall.exl_jobs, eu = hall.exl_ups;
        ups = MyChosen + ej * crew_exl3::PrePerJob + jobs * Ups + eu;
        shdn = ups;
        all = shdn + Downs + jobs * Downs + ej * crew_exl3::DownsPerJob;
        planned = true;
      } else
#endif
      {
        const int ups_n = jobs * Ups - lacks;
        shdn = MyChosen + ups_n;
        ups = MyChosen + ups_n + Downs;
        all = ups + jobs * Downs;
        planned = true;
      }
    }
    if (routed && task >= all) break;
    take();
#ifdef HONEYPOT_CREW_SIX
    int crew_k = 0;
    bool crew_up = false, crew_shdn = false;
    if constexpr (std::is_same_v<A, experts_crew_six_t>) {
      if (routed) {
        const crew_exl3::Room room = crew_exl3::room_of(a);
        const int ej = hall.exl_jobs, eu = hall.exl_ups;
        const int up_base = MyChosen + ej * crew_exl3::PrePerJob;
        const int nat_up_base = up_base + eu;
        const int down_base = shdn + Downs;
        const int nat_down_base = down_base + ej * crew_exl3::DownsPerJob;
        int exl_kind = 0, exl_job = 0, exl_m = 0;
        if (task < up_base) {
          const int p = task - MyChosen;
          exl_kind = 1, exl_job = p / crew_exl3::PrePerJob, exl_m = p % crew_exl3::PrePerJob;
        } else if (task < nat_up_base) {
          exl_kind = 3;
          crew_exl3::find_up_job(room.hdr->up_off, ej, task - up_base, exl_job, exl_m);
        } else if (task < shdn) {
          crew_up = true, crew_k = task - nat_up_base;
        } else if (task < down_base) {
          crew_shdn = true, crew_k = task - shdn;
        } else if (task < nat_down_base) {
          const int d = task - down_base;
          exl_kind = 4, exl_job = d / crew_exl3::DownsPerJob, exl_m = d % crew_exl3::DownsPerJob;
        } else {
          crew_up = false, crew_k = task - nat_down_base;
        }
        if (exl_kind) {
          if (exl_kind == 1) crew_exl3::run_pre(a, room, exl_job, exl_m);
          else crew_exl3::run_product(a, room, exl_job, exl_m, exl_kind == 4, *reinterpret_cast<float (*)[2][6][128]>(&hall.parts));
          turn(0);
          continue;
        }
      }
    }
#endif
    int count = 0;
    const bool is_shdn =
#ifdef HONEYPOT_CREW_SIX
        std::is_same_v<A, experts_crew_six_t> ? crew_shdn :
#endif
        (routed && task >= shdn && task < shdn + Downs);
    if (task < MyLate) {
      const int row = task - Choices;
      if (row < a.rows) {
        if (!t) until(work + Scores, Crew, a.status, Fault);
        __syncthreads();
        choose_one(a, before.choosing, row);
        if (!t) before.choosing.last = count_up(work + Choice) == unsigned(a.rows - 1);
        __syncthreads();
        if (before.choosing.last) {
#if defined(HONEYPOT_KEEP_SIX) && !defined(HONEYPOT_CREW_SIX)
          if constexpr (HostOne) host_plan(a, before.host_plan);
          else plan_fast(a, before.plan);
#else
          plan_fast(a, before.plan);
#endif
          count = Plan;
        }
      }
    } else if (task == MyLate) {
#ifdef HONEYPOT_KEEP_SIX
      if constexpr (std::is_same_v<A, experts_host_six_t>) host_experts::rows_out(a);
#endif
      if (t < 32 * Rows) streams::coefficients(at<float>(a.sums), a.half, static_cast<float*>(a.pre), static_cast<float*>(a.mix), a.rows);
#ifdef HONEYPOT_CREW_SIX
    } else if (!routed || (!is_shdn && (std::is_same_v<A, experts_crew_six_t> ? crew_up : task < ups))) {
      int k = routed ? (std::is_same_v<A, experts_crew_six_t> ? crew_k : task - MyChosen - (task >= shdn + Downs ? Downs : 0)) : task - MySharedUps;
#else
    } else if (!routed || (!is_shdn && task < ups)) {
      int k = routed ? (task - MyChosen - (task >= shdn + Downs ? Downs : 0)) : (task - MySharedUps);
#endif
      if constexpr (Shares)
        if (routed && k >= Ups / 2 - lacks / 2) k += k < Ups - lacks ? lacks / 2 : lacks;  // past the tiles that are the processor's
      const int number = routed ? 1 + k / Ups : 0, tile = k % Ups;
      const Job job = hall.jobs[number];
      Halves sum{};
      if (routed) sum.lower = routed_up(a, job, tile);
      else sum = shared_up(a, tile);
      const int warp = t / 32, row = t / 16, pair = t % 16;
      float2 v{};
#pragma unroll 1
      for (int half = 0; half < (routed ? 1 : 2); ++half) {
        if (half) __syncthreads();
        hall.parts.put(half ? Warps - 1 - warp : warp, sum.lower, job.rows);
        sum.lower = sum.upper;
        __syncthreads();
        if (row >= job.rows) continue;
        const float2 q = hall.parts.sum(row, pair);
        v = half ? make_float2(v.x + q.x, v.y + q.y) : q;
      }
      if (row < job.rows) store_once(middle + (job.first + row) * Middle + tile * 16 + pair, v);
      count = Ups0 + number;
    } else {  // a third matrix, when all its gates and ups are there
      const bool do_routed = !is_shdn;
#ifdef HONEYPOT_CREW_SIX
      const int k = std::is_same_v<A, experts_crew_six_t> ? crew_k : (do_routed ? task - ups : task - shdn);
#else
      const int k = do_routed ? task - ups : task - shdn;
#endif
      const int number = do_routed ? 1 + k / Downs : 0, tile = k % Downs * Warps + t / 32;
      if (!t) until(work + Ups0 + number, number == 1 ? Ups - lacks : Ups, a.status, Fault);
      __syncthreads();
      const Job job = hall.jobs[number];
      Inputs inputs;
      inputs.ask(middle + job.first * Middle, job.rows);
      RoutedDown<Shares> chosen{};
      if constexpr (Shares) chosen.end = 2 * job.jobs;
      SharedDown shared{};
#ifdef HONEYPOT_KEEP_SIX
      if (do_routed) chosen.ask(a, job.expert, tile, job.first);
#else
      if (do_routed) chosen.ask(a, job.expert, tile);
#endif
      else shared.ask(a, tile);
      inputs.put(hall.in, job.rows);
      __syncthreads();
      const uint4* in = reinterpret_cast<const uint4*>(hall.in[min(line_of(lane), job.rows - 1)]);
      const Tile sum = do_routed ? chosen.sum(in) : shared.sum(in);
      const float2 v[4] = {{sum.v0, sum.v1}, {sum.v2, sum.v3}, {sum.v4, sum.v5}, {sum.v6, sum.v7}};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int row = (lane & 1) + 2 * (i & 1) + (lane >> 4) * 4, pair = (lane & 12) + (lane & 2) / 2 + (i >> 1) * 2;
        half2* const to = do_routed ? static_cast<half2*>(a.routes) + job.route_of(row) * (Hidden / 2) : static_cast<half2*>(a.shared) + row * (Hidden / 2);
        if (row < job.rows) store_once(to + tile * 16 + pair, v[i]);
      }
    }
    turn(count);
  }
  if (!t && count_up(work + Through) == Crew - 1) {  // the last one leaves the counts as they were
#pragma unroll 1
    for (int i = 0; i < Counts; ++i) work[i] = 0;
#ifdef HONEYPOT_KEEP_SIX
    if constexpr (std::is_same_v<A, experts_host_six_t>)
      if (at<unsigned>(a.asked)[2] | at<unsigned>(a.asked)[3])
        static_cast<volatile unsigned*>(a.mail)[host_experts::Here + a.rank] = host_experts::number(a.turn, a.layer);
#endif
  }
}

#ifdef HONEYPOT_CREW_SIX
}  // namespace
#include "crew_six.cuh"
#elif defined(HONEYPOT_KEEP_SIX)
}  // namespace
#include "placed_six.cuh"
#else
__global__ void __launch_bounds__(32 * Rows) balance(experts_six_balance_t a) {
  streams::coefficients(at<float>(a.sums), a.half, static_cast<float*>(a.pre), static_cast<float*>(a.mix), a.rows);
}

honeypot::Kernels brought(moe<experts_six_moe_t>, balance);
}  // namespace

int32_t experts_six_moe(const experts_six_moe_t* d, void* queue) { return honeypot::launch_together(__func__, moe<experts_six_moe_t>, Crew, Threads, *d, queue); }
int32_t experts_six_balance(const experts_six_balance_t* d, void* queue) { return honeypot::launch(__func__, balance, 1, 32 * Rows, *d, queue); }
#endif
