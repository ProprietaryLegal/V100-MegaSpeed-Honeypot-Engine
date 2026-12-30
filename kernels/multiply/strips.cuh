// SPDX-License-Identifier: Apache-2.0
// The rows of a round times a matrix whose weights take twelve or eight bits: up to sixteen rows, eight columns a warp. The same code runs inside and outside a walk.
//
// A block has eight strips beside each other, or four of the gate and the same four of up, and goes through their whole width. Its warps are at the same values of the rows at the same time. So
// they bring the rows together, 8 KB of them at a time, two such pieces before they are needed, and lay them down in shared memory. A strip a warp that brought rows for itself asked the
// second cache for two bytes of rows for each byte of eight weights at eight rows, more than that cache gives: the matrices then took twice as long as the card's memory needs for them.
//
// A card gives its matrices as fast as it can if about 2.5 MB of them are on their way.
#pragma once
#include "strip_order.cuh"
#include "eight.cuh"
#include "../common/tensor.cuh"
#include "../common/twelve.cuh"
#include "../common/warp.cuh"
#include "../include/multiply_doors.h"
#include <cuda_fp16.h>

namespace honeypot::strips {
constexpr int Blocks = 160, BlockStrips = 8;  // Blocks: that a card has room for, two on a processor
constexpr int WidestEight = 9984;             // a strip of eight bits
enum class Output : uint8_t { Linear, Gated };
struct Product {
  const uint4* codes;
  const half* input;
  int width, strips;
  uint16_t span, parting;  // see value_at
  Output output = Output::Linear;
  bool w8 = false, near = false;
  float gate = 0, up = 0;
};

// Eight strips each, of gate and up four of each.
__host__ __device__ constexpr int across(Output output) { return output == Output::Gated ? BlockStrips / 2 : BlockStrips; }
__host__ __device__ constexpr int ends(const Product& p) { return p.output == Output::Gated ? p.strips / 2 : p.strips; }  // strips with results
__host__ __device__ constexpr int tasks(const Product& p) { return (ends(p) + across(p.output) - 1) / across(p.output); }

#ifndef HONEYPOT_FEW
#define HONEYPOT_FEW 2400000
#endif
// Two units a warp are 2.5 MB on their way for all blocks. Where fewer work, or the units are small, two more a warp are brought to the second cache.
inline bool few(const Product& p) { return min(tasks(p), Blocks) * BlockStrips * (p.w8 ? 2048 : 3072) < HONEYPOT_FEW; }

template<class Door>
inline Product product(const Door& d, int columns) {
  Product p{static_cast<const uint4*>(d.codes), static_cast<const half*>(d.input),
            d.width, columns / 8, uint16_t(d.width / d.parts), uint16_t(parting(d.width / d.parts)), Output::Linear, eight(d)};
  p.near = few(p);
  return p;
}

inline Product gated(const multiply_twelve_silu_t& d) {
  auto p = product(d, 2 * d.columns);
  p.output = Output::Gated;
  p.gate = d.scale[0];
  p.up = d.scale[1];
  p.near = few(p);
  return p;
}

template<class Door>
inline bool valid(const Door& d) {
  return d.parts >= 4 && d.parts <= 16 && !(d.parts % 4) && !(d.width % (32 * d.parts)) && d.width >= 1024 &&
         !(d.columns % 8) && !(uintptr_t(d.codes) % 16) && !(uintptr_t(d.input) % 16) && !(eight(d) && d.width > WidestEight);
}

struct Results {
  half* out[4];
  float scale[4];
  int q, kv;
};

inline Results plain(const multiply_twelve_rows_t& d) {
  return {{static_cast<half*>(d.output)}, {d.scale}, d.columns, 0};
}

inline Results split(const multiply_twelve_split_t& d) {
  return {{static_cast<half*>(d.q), static_cast<half*>(d.gate), static_cast<half*>(d.k), static_cast<half*>(d.v)},
          {d.scale[0], d.scale[1], d.scale[2], d.scale[3]}, d.columns, d.kv_columns};
}

__device__ __forceinline__ void dot(Tile& sum, uint4 x, uint4 w) {
  sum.add_row_column(make_uint2(x.x, x.y), make_uint2(w.x, w.y));
  sum.add_row_column(make_uint2(x.z, x.w), make_uint2(w.z, w.w));
}

// Fold the four groups. After the first shuffle two groups already have
// the same answers and need only half of them for the second shuffle.
__device__ __forceinline__ float2 fold(const Tile& s, int lane) {
  const auto add = [](float x, int by) { return x + __shfl_xor_sync(0xffffffff, x, by); };
  const float a = add(s.v0, 4), b = add(s.v1, 4), c = add(s.v2, 4), d = add(s.v3, 4);
  const float e = add(s.v4, 4), f = add(s.v5, 4), g = add(s.v6, 4), h = add(s.v7, 4);
  const float i = add(lane & 4 ? c : a, 8), j = add(lane & 4 ? d : b, 8);
  const float k = add(lane & 4 ? g : e, 8), l = add(lane & 4 ? h : f, 8);
  return lane & 8 ? make_float2(k, l) : make_float2(i, j);
}

// The weights of a unit, 32 values of each of four groups: `Loads` times sixteen bytes a thread, then a quarter of them at a time, eight of a column. `scale`: for eight bits, in both halves.
// They have a value in every case: otherwise a walk keeps the registers through all its other steps.
struct Twelve {
  static constexpr int Loads = 3, Scales = 0;
  uint4 raw[Loads] = {};

  __device__ __forceinline__ uint4 part(int j, uint32_t) const {
    const uint4 a = raw[0], b = raw[1], c = raw[2];
    return j == 0 ? twelve::open(a.x, a.y, a.z) : j == 1 ? twelve::open(a.w, b.x, b.y) : j == 2 ? twelve::open(b.z, b.w, c.x) : twelve::open(c.y, c.z, c.w);
  }
};
struct Eight {
  static constexpr int Loads = 2, Scales = 1;  // behind the units of a strip lie sixteen bytes of scales for each of them
  uint4 raw[Loads] = {};

  __device__ __forceinline__ uint4 part(int j, uint32_t scale) const {
    const uint4 x = raw[j / 2];
    return j % 2 ? w8::open(x.z, x.w, as_halves(scale)) : w8::open(x.x, x.y, as_halves(scale));
  }
};

// `Tall`: so many times eight rows at most. What the steps read lies in a ring of three pieces; then what the warps have added up, and the scales of their strips.
template<int Tall>
struct alignas(16) Stage {
  static constexpr int Pieces = 3, Piece = 512, Steps = 4 / Tall;  // sixteen bytes of a piece, and steps
  uint4 rows[Pieces * Piece];                                      // see laid_at
  float2 sums[BlockStrips][Tall][32];
  uint4 scales[BlockStrips][WidestEight / 128];  // [strip][128 values], of eight columns
};

#ifndef HONEYPOT_NEAR
#define HONEYPOT_NEAR 2
#endif

// What a block of a program of its own is; a walk has the same in its steps.
struct Alone {
  int all;
  __device__ __forceinline__ int rows() const { return all; }
  __device__ __forceinline__ int block() const { return blockIdx.x; }
  __device__ __forceinline__ int blocks() const { return gridDim.x; }
};

// `wait()` returns when the rows may be read; the first codes are on their way by then. `save(row, column, sums)` gets two neighbouring columns; a warp has a line of 128 or 64 bytes of halves
// of each of its rows.
//
// The loop is short on purpose: a processor with two blocks has about 300 cycles for a unit when the memory gives all it can. And in a walk registers are short: so what `of` and `share` say is
// asked for again where it is needed, and not kept.
template<int Tall, class Codes, class Share, class Wait, class Save>
__device__ __forceinline__ void pass(const Product& of, Stage<Tall>& stage, const Share& share, const Wait& wait, const Save& save) {
  using S = Stage<Tall>;
  constexpr int Steps = S::Steps, Unit = Codes::Loads * 32, Near = HONEYPOT_NEAR;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const auto units = [&] { return of.width >> 7; };
  const auto even = [&] { return ((of.width >> 7) + 1) & ~1; };
  int task = share.block();
  if (task >= tasks(of)) return wait();
  // A warp without a strip of its own, in the last block of a matrix, takes the last one once more. What it gives is not saved.
  const auto strip_at = [&](int task) {
    const int wide = across(of.output), all = ends(of), strip = min(task * wide + warp % wide, all - 1) + warp / wide * all;
    return of.codes + strip_from(strip, units(), Unit, Codes::Scales) + lane;
  };
  struct Scales {
    uint4 of[Codes::Scales * ((WidestEight / 128 + 31) / 32) + !Codes::Scales];
  };
  const auto ask_scales = [&](const uint4* strip) {
    Scales x{};
#pragma unroll
    for (int k = 0; k < Codes::Scales * int(sizeof x / 16); ++k)
      if (k * 32 + lane < units()) x.of[k] = __ldg(strip + units() * Unit + k * 32);
    return x;
  };
  const auto lay_scales = [&](const Scales& x) {
#pragma unroll
    for (int k = 0; k < Codes::Scales * int(sizeof x / 16); ++k)
      if (k * 32 + lane < units()) stage.scales[warp][k * 32 + lane] = x.of[k];
  };

  // Two units are on their way to registers, two more to the second cache.
  Codes codes[2];
  const uint4* from = strip_at(task);
  int togo = units();  // units of this strip that were not asked for yet; an odd number of them ends with a step that has none
  const auto ask = [&](int i) {
    if (togo == -(units() & 1)) {
      if (task + share.blocks() >= tasks(of)) return;
      from = strip_at(task + share.blocks());
      togo = units();
#pragma unroll
      for (int k = 0; k < Codes::Scales * int(sizeof(Scales) / 16); ++k)
        if (k * 32 + lane < units()) asm volatile("prefetch.global.L2 [%0];" ::"l"(from + units() * Unit + k * 32));
    }
    if (togo > 0)
#pragma unroll
      for (int k = 0; k < Codes::Loads; ++k) codes[i].raw[k] = __ldcs(from + 32 * k);
    if (togo > Near && of.near)
#pragma unroll
      for (int k = 0; k < Codes::Loads; ++k) asm volatile("prefetch.global.L2 [%0];" ::"l"(from + Near * Unit + 32 * k));
    from += Unit;
    --togo;
  };
  const Scales scales = ask_scales(from);
  ask(0);
  ask(1);

  // `step`: of the strip, with which the piece begins.
  const auto bring = [&](int which, int step) {
    const Bringing b = bringing<Tall>(warp, lane, which);
    int at = step + b.step;
#pragma unroll
    for (int i = 0; i < 2; ++i)
      if (at >= even()) at -= even();
    if (b.row >= share.rows() || at >= units()) return uint4{};
    return reinterpret_cast<const uint4*>(of.input + (b.row * of.width + value_at(at, of.span, of.parting, b.group)))[b.part];
  };
  const auto lay_down = [&](int which, int piece, uint4 x) { stage.rows[piece * S::Piece + laid_at<Tall>(bringing<Tall>(warp, lane, which))] = x; };
  wait();
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const uint4 one = bring(0, k * Steps), other = bring(1, k * Steps);
    lay_down(0, k, one);
    lay_down(1, k, other);
  }
  lay_scales(scales);

  Tile sum[Tall];
#pragma unroll
  for (int i = 0; i < Tall; ++i) sum[i].clear();
  int step = 0, until = (of.span >> 5) - 1, laid = 0;  // until: the last step of the phase; laid: of the ring, the place that these two steps read
  int value = (lane >> 2 & 3) * of.span;                 // of the rows, the first one of this thread's group in this step
  while (true) {
    // A piece goes on into the next strip where the steps of a strip do not fill their last one.
    const bool first_two = laid % S::Piece == 0, more = first_two && (step + 2 * Steps < even() || task + share.blocks() < tasks(of));
    uint4 brought{};
    if (first_two) {
      __syncthreads();  // all are through with the piece before this one, and this one lies there
      if (more) brought = bring(0, step + 2 * Steps);
    }
    const uint4* const rows = stage.rows + laid;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      if (half == 0 || step + 1 < units()) {
        uint32_t scale = 0;
        if constexpr (Codes::Scales != 0) scale = reinterpret_cast<const uint16_t*>(&stage.scales[warp][value >> 7])[(lane & 3) + 4 * (lane >> 4)] * 0x10001u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint4 weights = codes[half].part(j, scale);
          if (j == 3) ask(half);
#pragma unroll
          for (int i = 0; i < Tall; ++i) dot(sum[i], rows[laid_at<Tall>(i, half, j, lane)], weights);
        }
        value += 32;
        if (step + half == until) {
#pragma unroll
          for (int i = 0; i < Tall; ++i) {
            float2 v = fold(sum[i], lane);
            float2& whole = stage.sums[warp][i][lane];
            if (until >= of.span >> 5) v.x += whole.x, v.y += whole.y;
            whole = v;
            sum[i].clear();
          }
          until += of.span >> 5;
          value += 3 * of.span;
        }
      } else {
        ask(half);
      }
      if (more) {
        lay_down(half, laid == 0 ? 2 : laid / S::Piece - 1, brought);  // where the piece before this one lay
        if (half == 0) brought = bring(1, step + 2 * Steps);
      }
    }
    laid += S::Piece * 2 / Steps;
    if (laid == S::Pieces * S::Piece) laid = 0;
    step += 2;
    if (step < even()) continue;

    __syncthreads();
    const int wide = across(of.output), first = task * wide, last = ends(of), line = wide * 4;
#pragma unroll 1
    for (int k = threadIdx.x; k < 8 * Tall * line; k += 256) {
      const int r = k / line, strip = k % line >> 2, pair = k & 3;
      if (r >= share.rows() || first + strip >= last) continue;
      const auto of_strip = [&](int s) { return stage.sums[s][r >> 3][result_lane(r & 7, pair)]; };
      float2 v = of_strip(strip);
      if (of.output == Output::Gated) {
        const float2 up = of_strip(strip + wide);
        const auto activate = [&](float a, float b) {
          const float gate = a * of.gate;
          return gate / (1.f + expf(-gate)) * (b * of.up);
        };
        v = make_float2(activate(v.x, up.x), activate(v.y, up.y));
      }
      save(r, (first + strip) * 8 + 2 * pair, v);
    }
    task += share.blocks();
    if (task >= tasks(of)) break;
    __syncthreads();
    step = 0;
    until = (of.span >> 5) - 1;
    value = (lane >> 2 & 3) * of.span;
    lay_scales(ask_scales(strip_at(task)));
    __syncwarp();  // the next step may be one in the middle of a piece, without a meeting
  }
}

template<int Tall, class Share, class Wait, class Save>
__device__ __forceinline__ void run(const Product& p, Stage<Tall>& stage, const Share& share, const Wait& wait, const Save& save) {
  if (p.w8) pass<Tall, Eight>(p, stage, share, wait, save);
  else pass<Tall, Twelve>(p, stage, share, wait, save);
}

__device__ __forceinline__ void store(const Results& dst, int row, int col, float2 v) {
  const int q = dst.q, kv = dst.kv;
  const int part = col < q ? 0 : col < 2 * q ? 1 : col < 2 * q + kv ? 2 : 3;
  const int offset = part == 0 ? 0 : part == 1 ? q : part == 2 ? 2*q : 2*q + kv;
  // Indexing the parameter block indirectly puts the whole descriptor on the thread stack.
  half* out = part == 0 ? dst.out[0] : part == 1 ? dst.out[1] : part == 2 ? dst.out[2] : dst.out[3];
  half* at = out + row * (part < 2 ? q : kv) + (col - offset);
  const float factor = part == 0 ? dst.scale[0] : part == 1 ? dst.scale[1] : part == 2 ? dst.scale[2] : dst.scale[3];
  *reinterpret_cast<half2*>(at) = __floats2half2_rn(v.x * factor, v.y * factor);
}
}  // namespace honeypot::strips
