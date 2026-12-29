// SPDX-License-Identifier: Apache-2.0
// PLI Labs' twelve-card build e1bc3acc3a2a355b, v41place/place.cu. Changed for Honeypot.
// The index search of a prompt step on four SM70 cards, dealt by place (VLLM_V41_INDEX_PLACE).
//
// Every card holds all keys. Until now each scored all of them with its own eight heads and the four partial scores of a row and key met at the card that
// picks that row's keys. Here the cards first exchange their questions (ask: 68 bytes a head, as the keys are stored, and the row's eight weights); then
// each scores a quarter of the places with all 32 heads (score), forms the four partials in registers, adds them in the order in which the four cards'
// sum would have been added, and writes the finished score to the card that picks (its inbox is the score table itself). pick chooses the 512.
//
// Same products in the same chain, same roundings, same order of the last sum: the same bits. Left out are three of four reads of the keys, three of four
// bytes over the links, and the launch that added four partials (v41pf23_take, v41pf23_long_take).
//
// score's arithmetic, tables and order of the sum follow this build's v41pf23_index.cu, v41pf23_long.cu and index_packed.cu; pick is v41astra's
// index_sparse with a stride, up to 524,288 keys and any number of rows.
#include "../common/door.hpp"
#include "../include/attention_doors.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "latent_order.cuh"
namespace {
constexpr int Cards = 4, Heads = 8, KeyBytes = 68, AskBytes = Heads * KeyBytes + 16;
constexpr int Line = 64, Warps = 8, Passes = 4, BlockLines = Warps * Passes;  // a warp scores 64 keys a pass
constexpr int MostKeys = 1024 * 1024, Pieces = 48;
constexpr int Cell = 4096, Channels = 12;                                     // how NCCL cuts a sum (v41pf23_long.cu)
constexpr int SlowFrom = 127 - 26, SlowTo = 127 - 14;                         // biased exponents [SlowFrom, SlowTo): numbers that need FP16's low byte

struct Wire { uint8_t code[Pieces]; };  // the four cards in the order they are added, two bits each
struct Step {
  const uint8_t* ask;   // [4 cards, rows, AskBytes]
  const uint8_t* keys;  // [live or more, KeyBytes]
  char* out[Cards];     // the score tables of the four owners, FP16 [part, stride]
  int rows, width, live, stride;
  int first, count, part;  // rows first .. first + count - 1; owner of row x: (x - first) / part, part a multiple of 8
  int line0, lines;        // this card's keys
  int tile;                // rows of one of today's sums
  int wired;               // numbers from which NCCL adds
  Wire wires;
  const int* meta;
  int rank, ratio;
};

struct HighBytes { unsigned w[256][2]; };
constexpr HighBytes high_bytes() {
  constexpr int Power[8] = {0, -1, 0, 0, 1, 1, 2, 2};
  HighBytes t{};
  for (int e = SlowTo; e < 256; ++e)
    for (int m = 1; m < 8; ++m) {
      const int at = Power[m] + e - 127 + 15;
      const unsigned byte = at >= 31 ? 0x7Cu : at >= 1 ? unsigned(at) << 2 | (m == 3 || m == 5 || m == 7 ? 2u : 0u) : 2u;
      t.w[e][m >> 2] |= byte << (8 * (m & 3));
    }
  return t;
}
__constant__ HighBytes Table = high_bytes();

__device__ __forceinline__ void mma(float (&v)[8], unsigned a, unsigned b, unsigned c, unsigned d) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3]), "+f"(v[4]), "+f"(v[5]), "+f"(v[6]), "+f"(v[7])
      : "r"(a), "r"(b), "r"(c), "r"(d));
}
__device__ __forceinline__ unsigned bytes_of(unsigned a, unsigned b, unsigned s) {
  unsigned r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
  return r;
}

struct Group {  // what 32 numbers of one scale share
  unsigned lo, hi, minus_lo, minus_hi;
  float scale;
};
template <bool Slow>
__device__ __forceinline__ Group group_of(unsigned e) {
  Group r{};
  if (Slow) {
    r.scale = __int_as_float(int(e << 23));
  } else {
    r.lo = Table.w[e][0], r.hi = Table.w[e][1];
    r.minus_lo = (r.lo >> 1) | 0x40404040u, r.minus_hi = (r.hi >> 1) | 0x40404040u;
  }
  return r;
}
__device__ __forceinline__ unsigned four_of(const Group& t, unsigned codes, unsigned turned) {
  return bytes_of(t.lo, t.hi, codes) + (bytes_of(t.minus_lo, t.minus_hi, turned) << 1);
}
__device__ __forceinline__ unsigned slow_two(unsigned codes, float scale) {
  auto one = [&](unsigned c) {
    const unsigned m = c & 7;
    const float v = m < 4 ? 0.5f * float(m) : m == 4 ? 2.f : m == 5 ? 3.f : m == 6 ? 4.f : 6.f;
    return v * scale;
  };
  const half2 h = __floats2half2_rn(one(codes), one(codes >> 4));
  return *reinterpret_cast<const unsigned*>(&h) | (codes & 8u) << 12 | (codes & 128u) << 24;
}
template <bool Slow>
__device__ __forceinline__ uint4 eight_of(const Group& t, unsigned codes) {
  if (Slow) return make_uint4(slow_two(codes, t.scale), slow_two(codes >> 8, t.scale), slow_two(codes >> 16, t.scale), slow_two(codes >> 24, t.scale));
  const unsigned turned = codes ^ 0x88888888u, lo = four_of(t, codes, turned), hi = four_of(t, codes >> 16, turned >> 16);
  return make_uint4(bytes_of(lo, 0, 0x1404u), bytes_of(lo, 0, 0x3424u), bytes_of(hi, 0, 0x1404u), bytes_of(hi, 0, 0x3424u));
}

// A question as it is rounded (E2M1 by 32 on a power of two), FP16 [rows, 8, 128], to codes and exponents: 68 bytes a head, then the row's eight weights.
// A number that is no such code raises the status word: then the caller must not use what follows.
__global__ void ask(uint8_t* __restrict__ out, const half* __restrict__ q, const uint4* __restrict__ weights, uint32_t* status) {
  const int row = blockIdx.x, l = threadIdx.x & 31, head = threadIdx.x >> 5;
  uint8_t* to = out + size_t(row) * AskBytes;
  if (threadIdx.x == 0) *reinterpret_cast<uint4*>(to + Heads * KeyBytes) = weights[row];
  const uint2 raw = reinterpret_cast<const uint2*>(q)[(size_t(row) * Heads + head) * 32 + l];
  const unsigned four[4] = {raw.x & 65535u, raw.x >> 16, raw.y & 65535u, raw.y >> 16};
  unsigned most = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) most = (four[i] & 32767u) > most ? four[i] & 32767u : most;
#pragma unroll
  for (int by = 1; by < 8; by *= 2) {  // the eight lanes of a group
    const unsigned other = __shfl_xor_sync(0xffffffffu, most, by);
    most = other > most ? other : most;
  }
  // the greatest number is 1 or 3/2 times a power of two; with it at 4 or 6 every other one of its grid is a code too
  const int e = most ? ((__float_as_int(__half2float(__ushort_as_half(static_cast<unsigned short>(most)))) >> 23) & 255) - 2 : 1;
  unsigned codes = 0;
  bool good = most < 0x7C00u;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float twice = 2.f * __half2float(__ushort_as_half(static_cast<unsigned short>(four[i] & 32767u))) * __int_as_float((254 - (e > 1 ? e : 127)) << 23);
    const int n = static_cast<int>(twice);
    const unsigned m = n < 5 ? n : n == 6 ? 5 : n == 8 ? 6 : 7;
    good &= static_cast<float>(n) == twice && (n < 5 || n == 6 || n == 8 || n == 12);
    codes |= (m | (four[i] >> 15) << 3) << (4 * i);
  }
  if (!good) atomicExch(status, 1u);
  reinterpret_cast<uint16_t*>(to + head * KeyBytes)[l] = static_cast<uint16_t>(codes);
  if (l % 8 == 0) to[head * KeyBytes + 64 + l / 8] = static_cast<uint8_t>(e);
}

struct Order { int here, after, cut; };  // the cards' order in the last sum for keys under `cut`, and from there on

__device__ __forceinline__ int chain(int p) { return p | ((p + 1) & 3) << 2 | ((p + 2) & 3) << 4 | ((p + 3) & 3) << 6; }

// Today's sum of a tile of `high` rows is one of `high * width` numbers. Under `largest` bytes the engine adds it in FP32, by quarters of whole packs of eight
// numbers, each quarter from another card on; under 512 KiB from card 0 on. From `largest` bytes on NCCL adds it, in 48 pieces, and also what is no whole number of
// packs: in the same pieces from 512 K numbers on (MEASURED 2026-12-26, r2pattn-order2; fewer: not this kernel). A block's keys meet at most one cut.
// 32 bits do: a tile has at most 32 rows of 1,048,576 numbers or as many in all.
__device__ __forceinline__ Order order_of(const Step& s, int x, int from, bool wire, int numbers, int width) {
  const int at = x % s.tile * width + from;
  Order o{chain(0), chain(0), MostKeys + 1};
  if (at >= numbers) return o;  // a row under the last one: nobody reads its order
  if (wire) {
    const int channel = (numbers + Channels * Cell - 1) / (Channels * Cell) * Cell, body = (Channels - 1) * channel;
    const bool last = at >= body;
    const int nth = last ? Channels - 1 : at / channel, count = last ? numbers - body : channel, size = (count + 31) / 32 * 8, in = at - nth * channel, k = in / size;
    const int piece = 4 * nth + k, end = (k + 1) * size < count ? (k + 1) * size : count;
    o.here = s.wires.code[piece], o.after = s.wires.code[piece < Pieces - 1 ? piece + 1 : piece];
    if (end - in < MostKeys) o.cut = from + end - in;
  } else if (numbers >= 256 * 1024) {
    const int part = numbers / 8 / Cards, k = at / 8 / part, p = k < 3 ? k : 3, end = (p + 1) * part * 8;
    o.here = chain(p), o.after = chain(p < 3 ? p + 1 : 3);
    if (p < 3 && end - at < MostKeys) o.cut = from + end - at;
  }
  return o;
}

__device__ __forceinline__ float ilp4(const float (&p)[8]) {
  float s[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) s[i] = __fadd_rn(__fadd_rn(0.f, p[i]), p[i + 4]);
  return __fadd_rn(__fadd_rn(__fadd_rn(s[0], s[1]), s[2]), s[3]);
}
__device__ __forceinline__ half2 added(const half2 (&early)[Cards - 1], half2 last, int code, bool wire) {
  half2 v[Cards];
#pragma unroll
  for (int k = 0; k < Cards; ++k) {
    const int c = (code >> (2 * k)) & 3;
    v[k] = c < 2 ? (c == 0 ? early[0] : early[1]) : (c == 2 ? early[2] : last);
  }
  if (wire) return __hadd2(__hadd2(__hadd2(v[0], v[1]), v[2]), v[3]);
  float2 sum = __half22float2(v[0]);
#pragma unroll
  for (int k = 1; k < Cards; ++k) {
    const float2 w = __half22float2(v[k]);
    sum = make_float2(__fadd_rn(sum.x, w.x), __fadd_rn(sum.y, w.y));
  }
  return __floats2half2_rn(sum.x, sum.y);
}

constexpr int Two = 2;  // blocks of 32 keys a warp holds at a time, and heads between two uses of an accumulator

// The dot products of one card's eight heads: eight rows, blocks From to To - 1 of 32 keys a warp.
template <bool Slow, int From, int To>
__device__ __forceinline__ void products(float (&acc)[Two][8][8], const uint4 (*sq)[16][8], const unsigned* from, const bool (&alive)[Two],
                                         const unsigned (&scales)[Two], int a) {
  unsigned next[Two];
  auto fetch = [&](int j) {
#pragma unroll
    for (int n = From; n < To; n++) next[n] = alive[n] && j < 16 ? __ldg(from + n * (32 * KeyBytes / 4) + j) : 0u;
  };
  fetch(0);
#pragma unroll 1
  for (int g = 0; g < 4; ++g) {
    Group t[Two];
#pragma unroll
    for (int n = From; n < To; n++) t[n] = group_of<Slow>((scales[n] >> (8 * g)) & 255u);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int j = 4 * g + i;
      unsigned codes[Two];
#pragma unroll
      for (int n = From; n < To; n++) codes[n] = next[n];
      fetch(j + 1);
      uint4 kv[Two];
#pragma unroll
      for (int n = From; n < To; n++) kv[n] = eight_of<Slow>(t[n], codes[n]);
#pragma unroll
      for (int h = 0; h < 8; h += Two) {
        uint4 u[Two];
#pragma unroll
        for (int k = 0; k < Two; k++) u[k] = sq[h + k][j][(a ^ j) & 7];
#pragma unroll
        for (int n = From; n < To; n++)
#pragma unroll
          for (int k = 0; k < Two; k++) mma(acc[n][h + k], u[k].x, u[k].y, kv[n].x, kv[n].y);
#pragma unroll
        for (int n = From; n < To; n++)
#pragma unroll
          for (int k = 0; k < Two; k++) mma(acc[n][h + k], u[k].z, u[k].w, kv[n].z, kv[n].w);
      }
    }
  }
}

template<bool Planned>
__global__ void __launch_bounds__(256, 1) score(const __grid_constant__ Step s) {
  // A pass is planned once. Only the letter knows which prefix of the
  // cache is live. Split the live lines evenly and leave the rest untouched.
  const int live = !Planned ? s.live : min(s.width, (s.meta[1] + s.rows) / s.ratio);
  const int width = !Planned ? s.width : live;
  const int all = (live + Line - 1) / Line;
  const int line0 = !Planned ? s.line0 : all * s.rank / Cards;
  const int lines = !Planned ? s.lines : all * (s.rank + 1) / Cards - line0;
  if (int(blockIdx.y) * BlockLines >= lines) return;
  const int row = 8 * blockIdx.x, tid = threadIdx.x, l = tid & 31, warp = tid >> 5;
  const int base = s.first + row;
  extern __shared__ uint4 sq[][16][8];     // head, 8-value step, query; eight neighbouring lanes store to all banks once
  __shared__ uint4 weight[Cards][8];             // card, row: eight halves
  __shared__ Order order[8];                     // row
  __shared__ unsigned held[Cards - 1][Warps][8][Line / 2];  // the partials of the three cards before the last, then in the first of them the scores: warp, row, pair of keys
  const int tile0 = base / s.tile * s.tile;      // a block's rows lie in one tile: tiles are multiples of 32
  const int numbers = (s.rows - tile0 < s.tile ? s.rows - tile0 : s.tile) * width;
  const bool wire = numbers >= s.wired || numbers % 8 != 0;  // the engine's own sum takes whole packs of eight only
#pragma unroll
  for (int i = tid; i < Cards * Heads * 128; i += 32 * Warps) {
    const int h = (i >> 4) & 31, j = i & 15, t = i >> 9;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (row + t < s.count) {
      const uint8_t* from = s.ask + size_t((h >> 3) * s.rows + base + t) * AskBytes + (h & 7) * KeyBytes;
      Group g{};
      g.scale = __int_as_float(int(unsigned(__ldg(from + 64 + (j >> 2))) << 23));
      v = eight_of<true>(g, __ldg(reinterpret_cast<const unsigned*>(from) + j));
    }
    sq[h][j][(t ^ j) & 7] = v;
  }
  if (tid < Cards * 8) {
    const int c = tid >> 3, t = tid & 7;
    weight[c][t] = row + t < s.count ? __ldg(reinterpret_cast<const uint4*>(s.ask + size_t(c * s.rows + base + t) * AskBytes + Heads * KeyBytes)) : make_uint4(0, 0, 0, 0);
  } else if (tid < Cards * 8 + 8) {
    const int t = tid & 7;
    order[t] = order_of(s, base + t, (line0 + blockIdx.y * BlockLines) * Line, wire, numbers, width);
  }
  __syncthreads();
  const int a = (l & 3) + ((l >> 4) * 4);   // the lane's query row of the panel
  const int b = (l & 12) * 2 + a;           // and its key column
  const int cr = (l & 1) + ((l >> 4) * 4);  // its accumulators: rows cr, cr + 2
  const int cc = (l & 12) * 2 + (l & 2);    // columns cc, cc + 1, cc + 4, cc + 5
#pragma unroll 1
  for (int pass = 0; pass < Passes; ++pass) {
    const int line = blockIdx.y * BlockLines + pass * Warps + warp;
    if (line >= lines) break;
    const int first = (line0 + line) * Line;
    const unsigned* from = reinterpret_cast<const unsigned*>(s.keys + size_t(first + b) * KeyBytes);  // the lane's key of the first 32
    bool alive[Two], slow = false;
    unsigned scales[Two];
#pragma unroll
    for (int n = 0; n < Two; n++) {
      const int key = first + 32 * n + b;
      alive[n] = key < live;
      scales[n] = alive[n] ? __ldg(from + n * (32 * KeyBytes / 4) + 16) : 0x7f7f7f7fu;
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const unsigned e = (scales[n] >> (8 * g)) & 255u;
        slow |= e - unsigned(SlowFrom) < unsigned(SlowTo - SlowFrom);
      }
    }
    slow = __any_sync(0xffffffffu, slow);
#pragma unroll 1
    for (int c = 0; c < Cards; ++c) {
      float acc[Two][8][8] = {};
      if (slow) {  // one block after the other: both at once need more registers than there are
        products<true, 0, 1>(acc, sq + Heads * c, from, alive, scales, a);
        products<true, 1, 2>(acc, sq + Heads * c, from, alive, scales, a);
      } else {
        products<false, 0, Two>(acc, sq + Heads * c, from, alive, scales, a);
      }
      half2 w[2][8];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const uint4 raw = weight[c][cr + 2 * i];
        const unsigned words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
        for (int h = 0; h < 8; h++) w[i][h] = __half2half2(__ushort_as_half(static_cast<unsigned short>(words[h / 2] >> ((h & 1) * 16))));
      }
#pragma unroll
      for (int n = 0; n < Two; n++) {
#pragma unroll
        for (int i = 0; i < 8; i += 2) {
          float p[8], r[8];
#pragma unroll
          for (int h = 0; h < 8; ++h) {
            // relu commutes with rounding on finite sums; a product of two halves is exact in FP32 before it is rounded to half
            const auto sum = __floats2half2_rn(fmaxf(acc[n][h][i], 0.f), fmaxf(acc[n][h][i + 1], 0.f));
            const auto product = __half22float2(__hmul2(sum, w[(i & 2) >> 1][h]));
            p[h] = product.x;
            r[h] = product.y;
          }
          const half2 mine = __floats2half2_rn(ilp4(p), ilp4(r));
          const int in = 32 * n + cc + (i & 4), col = first + in;
          if (c + 1 < Cards) {
            held[c][warp][cr + (i & 2)][in >> 1] = *reinterpret_cast<const unsigned*>(&mine);
            continue;
          }
          half2 past[Cards - 1];  // a lane reads what it wrote
#pragma unroll
          for (int k = 0; k + 1 < Cards; ++k) past[k] = *reinterpret_cast<const half2*>(&held[k][warp][cr + (i & 2)][in >> 1]);
          const Order o = order[cr + (i & 2)];
          half2 v = added(past, mine, col < o.cut ? o.here : o.after, wire);
          if (col + 1 == o.cut) v = __halves2half2(__low2half(v), __high2half(added(past, mine, o.after, wire)));  // the cut lies in the pair
          const unsigned mask = (col < live ? 65535u : 0u) | (col + 1 < live ? 0xffff0000u : 0u);
          const unsigned bits = __half_as_ushort(__low2half(v)) | (unsigned(__half_as_ushort(__high2half(v))) << 16);
          held[0][warp][cr + (i & 2)][in >> 1] = bits & mask;
        }
      }
    }
    __syncwarp();  // orders the lanes' shared memory within the warp
    const int owner = row / s.part;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int t = row + (l >> 3) + 4 * i;
      if (t >= s.count) continue;
      const unsigned* line_of = held[0][warp][(l >> 3) + 4 * i] + (l & 7) * 4;
      const int64_t at = int64_t{t - owner * s.part} * s.stride + first + (l & 7) * 8;
      *reinterpret_cast<uint4*>(s.out[owner] + at * int64_t{sizeof(half)}) = make_uint4(line_of[0], line_of[1], line_of[2], line_of[3]);
    }
    __syncwarp();  // the next pass writes `held` again
  }
  // The owners' cards see it before this launch ends; the gather behind it tells them. In a planned read a meeting of the board follows, which has
  // the fence: one thread's. By every thread it costs a V100 at least 55 ns a warp, one after the other (MEASURED 2026-12-29).
  if constexpr (!Planned) __threadfence_system();
}
}  // namespace

// 65536 bytes for the questions plus 25184 for the partials and order.
// The questions require opt-in shared storage, set once at library open.
namespace {
__global__ void expand(attention_latent_prompt_expand_t a) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = t / 16, j = t % 16;
  if (row >= min(a.groups, (static_cast<const int*>(a.meta)[1] + a.rows) / a.ratio)) return;
  const auto* p = static_cast<const uint8_t*>(a.cache) + row * 356 + 288;
  const unsigned codes = reinterpret_cast<const unsigned*>(p)[j];
  static_cast<uint4*>(a.output)[t] = eight_of<true>(group_of<true>(p[64 + j/4]), codes);
}
}  // namespace
static honeypot::Kernels ready(ask, expand);
static honeypot::Kernels staged(Cards * Heads * 16 * 8 * int(sizeof(uint4)), score<false>, score<true>);

int32_t attention_latent_pack(const attention_latent_pack_t* d, void* queue) {
  ask<<<d->rows, 32 * Heads, 0, static_cast<cudaStream_t>(queue)>>>(
      static_cast<uint8_t*>(d->packed), static_cast<const half*>(d->query),
      static_cast<const uint4*>(d->weights), static_cast<uint32_t*>(d->status));
  return honeypot::answer(__func__, cudaGetLastError());
}

int32_t attention_latent_place(const attention_latent_place_t* d, void* queue) {
  if (d->live > d->groups || d->first % 8 || d->first + d->count > d->rows ||
      d->part % 8 || d->part * Cards < d->count || d->tile % 32 || int64_t{d->tile} * d->groups > (1 << 25))
    return honeypot::refuse(__func__, "invalid key, owner or row slice");
  const int end = d->rows % d->tile * d->groups;
  if (d->first + d->count > d->rows / d->tile * d->tile && end % 8 && end < 512 * 1024)
    return honeypot::refuse(__func__, "unknown sum order for uneven short tile");
  Step s{};
  if (!latent_order(d->orders, s.wires.code)) return honeypot::refuse(__func__, "invalid piece order");
  s.ask = static_cast<const uint8_t*>(d->asked);
  s.keys = static_cast<const uint8_t*>(d->index);
  s.out[0] = static_cast<char*>(d->table0);
  s.out[1] = static_cast<char*>(d->table1);
  s.out[2] = static_cast<char*>(d->table2);
  s.out[3] = static_cast<char*>(d->table3);
  const int all = (d->groups + Line - 1) / Line;
  s.rows = d->rows, s.width = d->groups, s.live = d->live, s.stride = all * Line;
  s.first = d->first, s.count = d->count, s.part = d->part, s.tile = d->tile, s.wired = 1 << 22;
  s.line0 = all * d->rank / Cards;
  s.lines = all * (d->rank + 1) / Cards - s.line0;
  return honeypot::launch(__func__, score<false>, dim3((s.count + 7) / 8, (s.lines + BlockLines - 1) / BlockLines),
                          32 * Warps, s, queue);
}

int32_t attention_latent_prompt_place(const attention_latent_prompt_place_t* d, void* queue) {
  if (d->first % 8 || d->first + d->count > d->rows || d->part % 8 || d->part * Cards < d->count)
    return honeypot::refuse(__func__, "invalid owner or row slice");
  Step s{};
  if (!latent_order(d->orders, s.wires.code)) return honeypot::refuse(__func__, "invalid piece order");
  s.ask = static_cast<const uint8_t*>(d->asked);
  s.keys = static_cast<const uint8_t*>(d->keys);
  s.out[0] = static_cast<char*>(d->table0);
  s.out[1] = static_cast<char*>(d->table1);
  s.out[2] = static_cast<char*>(d->table2);
  s.out[3] = static_cast<char*>(d->table3);
  const int all = (d->groups + Line - 1) / Line;
  s.rows = d->rows, s.width = d->groups, s.stride = all * Line;
  s.first = d->first, s.count = d->count, s.part = d->part, s.tile = 32, s.wired = 1 << 22;
  s.rank = d->rank, s.ratio = d->ratio, s.meta = static_cast<const int*>(d->meta);
  const int blocks = (all + Cards * BlockLines - 1) / (Cards * BlockLines);
  return honeypot::launch(__func__, score<true>, dim3((s.count + 7) / 8, blocks), 32 * Warps, s, queue);
}

int32_t attention_latent_prompt_expand(const attention_latent_prompt_expand_t* a, void* queue) {
  return honeypot::launch(__func__, expand, (a->groups + 15) / 16, 256, *a, queue);
}
