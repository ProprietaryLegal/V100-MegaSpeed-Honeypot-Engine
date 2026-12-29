// SPDX-License-Identifier: Apache-2.0
// The first half of a state layer for up to eight rows of one chat, on one of four cards: the projection, the convolution over a row and the
// three before it, the recurrence of this card's eight heads of values, and the layer's last matrix.
//
// Four kinds of parts, a block each. As in the mixer (qwen_mixer.cuh) no count stands between them: what a block wants says itself that it
// is there.
//   project  258: eight columns of the queries, keys, values and a head's two gates, with the convolution
//   recur     64: sixteen columns of one head's values with all its keys, the rows one after the other
//   close    128: eight columns of the last gate, a third of the weights: nobody needs them before the recurrence is through
//   out       64: 32 columns of the last matrix, this card's share, for all cards
//
// The state has 128 x 128 FP32 a head. How many rows of a round stay is known when the next round begins. So a round leaves the state as it
// was before its rows and writes down what each of them does to it, 24 KB a row and not 512; the next launch does that first for the rows
// that stayed, with the same numbers in the same order. So a state has the same bits whatever rounds its rows came in.
#pragma once
#include "qwen_mixer.cuh"

namespace honeypot::qwen::delta {

constexpr int Wide = 128, Heads = 32 / Cards, Keys = 16 / Cards * Wide, Values = Heads * Wide, Mixed = 2 * Keys + Values;
constexpr int Past = 3;  // the rows before a row that its convolution takes
constexpr int Projects = (Mixed + 2 * Heads) / 8, Recurs = Values / 16, Closes = Values / 8, Parts = Projects + Recurs + Closes + mixer::Outs;
static_assert(Keys == 512 && Values == 1024 && Mixed == 2048 && Projects == 258 && mixer::Seen == Values);

// What a round's rows do to the state, and the projected values that the convolution of the next rows takes: those of the three rows before
// the round come first.
struct Tape {
  half window[Past + Rows][Mixed];
  float keys[Rows][Keys];
  float rises[Rows][Values];  // times the keys, this is added
  float stays[Rows][Heads];   // by this the state is multiplied before
};
static_assert(sizeof(Tape) == 94464);

// The word that says how a round begins: how many rows of the last one stayed, in which of the two tapes they are, and whether the state
// is there as it is and only its past has to be taken from `tail`.
struct Pending {
  int rows, tape;
  bool fresh;
  __device__ __forceinline__ explicit Pending(const unsigned* word) {
    const unsigned v = look(word);
    rows = v & 15, tape = v >> 4 & 1, fresh = v >> 5 & 1;
  }
};

// Between this card's own blocks, in words that announce themselves. Two pages in turn: a launch clears the one of the launch before.
struct Page {
  float mixed[Rows][Mixed];     // queries, keys, values behind the convolution
  float gates[2][Rows][Heads];  // how much of the new comes in; how much of the state stays
  float found[Rows][Values];    // what the queries find in the state
  half output[Rows][Values];    // what the last matrix takes
};
struct Work {
  unsigned page, next, through, spare[61];
  Page pages[2];
  __device__ __forceinline__ Page& own(unsigned turn) { return pages[turn & 1]; }
  __device__ __forceinline__ Page& old(unsigned turn) { return pages[~turn & 1]; }
};
static_assert(sizeof(Work) == 230656);

struct Product {
  Piece sums[32];
  union {
    unsigned raw[Past + Rows][4];
    struct {
      float4 near[Rows][2];
      half done[Rows][8];
    } close;
    uint4 seen[Rows][Values / 8];
  };
};
struct Steps {
  float4 state[Wide][4];  // sixteen values of every key
  float4 keys[Rows][Wide / 4], queries[Rows][Wide / 4];
  float4 values[Rows][4];  // or what the last round's rows add
  float2 gates[Rows];
};
union Hall {
  Product product;
  Steps steps;
};

struct Round {
  int rank, rows;
  void* state;
  const half *hidden, *matrix, *conv, *decay, *bias, *norm;
  float* before;
  const half* tail;
  Tape* tapes;
  const unsigned* pending;
  const half* last;
  Work* work;
};

// Where a column of this card's stands in the whole matrix: queries and keys 512 together, values and the last gate 1,024, a head's gates 8.
__device__ __forceinline__ int source(int rank, int c) {
  if (c < 2 * Keys) return (c / Keys * Cards + rank) * Keys + c % Keys;
  if (c < Mixed + Values) return (c / Values * Cards + rank) * Values + c % Values;
  return 3 * Cards * Values + ((c - Mixed - Values) / Heads * Cards + rank) * Heads + c % Heads;
}

__device__ __forceinline__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float4 floats(uint4 v) { return make_float4(__uint_as_float(v.x), __uint_as_float(v.y), __uint_as_float(v.z), __uint_as_float(v.w)); }
__device__ __forceinline__ float4 times(float4 v, float by) { return make_float4(v.x * by, v.y * by, v.z * by, v.w * by); }
__device__ __forceinline__ float squares(float4 v) { return warp_sum(v.x * v.x + v.y * v.y + (v.z * v.z + v.w * v.w)); }

// Eight columns from `column` on: a warp has an eighth of the places. Then a warp has a row, and eight lanes a pair of columns.
// `meanwhile`: what the caller has to ask for, but not before the weights.
template <class Meanwhile>
__device__ __forceinline__ float2 multiply(const Round& a, Product& hall, int column, const Meanwhile& meanwhile) {
  constexpr int Own = Hidden / 8, Steps = Own / 32;
  const int t = self(), lane = t & 31, warp = t >> 5;
  const Seat seat(lane);
  const uint4* w = mixer::as<uint4>(a.matrix + size_t(source(a.rank, column) + seat.line) * Hidden + warp * Own) + seat.group;
  const uint4* x = mixer::as<uint4>(a.hidden + min(seat.line, a.rows - 1) * Hidden + warp * Own) + seat.group;
  uint4 weights[Steps], in[Steps];
#pragma unroll
  for (int i = 0; i < Steps; ++i) weights[i] = __ldcs(w + 4 * i);
#pragma unroll
  for (int i = 0; i < Steps; ++i) in[i] = x[4 * i];
  meanwhile();
  Tile sum;
  sum.clear();
#pragma unroll
  for (int i = 0; i < Steps; ++i) eight(sum, in[i], weights[i]);
  put_group(hall.sums, warp * 4 + seat.group, sum);
  __syncthreads();
  float2 v = all_of<4>(hall.sums, lane % 8 * 4, warp, lane / 8);
#pragma unroll
  for (int far = 1; far < 8; far *= 2) v.x += __shfl_xor_sync(~0u, v.x, far), v.y += __shfl_xor_sync(~0u, v.y, far);
  return v;
}

__device__ __forceinline__ void project(const Round& a, Product& hall, int part) {
  const int t = self(), lane = t & 31, row = t >> 5, column = part * 8;
  if (column >= Mixed) {  // a head's two gates
    const int head = lane / 8 * 2 + lane % 2, stays = part - Mixed / 8;
    unsigned turn;
    const float2 v = multiply(a, hall, column + Values, [&] { turn = look(&a.work->page); });
    Page &page = a.work->own(turn), &old = a.work->old(turn);
    if (t < 2 * Rows) reinterpret_cast<uint4*>(old.gates[stays])[t] = {};
    if (row >= a.rows || lane % 8 > 1) return;
    const float x = lane % 2 ? v.y : v.x, from = x + __half2float(a.bias[head]);
    const float gate = stays ? expf(-expf(__half2float(a.decay[head])) * (fmaxf(from, 0.f) + log1pf(expf(-fabsf(from))))) : sigmoid(x);
    tell(&page.gates[stays][row][head], shown(gate));
    return;
  }
  unsigned turn, before = 0;
  int tape;
  uint2 taps{};  // the convolution's four numbers for a column
  const float2 v = multiply(a, hall, column, [&] {
    turn = look(&a.work->page);
    if (lane < 8) taps = mixer::as<uint2>(a.conv)[source(a.rank, column) + lane];
    const Pending was(a.pending);
    if (row < Past && lane < 4) before = mixer::as<unsigned>((was.fresh ? a.tail + row * Mixed : a.tapes[was.tape].window[was.rows + row]) + column)[lane];
    tape = 1 - was.tape;
  });
  Page &page = a.work->own(turn), &old = a.work->old(turn);
  if (row < Past && lane < 4) hall.raw[row][lane] = before;
  if (row < a.rows && lane % 8 == 0) hall.raw[Past + row][lane / 8] = as_bits(__floats2half2_rn(v.x, v.y));
  __syncthreads();
  if (row < a.rows && lane < 8) {
    const auto raw = [&](int back) { return __half2float(reinterpret_cast<const half*>(hall.raw[row + Past - back])[lane]); };
    const float2 far = as_floats(taps.x), near = as_floats(taps.y);
    const float c = fmaf(raw(0), near.y, fmaf(raw(1), near.x, fmaf(raw(2), far.y, raw(3) * far.x)));
    tell(&page.mixed[row][column + lane], shown(c * sigmoid(c)));
  }
  if (t < Past + a.rows) *reinterpret_cast<uint4*>(a.tapes[tape].window[t] + column) = *reinterpret_cast<const uint4*>(hall.raw[t]);
  if (t < 2 * Rows) *reinterpret_cast<uint4*>(old.mixed[t / 2] + column + t % 2 * 4) = {};
}

// What a row does to eight keys of one column of a state.
__device__ __forceinline__ void take_in(float (&s)[8], float4 k, float4 l, float rise, float stays) {
  const float by[8] = {k.x, k.y, k.z, k.w, l.x, l.y, l.z, l.w};
#pragma unroll
  for (int j = 0; j < 8; ++j) s[j] = fmaf(rise, by[j], stays * s[j]);
}

// Sixteen lanes have one column of values, eight keys each.
struct Place {
  int column, eights;
  __device__ __forceinline__ explicit Place(int t) : column((t >> 5) * 2 + (t >> 4 & 1)), eights(t & 15) {}
  __device__ __forceinline__ float& of(float4* line) const { return reinterpret_cast<float*>(line)[column]; }
};

// Sixteen columns of one head's values with all its keys, as they were before the last round; then what the rows do to them that stayed.
__device__ __forceinline__ void bring_in(float (&s)[8], Steps& in, float* before, const Tape& done, int stayed, int part) {
  const int t = self(), lane = t & 31, row = t >> 5, head = part / 8, first = part % 8 * 16;
  const Place place(t);
  float4* const state = reinterpret_cast<float4*>(before + (head * Wide + t % Wide) * Wide + first) + t / Wide * 2;
  float4* const here = in.state[t % Wide] + t / Wide * 2;
  {
    const float4 low = state[0], high = state[1];
    here[0] = low, here[1] = high;
  }
  if (row < stayed) {
    in.keys[row][lane] = mixer::as<float4>(done.keys[row] + head / 2 * Wide)[lane];
    if (lane < 4) in.values[row][lane] = mixer::as<float4>(done.rises[row] + head * Wide + first)[lane];
    if (!lane) in.gates[row].x = done.stays[row][head];
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < 8; ++j) s[j] = place.of(in.state[8 * place.eights + j]);
  if (!stayed) return;
#pragma unroll 1
  for (int r = 0; r < stayed; ++r) take_in(s, in.keys[r][2 * place.eights], in.keys[r][2 * place.eights + 1], place.of(in.values[r]), in.gates[r].x);
#pragma unroll
  for (int j = 0; j < 8; ++j) place.of(in.state[8 * place.eights + j]) = s[j];
  __syncthreads();
  state[0] = here[0], state[1] = here[1];
}

__device__ __forceinline__ void recur(const Round& a, Steps& in, int part) {
  const int t = self(), lane = t & 31, row = t >> 5;
  const int head = part / 8, value = part * 16, key = head / 2 * Wide;  // two heads of values share one of keys
  const Pending was(a.pending);
  const unsigned turn = look(&a.work->page);
  Page &page = a.work->own(turn), &old = a.work->old(turn);
  Tape& tape = a.tapes[1 - was.tape];
  if (t < Rows * 4) *reinterpret_cast<uint4*>(old.found[t / 4] + value + t % 4 * 4) = {};
  float s[8];
  bring_in(s, in, a.before, a.tapes[was.tape], was.rows, part);
  if (row < a.rows) {
    uint4 q, k;
    unsigned v = 1, comes = 1, stays = 1;
    await([&] {
      q = look4(page.mixed[row] + key + 4 * lane), k = look4(page.mixed[row] + Keys + key + 4 * lane);
      if (lane < 16) v = look(page.mixed[row] + 2 * Keys + value + lane);
      if (!lane) comes = look(page.gates[0][row] + head), stays = look(page.gates[1][row] + head);
      return there(q) && there(k) && there(v) && there(comes) && there(stays);
    }, a.state);
    float4 queries = floats(q), keys = floats(k);
    queries = times(queries, rsqrtf(squares(queries) + 1e-6f)), keys = times(keys, rsqrtf(squares(keys) + 1e-6f));
    in.queries[row][lane] = queries, in.keys[row][lane] = keys;
    if (lane < 16) reinterpret_cast<float*>(in.values[row])[lane] = __uint_as_float(v);
    if (!lane) in.gates[row] = make_float2(__uint_as_float(stays), __uint_as_float(comes));
    if (part % 16 == 0) reinterpret_cast<float4*>(tape.keys[row] + key)[lane] = keys;
    if (part % 8 == 0 && !lane) tape.stays[row][head] = __uint_as_float(stays);
  }
  __syncthreads();
  const auto over_keys = [&](float4 x, float4 y) {
    float sum = fmaf(s[3], x.w, fmaf(s[2], x.z, fmaf(s[1], x.y, s[0] * x.x))) + fmaf(s[7], y.w, fmaf(s[6], y.z, fmaf(s[5], y.y, s[4] * y.x)));
#pragma unroll
    for (int far = 1; far < 16; far *= 2) sum += __shfl_xor_sync(~0u, sum, far);
    return sum;
  };
  const Place place(self());
  const int two = 2 * place.eights;
#pragma unroll 1
  for (int r = 0; r < a.rows; ++r) {
    const float4 k = in.keys[r][two], l = in.keys[r][two + 1], q = in.queries[r][two], p = in.queries[r][two + 1];
    const float2 gate = in.gates[r];
    const float rise = (place.of(in.values[r]) - gate.x * over_keys(k, l)) * gate.y;
    take_in(s, k, l, rise, gate.x);
    const float found = over_keys(q, p) * rsqrtf(float(Wide));
    if (place.eights) continue;
    tell(&page.found[r][value + place.column], shown(found));
    tape.rises[r][value + place.column] = rise;
  }
}

__device__ __forceinline__ void close(const Round& a, Product& hall, int part) {
  const int t = self(), lane = t & 31, row = t >> 5, head = part / 16, column = lane / 8 * 2 + lane % 2;
  unsigned turn;
  half norm;
  const float2 z = multiply(a, hall, Mixed + part * 8, [&] { turn = look(&a.work->page), norm = a.norm[part % 16 * 8 + column]; });
  Page &page = a.work->own(turn), &old = a.work->old(turn);
  if (t < Rows) *reinterpret_cast<uint4*>(old.output[t] + part * 8) = {};
  if (row >= a.rows) return;
  uint4 got;
  await([&] {
    got = look4(page.found[row] + head * Wide + 4 * lane);
    return there(got);
  }, a.state);
  const float4 found = floats(got);
  const float size = rsqrtf(squares(found) / Wide + 1e-6f);
  auto& in = hall.close;
  if (lane / 2 == part % 16) in.near[row][lane % 2] = found;
  __syncwarp();
  if (lane % 8 < 2) in.done[row][column] = __float2half_rn(reinterpret_cast<const float*>(in.near[row])[column] * size * __half2float(norm) * sigmoid(lane % 2 ? z.y : z.x));
  __syncwarp();
  if (!lane) tell(page.output[row] + part * 8, shown(*reinterpret_cast<const uint4*>(in.done[row])));
}

__device__ __forceinline__ void out(const Round& a, const mixer::Round& next, Product& hall, int part) {
  const int t = self(), lane = t & 31, row = t >> 5;
  mixer::out(next, hall.sums, part, a.last, [&] {
    const Page& page = a.work->own(look(&a.work->page));
    if (row < a.rows) {
      constexpr int Each = Values / 8 / 32;
      uint4 got[Each];
      await([&] {
        bool all = true;
#pragma unroll
        for (int i = 0; i < Each; ++i) got[i] = look4(page.output[row] + (lane + 32 * i) * 8), all = all && there(got[i]);
        return all;
      }, a.state);
#pragma unroll
      for (int i = 0; i < Each; ++i) hall.seen[row][lane + 32 * i] = got[i];
    }
    __syncthreads();
    return hall.seen[0];
  }, [] {});
}

__device__ __forceinline__ void part(const Round& a, const mixer::Round& next, Hall& hall, int number) {
  const int recurs = number - Projects, closes = recurs - Recurs, outs = closes - Closes;
  if (recurs < 0) project(a, hall.product, number);
  else if (closes < 0) recur(a, hall.steps, recurs);
  else if (outs < 0) close(a, hall.product, closes);
  else out(a, next, hall.product, outs);
}

}  // namespace honeypot::qwen::delta
