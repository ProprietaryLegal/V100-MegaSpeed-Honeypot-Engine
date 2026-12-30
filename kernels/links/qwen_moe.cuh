// SPDX-License-Identifier: Apache-2.0
// All that one of four cards does for the experts of a round of Qwen4, up to sixteen rows, in one launch: the router, the choice of eight
// experts a row, the plan, the chosen experts' gate and up, the shared expert, the last matrix of all of them, their weighted sum, what this
// card tells the others of it, and the mixer that takes the sum of all four.
//
// Why one launch: a layer has to read about 17 MB here, 20 us at the card's best, and apart from the router's megabyte none of it is known
// before the choice is made. Each launch of its own begins with nothing on its way and ends with few blocks. Here a block of 512 threads
// stays on each processor: the memory gives every processor the same share, so where two blocks stand on one and one on the other, all wait
// for the first. They take tasks in this order:
//   0..31     scores: eight experts, and each row's eight in their order
//   32..39    the shared expert's gate and up, eight columns of each a side
//   40..      the chosen experts' gates and ups, sixteen columns of each a task, eight tasks an expert
//   then      the last matrices, 32 columns of all chosen experts a task and of the shared one behind them; so the sum over the experts never leaves
//             the block, which then tells all cards
//   then      the mixer's parts, one for each side of the block (links/qwen_mixer.cuh)
// A task waits only for lower numbers, here or on another card: so nobody waits for ever.
//
// Between the blocks nothing is counted: a score, and what gate and up let through, are words that say themselves that they are there (qwen_letters.cuh). And nobody makes a plan for the
// others: every block works out for itself from the scores which experts the rows have chosen, for while it does so there is nothing else to do for it, and a way through the
// card's memory takes as long as the whole choice.
//
// A tile of the tensor cores has eight rows; a second one for eight more costs no weights. A row has the same line in all of them, chosen or
// not; what an expert gives for a row that did not choose it is left out of the sum. No list of who has which rows is needed. A row's experts
// are added in the order of their numbers, so that its sum does not depend on the rows beside it.
#pragma once
#include <math_constants.h>

#include <climits>

#include "../common/count.cuh"
#include "../common/nvfp4.cuh"
#include "../common/tensor.cuh"
#include "qwen_mixer.cuh"

namespace honeypot::qwen::moe {

using mixer::as;
constexpr int Picks = 8, Experts = 256;
constexpr int Middle = 512 / Cards, Panel = 32, Line = Hidden / 8;  // Line: a row in fours of pairs
constexpr int Crew = 80, Sides = 2, Threads = 256 * Sides, Warps = Threads / 32;
constexpr int Scored = Experts / 8, SharedUps = Middle / (8 * Sides), Chosen = Scored + SharedUps;
constexpr int Wide = 16, Ups = Middle / Wide, Downs = Hidden / Panel;  // Wide: columns of a gate that a task has
static_assert(Scored == 32 && Chosen == 40 && Ups == 8 && Downs == 64);
template <int Eights>
constexpr int Lines = Rows * Eights;
template <int Eights>
constexpr int Jobs = Lines<Eights> * Picks;
// The counts in `work`: the next task, and the blocks that are through.
enum { Next = 0, Through = 64, Counts = 352 };
constexpr unsigned Fault = 40;  // of a wait that does not end

struct Round {
  int rank, rows;
  void* state;
  const half *router, *gate, *up, *bypass, *down;  // of gate and up this card's share
  const uint2 *w13, *w2;
  const uint8_t *s13, *s2;
  const float *g13, *g2;
  float4* scores;
  half* middle;
  unsigned* work;
};

// What a round's rows have chosen, as every block works it out for itself.
template <int Eights>
struct alignas(16) Plan {
  static constexpr int R = Lines<Eights>;
  float weight[Jobs<Eights>][R];  // what an expert counts for each row, times the scale of its last matrix; 0 for a row that did not choose it
  float gain[R];                  // what the shared one counts
  float scale[Jobs<Eights>];      // of gate and up
  uint8_t expert[Jobs<Eights>];   // which, in the order of their numbers
  uint8_t some[Jobs<Eights>];     // a row that has chosen it
  int jobs;                       // so many that some row has chosen
  // The first number behind their gates and ups. Read again at every task: kept, it would hold a register through all of them, of which sixteen rows leave none.
  __device__ __forceinline__ int ups() const { return Chosen + *const_cast<const volatile int*>(&jobs) * Ups; }
};

constexpr int Places = Middle / 8;  // of what gate and up let through, in eights of a row; a launch's rows lie together

// The warps' tiles of eight rows and 32 columns. Every other row turns its columns by four, so that the threads that write together need each
// bank only twice.
using Tiles = float[Warps][Rows][Panel];
__device__ __forceinline__ int place(int row, int column) { return column ^ ((row & 1) * 4); }
__device__ __forceinline__ void put(Tiles& tiles, int part, const Tile& t, float upper = 1.f, float lower = 1.f) {
  const Seat seat(self() & 31);
  float(&to)[Rows][Panel] = tiles[part];
  const int c = place(seat.row, seat.column), d = place(seat.row, seat.column + 4);
  *reinterpret_cast<float2*>(&to[seat.row][c]) = make_float2(t.v0 * upper, t.v1 * upper);
  *reinterpret_cast<float2*>(&to[seat.row][d]) = make_float2(t.v4 * upper, t.v5 * upper);
  *reinterpret_cast<float2*>(&to[seat.row + 2][c]) = make_float2(t.v2 * lower, t.v3 * lower);
  *reinterpret_cast<float2*>(&to[seat.row + 2][d]) = make_float2(t.v6 * lower, t.v7 * lower);
}
// Of a warp's row and a lane's column, these parts in their order, added to `sum`.
template <int Parts>
__device__ __forceinline__ float add_to(float sum, const Tiles& tiles, int first, int row) {
  const int c = place(row, self() & 31);
#pragma unroll
  for (int k = 0; k < Parts; ++k) sum += tiles[first + k][row][c];
  return sum;
}

template <int Eights>
struct Hall {
  static constexpr int R = Lines<Eights>, Sheets = 3 - Eights;  // Sheets: of tiles, in turn; with sixteen rows there is room for one only
  union {
    // While gates and ups are taken: the round's rows, all of them together for every eight places, so that nothing but weights is asked of a
    // memory that is busy with them.
    struct {
      uint4 x[Line][R];
      union {
        Piece sums[Sides][8][Eights];
        Piece tiles[Sheets][Eights][2 * Warps];
        // While the choice is made: the best of each eight, a row's scores that are not below the eighth best of these, and whose they are.
        struct {
          float first[R][32], few[R][8 * Picks], best[R][Picks], share[R][Picks], down[Experts], sums[Warps][R];
          uint8_t expert[R][8 * Picks], taken[Experts], place[Experts];
          int who[R][Picks];
          union {
            int many[Experts / 32];
            int4 many4[Experts / 128];
          };
        } choice;
      };
    } first;
    struct {
      uint4 in[Warps][Places][R];
      Tiles tiles;
      half own[R][Told];
    } last;
    mixer::Hall<Eights> mixing[Sides];
    struct {
      Piece sums[Eights][4 * Warps];
      float value[R][8], line[R][8];
      uint8_t place[R][8];
    } score;
  };
  Plan<Eights> plan;
  int task, ahead[2];  // ahead: the numbers that are asked for early, in turn, so that nobody reads one that is just being written
};
static_assert(sizeof(Hall<1>) <= 96 << 10 && sizeof(Hall<2>) <= 96 << 10);

// Where a job's middle has its rows' halves from this column on.
template <int Eights>
__device__ __forceinline__ int middle_at(int number, int row, int column) {
  return ((number * Places + column / 8) * Lines<Eights> + row) * 8 + column % 8;
}

// A round's scores of eight experts: every group of lanes has 32 places. Then a row's eight in their order, the best first, on a tie the
// lower expert: so that the choice has 32 lists that begin with their best. One that is no number leaves none at the head of its list.
template <int Eights, class Given, class Ask>
__device__ __forceinline__ void score(const Round& a, const Given& given, Hall<Eights>& hall, int panel, const Ask& ask) {
  constexpr int Pieces = 4 * Warps, Own = Line / Pieces;
  const int t = self(), lane = t & 31, line = line_of(lane), row = t >> 5, piece = row * 4 + (lane >> 2 & 3);
  auto& in = hall.score;
  const uint4* w = as<uint4>(a.router) + (panel * 8 + line) * Line + piece * Own;
  uint4 u[Own], v[Eights][Own]{};
#pragma unroll
  for (int i = 0; i < Own; ++i) u[i] = __ldcs(w + i);
  given.sign(panel);
#pragma unroll
  for (int e = 0; e < Eights; ++e) given.template every<1>(v[e], min(e * Rows + line, a.rows - 1), piece * Own);  // a missing row is the last one again
#pragma unroll
  for (int e = 0; e < Eights; ++e) {
    Tile sum;
    sum.clear();
#pragma unroll
    for (int i = 0; i < Own; ++i) eight(sum, v[e][i], u[i]);
    put_piece(in.sums[e], piece, sum);
  }
  __syncthreads();
  ask();
  if (row >= a.rows) return;
  const int own = lane & 7, part = lane >> 3;
  float total = 0.f;
#pragma unroll
  for (int i = 0; i < Pieces / 4; ++i) total += reinterpret_cast<const float*>(&Turned(part * (Pieces / 4) + i).of(in.sums[row / Rows][part * (Pieces / 4) + i], row % Rows, own / 2))[own % 2];
  total += __shfl_xor_sync(~0u, total, 8), total += __shfl_xor_sync(~0u, total, 16);
  if (lane >= 8) total = 0.f;
  const bool bad = __any_sync(~0u, !isfinite(total));
  if (lane < 8) in.value[row][lane] = total;
  __syncwarp();
  if (lane < 8) {
    int above = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float other = in.value[row][j];
      above += other > total, above += other == total && j < lane;
    }
    if (bad) above = lane, total = CUDART_NAN_F;
    in.line[row][above] = total, in.place[row][above] = lane;
  }
  __syncwarp();
  float4* lists = a.scores + row * Scored * 3;
  if (lane < 2) tell(lists + lane * Scored + panel, shown(reinterpret_cast<const float4*>(in.line[row])[lane]));
  if (lane == 2) tell(lists + 2 * Scored + panel, *reinterpret_cast<const uint2*>(in.place[row]));  // of its two words neither can be 0
}

// The round's rows as gates and ups take them; a missing row is the last one again. `seen`: this block has had them before.
template <int Eights, class Given>
__device__ __forceinline__ void bring_rows(const Round& a, const Given& given, Hall<Eights>& hall, bool seen) {
  constexpr int R = Lines<Eights>, Steps = Line * R / Threads;
  const int t = self();
  if (!seen) given.sign(blockIdx.x);
  uint4 got[Steps];
  given.template every<Threads / R>(got, min(t % R, a.rows - 1), t / R);
#pragma unroll
  for (int i = 0; i < Steps; ++i) (&hall.first.x[0][0])[t + i * Threads] = got[i];
  __syncthreads();
}

// What gate and up let through, two columns of a row.
__device__ __forceinline__ unsigned let_through(float2 g, float2 u) {
  const auto passed = [](float g, float u) { return g / (1.f + expf(-g)) * u; };
  return shown(as_bits(__floats2half2_rn(passed(g.x, u.x), passed(g.y, u.y))));
}

// The shared expert's gate and up for eight columns a side: each has four warps with 512 places. `bring` gets the rows, once the first weights are on their way.
template <int Eights, class Bring, class Ask>
__device__ __forceinline__ void shared_up(const Round& a, Hall<Eights>& hall, int column, const Bring& bring, const Ask& ask) {
  constexpr int Half = 4, Pieces = 4 * Half, Own = Line / Pieces, Window = 8;  // Half: the warps of a matrix
  const int t = in_side(), lane = t & 31, line = line_of(lane), warp = t >> 5, piece = warp % Half * 4 + (lane >> 2 & 3);
  auto& sums = hall.first.sums[side()];
  const uint4* w = as<uint4>(warp / Half ? a.up : a.gate) + (column * 8 + line) * Line + piece * Own;
  const uint4* x = &hall.first.x[piece * Own][line];
  uint4 held[Window];
#pragma unroll
  for (int i = 0; i < Window; ++i) held[i] = __ldcs(w + i);
  bring();
  Tile sum[Eights];
#pragma unroll
  for (int e = 0; e < Eights; ++e) sum[e].clear();
#pragma unroll 1
  for (int first = 0; first < Own; first += Window)
#pragma unroll
    for (int i = 0; i < Window; ++i) {
#pragma unroll
      for (int e = 0; e < Eights; ++e) eight(sum[e], x[(first + i) * Lines<Eights> + e * Rows], held[i]);
      if (first + Window < Own) held[i] = __ldcs(w + first + i + Window);
    }
#pragma unroll
  for (int e = 0; e < Eights; ++e) {
    add_groups(sum[e]);
    if (!(lane & 12)) put_group(sums[warp][e], sum[e]);
  }
  __syncthreads();
  ask();
  if (warp < Eights) {
    const int row = lane / 4, pair = lane % 4;
    float2 g{}, u{};
#pragma unroll
    for (int k = 0; k < Half; ++k) {
      const float2 p = sums[k][warp][row][pair], q = sums[Half + k][warp][row][pair];
      g.x += p.x, g.y += p.y, u.x += q.x, u.y += q.y;
    }
    tell(a.middle + middle_at<Eights>(Jobs<Eights>, warp * Rows + row, column * 8) + pair * 2, let_through(g, u));
  }
}

// This thread's places of the small row that says how much the shared expert counts. They are asked for before anything is waited for: behind the chosen experts' weights so few
// bytes take 3 us to come.
template <int Eights>
struct Bypass {
  static constexpr int R = Lines<Eights>, Groups = 32 / R, Each = Line / 64;  // a warp has all rows, and of each four times four eights of places
  uint4 of[Eights][Each];
  __device__ __forceinline__ static int group(int e) { return (self() >> 5) * 4 + (self() & 31) / R * (4 / Groups) + e; }
  __device__ __forceinline__ explicit Bypass(const Round& a) {
#pragma unroll
    for (int e = 0; e < Eights; ++e)
#pragma unroll
      for (int i = 0; i < Each; ++i) of[e][i] = __ldcs(as<uint4>(a.bypass) + group(e) + i * 64);
  }
  // The sum is made in the same order with eight rows and with sixteen.
  __device__ __forceinline__ float sum(const Hall<Eights>& hall) const {
    float part[Eights];
#pragma unroll
    for (int e = 0; e < Eights; ++e) {
      part[e] = 0.f;
#pragma unroll
      for (int i = 0; i < Each; ++i) {
        const uint4 p = hall.first.x[group(e) + i * 64][(self() & 31) % R], q = of[e][i];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 u = as_floats(reinterpret_cast<const unsigned*>(&p)[j]), v = as_floats(reinterpret_cast<const unsigned*>(&q)[j]);
          part[e] = fmaf(u.x, v.x, part[e]), part[e] = fmaf(u.y, v.y, part[e]);
        }
      }
    }
    float sum = Eights == 2 ? part[0] + part[Eights - 1] : part[0];
    if (Eights == 1) sum += __shfl_xor_sync(~0u, sum, 8);
    return sum + __shfl_xor_sync(~0u, sum, 16);
  }
};

// How many of four numbers stand above `mine`, which has the place `own` among all: of two alike the one with the lower place does. No branch: all wait for who asks this.
__device__ __forceinline__ int above(float4 of, float mine, int first, int own) {
  const auto one = [&](float v, int place) { return int(v > mine) | (int(v == mine) & int(place < own)); };
  return one(of.x, first) + one(of.y, first + 1) + (one(of.z, first + 2) + one(of.w, first + 3));
}

// Which experts the rows have chosen: the eight best of a row's 256 scores, a warp a row; on a tie the lowest expert. A score that is no number sends the row
// to the experts 0 to 7 with weights that are none either: so the fault is seen at the end, and every address stays good. Every block comes to the same.
//
// This is a part of the way that everything waits for, and nobody can do it for another block faster than that does it itself: so it has only what the first weights are
// asked for with, in few steps and without a branch; the rest is weigh()'s.
template <int Eights>
__device__ __forceinline__ int choose(const Round& a, Hall<Eights>& hall, const Bypass<Eights>& bypass) {
  constexpr int R = Lines<Eights>;
  const int t = self(), lane = t & 31, row = t >> 5;
  auto& in = hall.first.choice;
  auto& plan = hall.plan;
  // What can be had and made before the scores are there.
  const float up_by = t < Experts ? a.g13[t] : 0.f, down_by = t < Experts ? a.g2[t] : 0.f;
#pragma unroll
  for (int i = 0; i < int(sizeof(plan.weight)) / 16; i += Threads)
    if (t + i < int(sizeof(plan.weight)) / 16) reinterpret_cast<float4*>(plan.weight)[t + i] = {};
  if (row < R) reinterpret_cast<float2*>(in.few[row])[lane] = make_float2(-CUDART_INF_F, -CUDART_INF_F);
  const float counted = bypass.sum(hall);
  if (lane < R) in.sums[row][lane] = counted;
  if (row < a.rows) {
    // A lane has one list of eight. How many lists begin with a better score?
    const float4* lists = a.scores + row * Scored * 3 + lane;
    uint4 front{}, back{};
    uint2 place{};
    await([&] {
      if (!there(front)) front = look4(lists);
      if (!there(back)) back = look4(lists + Scored);
      if (!there(place)) place = look2(lists + 2 * Scored);
      return there(front) && there(back) && there(place);
    }, a.state);
    const float value[8] = {__uint_as_float(front.x), __uint_as_float(front.y), __uint_as_float(front.z), __uint_as_float(front.w),
                            __uint_as_float(back.x),  __uint_as_float(back.y),  __uint_as_float(back.z),  __uint_as_float(back.w)};
    in.first[row][lane] = value[0];
    const bool bad = __any_sync(~0u, !isfinite(value[0]));
    int lists_above = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float4 w = reinterpret_cast<const float4*>(in.first[row])[j];
      lists_above += (w.x > value[0]) + (w.y > value[0]) + ((w.z > value[0]) + (w.w > value[0]));
    }
    unsigned eighth = __ballot_sync(~0u, lists_above == Picks - 1);
    if (!eighth || __popc(__ballot_sync(~0u, lists_above < Picks)) != Picks) {  // two lists begin alike, or one is no number: once more, with the place in the count
      lists_above = 0;
#pragma unroll 1
      for (int j = 0; j < 8; ++j) lists_above += above(reinterpret_cast<const float4*>(in.first[row])[j], value[0], 4 * j, lane);
      eighth = __ballot_sync(~0u, lists_above == Picks - 1);
    }
    if (!bad) {
      // None of a list behind the eighth can be among the best, nor a score below the eighth list's first. What is left goes one behind the other, the lower experts first: so of two
      // alike the one that stands before is the lower.
      const float least = __shfl_sync(~0u, value[0], __ffs(eighth) - 1);
      int own = 0, before = 0, many = 0;
#pragma unroll
      for (int i = 0; i < 8; ++i) own += int(value[i] >= least);
      own = lists_above < Picks ? own : 0;
#pragma unroll
      for (int bit = 0; bit < 4; ++bit) {
        const unsigned with = __ballot_sync(~0u, own >> bit & 1);
        before += __popc(with & ((1u << lane) - 1u)) << bit, many += __popc(with) << bit;
      }
#pragma unroll
      for (int i = 0; i < 8; ++i)
        if (i < own) in.few[row][before + i] = value[i], in.expert[row][before + i] = lane * 8 + ((i < 4 ? place.x >> i * 8 : place.y >> (i * 8 - 32)) & 7);
      __syncwarp();
      // Seldom more than a dozen are left; behind them stand none. A score's place is the number of those above it.
#pragma unroll 1
      for (int one = lane; one < many; one += 32) {
        const float v = in.few[row][one];
        const int e = in.expert[row][one];
        int place = 0;
#pragma unroll 1
        for (int from = 0; from < many; from += 16)
#pragma unroll
          for (int k = 0; k < 4; ++k) place += above(reinterpret_cast<const float4*>(in.few[row] + from)[k], v, from + 4 * k, one);
        if (place < Picks) in.best[row][place] = v, in.who[row][place] = e, in.taken[e] = 1;
      }
    } else if (lane < Picks) {
      in.best[row][lane] = CUDART_NAN_F, in.who[row][lane] = lane, in.taken[lane] = 1;
    }
  }
  __syncthreads();
  // The chosen ones in the order of their numbers, a thread an expert.
  const bool chosen = t < Experts && in.taken[t];
  const unsigned with = __ballot_sync(~0u, chosen);
  if (t < Experts) in.down[t] = down_by * Undone;
  if (t < Experts && !lane) in.many[row] = __popc(with);
  if (row < a.rows && lane < Picks) in.share[row][lane] = expf(in.best[row][lane] - in.best[row][0]);
  if (t >= Threads - 32 && lane < R) {
    float all = 0.f;
#pragma unroll
    for (int k = 0; k < Warps; ++k) all += in.sums[k][lane];
    plan.gain[lane] = 1.f / (1.f + expf(-all));
  }
  __syncthreads();
  const int4 first = in.many4[0], second = in.many4[1];
  const auto until = [&](int warp) { return (warp > 0 ? first.x : 0) + (warp > 1 ? first.y : 0) + (warp > 2 ? first.z : 0) + (warp > 3 ? first.w : 0) + (warp > 4 ? second.x : 0) + (warp > 5 ? second.y : 0) + (warp > 6 ? second.z : 0); };
  const int before = until(row) + __popc(with & ((1u << lane) - 1u)), all = first.x + first.y + (first.z + first.w) + (second.x + second.y + (second.z + second.w));
  if (chosen) in.place[t] = before, plan.expert[before] = t, plan.scale[before] = up_by * Undone;
  if (!t) plan.jobs = all;
  __syncthreads();
  return all;
}

// What the chosen ones count for each row, and the shared one. There is time for it while the first weights are on their way.
template <int Eights>
__device__ __forceinline__ void weigh(const Round& a, Hall<Eights>& hall) {
  const int t = self(), lane = t & 31, warp = t >> 5;
  auto& in = hall.first.choice;
  auto& plan = hall.plan;
  if (warp < a.rows && lane < Picks) {
    float total = 0.f;
#pragma unroll
    for (int j = 0; j < Picks; ++j) total += in.share[warp][j];
    const int e = in.who[warp][lane];
    plan.weight[in.place[e]][warp] = in.share[warp][lane] / total * in.down[e], plan.some[in.place[e]] = warp;
  }
  __syncthreads();
}

// Of eight rows and 32 columns each. A step that adds to the sum of the step before waits for it; the other warps have work meanwhile.
template <int Eights>
struct Sums {
  Tile of[Eights];
  __device__ __forceinline__ void clear() {
#pragma unroll
    for (int e = 0; e < Eights; ++e) of[e].clear();
  }
  // Sixteen places of a matrix in panels, for all rows, whose places `x` gives for the first and the second eight of them: a weight is unpacked once.
  template <class X>
  __device__ __forceinline__ void add(const X& x, uint2 codes, uint8_t scale) {
    const half2 by = plain_scale_pair(scale);
#pragma unroll
    for (int second = 0; second < 2; ++second) {
      const uint4 w = eight_of_panel(second ? codes.y : codes.x, by);
#pragma unroll
      for (int e = 0; e < Eights; ++e) eight(of[e], x(second, e), w);
    }
  }
};

constexpr int None = -1;  // no number
// Whether a block asks for its second number before it has made the choice. With sixteen rows that costs more than it brings (MEASURED, 2.5 us a layer).
template <int Eights>
constexpr bool Early = Eights == 1;

// All that is done with the chosen experts, a task after the other, from the one on that this block has taken until none is left: the number behind them.
//   up to ups()    gates and ups, sixteen columns of each, eight tasks an expert. A warp has one of the two matrices, and an eighth of the places
//   from there on  the last matrices, 32 columns of all experts a task: sixteen experts behind each other, a warp each, and each as soon as its gate and up are there. In front of them
//                  the shared expert's, whose places the warps share. Then the block tells all cards what this one has. What comes out of that goes on to the next mixers.
//
// Eight steps' weights of a warp are on their way, not more: what is asked of the memory beyond what it can do in its own answering time only makes everybody's next request wait. A step's
// place is filled again as soon as it is empty, with what the task behind this one takes. So a block has to know that one's number early: it asks for it while the task before is at work, for
// behind so many weights a small answer takes 3 us to come (MEASURED, a V100, 2026-12-30), and all warps would wait for it.
//
// A row's experts are added in the order of their numbers: so its sum stays in one block, from the first expert to the last.
template <int Eights, class Next, class Take>
__device__ __forceinline__ int routed(const Round& a, const Next& next, Hall<Eights>& hall, int task, const Take& take) {
  constexpr int R = Lines<Eights>, Window = 8, Matrix = Middle * (Hidden / 16), Brought = Places * Rows / 32;  // Matrix: the pairs of numbers that a gate has
  static_assert(Hidden / 16 / Warps == Window && Middle / 16 == Window);
  const auto& plan = hall.plan;
  const int t = self(), lane = t & 31, warp = t >> 5, line = line_of(lane), row = warp;
  const Seat seat(lane);
  struct Step {
    uint2 codes;
    uint8_t scale;
  } held[Window]{};
  struct Where {
    const uint2* codes;
    const uint8_t* scales;
  };
  // A panel of a gate has 32 columns, a step of it sixteen places of these: 256 bytes, of which the first half has the first four of every eight columns (docs/formats.md). That is what the
  // even tasks take. Two groups of lanes take them from one step, the other two from one of other places.
  const int places = warp % 8 * 2 + (lane >> 3 & 1), source = line + (lane >> 2 & 1) * 8;
  // Where a thread's weights are, eight steps behind each other: of gates and ups those of a task, of last matrices those of a turn.
  const auto weights = [&](int task, int turn, int ups) -> Where {
    if (task < ups) {
      const int number = task - Chosen, part = number % Ups;
      const int from = (2 * int(plan.expert[number / Ups]) + warp / 8) * Matrix + (part / 2 * (Hidden / 16) + places * Window) * 32 + part % 2 * 16 + source;
      return {a.w13 + from, a.s13 + from};
    }
    const int from = (int(plan.expert[turn * Warps + warp]) * Downs + task - ups) * Window * 32 + lane;
    return {a.w2 + from, a.s2 + from};
  };
  const auto load = [&](const Where& from, int i) { held[i] = {__ldcs(from.codes + i * 32), __ldcs(from.scales + i * 32)}; };
  // Whether this warp has something to do in a turn of last matrices.
  const auto has = [&](int turn, int ups) { return (turn * Warps + warp) * Ups < ups - Chosen; };

  // What a turn of the last matrices takes: a warp's rows of what its expert's gate and up let through. They are asked for before the weights are.
  //
  // Only rows that have chosen the expert are wanted, two of sixteen: to bring all of them to 64 blocks is more than all these weights are. With sixteen rows a thread whose row is none
  // of these asks for nothing. That is a branch, at whose end a warp waits for all that is on its way: with eight rows this costs more than the rows, and there such a thread asks for what
  // its neighbour does ask for, which costs nothing more either (MEASURED, a V100, 2026-12-30: us a layer, 16 rows 145.2 -> 141.1 and 142.6, 8 rows 88.7 -> 92.8 and 88.3).
  uint4 rows[Eights][Brought]{};
  const auto look_for = [&](int turn, bool weighed = true) {
    const int number = min(turn * Warps + warp, Jobs<Eights> - 1), own = lane % R;
    const bool wanted = !weighed || plan.weight[number][own] != 0.f;
    const uint4* const from = as<uint4>(a.middle) + number * Places * R + lane - own + (Eights == 2 || wanted ? own : plan.some[number]);
    bool all = true;
    if (Eights == 1 || wanted)
#pragma unroll
      for (int e = 0; e < Eights; ++e)
#pragma unroll
        for (int i = 0; i < Brought; ++i)
          if (!there(rows[e][i])) rows[e][i] = look4(from + (e * Brought + i) * 32), all = all && there(rows[e][i]);
    return all;
  };

  int then = Early<Eights> ? hall.ahead[1] : None;
  unsigned asked = 0;  // of one thread
  const bool known = then != None;
  {
    const int ups = plan.ups();
    if (!known && task < ups && !t) asked = take();
    if (task >= ups && task < ups + Downs && has(0, ups)) look_for(0, false);
    if (task < ups || (task < ups + Downs && has(0, ups))) {
      const Where from = weights(task, 0, ups);
#pragma unroll
      for (int i = 0; i < Window; ++i) load(from, i);
    }
  }
  weigh(a, hall);
  if (!known && task < plan.ups()) {
    if (!t) hall.ahead[1] = asked;
    __syncthreads();
    then = hall.ahead[1];
  }
#pragma unroll 1
  for (int turn = 0; task < plan.ups(); turn ^= 1) {
    const int ups = plan.ups();
    const bool gate_behind = then < ups, last_behind = !gate_behind && then < ups + Downs && has(0, ups);
    if (gate_behind && !t) asked = take();
    if (last_behind) look_for(0);
    const Where from = weights(min(then, ups + Downs - 1), 0, ups);
    const uint4* const x = &hall.first.x[places * Window * 2][line];
    Sums<Eights> sum;
    sum.clear();
#pragma unroll
    for (int i = 0; i < Window; ++i) {
      sum.add([&](int second, int e) { return x[(2 * i + second) * R + e * Rows]; }, held[i].codes, held[i].scale);
      if (gate_behind || last_behind) load(from, i);
    }
    // The two halves of a warp have the same columns.
    if (Hall<Eights>::Sheets == 1) __syncthreads();  // whoever added up the tiles of the task before has read them
    auto& tiles = hall.first.tiles[turn % Hall<Eights>::Sheets];
#pragma unroll
    for (int e = 0; e < Eights; ++e) {
      Tile& tile = sum.of[e];
      const auto both = [](float& v) { v += __shfl_xor_sync(~0u, v, 8); };
      both(tile.v0), both(tile.v1), both(tile.v2), both(tile.v3), both(tile.v4), both(tile.v5), both(tile.v6), both(tile.v7);
      if (!(lane & 8)) put_piece(tiles[e], warp / 8 * 16 + (lane >> 2 & 1) * 8 + warp % 8, tile);
    }
    if (gate_behind && !t) hall.ahead[turn] = asked;
    __syncthreads();
    const int behind = gate_behind ? hall.ahead[turn] : None;
    if (warp < 2 * Eights) {
      const int half = warp & 1, e = warp >> 1, line = lane >> 2, pair = lane & 3, number = (task - Chosen) / Ups, part = (task - Chosen) % Ups;
      const float scale = plan.scale[number];
      const auto sum_of = [&](int matrix) {
        const float2 v = all_of<8>(tiles[e], matrix * 16 + half * 8, line, pair);
        return make_float2(v.x * scale, v.y * scale);
      };
      const float2 g = sum_of(0), u = sum_of(1);
      tell(a.middle + middle_at<Eights>(number, e * Rows + line, part / 2 * Panel + half * 16 + pair / 2 * 8) + part % 2 * 4 + pair % 2 * 2, let_through(g, u));
    }
    task = then, then = behind;
  }
  __syncthreads();
#pragma unroll 1
  while (task < plan.ups() + Downs) {
    const int ups = plan.ups(), panel = task - ups, turns = ((ups - Chosen) / Ups + Warps - 1) / Warps;  // turns: of sixteen experts
    uint4(&in)[Places][R] = hall.last.in[warp];
    auto& tiles = hall.last.tiles;
    float sum = 0.f, others = 0.f, upper[Eights], lower[Eights];
    // Tiles, of each eight of rows one behind the other, into the sums of the rows. What an expert gives for a row that did not choose it may be no number.
    const auto gather = [&](float& sum, Tile(&of)[Eights], bool all) {
#pragma unroll
      for (int e = 0; e < Eights; ++e) {
        Tile& tile = of[e];
        if (!all && upper[e] == 0.f) tile.v0 = tile.v1 = tile.v4 = tile.v5 = 0.f;
        if (!all && lower[e] == 0.f) tile.v2 = tile.v3 = tile.v6 = tile.v7 = 0.f;
        put(tiles, warp, tile, upper[e], lower[e]);
        __syncthreads();
        if (row / Rows == e) sum = add_to<Warps>(sum, tiles, 0, row % Rows);
        __syncthreads();
      }
    };
    // The shared expert's part: it has been there for long. Its weights are asked for in the last turn, when no others are any more, and it is added when these have been used.
    uint4 w{}, x[Eights]{};
    const auto look_for_shared = [&] {
      const uint4* const from = as<uint4>(a.middle) + (Jobs<Eights> * Places + warp) * R + line;
      bool all = true;
#pragma unroll
      for (int e = 0; e < Eights; ++e)
        if (!there(x[e])) x[e] = look4(from + e * Rows), all = all && there(x[e]);
      return all;
    };
    const auto ask_shared = [&] {
      w = __ldcs(as<uint4>(a.down) + (panel * Panel + (lane >> 2 & 3) * 8 + line) * (512 / 8) + a.rank * Places + warp);
      look_for_shared();
    };
    const auto add_shared = [&] {
      await(look_for_shared, a.state);
      Tile tile[Eights];
#pragma unroll
      for (int e = 0; e < Eights; ++e) tile[e].clear(), eight(tile[e], x[e], w), upper[e] = plan.gain[e * Rows + seat.row], lower[e] = plan.gain[e * Rows + seat.row + 2];
      gather(others, tile, true);
    };
    constexpr bool Late = Eights == 1;  // with sixteen rows no register is left for it
    if (!Late) ask_shared(), add_shared();
#pragma unroll 1
    for (int turn = 0; turn < turns; ++turn) {
      const bool ends = turn + 1 == turns, takes = has(turn, ups), more = !ends && has(turn + 1, ups);
      if (takes) await([&] { return look_for(turn); }, a.state);
      const float* const by = plan.weight[min(turn * Warps + warp, Jobs<Eights> - 1)] + seat.row;
#pragma unroll
      for (int e = 0; e < Eights; ++e) {
        upper[e] = takes ? by[e * Rows] : 0.f, lower[e] = takes ? by[e * Rows + 2] : 0.f;
#pragma unroll
        for (int i = 0; i < Brought; ++i) (&in[0][0])[lane + (e * Brought + i) * 32] = rows[e][i], rows[e][i] = {};
      }
      if (more) look_for(turn + 1);
      if (ends && !t && then == None) asked = take();
      if (Late && ends) ask_shared();
      __syncwarp();
      const Where from = weights(task, min(turn + 1, turns - 1), ups);
      Sums<Eights> sums;
      sums.clear();
#pragma unroll
      for (int i = 0; i < Window; ++i) {
        if (takes) sums.add([&](int second, int e) { return in[2 * i + second][e * Rows + line]; }, held[i].codes, held[i].scale);
        if (more) load(from, i);
      }
      gather(sum, sums.of, false);
    }
    if (Late) add_shared();
    if (row < R) hall.last.own[row][lane] = __float2half_rn(sum + others);
    if (!t) hall.ahead[0] = then == None ? int(asked) : then;
    __syncthreads();
    then = hall.ahead[0];
    if (then < ups + Downs && has(0, ups)) {
      look_for(0);
      const Where from = weights(then, 0, ups);
#pragma unroll
      for (int i = 0; i < Window; ++i) load(from, i);
    }
    if (warp < Cards * Eights) mixer::send(next, next.page(), panel, hall.last.own, here(warp));
    __syncthreads();
    task = then, then = None;
  }
  return task;
}

// What a block does for the layer, until it has a number that belongs to the mixer behind it. It comes with the first number that it has taken.
template <int Eights, class Given, class Next, class Take>
__device__ __forceinline__ mixer::Number layer(const Round& a, const Given& given, const Next& next, Hall<Eights>& hall, int task, const Take& take) {
  unsigned number = 0;
  const auto ask = [&] {
    if (!self()) number = take();
  };
  bool rows = false;
  const bool scored = task < Scored;  // so it has seen the rows
  // No expert is taken yet: before a barrier that comes anyway, for behind it each row's warp marks its own.
  const auto none_taken = [&] {
    if (self() < Experts) hall.first.choice.taken[self()] = 0;
  };
  const auto bring = [&] {
    if (!rows) none_taken(), bring_rows(a, given, hall, scored), rows = true;
  };
#pragma unroll 1
  while (task < Chosen) {
    if (task < Scored) score(a, given, hall, task, ask);
    else shared_up(a, hall, (task - Scored) * Sides + side(), bring, ask);
    __syncthreads();
    if (!self()) hall.task = number;
    none_taken();
    __syncthreads();
    task = hall.task;
  }
  // Whose first number is a gate's in any case asks for the next one as well while there is time: a round chooses eight experts at least.
  if (Early<Eights> && !self()) hall.ahead[1] = task < Chosen + Picks * Ups ? int(take()) : None;
  const Bypass<Eights> bypass(a);
  bring();
  choose(a, hall, bypass);
  const int behind = routed(a, next, hall, task, take);
  return {behind, hall.plan.ups() + Downs};
}

// The last block that leaves makes all words nothing again that say themselves that they are there. It has made the plan, as all have.
template <int Eights>
__device__ __forceinline__ void clear(const Round& a, const Plan<Eights>& plan) {
  constexpr int R = Lines<Eights>;
  const int t = self();
  const auto none = [&](void* from, int words) {
#pragma unroll 1
    for (int i = t; i < words; i += Threads) static_cast<uint4*>(from)[i] = {};
  };
  none(a.scores, a.rows * Scored * 3), none(a.middle, plan.jobs * Places * R), none(a.middle + Jobs<Eights> * Places * R * 8, Places * R);
  if (t < Counts) a.work[t] = 0;
}

}  // namespace honeypot::qwen::moe
