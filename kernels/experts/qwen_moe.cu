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
//   32..39    the shared expert's gate and up, sixteen columns of each, when half the scores are there: before that they would only be in the
//             router's way
//   40        when all scores are there: the choice for all rows, the plan, then the weights and the shared expert's gains
//   41..      the chosen experts' gates and ups, 32 columns of each a task, four tasks an expert, each as soon as its expert is known
//   then      the last matrices, 32 columns a task, of all chosen experts, sixteen at a time and each sixteen as soon as their gates and ups
//             are there, and of the shared one; so the sum over the experts never leaves the block, which then tells all cards
//   then      the mixer's parts, one for each side of the block (links/qwen_mixer.cuh)
// A task waits only for lower numbers, here or on another card: so nobody waits for ever. A block asks for the next number when the weights
// of its task have come: before that a free one may take it.
//
// A tile of the tensor cores has eight rows; a second one for eight more costs no weights. A row has the same line in all of them, chosen or
// not; what an expert gives for a row that did not choose it is left out of the sum. No list of who has which rows is needed. A row's experts
// are added in the order of their numbers, so that its sum does not depend on the rows beside it.
#include "../common/count.cuh"
#include "../common/door.hpp"
#include "../common/nvfp4.cuh"
#include "../common/tensor.cuh"
#include "../include/experts_doors.h"
#include "../links/qwen_mixer.cuh"

#include <climits>
#include <math_constants.h>

namespace {
using namespace honeypot;
using namespace honeypot::qwen;

constexpr int Picks = 8, Experts = 256;
constexpr int Middle = 512 / Cards, Panel = 32, Line = Hidden / 8;  // Line: a row in fours of pairs
constexpr int Crew = 80, Sides = 2, Threads = 256 * Sides, Warps = Threads / 32;
constexpr int Scored = Experts / 8, SharedUps = Middle / (8 * Sides), Choice = Scored + SharedUps, Chosen = Choice + 1;
constexpr int Ups = Middle / Panel, Downs = Hidden / Panel;
static_assert(Scored == 32 && Chosen == 41 && Ups == 4 && Downs == 64);
template <int Eights>
constexpr int Lines = Rows * Eights;
template <int Eights>
constexpr int Jobs = Lines<Eights> * Picks;
// The counts in `work`: the next task, then what is done, gates and ups for every sixteen experts, then a word for every job: see Todo.
enum { Scores = 16, Plan = 32, Shared = 48, Through = 64, Upped = 80, Todos = 96, Counts = Todos + 2 * Jobs<2> };
static_assert(Counts == 352 && Todos % 2 == 0 && Upped + Jobs<2> / Warps <= Todos);
constexpr unsigned Fault = 40;  // of a wait that does not end

template <class T>
__device__ __forceinline__ const T* at(const void* p) {
  return static_cast<const T*>(p);
}

// What there is to do for an expert, in one word, so that who sees it has all it needs: the expert, how many the round has, and the scale of
// its gate and up. A word is 0 until the plan is made; one behind the last job has only the number of them.
struct Todo {
  unsigned expert : 16, jobs : 16;
  float scale;
};
static_assert(sizeof(Todo) == 8);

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
  static constexpr int R = Lines<Eights>;
  union {
    // While gates and ups are taken: the round's rows, all of them together for every eight places, so that nothing but weights is asked of a
    // memory that is busy with them.
    struct {
      uint4 x[Line][R];
      union {
        Tiles tiles;
        Piece sums[Sides][8][Eights];
      };
    } first;
    struct {
      uint4 in[Warps][Places][R];
      Tiles tiles;
    } last;
    mixer::Hall<Eights> mixing[Sides];
    struct {
      Piece sums[Eights][4 * Warps];
      float value[R][8], line[R][8];
      uint8_t place[R][8];
    } score;
    struct {
      float weight[Experts][R];  // 0: not chosen
      uint8_t taken[Experts];
      unsigned chosen[Experts / 32];
      float gain[R];
      float first[R][32], least[R];  // the best of each eight; the eighth best of these
      float few[R][8 * Picks];       // a row's scores that are not below it
      uint8_t expert[R][8 * Picks];
      int many[R][Picks];
      float best[R][Picks], share[R][Picks];
      int who[R][Picks];
    } choice;
  };
  uint16_t experts[Jobs<Eights>];
  Todo todo;
  int task;
};
static_assert(sizeof(Hall<1>) <= 96 << 10 && sizeof(Hall<2>) <= 96 << 10);

// Where a job's middle has its rows' halves from this column on.
template <int Eights>
__device__ __forceinline__ int middle_at(int number, int row, int column) {
  return ((number * Places + column / 8) * Lines<Eights> + row) * 8 + column % 8;
}

// Waits until a word is not 0.
__device__ __forceinline__ Todo told(const unsigned long long* word, void* status) {
  uint64_t end = 0;
  for (unsigned looks = 1;; ++looks) {
    unsigned long long there;
    asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(there) : "l"(word) : "memory");
    if (there) return *reinterpret_cast<const Todo*>(&there);
    if (looks & 63) continue;
    uint64_t now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    if (!end) end = now + Patience;
    if (now > end) {
      atomicCAS(static_cast<unsigned*>(status), 0u, Fault);
      return {};
    }
  }
}

// A round's scores of eight experts: every group of lanes has 32 places. Then a row's eight in their order, the best first, on a tie the
// lower expert: so that the choice has 32 lists that begin with their best. One that is no number leaves none at the head of its list.
template <int Eights, class Ask>
__device__ __forceinline__ void score(const experts_qwen_moe_t& a, Hall<Eights>& hall, int panel, const Ask& ask) {
  constexpr int Pieces = 4 * Warps, Own = Line / Pieces;
  const int t = self(), lane = t & 31, line = line_of(lane), row = t >> 5, piece = row * 4 + (lane >> 2 & 3);
  auto& in = hall.score;
  const uint4* w = at<uint4>(a.router) + (panel * 8 + line) * Line + piece * Own;
  uint4 u[Own], v[Eights][Own];
#pragma unroll
  for (int i = 0; i < Own; ++i) u[i] = __ldcs(w + i);
#pragma unroll
  for (int e = 0; e < Eights; ++e) {
    const uint4* x = at<uint4>(a.hidden) + min(e * Rows + line, a.rows - 1) * Line + piece * Own;  // a missing row is the last one again
#pragma unroll
    for (int i = 0; i < Own; ++i) v[e][i] = x[i];
  }
#pragma unroll
  for (int e = 0; e < Eights; ++e) {
    Tile sum;
    sum.clear();
#pragma unroll
    for (int i = 0; i < Own; ++i) eight(sum, v[e][i], u[i]);
    put_group(in.sums[e], piece, sum);
  }
  __syncthreads();
  ask();
  if (row >= a.rows) return;
  const int own = lane & 7, part = lane >> 3;
  float total = 0.f;
#pragma unroll
  for (int i = 0; i < Pieces / 4; ++i) total += reinterpret_cast<const float*>(in.sums[row / Rows][part * (Pieces / 4) + i][row % Rows])[own];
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
  float4* lists = static_cast<float4*>(a.scores) + row * Scored * 3;
  if (lane < 2) lists[lane * Scored + panel] = reinterpret_cast<const float4*>(in.line[row])[lane];
  if (lane == 2) *reinterpret_cast<uint2*>(lists + 2 * Scored + panel) = *reinterpret_cast<const uint2*>(in.place[row]);
}

// The round's rows as gates and ups take them; a missing row is the last one again. All blocks want the same ones at once: each begins at
// another place.
template <int Eights>
__device__ __forceinline__ void bring_rows(const experts_qwen_moe_t& a, Hall<Eights>& hall) {
  constexpr int R = Lines<Eights>, Steps = Line * R / Threads;
  const int t = self();
  unsigned block;
  asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(block));  // as self(): not kept in registers from the program's start
  const uint4* x = at<uint4>(a.hidden) + min(t % R, a.rows - 1) * Line + t / R;
#pragma unroll
  for (int i = 0; i < Steps; ++i) {
    const unsigned k = (i + block) % Steps;
    (&hall.first.x[0][0])[t + k * Threads] = x[k * (Threads / R)];
  }
  __syncthreads();
}

// The shared expert's gate and up for eight columns a side: each has four warps with 512 places.
template <int Eights, class Ask>
__device__ __forceinline__ void shared_up(const experts_qwen_moe_t& a, Hall<Eights>& hall, int column, const Ask& ask) {
  constexpr int Half = 4, Pieces = 4 * Half, Own = Line / Pieces, Window = 8;  // Half: the warps of a matrix
  const int t = in_side(), lane = t & 31, line = line_of(lane), warp = t >> 5, piece = warp % Half * 4 + (lane >> 2 & 3);
  auto& sums = hall.first.sums[side()];
  const uint4* w = at<uint4>(warp / Half ? a.up : a.gate) + (column * 8 + line) * Line + piece * Own;
  const uint4* x = &hall.first.x[piece * Own][line];
  uint4 held[Window];
#pragma unroll
  for (int i = 0; i < Window; ++i) held[i] = __ldcs(w + i);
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
    if (!(lane & 12)) put_group(sums[warp], e, sum[e]);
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
    const auto passed = [](float g, float u) { return g / (1.f + expf(-g)) * u; };
    half2* to = static_cast<half2*>(a.middle) + middle_at<Eights>(Jobs<Eights>, warp * Rows + row, column * 8) / 2 + pair;
    __stcs(reinterpret_cast<unsigned*>(to), as_bits(__floats2half2_rn(passed(g.x, u.x), passed(g.y, u.y))));
  }
}

// The eight best of a row's 256 scores and their weights, a warp a row; on a tie the lowest expert. A score that is no number sends the row
// to the experts 0 to 7 with weights that are none either: so the fault is seen at the end, and every address stays good.
template <int Eights>
__device__ __forceinline__ void choose(const experts_qwen_moe_t& a, Hall<Eights>& hall) {
  constexpr int R = Lines<Eights>;
  const int t = self(), lane = t & 31, row = t >> 5;
  auto& in = hall.choice;
#pragma unroll
  for (int i = 0; i < Experts * R * 4 / 16; i += Threads)
    if (t + i < Experts * R * 4 / 16) reinterpret_cast<float4*>(in.weight)[t + i] = {};
  float scale_up = 0.f, scale_down = 0.f;
  if (t < Experts) in.taken[t] = 0, scale_up = at<float>(a.g13)[t] * Undone, scale_down = at<float>(a.g2)[t] * Undone;
  float sum = 0.f;
  if (row < a.rows) {
    reinterpret_cast<float2*>(in.few[row])[lane] = make_float2(-CUDART_INF_F, -CUDART_INF_F);
    const uint4* x = at<uint4>(a.hidden) + row * Line + lane;
    const uint4* w = at<uint4>(a.bypass) + lane;
#pragma unroll
    for (int i = 0; i < Line / 32; ++i) {
      const uint4 p = x[i * 32], q = w[i * 32];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 u = as_floats(reinterpret_cast<const unsigned*>(&p)[j]), v = as_floats(reinterpret_cast<const unsigned*>(&q)[j]);
        sum = fmaf(u.x, v.x, sum), sum = fmaf(u.y, v.y, sum);
      }
    }
    sum = warp_sum(sum);
  }
  if (!t) until(static_cast<unsigned*>(a.work) + Scores, Scored, a.state, Fault);
  __syncthreads();
  bool bad = false;
  if (row < a.rows) {
    // A lane has one list of eight. How many lists begin with a better score?
    const float4* lists = at<float4>(a.scores) + row * Scored * 3 + lane;
    const float4 front = __ldcg(lists), back = __ldcg(lists + Scored);
    const uint2 place = __ldcg(reinterpret_cast<const uint2*>(lists + 2 * Scored));
    const float value[8] = {front.x, front.y, front.z, front.w, back.x, back.y, back.z, back.w};
    bad = __any_sync(~0u, !isfinite(value[0]));
    in.first[row][lane] = value[0];
    __syncwarp();
    int above = __popc(__match_any_sync(~0u, value[0]) & ((1u << lane) - 1u));  // of two alike the lower expert's
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float4 w = reinterpret_cast<const float4*>(in.first[row])[j];
      above += w.x > value[0], above += w.y > value[0], above += w.z > value[0], above += w.w > value[0];
    }
    // None of a list behind the eighth can be among the best, nor a score below the eighth list's first.
    if (above == Picks - 1) in.least[row] = value[0];
    __syncwarp();
    if (!bad) {
      // What is left of the eight lists, one behind the other, the lower experts first: so of two alike the one that stands before is the lower.
      const bool counts = above < Picks;
      const unsigned lower = __ballot_sync(~0u, counts) & ((1u << lane) - 1u);
      int own = 0;
      if (counts) {
        const float least = in.least[row];
#pragma unroll
        for (int i = 0; i < 8; ++i) own += value[i] >= least;
        in.many[row][__popc(lower)] = own;
      }
      __syncwarp();
      int before = 0, many = 0;
#pragma unroll
      for (int k = 0; k < Picks; ++k) {
        const int n = in.many[row][k];
        before += k < __popc(lower) ? n : 0, many += n;
      }
      if (counts) {
#pragma unroll
        for (int i = 0; i < 8; ++i)
          if (i < own) {
            const unsigned which = i < 4 ? place.x >> i * 8 : place.y >> (i * 8 - 32);
            in.few[row][before + i] = value[i], in.expert[row][before + i] = lane * 8 + (which & 7);
          }
      }
      __syncwarp();
      // Seldom more than a dozen are left; behind them stand none. A score's place is the number of those above it.
#pragma unroll 1
      for (int one = lane; one < many; one += 32) {
        const float v = in.few[row][one];
        int place = 0;
#pragma unroll 1
        for (int from = 0; from < many; from += 16)
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const float4 w = reinterpret_cast<const float4*>(in.few[row] + from)[k];
            const auto is_above = [&](float w, int i) { return w > v || (w == v && from + 4 * k + i < one); };
            place += is_above(w.x, 0), place += is_above(w.y, 1), place += is_above(w.z, 2), place += is_above(w.w, 3);
          }
        if (place < Picks) {
          const int e = in.expert[row][one];
          in.best[row][place] = v, in.who[row][place] = e, in.taken[e] = 1;
        }
      }
    } else if (lane < Picks) {
      in.best[row][lane] = CUDART_NAN_F, in.who[row][lane] = lane, in.taken[lane] = 1;
    }
  }
  __syncthreads();
  // The plan, a thread an expert: first what the gates and ups wait for.
  const bool chosen = t < Experts && in.taken[t];
  const unsigned with = __ballot_sync(~0u, chosen);
  if (t < Experts && !lane) in.chosen[row] = with;
  __syncthreads();
  int before = __popc(with & ((1u << lane) - 1u)), all = 0;
#pragma unroll
  for (int k = 0; k < Experts / 32; ++k) {
    const int n = __popc(in.chosen[k]);
    before += k < row ? n : 0, all += n;
  }
  auto* const todo = reinterpret_cast<unsigned long long*>(static_cast<unsigned*>(a.work) + Todos);
  const auto tell = [&](int number, Todo what) { __stcg(todo + number, *reinterpret_cast<unsigned long long*>(&what)); };
  if (chosen) tell(before, {unsigned(t), unsigned(all), scale_up});
  if (t >= all && t < Jobs<Eights>) tell(t, {0, unsigned(all), 0.f});
  // Then the weights, for which there is time until the first gates and ups are there.
  if (row < a.rows && lane < Picks) in.share[row][lane] = expf(in.best[row][lane] - in.best[row][0]);
  if (row < R && !lane) in.gain[row] = 1.f / (1.f + expf(-sum));
  __syncwarp();
  if (row < a.rows && lane < Picks) {
    float total = 0.f;
#pragma unroll
    for (int j = 0; j < Picks; ++j) total += in.share[row][j];
    in.weight[in.who[row][lane]][row] = in.share[row][lane] / total;
  }
  __syncthreads();
  // What an expert counts for each row, times the scale of its last matrix; 0 for a row that did not choose it. Behind the last place for an
  // expert stand the shared one's gains.
  float4* const jobs = static_cast<float4*>(a.jobs);
  if (chosen)
#pragma unroll
    for (int i = 0; i < R / 4; ++i) {
      const float4 v = reinterpret_cast<const float4*>(in.weight[t])[i];
      jobs[before * (R / 4) + i] = make_float4(v.x * scale_down, v.y * scale_down, v.z * scale_down, v.w * scale_down);
    }
  if (t < R / 4) jobs[Jobs<Eights> * (R / 4) + t] = reinterpret_cast<const float4*>(in.gain)[t];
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

// 32 columns of a chosen expert's gate and of its up. A warp has a sixteenth of the places.
//
// Four steps' weights are on their way, not more: what is asked of the memory beyond what it can do in its own answering time only makes
// everybody's next request wait. A step's place is filled again as soon as it is empty: a block never waits for all of them.
template <int Eights, class Ask>
__device__ __forceinline__ void routed_up(const experts_qwen_moe_t& a, Hall<Eights>& hall, Todo job, int number, int column, const Ask& ask) {
  constexpr int Matrix = Middle * (Hidden / 16), Groups = Hidden / 16 / Warps, Window = 4, R = Lines<Eights>;  // Matrix: the pairs of numbers that a gate has
  const int t = self(), lane = t & 31, warp = t >> 5;
  const int start = 2 * int(job.expert) * Matrix + (column * (Hidden / 16) + warp * Groups) * 32 + lane;
  const uint2* codes = at<uint2>(a.w13) + start;
  const uint8_t* scales = at<uint8_t>(a.s13) + start;
  const uint4* x = &hall.first.x[warp * (Line / Warps)][line_of(lane)];
  struct Step {
    uint2 gate, up;
    uint8_t gates, ups;
  } held[Window];
  const auto load = [&](Step& f, int group) {
    const int j = group * 32;
    f = {__ldcs(codes + j), __ldcs(codes + Matrix + j), __ldcs(scales + j), __ldcs(scales + Matrix + j)};
  };
#pragma unroll
  for (int i = 0; i < Window; ++i) load(held[i], i);
  Sums<Eights> gate, up;
  gate.clear(), up.clear();
#pragma unroll 1
  for (int group = 0; group < Groups; group += Window) {
    const bool more = group + Window < Groups;
#pragma unroll
    for (int i = 0; i < Window; ++i) {
      const auto in = [&](int second, int e) { return x[(2 * (group + i) + second) * R + e * Rows]; };
      gate.add(in, held[i].gate, held[i].gates), up.add(in, held[i].up, held[i].ups);
      if (more) load(held[i], group + i + Window);
    }
    if (group + 2 * Window == Groups) ask();
  }
  // With sixteen rows there is room for the tiles of eight warps at a time.
  const int row = warp % Rows, half_of_them = warp / 8;
  const float scale = job.scale;
  const auto whole = [&](const Sums<Eights>& of) {
    float sum = 0.f;
#pragma unroll 1
    for (int turn = 0; turn < Eights; ++turn) {
      if (Eights == 1) put(hall.first.tiles, warp, of.of[0]);
      else if (half_of_them == turn)
#pragma unroll
        for (int e = 0; e < Eights; ++e) put(hall.first.tiles, e * 8 + row, of.of[e]);
      __syncthreads();
      if (Eights == 1) sum = add_to<Warps>(sum, hall.first.tiles, 0, row);
      else sum = add_to<8>(sum, hall.first.tiles, half_of_them * 8, row);
      __syncthreads();
    }
    return sum * scale;
  };
  const float g = whole(gate), u = whole(up);
  if (warp < R) static_cast<half*>(a.middle)[middle_at<Eights>(number, warp, column * Panel + lane)] = __float2half_rn(g / (1.f + expf(-g)) * u);
}

// 32 columns of the last matrix of every expert, sixteen experts at a time, a warp each; then of the shared one, whose places the warps share.
// What comes out of them goes on to the next mixers. The weights of two turns are on their way before the first one's gates and ups are there.
template <int Eights, class Ask>
__device__ __forceinline__ void last(const experts_qwen_moe_t& a, const mixer::Round& next, Hall<Eights>& hall, int panel, int jobs, const Ask& ask) {
  constexpr int Groups = Middle / 16, R = Lines<Eights>, Brought = Places * Rows / 32;
  const int t = self(), lane = t & 31, warp = t >> 5, line = line_of(lane), turns = (jobs + Warps - 1) / Warps, row = warp;
  const Seat seat(lane);
  unsigned* const work = static_cast<unsigned*>(a.work);
  const unsigned page = look(&next.own().page);
  struct Step {
    uint2 codes;
    uint8_t scale;
  } first[Groups]{}, second[Groups]{};
  const auto load = [&](Step(&of)[Groups], int number) {
    if (number >= jobs) return;
    const int from = (hall.experts[number] * Downs + panel) * Groups * 32 + lane;
#pragma unroll
    for (int i = 0; i < Groups; ++i) of[i] = {__ldcs(at<uint2>(a.w2) + from + i * 32), __ldcs(at<uint8_t>(a.s2) + from + i * 32)};
  };
  load(first, warp), load(second, Warps + warp);
  const uint4 w = __ldcs(at<uint4>(a.down) + (panel * Panel + (lane >> 2 & 3) * 8 + line) * (512 / 8) + a.rank * Places + warp);
  float sum = 0.f;
  auto& tiles = hall.last.tiles;
  // A turn's tiles, of each eight of rows one behind the other, into the sums of the rows.
  const auto gather = [&](const Tile(&of)[Eights], const float(&upper)[Eights], const float(&lower)[Eights]) {
#pragma unroll
    for (int e = 0; e < Eights; ++e) {
      put(tiles, warp, of[e], upper[e], lower[e]);
      __syncthreads();
      if (row / Rows == e) sum = add_to<Warps>(sum, tiles, 0, row % Rows);
      __syncthreads();
    }
  };
  const auto take = [&](int turn, Step(&of)[Groups]) {
    const int number = turn * Warps + warp;
    if (!t) until(work + Upped + turn, min(jobs - turn * Warps, Warps) * Ups, a.state, Fault);
    __syncthreads();
    Sums<Eights> sums;
    sums.clear();
    float upper[Eights], lower[Eights];
#pragma unroll
    for (int e = 0; e < Eights; ++e) upper[e] = lower[e] = 0.f;
    if (number < jobs) {
      uint4(&in)[Places][R] = hall.last.in[warp];
      const uint4* const from = at<uint4>(a.middle) + number * Places * R + lane;
      const float* const by = at<float>(a.jobs) + number * R;
#pragma unroll
      for (int e = 0; e < Eights; ++e) {
        upper[e] = __ldcg(by + e * Rows + seat.row), lower[e] = __ldcg(by + e * Rows + seat.row + 2);
        uint4 rows[Brought];
#pragma unroll
        for (int i = 0; i < Brought; ++i) rows[i] = __ldcg(from + (e * Brought + i) * 32);
#pragma unroll
        for (int i = 0; i < Brought; ++i) (&in[0][0])[lane + (e * Brought + i) * 32] = rows[i];
      }
      __syncwarp();
#pragma unroll
      for (int i = 0; i < Groups; ++i) sums.add([&](int second, int e) { return in[2 * i + second][e * Rows + line]; }, of[i].codes, of[i].scale);
      load(of, number + 2 * Warps);
#pragma unroll
      for (int e = 0; e < Eights; ++e) {
        // What an expert gives for a row that did not choose it may be no number.
        Tile& tile = sums.of[e];
        if (upper[e] == 0.f) tile.v0 = tile.v1 = tile.v4 = tile.v5 = 0.f;
        if (lower[e] == 0.f) tile.v2 = tile.v3 = tile.v6 = tile.v7 = 0.f;
      }
    }
    gather(sums.of, upper, lower);
  };
#pragma unroll 1
  for (int two = 0; two < turns; two += 2) {
    take(two, first);
    if (two + 1 < turns) take(two + 1, second);
  }
  ask();
  if (!t) until(work + Shared, SharedUps, a.state, Fault);
  __syncthreads();
  Tile tile[Eights];
  float upper[Eights], lower[Eights];
  const float* const gains = at<float>(a.jobs) + Jobs<Eights> * R;
#pragma unroll
  for (int e = 0; e < Eights; ++e) {
    tile[e].clear();
    eight(tile[e], __ldcg(at<uint4>(a.middle) + (Jobs<Eights> * Places + warp) * R + e * Rows + line), w);
    upper[e] = __ldcg(gains + e * Rows + seat.row), lower[e] = __ldcg(gains + e * Rows + seat.row + 2);
  }
  gather(tile, upper, lower);
  if (row < a.rows) mixer::send(next, page, row, panel * Panel, sum);
}

template <int Eights>
__global__ void __launch_bounds__(Threads, Crew / 80) moe(const __grid_constant__ experts_qwen_moe_t a) {
  extern __shared__ uint4 room[];
  auto& hall = *reinterpret_cast<Hall<Eights>*>(room);
  const auto post = [](void* p) { return static_cast<Post*>(p); };
  const auto halves = [](const void* p) { return static_cast<const half*>(p); };
  const mixer::Round next_half{a.rank, a.rows, 1, a.state, post(a.post0), post(a.post1), post(a.post2), post(a.post3), static_cast<float*>(a.wide),
                               halves(a.mix_norm), halves(a.mix_down), halves(a.mix_up), halves(a.mix_block), static_cast<half*>(a.mixed),
                               static_cast<float*>(a.gains), static_cast<mixer::Work*>(a.mix_work)};
  const int t = threadIdx.x;
  unsigned* const work = static_cast<unsigned*>(a.work);
  int task = blockIdx.x;
  unsigned next = 0;
  const auto ask = [&] {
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
  const auto* const todo = reinterpret_cast<const unsigned long long*>(work + Todos);
  bool planned = false, rows = false;
  int ups = INT_MAX;  // where the chosen experts' gates and ups end; known with the first word of the plan
  for (;;) {
    const int number = (task - Chosen) / Ups;
    if (!rows && task >= Scored && task != Choice && task < ups) {
      // The router's weights and rows come first: until the choice is made there is time for these.
      if (!t) until(work + Scores, Scored / 2, a.state, Fault);
      __syncthreads();
      bring_rows(a, hall), rows = true;
    }
    if (task >= Chosen && task < ups) {
      if (!t) hall.todo = told(todo + min(number, Jobs<Eights> - 1), a.state);
      __syncthreads();
      ups = Chosen + hall.todo.jobs * Ups;
    }
    const int mixing = (task - ups - Downs) * Sides;
    if (task >= Chosen && mixing >= mixer::parts(next_half)) break;
    int count = 0;
    if (task < Scored) score(a, hall, task, ask), count = Scores;
    else if (task < Choice) shared_up(a, hall, (task - Scored) * Sides + side(), ask), count = Shared;
    else if (task == Choice) choose(a, hall), ask(), count = Plan;
    else if (task < ups) routed_up(a, hall, hall.todo, number, (task - Chosen) % Ups, ask), count = Upped + number / Warps;
    else if (mixing >= 0) mixer::part(next_half, hall.mixing[side()], mixing + side(), ask);
    else {
      const int jobs = (ups - Chosen) / Ups;
      if (!planned) {
        if (!t) until(work + Plan, 1, a.state, Fault);
        __syncthreads();
        if (t < jobs) hall.experts[t] = reinterpret_cast<const Todo*>(todo)[t].expert;
        __syncthreads();
        planned = true;
      }
      last(a, next_half, hall, task - ups, jobs, ask);
    }
    turn(count);
  }
  // The last block through clears the counts for the next launch: nobody reads them any more.
  if (!t) hall.task = count_up(work + Through) == Crew - 1;
  __syncthreads();
  if (hall.task && t < Counts) work[t] = 0;
  if (hall.task && !t) mixer::turn_page(next_half);
}
Kernels few(int(sizeof(Hall<1>)), moe<1>), many(int(sizeof(Hall<2>)), moe<2>);
}  // namespace

int32_t experts_qwen_moe(const experts_qwen_moe_t* d, void* queue) {
  const void* posts[] = {d->post0, d->post1, d->post2, d->post3};
  for (int i = 0; i < Cards; ++i)
    for (int j = 0; j < i; ++j)
      if (posts[i] == posts[j]) return refuse("experts_qwen_moe", "two cards share a post");
  experts_qwen_moe_t all = *d;
  if (!all.mixed) all.mixed = all.hidden;  // by then every expert has read them
  return launch_together("experts_qwen_moe", d->rows > Rows ? moe<2> : moe<1>, Crew, Threads, all, queue);
}
