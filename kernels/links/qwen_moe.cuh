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
constexpr int Scored = Experts / 8, SharedUps = Middle / (8 * Sides), Choice = Scored + SharedUps, Chosen = Choice + 1;
constexpr int Ups = Middle / Panel, Downs = Hidden / Panel, Turns = Most * Picks / Warps;  // Turns: so many times sixteen experts there may be
static_assert(Scored == 32 && Chosen == 41 && Ups == 4 && Downs == 64);
template <int Eights>
constexpr int Lines = Rows * Eights;
template <int Eights>
constexpr int Jobs = Lines<Eights> * Picks;
// The counts in `work`: the next task, then what is done, gates and ups for every sixteen experts, then a word for every job: see Todo.
enum { Scores = 16, Plan = 32, Shared = 48, Through = 64, Upped = 80, Todos = 96, Counts = Todos + 2 * Jobs<2> };
static_assert(Counts == 352 && Todos % 2 == 0 && Upped + Jobs<2> / Warps <= Todos);
constexpr unsigned Fault = 40;  // of a wait that does not end

struct Round {
  int rank, rows;
  void* state;
  const half *router, *gate, *up, *bypass, *down;  // of gate and up this card's share
  const uint2 *w13, *w2;
  const uint8_t *s13, *s2;
  const float *g13, *g2;
  float4 *scores, *jobs;
  half* middle;
  struct SoFar* sums;
  unsigned* work;
};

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
      half own[R][Told];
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
  Todo todos[Jobs<Eights>];
  int task;
  unsigned upped[Turns];  // how many gates and ups of each sixteen experts are done, as one saw it lately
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
  if (lane < 2) lists[lane * Scored + panel] = reinterpret_cast<const float4*>(in.line[row])[lane];
  if (lane == 2) *reinterpret_cast<uint2*>(lists + 2 * Scored + panel) = *reinterpret_cast<const uint2*>(in.place[row]);
}

// The round's rows as gates and ups take them; a missing row is the last one again.
template <int Eights, class Given>
__device__ __forceinline__ void bring_rows(const Round& a, const Given& given, Hall<Eights>& hall) {
  constexpr int R = Lines<Eights>, Steps = Line * R / Threads;
  const int t = self();
  given.sign(blockIdx.x);
  uint4 got[Steps];
  given.template every<Threads / R>(got, min(t % R, a.rows - 1), t / R);
#pragma unroll
  for (int i = 0; i < Steps; ++i) (&hall.first.x[0][0])[t + i * Threads] = got[i];
  __syncthreads();
}

// The shared expert's gate and up for eight columns a side: each has four warps with 512 places.
template <int Eights, class Ask>
__device__ __forceinline__ void shared_up(const Round& a, Hall<Eights>& hall, int column, const Ask& ask) {
  constexpr int Half = 4, Pieces = 4 * Half, Own = Line / Pieces, Window = 8;  // Half: the warps of a matrix
  const int t = in_side(), lane = t & 31, line = line_of(lane), warp = t >> 5, piece = warp % Half * 4 + (lane >> 2 & 3);
  auto& sums = hall.first.sums[side()];
  const uint4* w = as<uint4>(warp / Half ? a.up : a.gate) + (column * 8 + line) * Line + piece * Own;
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
    const auto passed = [](float g, float u) { return g / (1.f + expf(-g)) * u; };
    half2* to = reinterpret_cast<half2*>(a.middle) + middle_at<Eights>(Jobs<Eights>, warp * Rows + row, column * 8) / 2 + pair;
    __stcs(reinterpret_cast<unsigned*>(to), as_bits(__floats2half2_rn(passed(g.x, u.x), passed(g.y, u.y))));
  }
}

// The eight best of a row's 256 scores and their weights, a warp a row; on a tie the lowest expert. A score that is no number sends the row
// to the experts 0 to 7 with weights that are none either: so the fault is seen at the end, and every address stays good.
template <int Eights, class Given>
__device__ __forceinline__ void choose(const Round& a, const Given& given, Hall<Eights>& hall) {
  constexpr int R = Lines<Eights>;
  const int t = self(), lane = t & 31, row = t >> 5;
  auto& in = hall.choice;
#pragma unroll
  for (int i = 0; i < Experts * R * 4 / 16; i += Threads)
    if (t + i < Experts * R * 4 / 16) reinterpret_cast<float4*>(in.weight)[t + i] = {};
  float scale_up = 0.f, scale_down = 0.f;
  if (t < Experts) in.taken[t] = 0, scale_up = a.g13[t] * Undone, scale_down = a.g2[t] * Undone;
  float sum = 0.f;
  if (row < a.rows) {
    reinterpret_cast<float2*>(in.few[row])[lane] = make_float2(-CUDART_INF_F, -CUDART_INF_F);
    uint4 x[Line / 32];
    given.template every<32>(x, row, lane);
    const uint4* w = as<uint4>(a.bypass) + lane;
#pragma unroll
    for (int i = 0; i < Line / 32; ++i) {
      const uint4 p = x[i], q = w[i * 32];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 u = as_floats(reinterpret_cast<const unsigned*>(&p)[j]), v = as_floats(reinterpret_cast<const unsigned*>(&q)[j]);
        sum = fmaf(u.x, v.x, sum), sum = fmaf(u.y, v.y, sum);
      }
    }
    sum = warp_sum(sum);
  }
  if (!t) until(a.work + Scores, Scored, a.state, Fault);
  __syncthreads();
  bool bad = false;
  if (row < a.rows) {
    // A lane has one list of eight. How many lists begin with a better score?
    const float4* lists = a.scores + row * Scored * 3 + lane;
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
  auto* const todo = reinterpret_cast<unsigned long long*>(a.work + Todos);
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
  float4* const jobs = a.jobs;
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

// What the last matrices of the sixteen experts before come to, for a row and a column, and how many sixteens that is: in one word, so that who needs it knows it when it sees it. Nothing
// is there before and behind a launch.
struct SoFar {
  float sum;
  unsigned turns;
};
static_assert(sizeof(SoFar) == 8);
__device__ __forceinline__ SoFar look_at(const SoFar* at) {
  unsigned long long v;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(at) : "memory");
  return *reinterpret_cast<const SoFar*>(&v);
}
__device__ __forceinline__ void tell(SoFar* at, SoFar what) {
  asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" :: "l"(at), "l"(*reinterpret_cast<const unsigned long long*>(&what)) : "memory");
}

// All that is done with the chosen experts, a task after the other, from the one on that this block has taken until none is left: the number behind them.
//   up to `ups`    gates and ups, 32 columns of each, four tasks an expert. A warp has a sixteenth of the places.
//   from there on  the last matrices of sixteen experts, a warp each, 32 columns a task; 64 of these for every sixteen. The last ones have the shared expert as well, whose places the warps
//                  share, and tell all cards what this one has. What comes out of them goes on to the next mixers.
//
// Eight steps' weights of a warp are on their way, not more: what is asked of the memory beyond what it can do in its own answering time only makes everybody's next request wait. A step's
// place is filled again as soon as it is empty, over the end of a task as well and from the one kind to the other: so a block has its next task when the last weights of this one are in, and
// fetches for it while it adds up what this one gave. Only so does the memory have something to do until the end; the last matrices are a third of all.
//
// A row's experts are added in the order of their numbers. So who has the second sixteen goes on with the sum of the first.
template <int Eights, class Next, class Take, class Others>
__device__ __forceinline__ int routed(const Round& a, const Next& next, Hall<Eights>& hall, int task, const int ups, const int end, const Take& take, const Others& others) {
  constexpr int R = Lines<Eights>, Window = 8, Half = Window / 2, Matrix = Middle * (Hidden / 16), Brought = Places * Rows / 32;  // Matrix: the pairs of numbers that a gate has
  static_assert(Hidden / 16 / Warps == Window && Middle / 16 == Window);
  const int t = self(), lane = t & 31, warp = t >> 5, line = line_of(lane), row = warp;
  const Seat seat(lane);
  unsigned* const work = a.work;
  struct Step {
    uint2 codes;
    uint8_t scale;
  } held[Window]{};
  // Where a task's first weights are: four steps behind each other, and four more a bit further on.
  struct Where {
    const uint2* codes;
    const uint8_t* scales;
    int apart;
  };
  const auto weights = [&](int task, int window) -> Where {
    if (task < ups) {
      const int number = task - Chosen, from = 2 * int(hall.todos[number / Ups].expert) * Matrix + (number % Ups * (Hidden / 16) + warp * Window + window * Half) * 32 + lane;
      return {a.w13 + from, a.s13 + from, Matrix};
    }
    const int number = task - ups, from = (int(hall.todos[number / Downs * Warps + warp].expert) * Downs + number % Downs) * Window * 32 + lane;
    return {a.w2 + from, a.s2 + from, Half * 32};
  };
  const auto load = [&](const Where& from, int i) { held[i] = {__ldcs(from.codes + i % Half * 32 + i / Half * from.apart), __ldcs(from.scales + i % Half * 32 + i / Half * from.apart)}; };
  // Whether this warp has something to do in a task: with the last matrices only if there is an expert for it.
  const auto wanted = [&](int task) { return task < end && (task < ups || (task - ups) / Downs * Warps + warp < (ups - Chosen) / Ups); };

  // What a task of the last matrices takes: a warp's rows of what its expert's gate and up let through, and what the expert counts for the thread's two rows.
  uint4 rows[Eights][Brought];
  float above[Eights], below[Eights];
  const auto fetch = [&](int turn) {
    const int number = turn * Warps + warp;
#pragma unroll
    for (int e = 0; e < Eights; ++e) {
      above[e] = below[e] = 0.f;
#pragma unroll
      for (int i = 0; i < Brought; ++i) rows[e][i] = {};
    }
    if (number >= (ups - Chosen) / Ups) return;
    const uint4* const from = as<uint4>(a.middle) + number * Places * R + lane;
    const float* const by = as<float>(a.jobs) + number * R + seat.row;
#pragma unroll
    for (int e = 0; e < Eights; ++e) {
      above[e] = __ldcg(by + e * Rows), below[e] = __ldcg(by + e * Rows + 2);
#pragma unroll
      for (int i = 0; i < Brought; ++i) rows[e][i] = __ldcg(from + (e * Brought + i) * 32);
    }
  };
  const auto whole = [&](int turn) { return unsigned(min(ups - Chosen - turn * Warps * Ups, Warps * Ups)); };  // so many gates and ups the last matrices of a sixteen wait for
  // The next number, and how far the gates and ups are: whoever goes on with last matrices whose rows are there already asks for these before the weights, behind which a small answer
  // comes 6 us later.
  const auto ask = [&] {
    if (t < Turns) hall.upped[t] = look(work + Upped + t);
    if (t == Turns) hall.task = take();
  };
  const auto there = [&](int task) { return task >= ups && task < end && hall.upped[(task - ups) / Downs] >= whole((task - ups) / Downs); };

  bool early = false;  // whether the rows of the next last matrices are on their way
  if (task >= ups) others();  // who begins with last matrices has to know all experts first
  if (wanted(task)) {
    const Where from = weights(task, 0);
#pragma unroll
    for (int i = 0; i < Window; ++i) load(from, i);
  }
  if (task < ups) others();
#pragma unroll 1
  while (task < end) {
    int then;
    if (task < ups) {
      const uint4* const x = &hall.first.x[warp * (Line / Warps)][line];
      Sums<Eights> gate, up;
      gate.clear(), up.clear();
#pragma unroll 1
      for (int half = 0; half < 2; ++half) {
        if (half) {
          __syncthreads();
          then = hall.task, early = Eights == 1 && there(then);
          if (early) fetch((then - ups) / Downs);
        }
        const uint4* const in = x + half * Half * 2 * R;
        const bool more = !half || wanted(then);
        const Where from = half ? weights(min(then, end - 1), 0) : weights(task, 1);
#pragma unroll
        for (int i = 0; i < Half; ++i) {
          const auto of = [&](int second, int e) { return in[(2 * i + second) * R + e * Rows]; };
          gate.add(of, held[i].codes, held[i].scale), up.add(of, held[Half + i].codes, held[Half + i].scale);
          if (more) load(from, i), load(from, Half + i);
        }
        if (!half) ask();
      }
      // With sixteen rows there is room for the tiles of eight warps at a time.
      const unsigned one = task - Chosen, number = one / Ups;
      const int half_of_them = warp / 8;
      const float scale = hall.todos[number].scale;
      const auto sum_of = [&](const Sums<Eights>& of) {
        float sum = 0.f;
#pragma unroll 1
        for (int turn = 0; turn < Eights; ++turn) {
          if (Eights == 1) put(hall.first.tiles, warp, of.of[0]);
          else if (half_of_them == turn)
#pragma unroll
            for (int e = 0; e < Eights; ++e) put(hall.first.tiles, e * 8 + row % Rows, of.of[e]);
          __syncthreads();
          if (Eights == 1) sum = add_to<Warps>(sum, hall.first.tiles, 0, row % Rows);
          else sum = add_to<8>(sum, hall.first.tiles, half_of_them * 8, row % Rows);
          __syncthreads();
        }
        return sum * scale;
      };
      const float g = sum_of(gate), u = sum_of(up);
      if (row < R) a.middle[middle_at<Eights>(number, row, one % Ups * Panel + lane)] = __float2half_rn(g / (1.f + expf(-g)) * u);
      __syncthreads();
      if (!t) add_after(work + Upped + number / Warps);
    } else {
      const unsigned one = task - ups;
      const int turn = one / Downs, panel = one % Downs;
      const bool ends = task + Downs >= end;
      SoFar* const so_far = a.sums + (panel * Most + row) * Panel + lane;
      if (!early) {
        if (!t) until(work + Upped + turn, whole(turn), a.state, Fault);
        __syncthreads();
        fetch(turn);
      }
      ask();
      uint4 w{};  // of the shared expert's last matrix
      if (ends) w = __ldcs(as<uint4>(a.down) + (panel * Panel + (lane >> 2 & 3) * 8 + line) * (512 / 8) + a.rank * Places + warp);
      uint4(&in)[Places][R] = hall.last.in[warp];
      float upper[Eights], lower[Eights];
#pragma unroll
      for (int e = 0; e < Eights; ++e) {
        upper[e] = above[e], lower[e] = below[e];
#pragma unroll
        for (int i = 0; i < Brought; ++i) (&in[0][0])[lane + (e * Brought + i) * 32] = rows[e][i];
      }
      __syncthreads();
      then = hall.task, early = Eights == 1 && there(then);
      if (early) fetch((then - ups) / Downs);
      const Where from = weights(min(then, end - 1), 0);
      const bool takes = wanted(task), more = wanted(then);
      Sums<Eights> sums;
      sums.clear();
#pragma unroll
      for (int i = 0; i < Window; ++i) {
        if (takes) sums.add([&](int second, int e) { return in[2 * i + second][e * Rows + line]; }, held[i].codes, held[i].scale);
        if (more) load(from, i);
      }
      float sum = 0.f;
      auto& tiles = hall.last.tiles;
      // Tiles, of each eight of rows one behind the other, into the sums of the rows. What an expert gives for a row that did not choose it may be no number.
      const auto gather = [&](Tile(&of)[Eights], bool all) {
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
      if (turn && row < a.rows) {
        SoFar before;
        await([&] { return (before = look_at(so_far)).turns == unsigned(turn); }, a.state);
        sum = before.sum;
      }
      gather(sums.of, false);
      if (!ends) {
        if (row < a.rows) tell(so_far, {sum, unsigned(turn) + 1});
      } else {
        if (turn && row < a.rows) tell(so_far, {0.f, 0});
        if (!t) until(work + Shared, SharedUps, a.state, Fault);
        __syncthreads();
        Tile tile[Eights];
        const float* const gains = as<float>(a.jobs) + Jobs<Eights> * R;
#pragma unroll
        for (int e = 0; e < Eights; ++e) {
          tile[e].clear();
          eight(tile[e], __ldcg(as<uint4>(a.middle) + (Jobs<Eights> * Places + warp) * R + e * Rows + line), w);
          upper[e] = __ldcg(gains + e * Rows + seat.row), lower[e] = __ldcg(gains + e * Rows + seat.row + 2);
        }
        gather(tile, true);
        if (row < R) hall.last.own[row][lane] = __float2half_rn(sum);
        __syncthreads();
        if (warp < Cards * Eights) mixer::send(next, next.page(), panel, hall.last.own, here(warp));
      }
      __syncthreads();
    }
    task = then;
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
  const auto turn = [&](int count) {  // count: the one that this task adds to
    __syncthreads();
    if (!self()) {
      if (count) add_after(a.work + count);
      hall.task = number;
    }
    __syncthreads();
    task = hall.task;
  };
  bool rows = false;
  for (;;) {
    const int t = self();
    if (!rows && task >= Scored && task != Choice) {
      // The router's weights and rows come first: until the choice is made there is time for these.
      if (!t) until(a.work + Scores, Scored / 2, a.state, Fault);
      __syncthreads();
      bring_rows(a, given, hall), rows = true;
    }
    if (task >= Chosen) break;
    if (task < Scored) score(a, given, hall, task, ask);
    else if (task < Choice) shared_up(a, hall, (task - Scored) * Sides + side(), ask);
    else choose(a, given, hall), ask();
    turn(task < Scored ? Scores : task < Choice ? Shared : Plan);
  }
  // Each word of the plan says how many experts there are: so this block's own first one is enough to begin with, and the others are there in the next moment.
  const int t = self(), own = min((task - Chosen) / Ups, Jobs<Eights> - 1);
  const auto* const todo = as<unsigned long long>(a.work + Todos);
  if (!t) hall.todos[own] = told(todo + own, a.state);
  __syncthreads();
  const int jobs = hall.todos[own].jobs, ups = Chosen + jobs * Ups;
  const auto others = [&] {
    if (t < jobs) hall.todos[t] = told(todo + t, a.state);
    __syncthreads();
  };
  const int end = ups + (jobs + Warps - 1) / Warps * Downs;
  return {routed(a, next, hall, task, ups, end, take, others), end};
}

}  // namespace honeypot::qwen::moe
