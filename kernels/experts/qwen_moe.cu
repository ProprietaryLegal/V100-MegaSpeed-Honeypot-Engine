// SPDX-License-Identifier: Apache-2.0
// All that one of four cards does for the experts of a round of Qwen4, up to eight rows, in one launch: the router, the choice of eight
// experts a row, the plan, the chosen experts' gate and up, the shared expert, the last matrix of all of them, their weighted sum, what this
// card tells the others of it, and the mixer that takes the sum of all four.
//
// Why one launch: a layer has to read about 17 MB here, 20 us at the card's best, and apart from the router's megabyte none of it is known
// before the choice is made. Each launch of its own begins with nothing on its way and ends with few blocks. Here 160 blocks of 256
// threads stay on the card, two on each processor, and take tasks in this order:
//   0..31     scores: eight experts, and each row's eight in their order
//   32..47    the shared expert's gate and up, eight columns of each, when half the scores are there: before that they would only be in the
//             router's way
//   48        when all scores are there: the choice for all rows, the plan, then the weights and the shared expert's gains
//   49..      the chosen experts' gates and ups, 32 columns of each a task, four tasks an expert, each as soon as its expert is known
//   then      the last matrices, when all gates and ups are there: 32 columns a task, of all chosen experts one after the other and of the
//             shared one; so the sum over the experts never leaves the block, which then tells all cards
//   then      the mixer's parts (links/qwen_mixer.cuh)
// A task waits only for lower numbers, here or on another card: so nobody waits for ever. A block asks for the next number when the weights
// of its task have come: before that a free one may take it.
//
// A tile of the tensor cores has eight rows, as many as a round. So a row has the same line in all of them, chosen or not; what an expert
// gives for a row that did not choose it is left out of the sum. No list of who has which rows is needed. A row's experts are added in the
// order of their numbers, so that its sum does not depend on the rows beside it.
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

constexpr int Picks = 8, Experts = 256, Jobs = Rows * Picks;
constexpr int Middle = 512 / Cards, Panel = 32, Line = Hidden / 8;  // Line: a row in fours of pairs
constexpr int Crew = 160, Threads = 256, Warps = Threads / 32;
constexpr int Scored = Experts / 8, SharedUps = Middle / 8, Choice = Scored + SharedUps, Chosen = Choice + 1;
constexpr int Ups = Middle / Panel, Downs = Hidden / Panel;
static_assert(Scored == 32 && Chosen == 49 && Ups == 4 && Downs == 64);
// The counts in `work`: the next task, then what is done, then a word for every job: see Todo.
enum { Scores = 16, Plan = 32, Shared = 48, Upped = 64, Through = 80, Todos = 96, Counts = Todos + 2 * Jobs };
static_assert(Counts == 224 && Todos % 2 == 0);
constexpr unsigned Fault = 40;  // of a wait that does not end

template <class T>
__device__ __forceinline__ const T* at(const void* p) {
  return static_cast<const T*>(p);
}

// What there is to do for an expert. `by`: what it counts for each row, times the scale of its last matrix; 0 for a row that did not
// choose it. Behind the last place for an expert stand the shared one's gains.
struct alignas(16) Job {
  float by[Rows];
  int expert;
  int jobs;  // how many the round has
  int spare[2];
};
static_assert(sizeof(Job) == 48);

// What a gate and up waits for, in one word, so that who sees it has all it needs: the expert, how many the round has, and the scale of
// both matrices. A word is 0 until the plan is made; one behind the last job has only the number of them.
struct Todo {
  unsigned expert : 16, jobs : 16;
  float scale;
};
static_assert(sizeof(Todo) == 8);

// The warps' parts of tiles of 8 rows and 32 columns. Every other row turns its columns by four, so that the threads that write together
// need each bank only twice.
struct Tiles {
  float of[2][Warps][Rows][Panel];
  __device__ __forceinline__ static int place(int row, int column) { return column ^ ((row & 1) * 4); }
  __device__ __forceinline__ void put(int which, int part, const Tile& t, float upper = 1.f, float lower = 1.f) {
    const Seat seat(threadIdx.x & 31);
    float(&to)[Rows][Panel] = of[which][part];
    const int c = place(seat.row, seat.column), d = place(seat.row, seat.column + 4);
    *reinterpret_cast<float2*>(&to[seat.row][c]) = make_float2(t.v0 * upper, t.v1 * upper);
    *reinterpret_cast<float2*>(&to[seat.row][d]) = make_float2(t.v4 * upper, t.v5 * upper);
    *reinterpret_cast<float2*>(&to[seat.row + 2][c]) = make_float2(t.v2 * lower, t.v3 * lower);
    *reinterpret_cast<float2*>(&to[seat.row + 2][d]) = make_float2(t.v6 * lower, t.v7 * lower);
  }
  // Of this thread's own row and column, added to `sum` in the warps' order.
  __device__ __forceinline__ float add_to(float sum, int which) const {
    const int row = threadIdx.x >> 5, c = place(row, threadIdx.x & 31);
#pragma unroll
    for (int k = 0; k < Warps; ++k) sum += of[which][k][row][c];
    return sum;
  }
};

constexpr int Places = Middle / 8;  // of what gate and up let through, in eights of a row; the eight rows' lie together, one line

struct Hall {
  union {
    Tiles tiles;
    Piece sums[4 * Warps];
    mixer::Hall mixing;
    struct {
      Piece sums[4 * Warps];
      float value[Warps][8], line[Warps][8];
      uint8_t place[Warps][8];
    } score;
    struct {
      float weight[Experts][Rows];  // 0: not chosen
      uint8_t taken[Experts];
      unsigned chosen[Warps];
      float gain[Rows];
      float first[Warps][32], least[Warps];  // the best of each eight; the eighth best of these
      float few[Warps][8 * Picks];           // a row's scores that are not below it
      uint8_t expert[Warps][8 * Picks];
      int many[Warps][Picks];
      float best[Warps][Picks], share[Warps][Picks];
      int who[Warps][Picks];
    } choice;
  };
  uint4 in[Warps][Places][Rows];
  Job jobs[Jobs + 1];
  Todo todo;
  int task;
};

// Where a job's middle has its eight rows' halves from this column on.
__device__ __forceinline__ int middle_at(int number, int row, int column) { return ((number * Places + column / 8) * Rows + row) * 8 + column % 8; }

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

// A round's scores of eight experts: every group of lanes has 64 places. Then a row's eight in their order, the best first, on a tie the
// lower expert: so that the choice has 32 lists that begin with their best. One that is no number leaves none at the head of its list.
template <class Ask>
__device__ __forceinline__ void score(const experts_qwen_moe_t& a, Hall& hall, int panel, const Ask& ask) {
  constexpr int Pieces = 4 * Warps, Own = Line / Pieces;
  const int t = threadIdx.x, lane = t & 31, line = line_of(lane), row = t >> 5, piece = row * 4 + (lane >> 2 & 3);
  auto& in = hall.score;
  const uint4* w = at<uint4>(a.router) + (panel * 8 + line) * Line + piece * Own;
  const uint4* x = at<uint4>(a.hidden) + min(line, a.rows - 1) * Line + piece * Own;  // a missing row is the last one again
  uint4 u[Own], v[Own];
#pragma unroll
  for (int i = 0; i < Own; ++i) u[i] = __ldcs(w + i), v[i] = x[i];
  Tile sum;
  sum.clear();
#pragma unroll
  for (int i = 0; i < Own; ++i) eight(sum, v[i], u[i]);
  put_group(in.sums, piece, sum);
  __syncthreads();
  ask();
  const int own = lane & 7, part = lane >> 3;
  float total = 0.f;
#pragma unroll
  for (int i = 0; i < Pieces / 4; ++i) total += reinterpret_cast<const float*>(in.sums[part * (Pieces / 4) + i][row])[own];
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

// The shared expert's gate and up for eight columns: each has sixteen groups of lanes with 128 places.
template <class Ask>
__device__ __forceinline__ void shared_up(const experts_qwen_moe_t& a, Hall& hall, int column, const Ask& ask) {
  constexpr int Pieces = 2 * Warps, Own = Line / Pieces;
  const int t = self(), lane = t & 31, line = line_of(lane), piece = (t >> 5) * 4 + (lane >> 2 & 3), second = piece / Pieces;
  if (!t) until(static_cast<unsigned*>(a.work) + Scores, Scored / 2, a.state, Fault);
  __syncthreads();
  const uint4* w = at<uint4>(second ? a.up : a.gate) + (column * 8 + line) * Line + piece % Pieces * Own;
  const uint4* x = at<uint4>(a.hidden) + min(line, a.rows - 1) * Line + piece % Pieces * Own;
  Tile sum;
  sum.clear();
#pragma unroll 8
  for (int i = 0; i < Own; ++i) eight(sum, x[i], __ldcs(w + i));
  put_group(hall.sums, piece, sum);
  __syncthreads();
  ask();
  if (t < 32) {
    const float2 g = all_of<Pieces>(hall.sums, 0, t / 4, t % 4), u = all_of<Pieces>(hall.sums, Pieces, t / 4, t % 4);
    const auto passed = [](float g, float u) { return g / (1.f + expf(-g)) * u; };
    half2* to = static_cast<half2*>(a.middle) + middle_at(Jobs, t / 4, column * 8) / 2 + t % 4;
    __stcs(reinterpret_cast<unsigned*>(to), as_bits(__floats2half2_rn(passed(g.x, u.x), passed(g.y, u.y))));
  }
}

// The eight best of a row's 256 scores and their weights, a warp a row; on a tie the lowest expert. A score that is no number sends the row
// to the experts 0 to 7 with weights that are none either: so the fault is seen at the end, and every address stays good.
__device__ __forceinline__ void choose(const experts_qwen_moe_t& a, Hall& hall) {
  const int t = threadIdx.x, lane = t & 31, row = t >> 5;
  auto& in = hall.choice;
#pragma unroll
  for (int i = 0; i < 2; ++i) reinterpret_cast<float4*>(in.weight)[t + i * Threads] = {};
  in.taken[t] = 0;
  const float scale_up = at<float>(a.g13)[t] * Undone, scale_down = at<float>(a.g2)[t] * Undone;
  float sum = 0.f;
  {
    const uint4* x = at<uint4>(a.hidden) + min(row, a.rows - 1) * Line + lane;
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
    const bool counts = above < Picks && !bad;
    int own = 0;
    if (counts) {
      const float least = in.least[row];
#pragma unroll
      for (int i = 0; i < 8; ++i) own += value[i] >= least;
      in.many[row][above] = own;
    }
    __syncwarp();
    if (!bad) {
      int before = 0, many = 0;
#pragma unroll
      for (int k = 0; k < Picks; ++k) {
        const int n = in.many[row][k];
        before += k < above ? n : 0, many += n;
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
      // Seldom more than a dozen are left. A score's place is the number of those above it; of two alike the lower expert's is above.
#pragma unroll 1
      for (int one = lane; one < many; one += 32) {
        const float v = in.few[row][one];
        const int e = in.expert[row][one];
        int place = 0;
#pragma unroll 1
        for (int j = 0; j < many; ++j) {
          const float w = in.few[row][j];
          place += w > v;
          if (w == v) place += in.expert[row][j] < e;
        }
        if (place < Picks) in.best[row][place] = v, in.who[row][place] = e, in.taken[e] = 1;
      }
    } else if (lane < Picks) {
      in.best[row][lane] = CUDART_NAN_F, in.who[row][lane] = lane, in.taken[lane] = 1;
    }
  }
  __syncthreads();
  // The plan, a thread an expert: first what the gates and ups wait for.
  const bool chosen = in.taken[t];
  const unsigned with = __ballot_sync(~0u, chosen);
  if (!lane) in.chosen[row] = with;
  __syncthreads();
  int before = __popc(with & ((1u << lane) - 1u)), all = 0;
#pragma unroll
  for (int k = 0; k < Warps; ++k) {
    const int n = __popc(in.chosen[k]);
    before += k < row ? n : 0, all += n;
  }
  auto* const todo = reinterpret_cast<unsigned long long*>(static_cast<unsigned*>(a.work) + Todos);
  const auto tell = [&](int number, Todo what) { __stcg(todo + number, *reinterpret_cast<unsigned long long*>(&what)); };
  if (chosen) tell(before, {unsigned(t), unsigned(all), scale_up});
  if (t >= all && t < Jobs) tell(t, {0, unsigned(all), 0.f});
  // Then the weights, for which there is time until all gates and ups are there.
  if (row < a.rows && lane < Picks) in.share[row][lane] = expf(in.best[row][lane] - in.best[row][0]);
  if (!lane) in.gain[row] = 1.f / (1.f + expf(-sum));
  __syncwarp();
  if (row < a.rows && lane < Picks) {
    float total = 0.f;
#pragma unroll
    for (int j = 0; j < Picks; ++j) total += in.share[row][j];
    in.weight[in.who[row][lane]][row] = in.share[row][lane] / total;
  }
  __syncthreads();
  if (chosen) {
    const float4 *own = reinterpret_cast<const float4*>(in.weight[t]), low = own[0], high = own[1];
    const float s = scale_down;
    static_cast<Job*>(a.jobs)[before] = {{low.x * s, low.y * s, low.z * s, low.w * s, high.x * s, high.y * s, high.z * s, high.w * s}, t, all};
  }
  if (!t) {
    Job gains{};
#pragma unroll
    for (int r = 0; r < Rows; ++r) gains.by[r] = in.gain[r];
    gains.jobs = all;
    static_cast<Job*>(a.jobs)[Jobs] = gains;
  }
}

// Sixteen places for eight rows and 32 columns, of a matrix in panels. Two sums by turns, so that a step need not wait for the one before.
struct Pair {
  Tile even, odd;
  __device__ __forceinline__ void clear() { even.clear(), odd.clear(); }
  __device__ __forceinline__ void add(const uint4 (&x)[2], uint2 codes, uint8_t scale) {
    const half2 by = plain_scale_pair(scale);
#pragma unroll
    for (int side = 0; side < 2; ++side) {
      const uint4 w = eight_of_panel(side ? codes.y : codes.x, by);
      even.add_row_column(make_uint2(x[side].x, x[side].y), make_uint2(w.x, w.y));
      odd.add_row_column(make_uint2(x[side].z, x[side].w), make_uint2(w.z, w.w));
    }
  }
  __device__ __forceinline__ const Tile& sum() {
    even.add(odd);
    return even;
  }
};

// 32 columns of a chosen expert's gate and of its up. A warp has an eighth of the places.
template <class Ask>
__device__ __forceinline__ void routed_up(const experts_qwen_moe_t& a, Hall& hall, Todo job, int number, int column, const Ask& ask) {
  constexpr int Matrix = Middle * (Hidden / 16), Groups = Hidden / 16 / Warps, Ahead = 4;  // Matrix: the pairs of numbers that a gate has
  const int t = self(), lane = t & 31, warp = t >> 5;
  const int start = 2 * int(job.expert) * Matrix + (column * (Hidden / 16) + warp * Groups) * 32 + lane;
  const uint2* codes = at<uint2>(a.w13) + start;
  const uint8_t* scales = at<uint8_t>(a.s13) + start;
  const uint4* x = at<uint4>(a.hidden) + min(line_of(lane), a.rows - 1) * Line + warp * (Line / Warps);
  struct Four {
    uint2 gate[Ahead], up[Ahead];
    uint8_t gates[Ahead], ups[Ahead];
  } held[2];
  const auto load = [&](Four& f, int group) {
#pragma unroll
    for (int i = 0; i < Ahead; ++i) {
      const int j = (group + i) * 32;
      f.gate[i] = __ldcs(codes + j), f.up[i] = __ldcs(codes + Matrix + j), f.gates[i] = __ldcs(scales + j), f.ups[i] = __ldcs(scales + Matrix + j);
    }
  };
  load(held[0], 0), load(held[1], Ahead);
  Pair gate, up;
  gate.clear(), up.clear();
#pragma unroll 1
  for (int group = 0; group < Groups; group += Ahead) {
#pragma unroll
    for (int i = 0; i < Ahead; ++i) {
      const uint4 in[2] = {x[2 * (group + i)], x[2 * (group + i) + 1]};
      gate.add(in, held[0].gate[i], held[0].gates[i]), up.add(in, held[0].up[i], held[0].ups[i]);
    }
    held[0] = held[1];
    if (group + 2 * Ahead < Groups) load(held[1], group + 2 * Ahead);
    else if (group + 2 * Ahead == Groups) ask();
  }
  hall.tiles.put(0, warp, gate.sum()), hall.tiles.put(1, warp, up.sum());
  __syncthreads();
  const float g = hall.tiles.add_to(0.f, 0) * job.scale, u = hall.tiles.add_to(0.f, 1) * job.scale;
  static_cast<half*>(a.middle)[middle_at(number, warp, column * Panel + lane)] = __float2half_rn(g / (1.f + expf(-g)) * u);
}

// 32 columns of the last matrix of every expert, eight experts at a time, a warp each; then of the shared one, whose places the warps share.
// What comes out of them goes on to the next mixers.
template <class Ask>
__device__ __forceinline__ void last(const experts_qwen_moe_t& a, const mixer::Round& next, Hall& hall, int panel, const Ask& ask) {
  constexpr int Groups = Middle / 16;
  const int t = self(), lane = t & 31, warp = t >> 5, line = line_of(lane), jobs = hall.jobs[Jobs].jobs, turns = (jobs + Warps - 1) / Warps;
  const Seat seat(lane);
  unsigned* const work = static_cast<unsigned*>(a.work);
  const unsigned page = look(&next.own().page);
  // What a warp's turn needs: its expert's weights, of which two turns are on their way, and what that expert's gate and up let through.
  struct Eight {
    uint2 codes[Groups];
    uint8_t scales[Groups];
  } held[2]{};
  uint4 rows[Places * Rows / 32]{};
  const auto load = [&](Eight& e, int number) {
    if (number >= jobs) return;
    const int start = (hall.jobs[number].expert * Downs + panel) * Groups * 32 + lane;
#pragma unroll
    for (int i = 0; i < Groups; ++i) e.codes[i] = __ldcs(at<uint2>(a.w2) + start + i * 32), e.scales[i] = __ldcs(at<uint8_t>(a.s2) + start + i * 32);
  };
  const auto ask_rows = [&](int number) {
    if (number >= jobs) return;
#pragma unroll
    for (int i = 0; i < Places * Rows / 32; ++i) rows[i] = at<uint4>(a.middle)[number * Places * Rows + lane + i * 32];
  };
  load(held[0], warp), load(held[1], Warps + warp);
  if (!t) until(work + Upped, jobs * Ups, a.state, Fault);
  __syncthreads();
  ask_rows(warp);
  float sum = 0.f;
  int turn = 0;
#pragma unroll 1
  for (; turn < turns; ++turn) {
    const int number = turn * Warps + warp;
    Tile tile;
    tile.clear();
    float upper = 0.f, lower = 0.f;
    if (number < jobs) {
      uint4(&in)[Places][Rows] = hall.in[warp];
#pragma unroll
      for (int i = 0; i < Places * Rows / 32; ++i) (&in[0][0])[lane + i * 32] = rows[i];
      __syncwarp();
      ask_rows(number + Warps);
      Pair pair;
      pair.clear();
#pragma unroll
      for (int i = 0; i < Groups; ++i) pair.add({in[2 * i][line], in[2 * i + 1][line]}, held[0].codes[i], held[0].scales[i]);
      held[0] = held[1];
      load(held[1], number + 2 * Warps);
      tile = pair.sum();
      upper = hall.jobs[number].by[seat.row], lower = hall.jobs[number].by[seat.row + 2];
      // What an expert gives for a row that did not choose it may be no number.
      if (upper == 0.f) tile.v0 = tile.v1 = tile.v4 = tile.v5 = 0.f;
      if (lower == 0.f) tile.v2 = tile.v3 = tile.v6 = tile.v7 = 0.f;
    }
    hall.tiles.put(turn & 1, warp, tile, upper, lower);
    __syncthreads();
    sum = hall.tiles.add_to(sum, turn & 1);
  }
  const uint4* w = at<uint4>(a.down) + (panel * Panel + (lane >> 2 & 3) * 8 + line) * (512 / 8) + a.rank * (Middle / 8) + warp * 2;
  const uint4* x = at<uint4>(a.middle) + (Jobs * Places + warp * 2) * Rows + line;
  const uint4 w0 = __ldcs(w), w1 = __ldcs(w + 1);
  ask();
  if (!t) until(work + Shared, SharedUps, a.state, Fault);
  __syncthreads();
  Tile tile;
  tile.clear();
  const uint4 x0 = x[0], x1 = x[Rows];
  eight(tile, x0, w0), eight(tile, x1, w1);
  hall.tiles.put(turn & 1, warp, tile);
  __syncthreads();
  if (warp >= a.rows) return;
  sum += hall.jobs[Jobs].by[warp] * hall.tiles.add_to(0.f, turn & 1);
  mixer::send(next, page, warp, panel * Panel, sum);
}

__global__ void __launch_bounds__(Threads, Crew / 80) moe(const __grid_constant__ experts_qwen_moe_t a) {
  __shared__ Hall hall;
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
  bool planned = false;
  int ups = INT_MAX;  // where the chosen experts' gates and ups end; known with the first word of the plan
  for (;;) {
    const int number = (task - Chosen) / Ups;
    if (task >= Chosen && task < ups) {
      if (!t) hall.todo = told(todo + min(number, Jobs - 1), a.state);
      __syncthreads();
      ups = Chosen + hall.todo.jobs * Ups;
    }
    const int mixing = task - ups - Downs;
    if (task >= Chosen && mixing >= mixer::parts(next_half)) break;
    int count = 0;
    if (task < Scored) score(a, hall, task, ask), count = Scores;
    else if (task < Choice) shared_up(a, hall, task - Scored, ask), count = Shared;
    else if (task == Choice) choose(a, hall), ask(), count = Plan;
    else if (task < ups) routed_up(a, hall, hall.todo, number, (task - Chosen) % Ups, ask), count = Upped;
    else if (mixing >= 0) mixer::part(next_half, hall.mixing, mixing, ask);
    else {
      if (!planned) {
        if (!t) until(work + Plan, 1, a.state, Fault);
        __syncthreads();
        if (t < (Jobs + 1) * 3) reinterpret_cast<uint4*>(hall.jobs)[t] = __ldcg(at<uint4>(a.jobs) + t);
        __syncthreads();
        planned = true;
      }
      last(a, next_half, hall, task - ups, ask);
    }
    turn(count);
  }
  // The last block through clears the counts for the next launch: nobody reads them any more.
  if (!t) hall.task = count_up(work + Through) == Crew - 1;
  __syncthreads();
  if (hall.task && t < Counts) work[t] = 0;
  if (hall.task && !t) mixer::turn_page(next_half);
}
Kernels programs(moe);
}  // namespace

int32_t experts_qwen_moe(const experts_qwen_moe_t* d, void* queue) {
  const void* posts[] = {d->post0, d->post1, d->post2, d->post3};
  for (int i = 0; i < Cards; ++i)
    for (int j = 0; j < i; ++j)
      if (posts[i] == posts[j]) return refuse("experts_qwen_moe", "two cards share a post");
  experts_qwen_moe_t all = *d;
  if (!all.mixed) all.mixed = all.hidden;  // by then every expert has read them
  return launch_together("experts_qwen_moe", moe, Crew, Threads, all, queue);
}
