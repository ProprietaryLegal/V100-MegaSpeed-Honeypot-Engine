// SPDX-License-Identifier: Apache-2.0
// Wide one-card Qwen4 greedy sift for up to 64 rows: reads the 6-bit vocabulary codes once per
// 32-row slice (1 launch for <=32 rows, 2 slices for 33..64 rows), giving the exact FP32 greedy
// winner of head_greedy_half / head_qwen_sift_one.
//
// Uses 16 warps (512 threads) for full Volta HBM saturation and 3-step async code prefetch.
// For 17..32 rows (Eights = 4), rows_half[8][4][4][32] (64 KB) holds 8 steps (1024 cols) at a time
// so 8 consecutive steps run barrier-free; looks[80][32][776] (3.79 MiB) fits inside V100's 6 MB L2.
// For <=16 rows (Eights = 2, e.g. tail slice of 48 rows), all 16 steps + looks fit in 96 KB SMEM.
#include "../common/count.cuh"
#include "../include/head_doors.h"
#include "../links/qwen_tiles.cuh"
#include "codes.cuh"

namespace {
using namespace honeypot;
using head::better;
using head::Least;
using head::Nobody;
using head::Offer;
using qwen::Hidden;
using qwen::Rows;
using Six = head::Codes<6>;

constexpr int Blocks = 80, Quarters = 4, Columns = 62080, Own = Columns / Blocks, Strips = Own / 8, Steps = Hidden / 128, Warps = 16;
constexpr int QuarterSteps = Steps / 4, Whole = Strips / Warps, MainTurns = Whole * Steps, Turns = MainTurns + 1;
constexpr int MaxRows = 64, SliceRows = 32, ChunkRows = 16;
static_assert(Columns % Blocks == 0 && Own % 8 == 0 && Strips == Whole * Warps + 1 && Steps == Warps && QuarterSteps == 4);

struct alignas(256) PageWide {
  float bars[Quarters][SliceRows][Blocks];  // 40,960 B
  float scores[SliceRows][Blocks];          // 10,240 B
  unsigned words[SliceRows][Blocks];        // 10,240 B
};
static_assert(sizeof(PageWide) == 61440);

struct alignas(256) SiftWideWork {
  PageWide page;
};
static_assert(sizeof(SiftWideWork) <= 8077312);

struct Room16 {
  static constexpr int Eights = 2, Lines = 16;
  union {
    uint4 rows[Eights][Steps][4][32];       // 65,536 B
    float parts[Warps][Lines * 8 + 4];      //  8,448 B
    unsigned short list[ChunkRows * Own];   // 24,832 B
  };
  half looks[Lines][Own];                   // 24,832 B
  Offer best[Warps][Lines];                 //  2,048 B
  float misses[Own], lengths[Lines], bars[Lines];
  int firsts[Lines], before[Warps];
};
static_assert(sizeof(Room16) <= 96 << 10);

struct Room32 {
  static constexpr int Eights = 4, Lines = 32;
  union {
    uint4 rows_q[QuarterSteps][Eights][4][32];  // 32,768 B: 4 steps (512 cols) x 32 rows
    float parts[Warps][Lines * 8 + 4];          // 16,640 B
    unsigned short list[ChunkRows * Own];       // 24,832 B
  };
  half looks[Lines][Own];                       // 49,664 B: IN SMEM (zero global look traffic!)
  Offer best[Warps][Lines];                     //  4,096 B
  float misses[Own], lengths[Lines], bars[Lines];
  int firsts[Lines], before[Warps];
};
static_assert(sizeof(Room32) <= 96 << 10);

struct SliceArgs {
  int rows;
  int columns;
  void* state;
  SiftWideWork* work;
  const half* input;
  const uint8_t* codes;
  const float2* scales;
  const half* matrix;
  int* best;
};

__global__ void __launch_bounds__(256, 2) clear_sift_wide(SiftWideWork* work) {
  constexpr size_t Vecs = sizeof(PageWide) / 16;
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < Vecs) reinterpret_cast<uint4*>(&work->page)[i] = {};
}

__device__ __forceinline__ void compute_lengths(float* lengths, const half* input, int rows) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll 1
  for (int r = warp; r < rows; r += Warps) {
    float sq = 0.f;
    const uint4* const xp = reinterpret_cast<const uint4*>(input + size_t(r) * Hidden);
#pragma unroll 1
    for (int i = lane; i < Hidden / 8; i += 32) {
      const uint4 x = __ldcg(xp + i);
      for (const unsigned two : {x.x, x.y, x.z, x.w}) {
        const float2 v = as_floats(two);
        sq = fmaf(v.y, v.y, fmaf(v.x, v.x, sq));
      }
    }
    sq = warp_sum(sq);
    if (!lane) {
      const float len = sqrtf(sq);
      lengths[r] = fmaf(1e-6f, len, len);
    }
  }
}

__device__ __forceinline__ void load_q_rows32(Room32& room, int step_base, const half* input, int rows) {
  const int t = qwen::self(), lane = t & 31, j = (t >> 5) & 3, e = t >> 7;
  const Seat seat(lane);
  const int row = e * Rows + seat.line;
  const int col_base = seat.group * (Hidden / 4) + j * 8;
  const half* const rptr = row < rows ? input + size_t(row) * Hidden + col_base : nullptr;
#pragma unroll
  for (int s = 0; s < QuarterSteps; ++s) {
    room.rows_q[s][e][j][lane] = rptr ? __ldg(reinterpret_cast<const uint4*>(rptr + (step_base + s) * 32)) : uint4{};
  }
}

__global__ __launch_bounds__(512, 1) void sift_wide_32(SliceArgs d) {
  extern __shared__ __align__(16) char hall[];
  auto& room = *reinterpret_cast<Room32*>(hall);
  constexpr int Eights = 4, Lines = 32, Threads = 32 * Warps, Quads = Blocks / 4;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, block = blockIdx.x;
  const Seat seat(lane);
  PageWide& page = d.work->page;

  for (int i = t; i < Warps * Lines; i += Threads) room.best[i / Lines][i % Lines] = {Least, 0};
  if (t < Lines) room.bars[t] = Least;
  compute_lengths(room.lengths, d.input, d.rows);
  __syncthreads();

  const auto word_of = [&](int q, int i) { return block + (i * Quarters + q) * Blocks; };
  const auto in_full = [&](int row, int q, int i) { return head::in_full<1, false, Hidden>(d.input + size_t(row) * Hidden, d.matrix, 0, {word_of(q, i)}); };

#pragma unroll 1
  for (int q = 0; q < Quarters; ++q) {
    const uint8_t* const qcodes = d.codes + ((size_t(block) * Quarters + q) * Strips) * Steps * Six::Bytes;
    const float2* const qscales = d.scales + (size_t(block) * Quarters + q) * Own;
    const auto ask = [&](Six& to, int turn) {
      if (turn >= Turns) return;
      const int step = turn < MainTurns ? (turn / Steps * Warps + warp) * Steps + turn % Steps : Whole * Warps * Steps + warp;
      to.ask(qcodes + size_t(step) * Six::Bytes, seat.group * 8 + seat.line);
    };

    Six next[3];
#pragma unroll
    for (int i = 0; i < 3; ++i) ask(next[i], i);
    Tile sum[Eights];
#pragma unroll
    for (int e = 0; e < Eights; ++e) sum[e].clear();

#pragma unroll 1
    for (int wb = 0; wb < Whole; ++wb) {
#pragma unroll 1
      for (int qtr = 0; qtr < 4; ++qtr) {
        load_q_rows32(room, qtr * QuarterSteps, d.input, d.rows);
        __syncthreads();
#pragma unroll 1
        for (int s = 0; s < QuarterSteps; ++s) {
          const int turn = wb * Steps + qtr * QuarterSteps + s;
          const Six now = next[0];
          next[0] = next[1], next[1] = next[2];
          ask(next[2], turn + 3);
          now.multiply(sum, &room.rows_q[s][0][0][lane], 4 * 32);
        }
        __syncthreads();
      }
      const int strip = wb * Warps + warp;
#pragma unroll
      for (int e = 0; e < Eights; ++e) {
        qwen::add_groups(sum[e]);
        if (!seat.group) {
          const int row = e * Rows + seat.row, word = strip * 8 + seat.column;
          const float4 front = __ldg(reinterpret_cast<const float4*>(qscales + word)), back = __ldg(reinterpret_cast<const float4*>(qscales + word + 4));
          *reinterpret_cast<half2*>(&room.looks[row][word]) = __floats2half2_rn(sum[e].v0 * front.x, sum[e].v1 * front.z);
          *reinterpret_cast<half2*>(&room.looks[row][word + 4]) = __floats2half2_rn(sum[e].v4 * back.x, sum[e].v5 * back.z);
          *reinterpret_cast<half2*>(&room.looks[row + 2][word]) = __floats2half2_rn(sum[e].v2 * front.x, sum[e].v3 * front.z);
          *reinterpret_cast<half2*>(&room.looks[row + 2][word + 4]) = __floats2half2_rn(sum[e].v6 * back.x, sum[e].v7 * back.z);
          if (row == 0) room.misses[word] = front.y, room.misses[word + 1] = front.w, room.misses[word + 4] = back.y, room.misses[word + 5] = back.w;
        }
        sum[e].clear();
      }
    }

    // Last strip (97th): warp w handles step w directly from L2.
    {
      const Six now = next[0];
      now.multiply_with(sum, [&](int e, int j) {
        const int row = e * Rows + seat.line;
        if (row >= d.rows) return uint4{};
        return __ldg(reinterpret_cast<const uint4*>(d.input + size_t(row) * Hidden + seat.group * (Hidden / 4) + warp * 32 + j * 8));
      });
    }
#pragma unroll
    for (int e = 0; e < Eights; ++e) qwen::add_groups(sum[e]);
    __syncthreads();
    if (!seat.group) {
#pragma unroll
      for (int e = 0; e < Eights; ++e) {
        float* const at = room.parts[warp] + (e * Rows + seat.row) * 8 + seat.column;
        at[0] = sum[e].v0, at[1] = sum[e].v1, at[4] = sum[e].v4, at[5] = sum[e].v5;
        at[16] = sum[e].v2, at[17] = sum[e].v3, at[20] = sum[e].v6, at[21] = sum[e].v7;
      }
    }
    __syncthreads();
    if (t < Lines * 8) {
      float all = 0.f;
#pragma unroll
      for (int i = 0; i < Warps; ++i) all += room.parts[i][t];
      const int word = Whole * Warps * 8 + t % 8;
      const float2 scale = __ldg(qscales + word);
      room.looks[t / 8][word] = __float2half_rn(all * scale.x);
      if (t < 8) room.misses[word] = scale.y;
    }
    __syncthreads();

#pragma unroll 1
    for (int r = warp; r < d.rows; r += Warps) {
      Offer best{Least, unsigned(Own)};
#pragma unroll 1
      for (int i = lane; i < Own; i += 32)
        if (const float look = __half2float(room.looks[r][i]); word_of(q, i) < d.columns && (look > best.score || best.id == unsigned(Own)))
          best = {look, unsigned(i)};
      const Offer picked = head::best_of_warp(best);
      const int one = picked.id < unsigned(Own) ? int(picked.id) : -1;
      const Offer mine = one >= 0 ? in_full(r, q, one) : Offer{Least, 0};
      if (!lane) {
        if (one >= 0) room.best[warp][r] = better(room.best[warp][r], mine);
        room.firsts[r] = one;
        qwen::tell(&page.bars[q][r][block], qwen::shown(mine.score));
      }
    }
    __syncthreads();
    qwen::first_sign(&page.bars[q][block % d.rows][(block * 7 + t) % Blocks]);
#pragma unroll 1
    for (int r = warp; r < d.rows; r += Warps) {
      uint4 got{};
      qwen::await([&] {
        if (lane < Quads && !qwen::there(got)) got = qwen::look4(page.bars[q][r] + lane * 4);
        return lane >= Quads || qwen::there(got);
      }, d.state);
      float bar = room.bars[r];
      if (lane < Quads)
        for (const unsigned v : {got.x, got.y, got.z, got.w}) bar = fmaxf(bar, __uint_as_float(v));
      bar = warp_max(bar);
      if (!lane) room.bars[r] = bar;
    }
    __syncthreads();

#pragma unroll 1
    for (int r0 = 0; r0 < d.rows; r0 += ChunkRows) {
      const int rc = min(ChunkRows, d.rows - r0);
      unsigned todo = 0;
#pragma unroll 1
      for (int i = 0; i * Threads + t < rc * Own; ++i) {
        const int at = i * Threads + t, r = r0 + at / Own, word = at % Own;
        const float look = __half2float(room.looks[r][word]);
        const float most = look + (room.lengths[r] * room.misses[word] + fabsf(look) * 0x1p-11f + 0x1p-24f);
        if (!(most < room.bars[r]) && word != room.firsts[r] && word_of(q, word) < d.columns) todo |= 1u << i;
      }
      int upto = __popc(todo);
#pragma unroll
      for (int far = 1; far < 32; far *= 2) {
        const int more = __shfl_up_sync(~0u, upto, far);
        if (lane >= far) upto += more;
      }
      if (lane == 31) room.before[warp] = upto;
      __syncthreads();
      int at = upto - __popc(todo), many = 0;
#pragma unroll
      for (int i = 0; i < Warps; ++i) {
        const int n = room.before[i];
        many += n, at += i < warp ? n : 0;
      }
      if (many > 0) {
#pragma unroll 1
        for (; todo; todo &= todo - 1) room.list[at++] = static_cast<unsigned short>((__ffs(todo) - 1) * Threads + t);
        __syncthreads();
#pragma unroll 1
        for (int i = warp; i < many; i += Warps) {
          const int r = r0 + room.list[i] / Own, word = room.list[i] % Own;
          const Offer one = in_full(r, q, word);
          if (!lane) room.best[warp][r] = better(room.best[warp][r], one);
        }
      }
      __syncthreads();
    }
  }

  if (t < d.rows) {
    Offer best = room.best[0][t];
#pragma unroll
    for (int i = 1; i < Warps; ++i) best = better(best, room.best[i][t]);
    qwen::tell(&page.scores[t][block], qwen::shown(best.score));
    qwen::tell(&page.words[t][block], best.id == Nobody ? Nobody : best.id + 1);
  }
  __syncthreads();

  if (block < d.rows && !warp) {
    uint4 sc{}, wd{};
    qwen::await([&] {
      if (lane < Quads && !qwen::there(sc)) sc = qwen::look4(page.scores[block] + lane * 4);
      if (lane < Quads && !qwen::there(wd)) wd = qwen::look4(page.words[block] + lane * 4);
      return lane >= Quads || (qwen::there(sc) && qwen::there(wd));
    }, d.state);
    Offer best{Least, 0};
    const auto take = [&](unsigned score, unsigned word) {
      if (word) best = better(best, {__uint_as_float(score), word == Nobody ? Nobody : word - 1});
    };
    if (lane < Quads) take(sc.x, wd.x), take(sc.y, wd.y), take(sc.z, wd.z), take(sc.w, wd.w);
    best = head::best_of_warp(best);
    if (!lane) d.best[block] = best.id == Nobody ? -1 : int(best.id);
  }
}

__global__ __launch_bounds__(512, 1) void sift_wide_16(SliceArgs d) {
  extern __shared__ __align__(16) char hall[];
  auto& room = *reinterpret_cast<Room16*>(hall);
  constexpr int Eights = 2, Lines = 16, Threads = 32 * Warps, Quads = Blocks / 4;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, block = blockIdx.x;
  const Seat seat(lane);
  PageWide& page = d.work->page;

  for (int i = t; i < Warps * Lines; i += Threads) room.best[i / Lines][i % Lines] = {Least, 0};
  if (t < Lines) room.bars[t] = Least;
  compute_lengths(room.lengths, d.input, d.rows);
  __syncthreads();

  const auto word_of = [&](int q, int i) { return block + (i * Quarters + q) * Blocks; };
  const auto in_full = [&](int row, int q, int i) { return head::in_full<1, false, Hidden>(d.input + size_t(row) * Hidden, d.matrix, 0, {word_of(q, i)}); };

#pragma unroll 1
  for (int q = 0; q < Quarters; ++q) {
    // Load all 16 steps of <=16 rows into SMEM once (zero barriers during scan!).
    const int eight = (t >> 5) & 3;
#pragma unroll
    for (int e = 0; e < Eights; ++e) {
      const int row = e * Rows + seat.line;
      const half* const rptr = row < d.rows ? d.input + size_t(row) * Hidden + seat.group * (Hidden / 4) + eight * 8 : nullptr;
#pragma unroll
      for (int i = 0; i < 4; ++i)
        room.rows[e][t / 128 + 4 * i][eight][lane] = rptr ? __ldcg(reinterpret_cast<const uint4*>(rptr + (t / 128 + 4 * i) * 32)) : uint4{};
    }
    __syncthreads();

    const uint8_t* const qcodes = d.codes + ((size_t(block) * Quarters + q) * Strips) * Steps * Six::Bytes;
    const float2* const qscales = d.scales + (size_t(block) * Quarters + q) * Own;
    const auto ask = [&](Six& to, int turn) {
      if (turn >= Turns) return;
      const int step = turn < MainTurns ? (turn / Steps * Warps + warp) * Steps + turn % Steps : Whole * Warps * Steps + warp;
      to.ask(qcodes + size_t(step) * Six::Bytes, seat.group * 8 + seat.line);
    };
    Six next[3];
#pragma unroll
    for (int i = 0; i < 3; ++i) ask(next[i], i);
    Tile sum[Eights];
#pragma unroll
    for (int e = 0; e < Eights; ++e) sum[e].clear();
#pragma unroll 1
    for (int turn = 0; turn < Turns; ++turn) {
      const bool last = turn == Turns - 1;
      const Six now = next[0];
      next[0] = next[1], next[1] = next[2];
      ask(next[2], turn + 3);
      now.multiply(sum, &room.rows[0][last ? warp : turn % Steps][0][lane], Steps * 4 * 32);
      if (last || turn % Steps < Steps - 1) continue;
      const int strip = turn / Steps * Warps + warp;
#pragma unroll
      for (int e = 0; e < Eights; ++e) {
        qwen::add_groups(sum[e]);
        if (!seat.group) {
          const int row = e * Rows + seat.row, word = strip * 8 + seat.column;
          const float4 front = __ldg(reinterpret_cast<const float4*>(qscales + word)), back = __ldg(reinterpret_cast<const float4*>(qscales + word + 4));
          *reinterpret_cast<half2*>(&room.looks[row][word]) = __floats2half2_rn(sum[e].v0 * front.x, sum[e].v1 * front.z);
          *reinterpret_cast<half2*>(&room.looks[row][word + 4]) = __floats2half2_rn(sum[e].v4 * back.x, sum[e].v5 * back.z);
          *reinterpret_cast<half2*>(&room.looks[row + 2][word]) = __floats2half2_rn(sum[e].v2 * front.x, sum[e].v3 * front.z);
          *reinterpret_cast<half2*>(&room.looks[row + 2][word + 4]) = __floats2half2_rn(sum[e].v6 * back.x, sum[e].v7 * back.z);
          if (row == 0) room.misses[word] = front.y, room.misses[word + 1] = front.w, room.misses[word + 4] = back.y, room.misses[word + 5] = back.w;
        }
        sum[e].clear();
      }
    }
#pragma unroll
    for (int e = 0; e < Eights; ++e) qwen::add_groups(sum[e]);
    __syncthreads();
    if (!seat.group) {
#pragma unroll
      for (int e = 0; e < Eights; ++e) {
        float* const at = room.parts[warp] + (e * Rows + seat.row) * 8 + seat.column;
        at[0] = sum[e].v0, at[1] = sum[e].v1, at[4] = sum[e].v4, at[5] = sum[e].v5;
        at[16] = sum[e].v2, at[17] = sum[e].v3, at[20] = sum[e].v6, at[21] = sum[e].v7;
      }
    }
    __syncthreads();
    if (t < Lines * 8) {
      float all = 0.f;
#pragma unroll
      for (int i = 0; i < Warps; ++i) all += room.parts[i][t];
      const int word = Whole * Warps * 8 + t % 8;
      const float2 scale = __ldg(qscales + word);
      room.looks[t / 8][word] = __float2half_rn(all * scale.x);
      if (t < 8) room.misses[word] = scale.y;
    }
    __syncthreads();

    if (warp < d.rows) {
      Offer best{Least, unsigned(Own)};
#pragma unroll 1
      for (int i = lane; i < Own; i += 32)
        if (const float look = __half2float(room.looks[warp][i]); word_of(q, i) < d.columns && (look > best.score || best.id == unsigned(Own)))
          best = {look, unsigned(i)};
      const Offer picked = head::best_of_warp(best);
      const int one = picked.id < unsigned(Own) ? int(picked.id) : -1;
      const Offer mine = one >= 0 ? in_full(warp, q, one) : Offer{Least, 0};
      if (!lane) {
        if (one >= 0) room.best[warp][warp] = better(room.best[warp][warp], mine);
        room.firsts[warp] = one;
        qwen::tell(&page.bars[q][warp][block], qwen::shown(mine.score));
      }
    }
    __syncthreads();
    qwen::first_sign(&page.bars[q][block % d.rows][(block * 7 + t) % Blocks]);
    if (warp < d.rows) {
      uint4 got{};
      qwen::await([&] {
        if (lane < Quads && !qwen::there(got)) got = qwen::look4(page.bars[q][warp] + lane * 4);
        return lane >= Quads || qwen::there(got);
      }, d.state);
      float bar = room.bars[warp];
      if (lane < Quads)
        for (const unsigned v : {got.x, got.y, got.z, got.w}) bar = fmaxf(bar, __uint_as_float(v));
      bar = warp_max(bar);
      if (!lane) room.bars[warp] = bar;
    }
    __syncthreads();

    unsigned todo = 0;
#pragma unroll 1
    for (int i = 0; i * Threads + t < d.rows * Own; ++i) {
      const int at = i * Threads + t, r = at / Own, word = at % Own;
      const float look = __half2float(room.looks[r][word]);
      const float most = look + (room.lengths[r] * room.misses[word] + fabsf(look) * 0x1p-11f + 0x1p-24f);
      if (!(most < room.bars[r]) && word != room.firsts[r] && word_of(q, word) < d.columns) todo |= 1u << i;
    }
    int upto = __popc(todo);
#pragma unroll
    for (int far = 1; far < 32; far *= 2) {
      const int more = __shfl_up_sync(~0u, upto, far);
      if (lane >= far) upto += more;
    }
    if (lane == 31) room.before[warp] = upto;
    __syncthreads();
    int at = upto - __popc(todo), many = 0;
#pragma unroll
    for (int i = 0; i < Warps; ++i) {
      const int n = room.before[i];
      many += n, at += i < warp ? n : 0;
    }
    if (many > 0) {
#pragma unroll 1
      for (; todo; todo &= todo - 1) room.list[at++] = static_cast<unsigned short>((__ffs(todo) - 1) * Threads + t);
      __syncthreads();
#pragma unroll 1
      for (int i = warp; i < many; i += Warps) {
        const int r = room.list[i] / Own, word = room.list[i] % Own;
        const Offer one = in_full(r, q, word);
        if (!lane) room.best[warp][r] = better(room.best[warp][r], one);
      }
    }
    __syncthreads();
  }

  if (t < d.rows) {
    Offer best = room.best[0][t];
#pragma unroll
    for (int i = 1; i < Warps; ++i) best = better(best, room.best[i][t]);
    qwen::tell(&page.scores[t][block], qwen::shown(best.score));
    qwen::tell(&page.words[t][block], best.id == Nobody ? Nobody : best.id + 1);
  }
  __syncthreads();

  if (block < d.rows && !warp) {
    uint4 sc{}, wd{};
    qwen::await([&] {
      if (lane < Quads && !qwen::there(sc)) sc = qwen::look4(page.scores[block] + lane * 4);
      if (lane < Quads && !qwen::there(wd)) wd = qwen::look4(page.words[block] + lane * 4);
      return lane >= Quads || (qwen::there(sc) && qwen::there(wd));
    }, d.state);
    Offer best{Least, 0};
    const auto take = [&](unsigned score, unsigned word) {
      if (word) best = better(best, {__uint_as_float(score), word == Nobody ? Nobody : word - 1});
    };
    if (lane < Quads) take(sc.x, wd.x), take(sc.y, wd.y), take(sc.z, wd.z), take(sc.w, wd.w);
    best = head::best_of_warp(best);
    if (!lane) d.best[block] = best.id == Nobody ? -1 : int(best.id);
  }
}

Kernels w16(int(sizeof(Room16)), sift_wide_16), w32(int(sizeof(Room32)), sift_wide_32), clr(clear_sift_wide);
}  // namespace

int32_t head_qwen_sift_wide_one(const head_qwen_sift_wide_one_t* d, void* queue) {
  if (d->rows < 1 || d->rows > MaxRows) return refuse("head_qwen_sift_wide_one", "rows out of range");
  if (d->columns < Blocks || d->columns > Blocks * Quarters * Own) return refuse("head_qwen_sift_wide_one", "columns out of range");
  if (bad_ptr(d->best, 4) || bad_ptrs(d->state, d->work, d->input, d->codes, d->scales, d->matrix))
    return refuse("head_qwen_sift_wide_one", "null or misaligned pointer");
  auto* const work = static_cast<SiftWideWork*>(d->work);
  const auto* const input = static_cast<const half*>(d->input);
  auto* const best = static_cast<int*>(d->best);
  for (int at = 0; at < d->rows; at += SliceRows) {
    const int chunk = min(SliceRows, d->rows - at);
    if (int e = launch("head_qwen_sift_wide_one", clear_sift_wide, dim3(Blocks), 256, work, queue)) return e;
    const SliceArgs sa{
        chunk,
        d->columns,
        d->state,
        work,
        input + size_t(at) * Hidden,
        static_cast<const uint8_t*>(d->codes),
        static_cast<const float2*>(d->scales),
        static_cast<const half*>(d->matrix),
        best + at,
    };
    auto fn = chunk <= 16 ? sift_wide_16 : sift_wide_32;
    if (int e = launch_together("head_qwen_sift_wide_one", fn, Blocks, 32 * Warps, sa, queue)) return e;
  }
  return 0;
}
