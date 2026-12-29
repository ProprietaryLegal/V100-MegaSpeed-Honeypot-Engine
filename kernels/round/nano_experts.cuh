// SPDX-License-Identifier: Apache-2.0
// The experts of a round in a walk: each that some row has chosen once, for all rows that share it, eight at most. Of recorded rounds four rows ask for 28 different ones and eight for 46, not for
// 40 and 80. For up to eight rows a row always has the same place among the eight of a tensor step; for more those rows stand there that want the expert.
//
// An expert lies in the card's memory as it comes: the codes of an output beside each other, 32 inputs in sixteen bytes with one scale. A warp takes sixteen outputs at a time: two tiles of eight
// rows by eight outputs, each in four parts of the inputs: thirty-twos 0, 4, 8, ...; 1, 5, 9, ...; and so on. Every part goes from its first input to its last, then (0 + 1) + (2 + 3). So a row's
// sums are the same whoever else is in the round.
#pragma once
#include "../common/nvfp4.cuh"
#include "../common/tensor.cuh"
#include "../experts/nano_product.cuh"
#include "nano_list.cuh"

namespace honeypot::nano {

#if NANO_ROWS == 8
struct Wanted {
  uint32_t slots;  // four bits a row: which of its ten choices this expert is, counted from one, or 0
  int expert;
  __device__ __forceinline__ int choice(int place) const { return place * Choices + int(slots >> place * 4 & 15) - 1; }
  __device__ __forceinline__ bool any(int place) const { return slots >> place * 4 & 15; }
};
#else
struct Wanted {
  int16_t who[8];  // choices, ten a row, counted from one, or 0
  int expert;
  __device__ __forceinline__ int choice(int place) const { return who[place] - 1; }
  __device__ __forceinline__ bool any(int place) const { return who[place]; }
};
#endif
struct Plan {
  Wanted of[Rows * Choices];
  int count;
};
struct ExpertRoom {
  union {
    // What an expert is multiplied with, and the same for the one behind it. Sixteen bytes more a row: so eight threads with a row each meet every bank once. Without them a turn takes twice as long.
    uint4 rows[2][8][128 + 1];
    struct {
      uint32_t slots[Scores], some[2 * BlockWarps];
    };
    struct {
      uint32_t rows[Scores];   // of each expert: a bit for each row that wants it
      int first[Scores];       // where its places in the plan begin
      int before[BlockWarps];
    } many;
  };
  Plan plan;
};
static_assert(sizeof(ExpertRoom) <= sizeof(walk::Hall::room));

// In the order of their numbers. Every block makes the same list for itself: that takes less than to wait for one that does. An expert that more than
// eight rows want has several places.
#if NANO_ROWS == 8
__device__ __forceinline__ void make_plan(ExpertRoom& room, const int* ids, int rows) {
  const int t = threadIdx.x, mine = t < rows * Choices ? __ldcg(ids + t) : -1, lane = t & 31, warp = t >> 5;
  room.slots[t] = room.slots[t + 256] = 0;
  __syncthreads();
  if (mine >= 0) atomicAdd(room.slots + mine, uint32_t(t % Choices + 1) << t / Choices * 4);
  __syncthreads();
  const int number = warp * 64 + lane;
  const uint32_t first = room.slots[number], second = room.slots[number + 32], some = __ballot_sync(~0u, first), more = __ballot_sync(~0u, second);
  if (lane == 0) room.some[2 * warp] = some, room.some[2 * warp + 1] = more;
  __syncthreads();
  int before = 0, all = 0;
#pragma unroll
  for (int i = 0; i < 2 * BlockWarps; ++i) {
    const int n = __popc(room.some[i]);
    before += i < 2 * warp ? n : 0;
    all += n;
  }
  const uint32_t below = (1u << lane) - 1;
  if (first) room.plan.of[before + __popc(some & below)] = {first, number};
  if (second) room.plan.of[before + __popc(some) + __popc(more & below)] = {second, number + 32};
  if (t == 0) room.plan.count = all;
  __syncthreads();
}
#else
__device__ __forceinline__ void make_plan(ExpertRoom& room, const int* ids, int rows) {
  const int t = threadIdx.x, mine = t < rows * Choices ? __ldcg(ids + t) : -1, next = t + 256 < rows * Choices ? __ldcg(ids + t + 256) : -1, lane = t & 31, warp = t >> 5;
  auto& many = room.many;
  many.rows[t] = many.rows[t + 256] = 0;
  __syncthreads();
  if (mine >= 0) atomicOr(many.rows + mine, 1u << t / Choices);
  if (next >= 0) atomicOr(many.rows + next, 1u << (t + 256) / Choices);
  __syncthreads();
  const int number = warp * 64 + lane, here = (__popc(many.rows[number]) + 7) / 8, there = (__popc(many.rows[number + 32]) + 7) / 8;
  const auto up_to_here = [&](int all) {
#pragma unroll
    for (int by = 1; by < 32; by *= 2) {
      const int other = __shfl_up_sync(~0u, all, by);
      if (lane >= by) all += other;
    }
    return all;
  };
  const int first = up_to_here(here), second = up_to_here(there), front = __shfl_sync(~0u, first, 31);
  if (lane == 31) many.before[warp] = front + second;
  __syncthreads();
  int base = 0, all = 0;
#pragma unroll
  for (int w = 0; w < BlockWarps; ++w) {
    base += w < warp ? many.before[w] : 0;
    all += many.before[w];
  }
  many.first[number] = base + first - here, many.first[number + 32] = base + front + second - there;
  if (t == 0) room.plan.count = all;
  __syncthreads();
  // All places are empty, then every choice takes its own: the rows of an expert stand in their order.
#pragma unroll 1
  for (int i = t; i < all; i += 256)
#pragma unroll
    for (int two = 0; two < 4; ++two) reinterpret_cast<int*>(room.plan.of[i].who)[two] = 0;
  __syncthreads();
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int choice = t + k * 256, expert = k ? next : mine;
    if (expert < 0) continue;
    const int rank = __popc(many.rows[expert] & ((1u << choice / Choices) - 1u));
    auto& place = room.plan.of[many.first[expert] + rank / 8];
    place.who[rank % 8] = int16_t(choice + 1);
    if (rank % 8 == 0) place.expert = expert;
  }
  __syncthreads();
}
#endif

// A scale as two halves, 2^14 times what it means: eight_of_panel() gives a code's value too small by that. What is left of a weight below 2^-24 no half holds.
__device__ __forceinline__ half2 factor_of(uint32_t scale) {
  return as_halves(uint32_t(max(int(scale) - 98, 0)) * 0x04000400u);
}

// eight_of_panel() gives the values 0, 4, 1, 5, 2, 6, 3, 7 of the eight: so what they are multiplied with lies in this order too.
__device__ __forceinline__ uint4 in_turn(uint4 x) {
  const auto lower = [](uint32_t a, uint32_t b) { return __byte_perm(a, b, 0x5410); };
  const auto upper = [](uint32_t a, uint32_t b) { return __byte_perm(a, b, 0x7632); };
  return {lower(x.x, x.z), upper(x.x, x.z), lower(x.y, x.w), upper(x.y, x.w)};
}

// Both matrices of all experts. A unit is what a block has of one matrix of one expert at a time: 128 outputs. The first matrices have eight units an expert, the second six. Ten experts are a
// round of the first ones, one unit for each block, and a count for each round says when its middle values are there: so whoever is through with the first matrices goes on with the second ones
// and waits for nobody. Who had fewer units of the first has more of the second: those are dealt from the last block on.
constexpr int Rounds = Rows * Choices * 8 / Team;
static_assert(3 * walk::Apart + Rounds <= Meetings);

__device__ __forceinline__ void experts_step(Here& here) {
  constexpr int Tiles = 2, Each = BlockWarps * Tiles * 8;  // outputs of a block at a time
  ExpertRoom& room = *reinterpret_cast<ExpertRoom*>(here.room());
  const auto door = [&]() -> const Experts& { return here.step().as<Experts>(); };
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const Seat seat(lane);
  uint32_t* const done = here.walk.counts + 3 * walk::Apart;
  const int block = here.block();

  // Where a block is.
  struct Place {
    int unit;
    bool second;
    __device__ __forceinline__ int units() const { return second ? 6 : 8; }
    __device__ __forceinline__ int expert() const { return unit / units(); }
  } now{block, false};
  int count = 0;
  const auto exists = [&](const Place& p) { return p.unit < count * p.units(); };
  const auto behind = [&](Place p) {
    p.unit += Team;
    if (!p.second && !exists(p)) p = {Team - 1 - block, true};
    return p;
  };

  // While a turn is multiplied the codes of the next one are on their way, 2 KB a warp and their scales. `asking`: the unit whose turn `asked` is the next to be asked for. Both halves of a line
  // are asked for one behind the other: for halves of lines at different times the memory of a V100 gives 520 to 680 GB/s instead of 830 (MEASURED).
  uint4 code[Tiles][2] = {};
  uint2 scale[Tiles] = {};
  Place asking = now;
  int asked = 0;
  const uint4* codes = nullptr;
  const uint2* scales = nullptr;
  int line = 0;  // bytes of an output's codes; its scales are a sixteenth of that
  const auto begin = [&]() __attribute__((always_inline)) {
    const Place& p = asking;
    if (!exists(p)) return;
    const int outputs = p.second ? Latents : 1024, output = room.plan.of[p.expert()].expert * outputs + p.unit % p.units() * Each + warp * Tiles * 8 + seat.line;
    line = p.second ? 512 : 384;
    codes = reinterpret_cast<const uint4*>((p.second ? door().codes[1] : door().codes[0]) + size_t(output) * line) + seat.group;
    scales = reinterpret_cast<const uint2*>((p.second ? door().scales[1] : door().scales[0]) + output * (line / 16));
  };
  const auto ask = [&]() __attribute__((always_inline)) {
    if (!exists(asking)) return;
#pragma unroll
    for (int p = 0; p < Tiles; ++p) {
#pragma unroll
      for (int j = 0; j < 2; ++j) code[p][j] = __ldcs(codes + p * (line / 2) + (asked * 2 + j) * 4);
      scale[p] = __ldcs(scales + p * (line / 16) + asked);
    }
    if (++asked < line / 128) return;
    asking = behind(asking), asked = 0;
    begin();
  };
  // The middle values of an expert for the rows that have it. Of more than eight rows also what they bring to its first matrix.
  uint4 coming[4] = {};
  const auto fresh = [&](const Place& p) { return p.second || Eights > 1; };
  const auto ask_rows = [&](const Place& p) __attribute__((always_inline)) {
    if (t == 0 && p.second) {
      const int round = p.expert() * 8 / Team, want = min(count * 8 - round * Team, Team);
      uint32_t so_far;
      do asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(so_far) : "l"(done + round) : "memory");
      while (int(so_far) < want);
    }
    __syncthreads();
    const auto& wanted = room.plan.of[p.expert()];
    if (!p.second && t % 128 >= Latents / 8) return;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int place = q * 2 + t / 128;
      if (!wanted.any(place)) continue;
      const int choice = wanted.choice(place);
      coming[q] = __ldcg(reinterpret_cast<const uint4*>(p.second ? door().mid + choice * 1024 : door().latent + choice / Choices * Latents) + t % 128);
    }
  };
  const auto lay_rows = [&](int where) __attribute__((always_inline)) {
#pragma unroll
    for (int q = 0; q < 4; ++q) room.rows[where][q * 2 + t / 128][t % 128] = in_turn(coming[q]);
    __syncthreads();
  };

  here.wait();
  {
    // Of eight rows at most all bring what they have to every expert's first matrix: that is fetched once.
    const int rows = Eights == 1 ? here.step().rows : 0;
    uint4 latent[3] = {};
#pragma unroll
    for (int q = 0; q < 3; ++q)
      if (t + q * 256 < rows * (Latents / 8)) latent[q] = __ldcg(reinterpret_cast<const uint4*>(door().latent) + t + q * 256);
    make_plan(room, door().ids, here.step().rows);
#pragma unroll
    for (int q = 0; q < 3; ++q)
      if (t + q * 256 < rows * (Latents / 8)) room.rows[0][(t + q * 256) / (Latents / 8)][(t + q * 256) % (Latents / 8)] = in_turn(latent[q]);
  }
  count = room.plan.count;
  if (!exists(now)) now = behind(now);
  asking = now;
  begin();
  ask();
  __syncthreads();
  int where = 0, turn = 0;
  if (fresh(now) && exists(now)) ask_rows(now), lay_rows(0);
  Place next = behind(now);
  bool more = exists(next);
  if (more && (Eights > 1 ? next.second == now.second : now.second)) ask_rows(next);
  Tile sum[Tiles];
#pragma unroll
  for (int p = 0; p < Tiles; ++p) sum[p].clear();

#pragma unroll 1
  while (exists(now)) {
    half2 by[Tiles][2];
    uint4 mine[Tiles][2];
#pragma unroll
    for (int p = 0; p < Tiles; ++p) {
      by[p][0] = factor_of(scale[p].x >> seat.group * 8 & 255), by[p][1] = factor_of(scale[p].y >> seat.group * 8 & 255);
      mine[p][0] = code[p][0], mine[p][1] = code[p][1];
    }
    ask();
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const uint4* const x = room.rows[where][seat.line] + ((turn * 2 + j) * 4 + seat.group) * 4;
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const uint4 eight = x[s];
#pragma unroll
        for (int p = 0; p < Tiles; ++p) {
          const uint4 c = mine[p][j], w = eight_of_panel(s == 0 ? c.x : s == 1 ? c.y : s == 2 ? c.z : c.w, by[p][j]);
          sum[p].add_row_column(make_uint2(eight.x, eight.y), make_uint2(w.x, w.y));
          sum[p].add_row_column(make_uint2(eight.z, eight.w), make_uint2(w.z, w.w));
        }
      }
    }
    if (++turn < (now.second ? 4 : 3)) continue;
    turn = 0;
    const auto& wanted = room.plan.of[now.expert()];
#pragma unroll
    for (int p = 0; p < Tiles; ++p) {
      Tile& v = sum[p];
#pragma unroll
      for (int mask = 4; mask <= 8; mask *= 2) {
        const auto fold = [&](float& x) { x += __shfl_xor_sync(~0u, x, mask); };
        fold(v.v0), fold(v.v1), fold(v.v2), fold(v.v3), fold(v.v4), fold(v.v5), fold(v.v6), fold(v.v7);
      }
      // Each of the four groups has all sixty-four sums now, and writes a quarter.
      const int g = seat.group, place = seat.row + (g >> 1) * 2;
      const float x = g == 0 ? v.v0 : g == 1 ? v.v4 : g == 2 ? v.v2 : v.v6, y = g == 0 ? v.v1 : g == 1 ? v.v5 : g == 2 ? v.v3 : v.v7;
      v.clear();
      if (!wanted.any(place)) continue;
      const int column = now.unit % now.units() * Each + (warp * Tiles + p) * 8 + (lane & 2) + (g & 1) * 4, of = wanted.choice(place);
      if (now.second) *reinterpret_cast<float2*>(door().sums + of * Latents + column) = {x, y};
      else *reinterpret_cast<half2*>(door().mid + of * 1024 + column) = __floats2half2_rn(expert::activate(x), expert::activate(y));
    }
    if (!now.second) {
      asm volatile("fence.acq_rel.gpu;");
      __syncthreads();
      if (t == 0) atomicAdd(done + now.unit / Team, 1u);
      if (more && next.second) ask_rows(next);
    }
    if (more && fresh(next)) lay_rows(where ^= 1);
    now = next, next = behind(now);
    more = more && exists(next);
    if (more && (Eights > 1 ? next.second == now.second : now.second)) ask_rows(next);
  }
  here.block_tells();
}

// The sums of a row's ten experts, in the order of its choices, go to all cards.
__device__ __forceinline__ void combine_step(Here& here) {
  const Combine& a = here.step().as<Combine>();
  const int i = here.block() * 256 + threadIdx.x, row = i / (Latents / 2), word = i % (Latents / 2);
  here.wait();
  // All experts are through, and nobody asks for their counts before the next layer's have begun.
  if (i < Rounds) here.walk.counts[3 * walk::Apart + i] = 0;
  if (row < here.step().rows) {
    const auto* from = reinterpret_cast<const float2*>(a.sums + size_t(row) * Choices * Latents) + word;
    float gain[Choices];
    float2 product[Choices];
#pragma unroll
    for (int k = 0; k < Choices; ++k) gain[k] = __ldcg(a.gains + row * Choices + k), product[k] = __ldcg(from + k * (Latents / 2));
    float x = 0, y = 0;
#pragma unroll
    for (int k = 0; k < Choices; ++k) {
      x += gain[k] * product[k].x;
      y += gain[k] * product[k].y;
    }
    const half2 v = __floats2half2_rn(x, y);
    const unsigned turn = here.turns()[row] + unsigned(a.exchange), sent = links::pack(__low2float(v), __high2float(v)) | links::mark(turn);
#pragma unroll
    for (int k = 0; k < 4; ++k)
      if (k < a.mail.cards) a.mail.row(k, a.mail.rank, row, turn)[word] = sent;
  }
  here.block_tells();
}
}  // namespace honeypot::nano
