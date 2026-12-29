// SPDX-License-Identifier: Apache-2.0
// The program of a walk through Nano's layers, for NANO_ROWS rows at most: nano_walk.cu has it for eight, nano_walk_many.cu for thirty-two. With NANO_DRAFT the one through the drafter's layer:
// nano_draft.cu and nano_draft_many.cu.
#pragma once
#define WALK_ROOM 47104  // two blocks on a processor may have 48 KB each in all
#include "fresh.cuh"
#include "nano_dense.cuh"
#if NANO_ROWS > 8
#include "nano_dense_many.cuh"
#endif
#if NANO_DRAFT
#include "nano_draft.cuh"
#endif
#include "nano_exchange.cuh"
#include "nano_experts.cuh"
#include "nano_look.cuh"
#include "nano_state.cuh"
#include "../include/round_doors.h"

namespace honeypot::nano {
namespace {
using namespace rows;

// The ten best of a row's 512 scores, among equals the one with the lower number, by counting: how many are better than this one. A warp counts among its own 64, and whoever is among the best ten
// there goes on to a second count among those eighty. The sigmoid itself goes into the gains, as subtracting the rounded bias loses bits.
__device__ __forceinline__ void choose_step(Here& here) {
  struct Room {
    float4 judged[Scores / 4];
    float scores[Scores];
    struct {
      float4 judged[BlockWarps][(Choices + 3) / 4];
      int number[BlockWarps][Choices];
    } best;
    float won[Choices];
    int number[Choices];
  };
  static_assert(sizeof(Room) <= sizeof(walk::Hall::room));
  const auto door = [&]() -> const Router& { return here.step().as<Router>(); };
  Room& room = *reinterpret_cast<Room*>(here.room());
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, r = here.block();
  float judged[2];
#pragma unroll
  for (int k = 0; k < 2; ++k) judged[k] = __ldg(door().bias + warp * 64 + lane + 32 * k);
  here.wait();
  float score[2];
#pragma unroll
  for (int k = 0; k < 2; ++k) score[k] = __ldcg(door().scores + Scores * r + warp * 64 + lane + 32 * k);
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int number = warp * 64 + lane + 32 * k;
    judged[k] = fmaxf(score[k] + judged[k], -CUDART_INF_F);  // what is no number comes last: ten different experts, whatever a row holds, or it would reach into its neighbours' rooms
    room.scores[number] = score[k];
    reinterpret_cast<float*>(room.judged)[number] = judged[k];
  }
  __syncwarp();
  int before[2] = {};
#pragma unroll
  for (int q = 0; q < 16; ++q) {
    const float4 four = room.judged[warp * 16 + q];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float other = i == 0 ? four.x : i == 1 ? four.y : i == 2 ? four.z : four.w;
      const int at = q * 4 + i;
#pragma unroll
      for (int k = 0; k < 2; ++k) before[k] += other > judged[k] || (other == judged[k] && at < lane + 32 * k);
    }
  }
#pragma unroll
  for (int k = 0; k < 2; ++k)
    if (before[k] < Choices) {
      reinterpret_cast<float*>(room.best.judged[warp])[before[k]] = judged[k];
      room.best.number[warp][before[k]] = warp * 64 + lane + 32 * k;
    }
  __syncthreads();
  if (lane < Choices) {
    const float mine = reinterpret_cast<const float*>(room.best.judged[warp])[lane];
    int place = lane;
#pragma unroll
    for (int w = 0; w < BlockWarps; ++w) {
      if (w == warp) continue;
#pragma unroll
      for (int q = 0; q < (Choices + 3) / 4; ++q) {
        const float4 four = room.best.judged[w][q];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          if (q * 4 + i >= Choices) break;
          const float other = i == 0 ? four.x : i == 1 ? four.y : i == 2 ? four.z : four.w;
          place += other > mine || (other == mine && w < warp);
        }
      }
    }
    if (place < Choices) {
      const int number = room.best.number[warp][lane];
      room.number[place] = number;
      room.won[place] = room.scores[number];
    }
  }
  __syncthreads();
  if (t < Choices) {
    float total = 0;
#pragma unroll
    for (int j = 0; j < Choices; ++j) total += room.won[j];
    door().ids[Choices * r + t] = room.number[t];
    door().gains[Choices * r + t] = 3.16f * room.won[t] / total;
  }
  here.block_tells();
}

__device__ __forceinline__ void run(Here& here, Op op) {
  const Step& s = here.step();
  if (op == Op::Dense || op == Op::Asks) {
    if (Drafts && op == Op::Asks) here.wait_until(s.wants);  // for where the rows are: the level before has written that
    if (op == Op::Asks && !here.texts(s.as<Dense>().texts).any) here.wait();
#if NANO_ROWS == 8
    else dense_step(here);
#else
    else dense_many_step(here);
#endif
    here.block_tells();
    return;
  }
  if (op == Op::Experts) return experts_step(here);
  if (op == Op::Norm) return Drafts || s.as<Norm>().mail.cards == 4 ? norm_step<4>(here) : norm_step<2>(here);
  if (op == Op::Combine) return combine_step(here);
  if (op == Op::Turns) return turns_step(here);
  if (op == Op::Choose) return choose_step(here);
  if (op == Op::Columns) return columns_step(here);
  if (op == Op::Inquire) return inquire_step(here);
  if (op == Op::Keys) return keys_step(here);
  if (op == Op::Look) return look_step(here);
  if (op == Op::Gather) return gather_step(here);
#if NANO_DRAFT
  if (op == Op::Prior) return prior_step(here);
  if (op == Op::Start) return start_step(here);
  if (op == Op::Words) return words_step(here);
  if (op == Op::Join) return join_step<4>(here);
  if (op == Op::Settle) return settle_step<4>(here);
  if (op == Op::Again) return again_step(here);
  if (op == Op::TakeOne) return take_one_step<4>(here);
  if (op == Op::Guess) return guess_step(here);
  if (op == Op::Best) return best_step(here);
#else
  if (op == Op::Take) return s.as<Take>().mail.cards == 4 ? take_step<4>(here) : take_step<2>(here);
  if (op == Op::Recur) return recur_step(here);
  here.wait();
  const int b = here.block(), w = BlockWarps * b + threadIdx.x / 32;
  switch (op) {
    case Op::Read: state::read_row(s.as<state_read_three_t>(), b); break;
    case Op::Finish: {
      const auto& a = s.as<state_gdp_t>();
      if (w < a.heads * a.rows) state::normalize(a, w);
      break;
    }
    default: break;
  }
  here.block_tells();
#endif
}

__global__ __launch_bounds__(walk::BlockThreads, 2) void kernel(walk::Walk work) {
  __shared__ Hall hall;
  Here here(work, hall, Here::main() ? 0 : -__ldcg(&work.steps->spare));
#pragma unroll 1
  while (here.on()) {
    const Op op = static_cast<Op>(here.step().kind);
    if (op == Op::End) break;
    if (unsigned(here.block()) < unsigned(here.step().blocks)) run(here, op);
  }
  __syncthreads();
  uint32_t* through = work.counts + 2 * walk::Apart;
  if (!threadIdx.x && atomicAdd(through, 1u) == walk::Blocks - 1) {
    work.counts[0] = work.counts[walk::Apart] = work.counts[Meetings] = work.counts[Third * walk::Apart] = 0;
    *through = 0;
  }
}
const Kernels brought(kernel);
}  // namespace

int32_t walk_few(const walk::Walk& work, void* queue);
int32_t walk_many(const walk::Walk& work, void* queue);
int32_t draft_few(const walk::Walk& work, void* queue);
int32_t draft_many(const walk::Walk& work, void* queue);
}  // namespace honeypot::nano
