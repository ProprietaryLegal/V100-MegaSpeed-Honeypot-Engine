// SPDX-License-Identifier: Apache-2.0
// From the scores of the sixteen candidates behind each mask to a chain or a tree of guesses. Behind draft_propose and links_propose.
//
// The target draws the word with the largest sum of its score over the temperature and a noise that hangs on seed, place and word alone (kernels/draw/dice.cuh). So the
// noise of every candidate is known here, before the target has scored it: a word with much of it is likelier than its score says, and one with little less so. Which
// words are drawn never hangs on the guesses. The idea is that of M. Daliri, C. Musco, A. T. Suresh, "Coupling without Communication and Drafter-Invariant
// Speculative Decoding" (arXiv 2408.07978), for one chain; trees by such scores: "Gumbo" (NeurIPS 2026).
#pragma once
#include <math_constants.h>
#include "../draw/dice.cuh"
#include "shared.cuh"

namespace honeypot::drafting {

constexpr int Candidates = 16, MostSteps = 15;

// What a candidate gains or loses by the noise of its place, in the logs of the chances. Nothing for a chat that takes the best word.
template <class D>
__device__ __forceinline__ float fortune(const D& d, draw::Dice dice, int chat, int step, int candidate) {
  if (dice.greedy()) return 0;
  // The first draw of this round was for the place behind the root's own. Every accepted word moves on by one, and the anchor is a draw of this round.
  const uint64_t behind = uint64_t(step) + 1 + (d.extra ? index_of(d.extra, chat) : 0);
  const uint64_t place = ((uint64_t(dice.place.y) << 32) | dice.place.x) + behind;
  dice.place = {unsigned(place), unsigned(place >> 32)};
  return d.luck * dice.temperature * float(draw::noise(dice, index_of(d.ids, (chat * d.steps + step) * Candidates + candidate)));
}

// The surest guess comes first and none before its parent: so many from the front are the best choice of so many. Each brings its chance to be taken along. How many
// a round checks is the desk's choice, which knows the other chats and what a round costs.
// The search works on complete prefixes. A child cannot enter the frontier before its parent is in the answer.
template <class D>
__global__ void propose(D d) {
  __shared__ float frontier[MostSteps][Candidates], noise[MostSteps][Candidates];
  __shared__ int depths[MostSteps];
  const int chat = blockIdx.x, first = chat * d.steps, t = threadIdx.x;
  const draw::Dice dice = draw::read(d.dice, index_of(d.requests, 5 * chat + 2));
  if (t < d.steps * Candidates) noise[t / Candidates][t % Candidates] = fortune(d, dice, chat, t / Candidates, t % Candidates);
  __syncthreads();
  if (t) return;
  int* result = write<int>(d.answer) + chat * (2 + 3 * d.steps);
  int* words = result + 2;
  int* parents = words + d.steps;
  float* chances = reinterpret_cast<float*>(parents + d.steps);
  result[0] = -1;
  result[1] = index_of(d.anchor, chat);
  const float miss = fmaf(d.warm, dice.greedy() ? 0 : dice.temperature, d.miss);
  int depth = 0, previous = 0;
  float probability = 1;
  for (int row = 0; row < d.steps; ++row) {
    depths[row] = depth;
    const float* scores = read<float>(d.edges) + ((first + depth) * Candidates + previous) * Candidates;
    float peak = scores[0], last = scores[0];
    for (int j = 0; j < Candidates; ++j) {
      if (!isfinite(scores[j])) return;
      peak = fmaxf(peak, scores[j]);
      last = fminf(last, scores[j]);
    }
    float sum = 0;
    for (int j = 0; j < Candidates; ++j) sum += expf(d.sharp * (scores[j] - peak));
    // Which products are fused is said here and not left to the compiler, so that one card and several say the same to the last bit.
    const float none = fmaf(1 - d.tail, logf(sum), fmaf(d.tail * d.sharp, last - peak, fmaf(d.deeper, float(depth), miss)));
    float highest = none;
    for (int j = 0; j < Candidates; ++j) {
      frontier[row][j] = fmaf(d.sharp, scores[j] - peak, noise[depth][j]);
      highest = fmaxf(highest, frontier[row][j]);
    }
    float total = expf(none - highest);
    for (int j = 0; j < Candidates; ++j) total += frontier[row][j] = expf(frontier[row][j] - highest);
    for (int j = 0; j < Candidates; ++j) frontier[row][j] *= probability / total;
    float top = -1;
    int parent = row;
    for (int p = d.tree ? 0 : row; p <= row; ++p) {
      for (int j = 0; j < Candidates; ++j) {
        if (frontier[p][j] > top) {
          parent = p;
          previous = j;
          top = frontier[p][j];
        }
      }
    }
    frontier[parent][previous] = -1;
    depth = depths[parent] + 1;
    probability = top;
    words[row] = index_of(d.ids, (first + depth - 1) * Candidates + previous);
    parents[row] = parent;
    chances[row] = probability;
  }
  result[0] = d.steps;
}

template <class D>
bool proposal_ok(const D& d) {
  return chats_ok(d.chats) && d.steps > 0 && d.steps <= MostSteps && (d.tree == 0 || d.tree == 1) && d.sharp > 0 && d.luck >= 0 && d.tail >= 0 &&
         fabsf(d.miss) <= 100 && fabsf(d.warm) <= 100 && fabsf(d.deeper) <= 100 && d.picks >= d.chats && d.requests && d.dice;
}
}  // namespace honeypot::drafting
