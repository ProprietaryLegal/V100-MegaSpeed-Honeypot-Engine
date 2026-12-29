// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "dice.cuh"
#include "select.cuh"

namespace honeypot::draw {

__device__ inline Winner better(Winner a, Winner b) {
  return b.value > a.value || (b.value == a.value && b.id < a.id) ? b : a;
}

__device__ inline Winner race(Dice dice, Key key, double weight) {
  int id = word(key);
  return {weight + noise(dice, id), id};
}

// The best of the block. Only thread zero has it.
__device__ inline Winner finish(Scratch& s, Winner mine) {
  int t = threadIdx.x;
  for (int d = 16; d; d /= 2) {
    Winner other{__shfl_xor_sync(~0u, mine.value, d), __shfl_xor_sync(~0u, mine.id, d)};
    mine = better(mine, other);
  }
  if (t % 32 == 0) s.winners[t / 32] = mine;
  __syncthreads();
  if (t == 0) {
    for (int i = 1; i < Threads / 32; ++i) mine = better(mine, s.winners[i]);
  }
  return mine;
}

struct Weights {
  double high, temperature, minimum;

  __device__ Weights(Key best, Dice d)
      : high(score(best)), temperature(d.greedy() ? 1. : double(d.temperature)),
        minimum(d.minimum == 0 ? -INFINITY : log(double(d.minimum))) {}

  __device__ double operator()(Key key) const { return (double(score(key)) - high) / temperature; }
};

__device__ inline Key units(double log_weight) { return __double2ull_rn(exp(log_weight) * 0x1p44); }

// The compact row fits in two warps. Count only strictly greater scores
// toward the preceding mass so the nucleus never splits a group of ties.
__device__ inline int choose(Scratch& s, Tiles row, Dice dice) {
  if (!dice.valid() || (!dice.greedy() && (!dice.k || dice.k > Keep))) return -1;
  Range k = select(s, row, dice.greedy() ? 1 : dice.k);
  if (!k.best || k.best == Fault) return -1;
  if (dice.greedy()) return word(k.best);
  collect(s, row, k.least);
  if (s.filled > Keep || !s.filled) return -1;
  Weights weight(k.best, dice);
  unsigned t = threadIdx.x;
  Key key = t < s.filled ? s.kept[t] : 0;
  double w = key ? weight(key) : -INFINITY;
  bool keep = key && w >= weight.minimum;
  if (dice.p < 1) {
    if (t < Keep) s.mass[t] = keep ? units(w) : 0;
    __syncthreads();
    if (keep) {
      Key total = 0, before = 0;
      for (unsigned i = 0; i < s.filled; ++i) {
        Key add = s.mass[i];
        total += add;
        if (rank(s.kept[i]) > rank(key)) before += add;
      }
      keep = before < __double2ull_ru(double(total) * dice.p);
    }
  }
  return finish(s, keep ? race(dice, key, w) : Winner{-INFINITY, -1}).id;
}

// For a wide row find the nucleus by its two score bytes. The same fixed
// units as in choose make each histogram independent of atomic arrival order.
__device__ inline Range filter(Scratch& s, Scores row, Dice dice) {
  Range k = select(s, row, dice.greedy() ? 1 : dice.k);
  if (!k.best || k.best == Fault || dice.greedy() || dice.p == 1) return k;
  Weights weight(k.best, dice);
  Key need = 0;
  unsigned pivot = 0;
  const int t = threadIdx.x;
  for (int shift = 8; shift >= 0; shift -= 8) {
    s.mass[t] = 0;
    __syncthreads();
    for (int i = t; i < row.size; i += Threads) {
      Key key = row(i);
      if (key < k.least || (rank(key) >> (shift + 8)) != (pivot >> (shift + 8))) continue;
      double w = weight(key);
      if (w >= weight.minimum) atomicAdd(s.mass + ((rank(key) >> shift) & 255), units(w));
    }
    __syncthreads();
    Crossing found = locate(s, s.mass[255 - t], need, shift ? dice.p : 1.f);
    if (!found.remaining) return {Fault, Fault};
    pivot |= found.bin << shift;
    need = found.remaining;
  }
  return {k.best, max(k.least, Key(pivot) << 32)};
}

}  // namespace honeypot::draw
