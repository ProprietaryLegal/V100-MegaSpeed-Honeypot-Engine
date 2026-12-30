// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../common/door.hpp"
#include "../common/patience.cuh"
#include "../common/warp.cuh"
#include "../include/links_doors.h"

namespace honeypot::links {

enum class Job { Sum, Best, Tiles, Scores, Table, Rank, Stage, Turn };

struct Shape {
  Job job;
  int rows, width, columns, detail;
};

using Epoch = unsigned long long;

// The runner copies the first 16 bytes. Only this rank updates those.
// Each other rank owns one stamp and one description in each bank.
struct Box {
  unsigned fault, reserved;
  Epoch generation;
  Epoch stamp[2][4];
  uint4 shape[2][4];
  unsigned passed;  // this rank's blocks that are through the present meeting
};
static_assert(sizeof(Box) <= 256 && offsetof(Box, generation) == 8);

struct Group {
  int rank, cards, stride;
  Box *zero, *one, *two, *three;

  __device__ __forceinline__ Box* at(int r) const {
    return r < 2 ? (r == 0 ? zero : one) : (r == 2 ? two : three);
  }

  __device__ __forceinline__ Box* here() const { return at(rank); }

  __device__ __forceinline__ int peer(int index) const { return index + (index >= rank); }

  __device__ __forceinline__ uint4* slot(int to, int from, Epoch g) const {
    const int index = int(g & 1) * (cards - 1) + from - (from > to);
    return reinterpret_cast<uint4*>(reinterpret_cast<char*>(at(to)) + 256 + size_t(index) * stride);
  }

  // The rank's own input stays where it was. In-place consumers own distinct eights.
  __device__ __forceinline__ const uint4* source(int from, const uint4* local) const {
    return from == rank ? local : slot(rank, from, here()->generation);
  }
};

template <class Door>
__host__ __device__ inline Group group(const Door& d) {
  return {d.rank, d.cards, d.stride, static_cast<Box*>(d.box0), static_cast<Box*>(d.box1),
          static_cast<Box*>(d.box2), static_cast<Box*>(d.box3)};
}

template <class Door>
inline const char* invalid(const Door& d, size_t bytes, int most = 4096) {
  if ((d.cards != 2 && d.cards != 4) || d.rank < 0 || d.rank >= d.cards) return "need two or four ranks and a rank in the group";
  if (d.rows < 1 || d.rows > most) return "row count outside the door";
  if (d.stride < 16 || d.stride % 16 || bytes > size_t(d.stride)) return "slot too short or misaligned";
  void* boxes[] = {d.box0, d.box1, d.box2, d.box3};
  for (int i = 0; i < 4; ++i) {
    if ((i < d.cards) != (boxes[i] != nullptr) || uintptr_t(boxes[i]) % 16) return "missing, extra or misaligned box";
    for (int j = 0; j < i && i < d.cards; ++j)
      if (boxes[i] == boxes[j]) return "two ranks share a box";
  }
  return nullptr;
}

// Give three ranks ceil(rows / 4), then the rest to the fourth.
// At nine rows the fourth rank still publishes its contributions.
__host__ __device__ constexpr int quarter(int rows) { return (rows + 3) / 4; }
__host__ __device__ constexpr int owned(int rows, int rank) {
  return rank == 3 ? rows - 3 * quarter(rows) : quarter(rows);
}

// An output projection or route join posts each quarter to its owner.
// The following sum publishes once the entire producer grid is through.
template <class Door>
inline const char* invalid_post(const Door& d) {
  if (d.cards != 4 || d.rows < 8 || d.rows > 4092) return "need four ranks and 8 to 4092 rows";
  return invalid(d, size_t(quarter(d.rows)) * 5120 * 2, 4092);
}

template <class Door>
__device__ __forceinline__ void* destination(const Door& d, int to) {
  const Group g = group(d);
  if (g.here()->fault) return nullptr;
  return to == g.rank ? d.output : g.slot(to, g.rank, g.here()->generation + 1);
}

// What a card says about a meeting. All must say the same.
inline uint4 described(const Group& g, const Shape& s) {
  // Keep the old keys through 4096 rows. The top bit, spare above
  // the eight jobs, carries bit 12 of the row count minus one.
  static_assert(unsigned(Job::Turn) < 8);
  const unsigned rows = unsigned(s.rows - 1);
  const unsigned key = (rows >> 12) << 31 | unsigned(s.job) << 28 | (rows & 4095) << 16 | unsigned(s.width);
  return make_uint4(key, s.columns, s.detail, g.stride);
}

__device__ __forceinline__ Epoch nanos() {
  Epoch n;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(n));
  return n;
}

// A program that reads what the cards sent each other begins with this: one thread of each block calls it, and the
// block goes on behind a barrier. Block 0 tells the neighbours that everything of this card is out. Every block waits
// for all of them, for no other block and at most `limit` nanoseconds. What it gives is the number of this meeting, in
// whose bank the neighbours' numbers lie; 0 if one did not come or came with something else, and then the card writes
// nothing any more. The last block through counts the meeting, since the others have read its number by then.
__device__ __forceinline__ Epoch meet(const Group& g, const uint4& wanted, int block, int blocks,
                                      Epoch limit = Patience) {
  Box* mine = g.here();
  if (mine->fault) return 0;
  const Epoch next = mine->generation + 1;
  const unsigned bank = next & 1;
  if (block == 0) {
    for (int k = 0; k < g.cards - 1; ++k) g.at(g.peer(k))->shape[bank][g.rank] = wanted;
    // One fence for all stamps. A release of its own for each costs a V100 1.8 us a neighbour.
    asm volatile("fence.acq_rel.sys;" ::: "memory");
    for (int k = 0; k < g.cards - 1; ++k)
      asm volatile("st.relaxed.sys.global.u64 [%0], %1;" :: "l"(&g.at(g.peer(k))->stamp[bank][g.rank]), "l"(next) : "memory");
  }
  const Epoch start = nanos();
  for (int k = 0; k < g.cards - 1; ++k) {
    const int from = g.peer(k);
    for (;;) {
      Epoch seen;
      asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(seen) : "l"(&mine->stamp[bank][from]) : "memory");
      if (seen == next) break;
      if (seen > next || nanos() - start >= limit) {
        mine->fault = (seen > next ? 8u : 4u) + from;
        return 0;
      }
    }
  }
  for (int k = 0; k < g.cards - 1; ++k) {
    const int from = g.peer(k);
    Epoch seen;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(seen) : "l"(&mine->stamp[bank][from]) : "memory");
    const uint4 shape = __ldcg(&mine->shape[bank][from]);
    if (seen != next || shape.x != wanted.x || shape.y != wanted.y || shape.z != wanted.z || shape.w != wanted.w) {
      mine->fault = 8u + from;
      return 0;
    }
  }
  if (blocks == 1 || atomicAdd(&mine->passed, 1u) + 1 == unsigned(blocks)) {
    mine->passed = 0;
    mine->generation = next;
  }
  return next;
}

// A meeting of its own, for programs that do not hold one themselves. No grid waits for another block of its own
// ordinary launch. The queue joins all producers before the only inter-card wait, and all consumers before reuse.
int publish(const Group& group, Shape shape, void* queue, const void* meta = nullptr);
int send(const Group& group, const void* input, int vectors, void* queue);

__device__ __forceinline__ uint4 total(Group g, const uint4* local, int index) {
  const uint4 a = g.source(0, local)[index], b = g.source(1, local)[index];
  const bool four = g.cards == 4;
  const uint4 c = four ? g.source(2, local)[index] : uint4{};
  const uint4 d = four ? g.source(3, local)[index] : uint4{};
  const auto pair = [four](unsigned x, unsigned y, unsigned z, unsigned w) {
    const float2 first = as_floats(x), second = as_floats(y);
    float lo = first.x + second.x, hi = first.y + second.y;
    if (four) {
      const float2 third = as_floats(z), fourth = as_floats(w);
      lo = (lo + third.x) + fourth.x;
      hi = (hi + third.y) + fourth.y;
    }
    return as_bits(__floats2half2_rn(lo, hi));
  };
  return make_uint4(pair(a.x, b.x, c.x, d.x), pair(a.y, b.y, c.y, d.y),
                    pair(a.z, b.z, c.z, d.z), pair(a.w, b.w, c.w, d.w));
}

} // namespace honeypot::links
