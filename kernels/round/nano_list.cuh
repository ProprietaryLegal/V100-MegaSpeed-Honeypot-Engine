// SPDX-License-Identifier: Apache-2.0
// The steps of a walk through Nano's layers: one program for one to eight rows, another for nine to thirty-two. A row has the same sums in both.
//
// Two chains of blocks go through a layer beside each other. The main chain mixes, multiplies the shared part and keeps the streams. The side chain chooses the experts and multiplies them: what it
// reads is there before the layer's mixer begins, and what it makes is wanted only at the layer's end. Each has a list and a count of its own. Each processor has a block of both: a chain that
// has forty processors for itself is slower (MEASURED), for its products need all eighty.
#pragma once
#include "step.cuh"
#include "../include/attention_doors.h"
#include "../include/experts_doors.h"
#include "../include/links_doors.h"
#include "../include/multiply_doors.h"
#include "../include/state_doors.h"
#include "../links/mail.cuh"

extern "C" round_list_t round_nano_list(const round_launch_t*, int32_t, void*, int32_t);

namespace honeypot::nano {
using links::Mail;
using walk::Step;

#ifndef NANO_ROWS
#define NANO_ROWS 8
#endif
constexpr int FewRows = 8, MoreRows = 32;               // the most rows of a round for the two programs that there are
constexpr int Rows = NANO_ROWS, Eights = Rows / 8;      // for this one; and in eights, for so many has a tensor step
constexpr int Team = walk::Blocks / 2, BlockWarps = 8;  // blocks of a chain
constexpr int Meetings = 5 * walk::Apart;               // where among the counts: how many blocks have come to a meeting, of all since the walk began
static_assert(Meetings < ROUND_COUNTS);

// A block of a chain by its number in that.
class Here : public walk::Here {
 public:
  __device__ __forceinline__ Here(const walk::Walk& w, walk::Hall& hall, int from) : walk::Here(w, hall, from) {}
  static __device__ __forceinline__ bool main() { return int(blockIdx.x) < Team; }
  __device__ __forceinline__ int block() const { return int(blockIdx.x) % Team - step().first; }
  __device__ __forceinline__ void wait_until(const uint32_t (&counts)[2]) const { until(counts[0], counts[1]); }
  // All blocks of the main chain have come to this place in a step, and may read what they wrote before it.
  __device__ __forceinline__ void meet() const {
    asm volatile("fence.acq_rel.gpu;");
    __syncthreads();
    if (threadIdx.x == 0) {
      uint32_t* const count = walk.counts + Meetings;
      const uint32_t all = hall_.met + Team;
      hall_.met = all;
      atomicAdd(count, 1u);
      uint32_t now;
      do asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(now) : "l"(count) : "memory");
      while (now < all);
    }
    __syncthreads();
  }
};
constexpr int Choices = 10, D = 3072, Latents = 768, Scores = 512;
constexpr int MostKeys = 2048, Heads = 4, HeadWidth = 256;  // how many rows of a text a head looks at
constexpr int KeyTile = 64, Slices = 16;                    // the keys that a block has at a time, and the pieces that it cuts the values into
constexpr int MostShare = 7552;                             // keys that a block can search for one row: 604,160 are the longest text of a walk

// The input tags agree with crates/doors/src/walk.rs. Op never crosses that boundary.
enum class Door { Project = 1, Read, State, Wide, Choose, Experts, Latent, Square, Keys, Sparse };
enum class Op { Turns = 128, Dense, Asks, Columns, Read, Recur, Finish, Take, Choose, Experts, Combine, Norm, Keys, Score, Value, End };

struct TurnsStep {
  Mail mail;  // the one that this chain sends by
};

// FP16 matrices times the rows: one, or two behind each other with the same input. What becomes of the sums:
enum class Put : int32_t { Halves, Squares, Sigmoids, Words };
struct Dense {
  const half* input;  // [rows][width]
  int width, parts;   // the width is added up in so many parts, 8, 12 or 16, and those in their order
  int team, each;     // so many warps share a strip of eight columns, one, two or four; so many strips a block has at a time
  int columns, first;  // the first `first` columns are of the first matrix
  const half* matrix[2];
  Put put, rest;  // for the first matrix and for the second
  void* output[2];
  Mail mail;      // of Words
  int exchange;   // how often this mail was used before in the walk
  const float* raw = nullptr;  // or nothing: the mixer's values [rows][width], which the blocks norm with
  const half* norm = nullptr;  // these weights and put where `input` is
  const void* texts = nullptr;  // of Asks: where the rows are in their texts. Only for a text that has to be searched there is anything to do
};
// The same with one warp a column and thirty-two sums.
struct Columns {
  const half *input, *matrix;
  int columns;
  half* output;  // [rows][stride]
  int stride;
  const void* texts;  // or nothing: where the rows are in their texts. If one has to be searched, four columns more
};
struct Keys {
  attention_index_keys_t door;
  float* scores;  // or nothing: the room of the scores, in which a search counts first
};
struct Reading {
  const half *read, *norm;  // [3], [3072]
  half* output;
};
struct Take {
  Mail mail;
  half* wide;
  const half *write, *keep, *routed;  // [3], [3], [rows][3072]
  Reading next[2];
  int exchange, raise;  // raise: the last exchange of a walk says in the mail how many there were
  uint32_t late[2];     // how far the counts are when the words and what the experts gave may be read; the streams may be read before
  int stride;           // of the sum of squares behind the first reading: the tree that links_nano_wide has for this width
};
struct Router {
  const float *scores, *bias;
  int* ids;
  float* gains;
};
struct Experts {
  const int* ids;
  const half* latent;
  const uint8_t *codes[2], *scales[2];
  half* mid;    // [rows][10][1024]
  float* sums;  // [rows][10][768]
};
struct Combine {
  Mail mail;
  const float *gains, *sums;
  int exchange;
};
struct Norm {
  Mail mail;
  const half* norm;
  half* output;
  int exchange, raise;
};
}  // namespace honeypot::nano
