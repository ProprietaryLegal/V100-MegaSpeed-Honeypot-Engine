// SPDX-License-Identifier: Apache-2.0
// The steps of a walk through Nano's layers: one program for one to eight rows, another for nine to thirty-two. A row has the same sums in both.
//
// Two chains of blocks go through a layer beside each other. The main chain mixes, multiplies the shared part and keeps the streams. The side chain chooses the experts and multiplies them: what it
// reads is there before the layer's mixer begins, and what it makes is wanted only at the layer's end. Each has a list and a count of its own. Each processor has a block of both: a chain that
// has forty processors for itself is slower (MEASURED), for its products need all eighty.
#pragma once
#include "step.cuh"
#include "../include/attention_doors.h"
#include "../include/draft_doors.h"
#include "../include/experts_doors.h"
#include "../include/head_doors.h"
#include "../include/links_doors.h"
#include "../include/multiply_doors.h"
#include "../include/norm_doors.h"
#include "../include/state_doors.h"
#include "../links/mail.cuh"

extern "C" round_list_t round_nano_list(const round_launch_t*, int32_t, void*, int32_t);

namespace honeypot::nano {
using links::Mail;
using walk::Step;

#ifndef NANO_ROWS
#define NANO_ROWS 8
#endif
#ifndef NANO_DRAFT
#define NANO_DRAFT 0
#endif
constexpr bool Drafts = NANO_DRAFT;                     // the walk through the drafter's layer, nano_draft.cuh
constexpr int FewRows = 8, MoreRows = 32;               // the most rows of a round for the two programs that there are
constexpr int Rows = NANO_ROWS, Eights = Rows / 8;      // for this one; and in eights, for so many has a tensor step
constexpr int Team = walk::Blocks / 2, BlockWarps = 8;  // blocks of a chain
constexpr int MostKeys = 2048;                          // how many rows of a text a head looks at
constexpr int Meetings = 5 * walk::Apart;               // where among the counts: how many blocks have come to a meeting, of all since the walk began
constexpr int Third = 6;                                // the third count is so many times `Apart` behind the first: of steps that go beside others of the main chain and tell nobody else
static_assert(Meetings < ROUND_COUNTS && Third * walk::Apart < ROUND_COUNTS);

// Does a text of these rows have to be searched?
__device__ __forceinline__ bool searched(int2 where) { return where.x >= 0 && where.y >= MostKeys; }

// Rows of one chat that a search goes through together, and the blocks that do it.
struct Group {
  int row, rows, slot, most;      // the first row and how many; where their text lies, and how long it is for the last of them
  int first, blocks, size, next;  // the first block and how many; keys of a block's part; the first row of the next search, if there is one
};
// What a block of the main chain keeps from layer to layer, beside its room: where the rows are in their texts, and of the search which part it has and where that lies in the cache.
struct Kept {
  static constexpr int Pages = 356 - 2 * Rows;
  const void* where_at;
  Group of;
  int2 where[Rows];
  int pages[Pages];
  bool any, dealt;  // whether a text has to be searched; whether `of` and `pages` hold for all layers
};
struct Hall : walk::Hall {
  Kept kept;
};
static_assert(sizeof(Hall) <= 49152);  // two blocks on a processor may have 48 KB each in all

// A block of a chain by its number in that.
class Here : public walk::Here {
 public:
  __device__ __forceinline__ Here(const walk::Walk& w, Hall& hall, int from) : walk::Here(w, hall, from) {
    if (threadIdx.x == 0) hall.met = 0, hall.kept.where_at = nullptr;
  }
  __device__ __forceinline__ Kept& kept() const { return static_cast<Hall&>(hall_).kept; }
  // Where the rows are in their texts: it is the same for all layers of the model, so it is brought once. The drafter's levels each write their own in the same place.
  __device__ __forceinline__ const Kept& texts(const void* where_at) const {
    Kept& kept = this->kept();
    if (Drafts || kept.where_at != where_at) {
      const int t = thread();
      const int2 at = t < Rows && t < step().rows ? static_cast<const int2*>(where_at)[t] : int2{-1, -1};
      const bool any = __syncthreads_or(searched(at));
      if (t < Rows) kept.where[t] = at;
      if (t == 0) kept.any = any, kept.dealt = false;
      __syncthreads();
      if (t == 0) kept.where_at = where_at;
      __syncthreads();
    }
    return kept;
  }
  static __device__ __forceinline__ bool main() { return int(blockIdx.x) < Team; }
  __device__ __forceinline__ int block() const { return int(blockIdx.x) % Team - step().first; }
  __device__ __forceinline__ void wait_until(const uint32_t (&counts)[2]) const { until(counts[0], counts[1]); }
  // threadIdx.x as something new: what a step makes of that would else be made once before the first step and stay in registers through all others.
  static __device__ __forceinline__ int thread() {
    int t;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t));
    return t;
  }
  // The same for a number.
  static __device__ __forceinline__ int anew(int x) {
    int same;
    asm volatile("mov.b32 %0, %1;" : "=r"(same) : "r"(x));
    return same;
  }
  // As wait(), and until the third count is where the step wants it, if it wants that.
  __device__ __forceinline__ void wait_for_all() {
    wait();
    const int wanted = step().spare;
    if (wanted > 0 && threadIdx.x == 0) {
      uint32_t now;
      do asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(now) : "l"(walk.counts + Third * walk::Apart) : "memory");
      while (now < uint32_t(wanted));
    }
    __syncthreads();
  }
  // What this block has written may be read by a step that waits for the third count, before the step tells that all of it is done.
  __device__ __forceinline__ void tells_beside() const {
    asm volatile("fence.acq_rel.gpu;");
    __syncthreads();
    if (threadIdx.x == 0) atomicAdd(walk.counts + Third * walk::Apart, 1u);
  }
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
constexpr int Heads = 4, HeadWidth = 256;
constexpr int Leaf = 32, Leaves = MostKeys / Leaf;          // keys that are added up as one, and how many such leaves a row has
constexpr int MostLeaves = 8;                               // of a row beside each other that a block joins: one, two, four or eight
constexpr __host__ __device__ int halves_of(int leaves) { return leaves == 1 ? 2 : 1; }  // blocks that join a head's branches, each a part of the columns
constexpr int MostShare = 7552;                             // keys that a block can search for one row: 604,160 are the longest text of a walk

// The input tags agree with crates/doors/src/walk.rs. Op never crosses that boundary.
enum class Door { Project = 1, Read, State, Wide, Choose, Experts, Latent, Square, Keys, Sparse, Prior, Table, Rms, Pair, DraftKeys, Branch, DraftSparse, Guess, Tiles, Winner };
enum class Op {
  Turns = 128, Dense, Asks, Columns, Inquire, Read, Recur, Finish, Take, Choose, Experts, Combine, Norm, Keys, Look, Gather, End,
  Prior, Start, Words, Join, Settle, Again, TakeOne, Guess, Best  // of the drafter's
};

struct TurnsStep {
  Mail mail;  // the one that this chain sends by
};

// FP16 matrices times the rows: one, or two behind each other with the same input. What becomes of the sums:
enum class Put : int32_t { Halves, Squares, Sigmoids, Words, Exact };
struct Dense {
  const half* input;  // [rows][width]
  int width, parts;   // the width is added up in so many parts, 8, 12 or 16, and those in their order
  int team, each;     // so many warps share a strip of eight columns, one, two or four; so many strips a block has at a time
  int columns, first;  // the first `first` columns are of the first matrix
  const half* matrix[2];
  Put put, rest;  // for the first matrix and for the second
  void* output[2];
  Mail mail;      // of Words, and of Exact
  int exchange;   // how often this mail was used before in the walk; for Exact the first line of the mail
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
};
// What a search wants of a row besides its key: the input normed, for the product that makes the queries, and four weights.
struct Inquire {
  const half *input, *gains, *shifts, *weights;  // weights: the four columns behind those of the index keys, or nothing
  half *normalized, *raw;
  const void* texts;  // or nothing: where the rows are in their texts. Only for a text that has to be searched there is anything to do
};
struct Keys {
  attention_index_keys_t door;
  float* scores;      // or nothing: the room of the scores, in which a search counts first,
  const void* texts;  // for these rows
};
struct Look {
  attention_sparse_mqa_t door;
  int leaves;  // that a block joins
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

// The drafter's. It joins the word of a row with what the layers below it left of the row before, and goes through one layer: once for the rows of the round, only for their keys, and once for each
// word that it guesses. The rows that guess stand first everywhere, behind them those of the round.
struct Prior {
  draft_prior_t door;
  const half* norm;
  half* joined;  // [rows][word, hidden]
  int behind;    // rows that stand before these
};
// What a chat's rows had for a next word: which of them was the last to come out right is found as draft_branch does it.
struct Checked {
  const int2* ranges;  // or nothing
  const int *ask, *best, *tokens;
  const int2* where;
};
struct Start {
  Checked checked;
  const half* target;
  int2* where;
  int* places;
  const half* norm;
  half* joined;
  int pitch;
};
// The card that has a word sends it to all, normed.
struct Table {
  const half *shard, *norm;
  int entries, words, first;  // first: the line of the mail for the first row
};
struct Words {
  Mail mail;
  Table table;
  Checked checked;  // with ranges the word behind the last right one of a chat, without them the tokens
};
struct Join {
  Mail mail;
  half* joined;  // or nothing: only the word is wanted
  int* best;     // or nothing: the words are known
  int first;
};
// The quarters of the join from all cards, and what the layer reads of it.
struct Settle {
  Mail mail;
  half* wide;
  struct {
    const half* norm;
    half* output;
  } next[2];
  int first, asking;   // only so many rows have the second reading
  uint32_t late;
};
struct Again {
  int2* where;
  int* places;
  const half *hidden, *norm;
  half* joined;
  int pitch;
};
struct TakeOne {
  Mail mail;
  half* wide;
  const half *routed, *norm;
  half* output;
  int exchange, raise;
  uint32_t late[2];
  int stride;
};
struct Guess {
  head_guess_t door;  // offers: [rows][Parts] here
};
struct Best {
  Mail mail;
  Table table;  // of the next level, or no shard
  const uint64_t* offers;
  const int2* where;
};
constexpr int Parts = 160;                              // of the vocabulary's quarter on a card: each has an offer for every row
constexpr int WordLines = MoreRows, MostGuess = 2 * MoreRows;  // lines of the wide mail behind those of the sums: two for each word,
constexpr int PartLines = WordLines + 2 * MostGuess, Lines = PartLines + MostGuess;  // and one for its part of the join
}  // namespace honeypot::nano
