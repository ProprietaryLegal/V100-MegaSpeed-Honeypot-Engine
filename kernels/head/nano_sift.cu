// SPDX-License-Identifier: Apache-2.0
// Nano's next word of up to sixteen rows over four cards, in one launch: the one with the highest FP32 score, to the last bit what head_shortlist, links_tiles and head_winner find together,
// without a full product for every word.
//
// The order of the work is that of qwen_sift.cu. What the codes (codes.cuh) say of a word and a row is off by no more than the row's length times that of what they leave out of the word: so of each
// word it is known how high its score is at least, and how high at most.
//   look   all words of a block by their codes, with all rows
//   bar    all blocks of all cards tell each other how high the best is at least that they have
//   full   the words that could still be as high as the highest of these are multiplied in full
//   end    all tell all cards their best, and a block a row takes the best of them
//
// Sixteen rows of this width would fill a processor's shared memory. So a block has eight warps that hold the rows in their registers, each an eighth of the width, and go through the words together:
// what each has of a word's sum lies in shared memory for eight strips at a time, and there it is joined.
#include <math_constants.h>

#include "../common/count.cuh"
#include "../include/head_doors.h"
#include "../links/qwen_tiles.cuh"
#include "codes.cuh"

namespace {
using namespace honeypot;
using head::best_of_warp;
using head::better;
using head::Full;
using head::Least;
using head::Nobody;
using head::Offer;
using head::Strips;
using qwen::Cards;
using qwen::Most;
using Six = head::Codes<6>;

constexpr int Blocks = 80, Warps = 8, Threads = 32 * Warps, Rows = 8, Steps = Full / 128, Held = Steps / Warps;
constexpr int MostStrips = Strips / Blocks + 1, Own = MostStrips * 8;  // of a block, which has this many or one less
constexpr int Together = 8, Ahead = 2;                                 // strips that are joined at once; so many strips ahead a warp asks for codes
static_assert(Held * Warps == Steps && Together == Warps && Together % Ahead == 0);

// What the cards tell each other, in words that announce themselves (qwen_letters.cuh). Two pages in turn: a launch clears the one of the launch before.
struct Page {
  float bars[Most][Cards][Blocks];
  float scores[Most][Cards][Blocks];    // each block's best at the end
  unsigned words[Most][Cards][Blocks];  // and its word plus 1; `Nobody` if a score of the row is no number
};
struct Post {
  unsigned turn, through, spare[62];
  Page pages[2];
};
static_assert(sizeof(Post) == 123136);

template <int Eights>
struct Room {
  static constexpr int Lines = Rows * Eights;
  float tops[Lines][Own];  // how high a word's score can be
  union {
    float2 parts[Together][Warps][Eights][32];  // of a strip: a warp's part of the sums, for each thread's word that of two rows
    struct {
      Offer best[Warps][Lines];
      float bars[Lines];
      int before[Warps];
      unsigned short list[Lines * Own];  // what is to be multiplied in full: row times `Own` and place
    } after;
  };
  float each[Warps][Lines];  // a number of each warp for each row
};
static_assert(sizeof(Room<1>) <= 96 << 10 && sizeof(Room<2>) <= 96 << 10);

// The words of a card stand in the codes in an order in which words beside each other are far apart: those that are often near the best stand together at the beginning of the vocabulary, and what is
// left to do for them is spread over all blocks so.
__device__ __forceinline__ int word_at(int place) { return int(unsigned(place) * 40503u % unsigned(head::Columns)); }

// The four groups' results of a warp in one. Of what two groups have both, each goes on with one half: at the end a thread has one word and two rows, `row` and the one two below.
struct Mine {
  int row, column;
  __device__ __forceinline__ explicit Mine(int lane) : row(Seat(lane).row), column((lane & 2) + (lane >> 2 & 1) * 4 + (lane >> 3 & 1)) {}
};
__device__ __forceinline__ float2 folded(const Tile& sum, int lane) {
  const bool back = lane >> 2 & 1, second = lane >> 3 & 1;
  const auto with = [](float keep, float give, int mask) { return keep + __shfl_xor_sync(~0u, give, mask); };
  const float a0 = with(back ? sum.v4 : sum.v0, back ? sum.v0 : sum.v4, 4), a1 = with(back ? sum.v5 : sum.v1, back ? sum.v1 : sum.v5, 4);
  const float b0 = with(back ? sum.v6 : sum.v2, back ? sum.v2 : sum.v6, 4), b1 = with(back ? sum.v7 : sum.v3, back ? sum.v3 : sum.v7, 4);
  return {with(second ? a1 : a0, second ? a0 : a1, 8), with(second ? b1 : b0, second ? b0 : b1, 8)};
}

// All words of the block with all rows: leaves in `tops` how high each can be, and gives how high the best of the block is at least, for each row in `each[0]`.
template <int Eights>
__device__ __forceinline__ void look(Room<Eights>& room, const head_nano_sift_t& d, int first, int many) {
  const int t = qwen::self(), lane = t & 31, warp = t >> 5;
  const Seat seat(lane);
  const Mine mine(lane);
  const auto* const codes = static_cast<const uint8_t*>(d.codes) + (size_t(first) * Steps + warp * Held) * Six::Bytes;
  const auto* const scales = static_cast<const float2*>(d.scales) + size_t(first) * 8;
  const auto ask = [&](Six& to, int strip, int k) {
    if (strip < many) to.ask(codes + (size_t(strip) * Steps + k) * Six::Bytes, seat.group * 8 + seat.line);
  };
  Six next[Ahead][Held];
#pragma unroll
  for (int r = 0; r < Ahead; ++r)
#pragma unroll
    for (int k = 0; k < Held; ++k) ask(next[r][k], r, k);

  uint4 rows[Eights][Held][4];
#pragma unroll
  for (int e = 0; e < Eights; ++e) {
    const int row = e * Rows + seat.line, from = row < d.rows ? static_cast<const int*>(d.ask)[row] : -1;
#pragma unroll
    for (int k = 0; k < Held; ++k)
#pragma unroll
      for (int j = 0; j < 4; ++j)
        rows[e][k][j] = from >= 0 ? __ldcg(reinterpret_cast<const uint4*>(static_cast<const half*>(d.input) + size_t(from) * Full + seat.group * (Full / 4) + (warp * Held + k) * 32 + j * 8)) : uint4{};
  }
#pragma unroll
  for (int e = 0; e < Eights; ++e) {
    float square = 0.f;
#pragma unroll
    for (int k = 0; k < Held; ++k)
#pragma unroll
      for (int j = 0; j < 4; ++j)
        for (const unsigned two : {rows[e][k][j].x, rows[e][k][j].y, rows[e][k][j].z, rows[e][k][j].w}) {
          const float2 v = as_floats(two);
          square = fmaf(v.y, v.y, fmaf(v.x, v.x, square));
        }
    square += __shfl_xor_sync(~0u, square, 4);
    square += __shfl_xor_sync(~0u, square, 8);
    if (!seat.group) room.each[warp][e * Rows + seat.line] = square;
  }
  __syncthreads();
  float2 length[Eights], sure[Eights];
#pragma unroll
  for (int e = 0; e < Eights; ++e) {
    float2 square{};
#pragma unroll
    for (int i = 0; i < Warps; ++i) square.x += room.each[i][e * Rows + mine.row], square.y += room.each[i][e * Rows + mine.row + 2];
    length[e] = {sqrtf(square.x), sqrtf(square.y)}, sure[e] = {Least, Least};
  }

#pragma unroll 1
  for (int from = 0; from < many; from += Together) {
    const int strip = from + warp;  // that this warp joins
    const float2 scale = strip < many ? __ldg(scales + strip * 8 + mine.column) : float2{};
#pragma unroll 1
    for (int at = 0; at < Together; at += Ahead)
#pragma unroll
      for (int r = 0; r < Ahead; ++r) {
        Tile sum[Eights];
#pragma unroll
        for (int e = 0; e < Eights; ++e) sum[e].clear();
#pragma unroll
        for (int k = 0; k < Held; ++k) {
          const Six now = next[r][k];
          ask(next[r][k], from + at + r + Ahead, k);
          now.multiply_with(sum, [&](int e, int j) { return rows[e][k][j]; });
        }
#pragma unroll
        for (int e = 0; e < Eights; ++e) room.parts[at + r][warp][e][lane] = folded(sum[e], lane);
      }
    __syncthreads();
#pragma unroll
    for (int e = 0; e < Eights; ++e) {
      float2 sum{};
#pragma unroll
      for (int i = 0; i < Warps; ++i) {
        const float2 part = room.parts[warp][i][e][lane];
        sum.x += part.x, sum.y += part.y;
      }
      const float2 at = {sum.x * scale.x, sum.y * scale.x}, off = {length[e].x * scale.y, length[e].y * scale.y};
      if (strip < many) sure[e] = {fmaxf(sure[e].x, at.x - off.x), fmaxf(sure[e].y, at.y - off.y)};
      if (strip < MostStrips) {
        const int own = strip * 8 + mine.column;
        room.tops[e * Rows + mine.row][own] = strip < many ? at.x + off.x : -CUDART_INF_F, room.tops[e * Rows + mine.row + 2][own] = strip < many ? at.y + off.y : -CUDART_INF_F;
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int e = 0; e < Eights; ++e) {
#pragma unroll
    for (int mask = 2; mask < 16; mask *= 2) sure[e] = {fmaxf(sure[e].x, __shfl_xor_sync(~0u, sure[e].x, mask)), fmaxf(sure[e].y, __shfl_xor_sync(~0u, sure[e].y, mask))};
    if (!(lane & 14)) room.each[warp][e * Rows + mine.row] = sure[e].x, room.each[warp][e * Rows + mine.row + 2] = sure[e].y;
  }
  __syncthreads();
}

template <int Eights>
__global__ __launch_bounds__(Threads, 1) void sift(head_nano_sift_t d) {
  extern __shared__ __align__(16) char hall[];
  auto& room = *reinterpret_cast<Room<Eights>*>(hall);
  auto& after = room.after;
  constexpr int Lines = Rows * Eights, Quads = Cards * Blocks / 4, Each = (Quads + 31) / 32;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, block = blockIdx.x;
  Post* const posts[Cards] = {static_cast<Post*>(d.post0), static_cast<Post*>(d.post1), static_cast<Post*>(d.post2), static_cast<Post*>(d.post3)};
  const auto post = [&](int card) -> Post& { return *(card < 2 ? card ? posts[1] : posts[0] : card == 2 ? posts[2] : posts[3]); };
  Post& own = post(d.rank);
  const unsigned turn = own.turn;
  Page& page = own.pages[turn & 1];
#pragma unroll 1
  for (size_t i = block * Threads + t; i < sizeof(Page) / 16; i += Blocks * Threads) reinterpret_cast<uint4*>(&own.pages[~turn & 1])[i] = {};
  const int first = block * Strips / Blocks, many = (block + 1) * Strips / Blocks - first;
  look(room, d, first, many);

  if (const int row = t / Cards; row < Lines) {
    float sure = room.each[0][row];
#pragma unroll
    for (int i = 1; i < Warps; ++i) sure = fmaxf(sure, room.each[i][row]);
    if (row < d.rows) qwen::tell(&post(t % Cards).pages[turn & 1].bars[row][d.rank][block], qwen::shown(sure));
  }
  if (t < Warps * Lines) after.best[t / Lines][t % Lines] = {Least, 0};
  __syncthreads();
  qwen::first_sign(&page.bars[block % d.rows][block % Cards][(block * 7) % Blocks]);
#pragma unroll
  for (int e = 0; e < Eights; ++e) {
    const int row = e * Rows + warp;
    if (row >= d.rows) continue;
    uint4 got[Each]{};
    qwen::await([&] { return qwen::seen_all(got, [&](int i) { return lane + 32 * i < Quads ? page.bars[row][0] + (lane + 32 * i) * 4 : nullptr; }); }, d.state);
    float bar = Least;
#pragma unroll
    for (int i = 0; i < Each; ++i)
      if (lane + 32 * i < Quads)
        for (const unsigned v : {got[i].x, got[i].y, got[i].z, got[i].w}) bar = fmaxf(bar, __uint_as_float(v));
    bar = warp_max(bar);
    if (!lane) after.bars[row] = bar;
  }
  __syncthreads();

  // Who may be as high as that, one behind the other. What is no number is among them, so that the row's word is none.
  uint64_t todo = 0;
#pragma unroll 1
  for (int i = 0; i * Threads + t < d.rows * Own; ++i) {
    const int at = i * Threads + t;
    if (!(reinterpret_cast<const float*>(room.tops)[at] < after.bars[at / Own])) todo |= uint64_t(1) << i;
  }
  static_assert(Lines * Own <= 64 * Threads);
  int upto = __popcll(todo);
#pragma unroll
  for (int far = 1; far < 32; far *= 2) {
    const int more = __shfl_up_sync(~0u, upto, far);
    if (lane >= far) upto += more;
  }
  if (lane == 31) after.before[warp] = upto;
  __syncthreads();
  int at = upto - __popcll(todo), left = 0;
#pragma unroll
  for (int i = 0; i < Warps; ++i) {
    const int n = after.before[i];
    left += n, at += i < warp ? n : 0;
  }
#pragma unroll 1
  for (; todo; todo &= todo - 1) after.list[at++] = static_cast<unsigned short>((__ffsll(todo) - 1) * Threads + t);
  __syncthreads();
#pragma unroll 1
  for (int i = warp; i < left; i += Warps) {
    const int row = after.list[i] / Own, word = word_at(first * 8 + after.list[i] % Own);
    const Offer one = head::in_full<1>(static_cast<const half*>(d.input) + size_t(static_cast<const int*>(d.ask)[row]) * Full, static_cast<const half*>(d.matrix), d.rank * head::Columns, {word});
    if (!lane) after.best[warp][row] = better(after.best[warp][row], one);
  }
  __syncthreads();
  if (const int row = t / Cards; row < d.rows) {
    Offer best = after.best[0][row];
#pragma unroll
    for (int i = 1; i < Warps; ++i) best = better(best, after.best[i][row]);
    Page& to = post(t % Cards).pages[turn & 1];
    qwen::tell(&to.scores[row][d.rank][block], qwen::shown(best.score));
    qwen::tell(&to.words[row][d.rank][block], best.id == Nobody ? Nobody : best.id + 1);
  }
  __syncthreads();
  constexpr int Apart = Blocks / Most;
  if (const int row = block / Apart; !warp && block % Apart == 0 && row < d.rows) {
    uint4 got[2 * Each]{};
    qwen::await([&] {
      return qwen::seen_all(got, [&](int i) -> const void* {
        const int at = (lane + i / 2 * 32) * 4;
        return at >= Cards * Blocks ? nullptr : i % 2 ? static_cast<const void*>(page.words[row][0] + at) : page.scores[row][0] + at;
      });
    }, d.state);
    Offer best{Least, 0};
    const auto take = [&](unsigned score, unsigned word) {
      if (word) best = better(best, {__uint_as_float(score), word == Nobody ? Nobody : word - 1});
    };
#pragma unroll
    for (int i = 0; i < 2 * Each; i += 2) take(got[i].x, got[i + 1].x), take(got[i].y, got[i + 1].y), take(got[i].z, got[i + 1].z), take(got[i].w, got[i + 1].w);
    best = best_of_warp(best);
    if (!lane) static_cast<int*>(d.best)[row] = best.id == Nobody ? -1 : int(best.id);
  }
  __syncthreads();
  if (!t && count_up(&own.through) == Blocks - 1) own.through = 0, own.turn = turn + 1;
}

Kernels few(int(sizeof(Room<1>)), sift<1>), many(int(sizeof(Room<2>)), sift<2>);
}  // namespace

int32_t head_nano_sift(const head_nano_sift_t* d, void* queue) {
  const void* posts[] = {d->post0, d->post1, d->post2, d->post3};
  for (int i = 0; i < Cards; ++i)
    for (int j = 0; j < i; ++j)
      if (posts[i] == posts[j]) return refuse("head_nano_sift", "two cards share a post");
  return launch_together("head_nano_sift", d->rows > Rows ? sift<2> : sift<1>, Blocks, Threads, *d, queue);
}
