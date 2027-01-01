// SPDX-License-Identifier: Apache-2.0
// The next word of up to sixteen rows over four cards, in one launch: the one with the highest FP32 score, to the last bit what head_greedy_half and
// links_qwen_best find together, without a full product for every word.
//
// Of each word there are six bits a place (codes.cuh). What they say of a word and a row is off by no more than the row's length times that of what they leave
// out of the word. A card has a quarter of the words and a block every 80th of these: words that are often near the best stand together at the beginning of the
// vocabulary, and what is left to do for them is spread so.
//   look   all words of a block by their codes, with all rows
//   bar    for each row the word that looks best, in full. All blocks of all cards tell each other its score
//   full   the words that could still be higher than the highest of these
//   end    all tell all cards their best, and a block a row takes the best of them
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
using qwen::Cards;
using qwen::Hidden;
using qwen::Most;
using qwen::Rows;
using Six = head::Codes<6>;

constexpr int Blocks = 80, Quarters = 4, Columns = 62080, Own = Columns / Blocks, Strips = Own / 8, Steps = Hidden / 128, Warps = 16;
// A warp has six strips of eight words, step by step; of the block's last strip it has one step.
constexpr int Whole = Strips / Warps, Turns = Whole * Steps + 1;
static_assert(Columns % Blocks == 0 && Own % 8 == 0 && Strips == Whole * Warps + 1 && Steps == Warps);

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

// On one card: four quarters of 776 words per block share the same 96 KB room in turn, each with its own bar row.
struct PageOne {
  float bars[Quarters][Most][Blocks];
  float scores[Most][Blocks];
  unsigned words[Most][Blocks];
};
struct PostOne {
  unsigned turn, through, spare[62];
  PageOne pages[2];
};
static_assert(sizeof(PostOne) == 61696);

template <int Eights>
struct Room {
  static constexpr int Lines = Rows * Eights;
  struct After {
    float parts[Warps][Lines * 8 + 4];  // of the last strip; 16 bytes more, so that a lane's rows do not meet in one bank
    Offer best[Warps][Lines];
    float lengths[Lines], bars[Lines];
    int firsts[Lines], before[Warps];
  };
  union {
    uint4 rows[Eights][Steps][4][32];  // as the threads of a warp want them: [32 places of each quarter][eight of them][thread]
    After after;                       // when all words have been looked at
  };
  union {
    half looks[Lines][Own];
    unsigned short list[Lines * Own];  // what is to be multiplied in full: row times 776 and word
  };
  float misses[Own], squares[Warps][Lines];
};
static_assert(sizeof(Room<1>) <= 96 << 10 && sizeof(Room<2>) <= 96 << 10);

template <int Eights>
struct RoomOne {
  static constexpr int Lines = Rows * Eights;
  struct After {
    float parts[Warps][Lines * 8 + 4];
    int firsts[Lines], before[Warps];
  };
  union {
    uint4 rows[Eights][Steps][4][32];
    After after;
  };
  union {
    half looks[Lines][Own];
    unsigned short list[Lines * Own];
  };
  Offer best[Warps][Lines];
  float misses[Own], squares[Warps][Lines], lengths[Lines], bars[Lines];
};
static_assert(sizeof(RoomOne<1>) <= 96 << 10 && sizeof(RoomOne<2>) <= 96 << 10);

template <int Eights, class RoomT>
__device__ __forceinline__ void bring(RoomT& room, const half* input, int rows) {
  constexpr int Loads = 4;
  const int t = qwen::self();
  const Seat seat(t & 31);
#pragma unroll
  for (int e = 0; e < Eights; ++e) {
    const int row = e * Rows + seat.line, eight = t / 32 % 4;
    uint4 x[Loads]{};
    if (row < rows) {
#pragma unroll
      for (int i = 0; i < Loads; ++i) x[i] = __ldcg(reinterpret_cast<const uint4*>(input + size_t(row) * Hidden + seat.group * (Hidden / 4) + (t / 128 + 4 * i) * 32 + eight * 8));
    }
    float square = 0.f;
#pragma unroll
    for (int i = 0; i < Loads; ++i) {
      room.rows[e][t / 128 + 4 * i][eight][t & 31] = x[i];
      for (const unsigned two : {x[i].x, x[i].y, x[i].z, x[i].w}) {
        const float2 v = as_floats(two);
        square = fmaf(v.y, v.y, fmaf(v.x, v.x, square));
      }
    }
    square += __shfl_xor_sync(~0u, square, 4);
    square += __shfl_xor_sync(~0u, square, 8);
    if (!seat.group) room.squares[t >> 5][row] = square;
  }
}

// What the codes say of all words of the block with all rows. A step's codes are asked for three steps ahead.
template <int Eights, class RoomT>
__device__ __forceinline__ void scan(RoomT& room, const uint8_t* codes, const float2* scales) {
  constexpr int Lines = Rows * Eights;
  const int t = qwen::self(), lane = t & 31, warp = t >> 5;
  const Seat seat(lane);
  const auto ask = [&](Six& to, int turn) {
    const int step = turn < Turns - 1 ? (turn / Steps * Warps + warp) * Steps + turn % Steps : Whole * Warps * Steps + warp;
    if (turn < Turns) to.ask(codes + size_t(step) * Six::Bytes, seat.group * 8 + seat.line);
  };
  const auto look = [&](int row, int word, float sum, float scale) { room.looks[row][word] = __float2half_rn(sum * scale); };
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
        const float4 front = __ldg(reinterpret_cast<const float4*>(scales + word)), back = __ldg(reinterpret_cast<const float4*>(scales + word + 4));
        look(row, word, sum[e].v0, front.x), look(row, word + 1, sum[e].v1, front.z), look(row, word + 4, sum[e].v4, back.x), look(row, word + 5, sum[e].v5, back.z);
        look(row + 2, word, sum[e].v2, front.x), look(row + 2, word + 1, sum[e].v3, front.z), look(row + 2, word + 4, sum[e].v6, back.x), look(row + 2, word + 5, sum[e].v7, back.z);
        if (row == 0) room.misses[word] = front.y, room.misses[word + 1] = front.w, room.misses[word + 4] = back.y, room.misses[word + 5] = back.w;
      }
      sum[e].clear();
    }
  }
#pragma unroll
  for (int e = 0; e < Eights; ++e) qwen::add_groups(sum[e]);
  __syncthreads();
  // Nobody wants the rows any more.
  auto& after = room.after;
  if (!seat.group) {
#pragma unroll
    for (int e = 0; e < Eights; ++e) {
      float* const at = after.parts[warp] + (e * Rows + seat.row) * 8 + seat.column;
      at[0] = sum[e].v0, at[1] = sum[e].v1, at[4] = sum[e].v4, at[5] = sum[e].v5;
      at[16] = sum[e].v2, at[17] = sum[e].v3, at[20] = sum[e].v6, at[21] = sum[e].v7;
    }
  }
  __syncthreads();
  if (t < Lines * 8) {
    float all = 0.f;
#pragma unroll
    for (int i = 0; i < Warps; ++i) all += after.parts[i][t];
    const int word = Whole * Warps * 8 + t % 8;
    const float2 scale = __ldg(scales + word);
    look(t / 8, word, all, scale.x);
    if (t < 8) room.misses[word] = scale.y;
  }
  __syncthreads();
}

template <int Eights>
__global__ __launch_bounds__(512, 1) void sift(head_qwen_sift_t d) {
  extern __shared__ __align__(16) char hall[];
  auto& room = *reinterpret_cast<Room<Eights>*>(hall);
  auto& after = room.after;
  constexpr int Lines = Rows * Eights, Threads = 32 * Warps, Quads = Cards * Blocks / 4, Each = (Quads + 31) / 32;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, block = blockIdx.x, row = warp;
  Post* const posts[Cards] = {static_cast<Post*>(d.post0), static_cast<Post*>(d.post1), static_cast<Post*>(d.post2), static_cast<Post*>(d.post3)};
  const auto post = [&](int card) -> Post& { return *(card < 2 ? card ? posts[1] : posts[0] : card == 2 ? posts[2] : posts[3]); };
  Post& own = post(d.rank);
  const unsigned turn = own.turn;
  Page& page = own.pages[turn & 1];
#pragma unroll 1
  for (size_t i = block * Threads + t; i < sizeof(Page) / 16; i += Blocks * Threads) reinterpret_cast<uint4*>(&own.pages[~turn & 1])[i] = {};
  const half *const input = static_cast<const half*>(d.input), *const matrix = static_cast<const half*>(d.matrix);
  const int first = d.rank * Columns;
  const auto word_of = [&](int own) { return block + own * Blocks; };  // of the card's
  bring<Eights>(room, input, d.rows);
  __syncthreads();
  scan<Eights>(room, static_cast<const uint8_t*>(d.codes) + size_t(block) * Strips * Steps * Six::Bytes, static_cast<const float2*>(d.scales) + block * Own);
  if (t < Warps * Lines) after.best[t / Lines][t % Lines] = {Least, 0};
  __syncthreads();
  const auto in_full = [&](int row, int own) { return head::in_full<1, false, Hidden>(input + size_t(row) * Hidden, matrix, first, {word_of(own)}); };
  if (row < d.rows && row < Lines) {
    Offer best{Least, unsigned(lane)};
    float square = 0.f;
#pragma unroll
    for (int i = 0; i < Warps; ++i) square += room.squares[i][row];
#pragma unroll 1
    for (int i = lane; i < Own; i += 32)
      if (const float look = room.looks[row][i]; word_of(i) < d.columns && look > best.score) best = {look, unsigned(i)};
    const int one = int(head::best_of_warp(best).id);
    const Offer mine = in_full(row, one);
    if (!lane) after.best[warp][row] = mine, after.lengths[row] = sqrtf(square), after.firsts[row] = one;
    if (lane < Cards) qwen::tell(&post(lane).pages[turn & 1].bars[row][d.rank][block], qwen::shown(mine.score));
  }
  __syncthreads();
  qwen::first_sign(&page.bars[block % d.rows][block % Cards][(block * 7 + t) % Blocks]);
  if (row < d.rows && row < Lines) {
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
  // Whose product may be as high as that? A look has been rounded to a half.
  unsigned todo = 0;
#pragma unroll 1
  for (int i = 0; i * Threads + t < d.rows * Own; ++i) {
    const int at = i * Threads + t, row = at / Own, word = at % Own;
    const float look = room.looks[row][word], most = look + (after.lengths[row] * room.misses[word] + fabsf(look) * 0x1p-11f + 0x1p-24f);
    if (!(most < after.bars[row]) && word != after.firsts[row] && word_of(word) < d.columns) todo |= 1u << i;
  }
  int upto = __popc(todo);
#pragma unroll
  for (int far = 1; far < 32; far *= 2) {
    const int more = __shfl_up_sync(~0u, upto, far);
    if (lane >= far) upto += more;
  }
  if (lane == 31) after.before[warp] = upto;
  __syncthreads();
  int at = upto - __popc(todo), many = 0;
#pragma unroll
  for (int i = 0; i < Warps; ++i) {
    const int n = after.before[i];
    many += n, at += i < warp ? n : 0;
  }
#pragma unroll 1
  for (; todo; todo &= todo - 1) room.list[at++] = static_cast<unsigned short>((__ffs(todo) - 1) * Threads + t);
  __syncthreads();
#pragma unroll 1
  for (int i = warp; i < many; i += Warps) {
    const int row = room.list[i] / Own, word = room.list[i] % Own;
    const Offer one = in_full(row, word);
    if (!lane) after.best[warp][row] = better(after.best[warp][row], one);
  }
  __syncthreads();
  if (t < d.rows * Cards) {
    const int row = t / Cards;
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
    best = head::best_of_warp(best);
    if (!lane) static_cast<int*>(d.best)[row] = best.id == Nobody ? -1 : int(best.id);
  }
  __syncthreads();
  if (!t && count_up(&own.through) == Blocks - 1) own.through = 0, own.turn = turn + 1;
}

template <int Eights>
__global__ __launch_bounds__(512, 1) void sift_one(head_qwen_sift_one_t d) {
  extern __shared__ __align__(16) char hall[];
  auto& room = *reinterpret_cast<RoomOne<Eights>*>(hall);
  auto& after = room.after;
  constexpr int Lines = Rows * Eights, Threads = 32 * Warps, Quads = Blocks / 4;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, block = blockIdx.x, row = warp;
  PostOne& own = *static_cast<PostOne*>(d.post);
  const unsigned turn = own.turn;
  PageOne& page = own.pages[turn & 1];
#pragma unroll 1
  for (size_t i = block * Threads + t; i < sizeof(PageOne) / 16; i += Blocks * Threads) reinterpret_cast<uint4*>(&own.pages[~turn & 1])[i] = {};
  if (t < Warps * Lines) room.best[t / Lines][t % Lines] = {Least, 0};
  if (t < Lines) room.bars[t] = Least;
  const half *const input = static_cast<const half*>(d.input), *const matrix = static_cast<const half*>(d.matrix);
  const uint8_t* const codes = static_cast<const uint8_t*>(d.codes);
  const float2* const scales = static_cast<const float2*>(d.scales);
  const auto word_of = [&](int q, int i) { return block + (i * Quarters + q) * Blocks; };
  const auto in_full = [&](int row, int q, int i) { return head::in_full<1, false, Hidden>(input + size_t(row) * Hidden, matrix, 0, {word_of(q, i)}); };
#pragma unroll 1
  for (int q = 0; q < Quarters; ++q) {
    bring<Eights>(room, input, d.rows);
    __syncthreads();
    scan<Eights>(room, codes + ((size_t(block) * Quarters + q) * Strips) * Steps * Six::Bytes, scales + (size_t(block) * Quarters + q) * Own);
    if (row < d.rows && row < Lines) {
      if (!q) {
        float square = 0.f;
#pragma unroll
        for (int i = 0; i < Warps; ++i) square += room.squares[i][row];
        if (!lane) room.lengths[row] = sqrtf(square);
      }
      Offer best{Least, unsigned(Own)};
#pragma unroll 1
      for (int i = lane; i < Own; i += 32)
        if (const float look = room.looks[row][i]; word_of(q, i) < d.columns && (look > best.score || best.id == unsigned(Own))) best = {look, unsigned(i)};
      const Offer picked = head::best_of_warp(best);
      const int one = picked.id < unsigned(Own) ? int(picked.id) : -1;
      const Offer mine = one >= 0 ? in_full(row, q, one) : Offer{Least, 0};
      if (!lane) {
        if (one >= 0) room.best[warp][row] = better(room.best[warp][row], mine);
        after.firsts[row] = one;
        qwen::tell(&page.bars[q][row][block], qwen::shown(mine.score));
      }
    }
    __syncthreads();
    qwen::first_sign(&page.bars[q][block % d.rows][(block * 7 + t) % Blocks]);
    if (row < d.rows && row < Lines) {
      uint4 got{};
      qwen::await([&] {
        if (lane < Quads && !qwen::there(got)) got = qwen::look4(page.bars[q][row] + lane * 4);
        return lane >= Quads || qwen::there(got);
      }, d.state);
      float bar = room.bars[row];
      if (lane < Quads)
        for (const unsigned v : {got.x, got.y, got.z, got.w}) bar = fmaxf(bar, __uint_as_float(v));
      bar = warp_max(bar);
      if (!lane) room.bars[row] = bar;
    }
    __syncthreads();
    unsigned todo = 0;
#pragma unroll 1
    for (int i = 0; i * Threads + t < d.rows * Own; ++i) {
      const int at = i * Threads + t, r = at / Own, word = at % Own;
      const float look = room.looks[r][word], most = look + (room.lengths[r] * room.misses[word] + fabsf(look) * 0x1p-11f + 0x1p-24f);
      if (!(most < room.bars[r]) && word != after.firsts[r] && word_of(q, word) < d.columns) todo |= 1u << i;
    }
    int upto = __popc(todo);
#pragma unroll
    for (int far = 1; far < 32; far *= 2) {
      const int more = __shfl_up_sync(~0u, upto, far);
      if (lane >= far) upto += more;
    }
    if (lane == 31) after.before[warp] = upto;
    __syncthreads();
    int at = upto - __popc(todo), many = 0;
#pragma unroll
    for (int i = 0; i < Warps; ++i) {
      const int n = after.before[i];
      many += n, at += i < warp ? n : 0;
    }
#pragma unroll 1
    for (; todo; todo &= todo - 1) room.list[at++] = static_cast<unsigned short>((__ffs(todo) - 1) * Threads + t);
    __syncthreads();
#pragma unroll 1
    for (int i = warp; i < many; i += Warps) {
      const int r = room.list[i] / Own, word = room.list[i] % Own;
      const Offer one = in_full(r, q, word);
      if (!lane) room.best[warp][r] = better(room.best[warp][r], one);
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
  constexpr int Apart = Blocks / Most;
  if (const int r = block / Apart; !warp && block % Apart == 0 && r < d.rows) {
    uint4 sc{}, wd{};
    qwen::await([&] {
      if (lane < Quads && !qwen::there(sc)) sc = qwen::look4(page.scores[r] + lane * 4);
      if (lane < Quads && !qwen::there(wd)) wd = qwen::look4(page.words[r] + lane * 4);
      return lane >= Quads || (qwen::there(sc) && qwen::there(wd));
    }, d.state);
    Offer best{Least, 0};
    const auto take = [&](unsigned score, unsigned word) {
      if (word) best = better(best, {__uint_as_float(score), word == Nobody ? Nobody : word - 1});
    };
    if (lane < Quads) take(sc.x, wd.x), take(sc.y, wd.y), take(sc.z, wd.z), take(sc.w, wd.w);
    best = head::best_of_warp(best);
    if (!lane) static_cast<int*>(d.best)[r] = best.id == Nobody ? -1 : int(best.id);
  }
  __syncthreads();
  if (!t && count_up(&own.through) == Blocks - 1) own.through = 0, own.turn = turn + 1;
}

Kernels few(int(sizeof(Room<1>)), sift<1>), many(int(sizeof(Room<2>)), sift<2>),
    few_one(int(sizeof(RoomOne<1>)), sift_one<1>), many_one(int(sizeof(RoomOne<2>)), sift_one<2>);
}  // namespace

int32_t head_qwen_sift(const head_qwen_sift_t* d, void* queue) {
  const void* posts[] = {d->post0, d->post1, d->post2, d->post3};
  for (int i = 0; i < Cards; ++i)
    for (int j = 0; j < i; ++j)
      if (posts[i] == posts[j]) return refuse("head_qwen_sift", "two cards share a post");
  return launch_together("head_qwen_sift", d->rows > Rows ? sift<2> : sift<1>, Blocks, 32 * Warps, *d, queue);
}

int32_t head_qwen_sift_one(const head_qwen_sift_one_t* d, void* queue) {
  if (d->rows < 1 || d->rows > Most || d->columns < Blocks || d->columns > 248320)
    return refuse("head_qwen_sift_one", "rows or columns out of range");
  if (bad_ptr(d->best, 4) || bad_ptrs(d->state, d->post, d->input, d->codes, d->scales, d->matrix))
    return refuse("head_qwen_sift_one", "null or misaligned pointer");
  return launch_together("head_qwen_sift_one", d->rows > Rows ? sift_one<2> : sift_one<1>, Blocks, 32 * Warps, *d, queue);
}
