// SPDX-License-Identifier: Apache-2.0
// Four quarters of the drafter's head. A block owns every eightieth
// word, two groups of 388. Only its best two by four-bit score travel.
// Of these 640 offers the best sixteen get the full product and the
// two rows of the selector. Three pages for the reason in qwen_letters.
#include "../common/count.cuh"
#include "../head/codes.cuh"
#include "../links/qwen_tiles.cuh"
#include "../round/half_rows.cuh"
#include "search.cuh"

namespace honeypot::drafting {
namespace pick {
using Door = draft_qwen_pick_t;
using head::Offer;
using qwen::await;
using qwen::Cards;
using qwen::Hidden;
using qwen::Most;
using qwen::self;
using qwen::shown;
using qwen::tell;
using qwen::there;
constexpr int Blocks = 80, Warps = 16, Threads = Warps * 32;
constexpr int Own = 776, Local = Blocks * Own, Live = 248077;
constexpr int Keep = 6, Final = 16, Width = 256, Pages = 3;
constexpr unsigned Invalid = 42;

// A half2 or a float that is zero travels as minus zero. No flag can
// get there before the data it stands for. Word numbers travel plus one.
using Book = uint4[Width / 8];
struct Page {
  uint2 offer[Most][Cards][Blocks][2];
  uint2 last[Most][Final];
  Book before[Most][Final], after[Most][Final];
  Book root[Most], projected[Most];
};
struct Work {
  unsigned page, through, spare[62];
  uint4 next[Most][Final];
};
static_assert(Pages * sizeof(Page) == 1087488 && sizeof(Work) == 4352);

struct Scan {
  uint4 x[2][8][4][32];
  float scores[Most][Own];
  float last[8][Most][8];
};
struct Short {
  uint4 x[Most][Hidden / 8];
  float fine[Most][2 * Keep];
  uint2 local[Most][2];
};
struct Edges {
  Book before[Final], after[Final];
  Book projected;
  float score[Final], noise[Final], edge[Final][Final];
  unsigned word[Final], order[Final];
};
union Hall {
  project::Strip<false> strip[4];
  Scan scan;
  Short list;
  Edges edges;
};
struct Room {
  Hall hall;
  int shortlisted[Most][2 * Keep];
};
struct RoomOne {
  Hall hall;
  int shortlisted[Most][2 * Keep];
  uint2 local[Cards][Most][2];
};
static_assert(sizeof(Room) <= 96 << 10 && sizeof(RoomOne) <= 96 << 10);

template <class D>
__device__ __forceinline__ void fault(const D& d) { atomicCAS(write<unsigned>(d.state), 0u, Invalid); }
template <class D>
__device__ __forceinline__ const half* mask(const D& d, int row) {
  return read<half>(d.input) + (row + 1 + row / d.steps) * Hidden;
}

template <class D>
struct ChatT {
  const char* sheet;
  int* reply;
  int anchor;
  __device__ __forceinline__ ChatT(const D& d, int chat)
      : sheet(read<char>(d.sheets) + size_t(d.which[chat]) * d.stride),
        reply(reinterpret_cast<int*>(write<char>(d.answers) + size_t(d.which[chat]) * d.answered)),
        anchor(d.guessed[chat] ? *reinterpret_cast<const int*>(sheet + d.anchor) : *reply) {}
};

template <int C>
struct MailT {
  Page* to[C];
};

template <int C, class D>
struct ProjectionT {
  const D& door;
  const MailT<C>& mail;
  int start, rows;
  const void* matrix;
  static constexpr int width = Hidden, columns = Width / C;
  __device__ __forceinline__ uint4 left(int row, int k) const {
    return *reinterpret_cast<const uint4*>(mask(door, start + row) + k);
  }
  __device__ __forceinline__ void store(int row, int col, float x, float y) const {
    const unsigned v = shown(as_bits(__floats2half2_rn(x, y)));
    int base = col;
    if constexpr (C > 1) base += 64 * door.rank;
#pragma unroll
    for (int i = 0; i < C; ++i)
      tell(reinterpret_cast<unsigned*>(mail.to[i]->projected[start + row]) + base / 2, v);
  }
};

template <int C, class D>
__device__ __forceinline__ void begin(const D& d, const MailT<C>& mail, Hall& room, int rows) {
  const int warp = self() / 32, lane = self() % 32, block = blockIdx.x;
  constexpr int ProjBlocks = Width / C / 32;  // 2 on four cards (64 cols), 8 on one card (256 cols)
  if (block == ProjBlocks && warp < d.chats) {
    const ChatT chat(d, warp);
    const bool valid = unsigned(chat.anchor) < Live;
    if (!valid) fault(d);
    const int id = valid ? chat.anchor : 0;
    bool owns = true;
    int local_id = id;
    if constexpr (C > 1) owns = id / Local == d.rank, local_id = id % Local;
    if (owns) {
      const uint4 v = shown(read<uint4>(d.before)[local_id * 32 + lane]);
#pragma unroll
      for (int i = 0; i < C; ++i) tell(mail.to[i]->root[warp] + lane, v);
    }
  }
  if (block < ProjBlocks) {
#pragma unroll 1
    for (int r = 0; r < rows; r += 8) {
      const ProjectionT<C, D> a{d, mail, r, min(8, rows - r), d.projection};
      project::multiply<false>(a, 4 * block + warp / 4, warp % 4, lane, room.strip[warp / 4]);
      __syncthreads();
    }
  }
}

// A sign word has the even places in its low half. A bit moves to
// the sign of 1.0 in one shift, for two neighbouring halves at once.
__device__ __forceinline__ unsigned signs(unsigned bits, int i) {
  return ((bits << (15 - i)) & 0x80008000u) | 0x3c003c00u;
}
__device__ __forceinline__ void times(Tile& s, uint4 x, unsigned bits, int i) {
  s.add_row_column(make_uint2(x.x, x.y), make_uint2(signs(bits, i), signs(bits, i + 1)));
  s.add_row_column(make_uint2(x.z, x.w), make_uint2(signs(bits, i + 2), signs(bits, i + 3)));
}

__device__ __forceinline__ void save(float* dst, int stride, const Tile& sum) {
  dst[0] = sum.v0, dst[1] = sum.v1, dst[4] = sum.v4, dst[5] = sum.v5;
  dst += 2 * stride;
  dst[0] = sum.v2, dst[1] = sum.v3, dst[4] = sum.v6, dst[5] = sum.v7;
}

// Two strips share each load of the masks. The 97th strip has eight
// warps, one for each 32 places of its four quarters.
template <int Eights, class D>
__device__ __forceinline__ void scan(Scan& room, const D& d, int rows, int quarter) {
  const int t = self(), warp = t >> 5, lane = t & 31;
  const Seat seat(lane);
  const auto* base = read<unsigned>(d.signs) + (size_t(quarter) * Local + blockIdx.x * Own) * 32 + seat.group * 8 + seat.line;
#pragma unroll 1
  for (int i = t; i < Eights * 8 * 128; i += Threads) {
    const int r = (i / 1024) * 8 + seat.line, place = seat.group * 32 + (i / 32) % 32;
    reinterpret_cast<uint4*>(room.x)[i] = r < rows ? reinterpret_cast<const uint4*>(mask(d, r))[place] : uint4{};
  }
  __syncthreads();
#pragma unroll 1
  for (int strip = warp; strip < 3 * Warps; strip += Warps) {
    const auto load = [&](int step) {
      const auto* at = base + 256 * strip + step * 32;
      return make_uint2(__ldcs(at), __ldcs(at + 48 * 256));
    };
    uint2 a = load(0), b = load(1);
    Tile sum[2][Eights]{};
#pragma unroll 1
    for (int step = 0; step < 8; ++step) {
      const uint2 now = a;
      a = b;
      if (step < 6) b = load(step + 2);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int e = 0; e < Eights; ++e) {
          const uint4 x = room.x[e][step][j][lane];
          times(sum[0][e], x, now.x, j * 4);
          times(sum[1][e], x, now.y, j * 4);
        }
      }
    }
#pragma unroll
    for (int side = 0; side < 2; ++side) {
#pragma unroll
      for (int e = 0; e < Eights; ++e) {
        qwen::add_groups(sum[side][e]);
        if (!seat.group) save(room.scores[8 * e + seat.row] + 8 * (strip + 48 * side) + seat.column, Own, sum[side][e]);
      }
    }
  }
  if (warp < 8) {
    const unsigned last = __ldcs(base + 96 * 256 + warp * 32);
#pragma unroll
    for (int e = 0; e < Eights; ++e) {
      Tile sum{};
#pragma unroll
      for (int j = 0; j < 4; ++j) times(sum, room.x[e][warp][j][lane], last, j * 4);
      qwen::add_groups(sum);
      if (!seat.group) save(room.last[warp][8 * e + seat.row] + seat.column, 8, sum);
    }
  }
  __syncthreads();
  if (t < rows * 8) {
    float total = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) total += room.last[i][t / 8][t % 8];
    room.scores[t / 8][Own - 8 + t % 8] = total;
  }
  __syncthreads();
}

template <class R, class D>
__device__ __forceinline__ void shortlist(R& room, const D& d, int rows, int quarter, int word_quarter) {
  const int warp = self() / 32, lane = self() % 32, block = blockIdx.x;
  constexpr int Take = (Own / 2 + 31) / 32;
  const float* const means = read<float>(d.means) + size_t(quarter) * Local;
#pragma unroll 1
  for (int group = warp; group < 2 * rows; group += Warps) {
    const int row = group / 2, first = 2 * lane + group % 2;
    float value[Take];
#pragma unroll
    for (int i = 0; i < Take; ++i) {
      const int j = first + i * 64;
      float score = head::Least;
      if (j < Own && word_quarter * Local + block + Blocks * j < Live) {
        score = room.hall.scan.scores[row][j] * means[block * Own + j];
        if (!isfinite(score)) fault(d), score = 0;
      }
      value[i] = score;
    }
#pragma unroll 1
    for (int k = 0; k < Keep; ++k) {
      Offer best{head::Least, Own};
#pragma unroll
      for (int i = 0; i < Take; ++i) {
        if (value[i] > best.score) best = {value[i], unsigned(first + 64 * i)};
      }
      best = head::best_of_warp(best);
      if (!lane) room.shortlisted[row][group % 2 * Keep + k] = best.id;
#pragma unroll
      for (int i = 0; i < Take; ++i)
        if (first + 64 * i == int(best.id)) value[i] = head::Least;
    }
  }
  __syncthreads();
}

// Low nibbles of one integer are places 0 to 3, high ones 4 to 7.
// Decode the biased code in the mantissa of a float, then remove both biases.
__device__ __forceinline__ float nibble(unsigned bits, int shift) {
  return __uint_as_float(0x4b000000u | ((bits >> shift) & 15)) - 8388616.f;
}
__device__ __forceinline__ float dot(unsigned codes, uint4 x, float sum) {
  const unsigned pairs[] = {x.x, x.y, x.z, x.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 v = as_floats(pairs[j]);
    const int shift = j / 2 * 4 + j % 2 * 16;
    sum = fmaf(nibble(codes, shift), v.x, sum);
    sum = fmaf(nibble(codes, shift + 8), v.y, sum);
  }
  return sum;
}

template <int C, class R, class D>
__device__ __forceinline__ void offer(R& room, const D& d, const MailT<C>& mail, int rows, int quarter, int word_quarter, uint2 (*local_out)[2]) {
  auto& list = room.hall.list;
  const int t = self(), lane = t % 32, warp = t / 32, block = blockIdx.x;
#pragma unroll 1
  for (int i = t; i < rows * 256; i += Threads)
    list.x[i / 256][i % 256] = reinterpret_cast<const uint4*>(mask(d, i / 256))[i % 256];
  __syncthreads();
  const uint4* const base_codes = read<uint4>(d.codes) + size_t(quarter) * Local * 64;
  const float* const base_scales = read<float>(d.scales) + size_t(quarter) * Local;
#pragma unroll 1
  for (int at = warp; at < rows * 2 * Keep; at += Warps) {
    const int row = at / (2 * Keep), j = at % (2 * Keep), place = block * Own + room.shortlisted[row][j];
    const uint4* codes = base_codes + place * 64 + lane;
    const uint4 a = __ldcs(codes), b = __ldcs(codes + 32);
    const float scale = base_scales[place];
    const unsigned bits[] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    float sums[4]{};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int word = lane * 4 + (i & 3) + i / 4 * 128;
      sums[i % 4] = dot(bits[i], list.x[row][word], sums[i % 4]);
    }
    const float q = warp_sum((sums[0] + sums[1]) + (sums[2] + sums[3])) * scale;
    if (!lane) {
      if (!isfinite(q)) fault(d);
      list.fine[row][j] = isfinite(q) ? q : 0;
    }
  }
  __syncthreads();
  if (warp >= rows) return;
  const bool live = lane < 2 * Keep;
  Offer own{head::Least, Live};
  if (live) own = {list.fine[warp][lane], unsigned(word_quarter * Local + block + Blocks * room.shortlisted[warp][lane])};
#pragma unroll 1
  for (int j = 0; j < 2; ++j) {
    const Offer best = head::best_of_warp(own);
    if (!lane) {
      const uint2 letter = make_uint2(shown(best.score), best.id + 1);
      local_out[warp][j] = letter;
#pragma unroll
      for (int i = 0; i < C; ++i) tell(mail.to[i]->offer[warp][word_quarter][block] + j, letter);
    }
    if (best.id == own.id) own.score = head::Least;
  }
}

// As in half_rows the sum is sixteen pieces, each 128 places long,
// added left to right, rounded once to a half. One warp for one word:
// each tensor group has four pieces on its diagonal.
__device__ __forceinline__ float full(const half* x, const half* w) {
  const int lane = self() % 32, from = (lane % 16) * 16;
  Tile tile{};
#pragma unroll 1
  for (int i = 0; i < 16; ++i)
    qwen::eight(tile, reinterpret_cast<const uint4*>(x)[from + i], reinterpret_cast<const uint4*>(w)[from + i]);
  const float own = lane & 2 ? (lane & 1 ? tile.v3 : tile.v2) : (lane & 1 ? tile.v1 : tile.v0);
  float sum = 0;
#pragma unroll 1
  for (int i = 0; i < 16; ++i) sum += __shfl_sync(~0u, own, i);
  return float(__float2half_rn(sum));
}

__device__ __forceinline__ bool ahead(uint2 v, uint2 own) {
  const float a = __uint_as_float(v.x), b = __uint_as_float(own.x);
  return a > b || (a == b && v.y < own.y);
}

// One warp ranks both offers for one mask. A received score cannot
// stand for a different word, even if all 640 scores tie.
template <int C, class D>
__device__ __forceinline__ void rank_pair(const D& d, const MailT<C>& mail, const Page& mine, uint2 a, uint2 b, int row, int base_word) {
  const int lane = self() % 32;
  int first = 0, second = 0;
#pragma unroll 1
  for (int i = 0; i < Cards * Blocks; i += 32) {
    const int at = i + lane;
    uint4 got{};
    await([&] {
      if (!there(got)) got = qwen::look4(mine.offer[row][at / Blocks][at % Blocks]);
      return there(got);
    }, d.state);
    const uint2 one = make_uint2(got.x, got.y), two = make_uint2(got.z, got.w);
    first += ahead(one, a) + ahead(two, a);
    second += ahead(one, b) + ahead(two, b);
  }
  first = int(warp_sum(float(first)));
  second = int(warp_sum(float(second)));
#pragma unroll 1
  for (int j = 0; j < 2; ++j) {
    const int place = j ? second : first;
    if (place >= Final) continue;
    const unsigned id = j ? b.y : a.y;
    const int local = int(id) - 1 - base_word;
    const uint4 prior = shown(read<uint4>(d.before)[local * 32 + lane]);
    const uint4 next = shown(read<uint4>(d.after)[local * 32 + lane]);
#pragma unroll
    for (int i = 0; i < C; ++i) {
      tell(mail.to[i]->before[row][place] + lane, prior);
      tell(mail.to[i]->after[row][place] + lane, next);
    }
    const float score = full(mask(d, row), read<half>(d.matrix) + size_t(local) * Hidden);
    if (!lane) {
      if (!isfinite(score)) fault(d);
#pragma unroll
      for (int i = 0; i < C; ++i) tell(mail.to[i]->last[row] + place, make_uint2(shown(score), id));
    }
  }
}

// One warp for each possible predecessor. Keep the projection product
// in float, as in links_propose. Rounding that product to a half can
// change the next word even when the sixteen scores are identical.
template <class D>
__device__ __forceinline__ void edges(const D& d, const Page& mine, Edges& e, Work& work) {
  const int row = blockIdx.x, chat = row / d.steps, depth = row % d.steps;
  const int t = self(), warp = t / 32, lane = t % 32;
  const ChatT c(d, chat);
  draw::Dice dice = draw::read(read<char>(d.letters) + size_t(d.which[chat]) * d.pitch + d.dice, 0);
  const int extra = d.guessed[chat] ? *reinterpret_cast<const int*>(c.sheet + d.extra) : 0;
  const uint4* prior = depth ? mine.before[row - 1][warp] : mine.root[chat];
  uint4 a{}, b{}, x{};
  uint2 last{};
  await([&] {
    if (!there(a)) a = qwen::look4(prior + lane);
    if (!there(b)) b = qwen::look4(mine.after[row][warp] + lane);
    if (!warp && !there(x)) x = qwen::look4(mine.projected[row] + lane);
    if (!lane && !there(last)) last = qwen::look2(mine.last[row] + warp);
    return there(a) && there(b) && (warp || there(x)) && (lane || there(last));
  }, d.state);
  e.before[warp][lane] = a;
  e.after[warp][lane] = b;
  // The columns of the projection are used in the same order as in
  // the original transitions, one column per lane every 32 places.
  if (!warp) e.projected[lane] = x;
  if (!lane) {
    const unsigned word = last.y - 1 < Live ? last.y - 1 : 0;
    const uint64_t place = (uint64_t(dice.place.y) << 32 | dice.place.x) + uint64_t(extra) + depth + 1;
    dice.place = {unsigned(place), unsigned(place >> 32)};
    e.word[warp] = word;
    e.score[warp] = isfinite(__uint_as_float(last.x)) ? __uint_as_float(last.x) : 0.f;
    e.noise[warp] = dice.greedy() ? 0 : d.luck * dice.temperature * float(draw::noise(dice, word));
    if (!dice.valid() || last.y - 1 >= Live || extra < 0 || extra > 7 || !isfinite(__uint_as_float(last.x))) fault(d);
    if (!isfinite(e.noise[warp])) fault(d), e.noise[warp] = 0;
  }
  __syncthreads();
  float left[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int col = i * 32 + lane;
    left[i] = number(e.before[warp], col) * number(e.projected, col);
  }
#pragma unroll 1
  for (int j = 0; j < Final; ++j) {
    float sum = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) sum = fmaf(left[i], number(e.after[j], i * 32 + lane), sum);
    const float score = warp_sum(sum) + e.score[j];
    if (!lane) {
      if (!isfinite(score)) fault(d);
      e.edge[warp][j] = isfinite(score) ? score : 0;
    }
  }
  // Sum the shares in descending full-score order. The two factors
  // travel separately so the chain rounds probability / total first.
  if (t < Final) {
    const float value = e.score[lane];
    int order = 0;
#pragma unroll 1
    for (int j = 0; j < Final; ++j) {
      const bool lower = e.word[j] < e.word[lane] || (e.word[j] == e.word[lane] && j < lane);
      order += e.score[j] > value || (e.score[j] == value && lower);
    }
    e.order[order] = lane;
  }
  __syncthreads();
  float peak = -CUDART_INF_F, low = CUDART_INF_F;
  const int j = e.order[lane % Final];
  const float score = e.edge[warp][j];
  peak = warp_max(score);
  low = -warp_max(-score);
  const float scaled = d.sharp * (score - peak);
  const float chance = fmaf(d.sharp, score - peak, e.noise[j]);
  const float best = warp_max(chance);
  unsigned win = chance == best ? e.word[j] : UINT_MAX;
#pragma unroll
  for (int shift = 8; shift; shift >>= 1) win = min(win, __shfl_xor_sync(~0u, win, shift));
  const int index = __ffs(__ballot_sync(~0u, win == e.word[j])) - 1;
  const int next = __shfl_sync(~0u, j, index);
  float sum = 0;
  const float amount = expf(scaled);
#pragma unroll 1
  for (int i = 0; i < Final; ++i) sum += __shfl_sync(~0u, amount, i);
  const float miss = fmaf(d.warm, dice.greedy() ? 0 : dice.temperature, d.miss);
  const float none = fmaf(1 - d.tail, logf(sum), fmaf(d.tail * d.sharp, low - peak, fmaf(d.deeper, float(depth), miss)));
  const float high = fmaxf(none, best);
  const float mass = expf(chance - high);
  float total = expf(none - high);
#pragma unroll 1
  for (int i = 0; i < Final; ++i) total += __shfl_sync(~0u, mass, i);
  if (!lane) {
    if (!isfinite(total) || !(total > 0)) fault(d);
    tell(&work.next[row][warp], make_uint4(win + 1, next + 1, shown(expf(best - high)), shown(total)));
  }
}

template <class D>
__device__ __forceinline__ void walk(const D& d, Work& work, int chat) {
  const int lane = self() % 32;
  const ChatT c(d, chat);
  int* const answer = c.reply + 8;
  int previous = 0;
  float chance = 1;
#pragma unroll 1
  for (int step = 0; step < d.steps; ++step) {
    uint4* const line = work.next[chat * d.steps + step];
    uint4 v{};
    await([&] {
      if (lane < Final && !there(v)) v = qwen::look4(line + lane);
      return lane >= Final || there(v);
    }, d.state);
    if (lane < Final) line[lane] = {};
    const int word = __shfl_sync(~0u, v.x, previous) - 1;
    const float top = __uint_as_float(__shfl_sync(~0u, v.z, previous));
    const float total = __uint_as_float(__shfl_sync(~0u, v.w, previous));
    previous = __shfl_sync(~0u, v.y, previous) - 1;
    chance = top * (chance / total);
    if (!lane) {
      answer[2 + step] = word;
      answer[2 + d.steps + step] = step;
      answer[2 + 2 * d.steps + step] = __float_as_int(chance);
    }
  }
  if (!lane) {
    answer[0] = d.steps;
    answer[1] = c.anchor;
    c.reply[32] = int(qwen::look(d.state));
    c.reply[33] = c.reply[34] = c.reply[35] = 0;
  }
}

template <int Eights>
__global__ __launch_bounds__(Threads, 1) void pick(Door d) {
  extern __shared__ __align__(16) char hall[];
  auto& room = *reinterpret_cast<Room*>(hall);
  Work& work = *write<Work>(d.work);
  const int block = blockIdx.x, rows = d.chats * d.steps;
  const int page = int(qwen::look(&work.page));
  const MailT<Cards> mail{{write<Page>(d.post0) + page, write<Page>(d.post1) + page, write<Page>(d.post2) + page, write<Page>(d.post3) + page}};
  Page* mine = write<Page>(d.rank < 2 ? (d.rank ? d.post1 : d.post0) : (d.rank == 2 ? d.post2 : d.post3)) + page;
  const int i = block * Threads + self();
  if (i < int(sizeof(Page) / 16)) reinterpret_cast<uint4*>(mine - page + (page + 2) % Pages)[i] = {};
  begin<Cards>(d, mail, room.hall, rows);
  scan<Eights>(room.hall.scan, d, rows, 0);
  shortlist(room, d, rows, 0, d.rank);
  offer<Cards>(room, d, mail, rows, 0, d.rank, room.hall.list.local);
  __syncthreads();
  if (const int row = self() / 32; row < rows) rank_pair<Cards>(d, mail, *mine, room.hall.list.local[row][0], room.hall.list.local[row][1], row, d.rank * Local);
  __syncthreads();
  if (block < rows) edges(d, *mine, room.hall.edges, work);
  if (block < d.chats && self() < 32) walk(d, work, block);
  __syncthreads();
  if (!self() && count_up(&work.through) == Blocks - 1) work.through = 0, work.page = (page + 1) % Pages;
}

template <int Eights>
__global__ __launch_bounds__(Threads, 1) void pick_one(draft_qwen_pick_one_t d) {
  extern __shared__ __align__(16) char hall[];
  auto& room = *reinterpret_cast<RoomOne*>(hall);
  Work& work = *write<Work>(d.work);
  const int block = blockIdx.x, rows = d.chats * d.steps;
  const int page = int(qwen::look(&work.page));
  Page* mine = write<Page>(d.post) + page;
  const MailT<1> mail{{mine}};
  const int i = block * Threads + self();
  if (i < int(sizeof(Page) / 16)) reinterpret_cast<uint4*>(mine - page + (page + 2) % Pages)[i] = {};
  begin<1>(d, mail, room.hall, rows);
#pragma unroll 1
  for (int q = 0; q < Cards; ++q) {
    scan<Eights>(room.hall.scan, d, rows, q);
    shortlist(room, d, rows, q, q);
    offer<1>(room, d, mail, rows, q, q, room.local[q]);
    __syncthreads();
  }
  if (const int row = self() / 32; row < rows) {
#pragma unroll 1
    for (int q = 0; q < Cards; ++q) rank_pair<1>(d, mail, *mine, room.local[q][row][0], room.local[q][row][1], row, 0);
  }
  __syncthreads();
  if (block < rows) edges(d, *mine, room.hall.edges, work);
  if (block < d.chats && self() < 32) walk(d, work, block);
  __syncthreads();
  if (!self() && count_up(&work.through) == Blocks - 1) work.through = 0, work.page = (page + 1) % Pages;
}

const Kernels programs(int(sizeof(Room)), pick<1>, pick<2>), programs_one(int(sizeof(RoomOne)), pick_one<1>, pick_one<2>);
}  // namespace pick
}  // namespace honeypot::drafting

int32_t draft_qwen_pick(const draft_qwen_pick_t* d, void* queue) {
  using namespace honeypot;
  using namespace honeypot::drafting::pick;
  constexpr char Name[] = "draft_qwen_pick";
  if (d->rank < 0 || d->rank >= Cards || d->steps < 1 || d->steps > 7 || d->chats < 1 || d->chats > Most / d->steps ||
      d->slots < d->chats || d->slots > 64) return refuse(Name, "expected up to sixteen masks on four cards");
  if ((d->stride | d->anchor | d->extra | d->pitch | d->dice | d->answered) % 4 || d->stride < 4 || d->pitch < 32 ||
      d->anchor < 0 || d->anchor > d->stride - 4 || d->extra < 0 || d->extra > d->stride - 4 ||
      d->dice < 0 || d->dice > d->pitch - 32 || d->answered < 144)
    return refuse(Name, "a field lies outside its slot or off a word boundary");
  if (!(d->sharp > 0 && d->sharp <= 100 && d->luck >= 0 && d->luck <= 100 && d->tail >= 0 && d->tail <= 100 &&
        fabsf(d->miss) <= 100 && fabsf(d->warm) <= 100 && fabsf(d->deeper) <= 100))
    return refuse(Name, "invalid odds");
  for (int i = 0; i < d->chats; ++i) {
    if (unsigned(d->which[i]) >= unsigned(d->slots) || unsigned(d->guessed[i]) > 1) return refuse(Name, "invalid writer");
    for (int j = 0; j < i; ++j)
      if (d->which[i] == d->which[j]) return refuse(Name, "a writer appears twice");
  }
  const void* posts[] = {d->post0, d->post1, d->post2, d->post3};
  for (int i = 0; i < Cards; ++i)
    for (int j = 0; j < i; ++j)
      if (posts[i] == posts[j]) return refuse(Name, "two cards share a post");
  return launch_together(Name, d->chats * d->steps <= 8 ? pick<1> : pick<2>, Blocks, Threads, *d, queue);
}

int32_t draft_qwen_pick_one(const draft_qwen_pick_one_t* d, void* queue) {
  using namespace honeypot;
  using namespace honeypot::drafting::pick;
  constexpr char Name[] = "draft_qwen_pick_one";
  if (d->steps < 1 || d->steps > 7 || d->chats < 1 || d->chats > Most / d->steps ||
      d->slots < d->chats || d->slots > 64) return refuse(Name, "expected up to sixteen masks on one card");
  if ((d->stride | d->anchor | d->extra | d->pitch | d->dice | d->answered) % 4 || d->stride < 4 || d->pitch < 32 ||
      d->anchor < 0 || d->anchor > d->stride - 4 || d->extra < 0 || d->extra > d->stride - 4 ||
      d->dice < 0 || d->dice > d->pitch - 32 || d->answered < 144)
    return refuse(Name, "a field lies outside its slot or off a word boundary");
  if (!(d->sharp > 0 && d->sharp <= 100 && d->luck >= 0 && d->luck <= 100 && d->tail >= 0 && d->tail <= 100 &&
        fabsf(d->miss) <= 100 && fabsf(d->warm) <= 100 && fabsf(d->deeper) <= 100))
    return refuse(Name, "invalid odds");
  for (int i = 0; i < d->chats; ++i) {
    if (unsigned(d->which[i]) >= unsigned(d->slots) || unsigned(d->guessed[i]) > 1) return refuse(Name, "invalid writer");
    for (int j = 0; j < i; ++j)
      if (d->which[i] == d->which[j]) return refuse(Name, "a writer appears twice");
  }
  if (bad_ptrs(d->state, d->post, d->work, d->input, d->matrix, d->signs, d->means, d->codes, d->scales, d->projection, d->before, d->after, d->sheets, d->letters, d->answers))
    return refuse(Name, "null or misaligned pointer");
  return launch_together(Name, d->chats * d->steps <= 8 ? pick_one<1> : pick_one<2>, Blocks, Threads, *d, queue);
}
