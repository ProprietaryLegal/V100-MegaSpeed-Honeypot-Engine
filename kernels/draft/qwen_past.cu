// SPDX-License-Identifier: Apache-2.0
// What Qwen4's drafter keeps of a round's rows, up to sixteen, on one of four cards, in one launch: for each of its five layers the key and the value of every row that this card's queries look at.
//
// A row brings what five layers of the target were given for it, 10,240 numbers. A matrix makes 2,048 of them, a norm gives these their length, and ten small matrices make the keys and values. As
// launches of their own these were eight, and each card did all of it: it read the whole first matrix, 42 MB, and made both heads of keys and values, of which its queries see one.
//
// Here a card has a quarter of the first matrix' columns and tells the others what comes out (links/qwen_letters.cuh), and makes the one head. The weights of the second step are asked for before the
// wait for what they are multiplied with. A row whose guess was wrong is kept like any other: nobody looks at a place behind the last right word, and the next round writes over it.
#include "../common/count.cuh"
#include "../include/draft_doors.h"
#include "qwen_strip.cuh"
#include "shared.cuh"

namespace honeypot::drafting {
namespace {
constexpr int Long = 5 * Hidden;          // numbers of a row
constexpr int Team = Hidden / Cards / 8;  // blocks with columns of the first matrix, eight each
constexpr int Lot = Narrow / 8;           // blocks that share a head's columns
constexpr int Pages = 3;                  // taken in turn: links/qwen_letters.cuh says why three
static_assert(Blocks == Layers * Lot && Blocks == Layers * Most);

// What the cards send each other: eight columns of all rows from every block.
struct Post {
  half told[Pages][Hidden / 8][Most][8];
  // Each page has room for sixteen rows. Within it the cards send eight rows per group of columns when eight suffice.
  template <int Eights>
  __device__ __forceinline__ Places<Eights>* page(unsigned at) {
    return reinterpret_cast<Places<Eights>*>(told[at]);
  }
};
static_assert(sizeof(Post) == 196608);
// And the blocks of a card: keys as the matrices make them. Whoever reads them makes them 0 again.
struct Work {
  unsigned turn, through;
  unsigned short spare[124];
  half keys[Layers][Most][Narrow];
};
static_assert(sizeof(Work) == 20736);

template <int Eights>
struct Hall {
  static constexpr int Lines = Rows * Eights;
  uint4 x[Hidden / 8][Lines];  // the rows behind the first matrix, times the norm's weights, and at every other eight places turned()
  Piece pieces[Warps][2 * Eights];
  float squares[Lines][32], factors[Lines];
};
static_assert(sizeof(Hall<2>) <= 96 << 10);

// A row's chat has a sheet, and the row has its place there.
struct Row {
  const char* sheet;
  int nth;
  __device__ __forceinline__ Row(const draft_qwen_past_t& d, int row) : sheet(as<char>(d.sheets) + size_t(d.which[row]) * d.stride), nth(d.nth[row]) {}
  __device__ __forceinline__ const float* turns(const draft_qwen_past_t& d) const { return as<float>(sheet + d.angles) + nth * Narrow; }
  // Its key in the ring, or its value.
  __device__ __forceinline__ half* kept(const draft_qwen_past_t& d, int layer, bool value) const {
    const int slot = (*as<int>(sheet + d.first) + nth) % Slots;
    return const_cast<half*>(as<half>(sheet + d.ring)) + (size_t(2 * layer + value) * Slots + slot) * 2 * Narrow + d.rank / 2 * Narrow;
  }
};

// Eight columns of the first matrix: a warp has 640 of a row's numbers, which it reads from the memory as it reads the weights.
template <int Eights>
__device__ __forceinline__ void features(Hall<Eights>& room, const draft_qwen_past_t& d, Places<Eights>* const (&to)[Cards]) {
  constexpr int Each = Long / Warps, Steps = Each / 32;
  const int t = self(), place = (t >> 5) * Each;
  const Seat seat(t & 31);
  const uint4* const from = Strip::at(as<half>(d.matrix), Long, blockIdx.x * 8, place);
  const uint4* rows[Eights];
#pragma unroll
  for (int e = 0; e < Eights; ++e) rows[e] = as<uint4>(as<half>(d.taps) + size_t(min(e * Rows + seat.line, d.rows - 1)) * Long + place) + seat.group;
  uint4 w[4], x[Eights][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    w[i] = __ldcs(from + 4 * i);
#pragma unroll
    for (int e = 0; e < Eights; ++e) x[e][i] = rows[e][4 * i];
  }
  Tile sum[Eights];
  clear(sum);
#pragma unroll
  for (int i = 0; i < Steps; ++i) {
#pragma unroll
    for (int e = 0; e < Eights; ++e) eight(sum[e], x[e][i % 4], w[i % 4]);
    if (i + 4 >= Steps) continue;
    w[i % 4] = __ldcs(from + 4 * (i + 4));
#pragma unroll
    for (int e = 0; e < Eights; ++e) x[e][i % 4] = rows[e][4 * (i + 4)];
  }
  put(room, sum);
  __syncthreads();
  if (const int row = t / 4; row < d.rows) {
    const float2 v = total<Warps>(room, 0, 0, row, t % 4);
    const unsigned word = shown(as_bits(__floats2half2_rn(v.x, v.y)));
#pragma unroll
    for (int card = 0; card < Cards; ++card) tell(reinterpret_cast<half2*>(to[card][d.rank * Team + blockIdx.x][row]) + t % 4, word);
  }
  __syncthreads();
}

// The rows as the four cards tell them, times the norm's weights, and by what each gets a mean square of 1. The squares are added in one order, whatever the block and the number of rows: places 64
// apart, then side by side. So a row has the same bits in every company.
template <int Eights>
__device__ __forceinline__ void gather(Hall<Eights>& room, const draft_qwen_past_t& d, const Places<Eights>* told) {
  constexpr int Lines = Rows * Eights, Apart = Threads / Lines;
  const int t = self(), lane = t & 31, warp = t >> 5, row = t % Lines;
  const int turn = blockIdx.x & (Eights == 1 ? 3 : 2);  // every block begins at another place
  float sums[Eights]{};
#pragma unroll 1
  for (int first = 0; first < Hidden / 8 / Apart; first += 4) {
    const auto place = [&](int i) { return t / Lines + (first + (i ^ turn)) * Apart; };
    uint4 got[4]{};
    await([&] { return seen_all(got, [&](int i) { return row < d.rows ? told[place(i)][row] : nullptr; }); }, d.state);
    float squares[4]{};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint4 by = as<uint4>(d.norm)[place(i)];
      const auto two = [&](unsigned v, unsigned by) {
        const float2 a = as_floats(v), w = as_floats(by);
        squares[i] = fmaf(a.x, a.x, fmaf(a.y, a.y, squares[i]));
        return as_bits(__floats2half2_rn(a.x * w.x, a.y * w.y));
      };
      room.x[place(i)][turned(row, place(i))] = make_uint4(two(got[i].x, by.x), two(got[i].y, by.y), two(got[i].z, by.z), two(got[i].w, by.w));
    }
    if constexpr (Eights == 1) sums[0] = (squares[0] + squares[1]) + (squares[2] + squares[3]);
    else sums[0] += squares[0] + squares[2], sums[1] += squares[1] + squares[3];
  }
#pragma unroll
  for (int e = 0; e < Eights; ++e) {
    const float pair = sums[e] + __shfl_xor_sync(~0u, sums[e], Lines);
    if (!(lane & Lines)) room.squares[row][Eights == 1 ? 2 * warp + lane / 16 : warp + 16 * e] = pair;
  }
  __syncthreads();
  if (warp < Lines) {
    const float all = warp_sum(room.squares[warp][lane]);
    if (!lane) room.factors[warp] = rsqrtf(all / Hidden + 1e-6f);
  }
}

template <int Eights>
__global__ __launch_bounds__(Threads, 1) void past(draft_qwen_past_t d) {
  extern __shared__ __align__(16) char hall[];
  auto& room = *reinterpret_cast<Hall<Eights>*>(hall);
  Work& work = *static_cast<Work*>(d.work);
  Post* const posts[Cards] = {static_cast<Post*>(d.post0), static_cast<Post*>(d.post1), static_cast<Post*>(d.post2), static_cast<Post*>(d.post3)};
  Post& mine = *static_cast<Post*>(d.rank < 2 ? d.rank ? d.post1 : d.post0 : d.rank == 2 ? d.post2 : d.post3);
  const int t = self(), lane = t & 31, warp = t >> 5, b = blockIdx.x;
  const unsigned turn = look(&work.turn), page = turn % Pages;
  if (const unsigned i = b * Threads + t; i < sizeof(mine.told[0]) / 16) reinterpret_cast<uint4*>(mine.told[(page + 2) % Pages])[i] = {};
  if (b < Team) {
    Places<Eights>* const to[Cards] = {posts[0]->page<Eights>(page), posts[1]->page<Eights>(page), posts[2]->page<Eights>(page), posts[3]->page<Eights>(page)};
    features(room, d, to);
  }
  const Layer& w = as<Layer>(d.layers)[b / Lot];
  const int column = d.rank / 2 * Narrow + b % Lot * 8;
  Strip keys, values;
  keys.ask(Strip::at(w.keys[column], Hidden, 0, warp * Part));
  values.ask(Strip::at(w.values[column], Hidden, 0, warp * Part));

  const auto* told = mine.page<Eights>(page);
  const void* sign = told[(d.rank + 1) % Cards * Team + b % Team][0];
  first_sign(sign);
#ifdef QWEN_PAST_SIGNS
  // Count words from the start of the whole post so the judge checks the page too. Zero means no record.
  static_assert(Blocks <= sizeof(work.spare) / sizeof(work.spare[0]) && sizeof(Post) / sizeof(unsigned) < 65536);
  if (!t) work.spare[b] = 1 + (as<char>(sign) - as<char>(&mine)) / sizeof(unsigned);
#endif
  gather(room, d, told);
  const auto* const x = room.x + warp * (Part / 8);
  Tile sum[Eights];
  clear(sum);
  multiply(sum, x, keys, nullptr);
  put(room, sum);
  clear(sum);
  multiply(sum, x, values, nullptr);
  put(room, sum, Eights);
  __syncthreads();
  if (const int row = t / 4 % Most, value = t / (4 * Most); value < 2 && row < d.rows) {
    const float2 v = total<Warps>(room, 0, value * Eights, row, t % 4);
    const unsigned word = as_bits(__floats2half2_rn(v.x * room.factors[row], v.y * room.factors[row]));
    const int at = b % Lot * 8;
    if (value) reinterpret_cast<unsigned*>(Row(d, row).kept(d, b / Lot, true) + at)[t % 4] = word;
    else tell(reinterpret_cast<unsigned*>(work.keys[b / Lot][row] + at) + t % 4, shown(word));
  }
  // A key a block.
  if (!warp && b < Layers * d.rows) {
    const int layer = b / d.rows;
    const Row row(d, b % d.rows);
    uint2* const from = reinterpret_cast<uint2*>(work.keys[layer][b % d.rows]) + lane;
    uint2 got{};
    await([&] {
      if (!there(got)) got = look2(from);
      return there(got);
    }, d.state);
    reinterpret_cast<uint2*>(row.kept(d, layer, false))[lane] = settled(got, as<Layer>(d.layers)[layer].key_norm, row.turns(d));
    *from = {};
  }
  __syncthreads();
  if (!t && count_up(&work.through) == Blocks - 1) work.through = 0, work.turn = turn + 1;
}

const Kernels few(int(sizeof(Hall<1>)), past<1>), many(int(sizeof(Hall<2>)), past<2>);
}  // namespace
}  // namespace honeypot::drafting

int32_t draft_qwen_past(const draft_qwen_past_t* d, void* queue) {
  using namespace honeypot;
  using namespace honeypot::drafting;
  constexpr char Door[] = "draft_qwen_past";
  if ((d->stride | d->angles | d->ring) % 16 || d->first % 4) return refuse(Door, "a place in the sheets that is not a multiple of what lies there");
  for (int i = 0; i < d->rows; ++i) {
    if (d->which[i] >= d->slots) return refuse(Door, "a chat that is not there");
    for (int j = 0; j < i; ++j)
      if (d->which[i] == d->which[j] && d->nth[i] == d->nth[j]) return refuse(Door, "a row stands here twice");
  }
  const void* posts[] = {d->post0, d->post1, d->post2, d->post3};
  for (int i = 0; i < Cards; ++i)
    for (int j = 0; j < i; ++j)
      if (posts[i] == posts[j]) return refuse(Door, "two cards share a post");
  return launch_together(Door, d->rows > Rows ? past<2> : past<1>, Blocks, Threads, *d, queue);
}
