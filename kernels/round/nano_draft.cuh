// SPDX-License-Identifier: Apache-2.0
// What the walk through the drafter's layer has besides the steps of the other layers.
//
// A guess goes round a circle: the word that was guessed last is sent to all cards by the one that has its embedding; joined with what the layers left of the row before it goes through a matrix of
// 6,144 by 3,072, of which each card does a quarter; the layer; the codes of the words; the best of all cards. What goes from card to card besides the sums goes as it is, in lines of the wide mail
// that the sums of a walk do not use: a half in a word of its own. So all rows have the bits of the single launches (draft_prior, draft_branch, links_table, norm_rms, draft_pair, head_guess, ...).
#pragma once
#include <math_constants.h>
#include "../head/codes.cuh"
#include "../norm/eights.cuh"
#include "../state/banks.cuh"
#include "nano_exchange.cuh"

namespace honeypot::nano {

constexpr int EightsOfRow = D / 8, WordsOfLine = D / 2;

// Where the last right row of chat g is, and the word that comes behind it. Slot -1: this chat guesses nothing.
struct End {
  int row, slot, position, word;
};
__device__ __forceinline__ End end_of(const Checked& chain, int g, End& shared) {
  const int lane = threadIdx.x & 31;
  if (threadIdx.x < 32) {
    const int2 range = __ldg(chain.ranges + g);
    const bool there = lane < range.y;
    const int row = there ? __ldg(chain.ask + range.x + lane) : 0, token = there ? __ldg(chain.tokens + row) : -1, best = there ? __ldg(chain.best + range.x + lane) : -2;
    // The next row's token has to be the best word behind this row.
    const int next = __shfl_down_sync(~0u, token, 1);
    const uint32_t right = __ballot_sync(~0u, lane + 1 < range.y && lane < 31 && best == next);
    const int last = __ffs(~right) - 1;
    if (lane == (there ? last : -1)) {
      const int2 where = __ldg(chain.where + row);
      shared = {row, where.x, where.x < 0 ? 0 : where.y, where.x < 0 ? -1 : best};
    }
    if (range.y < 1 && lane == 0) shared = {0, -1, 0, -1};
  }
  __syncthreads();
  return shared;
}

// A row of halves by its root mean square and weights, as norm_rms has it.
__device__ __forceinline__ void normed(const uint4 (&x)[2], const uint4 (&weight)[2], uint4 (&y)[2], float (&sums)[BlockWarps]) {
  const int t = threadIdx.x;
  float square = 0;
#pragma unroll
  for (int k = 0; k < 2; ++k)
    if (t + 256 * k < EightsOfRow) square += squares(x[k]);
  const float by = to_unit(block_sum(square, sums), D, 1.e-5f);
#pragma unroll
  for (int k = 0; k < 2; ++k) y[k] = times<false>(x[k], weight[k], by);
}
template <class Of>
__device__ __forceinline__ void eights(uint4 (&x)[2], const Of& of) {
#pragma unroll
  for (int k = 0; k < 2; ++k)
    if (int(threadIdx.x) + 256 * k < EightsOfRow) x[k] = of(threadIdx.x + 256 * k);
}
__device__ __forceinline__ uint4 eight(const half* row, int i) { return __ldcg(reinterpret_cast<const uint4*>(row) + i); }

struct SmallRoom {
  float sums[BlockWarps];
  int4 span;
  End end;
  head::Offer best[BlockWarps];
};

__device__ __forceinline__ void prior_step(Here& here) {
  SmallRoom& room = *reinterpret_cast<SmallRoom*>(here.room());
  const auto door = [&]() -> const Prior& { return here.step().as<Prior>(); };
  const int t = threadIdx.x, r = here.block(), to = door().behind + r;
  uint4 weight[2] = {}, x[2] = {}, own[2] = {}, y[2];
  eights(weight, [&](int i) { return eight(door().norm, i); });
  here.wait();
  if (t < door().door.groups) {
    const int4 span = __ldg(static_cast<const int4*>(door().door.banked) + t);
    if (r >= span.x && r < span.x + span.y) room.span = span;
  }
  __syncthreads();
  const int4 span = room.span;  // first row, rows, slot, and the banks
  const int slot = span.z, k = r - span.x;
  if (t == 0) {
    const int position = static_cast<const int2*>(door().door.where_at)[r].y;
    static_cast<int*>(door().door.places)[to] = slot < 0 || !position ? -2 : slot * door().door.pitch + position - 1;
  }
  const Banks banks(span.w);
  const auto bank = [&](int i) { return static_cast<half*>(door().door.history) + (size_t(max(slot, 0)) * Banks::Each + i) * D; };
  const half* const target = static_cast<const half*>(door().door.target) + size_t(r) * D;
  if (slot >= 0) {
    eights(x, [&](int i) { return eight(k ? target - D : bank(banks.from), i); });
    eights(own, [&](int i) { return eight(target, i); });
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int i = t + 256 * e;
      if (i >= EightsOfRow) break;
      if (Banks::leaves(k, span.y)) reinterpret_cast<uint4*>(bank(banks.behind(k, span.y)))[i] = own[e];
      if (k + 1 == span.y && banks.keeps) reinterpret_cast<uint4*>(bank(Banks::Prompt))[i] = own[e];
    }
  }
  normed(x, weight, y, room.sums);
#pragma unroll
  for (int e = 0; e < 2; ++e)
    if (t + 256 * e < EightsOfRow) reinterpret_cast<uint4*>(door().joined + size_t(to) * 2 * D + D)[t + 256 * e] = y[e];
  here.block_tells();
}

// Where a chat goes on, and what the layers left there.
__device__ __forceinline__ void start_step(Here& here) {
  SmallRoom& room = *reinterpret_cast<SmallRoom*>(here.room());
  const auto door = [&]() -> const Start& { return here.step().as<Start>(); };
  const int t = threadIdx.x, g = here.block();
  uint4 weight[2] = {}, x[2] = {}, y[2];
  eights(weight, [&](int i) { return eight(door().norm, i); });
  here.wait();
  const End end = end_of(door().checked, g, room.end);
  if (t == 0) door().where[g] = {end.slot, end.position}, door().places[g] = end.slot < 0 ? -2 : end.slot * door().pitch + end.position;
  if (end.slot >= 0) eights(x, [&](int i) { return eight(door().target + size_t(end.row) * D, i); });
  normed(x, weight, y, room.sums);
#pragma unroll
  for (int e = 0; e < 2; ++e)
    if (t + 256 * e < EightsOfRow) reinterpret_cast<uint4*>(door().joined + size_t(g) * 2 * D + D)[t + 256 * e] = y[e];
  here.block_tells();
}

// The same for the next word that it guesses.
__device__ __forceinline__ void again_step(Here& here) {
  SmallRoom& room = *reinterpret_cast<SmallRoom*>(here.room());
  const auto door = [&]() -> const Again& { return here.step().as<Again>(); };
  const int t = threadIdx.x, g = here.block();
  uint4 weight[2] = {}, x[2] = {}, y[2];
  eights(weight, [&](int i) { return eight(door().norm, i); });
  here.wait();
  const int2 where = door().where[g];
  __syncthreads();
  if (t == 0 && where.x >= 0) door().where[g].y = where.y + 1, door().places[g] = where.x * door().pitch + where.y + 1;
  if (where.x >= 0) eights(x, [&](int i) { return eight(door().hidden + size_t(g) * D, i); });
  normed(x, weight, y, room.sums);
#pragma unroll
  for (int e = 0; e < 2; ++e)
    if (t + 256 * e < EightsOfRow) reinterpret_cast<uint4*>(door().joined + size_t(g) * 2 * D + D)[t + 256 * e] = y[e];
  here.block_tells();
}

// In a word of the mail that has one half as it is, between that and the mark, there is room for fifteen bits. In every four words they say what the card offers: which word, and with what score. So
// each thread that reads a row from all cards knows by itself whose it is to take.
__device__ __forceinline__ uint2 with_offer(uint32_t halves, head::Offer offer, bool second, uint32_t mark) {
  const uint32_t score = __float_as_uint(offer.score), more = second ? (score & 3) << 20 | (offer.id == head::Nobody ? 0 : offer.id + 1) : score >> 2;
  return {halves << 16 | (more & 0x7fff) << 1 | mark, (halves & 0xffff0000u) | (more >> 15) << 1 | mark};
}
__device__ __forceinline__ head::Offer offer_of(uint2 first, uint2 second) {
  const auto more = [](uint2 x) { return (x.x >> 1 & 0x7fff) | (x.y >> 1 & 0x7fff) << 15; };
  const uint32_t a = more(first), b = more(second), word = b & 0xfffff;
  return {__uint_as_float(a << 2 | b >> 20), word ? word - 1 : head::Nobody};
}
__device__ __forceinline__ uint32_t pair_of(uint2 words) { return words.x >> 16 | (words.y & 0xffff0000u); }

// The embedding of a word, normed, goes to all cards with what this one offers. A card that has none sends nothing, but it sends it.
__device__ __forceinline__ void send_word(const Mail& mail, const Table& table, int row, int word, head::Offer offer, float (&sums)[BlockWarps]) {
  const int t = threadIdx.x, line = table.first + 2 * row;
  uint4 weight[2] = {}, x[2] = {}, y[2] = {};
  if (word >= 0) {
    eights(weight, [&](int i) { return eight(table.norm, i); });
    eights(x, [&](int i) { return eight(table.shard + size_t(word % table.entries) * D, i); });
    normed(x, weight, y, sums);
  }
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    const int i = t + 256 * e, half_line = i / (WordsOfLine / 8), at = i % (WordsOfLine / 8);
    if (i >= EightsOfRow) break;
    const unsigned turn = links::now_here(&mail.head(line + half_line).turn[0]);
    // The pairs of words from 256 to 511 of a line have the second part of the offer.
    const auto two = [&](uint32_t halves) { return with_offer(halves, offer, at / 64 & 1, links::mark(turn)); };
    const uint2 a = two(y[e].x), b = two(y[e].y), c = two(y[e].z), d = two(y[e].w);
#pragma unroll
    for (int card = 0; card < 4; ++card) {
      if (card >= mail.cards) break;
      uint4* const to = reinterpret_cast<uint4*>(mail.row(card, mail.rank, line + half_line, turn)) + at * 2;
      to[0] = {a.x, a.y, b.x, b.y}, to[1] = {c.x, c.y, d.x, d.y};
    }
  }
}
__device__ __forceinline__ void words_step(Here& here) {
  SmallRoom& room = *reinterpret_cast<SmallRoom*>(here.room());
  const auto door = [&]() -> const Words& { return here.step().as<Words>(); };
  const int row = here.block();
  here.wait();
  const int word = door().checked.ranges ? end_of(door().checked, row, room.end).word : __ldg(door().checked.tokens + row);
  const bool mine = word >= 0 && word < door().table.words && word / door().table.entries == door().mail.rank;
  send_word(door().mail, door().table, row, mine ? word : -1, mine ? head::Offer{1.f, unsigned(word)} : head::Offer{head::Least, 0}, room.sums);
  here.block_tells();
}

// Takes one line of halves as they are from all cards: `Fours` pairs of words a thread, 256 pairs apart, of the first `pairs`.
template <int Cards, int Fours>
__device__ __forceinline__ void line_of_all(const Mail& mail, int line, int pairs, uint2 (&got)[Cards][Fours]) {
  const int t = threadIdx.x;
  const unsigned turn = links::now_here(&mail.head(line).turn[0]), end = links::mark(turn);
  links::wait_for_all<Cards>(
      mail,
      [&](int k) {
        const unsigned* const from = mail.row(mail.rank, k, line, turn);
#pragma unroll
        for (int f = 0; f < Fours; ++f)
          if (t + 256 * f < pairs) got[k][f] = links::now(from + 2 * (t + 256 * f));
      },
      [&](int k) {
        unsigned other = 0;
#pragma unroll
        for (int f = 0; f < Fours; ++f)
          if (t + 256 * f < pairs) other |= (got[k][f].x ^ end) | (got[k][f].y ^ end);
        return !(other & 1);
      });
  __syncthreads();  // every thread has read which turn it is
  if (t < D / links::PieceWidth) mail.head(line).turn[t] = turn + 1;
}

// The best of what the cards offer, as head_winner has it, and its embedding.
template <int Cards>
__device__ __forceinline__ void join_step(Here& here) {
  constexpr int Fours = WordsOfLine / 2 / 256;
  const auto door = [&]() -> const Join& { return here.step().as<Join>(); };
  const int t = threadIdx.x, row = here.block();
  here.wait();
#pragma unroll
  for (int half_line = 0; half_line < 2; ++half_line) {
    uint2 got[Cards][Fours] = {};
    line_of_all(door().mail, door().first + 2 * row + half_line, WordsOfLine / 2, got);
    head::Offer best{-CUDART_INF_F, 0};
    uint2 mine[Fours] = {};
    bool any = true;
#pragma unroll
    for (int k = 0; k < Cards; ++k) {
      const head::Offer other = offer_of(got[k][0], got[k][1]);
      any &= other.id != head::Nobody;
      if (!(other.score > best.score || (other.score == best.score && other.id < best.id))) continue;
      best = other;
#pragma unroll
      for (int f = 0; f < Fours; ++f) mine[f] = got[k][f];
    }
    if (half_line == 0 && t == 0 && door().best) door().best[row] = any ? int(best.id) : -1;
    if (door().joined)
#pragma unroll
      for (int f = 0; f < Fours; ++f) reinterpret_cast<uint32_t*>(door().joined + size_t(row) * 2 * D)[half_line * (WordsOfLine / 2) + t + 256 * f] = any ? pair_of(mine[f]) : 0;
  }
  here.block_tells();
}

template <int Cards>
__device__ __forceinline__ void settle_step(Here& here) {
  constexpr int Part = D / Cards;
  struct Room {
    uint4 row[EightsOfRow];
    float sums[BlockWarps];
  };
  Room& room = *reinterpret_cast<Room*>(here.room());
  const auto door = [&]() -> const Settle& { return here.step().as<Settle>(); };
  const int t = threadIdx.x, row = here.block();
  uint4 weight[2][2] = {}, x[2] = {};
#pragma unroll
  for (int n = 0; n < 2; ++n)
    if (n == 0 || row < door().asking) eights(weight[n], [&](int i) { return eight(door().next[n].norm, i); });
  here.wait();
  here.wait_until({door().late, 0});
  constexpr int Fours = (Part / 2 + 255) / 256;
  uint2 got[Cards][Fours] = {};
  line_of_all(door().mail, door().first + row, Part / 2, got);
#pragma unroll
  for (int k = 0; k < Cards; ++k)
#pragma unroll
    for (int f = 0; f < Fours; ++f)
      if (t + 256 * f < Part / 2) reinterpret_cast<uint32_t*>(room.row)[k * (Part / 2) + t + 256 * f] = pair_of(got[k][f]);
  __syncthreads();
  eights(x, [&](int i) { return room.row[i]; });
  float square = 0;
#pragma unroll
  for (int k = 0; k < 2; ++k)
    if (t + 256 * k < EightsOfRow) square += squares(x[k]);
  const float by = to_unit(block_sum(square, room.sums), D, 1.e-5f);
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    const int i = t + 256 * e;
    if (i >= EightsOfRow) break;
    reinterpret_cast<uint4*>(door().wide + size_t(row) * D)[i] = x[e];
#pragma unroll
    for (int n = 0; n < 2; ++n)
      if (n == 0 || row < door().asking) reinterpret_cast<uint4*>(door().next[n].output + size_t(row) * D)[i] = times<false>(x[e], weight[n][e], by);
  }
  here.block_tells();
}

// take_step() for the one stream of this layer.
template <int Cards>
__device__ __forceinline__ void take_one_step(Here& here) {
  constexpr int Fours = D / 1024;
  const auto door = [&]() -> const TakeOne& { return here.step().as<TakeOne>(); };
  struct Room {
    float next[D], sums[BlockWarps];
  };
  Room& room = *reinterpret_cast<Room*>(here.room());
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, row = here.block();
  const auto place = [&](int f) { return warp * (Fours * 128) + f * 128 + lane * 4; };
  uint2 norm[Fours], stream[Fours], routed[Fours] = {}, got[Cards][Fours] = {};
#pragma unroll
  for (int f = 0; f < Fours; ++f) norm[f] = *reinterpret_cast<const uint2*>(door().norm + place(f));
  here.wait();
  half* const wide = door().wide + size_t(row) * D;
#pragma unroll
  for (int f = 0; f < Fours; ++f) stream[f] = __ldcg(reinterpret_cast<const uint2*>(wide + place(f)));
  here.wait_until(door().late);
  const bool routes = door().routed;
  if (routes)
#pragma unroll
    for (int f = 0; f < Fours; ++f) routed[f] = __ldcg(reinterpret_cast<const uint2*>(door().routed + size_t(row) * D + place(f)));
  const Mail& mail = door().mail;
  const unsigned turn = here.turns()[row] + unsigned(door().exchange), end = links::mark(turn);
  links::wait_for_all<Cards>(
      mail,
      [&](int k) {
        const unsigned* const from = mail.row(mail.rank, k, row, turn);
#pragma unroll
        for (int f = 0; f < Fours; ++f) got[k][f] = links::now(from + place(f) / 2);
      },
      [&](int k) {
        unsigned other = 0;
#pragma unroll
        for (int f = 0; f < Fours; ++f) other |= (got[k][f].x ^ end) | (got[k][f].y ^ end);
        return !(other & 1);
      });
  if (door().raise && t < D / links::PieceWidth) mail.head(row).turn[t] = turn + 1;
#pragma unroll
  for (int f = 0; f < Fours; ++f) {
    uint32_t now[2];
    float2 z[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const auto of = [&](uint2 x) { return i ? x.y : x.x; };
      float2 y = as_floats(links::total<Cards>([&](int k) { return of(got[k][f]); }));
      const float2 old = as_floats(of(stream[f]));
      if (routes) {
        const float2 more = as_floats(of(routed[f]));
        y.x += more.x, y.y += more.y;
      }
      const half2 next = __floats2half2_rn(old.x + y.x, old.y + y.y);
      now[i] = as_bits(next), z[i] = __half22float2(next);
    }
    *reinterpret_cast<uint2*>(wide + place(f)) = {now[0], now[1]};
    *reinterpret_cast<float4*>(room.next + place(f)) = {z[0].x, z[0].y, z[1].x, z[1].y};
  }
  __syncthreads();
  // How many threads add up a row between them is the order of the sum: that of links_nano_wide.
  float squares = 0;
#pragma unroll 4
  for (int j = t; t < door().stride && j < D; j += door().stride) squares += room.next[j] * room.next[j];
  squares = warp_sum(squares);
  if (lane == 0) room.sums[warp] = squares;
  __syncthreads();
  const float scale = rsqrtf(warp_sum(lane < BlockWarps ? room.sums[lane] : 0.f) / D + 1.e-5f);
#pragma unroll
  for (int f = 0; f < Fours; ++f) {
    const float4 z = *reinterpret_cast<const float4*>(room.next + place(f));
    const float2 a = as_floats(norm[f].x), b = as_floats(norm[f].y);
    *reinterpret_cast<uint2*>(door().output + size_t(row) * D + place(f)) = {as_bits(__floats2half2_rn(z.x * scale * a.x, z.y * scale * a.y)), as_bits(__floats2half2_rn(z.z * scale * b.x, z.w * scale * b.y))};
  }
  here.block_tells();
}

// The next word by the codes of all words in the reduced basis, as head_guess finds it. Each of the eighty blocks of that has two parts of the words, and here a block of each chain has one of them:
// the two words of a part that look best are multiplied in full, and the better one is the part's offer.
constexpr int GuessEights = Eights < 3 ? Eights : 3;  // of rows: there are 24 chats at most
struct GuessRoom {
  struct Two {
    head::Offer one, two;
  };
  union {
    uint4 rows[GuessEights][6][4][32];  // as head_guess has them: [32 inputs of each quarter][eight of them][thread]
    Two seen[GuessEights][BlockWarps][32];
  };
};
static_assert(sizeof(GuessRoom) <= sizeof(walk::Hall::room) && 2 * Team == Parts);

__device__ __forceinline__ void guess_step(Here& here) {
  constexpr int Steps = 6, Ahead = 3;  // of 32 codes for each quarter of the width, and how many of them are on their way
  using head::Least, head::Offer;
  GuessRoom& room = *reinterpret_cast<GuessRoom*>(here.room());
  const auto door = [&]() -> const head_guess_t& { return here.step().as<Guess>().door; };
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const Seat seat(lane);
  const int block = here.block(), first = block * head::Strips / Team, upto = (block + 1) * head::Strips / Team, middle = first + (upto - first) / 2;
  const int begins = Here::main() ? first : middle, ends = Here::main() ? middle : upto;

  head::Codes<4> coming[Ahead];
  const auto ask = [&](head::Codes<4>& to, int strip, int step) __attribute__((always_inline)) {
    if (step >= Steps) step -= Steps, strip += BlockWarps;
    if (strip < ends) to.ask(static_cast<const uint8_t*>(door().codes) + (size_t(strip) * Steps + step) * head::Codes<4>::Bytes, seat.group * 8 + seat.line);
  };
#pragma unroll
  for (int i = 0; i < Ahead; ++i) ask(coming[i], begins + warp, i);
  here.wait();
  {
    uint4 x[GuessEights][3] = {};
#pragma unroll
    for (int e = 0; e < GuessEights; ++e)
#pragma unroll
      for (int i = 0; i < 3; ++i)
        if (e * 8 + seat.line < here.step().rows)
          x[e][i] = __ldcg(reinterpret_cast<const uint4*>(static_cast<const half*>(door().projected) + (e * 8 + seat.line) * 768 + seat.group * 192 + (i * 2 + t / 128) * 32 + warp % 4 * 8));
#pragma unroll
    for (int e = 0; e < GuessEights; ++e)
#pragma unroll
      for (int i = 0; i < 3; ++i) room.rows[e][i * 2 + t / 128][warp % 4][lane] = x[e][i];
  }
  __syncthreads();
  GuessRoom::Two own[GuessEights];
#pragma unroll
  for (int e = 0; e < GuessEights; ++e) own[e] = {{Least, unsigned(begins) * 8}, {Least, unsigned(begins) * 8}};
#pragma unroll 1
  for (int strip = begins + warp; strip < ends; strip += BlockWarps) {
    // A word's scale, and how much its codes get wrong: nobody asks for that here.
    const float4 scale = __ldcs(reinterpret_cast<const float4*>(door().scales) + strip * 4 + ((lane & 2) + (seat.group & 1) * 4) / 2);
    Tile sum[GuessEights];
#pragma unroll
    for (int e = 0; e < GuessEights; ++e) sum[e].clear();
#pragma unroll 1
    for (int step = 0; step < Steps; step += Ahead)
#pragma unroll
      for (int i = 0; i < Ahead; ++i) {
        const head::Codes<4> now = coming[i];
        ask(coming[i], strip, step + i + Ahead);
        now.multiply(sum, &room.rows[0][step + i][0][lane], 6 * 4 * 32);
      }
#pragma unroll
    for (int e = 0; e < GuessEights; ++e) {
      // Four groups have a quarter of the width each. Of their sums every one keeps those of a row and two words.
      const Tile& v = sum[e];
      const bool right = seat.group & 1, lower = seat.group >> 1;
      float mine[4] = {right ? v.v4 : v.v0, right ? v.v5 : v.v1, right ? v.v6 : v.v2, right ? v.v7 : v.v3}, theirs[4] = {right ? v.v0 : v.v4, right ? v.v1 : v.v5, right ? v.v2 : v.v6, right ? v.v3 : v.v7};
#pragma unroll
      for (int i = 0; i < 4; ++i) mine[i] += __shfl_xor_sync(~0u, theirs[i], 4);
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const float looks = ((lower ? mine[2 + i] : mine[i]) + __shfl_xor_sync(~0u, lower ? mine[i] : mine[2 + i], 8)) * (i ? scale.z : scale.x);
        const unsigned word = strip * 8 + (lane & 2) + right * 4 + i;
        if (looks > own[e].one.score) own[e].two = own[e].one, own[e].one = {looks, word};
        else if (looks > own[e].two.score) own[e].two = {looks, word};
      }
    }
  }
  __syncthreads();  // the rows are done with
#pragma unroll
  for (int e = 0; e < GuessEights; ++e) room.seen[e][warp][lane] = own[e];
  __syncthreads();
#pragma unroll 1
  for (int row = warp; row < here.step().rows; row += BlockWarps) {
    const int r = row & 7;
    const Offer nothing{Least, unsigned(begins) * 8};
    // Of each warp the four threads that have this row.
    const GuessRoom::Two seen = room.seen[row >> 3][lane >> 2][(r >> 2) * 16 + (r >> 1 & 1) * 8 + (r & 1) + (lane & 1) * 2 + (lane >> 1 & 1) * 4];
    const Offer one = head::best_of_warp(seen.one), other = seen.one.id == one.id ? seen.two : seen.one, two = head::best_of_warp(other.id == one.id ? nothing : other);
    const Offer best = head::in_full<2, true>(static_cast<const ::half*>(door().input) + size_t(row) * D, static_cast<const ::half*>(door().matrix), door().first, {int(one.id), int(two.id)});
    if (lane == 0) static_cast<uint64_t*>(door().offers)[row * Parts + 2 * block + !Here::main()] = head::packed(best);
  }
  here.block_tells();
}

// The best that this card has goes to all with its embedding: the words that a card scores are those that it embeds (nano_draft_list.cu).
__device__ __forceinline__ void best_step(Here& here) {
  using head::Least, head::Nobody, head::Offer;
  SmallRoom& room = *reinterpret_cast<SmallRoom*>(here.room());
  const auto door = [&]() -> const Best& { return here.step().as<Best>(); };
  const int t = threadIdx.x, lane = t & 31, row = here.block();
  here.wait();
  Offer best{Least, 0};
  if (t < Parts) {
    const unsigned long long offer = __ldcg(reinterpret_cast<const unsigned long long*>(door().offers) + row * Parts + t);
    const float score = __uint_as_float(unsigned(offer >> 32));
    best = head::better(best, {score, isfinite(score) ? unsigned(offer) : Nobody});
  }
  best = head::best_of_warp(best);
  if (lane == 0) room.best[t >> 5] = best;
  __syncthreads();
  best = head::best_of_warp(lane < BlockWarps ? room.best[lane] : Offer{Least, 0});
  // A chat without a text goes on with nothing, as draft_branch has it.
  const bool goes = door().table.shard && best.id != Nobody && door().where[row].x >= 0;
  send_word(door().mail, door().table, row, goes ? int(best.id) : -1, best, room.sums);
  here.block_tells();
}
}  // namespace honeypot::nano
