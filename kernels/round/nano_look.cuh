// SPDX-License-Identifier: Apache-2.0
// Nano's layers that look back, in a walk. A row looks at all rows before it, or in a text of more than 2,048 at those that nano_seek.cuh has found.
//
// The keys of a row are taken thirty-two at a time, with their values: their scores, the weights beside the best one of them, and the sum of the values by these weights. Such leaves are joined two by two
// in a tree that is always the same, whatever else is in the round.
#pragma once
#include "../attention/nano_rows.cuh"
#include "../common/tensor.cuh"
#include "nano_list.cuh"
#include "nano_seek.cuh"

namespace honeypot::nano {

static_assert(MostKeys == attention::K);

// attention::prepare_row() in two steps, with everything asked for at once. What a search wants of a row hangs on the layer's input alone: so it is made beside the first products. The input is
// normed for the product that makes the queries: that waits for the third count. Then come four weights, columns like those of columns_step(), added up as there.
__device__ __forceinline__ void inquire_step(Here& here) {
  using namespace rows;
  const auto door = [&]() -> const Inquire& { return here.step().as<Inquire>(); };
  constexpr int Many = D / 256, Codes = 4 * D / 8 / 256;
  struct Room {
    half column[4][D], x[D];
  };
  Room& room = *reinterpret_cast<Room*>(here.room());
  static_assert(sizeof(Room) <= sizeof(walk::Hall::room));
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, row = here.block();
  if (Drafts) here.wait();  // for where the rows are: the level before has written that
  if (door().texts && !searched(here.texts(door().texts).where[row])) {
    if (!Drafts) here.wait();
    if (door().texts) here.tells_beside();
    return here.block_tells();
  }
  half x[Many], w[Many], b[Many];
  uint4 codes[Codes];
#pragma unroll
  for (int i = 0; i < Many; ++i) w[i] = door().gains[t + i * 256], b[i] = door().shifts[t + i * 256];
#pragma unroll
  for (int i = 0; i < Codes; ++i) codes[i] = door().weights ? __ldcs(reinterpret_cast<const uint4*>(door().weights) + t + i * 256) : uint4{};
#pragma unroll
  for (int i = 0; i < Codes; ++i) reinterpret_cast<uint4*>(room.column)[t + i * 256] = codes[i];
  if (!Drafts) here.wait();
#pragma unroll
  for (int i = 0; i < Many; ++i) x[i] = door().input[row * D + t + i * 256];
#pragma unroll
  for (int i = 0; i < Many; ++i) room.x[t + i * 256] = x[i];
  float s = 0;
#pragma unroll
  for (int i = 0; i < Many; ++i) s += float(x[i]);
  const float mean = sum(s) / D;
  s = 0;
#pragma unroll
  for (int i = 0; i < Many; ++i) {
    const float d = float(x[i]) - mean;
    s += d * d;
  }
  const float gain = rsqrtf(sum(s) / D + 1.e-6f);
#pragma unroll
  for (int i = 0; i < Many; ++i) door().normalized[row * D + t + i * 256] = (float(x[i]) - mean) * gain * float(w[i]) + float(b[i]);
  if (door().texts) here.tells_beside();
  if (warp < 4 && door().weights) {
    float s = 0;
#pragma unroll 4
    for (int i = lane; i < D; i += 32) s = fmaf(float(room.x[i]), float(room.column[warp][i]), s);
    s = warp_sum(s);
    if (!lane) door().raw[row * 132 + 128 + warp] = s;
  }
  here.block_tells();
}

__device__ __forceinline__ void keys_step(Here& here) {
  using namespace rows;
  const auto door = [&]() -> const attention_index_keys_t& { return here.step().as<Keys>().door; };
  const int t = threadIdx.x, row = here.block();
  const half kw = t < 128 ? h(door().kw)[t] : half{}, kb = t < 128 ? h(door().kb)[t] : half{};
  const int place = ints(door().places)[row];
  if (const void* const texts = here.step().as<Keys>().texts)
    if (searched(here.texts(texts).where[row]))
#pragma unroll 1
      for (int i = t; i < Cleared; i += 256) reinterpret_cast<uint4*>(&tally(here.step().as<Keys>().scores, row))[i] = {};
  here.wait();
  const half key[2] = {h(door().kv)[row * 512 + t], h(door().kv)[row * 512 + t + 256]}, raw = t < 128 ? h(door().raw)[row * 132 + t] : half{};
  const float middle = sum(t < 128 ? float(raw) : 0.f) / 128;
  const float off = float(raw) - middle, by = rsqrtf(sum(t < 128 ? off * off : 0.f) / 128 + 1.e-6f);
  if (place >= 0) {
    half* const cache = h(door().cache) + size_t(place) * Slot;
    cache[t] = key[0], cache[t + 256] = key[1];
    if constexpr (!Drafts) {
      if (t < 128) cache[512 + t] = off * by * float(kw) + float(kb);
    } else {
      // Codes of draft_nano_keys: a warp has two columns a thread of the sixty-four that share a scale.
      half* const index = reinterpret_cast<half*>(here.room());
      if (t < 128) index[t] = off * by * float(kw) + float(kb);
      __syncthreads();
      if (t < 64) {
        const float x = float(index[2 * t]), y = float(index[2 * t + 1]), peak = warp_max(fmaxf(fabsf(x), fabsf(y))), scale = peak == 0.f ? 1.f : peak / 127.f;
        auto* const codes = reinterpret_cast<int8_t*>(cache + 512);
        codes[2 * t] = static_cast<int8_t>(__float2int_rn(x / scale)), codes[2 * t + 1] = static_cast<int8_t>(__float2int_rn(y / scale));
        if (t % 32 == 0) reinterpret_cast<float*>(codes + 128)[t / 32] = scale;
      }
    }
  }
  here.block_tells();
}

// Where a row's text lies. Its last rows are of this very round: they are there when the step before is through, all others now.
struct Text {
  int slot, count, old;
  bool found;  // `picked` says where in the cache they lie
  __device__ __forceinline__ explicit Text(int2 at) {
    slot = at.x;
    count = slot < 0 ? 0 : min(MostKeys, at.y + 1);
    found = searched(at);
    old = max(count - Rows - int(Drafts), 0);  // the drafter's row comes behind those of the round
  }
};

// What some of a row's keys come to, for one head and four columns of the values: the best score, the sum of exp(score - best), and the values times these weights added up. Whoever has two such joins
// them by the better one of both scores. The leaves of a row are always joined two by two in the same tree: so nothing in its bits hangs on how many leaves a block has.
struct Sums {
  float best = -__builtin_inff(), total = 0, a = 0, b = 0, c = 0, d = 0;
  // With those behind them. What has no keys changes nothing.
  __device__ __forceinline__ Sums with(const Sums& next) const {
    const float most = fmaxf(best, next.best), mine = best == most ? 1.f : expf(best - most), other = next.best == most ? 1.f : expf(next.best - most);
    const auto add = [&](float x, float y) { return __fmaf_rn(x, mine, __fmul_rn(y, other)); };
    return {most, add(total, next.total), add(a, next.a), add(b, next.b), add(c, next.c), add(d, next.d)};
  }
};
// The branches of the tree that blocks have made, in the room of the scores: of each [heads][columns] sums, and behind all of them [heads] the best score and the total.
struct Branches {
  float* sums;
  float2* tops;
  int each;  // of a row
  __device__ __forceinline__ explicit Branches(const Look& look) : sums(rows::f(look.door.scores)), each(Leaves / look.leaves) { tops = reinterpret_cast<float2*>(sums + look.door.rows * each * Heads * HeadWidth); }
};

struct LookRoom {
  // One place wider than they are, or turned: so that no load meets a bank twice.
  uint4 keys[Leaf][HeadWidth / 8 + 1], values[Leaf][HeadWidth / 8];
  // Of a unit and of the one behind it: what its row asks, and where in the cache its keys lie.
  uint4 query[2][Heads][HeadWidth / 8 + 1];
  int at[2][MostLeaves * Leaf];
  float scores[Heads][Leaf];
  uint2 weights[2 * Heads][Leaf / 4 + 1];  // the upper halves of the weights, then the lower ones, or they would be known to eleven bits only
  float2 top[Heads], waiting[3][Heads];  // the best score and the total: of the leaf, and of what waits for others behind it
};
static_assert(sizeof(LookRoom) <= sizeof(walk::Hall::room));

// A block has some leaves of a row beside each other: it brings the keys and the values of a leaf together, and nothing goes from block to block but what a whole branch comes to.
__device__ __forceinline__ void look_step(Here& here) {
  const auto door = [&]() -> const attention_sparse_mqa_t& { return here.step().as<Look>().door; };
  LookRoom& room = *reinterpret_cast<LookRoom*>(here.room());
  const int t = here.thread(), lane = t & 31, warp = t >> 5;
  const Seat seat(lane);
  here.put_down();
  const Kept& kept = here.texts(door().where_at);
  if (door().pages * 16 > MostKeys && kept.any) seek(here);
  const int leaves = here.step().as<Look>().leaves, units = here.step().rows * (Leaves / leaves);
  const auto row_of = [&](int unit) { return unit % here.step().rows; };
  const auto first_of = [&](int unit) { return unit / here.step().rows * leaves * Leaf; };  // of its keys
  const auto text_of = [&](int unit) { return Text(kept.where[row_of(unit)]); };
  const auto find = [&](int unit) __attribute__((always_inline)) {
    const int i = first_of(unit) + t;
    const Text text = text_of(unit);
    if (unit >= units || t >= leaves * Leaf || i >= text.count) return 0;
    return text.found ? __ldcg(rows::ints(door().picked) + row_of(unit) * MostKeys + i) : rows::ints(door().table)[text.slot * door().pages + i / 16] * 16 + i % 16;
  };
  // Of the sums a thread has one head for four columns; and one thread of a head says what is the same for all of its.
  const bool lower = lane >> 4, names = warp == 0 && seat.column == 0;
  const int head = (lane & 1) + lower * 2;
  // A leaf's keys and values: a warp's load is five hundred and twelve bytes of a key.
  uint4 key[4] = {}, value[4] = {};
  const auto ask = [&](int unit, int side, int leaf, bool old, bool late) __attribute__((always_inline)) {
    if (unit >= units) return;
    const Text text = text_of(unit);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int number = leaf * Leaf + warp + 8 * i, k = first_of(unit) + number;
      if (k >= text.count || (k < text.old ? !old : !late)) continue;
      const half* const lies = rows::h(door().cache) + size_t(room.at[side][number]) * Slot;
      if constexpr (Drafts) {  // its rows begin at multiples of eight bytes
        const uint2* const two = reinterpret_cast<const uint2*>(lies) + lane;
        const uint2 a = __ldcg(two), b = __ldcg(two + 32), c = __ldcg(two + 64), d = __ldcg(two + 96);
        key[i] = {a.x, a.y, b.x, b.y}, value[i] = {c.x, c.y, d.x, d.y};
      } else {
        key[i] = __ldcg(reinterpret_cast<const uint4*>(lies) + lane), value[i] = __ldcg(reinterpret_cast<const uint4*>(lies) + 32 + lane);
      }
    }
  };
  const auto question = [&](int unit) { return t < Heads * 32 && unit < units ? __ldcg(reinterpret_cast<const uint4*>(rows::h(door().q) + row_of(unit) * Heads * HeadWidth) + t) : uint4{}; };
  const auto put = [&](int side, uint4 query, int place) __attribute__((always_inline)) {
    if (t < Heads * 32) room.query[side][warp][lane] = query;
    room.at[side][t] = place;
  };

  __syncthreads();
  int unit = here.block(), side = 0;
  room.at[0][t] = find(unit);
  __syncthreads();
  ask(unit, 0, 0, true, false);
  here.wait_for_all();
  ask(unit, 0, 0, false, true);
  const uint4 first_query = question(unit);
  if (t < Heads * 32) room.query[0][warp][lane] = first_query;
#pragma unroll 1
  for (; unit < units; unit += Team, side ^= 1) {
    const uint4 query = question(unit + Team);
    const int place = find(unit + Team);
    Sums branch;
    float4 one{}, two{}, four{};  // what waits for the leaves behind it: one of them, two, four
#pragma unroll 1
    for (int leaf = 0; leaf < leaves; ++leaf) {
      const int k = warp & 3;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int number = warp + 8 * i;
        if constexpr (Drafts) {
          uint2* const to = reinterpret_cast<uint2*>(room.keys[number]);
          to[lane] = {key[i].x, key[i].y}, to[32 + lane] = {key[i].z, key[i].w};
          uint2* const there = reinterpret_cast<uint2*>(room.values[number]);
          const int turn = (k & 1) + (k >> 1) * 8;
          there[lane ^ turn] = {value[i].x, value[i].y}, there[(32 + lane) ^ turn] = {value[i].z, value[i].w};
        } else {
          room.keys[number][lane] = key[i];
          room.values[number][lane ^ (k >> 1) * 4] = k & 1 ? uint4{value[i].z, value[i].w, value[i].x, value[i].y} : value[i];
        }
      }
      if (leaf == 0) put(side ^ 1, query, place);
      __syncthreads();
      // The next leaf is on its way while this one is worked on.
      const bool last = leaf + 1 == leaves;
      ask(last ? unit + Team : unit, last ? side ^ 1 : side, last ? 0 : leaf + 1, true, true);
      const int first = first_of(unit) + leaf * Leaf, count = text_of(unit).count;
      Sums sums;
      if (first < count) {
        if (warp < Leaf / 8) {
          Tile sum;
          sum.clear();
          // A quarter of the columns each group, every other one its second half first.
          const int turn = (seat.group & 1) * 4;
          const uint4 *const asked = room.query[side][seat.line & 3] + seat.group * 8, *const keys = room.keys[warp * 8 + seat.line] + seat.group * 8;
          const uint4 *const asked_front = asked + turn, *const asked_back = asked - turn, *const front = keys + turn, *const back = keys - turn;
#pragma unroll
          for (int i = 0; i < HeadWidth / 32; ++i) {
            const uint4 x = seat.line < Heads ? (i < 4 ? asked_front : asked_back)[i] : uint4{}, y = (i < 4 ? front : back)[i];
            sum.add_row_column(make_uint2(x.x, x.y), make_uint2(y.x, y.y));
            sum.add_row_column(make_uint2(x.z, x.w), make_uint2(y.z, y.w));
          }
#pragma unroll
          for (int mask = 4; mask <= 8; mask *= 2) {
            const auto fold = [&](float& x) { x += __shfl_xor_sync(~0u, x, mask); };
            fold(sum.v0), fold(sum.v1), fold(sum.v2), fold(sum.v3), fold(sum.v4), fold(sum.v5), fold(sum.v6), fold(sum.v7);
          }
          // Each of the four groups has all sums of eight keys now, and writes a quarter.
          const int g = seat.group, h = seat.row + (g >> 1) * 2;
          const float x = g == 0 ? sum.v0 : g == 1 ? sum.v4 : g == 2 ? sum.v2 : sum.v6, y = g == 0 ? sum.v1 : g == 1 ? sum.v5 : g == 2 ? sum.v3 : sum.v7;
          if (h < Heads) *reinterpret_cast<float2*>(room.scores[h] + warp * 8 + (lane & 2) + (g & 1) * 4) = {x / 16.f, y / 16.f};
        }
        __syncthreads();
        if (warp < Heads) {
          const bool exists = first + lane < count;
          const float score = exists ? room.scores[warp][lane] : -CUDART_INF_F, best = warp_max(score), weight = exists ? expf(score - best) : 0.f, total = warp_sum(weight);
          const half upper = weight;
          reinterpret_cast<half*>(room.weights[warp])[lane] = upper;
          reinterpret_cast<half*>(room.weights[Heads + warp])[lane] = weight - float(upper);
          if (lane == 0) room.top[warp] = {best, total};
        }
        __syncthreads();
        Tile sum;
        sum.clear();
        const int place = (warp * 8 + seat.group * 2 + (seat.line >> 2)) ^ (seat.line & 1) ^ (seat.line >> 1 & 1) * 8;
#pragma unroll
        for (int i = 0; i < Leaf / 4; ++i) {
          const uint2 w = room.weights[seat.line][i], v = reinterpret_cast<const uint2*>(room.values[i * 4 + (seat.line & 3)])[place];
          sum.add_row_row(w, v);
        }
        // Upper and lower halves together: a thread has one head for four columns.
        const auto both = [&](float up, float down) { return (lower ? down : up) + __shfl_xor_sync(~0u, lower ? up : down, 16); };
        const float2 top = room.top[head];
        sums = {top.x, top.y, both(sum.v0, sum.v2), both(sum.v1, sum.v3), both(sum.v4, sum.v6), both(sum.v5, sum.v7)};
        __syncthreads();
      }
      // Up the tree, as far as what stands before it is waiting there.
      branch = sums;
      const auto join = [&](int level, float4& waiting) __attribute__((always_inline)) {
        float2& top = room.waiting[level][head];
        if (leaf >> level & 1) {
          branch = Sums{top.x, top.y, waiting.x, waiting.y, waiting.z, waiting.w}.with(branch);
          return true;
        }
        waiting = {branch.a, branch.b, branch.c, branch.d};
        if (names) top = {branch.best, branch.total};
        return false;
      };
      if (join(0, one) && join(1, two)) join(2, four);
    }
    if (first_of(unit) < text_of(unit).count) {
      const Branches made(here.step().as<Look>());
      const int line = (row_of(unit) * made.each + unit / here.step().rows) * Heads + head;
      float2* const to = reinterpret_cast<float2*>(made.sums + line * HeadWidth + warp * 32 + seat.column);
      to[0] = {branch.a, branch.b}, to[2] = {branch.c, branch.d};
      if (names) made.tops[line] = {branch.best, branch.total};
    }
  }
  here.block_tells();
}

// The branches of a row's tree joined, for a head a block, or for half of one when there are sixty-four. Four threads have the same four columns, or eight, and each of them its part of the branches.
__device__ __forceinline__ void gather_step(Here& here) {
  const auto door = [&]() -> const attention_sparse_mqa_t& { return here.step().as<Look>().door; };
  struct Room {
    Sums part[8][HeadWidth / 4];
  };
  Room& room = *reinterpret_cast<Room*>(here.room());
  here.wait();
  const int leaves = here.step().as<Look>().leaves, n = here.step().rows, halves = halves_of(leaves);
  const int t = here.thread(), quads = HeadWidth / 4 / halves, part = t / quads;
  const Branches made(here.step().as<Look>());
#pragma unroll 1
  for (int unit = here.block(); unit < n * Heads * halves; unit += Team) {
    const int row = unit % n, head = unit / n % Heads, four = unit / (n * Heads) * quads + t % quads, own = made.each / (4 * halves);
    const Text text(here.kept().where[row]);  // each of these blocks had leaves of this very round
    float4 sums[8];
    float2 tops[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int branch = part * own + i, line = (row * made.each + branch) * Heads + head;
      const bool exists = i < own && branch * leaves * Leaf < text.count;
      sums[i] = exists ? __ldcg(reinterpret_cast<const float4*>(made.sums + line * HeadWidth) + four) : float4{};
      tops[i] = exists ? __ldcg(made.tops + line) : float2{-CUDART_INF_F, 0.f};
    }
    const auto of = [&](int i) { return Sums{tops[i].x, tops[i].y, sums[i].x, sums[i].y, sums[i].z, sums[i].w}; };
    room.part[part][four] = of(0).with(of(1)).with(of(2).with(of(3))).with(of(4).with(of(5)).with(of(6).with(of(7))));
    __syncthreads();
    if (part == 0) {
      const auto joined = [&](int i) { return room.part[i][four].with(room.part[i + 1][four]).with(room.part[i + 2][four].with(room.part[i + 3][four])); };
      const Sums first = joined(0), all = halves == 1 ? first : first.with(joined(4));
      half* const output = rows::h(door().output) + (row * Heads + head) * HeadWidth + four * 4;
      const auto mean = [&](float x) { return __float2half_rn(text.count ? x / all.total : 0.f); };
      *reinterpret_cast<uint2*>(output) = {as_bits(half2{mean(all.a), mean(all.b)}), as_bits(half2{mean(all.c), mean(all.d)})};
    }
    __syncthreads();
  }
  here.block_tells();
}
}  // namespace honeypot::nano
