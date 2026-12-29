// SPDX-License-Identifier: Apache-2.0
// The search of Nano's layers that look back, in a walk: of a text that is longer than what a head looks at, the 2,048 rows whose index keys have the best scores, in the order of the text. Scores and
// choice are those of attention/nano_search.cuh, to the last bit.
//
// All blocks of the main chain do it together, each with its part of a text, for up to four rows at a time: the rows of one chat look at the same text, and that is read once for them. The scores
// stay where they were made. What the blocks tell each other is only how many there are: four times how many scores have which eight bits, and each block finds for itself which score is the last
// that is good enough; then how many each block has of those. So a search takes six meetings, however long the text is.
#pragma once
#include "../state/rows.cuh"
#include "nano_list.cuh"

namespace honeypot::nano {

constexpr int Slot = 640;                // halves of a row in the cache: key, value, index
constexpr int Together = 4, Digits = 4;  // rows searched at a time, and the eights of bits of a score

// What the blocks tell each other of a row, in the room of its scores: those are made behind the search. keys_step() clears the counts.
struct Tally {
  uint32_t scores[Digits][256];  // how many have these eight bits, among those whose bits above are the last one's
  uint32_t found[Team];          // of each block: how many are better than the last one, and in the upper half how many are as good
};
__device__ __forceinline__ Tally& tally(void* scores, int row) { return *reinterpret_cast<Tally*>(rows::f(scores) + size_t(row) * Heads * MostKeys); }

struct SeekRoom {
  uint32_t scores[MostShare];  // of the first row all, then of the next one
  union {
    float4 query[Together][4][32];  // [row][index head]: the four columns of a thread
    struct {
      uint32_t count[Together][256];
      uint32_t found[BlockWarps][Together];
    };
  };
  float4 weight[Together];
  int pages[MostShare / 16 + 2 * Together];
  int2 where[Rows];
  struct {
    int row, slot, count, most;  // the longest of the rows of this chat
    int size, first, sheet;      // so many keys are a block's part of this text; where its scores and its pages begin
    uint32_t last, left;         // the last score that is good enough, as far as it is known, and how many of those with it are wanted
    uint32_t better, same;       // how many of both kinds the blocks before this one have
  } of[Together];
};
static_assert(sizeof(SeekRoom) <= sizeof(walk::Hall::room));

// Does a text of these rows have to be searched?
__device__ __forceinline__ bool searched(int2 where) { return where.x >= 0 && where.y >= MostKeys; }
__device__ __forceinline__ bool any_searched(const void* where_at, int rows) {
  const int t = threadIdx.x;
  return __syncthreads_or(t < rows && searched(static_cast<const int2*>(where_at)[t < rows ? t : 0]));
}

// Leaves in `picked` where the rows lie in the cache, not their numbers in the text.
__device__ __forceinline__ void seek(Here& here) {
  const auto door = [&]() -> const attention_sparse_mqa_t& { return here.step().as<attention_sparse_mqa_t>(); };
  SeekRoom& room = *reinterpret_cast<SeekRoom*>(here.room());
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  if (t < Rows) room.where[t] = t < here.step().rows ? static_cast<const int2*>(door().where_at)[t] : int2{-1, -1};
  __syncthreads();

  int next = 0;
#pragma unroll 1
  for (;;) {
    // The next rows that have to search, as many as there is room for. Those of one chat have parts of the same size.
    int rows = 0, cells = 0, sheets = 0;
#pragma unroll 1
    while (next < Rows && rows < Together) {
      const int2 at = room.where[next];
      if (!searched(at)) {
        ++next;
        continue;
      }
      int same = 1, most = at.y + 1;
#pragma unroll 1
      while (rows + same < Together && next + same < Rows && room.where[next + same].x == at.x) most = max(most, room.where[next + same].y + 1), ++same;
      const int size = (most + 4 * Team - 1) / (4 * Team) * 4, fit = min(same, (MostShare - cells) / size), i = t - rows;
      if (i >= 0 && i < fit) {
        auto& of = room.of[t];
        of.row = next + i, of.slot = at.x, of.count = room.where[next + i].y + 1, of.most = most, of.size = size, of.first = cells + i * size, of.sheet = sheets, of.last = 0, of.left = MostKeys;
      }
      rows += fit, next += fit, cells += fit * size, sheets += size / 16 + 2;
      if (fit < same) break;
    }
    if (!rows) return;
    __syncthreads();

    {
      const int row = warp / 2;
      if (row < rows) {
        const half* const from = rows::h(door().iq) + room.of[row].row * 512 + (warp & 1) * 256 + lane;
#pragma unroll
        for (int k = 0; k < 2; ++k) room.query[row][(warp & 1) * 2 + k][lane] = {float(from[k * 128]), float(from[k * 128 + 32]), float(from[k * 128 + 64]), float(from[k * 128 + 96])};
      } else {
#pragma unroll
        for (int k = 0; k < 2; ++k) room.query[row][(warp & 1) * 2 + k][lane] = {};
      }
      if (t < Together * 4) reinterpret_cast<float*>(room.weight + t / 4)[t % 4] = t / 4 < rows ? float(rows::h(door().raw)[room.of[t / 4].row * 132 + 128 + t % 4]) : 0.f;
    }
#pragma unroll 1
    for (int group = 0, end; group < rows; group = end) {
      const auto& of = room.of[group];
      const int slot = of.slot, most = of.most, size = of.size, first = here.block() * size, sheet = of.sheet;
      end = group + 1;
#pragma unroll 1
      while (end < rows && room.of[end].slot == slot) ++end;
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int page = first / 16 + t + k * 256;
        if (page * 16 < min(first + size, most)) room.pages[sheet + t + k * 256] = __ldcg(rows::ints(door().table) + size_t(slot) * door().pages + page);
      }
      __syncthreads();
      // A warp has four keys at a time, and while it multiplies them the next four are on their way. A key's 128 numbers are added up by columns 32 apart, then those 16, 8, 4, 2 and 1 apart.
      // Lanes sixteen apart begin with another row of two, those eight apart with another key: so each keeps what it adds up last, and gives away the rest.
      uint32_t coming[4][4] = {};
      const auto ask = [&](int four) __attribute__((always_inline)) {
        const int at = first + four * 4;
        if (four * 4 >= size || at >= most) return;
        const uint16_t* const from = reinterpret_cast<const uint16_t*>(rows::h(door().cache) + (size_t(room.pages[sheet + at / 16 - first / 16]) * 16 + at % 16) * Slot + 512 + lane);
#pragma unroll
        for (int k = 0; k < 4; ++k)
#pragma unroll
          for (int i = 0; i < 4; ++i) coming[k][i] = __ldcg(from + (k ^ (lane >> 3 & 1)) * Slot + i * 32);
      };
      ask(warp);
#pragma unroll 1
      for (int four = warp; four * 4 < size; four += BlockWarps) {
        float key[4][4];
#pragma unroll
        for (int k = 0; k < 4; ++k)
#pragma unroll
          for (int i = 0; i < 4; ++i) key[k][i] = __half2float(__ushort_as_half(uint16_t(coming[k][i])));
        ask(four + BlockWarps);
#pragma unroll 1
        for (int pair = group; pair < end; pair += 2) {
          float4 query[2][4];
#pragma unroll
          for (int r = 0; r < 2; ++r)
#pragma unroll
            for (int h = 0; h < 4; ++h) {
              const int row = pair + (r ^ (lane >> 4));
              query[r][h] = row < end ? room.query[row][h][lane] : float4{};
            }
#pragma unroll
          for (int two = 0; two < 4; two += 2) {
            float mine[4];
#pragma unroll
            for (int h = 0; h < 4; ++h) {
              float of[2][2];
#pragma unroll
              for (int k = 0; k < 2; ++k)
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                  const float4 q = query[r][h];
                  const float(&x)[4] = key[two + k];
                  of[k][r] = fmaf(q.w, x[3], fmaf(q.z, x[2], fmaf(q.y, x[1], q.x * x[0])));
                }
#pragma unroll
              for (int k = 0; k < 2; ++k) of[k][0] += __shfl_xor_sync(~0u, of[k][1], 16);
              mine[h] = of[0][0] + __shfl_xor_sync(~0u, of[1][0], 8);
#pragma unroll
              for (int mask = 4; mask; mask >>= 1) mine[h] += __shfl_xor_sync(~0u, mine[h], mask);
            }
            const int row = pair + (lane >> 4), k = four * 4 + two + (lane >> 3 & 1);
            if (lane & 7 || row >= end) continue;
            const float4 w = room.weight[row];
            float score = w.x * fmaxf(mine[0], 0.f);
            score = fmaf(w.y, fmaxf(mine[1], 0.f), score);
            score = fmaf(w.z, fmaxf(mine[2], 0.f), score);
            score = fmaf(w.w, fmaxf(mine[3], 0.f), score);
            // As numbers of which the smallest is the best. Both zeros are the same.
            const float x = score * rsqrtf(512.f);
            const uint32_t bits = __float_as_uint(x == 0.f ? 0.f : x);
            room.scores[room.of[row].first + k] = first + k < room.of[row].count ? (bits & 0x80000000u ? bits : bits ^ 0x7fffffffu) : ~0u;
          }
        }
      }
    }
    __syncthreads();

    // The last score that is good enough, eight bits after eight bits.
#pragma unroll 1
    for (int digit = 0; digit < Digits; ++digit) {
      const int shift = 24 - 8 * digit;
      const uint32_t above = digit ? ~0u << (shift + 8) : 0u;
#pragma unroll
      for (int i = 0; i < Together; ++i) room.count[i][t] = 0;
      __syncthreads();
#pragma unroll 1
      for (int i = 0; i < rows; ++i) {
        const uint32_t last = room.of[i].last;
        const int size = room.of[i].size, begin = room.of[i].first;
#pragma unroll 1
        for (int from = 0; from < size; from += 256) {
          const uint32_t score = from + t < size ? room.scores[begin + from + t] : 0u;
          const bool counts = from + t < size && (score & above) == last;
          const uint32_t these = __ballot_sync(~0u, counts);
          if (!counts) continue;
          // Most have the same first bits: a warp adds those that are alike at once.
          const uint32_t bits = score >> shift & 255, alike = __match_any_sync(these, bits);
          if (lane == __ffs(alike) - 1) atomicAdd(&room.count[i][bits], uint32_t(__popc(alike)));
        }
      }
      __syncthreads();
#pragma unroll
      for (int i = 0; i < Together; ++i)
        if (i < rows) {
          const uint32_t n = room.count[i][t];
          if (n) atomicAdd(&tally(door().scores, room.of[i].row).scores[digit][t], n);
        }
      here.meet();
      if (warp < rows) {
        auto& of = room.of[warp];
        const uint4* const from = reinterpret_cast<const uint4*>(tally(door().scores, of.row).scores[digit]) + lane * 2;
        const uint4 a = __ldcg(from), b = __ldcg(from + 1);
        const uint32_t many[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w}, last = of.last, left = of.left;
        uint32_t mine = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) mine += many[k];
        uint32_t before = mine;
#pragma unroll
        for (int by = 1; by < 32; by *= 2) {
          const uint32_t other = __shfl_up_sync(~0u, before, by);
          if (lane >= by) before += other;
        }
        before -= mine;
        __syncwarp();
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          if (before < left && left <= before + many[k]) of.last = last | uint32_t(lane * 8 + k) << shift, of.left = left - before;
          before += many[k];
        }
      }
      __syncthreads();
    }

    // A thread has up to 32 keys beside each other. How many of them each row takes, and how many the threads before it have.
    uint32_t better[Together] = {}, same[Together] = {}, many[Together] = {}, before[Together];
#pragma unroll
    for (int i = 0; i < Together; ++i) {
      if (i < rows) {
        const uint32_t last = room.of[i].last;
        const int size = room.of[i].size, begin = room.of[i].first, each = (size + 255) / 256;
#pragma unroll 1
        for (int k = 0; k < each && t * each + k < size; ++k) {
          const uint32_t score = room.scores[begin + t * each + k];
          better[i] |= uint32_t(score < last) << k, same[i] |= uint32_t(score == last) << k;
        }
        many[i] = __popc(better[i]) + (__popc(same[i]) << 16);
      }
      before[i] = many[i];
#pragma unroll
      for (int by = 1; by < 32; by *= 2) {
        const uint32_t other = __shfl_up_sync(~0u, before[i], by);
        if (lane >= by) before[i] += other;
      }
      if (lane == 31) room.found[warp][i] = before[i];
      before[i] -= many[i];
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < Together; ++i) {
      uint32_t all = 0;
#pragma unroll
      for (int w = 0; w < BlockWarps; ++w) {
        const uint32_t n = room.found[w][i];
        all += n;
        if (w < warp) before[i] += n;
      }
      if (t == i && i < rows) tally(door().scores, room.of[i].row).found[here.block()] = all;
    }
    here.meet();
    if (warp < rows) {
      const uint32_t* const from = tally(door().scores, room.of[warp].row).found;
      uint32_t ahead = 0, equal = 0;
#pragma unroll
      for (int b = lane; b < Team; b += 32) {
        const uint32_t n = b < here.block() ? __ldcg(from + b) : 0u;
        ahead += n & 65535, equal += n >> 16;
      }
#pragma unroll
      for (int by = 16; by; by >>= 1) ahead += __shfl_xor_sync(~0u, ahead, by), equal += __shfl_xor_sync(~0u, equal, by);
      if (lane == 0) room.of[warp].better = ahead, room.of[warp].same = equal;
    }
    __syncthreads();
    // Of those that are as good as the last one the first in the text are taken.
#pragma unroll 1
    for (int i = 0; i < rows; ++i) {
      const auto& of = room.of[i];
      const uint32_t mine = i == 0 ? before[0] : i == 1 ? before[1] : i == 2 ? before[2] : before[3], ties = i == 0 ? same[0] : i == 1 ? same[1] : i == 2 ? same[2] : same[3];
      uint32_t bits = ties | (i == 0 ? better[0] : i == 1 ? better[1] : i == 2 ? better[2] : better[3]);
      uint32_t equal = of.same + (mine >> 16), out = of.better + (mine & 65535) + min(of.left, equal);
      const int first = here.block() * of.size, each = (of.size + 255) / 256;
      int* const to = rows::ints(door().picked) + size_t(of.row) * MostKeys;
#pragma unroll 1
      for (; bits; bits &= bits - 1) {
        const int k = __ffs(bits) - 1, at = first + t * each + k;
        if (ties >> k & 1 && equal++ >= of.left) continue;
        to[out++] = room.pages[of.sheet + at / 16 - first / 16] * 16 + at % 16;
      }
    }
    here.meet();
  }
}
}  // namespace honeypot::nano
