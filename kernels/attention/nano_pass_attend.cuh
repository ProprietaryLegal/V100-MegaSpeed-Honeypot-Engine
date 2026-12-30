// SPDX-License-Identifier: Apache-2.0
// PLI Labs. A long prompt's attention by rows: the card that keeps a row makes all sixteen of its queries.
//
// Every row looks at up to 2,048 positions of its own, a kilobyte each. Eight neighbouring rows pick nearly the same ones, about 2,800 together on real text and not 16,384. So a block takes
// eight rows, 128 queries, and reads each position that any of them picked once. 128 positions are a window:
//
//   scores  128 queries by 128 keys, 256 numbers long: the tensor cores' best tile (common/tiles.cuh). A bit for each row says whether it picked the position.
//   weights the window's softmax against the highest score so far; what was added before shrinks when a higher one comes
//   values  the 128 x 128 weights by 256 numbers of each value
//
// Keys, then values, then the next window's keys go through the same two halves of the block's memory: while one step is multiplied the next is laid beside it, and the one behind that is on its way
// from the card's memory. A step is 16 KB of either kind.
#pragma once
#include "nano_pass_search.cuh"
#include "tiles.cuh"
#include <cfloat>

namespace honeypot::nano_pass {
constexpr int Queries = 16, Depth = 256;
constexpr int Rows = 8, Asked = Rows * Queries, Window = 128;
constexpr int Together = Rows * Best;  // places in a block's list

struct Attention {
  int own, first, pages, blocks;  // rows, the first one's number in the pass, pages a chat, blocks of this launch
  const int *where_at, *table, *picked;
  const half *queries, *cache;  // [own][16][256], [slots][640]
  int* lists;                   // [blocks][Together]
  half* output;                 // [own][16][256]
};

struct Shared {
  union {
    struct {
      uint4 room[2 * 1024];  // two steps
      half weights[Asked][Window];
    };
    uint4 map[4096];               // which rows picked a position, a byte for each of 65,536
    half out[Asked][Depth];
  };
  int slot[2][Window];             // of this window's positions and of the next one's
  unsigned char rows[2][Window];
  float shrink[Asked], mass[Asked], peak[Asked];  // of a query: by how much its sums shrink now, the sum of its weights, its best score
  int before[8];
};
static_assert(sizeof(Shared) < 68 * 1024);

// The positions that any row of the block picked, in order, each with a bit for every row that did. Gives their number.
__device__ __forceinline__ int gather(const Attention& a, Shared& s, int first, int rows, int* list) {
  constexpr int Threads = 256, Span = 65536, Mine = Span / 4 / Threads;  // words of the map a thread counts
  const int t = threadIdx.x;
  const Chat chat(a);
  const int begins = chat.begins + first, length = begins + rows;
  if (length <= 0) return 0;
  if (length <= Best) {
    for (int j = t; j < length; j += Threads) {
      int mask = 0;
#pragma unroll
      for (int r = 0; r < Rows; ++r) mask |= (r < rows && j <= begins + r) << r;
      list[j] = chat.slot(j) << 8 | mask;
    }
    return length;
  }
  int all = 0;
  auto* const map = reinterpret_cast<unsigned*>(s.map);
#pragma unroll 1
  for (int base = 0; base < length; base += Span) {
#pragma unroll
    for (int i = t; i < 4096; i += Threads) s.map[i] = uint4{};
    __syncthreads();
#pragma unroll 1
    for (int r = 0; r < rows; ++r) {
      const bool every = begins + r < Best;
      const int* const picked = a.picked + size_t(first + r) * Best;
#pragma unroll
      for (int j = t; j < Best; j += Threads) {
        const int position = (every ? (j <= begins + r ? j : -1) : picked[j]) - base;
        if (position >= 0 && position < Span) atomicOr(map + position / 4, 1u << (r + position % 4 * 8));
      }
    }
    __syncthreads();
    const auto any = [](unsigned w) { return ((w & 0x7f7f7f7fu) + 0x7f7f7f7fu | w) & 0x80808080u; };  // the top bit of each byte that is not zero
    int count = 0;
#pragma unroll 8
    for (int i = 0; i < Mine; ++i) count += __popc(any(map[t * Mine + i]));
    int at = count;
#pragma unroll
    for (int k = 1; k < 32; k *= 2) {
      const int left = __shfl_up_sync(~0u, at, k);
      if (t % 32 >= k) at += left;
    }
    if (t % 32 == 31) s.before[t / 32] = at;
    __syncthreads();
    int sum = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (w < t / 32) at += s.before[w];
      sum += s.before[w];
    }
    at += all - count;
#pragma unroll 1
    for (int i = 0; i < Mine; ++i) {
      const unsigned w = map[t * Mine + i];
      for (unsigned left = any(w); left; left &= left - 1) {
        const int shift = __ffs(left) - 8;
        list[at++] = chat.slot(base + 4 * (t * Mine + i) + shift / 8) << 8 | (w >> shift & 255);
      }
    }
    all += sum;
    __syncthreads();
  }
  return all;
}

// The thread's number and the block's, read anew. The sums under way take 192 of a thread's 255 registers; what is worked out from these two is kept only as long as it is used, and not for the
// whole of the kernel, as the compiler would have it.
__device__ __forceinline__ int me() {
  int t;
  asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t));
  return t;
}
__device__ __forceinline__ int my_block() {
  int b;
  asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(b));
  return b;
}

__global__ __launch_bounds__(256, 1) void attend(Attention a) {
  extern __shared__ __align__(16) char given[];
  Shared& s = *reinterpret_cast<Shared*>(given);
  constexpr int Steps = Depth / 32, Values = Window / 32, Side = 512, Turn = 1024;  // of `room`, sixteen bytes each
  const auto first_row = [&](int block) { return a.own * block / a.blocks; };
  int count;
  {
    const int b = my_block(), first = first_row(b);
    count = gather(a, s, first, first_row(b + 1) - first, a.lists + size_t(b) * Together);
  }
  __syncthreads();

  // A window's places and whose they are. Behind the last one stands the first again, picked by nobody.
  int entry = 0;
  const auto look_up = [&](int start) {
    const int t = me();
    const int* const list = a.lists + size_t(my_block()) * Together;
    if (t < Window && start < count) entry = start + t < count ? list[start + t] : list[start] & ~255;
  };
  const auto open_window = [&](int start) {
    const int t = me();
    if (t < Window && start < count) {
      s.slot[start / Window % 2][t] = entry >> 8;
      s.rows[start / Window % 2][t] = entry & 255;
    }
  };
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    look_up(i * Window);
    open_window(i * Window);
  }
  if (threadIdx.x < Asked) {
    s.peak[threadIdx.x] = -FLT_MAX;
    s.mass[threadIdx.x] = 0;
  }
  __syncthreads();

  // What is on its way from the card's memory: 32 numbers of the 128 queries and of the window's 128 keys, or 32 of its values.
  uint4 next[4];
  const auto ask_keys = [&](int start, int step) {
    if (start >= count) return;
    const int t = me(), line = t / 4, at = 32 * step + 8 * (t % 4), query = first_row(my_block()) * Queries + line;
    const int* const slot = s.slot[start / Window % 2] + column_of(line);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      next[i] = __ldg(reinterpret_cast<const uint4*>(a.queries + size_t(min(query + 64 * i, a.own * Queries - 1)) * Depth + at));
      next[2 + i] = __ldg(reinterpret_cast<const uint4*>(a.cache + size_t(slot[64 * i]) * Entry + at));
    }
  };
  const auto lay_keys = [&](int step) {
    const int t = me(), line = t / 4;
    uint4* const to = s.room + step % 2 * Turn + spot(line, t % 4);
#pragma unroll
    for (int i = 0; i < 4; ++i) to[i / 2 * Side + i % 2 * 256] = tiles::as_laid(line, next[i]);
  };
  const auto ask_values = [&](int start, int step) {
    const int t = me();
    const int* const slot = s.slot[start / Window % 2] + 32 * step + t / 32;
#pragma unroll
    for (int i = 0; i < 4; ++i) next[i] = __ldg(reinterpret_cast<const uint4*>(a.cache + size_t(slot[8 * i]) * Entry + Depth) + t % 32);
  };
  const auto lay_values = [&](int step) {
    const int t = me(), warp = t / 32;
    uint4* const to = s.room + step % 2 * Turn + 32 * warp + (t % 32 ^ warp % 2 * 4);
#pragma unroll
    for (int i = 0; i < 4; ++i) to[8 * 32 * i] = next[i];
  };

  Tile out[4][4];
#pragma unroll
  for (int i = 0; i < 16; ++i) out[i / 4][i % 4].clear();
  if (count) {
    ask_keys(0, 0);
    lay_keys(0);
    ask_keys(0, 1);
  }
  __syncthreads();
#pragma unroll 1
  for (int start = 0; start < count; start += Window) {
    // A warp has one row's queries by all keys of the window.
    Tile sum[2][4];
#pragma unroll
    for (int i = 0; i < 8; ++i) sum[i / 4][i % 4].clear();
    int query, key;
    {
      const int t = me();
      const Seat seat(t % 32);
      query = tiles::place(t / 32 * 16 + seat.line, 0);
      key = 2 * Side + tiles::place(8 * seat.group + seat.line, 0);
    }
#pragma unroll 1
    for (int step = 0; step < Steps; ++step) {
      const uint2* const now = reinterpret_cast<const uint2*>(s.room + step % 2 * Turn);
      if (step < Steps - 1)
        lay_keys(step + 1);
      else
        lay_values(0);
      if (step < Steps - 2)
        ask_keys(start, step + 2);
      else
        ask_values(start, step - (Steps - 2));
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const uint2 q[2] = {now[query ^ k], now[(query ^ k ^ 4) + 64]};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint2 v = now[(key ^ k) + 256 * j];
          sum[0][j].add_row_column(q[0], v);
          sum[1][j].add_row_column(q[1], v);
        }
      }
      __syncthreads();
    }
    lay_values(1);  // where the last keys lay: while the weights are made nothing is on its way, and the threads have their registers for them

    // Eight positions beside each other in each half of the window, four queries: whether this row picked them.
    {
      const int t = me(), warp = t / 32;
      const Seat seat(t % 32);
      const int side = start / Window % 2, beside = column_of(seat), own = 16 * warp + seat.row;
      const uint2* const whose = reinterpret_cast<const uint2*>(s.rows[side] + beside);
      uint4* const to = reinterpret_cast<uint4*>(s.weights) + 16 * own + (beside / 8 ^ (own >> 1 & 3));  // sixteen bytes each; a query two further on has them one place aside
      const int aside = seat.column & 2 ? -1 : 1;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int q = own + i / 2 * 8 + i % 2 * 2;
        Eight score[2];
        float top = -FLT_MAX;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          score[j] = i % 2 ? lower(sum[i / 2][2 * j], sum[i / 2][2 * j + 1]) : upper(sum[i / 2][2 * j], sum[i / 2][2 * j + 1]);
          const uint2 rows = whose[8 * j];
#pragma unroll
          for (int c = 0; c < 8; ++c) {
            float& v = score[j][c];
            v = ((c < 4 ? rows.x : rows.y) >> (8 * (c % 4) + warp)) & 1 ? v * (1.4426950408889634f / 16.f) : -FLT_MAX;
            top = fmaxf(top, v);
          }
        }
        const float peak = s.peak[q], high = fmaxf(peak, row_max(top));
        const float shrink = high > peak ? exp2_fast(peak - high) : 1.f;
        float added = 0;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
#pragma unroll
          for (int c = 0; c < 8; ++c) {
            float& v = score[j][c];
            v = v > -FLT_MAX ? exp2_fast(v - high) : 0.f;
            added += v;
          }
          const uint4 v = close(score[j]);
          to[(i % 2 ? 32 + aside : 0) + i / 2 * 128 + 8 * j] = own & 1 ? make_uint4(v.z, v.w, v.x, v.y) : v;
        }
        added = row_sum(added);
        if ((t & 14) == 0) {
          s.mass[q] = fmaf(s.mass[q], shrink, added);
          s.peak[q] = high;
          s.shrink[q] = shrink;
        }
      }
    }
    __syncthreads();

    // A warp has two rows' queries by half of a value.
    int weight, part;
    {
      const int t = me(), warp = t / 32;
      const Seat seat(t % 32);
      const float* const shrink = s.shrink + 32 * (warp % 4) + seat.row;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float up = shrink[8 * i], low = shrink[8 * i + 2];
#pragma unroll
        for (int j = 0; j < 4; ++j) out[i][j].scale(up, low);
      }
      weight = (32 * (warp % 4) + seat.line) * 32 + (seat.line & 7);
      part = seat.line % 4 * 64 + 32 * (warp / 4) + seat.line % 2 * 8 + 2 * seat.group + (t % 32 >> 4);  // odd rows of values lie turned by eight
    }
#pragma unroll 1
    for (int step = 0; step < Values; ++step) {
      const uint2* const now = reinterpret_cast<const uint2*>(s.room + step % 2 * Turn);
      if (step == 1 || step == 2) lay_values(step + 1);
      if (step == 3 && start + Window < count) lay_keys(0);
      if (step < 2)
        ask_values(start, step + 2);
      else
        ask_keys(start + Window, step - 2);
      // The window behind the next one takes this one's place when all of its values are on their way.
      if (step == 1) look_up(start + 2 * Window);
      if (step == 2) open_window(start + 2 * Window);
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        uint2 w[4], v[4];
        const uint2* const weights = reinterpret_cast<const uint2*>(s.weights) + 8 * step;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          w[i] = weights[i * 8 * 32 + (weight ^ k)];
          v[i] = now[256 * k + (part ^ i % 2 * 8) + i / 2 * 16];
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) out[i % 4][i / 4].add_row_row(w[i % 4], v[i / 4]);
      }
      __syncthreads();
    }
  }

  // A row's 256 numbers go through the block's memory, so that a thread stores sixteen bytes at a time.
  {
    const int t = me(), warp = t / 32;
    const Seat seat(t % 32);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int q = 32 * (warp % 4) + 8 * i + seat.row;
      const float up = s.mass[q] > 0 ? 1.f / s.mass[q] : 0.f, low = s.mass[q + 2] > 0 ? 1.f / s.mass[q + 2] : 0.f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const Tile& v = out[i][j];
        const int c = 128 * (warp / 4) + 32 * j + seat.column;
        const auto put = [&](int q, int c, float x, float y) { *reinterpret_cast<half2*>(s.out[q] + c) = __floats2half2_rn(x, y); };
        put(q, c, up * v.v0, up * v.v1);
        put(q, c + 4, up * v.v4, up * v.v5);
        put(q + 2, c, low * v.v2, low * v.v3);
        put(q + 2, c + 4, low * v.v6, low * v.v7);
      }
    }
  }
  __syncthreads();
  const int first = first_row(my_block()), rows = first_row(my_block() + 1) - first;
#pragma unroll
  for (int i = me(); i < Asked * Depth / 8; i += 256)
    if (i / (Queries * Depth / 8) < rows)
      reinterpret_cast<uint4*>(a.output + size_t(first) * Queries * Depth)[i] = reinterpret_cast<const uint4*>(s.out)[i];
}

// Blocks of up to eight rows, and as many as fill the last round of a V100's 80 processors.
inline int attention_blocks(int own) { return min(own, (own + Rows * 80 - 1) / (Rows * 80) * 80); }

}  // namespace honeypot::nano_pass
