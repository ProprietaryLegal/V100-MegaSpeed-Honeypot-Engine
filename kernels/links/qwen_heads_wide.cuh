// SPDX-License-Identifier: Apache-2.0
// Wide one-card Qwen4 indexed attention + mixer for 1 to 64 rows (1..8 chats, FP16 and twelve-bit).
// Reads matrix [9856, 2048], last [2048, 4096], mix_down [256, 8192], and mix_up [8192, 256] ONCE
// across all rows of the round while preserving the exact reduction orders and bits of
// links/qwen_heads.cuh, links/qwen_choice.cuh, and links/qwen_mixer.cuh (C = 1).
#pragma once
#include <math_constants.h>

#include "qwen_choice.cuh"
#include "qwen_twelve.cuh"

namespace honeypot::qwen::heads_wide {

using mixer::as;
using D = heads::Dims<1>;  // KvHeads=2, Heads=16, Values=4096, Key=4096, Value=4608, Sign=5120, Gate=5248, Ask=9344, Columns=9856, All=1232
constexpr int MaxRows = 64, MaxEights = MaxRows / Rows;
constexpr int Line = Hidden / 8;  // 256 uint4s per hidden row
constexpr int ProjBlocksAll = D::All / 4;           // 308 blocks x 4 strips = 1232 strips (with index queries)
constexpr int ProjBlocksNear = (D::Ask / 8) / 4;    // 292 blocks x 4 strips = 1168 strips (near only)
constexpr int OutBlocks = Hidden / 16;              // 128 blocks x 16 cols = 2048
constexpr int ReadBlocks = 80;                      // persistent 80-block reader (1 block/SM, zero empty blocks)
constexpr int MixDowns = 64, MixCols = 128;
constexpr int MixInner = 256, MixQuarters = 16;
constexpr int MixUps = Hidden / 8;
constexpr int PageRows = 1 << 20;  // pages of a chat times its rows, over all chats: 64 rows over a cache of 262,144 words, 32 over one of 524,288. The door refuses more.
static_assert(D::All == ProjBlocksAll * 4 && (D::Ask / 8) == ProjBlocksNear * 4 && OutBlocks == 128);

// Up to 8 chats totaling 1..=64 rows (each chat 1..=8 rows, distinct slots).
struct WideGroups {
  int count;
  int16_t slots[Chats];
  uint8_t firsts[Chats + 1];
  uint8_t whose[MaxRows];
  __host__ __device__ __forceinline__ int slot(int chat) const { return int(slots[chat]); }
  __host__ __device__ __forceinline__ int first(int chat) const { return int(firsts[chat]); }
  __host__ __device__ __forceinline__ int chat(int row) const { return int(whose[row]); }
};

inline const char* take_wide(WideGroups& g, int all, int nslots, const int32_t* which, const int32_t* counts) {
  if (all < 1 || all > MaxRows) return "rows out of range";
  if (nslots < 1 || nslots > 64) return "slots out of range";
  int rows = 0;
  g = {};
  for (; g.count < Chats && counts[g.count]; ++g.count) {
    const int s = which[g.count], many = counts[g.count];
    if (many < 1 || many > Rows) return "more than eight rows of a chat";
    if (s < 0 || s >= nslots || rows + many > all) return "a chat that is not there";
    for (int i = 0; i < g.count; ++i)
      if (which[i] == s) return "a chat stands here twice";
    g.slots[g.count] = int16_t(s);
    for (int i = 0; i < many; ++i) g.whose[rows++] = uint8_t(g.count);
    g.firsts[g.count + 1] = uint8_t(rows);
  }
  return rows == all ? nullptr : "rows that belong to nobody";
}

// Per-chat span metadata matching heads::Lines.
struct WideLines {
  int chat, row, rows, first;
  __device__ __forceinline__ WideLines(const WideGroups& g, int chat, int first)
      : chat(chat), row(g.first(chat)), rows(g.first(chat + 1) - g.first(chat)), first(first) {}
  __device__ __forceinline__ int end() const { return first + rows; }
  __device__ __forceinline__ int pages() const { return (end() - 1) / heads::Leaf + 1; }
  __device__ __forceinline__ int whole(int r) const { return (first + r + 1) / heads::Group; }
  __device__ __forceinline__ int near() const { return min(rows, max(0, (heads::Chosen + 1) * heads::Group - 1 - first)); }
  __device__ __forceinline__ static int shares_at(int place) {
    return place < (heads::Chosen + 1) * heads::Group - 1 ? min(heads::Shares, place / heads::Leaf + 1) : heads::FarShares;
  }
  __device__ __forceinline__ int near_shares() const { return near() ? shares_at(first + near() - 1) : 0; }
  __device__ __forceinline__ int shares() const { return near_shares() + (near() < rows ? heads::FarShares : 0); }
};

// Lies where the narrow program has its work (One::heads), which is as large as the larger of the two.
struct alignas(256) HeadsWideWork {
  float lines[MaxRows][D::Columns];                                // 2,523,136 B
  half output[MaxRows][D::Values];                                 //   524,288 B
  float found_sums[Most][D::Heads][heads::FarShares][heads::Wide]; // 16,777,216 B (reused per <=16-row wave)
  float2 found_about[Most][D::Heads][heads::FarShares];            //   131,072 B
  int chat_first[Chats];                                           //        32 B
  int any_far;                                                     //         4 B
  int chat_task_base[Chats + 1];                                   //        36 B
  int pad[14];                                                     //        56 B
  unsigned counts[MaxRows][heads::Bins];                           //    65,536 B
  uint2 least[MaxRows];                                            //       512 B
  uint2 pages[Chats * heads::ChatPages<1>];                        // 2,097,152 B
  float scores[PageRows][heads::Fours];                            // 16,777,216 B, a chat's rows together, page by page
};
static_assert(sizeof(HeadsWideWork) == 38896384);

struct alignas(256) MixScratch {
  float parts[MaxRows][4][MixDowns][64];     // 4,194,304 B (256 B contiguous per (row, s, number))
  float sq[MaxRows][MixDowns];               //    16,384 B (written once per (row, number))
  float gain[MaxRows][4][MixDowns];          //    65,536 B (written once per (row, s, number))
  half inner[MaxRows][MixInner];             //    32,768 B
  float size[MaxRows][mixer::Streams];       //     1,024 B
  float out_gain[MaxRows][mixer::Streams];   //     1,024 B
  uint8_t pad[4753408 - 4194304 - 16384 - 65536 - 32768 - 1024 - 1024];
};
static_assert(sizeof(MixScratch) == 4753408);

// Exact same size (5,015,552 B) as WideWork so it reuses w.logits — ZERO extra VRAM!
struct alignas(256) HeadsMixWork {
  half sums[MaxRows][Hidden];  // 262,144 B
  MixScratch mix;              // 4,753,408 B
};
static_assert(sizeof(HeadsMixWork) == 5015552);

template <class Loader>
struct ArgsT {
  int rows;
  WideGroups chats;
  half* hidden;
  typename Loader::Source matrix;
  const half *qnorm, *knorm, *iqnorm, *iknorm;
  const char* letters;
  size_t stride;
  int first, places, angles, table;
  const half* past;
  half* history;
  half *keys, *values, *index;
  typename Loader::Source last;
  float* wide;
  const half* mix_norm;
  typename Loader::Source mix_down;
  typename Loader::Source mix_up;
  const half* mix_block;
  half* mixed;
  float* gains;
  HeadsWideWork* work;
  HeadsMixWork* mix_work;
};

struct AttnArgs {
  int rows;
  WideGroups chats;
  const half *qnorm, *knorm, *iqnorm, *iknorm;
  const char* letters;
  size_t stride;
  int first, places, angles, table;
  const half* past;
  half* history;
  half *keys, *values, *index;
  HeadsWideWork* work;

  template <class T>
  __device__ __forceinline__ const T* letter(int chat, int at) const {
    return reinterpret_cast<const T*>(letters + size_t(chats.slot(chat)) * stride + at);
  }
  __device__ __forceinline__ half* kv_at(half* base, int place, int kv) const { return base + (size_t(place) * D::KvHeads + kv) * heads::Wide; }
  __device__ __forceinline__ const half* kv_at(const half* base, int place, int kv) const { return base + (size_t(place) * D::KvHeads + kv) * heads::Wide; }
};

struct WaveArgs {
  AttnArgs a;
  int c_begin, c_end;
  int row_base, wave_rows;
};

struct MixInnerArgs {
  int rows;
  HeadsMixWork* mix_work;
  const half* mix_block;
};

__device__ __forceinline__ float2 pick_mine(const Tile& t, int group) {
  if (group == 0) return make_float2(t.v0, t.v1);
  if (group == 1) return make_float2(t.v2, t.v3);
  if (group == 2) return make_float2(t.v4, t.v5);
  return make_float2(t.v6, t.v7);
}

__device__ __forceinline__ void key_of_wide(const AttnArgs& a, const WideLines& c, int row, int kv, uint2 (&key)[2]) {
  const int lane = self() & 31;
  float4 x[2];
  const float* src = a.work->lines[c.row + row] + D::Key + kv * heads::Wide;
  x[0] = as<float4>(src)[lane];
  x[1] = as<float4>(src + 128)[lane];
  heads::settle(x, a.knorm, a.template letter<float>(c.chat, a.angles) + row * 128);
  key[0] = heads::halves(x[0]), key[1] = heads::halves(x[1]);
}

__device__ __forceinline__ void value_of_wide(const AttnArgs& a, const WideLines& c, int row, int kv, uint2 (&value)[2]) {
  const int lane = self() & 31;
  const float* src = a.work->lines[c.row + row] + D::Value + kv * heads::Wide;
  value[0] = heads::halves(as<float4>(src)[lane]);
  value[1] = heads::halves(as<float4>(src + 128)[lane]);
}

__device__ __forceinline__ uint2 raw_key_wide(const AttnArgs& a, const WideLines& c, int row, int back) {
  const int lane = self() & 31;
  const int word = c.first + row;
  if (back <= row) {
    const float4 v = as<float4>(a.work->lines[c.row + row - back] + D::Sign)[lane];
    return heads::halves(v);
  }
  return back <= word % heads::Group
             ? as<uint2>(a.past + (size_t(a.chats.slot(c.chat)) * (heads::Group - 1) + word % heads::Group - back) * heads::Narrow)[lane]
             : uint2{};
}

template <class Raw>
__device__ __forceinline__ uint2 index_key_wide(const AttnArgs& a, const WideLines& c, int row, const Raw& raw) {
  float4 x[1]{};
#pragma unroll
  for (int back = heads::Group - 1; back >= 0; --back) {
    const uint2 of = raw(back);
    const float2 low = as_floats(of.x), high = as_floats(of.y);
    x[0] = make_float4(x[0].x + low.x, x[0].y + low.y, x[0].z + high.x, x[0].w + high.y);
  }
  x[0] = times(x[0], .25f);
  heads::settle(x, a.iknorm, a.template letter<float>(c.chat, a.angles) + row * 128 + 64);
  return heads::halves(x[0]);
}

// ============================================================================
// Kernel 0: Prep chat_first[], chat_task_base[], any_far, and clear counts if far.
// Grid: 1 block x 256 threads.
// ============================================================================
__global__ void __launch_bounds__(256, 1) wide_heads_prep(const __grid_constant__ AttnArgs a) {
  const int t = threadIdx.x;
  __shared__ int s_any_far;
  if (t < 32) {
    bool far = false;
    int tasks = 0;
    if (t < a.chats.count) {
      const int f = *a.template letter<int>(t, a.first);
      a.work->chat_first[t] = f;
      const WideLines c(a.chats, t, f);
      far = c.near() < c.rows;
      tasks = c.shares() * 4;
    }
    int prefix = tasks;
#pragma unroll
    for (int d = 1; d < 8; d <<= 1) {
      const int v = __shfl_up_sync(~0u, prefix, d);
      if (t >= d) prefix += v;
    }
    if (t == 0) a.work->chat_task_base[0] = 0;
    if (t < a.chats.count) a.work->chat_task_base[t + 1] = prefix;
    const bool any = __any_sync(~0u, far);
    if (t == 0) {
      a.work->any_far = any ? 1 : 0;
      s_any_far = any ? 1 : 0;
    }
  }
  __syncthreads();
  if (s_any_far) {
    for (int i = t; i < MaxRows * heads::Bins / 4; i += 256)
      reinterpret_cast<uint4*>(a.work->counts)[i] = {};
  }
}

// ============================================================================
// Kernel 1: Wide Heads Projection [9856, 2048] (or [9344, 2048] if !any_far).
// Grid: 308 blocks (4 strips/block = 1232 strips), Block: 128 threads (4 warps).
// Templated on Eights = 2, 4, 8 with register prefetch of twelve-bit weights.
// ============================================================================
template <class Loader, int Eights>
__global__ void __launch_bounds__(128, 2) wide_heads_proj(const __grid_constant__ ArgsT<Loader> a) {
  if (!a.work->any_far && blockIdx.x >= ProjBlocksNear) return;

  constexpr int Lines = Eights * Rows;
  const int t = self(), lane = t & 31, warp = t >> 5;
  const int part = blockIdx.x * 4 + warp;  // 0..1231
  const int column = part * 8;
  const Seat seat(lane);
  const int eights = (a.rows + Rows - 1) >> 3;

  const int row_in_8 = seat.row + ((seat.group & 1) ? 2 : 0);
  const int pair_in_4 = ((lane >> 1) & 1) + ((seat.group & 2) ? 2 : 0);

  __shared__ struct {
    uint4 x[16][Lines];           // 4 KB (E=2), 8 KB (E=4), 16 KB (E=8)
    float2 tree[3][4][Lines][4];  // 6 KB (E=2), 12 KB (E=4), 24 KB (E=8)
  } sm;

  const typename Loader::Strip strip_base = Loader::strip(a.matrix, heads::source<1>(0, column));
  const uint4* const hx = as<uint4>(a.hidden);
  const int load_k = t & 15;
  const int load_r0 = t >> 4;  // 0..7

  uint4 nwa{}, nwb{}, nwc{};
  if constexpr (Loader::Scaled) {
    const uint4* const wu0 = Loader::next_unit(Loader::project_ptr(strip_base, 0, lane, seat), 0);
    nwa = __ldcs(wu0);
    nwb = __ldcs(wu0 + 32);
    nwc = __ldcs(wu0 + 64);
  }

#pragma unroll 1
  for (int kw = 0; kw < 8; ++kw) {
    Tile sum[Eights];
#pragma unroll
    for (int e = 0; e < Eights; ++e) sum[e].clear();

    const uint4* const w_kw = Loader::project_ptr(strip_base, kw, lane, seat);

#pragma unroll 1
    for (int u = 0; u < 2; ++u) {
      const int u_base = (kw * 2 + u) * 16;
      for (int r = load_r0; r < a.rows; r += 8)
        sm.x[load_k][r ^ (load_k & 7)] = __ldg(hx + r * Line + u_base + load_k);

      if constexpr (!Loader::Scaled) {
        const uint4* const wu = Loader::next_unit(w_kw, u);
        uint4 ww[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) ww[j] = __ldcs(wu + 4 * j);
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int col = 4 * j + seat.group;
#pragma unroll
          for (int e = 0; e < Eights; ++e) {
            if (e < eights) {
              const int r_in = min(e * Rows + seat.line, a.rows - 1);
              eight(sum[e], sm.x[col][r_in ^ (col & 7)], ww[j]);
            }
          }
        }
      } else {
        const uint4 wa = nwa, wb = nwb, wc = nwc;
        const int nkw = kw + u;
        const int nu = u ^ 1;
        if (nkw < 8) {
          const uint4* const nwu = Loader::next_unit(Loader::project_ptr(strip_base, nkw, lane, seat), nu);
          nwa = __ldcs(nwu);
          nwb = __ldcs(nwu + 32);
          nwc = __ldcs(nwu + 64);
        }
        __syncthreads();
        const auto step = [&](int j, uint4 ww) {
          const int col = 4 * j + seat.group;
#pragma unroll
          for (int e = 0; e < Eights; ++e) {
            if (e < eights) {
              const int r_in = min(e * Rows + seat.line, a.rows - 1);
              eight(sum[e], sm.x[col][r_in ^ (col & 7)], ww);
            }
          }
        };
        step(0, twelve::open(wa.x, wa.y, wa.z));
        step(1, twelve::open(wa.w, wb.x, wb.y));
        step(2, twelve::open(wb.z, wb.w, wc.x));
        step(3, twelve::open(wc.y, wc.z, wc.w));
      }
      __syncthreads();
    }

    const bool is_gate = column >= D::Gate && column < D::Ask;
    const float sc = Loader::scale_of(a.matrix);
#pragma unroll
    for (int e = 0; e < Eights; ++e) {
      if (e < eights) {
        add_groups(sum[e]);
        const float2 cur = pick_mine(sum[e], seat.group);
        const int gr = e * Rows + row_in_8;
        if ((kw & 1) == 0) {
          sm.tree[0][warp][gr][pair_in_4] = cur;
        } else {
          const float2 prev_p = sm.tree[0][warp][gr][pair_in_4];
          const float2 pair_s = make_float2(prev_p.x + cur.x, prev_p.y + cur.y);
          if ((kw & 3) == 1) {
            sm.tree[1][warp][gr][pair_in_4] = pair_s;
          } else {
            const float2 prev_q = sm.tree[1][warp][gr][pair_in_4];
            const float2 quad_s = make_float2(prev_q.x + pair_s.x, prev_q.y + pair_s.y);
            if (kw == 3) {
              sm.tree[2][warp][gr][pair_in_4] = quad_s;
            } else if (gr < a.rows) {
              const float2 prev_h = sm.tree[2][warp][gr][pair_in_4];
              float2 v = make_float2(prev_h.x + quad_s.x, prev_h.y + quad_s.y);
              if constexpr (Loader::Scaled) v = make_float2(v.x * sc, v.y * sc);
              if (is_gate) v = make_float2(sigmoid(v.x), sigmoid(v.y));
              *reinterpret_cast<float2*>(a.work->lines[gr] + column + pair_in_4 * 2) = v;
            }
          }
        }
      }
    }
  }
}

// ============================================================================
// Kernels 2a..2c: Far-context top-512 index selection ONCE for all 1..64 rows
// (fast-return if !any_far). Exact qwen_choice.cuh Order, scores, tie-breaking, and pages!
// ============================================================================
__global__ void __launch_bounds__(512, 1) wide_heads_score(const __grid_constant__ AttnArgs a) {
  if (!a.work->any_far) return;

  const int t = self(), lane = t & 31, warp = t >> 5;
  const Seat seat(lane);
  constexpr int Threads = 512, Blocks = 80;

  __shared__ heads::Scoring in;
  reinterpret_cast<uint4*>(in.counts)[t] = {};

  int scores_off = 0;
#pragma unroll 1
  for (int chat = 0; chat < a.chats.count; ++chat) {
    const WideLines c(a.chats, chat, a.work->chat_first[chat]);
    if (c.near() == c.rows) continue;

    const int near = c.near(), whole = c.end() / heads::Group, began = c.first / heads::Group;
    const int begin = (int(blockIdx.x) + Blocks - scores_off % Blocks) % Blocks;
    const int last = c.pages() - 1;

#pragma unroll 1
    for (int i = warp; i < Rows * heads::Asks; i += 2 * Rows) {
      const int row = i / heads::Asks, which = i % heads::Asks;
      if (row < near || row >= c.rows) continue;
      float4 x[1];
      x[0] = as<float4>(a.work->lines[c.row + row] + D::Ask + which * heads::Narrow)[lane];
      heads::settle(x, a.iqnorm, a.template letter<float>(c.chat, a.angles) + row * 128);
      reinterpret_cast<uint2*>(&in.asks[lane / 2][row / 2 * 8 + row % 2 * 2 + which % 2 + which / 2 * 4])[lane % 2] = heads::halves(x[0]);
    }
    if (warp < 2) {
      const int group = began + warp, row = group * heads::Group + heads::Group - 1 - c.first, number = group / heads::Fours;
      if (row < c.rows && (number - begin) % Blocks == 0)
        in.fresh[warp][lane] = index_key_wide(a, c, row, [&](int back) { return raw_key_wide(a, c, row, back); });
    }
    __syncthreads();

#pragma unroll 1
    for (int i = 2 * warp; begin + i * Blocks <= last; i += 4 * Rows) {
      const int page = begin + (i + seat.line / heads::Fours) * Blocks;
      const int group = min(page * heads::Fours + seat.line % heads::Fours, whole - 1);
      const int ended = group * heads::Group + heads::Group - 1 - c.first;
      const bool fresh = ended >= 0 && a.template letter<int>(c.chat, a.places)[ended] != -1;
      const uint4* const from =
          fresh ? as<uint4>(in.fresh[group - began])
                : as<uint4>(a.index + (size_t(a.template letter<int>(c.chat, a.table)[group / heads::Fours]) * heads::Fours + group % heads::Fours) * heads::Narrow);
      uint4 key[heads::Narrow / 32];
#pragma unroll
      for (int k = 0; k < heads::Narrow / 32; ++k) key[k] = from[seat.group + 4 * k];
#pragma unroll 1
      for (int e = 0; e < Rows / 2; ++e) {
        if (2 * e + 1 < near) continue;
        if (2 * e >= c.rows) break;
        __syncwarp();
        Tile sum;
        sum.clear();
#pragma unroll
        for (int k = 0; k < heads::Narrow / 32; ++k) eight(sum, key[k], in.asks[seat.group + 4 * k][e * 8 + seat.line]);
        add_groups(sum);
        if (lane & 12) continue;
        const int row = 2 * e + (lane & 2) / 2;
        const auto found = [&](int line, float p, float q, float r, float s) {
          const int number = begin + (i + line / heads::Fours) * Blocks;
          const int g = number * heads::Fours + line % heads::Fours;
          if (number > last || row < near || row >= c.rows) return;
          const auto pos = [](float v) { return fmaxf(v, 0.f); };
          const float sc = g < c.whole(row) ? 0.f + pos(p) + pos(q) + (pos(r) + pos(s)) : -1.f;
          a.work->scores[scores_off + number * c.rows + row][line % heads::Fours] = sc;
          if (sc >= 0.f) atomicAdd(&in.counts[row][heads::coarse(heads::order_of(sc, g))], 1u);
        };
        found(seat.row, sum.v0, sum.v1, sum.v4, sum.v5);
        found(seat.row + 2, sum.v2, sum.v3, sum.v6, sum.v7);
      }
    }
    __syncthreads();
#pragma unroll
    for (int i = t; i < Rows * heads::Bins; i += Threads) {
      const unsigned n = in.counts[i / heads::Bins][i % heads::Bins];
      if (n) atomicAdd(&a.work->counts[c.row + i / heads::Bins][i % heads::Bins], n), in.counts[i / heads::Bins][i % heads::Bins] = 0;
    }
    __syncthreads();
    scores_off += c.pages() * c.rows;
  }
}

// 1 block per row (<= 64 blocks x 256 threads): finds exact 512th Order `least[gr]`.
__global__ void __launch_bounds__(256, 2) wide_heads_narrow(const __grid_constant__ AttnArgs a) {
  if (!a.work->any_far) return;

  const int gr = blockIdx.x;
  const int chat = a.chats.chat(gr);
  const WideLines c(a.chats, chat, a.work->chat_first[chat]);
  const int row = gr - c.row;
  if (row < c.near()) return;

  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  int scores_off = 0;
  for (int ch = 0; ch < chat; ++ch) {
    const WideLines prev(a.chats, ch, a.work->chat_first[ch]);
    if (prev.near() < prev.rows) scores_off += prev.pages() * prev.rows;
  }
  const int npages = c.pages();

  __shared__ struct {
    unsigned counts[heads::Bins];
    uint2 close[heads::Close];
    unsigned close_n;
    heads::RangeT<1> range;
  } sm;

  sm.counts[t] = a.work->counts[gr][t];
  __syncthreads();

  const auto select_bin = [&](int level) {
    if (warp == 0) {
      int sum = 0;
#pragma unroll
      for (int i = 0; i < 8; ++i) sum += int(sm.counts[lane * 8 + i]);
      int above = sum;
#pragma unroll
      for (int far = 1; far < 32; far *= 2) {
        const int more = __shfl_down_sync(~0u, above, far);
        if (lane + far < 32) above += more;
      }
      const heads::RangeT<1> was = sm.range;
      above += (level ? was.above : 0) - sum;
      if (!lane) sm.range = {};
      __syncwarp();
      int bin = -1, beyond = 0;
#pragma unroll
      for (int i = 7; i >= 0; --i) {
        const int here = int(sm.counts[lane * 8 + i]);
        if (above < heads::Chosen && above + here >= heads::Chosen) bin = i, beyond = above;
        above += here;
      }
      if (bin >= 0) {
        heads::RangeT<1> r = heads::part_of(was, level, lane * 8 + bin);
        r.above = beyond;
        r.many[0] = int(sm.counts[lane * 8 + bin]);
        sm.range = r;
      }
    }
    __syncthreads();
  };

  select_bin(0);

#pragma unroll 1
  for (int level = 1; level < heads::Levels; ++level) {
    if (sm.range.many[0] <= heads::Close) break;
    sm.counts[t] = 0u;
    __syncthreads();
    const heads::RangeT<1> r = sm.range;
    const int sh = heads::finer(r);
    for (int idx = t; idx < npages * heads::Fours; idx += 256) {
      const int p = idx / heads::Fours, q = idx % heads::Fours;
      const float sc = a.work->scores[scores_off + p * c.rows + row][q];
      if (sc >= 0.f) {
        const heads::Order v = heads::order_of(sc, p * heads::Fours + q);
        if (v >= r.from && v < r.to) atomicAdd(&sm.counts[unsigned((v - r.from) >> sh) % heads::Bins], 1u);
      }
    }
    __syncthreads();
    select_bin(level);
  }

  if (t == 0) sm.close_n = 0u;
  __syncthreads();
  const heads::RangeT<1> r = sm.range;
  for (int idx = t; idx < npages * heads::Fours; idx += 256) {
    const int p = idx / heads::Fours, q = idx % heads::Fours;
    const float sc = a.work->scores[scores_off + p * c.rows + row][q];
    if (sc >= 0.f) {
      const heads::Order v = heads::order_of(sc, p * heads::Fours + q);
      if (v >= r.from && v < r.to) {
        const unsigned at = atomicAdd(&sm.close_n, 1u);
        if (at < heads::Close) sm.close[at] = make_uint2(unsigned(v), unsigned(v >> 32));
      }
    }
  }
  __syncthreads();

  const int all = min(int(sm.close_n), heads::Close);
  if (t < all) {
    const uint2 v = sm.close[t];
    const heads::Order ov = heads::order_of(v);
    int higher = r.above;
#pragma unroll 4
    for (int j = 0; j < all; ++j) higher += heads::order_of(sm.close[j]) > ov;
    if (higher == heads::Chosen - 1) a.work->least[gr] = v;
  }
}

__global__ void __launch_bounds__(512, 1) wide_heads_tell(const __grid_constant__ AttnArgs a) {
  if (!a.work->any_far) return;

  const int t = self();
  constexpr int Threads = 512, Blocks = 80;
  __shared__ uint2 least[MaxRows];
  if (t < a.rows) least[t] = a.work->least[t];
  __syncthreads();

  int pages_off = 0, scores_off = 0;
#pragma unroll 1
  for (int chat = 0; chat < a.chats.count; ++chat) {
    const WideLines c(a.chats, chat, a.work->chat_first[chat]);
    if (c.near() == c.rows) continue;
    const int near = c.near(), npages = c.pages();
    for (int page = int(blockIdx.x) * Threads + t; page < npages; page += Blocks * Threads) {
      unsigned long long told = 0x8080808080808080ull;
#pragma unroll 1
      for (int row = near; row < c.rows; ++row) {
        const float4 s = as<float4>(a.work->scores[scores_off + page * c.rows + row])[0];
        const heads::Order lo = heads::order_of(least[c.row + row]);
        const auto reads = [&](int which, float sc) { return unsigned(sc >= 0.f && heads::order_of(sc, page * heads::Fours + which) >= lo) << which; };
        unsigned four = reads(0, s.x) | reads(1, s.y) | reads(2, s.z) | reads(3, s.w);
        const int whole = c.whole(row);
        if (whole / heads::Fours == page && (c.first + row + 1) % heads::Group) four |= 1u << (whole % heads::Fours);
        told |= heads::Order(four) << (row * 8);
      }
      a.work->pages[pages_off + page] = make_uint2(unsigned(told), unsigned(told >> 32));
    }
    pages_off += npages, scores_off += npages * c.rows;
  }
}

// ============================================================================
// Kernel 3: Wide Heads Read (persistent 80-block reader, exact qwen_heads.cuh::read<1> math).
// Grid: dim3(ReadBlocks=80), Block: 512 threads, dynamic SMEM = sizeof(Reading).
// Processes ONLY active (chat, part, group) tasks in the wave — ZERO empty blocks!
// ============================================================================
__global__ void __launch_bounds__(512, 1) wide_heads_read(const __grid_constant__ WaveArgs w) {
  const AttnArgs& a = w.a;
  extern __shared__ uint4 read_room[];
  auto& in = *reinterpret_cast<heads::Reading*>(read_room);

  const int t = self(), lane = t & 31, warp = t >> 5;
  const Seat seat(lane);
  constexpr int Lists = heads::Reading::Lists, Threads = 512;

  const int task_begin = a.work->chat_task_base[w.c_begin];
  const int task_end = a.work->chat_task_base[w.c_end];

#pragma unroll 1
  for (int task = task_begin + int(blockIdx.x); task < task_end; task += ReadBlocks) {
    int chat = w.c_begin;
    while (chat + 1 < w.c_end && task >= a.work->chat_task_base[chat + 1]) ++chat;
    const int local_task = task - a.work->chat_task_base[chat];
    const int part = local_task >> 2;
    const int group = local_task & 3;
    const WideLines c(a.chats, chat, a.work->chat_first[chat]);

    const int kv = group / 2, h0 = group * heads::Heads;
    const bool far = part >= c.near_shares();
    const int share = far ? part - c.near_shares() : part, every = far ? heads::FarShares : heads::Shares;
    const int from = far ? c.near() : 0, rows = far ? c.rows - from : c.near();
    const int queries = rows * heads::Heads, eights = (queries + 7) / 8;
    const int last = c.first + from + rows - 1, pages = (last / heads::Leaf + every - share) / every;
    const auto cached = [&](int word) { return a.template letter<int>(c.chat, a.table)[word / heads::Leaf] * heads::Leaf + word % heads::Leaf; };

    int told = 0;
    if (far) {
      for (int ch = 0; ch < chat; ++ch) {
        const WideLines prev(a.chats, ch, a.work->chat_first[ch]);
        if (prev.near() < prev.rows) told += prev.pages();
      }
    }

    if (const int leaf = share + every * (t / 128); !far && leaf * heads::Leaf < c.first)
      heads::ask_for(a.kv_at(t / 64 % 2 ? a.values : a.keys, cached(leaf * heads::Leaf) + (t % 64) / 4, kv) + (t % 4) * 64);

    int groups = 0;
#pragma unroll 1
    for (int first = 0; first < pages; first += Threads) {
      const int own = first + t, page = share + every * own;
      uint2 taken{};
      if (far) {
        if (own < pages) taken = a.work->pages[told + page];
      } else if (own < pages) {
        const auto four = [&](int row) {
          unsigned all = 0;
#pragma unroll
          for (int i = 0; i < 4; ++i)
            if (row + i < rows) all |= ((1u << min(4, max(0, (c.first + row + i - page * heads::Leaf + heads::Group) / heads::Group))) - 1u) << 8 * i;
          return all;
        };
        taken = make_uint2(four(0), four(4));
      }
      const int many = __popc(heads::any_row(taken));
      int sum = many;
#pragma unroll
      for (int f = 1; f < 32; f *= 2) {
        const int more = __shfl_up_sync(~0u, sum, f);
        if (lane >= f) sum += more;
      }
      if (lane == 31) in.counts[warp] = sum;
      __syncthreads();
      int before = groups + sum - many;
#pragma unroll
      for (int i = 0; i < 2 * Rows; ++i) {
        const int n = in.counts[i];
        groups += n, before += i < warp ? n : 0;
      }
      if (own < pages) in.taken[own] = taken, in.before[own] = uint16_t(before);
      __syncthreads();
    }

    if (t < heads::Reading::Queries) in.high[t] = -CUDART_INF_F, in.mass[t] = 0;
    const int row = warp % Rows;
    if (row < rows) {
#pragma unroll 1
      for (int i = 0; i < 2; ++i) {
        const int head = warp / Rows * 2 + i;
        float4 x[2];
        const float* qsrc = a.work->lines[c.row + from + row] + (h0 + head) * heads::Wide;
        x[0] = as<float4>(qsrc)[lane];
        x[1] = as<float4>(qsrc + 128)[lane];
        heads::settle(x, a.qnorm, a.template letter<float>(c.chat, a.angles) + (from + row) * 128);
#pragma unroll
        for (int k = 0; k < 2; ++k)
          reinterpret_cast<uint2*>(&in.queries[lane / 2 + 16 * k][turned(row * heads::Heads + head, lane / 2)])[lane % 2] = heads::halves(x[k]);
      }
    }

    const auto own_words = [&](bool value) {
      const int before = c.first % heads::Group, word = warp - before;
      if (warp >= heads::Reading::Own) return;
      uint2 x[2]{};
      if (word < 0 || (word < c.rows && a.template letter<int>(c.chat, a.places)[word] == -1)) {
        const uint2* const there = as<uint2>(a.kv_at(value ? a.values : a.keys, cached(c.first + word), kv));
        x[0] = there[lane], x[1] = there[32 + lane];
      } else if (word < c.rows) {
        if (value) value_of_wide(a, c, word, kv, x);
        else key_of_wide(a, c, word, kv, x);
      }
      in.own[warp][lane] = x[0], in.own[warp][32 + lane] = x[1];
    };

    const int turns = (groups + Lists - 1) / Lists;
#pragma unroll 1
    for (int turn = turns > 1 ? -turns : 0; turn < turns; ++turn) {
      const int begin = (turn < 0 ? turn + turns : turn) * Lists, many = min(groups - begin, Lists);
      if (!t) in.own_too = 0;
      __syncthreads();
#pragma unroll 1
      for (int own = t; own < pages; own += Threads) {
        const uint2 taken = in.taken[own];
        const unsigned any = heads::any_row(taken);
        const int before = in.before[own] - begin;
#pragma unroll
        for (int i = 0; i < heads::Fours; ++i) {
          const int at = before + __popc(any & ((1u << i) - 1u));
          const int group_id = (share + every * own) * heads::Fours + i, late = group_id - c.first / heads::Group;
          if (!(any >> i & 1) || at < 0 || at >= Lists) continue;
          in.group[at] = group_id, in.readers[at] = heads::rows_of(taken, i), in.place[at] = late < 0 ? cached(group_id * heads::Group) : -1 - late;
          if (late >= 0) in.own_too = 1;
        }
      }
      __syncthreads();
      const bool own = in.own_too;
      if (own) own_words(false);
      __syncthreads();

      const auto word_at = [&](int list, int offset, bool value) {
        const int place = in.place[min(list, many - 1)];
        return place < 0 ? as<half>(in.own[(-1 - place) * heads::Group + offset]) : a.kv_at(value ? a.values : a.keys, place + offset, kv);
      };

      if (2 * warp < many) {
        constexpr int Quarter = heads::Wide / 8 / 4;
        const uint4* const from_k = as<uint4>(word_at(2 * warp + seat.line / heads::Group, seat.line % heads::Group, false)) + seat.group;
        uint4 key[Quarter];
#pragma unroll
        for (int i = 0; i < Quarter; ++i) key[i] = from_k[4 * i];
#pragma unroll 1
        for (int e = 0; e < heads::Reading::Queries / 8; ++e) {
          if (e >= eights) break;
          Tile sum;
          sum.clear();
#pragma unroll
          for (int i = 0; i < Quarter; ++i) eight(sum, in.queries[seat.group + 4 * i][e * 8 + turned(seat.line, seat.group)], key[i]);
          add_groups(sum);
          if (!(lane & 12)) {
            float2* const upper = reinterpret_cast<float2*>(in.scores[e * 8 + seat.row] + warp * 8) + (lane & 2) / 2;
            float2* const lower = upper + sizeof(in.scores[0]) / 4;
            upper[0] = make_float2(sum.v0, sum.v1), upper[2] = make_float2(sum.v4, sum.v5);
            lower[0] = make_float2(sum.v2, sum.v3), lower[2] = make_float2(sum.v6, sum.v7);
          }
          __syncwarp();
        }
      }
      __syncthreads();

#pragma unroll
      for (int query = warp; query < heads::Reading::Queries; query += 2 * Rows) {
        if (query >= queries) break;
        const int r = from + query / heads::Heads;
        const int seen = lane < many && (in.readers[lane] >> r & 1) ? c.first + r - in.group[lane] * heads::Group : -1;
        const float4 v = as<float4>(in.scores[query])[lane];
        const auto of = [&](int i, float val) { return i <= seen ? val * (1.f / 16) : -CUDART_INF_F; };
        const float4 sc = make_float4(of(0, v.x), of(1, v.y), of(2, v.z), of(3, v.w));
        const float high = fmaxf(in.high[query], warp_max(fmaxf(fmaxf(sc.x, sc.y), fmaxf(sc.z, sc.w))));
        const auto by = [&](float val) { return val == -CUDART_INF_F ? 0.f : expf(val - high); };
        const uint2 weight = heads::halves(make_float4(by(sc.x), by(sc.y), by(sc.z), by(sc.w)));
        reinterpret_cast<uint2*>(in.weights[query])[lane] = weight;
        const float2 low = as_floats(weight.x), rest = as_floats(weight.y);
        unsigned mass = unsigned(low.x * 0x1p24f) + unsigned(low.y * 0x1p24f) + unsigned(rest.x * 0x1p24f) + unsigned(rest.y * 0x1p24f);
#pragma unroll
        for (int f = 1; f < 32; f *= 2) mass += __shfl_xor_sync(~0u, mass, f);
        if (!lane) in.high[query] = high, in.mass[query] += turn < 0 ? 0 : mass;
      }
      if (turn < 0) continue;
      if (own) own_words(true);
      __syncthreads();

      constexpr int Ahead = 8, Each = heads::Wide / (2 * Rows);
#pragma unroll 1
      for (int first = 0; first < many; first += Ahead) {
        const int column = warp * Each + seat.group % 2 * 8;
        uint2 value[Ahead];
#pragma unroll
        for (int i = 0; i < Ahead; ++i) value[i] = as<uint2>(word_at(first + i, seat.line % heads::Group, true) + column)[seat.line / heads::Group];
#pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
          if (2 * pair >= eights) break;
          const int e = 2 * pair + seat.group / 2;
          float2* const upper = reinterpret_cast<float2*>(in.sums[e * 8 + seat.row] + column) + (lane & 2) / 2;
          float2* const lower = upper + sizeof(in.sums[0]) / 4;
          Tile sum;
          sum.clear();
          if (begin + first) sum = {upper[0].x, upper[0].y, lower[0].x, lower[0].y, upper[2].x, upper[2].y, lower[2].x, lower[2].y};
#pragma unroll
          for (int i = 0; i < Ahead; ++i) sum.add_row_row(as<uint2>(in.weights[e * 8 + seat.line])[first + i], value[i]);
          upper[0] = make_float2(sum.v0, sum.v1), upper[2] = make_float2(sum.v4, sum.v5);
          lower[0] = make_float2(sum.v2, sum.v3), lower[2] = make_float2(sum.v6, sum.v7);
        }
      }
      __syncthreads();
    }

    const int local_base = c.row - w.row_base;
#pragma unroll
    for (int i = t; i < heads::Reading::Queries * heads::Wide / 4; i += Threads) {
      const int query = i / (heads::Wide / 4), quad = i % (heads::Wide / 4), r = from + query / heads::Heads;
      if (query >= queries || share >= WideLines::shares_at(c.first + r)) continue;
      const float4 x = turns ? as<float4>(in.sums[query])[quad] : float4{};
      reinterpret_cast<float4*>(a.work->found_sums[local_base + r][h0 + query % heads::Heads][share])[quad] = x;
    }
    if (t < queries && share < WideLines::shares_at(c.first + from + t / heads::Heads))
      a.work->found_about[local_base + from + t / heads::Heads][h0 + t % heads::Heads][share] =
          make_float2(in.high[t], float(in.mass[t]) * 0x1p-24f);
    __syncthreads();
  }
}

// ============================================================================
// Kernel 4: Wide Heads Gather + Keep fused (exact qwen_heads.cuh::gather<1> & keep<1>).
// Grid: dim3(D::Heads + 1, wave_rows) = dim3(17, wave_rows), Block: 256 threads (8 warps).
// blockIdx.x < 16 gathers head; blockIdx.x == 16 writes KV cache, history, and index keys.
// ============================================================================
__global__ void __launch_bounds__(256, 2) wide_heads_gather(const __grid_constant__ WaveArgs w) {
  const AttnArgs& a = w.a;
  const int head = blockIdx.x;
  const int local_r = blockIdx.y;
  const int gr = w.row_base + local_r;
  const int chat = a.chats.chat(gr);
  const WideLines c(a.chats, chat, a.work->chat_first[chat]);
  const int t = self(), lane = t & 31, warp = t >> 5;

  __shared__ union {
    heads::Gathering gather;
    heads::Keeping keep;
  } sm;

  if (head == D::Heads) {
    const int row = gr - c.row;
    const int word = c.first + row, open = (word + 1) % heads::Group;
    const int place = a.template letter<int>(c.chat, a.places)[row];
    if (warp < 2 || warp >= 2 + heads::Group) {
      const int kv = warp >= 2 + heads::Group ? 1 : 0, is_v = warp & 1;
      uint2 x[2];
      if (is_v) value_of_wide(a, c, row, kv, x);
      else key_of_wide(a, c, row, kv, x);
      if (place >= 0) {
        uint2* const to = reinterpret_cast<uint2*>(a.kv_at(is_v ? a.values : a.keys, place, kv));
        to[lane] = x[0], to[32 + lane] = x[1];
      }
    } else {
      sm.keep.raw[warp - 2][lane] = raw_key_wide(a, c, row, warp - 2);
    }
    __syncthreads();
    if (warp < heads::Group - 1) {
      uint2* const to = reinterpret_cast<uint2*>(a.history + ((size_t(a.chats.slot(c.chat)) * Rows + row) * (heads::Group - 1) + warp) * heads::Narrow);
      to[lane] = warp < open && place != -2 ? sm.keep.raw[open - 1 - warp][lane] : uint2{};
    } else if (warp == heads::Group - 1 && !open && place >= 0) {
      reinterpret_cast<uint2*>(a.index + size_t(place / heads::Group) * heads::Narrow)[lane] =
          index_key_wide(a, c, row, [&](int back) { return sm.keep.raw[back][lane]; });
    }
    return;
  }

  const int place = c.first + gr - c.row;
  const int shares = WideLines::shares_at(place);
  const int quad = (warp & 1) * 32 + lane;
  constexpr int Each = heads::Shares / 4;

  float(*const sums)[heads::Wide] = a.work->found_sums[local_r][head];
  const float2* const about = a.work->found_about[local_r][head];

  float2 what[2]{};
#pragma unroll
  for (int i = 0; i < 2; ++i)
    if (i * heads::Shares + lane < shares) what[i] = about[i * heads::Shares + lane];
  const auto high = [&](int i) { return i * heads::Shares + lane < shares ? what[i].x : -CUDART_INF_F; };
  const float highest = warp_max(fmaxf(high(0), high(1)));
  float by[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) by[i] = i * heads::Shares + lane < shares ? expf(high(i) - highest) : 0.f;
  const float scale = 1.f / warp_sum(fmaf(by[0], what[0].y, by[1] * what[1].y));

  float4 open{};
  if (warp < 2) open = as<float4>(a.work->lines[gr] + D::Gate + head * heads::Wide)[quad];

  float4 sum{};
#pragma unroll 1
  for (int turn = 0; turn < 2; ++turn) {
    if (turn * heads::Shares >= shares) break;
    const int first = turn * heads::Shares + (warp >> 1) * Each;
    const float own = turn ? by[1] : by[0];
#pragma unroll
    for (int i = 0; i < Each; ++i) {
      if (first + i < shares) {
        const float weight = __shfl_sync(~0u, own, (warp >> 1) * Each + i);
        const float4 v = as<float4>(sums[first + i])[quad];
        sum = make_float4(fmaf(weight, v.x, sum.x), fmaf(weight, v.y, sum.y), fmaf(weight, v.z, sum.z), fmaf(weight, v.w, sum.w));
      }
    }
  }
  sm.gather.values[warp >> 1][quad] = sum;
  __syncthreads();

  if (warp < 2) {
    const float4 gate = times(open, scale);
    const float4 p = sm.gather.values[0][quad], q = sm.gather.values[1][quad], r = sm.gather.values[2][quad], s = sm.gather.values[3][quad];
    const auto all = [](float p, float q, float r, float s, float g) { return ((p + q) + (r + s)) * g; };
    sm.gather.out[quad] = heads::halves(make_float4(all(p.x, q.x, r.x, s.x, gate.x), all(p.y, q.y, r.y, s.y, gate.y),
                                                    all(p.z, q.z, r.z, s.z, gate.z), all(p.w, q.w, r.w, s.w, gate.w)));
    __syncwarp();
    if (lane < 16)
      *reinterpret_cast<uint4*>(a.work->output[gr] + head * heads::Wide + (warp * 16 + lane) * 8) = as<uint4>(sm.gather.out)[warp * 16 + lane];
  }
}

// ============================================================================
// Kernel 5: Wide Heads Output Projection `last` [2048, 4096] -> mix_work->sums[rows][2048].
// Grid: 128 blocks (16 output cols/block = 2 strips x 2 halves), Block: 128 threads (4 warps).
// Templated on Eights = 2, 4, 8 with register prefetch of twelve-bit weights.
// ============================================================================
template <class Loader, int Eights>
__global__ void __launch_bounds__(128, 2) wide_heads_out(const __grid_constant__ ArgsT<Loader> a) {
  constexpr int Lines = Eights * Rows;
  const int number = blockIdx.x;  // 0..127
  const int t = self(), lane = t & 31, warp = t >> 5;
  const Seat seat(lane);
  const int eights = (a.rows + Rows - 1) >> 3;
  const int s_strip = number * 2 + (warp >> 1);
  const int half_id = warp & 1;

  __shared__ union {
    uint4 seen[2][16][Lines];  // 8 KB (E=2), 16 KB (E=4), 32 KB (E=8)
    struct {
      Piece sums[16];          // 4,096 B (2 strips x 2 halves x 4 groups)
      half own[Rows][16];      //   256 B
    } out;
  } sm;

  Tile sum[Eights];
#pragma unroll
  for (int e = 0; e < Eights; ++e) sum[e].clear();

  const uint4* const out_ptr = as<uint4>(&a.work->output[0][0]);
  constexpr int OutLine = D::Values / 8;
  const int load_half = (t >> 4) & 1;
  const int load_k = t & 15;
  const int load_r0 = t >> 5;  // 0..3

  const uint4* w0 = nullptr;
  if constexpr (!Loader::Scaled) {
    w0 = as<uint4>(a.last + size_t(number * 16 + (warp >> 1) * 8 + seat.line) * D::Values + half_id * 512) + seat.group;
  } else {
    constexpr int UnitsPerHalf = 4, UnitsPerStrip = 32;
    w0 = a.last.codes + (size_t(s_strip) * UnitsPerStrip + half_id * UnitsPerHalf) * Loader::UnitWords + lane;
  }

  constexpr int UnitsPerChunk = 8;
  uint4 nwa{}, nwb{}, nwc{};
  if constexpr (Loader::Scaled) {
    nwa = __ldcs(w0);
    nwb = __ldcs(w0 + 32);
    nwc = __ldcs(w0 + 64);
  }

#pragma unroll 1
  for (int c = 0; c < 4; ++c) {
#pragma unroll 1
    for (int u = 0; u < 4; ++u) {
      const int col_u4_base = c * 128 + load_half * 64 + u * 16;
      for (int r = load_r0; r < a.rows; r += 4)
        sm.seen[load_half][load_k][r ^ (load_k & 7)] = __ldg(out_ptr + r * OutLine + col_u4_base + load_k);

      if constexpr (!Loader::Scaled) {
        const uint4* const wc = w0 + c * 128 + u * 16;
        uint4 ww[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) ww[j] = __ldcs(wc + 4 * j);
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int col = 4 * j + seat.group;
#pragma unroll
          for (int e = 0; e < Eights; ++e) {
            if (e < eights) {
              const int r_in = min(e * Rows + seat.line, a.rows - 1);
              eight(sum[e], sm.seen[half_id][col][r_in ^ (col & 7)], ww[j]);
            }
          }
        }
      } else {
        const uint4 wa = nwa, wb = nwb, wc = nwc;
        const int nc = u == 3 ? c + 1 : c;
        const int nu = u == 3 ? 0 : u + 1;
        if (nc < 4) {
          const uint4* const nwu = w0 + (nc * UnitsPerChunk + nu) * Loader::UnitWords;
          nwa = __ldcs(nwu);
          nwb = __ldcs(nwu + 32);
          nwc = __ldcs(nwu + 64);
        }
        __syncthreads();
        const auto step = [&](int j, uint4 ww) {
          const int col = 4 * j + seat.group;
#pragma unroll
          for (int e = 0; e < Eights; ++e) {
            if (e < eights) {
              const int r_in = min(e * Rows + seat.line, a.rows - 1);
              eight(sum[e], sm.seen[half_id][col][r_in ^ (col & 7)], ww);
            }
          }
        };
        step(0, twelve::open(wa.x, wa.y, wa.z));
        step(1, twelve::open(wa.w, wb.x, wb.y));
        step(2, twelve::open(wb.z, wb.w, wc.x));
        step(3, twelve::open(wc.y, wc.z, wc.w));
      }
      __syncthreads();
    }
  }

#pragma unroll
  for (int e = 0; e < Eights; ++e) {
    if (e < eights) {
      put_piece(sm.out.sums, warp * 4 + seat.group, sum[e]);
      __syncthreads();
      const int r_local = t >> 4, c_local = t & 15;
      const int row = e * Rows + r_local;
      if (row < a.rows) {
        float2 pair = all_of<8>(sm.out.sums, (c_local >> 3) * 8, r_local, (c_local & 7) >> 1);
        if constexpr (Loader::Scaled) {
          const float sc = Loader::scale_of(a.last);
          pair.x *= sc, pair.y *= sc;
        }
        sm.out.own[r_local][c_local] = __float2half_rn((c_local & 1) ? pair.y : pair.x);
      }
      __syncthreads();
      if (t < 16) {
        const int rl = t >> 1, c8 = t & 1;
        const int gr = e * Rows + rl;
        if (gr < a.rows)
          *reinterpret_cast<uint4*>(a.mix_work->sums[gr] + number * 16 + c8 * 8) = reinterpret_cast<const uint4*>(sm.out.own[rl])[c8];
      }
      __syncthreads();
    }
  }
}

// ============================================================================
// Kernels 6a..6c: Fast Coalesced Wide Mixer (C = 1, 1..64 rows, Half or Twelve).
// Exact qwen_mixer.cuh bit-for-bit order, coalesced parts[row][s][number][64],
// compact sq/gain (80 KB vs 524 KB), 256-blk inner, 2-eight batched barriers.
// ============================================================================
template <class Loader>
__global__ void __launch_bounds__(256, 2) wide_heads_mix_down(const __grid_constant__ ArgsT<Loader> a) {
  const int number = blockIdx.x;
  const int t = self(), lane = t & 31, warp = t >> 5;
  const int stream = number / 16, first = (number % 16) * MixCols, at = stream * Hidden + first;
  const Seat seat(lane);
  const int eights = (a.rows + Rows - 1) >> 3;

  __shared__ struct {
    Piece sums[2][32];
    uint4 in[MaxRows][MixCols / 8];
    float back[MaxRows];
  } sm;

  const auto w_of = [&](int s) { return Loader::template down_ptr<1>(a.mix_down, 0, s, warp, lane, seat, at, number); };
  typename Loader::ProjectHeld held;
  Loader::load_unit(held, w_of(0));

  const uint2 norm = as<uint2>(a.mix_norm + at)[lane];
  const float2 np = as_floats(norm.x), nq = as_floats(norm.y);
  const float4 lift = make_float4(np.x + 1.f, np.y + 1.f, nq.x + 1.f, nq.y + 1.f);
  const auto inject_of = [&](int s) {
    return a.mix_block ? as<uint2>(a.mix_block + size_t(s) * (mixer::Streams * Hidden) + at)[lane] : uint2{};
  };
  const auto unpack4 = [](uint2 g) {
    const float2 p = as_floats(g.x), q = as_floats(g.y);
    return make_float4(p.x, p.y, q.x, q.y);
  };
  float4 into = unpack4(inject_of(0));

  MixScratch& mx = a.mix_work->mix;
#pragma unroll 1
  for (int e = 0; e < eights; ++e) {
    const int row = e * Rows + warp;
    if (row < a.rows) {
      float4* const wide_ptr = reinterpret_cast<float4*>(a.wide + (row * mixer::Streams + stream) * Hidden + first) + lane;
      float4 v = __ldcg(wide_ptr);
      const float by = a.gains[row * mixer::Streams + stream];
      const uint2 got = *as<uint2>(&a.mix_work->sums[row][first + 4 * lane]);
      const float2 front = as_floats(got.x), rest = as_floats(got.y);
      v = make_float4(fmaf(by, front.x, v.x), fmaf(by, front.y, v.y), fmaf(by, rest.x, v.z), fmaf(by, rest.y, v.w));
      *wide_ptr = v;
      const float sq = warp_sum(dot(v, v));
      const int power = (int(__float_as_uint(sq) >> 23) - 127 - 7) >> 1;
      const float near = __uint_as_float(unsigned(127 - power) << 23);
      const float back = __uint_as_float(unsigned(127 + power) << 23);
      const half2 x = __floats2half2_rn(v.x * near * lift.x, v.y * near * lift.y);
      const half2 y = __floats2half2_rn(v.z * near * lift.z, v.w * near * lift.w);
      *(reinterpret_cast<uint2*>(sm.in[row] + turned_place(lane / 2, warp)) + (lane & 1)) = make_uint2(as_bits(x), as_bits(y));
      if (lane == 0) sm.back[row] = back, mx.sq[row][number] = sq;
    }
  }
  __syncthreads();

#pragma unroll 1
  for (int s = 0; s < 4; ++s) {
    if (s > 0) into = unpack4(inject_of(s));
    uint4 weights[4];
    if constexpr (!Loader::Scaled) {
#pragma unroll
      for (int i = 0; i < 4; ++i) weights[i] = held.v[i];
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) weights[i] = Loader::open_step(held, i);
    }
    if (s + 1 < 4) Loader::load_unit(held, w_of(s + 1));

#pragma unroll 1
    for (int eb = 0; eb < eights; eb += 2) {
      const int cnt = min(2, eights - eb);
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        if (k < cnt) {
          const int e = eb + k;
          const int row = e * Rows + warp;
          if (row < a.rows) {
            const uint2 xy = *(reinterpret_cast<const uint2*>(sm.in[row] + turned_place(lane / 2, warp)) + (lane & 1));
            const float2 p = as_floats(xy.x), q = as_floats(xy.y);
            const float gain_e = warp_sum(dot(make_float4(p.x, p.y, q.x, q.y), into)) * sm.back[row];
            if (lane == 0) mx.gain[row][s][number] = gain_e;
          }
          const int r_in = min(e * Rows + seat.line, a.rows - 1);
          const Fourths f(sm.in[r_in], seat.line, seat.group);
          Tile sum;
          sum.clear();
#pragma unroll
          for (int i = 0; i < 4; ++i) eight(sum, f[i], weights[i]);
          put_piece(sm.sums[k], warp * 4 + seat.group, sum);
        }
      }
      __syncthreads();
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        if (k < cnt) {
          const int row = (eb + k) * Rows + warp;
          if (row < a.rows) {
            const float2 y = all_of<4>(sm.sums[k], (lane >> 2) * 4, warp, lane & 3);
            const float sb = Loader::Scaled ? sm.back[row] * Loader::scale_of(a.mix_down) : sm.back[row];
            reinterpret_cast<float2*>(mx.parts[row][s][number])[lane] = make_float2(y.x * sb, y.y * sb);
          }
        }
      }
      __syncthreads();
    }
  }
}

__global__ void __launch_bounds__(256, 2) wide_heads_mix_inner(const __grid_constant__ MixInnerArgs a) {
  const int s = blockIdx.x, row = blockIdx.y;
  const int t = self();

  __shared__ struct {
    float parts[mixer::Streams][16][68];  // 17,408 B (+4 pad = 0 bank conflicts on column read)
    float sq[mixer::Streams][16];
    float gain[mixer::Streams][16];
    float sums[64][mixer::Streams];
    float size[mixer::Streams];
    float gain_sum[mixer::Streams];
  } sm;

  MixScratch& mx = a.mix_work->mix;
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    const int idx = m * 256 + t;
    const int num = idx >> 4, col4 = idx & 15;
    const float4 v = reinterpret_cast<const float4*>(mx.parts[row][s][num])[col4];
    float* const dst = sm.parts[num >> 4][num & 15] + col4 * 4;
    dst[0] = v.x, dst[1] = v.y, dst[2] = v.z, dst[3] = v.w;
  }
  if (t < MixDowns) {
    sm.sq[t >> 4][t & 15] = mx.sq[row][t];
    sm.gain[t >> 4][t & 15] = mx.gain[row][s][t];
  }
  __syncthreads();

  {
    const int stream = t >> 6, col = t & 63;
    float2 v[16]{};
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i].x = sm.parts[stream][i][col];
    sm.sums[col][stream] = mixer::tree(v, [](float2 f) { return f.x; });
  }
  if (t < mixer::Streams) {
    float2 v[16]{};
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = make_float2(sm.sq[t][i], sm.gain[t][i]);
    sm.size[t] = rsqrtf(mixer::tree(v, [](float2 f) { return f.x; }) / Hidden + 1e-6f);
    sm.gain_sum[t] = mixer::tree(v, [](float2 f) { return f.y; });
  }
  __syncthreads();

  if (t < 64) {
    const float4 size = *reinterpret_cast<const float4*>(sm.size);
    const float4 of = *reinterpret_cast<const float4*>(sm.sums[t]);
    const float y = .25f * fmaf(size.w, of.w, fmaf(size.z, of.z, fmaf(size.y, of.y, fmaf(size.x, of.x, 0.f))));
    mx.inner[row][s * 64 + t] = __float2half_rn(y / (1.f + expf(-y)));
    if (s == 0 && t < mixer::Streams) mx.size[row][t] = sm.size[t];
    if (a.mix_block && t == 0) {
      const float4 gs = *reinterpret_cast<const float4*>(sm.gain_sum);
      mx.out_gain[row][s] = fmaf(size.w, gs.w, fmaf(size.z, gs.z, fmaf(size.y, gs.y, fmaf(size.x, gs.x, 0.f))));
    }
  }
}

template <class Loader>
__global__ void __launch_bounds__(256, 2) wide_heads_mix_up(const __grid_constant__ ArgsT<Loader> a) {
  const int number = blockIdx.x, first = number * 8;
  const int t = self(), lane = t & 31, warp = t >> 5;
  const Seat seat(lane);
  const int eights = (a.rows + Rows - 1) >> 3;

  __shared__ struct {
    Piece sums[2][32];
    uint4 inner[2][Rows][MixInner / 8];
    half hidden[2][Rows][8];
  } sm;

  const uint4* const w = Loader::up_ptr(a.mix_up, first, warp, lane, seat);
  uint4 weights[4];
  if constexpr (!Loader::Scaled) {
#pragma unroll
    for (int i = 0; i < 4; ++i) weights[i] = __ldcs(w + 4 * i);
  } else {
    typename Loader::ProjectHeld held;
    Loader::load_unit(held, w);
#pragma unroll
    for (int i = 0; i < 4; ++i) weights[i] = Loader::open_step(held, i);
  }

  const int stream = lane >> 3, channel = lane & 7;
  const float norm_lift = 1.f + __half2float(a.mix_norm[stream * Hidden + first + channel]);
  MixScratch& mx = a.mix_work->mix;
  half* const out_hidden = a.mixed ? a.mixed : a.hidden;

#pragma unroll 1
  for (int eb = 0; eb < eights; eb += 2) {
    const int cnt = min(2, eights - eb);
    float own[2]{0.f, 0.f};
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      if (k < cnt) {
        const int row = (eb + k) * Rows + warp;
        if (row < a.rows) {
          sm.inner[k][warp][turned_place(lane, warp)] = as<uint4>(mx.inner[row])[lane];
          own[k] = __ldcg(&a.wide[(row * mixer::Streams + stream) * Hidden + first + channel]) * norm_lift * mx.size[row][stream];
        }
      }
    }
    __syncthreads();

#pragma unroll
    for (int k = 0; k < 2; ++k) {
      if (k < cnt) {
        const int e = eb + k;
        const int r_in = min(seat.line, a.rows - 1 - e * Rows);
        const Fourths f(sm.inner[k][r_in] + (warp & 1) * (MixInner / 16), r_in, seat.group);
        Tile sum;
        sum.clear();
#pragma unroll
        for (int i = 0; i < 4; ++i) eight(sum, f[i], weights[i]);
        put_piece(sm.sums[k], warp * 4 + seat.group, sum);
      }
    }
    __syncthreads();

#pragma unroll
    for (int k = 0; k < 2; ++k) {
      if (k < cnt) {
        const int row = (eb + k) * Rows + warp;
        if (row < a.rows) {
          const float2 pair = all_of<8>(sm.sums[k], stream * 8, warp, channel >> 1);
          float g = channel & 1 ? pair.y : pair.x;
          if constexpr (Loader::Scaled) g *= Loader::scale_of(a.mix_up);
          float v = own[k] / (1.f + expf(-g));
          v += __shfl_xor_sync(~0u, v, 8);
          v += __shfl_xor_sync(~0u, v, 16);
          if (lane < 8) sm.hidden[k][warp][channel] = __float2half_rn(.25f * v);
        }
      }
    }
    __syncthreads();

    if (warp == 0 && lane < cnt * Rows) {
      const int k = lane >> 3, rl = lane & 7;
      const int gr = (eb + k) * Rows + rl;
      if (gr < a.rows) *reinterpret_cast<uint4*>(out_hidden + gr * Hidden + first) = *reinterpret_cast<const uint4*>(sm.hidden[k][rl]);
    }
    if (number == 0 && warp == 0) {
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        if (k < cnt) {
          const int gr = (eb + k) * Rows + (lane >> 2);
          const int st = lane & 3;
          if (gr < a.rows) a.gains[gr * mixer::Streams + st] = a.mix_block ? 2.f / (1.f + expf(-.25f * mx.out_gain[gr][st])) : 0.f;
        }
      }
    }
    __syncthreads();
  }
}

}  // namespace honeypot::qwen::heads_wide
