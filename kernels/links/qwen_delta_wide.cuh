// SPDX-License-Identifier: Apache-2.0
// Wide twelve-bit state layer (9 to 64 rows, up to 8 chats) on one card:
// bit-exact with state_qwen_delta_twelve_one (narrow) across every output and TapeT<1>,
// using four-accumulator K-linear panel_twelve GEMMs (matching add_groups + 8-warp tree on matrix,
// linear 8-piece order on last/up, and local power scaling + 4-group/16-leaf tree on mix_down),
// reading every twelve-bit weight matrix once.
#pragma once
#include "qwen_delta.cuh"

namespace honeypot::qwen::delta_wide {

constexpr int WideMost = 64;
using D1 = delta::Dims<1>;
using Twelve = weights::Twelve;

struct WideGroups {
  int count;
  uint8_t slots[Chats];
  uint8_t firsts[Chats + 1];
  uint8_t whose[WideMost];

  __host__ __device__ __forceinline__ int slot(int chat) const { return slots[chat]; }
  __host__ __device__ __forceinline__ int first(int chat) const { return firsts[chat]; }
  __host__ __device__ __forceinline__ int chat(int row) const { return whose[row]; }
};

inline const char* take_wide(WideGroups& g, int all, int slots, const int32_t* which, const int32_t* counts) {
  if (all < 1 || all > WideMost) return "rows out of range";
  if (slots < 1 || slots > 64) return "slots out of range";
  g = {};
  int rows = 0;
  for (; g.count < Chats && counts[g.count]; ++g.count) {
    const int slot = which[g.count], many = counts[g.count];
    if (many < 0 || many > Rows) return "more than eight rows of a chat";
    if (slot < 0 || slot >= slots || rows + many > all) return "a chat that is not there";
    for (int i = 0; i < g.count; ++i)
      if (which[i] == slot) return "a chat stands here twice";
    g.slots[g.count] = uint8_t(slot);
    for (int i = 0; i < many; ++i) g.whose[rows++] = uint8_t(g.count);
    g.firsts[g.count + 1] = uint8_t(rows);
  }
  for (int i = g.count; i < Chats; ++i)
    if (counts[i]) return "rows behind empty chat";
  return rows == all ? nullptr : "rows that belong to nobody";
}

struct WideLine {
  int chat = 0, place;
  bool there;
  __device__ __forceinline__ WideLine(const WideGroups& g, int line) : there(line < delta::Past * g.count + g.first(g.count)) {
#pragma unroll
    for (int c = 1; c < Chats; ++c) chat += c < g.count && line >= delta::Past * c + g.first(c);
    place = line - delta::Past * chat - g.first(chat);
  }
  __device__ __forceinline__ static int of(const WideGroups& g, int row) { return delta::Past * (g.chat(row) + 1) + row; }
};

// Scratch layout shared across launches (4,734,976 bytes, matches doors.def).
// Region A [0 .. 2.0 MiB): delta.output (0.5 MiB) or stage.m (1.05 MiB).
// Region B [2.0 MiB .. 4.5 MiB): last_part[5] (2.5 MiB, K3 -> K4a) or partial[16] (1.0 MiB, K4b -> K4c).
struct alignas(256) WideWork {
  union {
    struct {
      union {
        float mixed[WideMost][D1::Mixed];     // K1 -> K2a: 2,097,152 B
        half output[WideMost][D1::Values];    // K2b -> K3:   524,288 B
      };
      float opened[WideMost][D1::Values];     // K1 -> K2b: 1,048,576 B
      float gates[2][WideMost][D1::Heads];    // K1 -> K2a:    16,384 B
      float found[WideMost][D1::Values];      // K2a -> K2b: 1,048,576 B
      float squares[WideMost][D1::Heads][32]; // K2a -> K2b:  262,144 B
    } delta;                                  // Total: 4,472,832 B
    struct {
      union {
        struct {
          half x_norm[WideMost][mixer::Streams * Hidden];       // K4a -> K4b: 1,048,576 B
          float back[WideMost][mixer::Downs];                   // K4a -> K4b:    16,384 B
          float gain_stream[WideMost][mixer::Streams][4];       // K4a -> K4c:     4,096 B
          float size[WideMost][mixer::Streams];                 // K4a -> K4c/d:   1,024 B
          half inner[WideMost][mixer::Inner];                   // K4c -> K4d:    32,768 B
        } m;                                                    // Total:      1,102,848 B
        uint8_t pad_a[2097152];                                 // 2.0 MiB
      };
      union {
        float last_part[5][WideMost][Hidden];                   // K3 -> K4a:  2,621,440 B (s0 + p4..p7)
        float partial[16][WideMost][mixer::Inner];              // K4b -> K4c: 1,048,576 B
      };
    } stage;                                                    // Total:      4,718,592 B
    uint8_t total_size[4734976];
  };
};
static_assert(sizeof(WideWork) == 4734976);

struct WideArgs {
  int rows;
  WideGroups chats;
  float scale[4];
  const half* hidden;
  const uint4* matrix;
  const half *conv, *decay, *bias, *norm;
  const unsigned* pending;
  float* states;
  const half* tails;
  char* tapes;
  size_t stride;
  const uint4* last;
  float* wide;
  const half* mix_norm;
  const uint4 *mix_down, *mix_up;
  const half* mix_block;
  half* mixed;
  float* gains;
  WideWork* work;

  __device__ __forceinline__ float* state_of(int chat) const { return states + size_t(chats.slot(chat)) * D1::Heads * delta::Wide * delta::Wide; }
  __device__ __forceinline__ const half* tail_of(int chat) const { return tails + size_t(chats.slot(chat)) * delta::Past * D1::Mixed; }
  __device__ __forceinline__ delta::TapeT<1>* tapes_of(int chat) const { return reinterpret_cast<delta::TapeT<1>*>(tapes + chats.slot(chat) * stride); }
  __device__ __forceinline__ unsigned pending_of(int chat) const { return pending[4 * chats.slot(chat)]; }
};

// Bank-conflict-free SMEM swizzle for [Lines][8] (K=64) of uint4.
__device__ __forceinline__ int panel_slot(int r, int k) {
  return ((k + 2 * r) ^ ((r >> 3) & 1)) & 7;
}

__device__ __forceinline__ Tile tile_add(const Tile& a, const Tile& b) {
  Tile r;
  r.v0 = a.v0 + b.v0;
  r.v1 = a.v1 + b.v1;
  r.v2 = a.v2 + b.v2;
  r.v3 = a.v3 + b.v3;
  r.v4 = a.v4 + b.v4;
  r.v5 = a.v5 + b.v5;
  r.v6 = a.v6 + b.v6;
  r.v7 = a.v7 + b.v7;
  return r;
}

__device__ __forceinline__ Tile tile_add4_tree(const Tile (&a)[4]) {
  return tile_add(tile_add(a[0], a[1]), tile_add(a[2], a[3]));
}

__device__ __forceinline__ Tile tile_add4_linear(const Tile (&a)[4]) {
  return tile_add(tile_add(tile_add(a[0], a[1]), a[2]), a[3]);
}

__device__ __forceinline__ Tile tile_scale(const Tile& a, float s) {
  Tile r;
  r.v0 = a.v0 * s;
  r.v1 = a.v1 * s;
  r.v2 = a.v2 * s;
  r.v3 = a.v3 * s;
  r.v4 = a.v4 * s;
  r.v5 = a.v5 * s;
  r.v6 = a.v6 * s;
  r.v7 = a.v7 * s;
  return r;
}

// ---------------------------------------------------------------------------
// Kernel 1: Bit-exact 4-accumulator Double-buffered K=64 panel_twelve Projection (12,352 x 2,048 12-bit, read once)
// + Conv + Tape Window + SiLU + Opened + Head Gates.
// Grid: 193 blocks (64 cols = 8 strips/blk).
// Block: BM=32 -> 256 threads (8 warps, 2 blks/SM); BM=48 -> 384 threads (12 warps, 1 blk/SM); BM=64 -> 512 threads (16 warps, 1 blk/SM).
// Exact narrow sum order: every 256 K (2 units), acc[0..3] combine as (a0+a1)+(a2+a3) [add_groups],
// then the 8 blocks w=0..7 combine in the exact 8-warp binary tree ((W0+W1)+(W2+W3))+((W4+W5)+(W6+W7)) * scale.
// ---------------------------------------------------------------------------
template <int BM>
struct alignas(256) PanelProj64Hall {
  static_assert(BM == 32 || BM == 48 || BM == 64);
  union {
    struct {
      uint4 x[2][BM][8];  // 8 KiB (BM=32), 12 KiB (BM=48), or 16 KiB (BM=64)
      uint4 w[2][64][8];  // 16 KiB
    } mul;
    half raw[delta::Past * Chats + WideMost][64];  // 11,264 B
    float gate_f[BM][64];                          // 8, 12, or 16 KiB
  };
};
static_assert(sizeof(PanelProj64Hall<32>) == 24576);
static_assert(sizeof(PanelProj64Hall<48>) == 28672);
static_assert(sizeof(PanelProj64Hall<64>) == 32768);

template <int BM>
__global__ void __launch_bounds__(BM * 8, BM == 32 ? 2 : 1)
wide_project_conv(const __grid_constant__ WideArgs a) {
  constexpr int Threads = BM * 8;  // 256 (BM=32), 384 (BM=48), or 512 (BM=64)
  extern __shared__ __align__(256) char smem[];
  auto& hall = *reinterpret_cast<PanelProj64Hall<BM>*>(smem);
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int wy = (warp >> 1) * 8, wx = (warp & 1) * 32;
  const Seat seat(lane);

  const int strip = warp & 7;
  const int u_off = warp >> 3;  // 0 for BM=32; 0..1 for BM=64; warp<8 loads for BM=48
  const uint4* const w_base = a.matrix + size_t(blockIdx.x * 8 + strip) * (Hidden / 128) * Twelve::UnitWords + lane;
  const uint4* const x_glob = as<uint4>(a.hidden);

  const int c_w = strip * 8 + seat.line;
  const int wc = wx + seat.group * 8 + seat.line;
  const int xr_k8 = t & 7, xr_r = t >> 3;
  const int xr_src = min(xr_r, a.rows - 1);

  const auto load_x_reg = [&](int half_k) -> uint4 {
    return x_glob[xr_src * (Hidden / 8) + half_k * 8 + xr_k8];
  };
  const auto store_x_smem = [&](int buf, uint4 v) {
    hall.mul.x[buf][xr_r][panel_slot(xr_r, xr_k8)] = v;
  };
  const auto store_w_half = [&](int buf, const Twelve::ProjectHeld& h, int j0) {
    const uint4 a0 = h.v[0], b0 = h.v[1], c0v = h.v[2];
    uint4 v0 = j0 == 0 ? twelve::open(a0.x, a0.y, a0.z) : twelve::open(b0.z, b0.w, c0v.x);
    uint4 v1 = j0 == 0 ? twelve::open(a0.w, b0.x, b0.y) : twelve::open(c0v.y, c0v.z, c0v.w);
    hall.mul.w[buf][c_w][panel_slot(c_w, seat.group)] = v0;
    hall.mul.w[buf][c_w][panel_slot(c_w, 4 + seat.group)] = v1;
  };

  const int r_mma = wy + seat.line;
  const auto mma_half = [&](int buf, Tile (&acc)[4]) {
#pragma unroll 4
    for (int k = 0; k < 8; ++k) {
      const uint4 b = hall.mul.w[buf][wc][panel_slot(wc, k)];
      const uint4 v = hall.mul.x[buf][r_mma][panel_slot(r_mma, k)];
      eight(acc[k & 3], v, b);
    }
  };

  Twelve::ProjectHeld held;
  uint4 xr;
  Tile tree_p, tree_q0, tree_q1;

  if constexpr (BM == 64) {
    // 16 warps: warps 0..7 own even unit (2*w), warps 8..15 own odd unit (2*w+1) -> 3..4 MMA halves of HBM hide!
    Twelve::load_unit(held, w_base + u_off * Twelve::UnitWords);
    xr = load_x_reg(0);
    store_x_smem(0, xr);
    if (u_off == 0) store_w_half(0, held, 0);
    __syncthreads();

#pragma unroll 1
    for (int w = 0; w < 8; ++w) {
      Tile acc[4];
#pragma unroll
      for (int g = 0; g < 4; ++g) acc[g].clear();

      if (u_off == 0) {
        store_w_half(1, held, 2);
        if (w + 1 < 8) Twelve::load_unit(held, w_base + (2 * (w + 1)) * Twelve::UnitWords);
      }
      xr = load_x_reg(w * 4 + 1);
      mma_half(0, acc);
      store_x_smem(1, xr);
      __syncthreads();

      if (u_off == 1) store_w_half(0, held, 0);
      xr = load_x_reg(w * 4 + 2);
      mma_half(1, acc);
      store_x_smem(0, xr);
      __syncthreads();

      if (u_off == 1) {
        store_w_half(1, held, 2);
        if (w + 1 < 8) Twelve::load_unit(held, w_base + (2 * (w + 1) + 1) * Twelve::UnitWords);
      }
      xr = load_x_reg(w * 4 + 3);
      mma_half(0, acc);
      store_x_smem(1, xr);
      __syncthreads();

      if (w + 1 < 8) xr = load_x_reg((w + 1) * 4);
      mma_half(1, acc);
      if (w + 1 < 8) {
        store_x_smem(0, xr);
        if (u_off == 0) store_w_half(0, held, 0);
        __syncthreads();
      }

      const Tile wg = tile_add4_tree(acc);
      if ((w & 1) == 0) tree_p = wg;
      else if (w == 1) tree_q0 = tile_add(tree_p, wg);
      else if (w == 3) tree_q0 = tile_add(tree_q0, tile_add(tree_p, wg));
      else if (w == 5) tree_q1 = tile_add(tree_p, wg);
      else tree_q0 = tile_add(tree_q0, tile_add(tree_q1, tile_add(tree_p, wg)));
    }
  } else {
    // BM == 32 (8 warps) or BM == 48 (12 warps, warps 0..7 load 8 strips): 2 units per 256-K block w=0..7.
    const bool loads_w = (BM == 32) || (warp < 8);
    if (loads_w) Twelve::load_unit(held, w_base);
    xr = load_x_reg(0);
    store_x_smem(0, xr);
    if (loads_w) store_w_half(0, held, 0);
    __syncthreads();

#pragma unroll 1
    for (int w = 0; w < 8; ++w) {
      Tile acc[4];
#pragma unroll
      for (int g = 0; g < 4; ++g) acc[g].clear();

#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int unit = w * 2 + sub;
        if (loads_w) {
          store_w_half(1, held, 2);
          if (unit + 1 < Hidden / 128) Twelve::load_unit(held, w_base + (unit + 1) * Twelve::UnitWords);
        }
        xr = load_x_reg(unit * 2 + 1);
        mma_half(0, acc);
        store_x_smem(1, xr);
        __syncthreads();

        if (unit + 1 < Hidden / 128) xr = load_x_reg((unit + 1) * 2);
        mma_half(1, acc);
        if (unit + 1 < Hidden / 128) {
          store_x_smem(0, xr);
          if (loads_w) store_w_half(0, held, 0);
          __syncthreads();
        }
      }

      const Tile wg = tile_add4_tree(acc);
      if ((w & 1) == 0) tree_p = wg;
      else if (w == 1) tree_q0 = tile_add(tree_p, wg);
      else if (w == 3) tree_q0 = tile_add(tree_q0, tile_add(tree_p, wg));
      else if (w == 5) tree_q1 = tile_add(tree_p, wg);
      else tree_q0 = tile_add(tree_q0, tile_add(tree_q1, tile_add(tree_p, wg)));
    }
  }

  const Tile v = tile_scale(tree_q0, a.scale[0]);
  const int col_base = blockIdx.x * 64;
  const int c_local = wx + seat.column;
  const int r = wy + seat.row;

  if (col_base < D1::Mixed) {
    __syncthreads();
    if (r < a.rows) {
      const int ln = WideLine::of(a.chats, r);
      *reinterpret_cast<half2*>(&hall.raw[ln][c_local]) = __floats2half2_rn(v.v0, v.v1);
      *reinterpret_cast<half2*>(&hall.raw[ln][c_local + 4]) = __floats2half2_rn(v.v4, v.v5);
    }
    if (r + 2 < a.rows) {
      const int ln = WideLine::of(a.chats, r + 2);
      *reinterpret_cast<half2*>(&hall.raw[ln][c_local]) = __floats2half2_rn(v.v2, v.v3);
      *reinterpret_cast<half2*>(&hall.raw[ln][c_local + 4]) = __floats2half2_rn(v.v6, v.v7);
    }
    const int total_lines = delta::Past * a.chats.count + a.rows;
    const int u8 = t & 7, line_step = t >> 3;
    const int part = blockIdx.x * 8 + u8;
    for (int line_i = line_step; line_i < total_lines; line_i += Threads / 8) {
      const WideLine wl(a.chats, line_i);
      if (wl.place < delta::Past) {
        const delta::Pending was(a.pending_of(wl.chat));
        const uint4* const from = as<uint4>(was.fresh ? a.tail_of(wl.chat) + wl.place * D1::Mixed
                                                      : a.tapes_of(wl.chat)[was.tape].window[0] + (was.rows + wl.place) * D1::Mixed);
        reinterpret_cast<uint4*>(hall.raw[line_i])[u8] = from[part];
      }
    }
    __syncthreads();
    for (int line_i = line_step; line_i < total_lines; line_i += Threads / 8) {
      const WideLine wl(a.chats, line_i);
      const delta::Pending was(a.pending_of(wl.chat));
      reinterpret_cast<uint4*>(a.tapes_of(wl.chat)[1 - was.tape].window[wl.place])[part] = reinterpret_cast<const uint4*>(hall.raw[line_i])[u8];
    }
    const int c = t & 63, r_step = t >> 6;
    const uint2 taps = as<uint2>(a.conv)[col_base + c];
    const float2 far = as_floats(taps.x), near = as_floats(taps.y);
    for (int row = r_step; row < a.rows; row += Threads / 64) {
      const int ln = WideLine::of(a.chats, row);
      const float cv = fmaf(__half2float(hall.raw[ln][c]), near.y,
                            fmaf(__half2float(hall.raw[ln - 1][c]), near.x,
                                 fmaf(__half2float(hall.raw[ln - 2][c]), far.y, __half2float(hall.raw[ln - 3][c]) * far.x)));
      a.work->delta.mixed[row][col_base + c] = __uint_as_float(shown(cv * sigmoid(cv)));
    }
    return;
  }

  if (col_base < D1::Mixed + D1::Values) {
    const int out_c = col_base - D1::Mixed + c_local;
    if (r < a.rows) {
      a.work->delta.opened[r][out_c + 0] = __uint_as_float(shown(sigmoid(v.v0)));
      a.work->delta.opened[r][out_c + 1] = __uint_as_float(shown(sigmoid(v.v1)));
      a.work->delta.opened[r][out_c + 4] = __uint_as_float(shown(sigmoid(v.v4)));
      a.work->delta.opened[r][out_c + 5] = __uint_as_float(shown(sigmoid(v.v5)));
    }
    if (r + 2 < a.rows) {
      a.work->delta.opened[r + 2][out_c + 0] = __uint_as_float(shown(sigmoid(v.v2)));
      a.work->delta.opened[r + 2][out_c + 1] = __uint_as_float(shown(sigmoid(v.v3)));
      a.work->delta.opened[r + 2][out_c + 4] = __uint_as_float(shown(sigmoid(v.v6)));
      a.work->delta.opened[r + 2][out_c + 5] = __uint_as_float(shown(sigmoid(v.v7)));
    }
    return;
  }

  // Block 192 only: compact gate epilogue via hall.gate_f.
  __syncthreads();
  if (r < a.rows) {
    hall.gate_f[r][c_local + 0] = v.v0;
    hall.gate_f[r][c_local + 1] = v.v1;
    hall.gate_f[r][c_local + 4] = v.v4;
    hall.gate_f[r][c_local + 5] = v.v5;
  }
  if (r + 2 < a.rows) {
    hall.gate_f[r + 2][c_local + 0] = v.v2;
    hall.gate_f[r + 2][c_local + 1] = v.v3;
    hall.gate_f[r + 2][c_local + 4] = v.v6;
    hall.gate_f[r + 2][c_local + 5] = v.v7;
  }
  __syncthreads();
  const int c = t & 63, r_step = t >> 6;
  const int stays = c >> 5, head = c & 31;
  const float bias_h = stays ? __half2float(a.bias[head]) : 0.f;
  const float exp_decay = stays ? expf(__half2float(a.decay[head])) : 0.f;
  for (int row = r_step; row < a.rows; row += Threads / 64) {
    const float val = hall.gate_f[row][c];
    float gate;
    if (stays) {
      const float from = val + bias_h;
      gate = expf(-exp_decay * (fmaxf(from, 0.f) + log1pf(expf(-fabsf(from)))));
    } else {
      gate = sigmoid(val);
    }
    a.work->delta.gates[stays][row][head] = __uint_as_float(shown(gate));
  }
}

// ---------------------------------------------------------------------------
// Kernel 2a: Parallel-over-chats Recurrence + bring_in + TapeT<1> writes (exact bit-for-bit with qwen_delta.cuh).
// Grid: dim3(128 parts, chats). Block: 512 threads.
// Overlay post.{queries, found} with state (which is dead once loaded into s[0..7]) so sizeof(WideSteps) <= 24 KiB
// -> 2 blocks/SM (32 warps/SM) fits inside Volta's 48 KiB default shared-memory carveout!
// ---------------------------------------------------------------------------
struct alignas(256) WideSteps {
  static constexpr int Columns = delta::Held::Columns;
  union {
    delta::Held state;  // 16,384 B (live until s[0..7] loaded)
    struct {
      float4 queries[Rows][delta::Wide / 4];  // 4,096 B
      float4 found[Rows][Columns / 4];        // 1,024 B
    } post;                                   // 5,120 B (live after s[0..7] loaded)
  };
  float4 keys[Rows][delta::Wide / 4];    // 4,096 B
  float4 values[Rows][Columns / 4];      // 1,024 B
  float2 gates[Rows];                    //    64 B
};
static_assert(sizeof(WideSteps) <= 24 << 10);

__global__ void __launch_bounds__(512, 2) wide_bear_recur(const __grid_constant__ WideArgs a) {
  constexpr int Columns = delta::Held::Columns;
  extern __shared__ __align__(256) char smem[];
  auto& in = *reinterpret_cast<WideSteps*>(smem);
  const int t = threadIdx.x, lane = t & 31, row = t >> 5;
  const int part = blockIdx.x, chat = blockIdx.y;
  const delta::Part<Columns> own(part);
  const int first = a.chats.first(chat), end = a.chats.first(chat + 1), chat_rows = end - first;
  const delta::Pending was(a.pending_of(chat));
  delta::TapeT<1>* const chat_tapes = a.tapes_of(chat);
  delta::TapeT<1>& tape = chat_tapes[1 - was.tape];
  const int f = t & 7, k0 = t >> 3, k1 = k0 + 64;

  float4* const sp = reinterpret_cast<float4*>(a.state_of(chat) + own.head * delta::Wide * delta::Wide + own.first);
  const float4 st0 = __ldcs(sp + k0 * (delta::Wide / 4) + f);
  const float4 st1 = __ldcs(sp + k1 * (delta::Wide / 4) + f);

  if (!was.fresh && was.rows) {
    in.state.four(k0, f) = st0;
    in.state.four(k1, f) = st1;
    __syncthreads();
    const delta::Stayed what(chat_tapes[was.tape], was.rows, own);
    delta::bring_in(in, in.state, what, was.rows);
    sp[k0 * (delta::Wide / 4) + f] = in.state.four(k0, f);
    sp[k1 * (delta::Wide / 4) + f] = in.state.four(k1, f);
  }

  float4 q_reg = make_float4(0.f, 0.f, 0.f, 0.f);
  if (row < chat_rows) {
    const int g_row = first + row;
    q_reg = as<float4>(a.work->delta.mixed[g_row] + own.key)[lane];
    float4 keys = as<float4>(a.work->delta.mixed[g_row] + D1::Keys + own.key)[lane];
    const float v = lane < Columns ? a.work->delta.mixed[g_row][2 * D1::Keys + own.value + lane] : 0.f;
    const float comes = !lane ? a.work->delta.gates[0][g_row][own.head] : 0.f;
    const float stays = !lane ? a.work->delta.gates[1][g_row][own.head] : 0.f;
    q_reg = times(q_reg, rsqrtf(delta::squares(q_reg) + 1e-6f));
    keys = times(keys, rsqrtf(delta::squares(keys) + 1e-6f));
    in.keys[row][delta::apart(lane)] = keys;
    if (lane < Columns) reinterpret_cast<float*>(in.values[row])[lane] = v;
    if (!lane) in.gates[row] = make_float2(stays, comes);
    if (own.value % (2 * delta::Wide) == 0) reinterpret_cast<float4*>(tape.keys[row] + own.key)[lane] = keys;
    if (own.first == 0 && !lane) tape.stays[row][own.head] = stays;
  }
  if (was.fresh || !was.rows) {
    in.state.four(k0, f) = st0;
    in.state.four(k1, f) = st1;
  }
  __syncthreads();

  const delta::Place place;
  const int ones = place.eights, twos = ones + delta::Wide / 8;
  float s[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) s[j] = place.of(in.state, j);
  __syncthreads();

  // in.state is now dead: write normalized queries into the overlaid in.post.queries!
  if (row < chat_rows) in.post.queries[row][delta::apart(lane)] = q_reg;
  __syncthreads();

  const auto over_keys = [&](float4 x, float4 y) {
    return fmaf(s[3], x.w, fmaf(s[2], x.z, fmaf(s[1], x.y, s[0] * x.x))) + fmaf(s[7], y.w, fmaf(s[6], y.z, fmaf(s[5], y.y, s[4] * y.x)));
  };
  float4 k = in.keys[0][ones], l = in.keys[0][twos];
  float sum = over_keys(k, l);
#pragma unroll
  for (int far = 1; far < 16; far *= 2) sum += __shfl_xor_sync(~0u, sum, far);
#pragma unroll 1
  for (int r = 0; r < chat_rows; ++r) {
    const int then = min(r + 1, chat_rows - 1);
    const float4 m = in.keys[then][ones], n = in.keys[then][twos], q = in.post.queries[r][ones], p = in.post.queries[r][twos];
    const float2 gate = in.gates[r];
    const float rise = fmaf(-gate.x, sum, place.of(in.values[r])) * gate.y;
    delta::take_in(s, k, l, rise, gate.x);
    float found = over_keys(q, p);
    sum = over_keys(m, n);
#pragma unroll
    for (int far = 1; far < 16; far *= 2) sum += __shfl_xor_sync(~0u, sum, far), found += __shfl_xor_sync(~0u, found, far);
    if (!place.eights) {
      place.of(in.post.found[r]) = found * rsqrtf(float(delta::Wide));
      place.of(in.values[r]) = rise;
    }
    k = m, l = n;
  }
  __syncthreads();

  if (row < chat_rows && lane < Columns / 4) {
    const int g_row = first + row;
    const float4 fv = in.post.found[row][lane];
    reinterpret_cast<float4*>(tape.rises[row] + own.value)[lane] = in.values[row][lane];
    reinterpret_cast<float4*>(a.work->delta.found[g_row] + own.value)[lane] = fv;
    a.work->delta.squares[g_row][own.head][own.first / 4 + lane] = dot(fv, fv);
  }
}

// ---------------------------------------------------------------------------
// Kernel 2b: Per-head RMSNorm + opened gate -> work->delta.output[rows][4096] (FP16).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 4) wide_bear_norm(const __grid_constant__ WideArgs a) {
  const int row = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int head = blockIdx.y * 8 + warp;
  const float sq = a.work->delta.squares[row][head][lane];
  const float size = rsqrtf(warp_sum(sq) / delta::Wide + 1e-6f);
  const int base = head * delta::Wide;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int col = q * 32 + lane;
    const float f = a.work->delta.found[row][base + col];
    const float n = __half2float(a.norm[col]);
    const float o = a.work->delta.opened[row][base + col];
    a.work->delta.output[row][base + col] = __float2half_rn(f * size * n * o);
  }
}

// ---------------------------------------------------------------------------
// Kernel 3: Bit-exact 4-accumulator Last Matrix [rows, 4096] x [2048, 4096]^T (12-bit, 12.58 MB).
// Grid: dim3(64 col_tiles_of_32, 2 halves_h) = 128 blocks.
// Block: BM=32 -> 128 thr (4 blks/SM); BM=48 -> 192 thr (2 blks/SM); BM=64 -> 256 thr (2 blks/SM, u_off splits 2 units!).
// ---------------------------------------------------------------------------
template <int BM>
struct alignas(256) Panel32Hall {
  uint4 x[2][BM][8];  // 8, 12, or 16 KiB
  uint4 w[2][32][8];  // 8 KiB
};
static_assert(sizeof(Panel32Hall<32>) == 16384);
static_assert(sizeof(Panel32Hall<48>) == 20480);
static_assert(sizeof(Panel32Hall<64>) == 24576);

template <int BM>
__global__ void __launch_bounds__(BM * 4, BM == 32 ? 4 : 2) wide_last(const __grid_constant__ WideArgs a) {
  constexpr int Threads = BM * 4;  // 128 (BM=32), 192 (BM=48), or 256 (BM=64)
  extern __shared__ __align__(256) char smem[];
  auto& hall = *reinterpret_cast<Panel32Hall<BM>*>(smem);
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int wy = warp * 8;
  const Seat seat(lane);
  const int col_blk = blockIdx.x, k_blk = blockIdx.y;  // 64 col tiles x 2 halves
  constexpr int TotalUnits = D1::Values / 128;         // 32

  const int strip = warp & 3;
  const int u_off = warp >> 2;
  const uint4* const w_base = a.last + size_t(col_blk * 4 + strip) * TotalUnits * Twelve::UnitWords + lane;
  const uint4* const x_glob = as<uint4>(a.work->delta.output[0]);
  const int c_w = strip * 8 + seat.line;
  const int wc = seat.group * 8 + seat.line;

  const auto unit_of = [k_blk](int idx) { return ((idx >> 2) * 8) + k_blk * 4 + (idx & 3); };

  const auto load_x_regs = [&](uint4 (&xr)[2], int half_k) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = i * Threads + t;
      const int k8 = idx & 7;
      const int r = min(idx >> 3, a.rows - 1);
      xr[i] = x_glob[r * (D1::Values / 8) + half_k * 8 + k8];
    }
  };
  const auto store_x_smem = [&](int buf, const uint4 (&xr)[2]) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = i * Threads + t;
      const int k8 = idx & 7;
      const int r = idx >> 3;
      hall.x[buf][r][panel_slot(r, k8)] = xr[i];
    }
  };
  const auto store_w_half = [&](int buf, const Twelve::ProjectHeld& h, int j0) {
    const uint4 a0 = h.v[0], b0 = h.v[1], c0v = h.v[2];
    uint4 v0 = j0 == 0 ? twelve::open(a0.x, a0.y, a0.z) : twelve::open(b0.z, b0.w, c0v.x);
    uint4 v1 = j0 == 0 ? twelve::open(a0.w, b0.x, b0.y) : twelve::open(c0v.y, c0v.z, c0v.w);
    hall.w[buf][c_w][panel_slot(c_w, seat.group)] = v0;
    hall.w[buf][c_w][panel_slot(c_w, 4 + seat.group)] = v1;
  };

  const int r_mma = wy + seat.line;
  Tile acc[4];
#pragma unroll
  for (int g = 0; g < 4; ++g) acc[g].clear();

  const auto mma_half = [&](int buf) {
#pragma unroll 4
    for (int k = 0; k < 8; ++k) {
      const uint4 b = hall.w[buf][wc][panel_slot(wc, k)];
      const uint4 v = hall.x[buf][r_mma][panel_slot(r_mma, k)];
      eight(acc[k & 3], v, b);
    }
  };

  Twelve::ProjectHeld held;
  uint4 xr[2];

  if constexpr (BM == 64) {
    Twelve::load_unit(held, w_base + unit_of(u_off) * Twelve::UnitWords);
    load_x_regs(xr, unit_of(0) * 2);
    store_x_smem(0, xr);
    if (u_off == 0) store_w_half(0, held, 0);
    __syncthreads();

#pragma unroll 1
    for (int p = 0; p < 8; ++p) {
      const int u0 = unit_of(2 * p), u1 = unit_of(2 * p + 1);
      if (u_off == 0) {
        store_w_half(1, held, 2);
        if (p + 1 < 8) Twelve::load_unit(held, w_base + unit_of(2 * (p + 1)) * Twelve::UnitWords);
      }
      load_x_regs(xr, u0 * 2 + 1);
      mma_half(0);
      store_x_smem(1, xr);
      __syncthreads();

      if (u_off == 1) store_w_half(0, held, 0);
      load_x_regs(xr, u1 * 2);
      mma_half(1);
      store_x_smem(0, xr);
      __syncthreads();

      if (u_off == 1) {
        store_w_half(1, held, 2);
        if (p + 1 < 8) Twelve::load_unit(held, w_base + unit_of(2 * (p + 1) + 1) * Twelve::UnitWords);
      }
      load_x_regs(xr, u1 * 2 + 1);
      mma_half(0);
      store_x_smem(1, xr);
      __syncthreads();

      if (p + 1 < 8) load_x_regs(xr, unit_of(2 * (p + 1)) * 2);
      mma_half(1);
      if (p + 1 < 8) {
        store_x_smem(0, xr);
        if (u_off == 0) store_w_half(0, held, 0);
        __syncthreads();
      }
    }
  } else {
    const bool loads_w = (BM == 32) || (warp < 4);
    if (loads_w) Twelve::load_unit(held, w_base + unit_of(0) * Twelve::UnitWords);
    load_x_regs(xr, unit_of(0) * 2);
    store_x_smem(0, xr);
    if (loads_w) store_w_half(0, held, 0);
    __syncthreads();

#pragma unroll 1
    for (int idx = 0; idx < 16; ++idx) {
      const int u = unit_of(idx);
      if (loads_w) {
        store_w_half(1, held, 2);
        if (idx + 1 < 16) Twelve::load_unit(held, w_base + unit_of(idx + 1) * Twelve::UnitWords);
      }
      load_x_regs(xr, u * 2 + 1);
      mma_half(0);
      store_x_smem(1, xr);
      __syncthreads();

      if (idx + 1 < 16) load_x_regs(xr, unit_of(idx + 1) * 2);
      mma_half(1);
      if (idx + 1 < 16) {
        store_x_smem(0, xr);
        if (loads_w) store_w_half(0, held, 0);
        __syncthreads();
      }
    }
  }

  const int c_out = col_blk * 32 + seat.column;
  const int r = wy + seat.row;
  const auto store_tile = [&](int slot, const Tile& v) {
    if (r < a.rows) {
      a.work->stage.last_part[slot][r][c_out + 0] = v.v0;
      a.work->stage.last_part[slot][r][c_out + 1] = v.v1;
      a.work->stage.last_part[slot][r][c_out + 4] = v.v4;
      a.work->stage.last_part[slot][r][c_out + 5] = v.v5;
    }
    if (r + 2 < a.rows) {
      a.work->stage.last_part[slot][r + 2][c_out + 0] = v.v2;
      a.work->stage.last_part[slot][r + 2][c_out + 1] = v.v3;
      a.work->stage.last_part[slot][r + 2][c_out + 4] = v.v6;
      a.work->stage.last_part[slot][r + 2][c_out + 5] = v.v7;
    }
  };
  if (k_blk == 0) {
    store_tile(0, tile_add4_linear(acc));
  } else {
#pragma unroll
    for (int g = 0; g < 4; ++g) store_tile(1 + g, acc[g]);
  }
}

// ---------------------------------------------------------------------------
// Kernel 4a: Bit-exact Last reduce + Inject + Per-128-col power scaling + RMSNorm + block gain + 16-leaf tree.
// Grid: dim3(rows, 4). Block: 512 threads (16 warps = 16 128-col blocks of the stream!).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(512, 2) wide_mix_norm(const __grid_constant__ WideArgs a) {
  const int row = blockIdx.x, stream = blockIdx.y;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int number = stream * 16 + warp;
  const int col4 = warp * 32 + lane;
  const float by = a.gains[row * mixer::Streams + stream];
  const float scale_last = a.scale[1];

  float4* const wide_p = reinterpret_cast<float4*>(a.wide + (row * mixer::Streams + stream) * Hidden);
  const uint2* const norm_p = as<uint2>(a.mix_norm + stream * Hidden);

  const float4 p0 = as<float4>(a.work->stage.last_part[0][row])[col4];
  const float4 p1 = as<float4>(a.work->stage.last_part[1][row])[col4];
  const float4 p2 = as<float4>(a.work->stage.last_part[2][row])[col4];
  const float4 p3 = as<float4>(a.work->stage.last_part[3][row])[col4];
  const float4 p4 = as<float4>(a.work->stage.last_part[4][row])[col4];
  const float4 s = make_float4((((p0.x + p1.x) + p2.x) + p3.x + p4.x) * scale_last,
                               (((p0.y + p1.y) + p2.y) + p3.y + p4.y) * scale_last,
                               (((p0.z + p1.z) + p2.z) + p3.z + p4.z) * scale_last,
                               (((p0.w + p1.w) + p2.w) + p3.w + p4.w) * scale_last);
  const half2 ah0 = __floats2half2_rn(s.x, s.y), ah1 = __floats2half2_rn(s.z, s.w);
  const float2 af0 = __half22float2(ah0), af1 = __half22float2(ah1);

  float4 v = __ldcg(wide_p + col4);
  v = make_float4(fmaf(by, af0.x, v.x), fmaf(by, af0.y, v.y), fmaf(by, af1.x, v.z), fmaf(by, af1.y, v.w));
  wide_p[col4] = v;

  const float sq = warp_sum(dot(v, v));
  const int power = (int(__float_as_uint(sq) >> 23) - 127 - 7) >> 1;
  const float near = __uint_as_float(unsigned(127 - power) << 23);
  const float back = __uint_as_float(unsigned(127 + power) << 23);

  __shared__ float sm_sq[16];
  __shared__ float sm_g[4][16];
  if (!lane) {
    a.work->stage.m.back[row][number] = back;
    sm_sq[warp] = sq;
  }

  const uint2 n_raw = norm_p[col4];
  const float2 np = as_floats(n_raw.x), nq = as_floats(n_raw.y);
  const float4 lift = make_float4(here(np.x + 1.f), here(np.y + 1.f), here(nq.x + 1.f), here(nq.y + 1.f));
  const half2 hx = __floats2half2_rn(v.x * near * lift.x, v.y * near * lift.y);
  const half2 hy = __floats2half2_rn(v.z * near * lift.z, v.w * near * lift.w);
  reinterpret_cast<uint2*>(a.work->stage.m.x_norm[row] + stream * Hidden)[col4] = make_uint2(as_bits(hx), as_bits(hy));

  if (a.mix_block) {
    const float2 px = __half22float2(hx), py = __half22float2(hy);
    const float4 q = make_float4(px.x, px.y, py.x, py.y);
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const uint2 b_raw = as<uint2>(a.mix_block + size_t(st) * (mixer::Streams * Hidden) + stream * Hidden)[col4];
      const float2 bp = as_floats(b_raw.x), bq = as_floats(b_raw.y);
      const float4 into = make_float4(here(bp.x), here(bp.y), here(bq.x), here(bq.y));
      const float g = warp_sum(dot(q, into)) * back;
      if (!lane) sm_g[st][warp] = g;
    }
  }
  __syncthreads();

  if (!warp) {
    const auto tree16 = [](const float (&arr)[16]) {
      const auto e8 = [&](int i) {
        return ((arr[i] + arr[i + 1]) + (arr[i + 2] + arr[i + 3])) + ((arr[i + 4] + arr[i + 5]) + (arr[i + 6] + arr[i + 7]));
      };
      return e8(0) + e8(8);
    };
    if (!lane) {
      a.work->stage.m.size[row][stream] = rsqrtf(tree16(sm_sq) / Hidden + 1e-6f);
    } else if (a.mix_block && lane <= 4) {
      a.work->stage.m.gain_stream[row][lane - 1][stream] = tree16(sm_g[lane - 1]);
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 4b: Bit-exact 4-accumulator Mixer Down [rows, 8192] x [256, 8192]^T (12-bit, 3.15 MB).
// Grid: dim3(8 col_tiles_of_32, 16 k_splits_of_4_units) = 128 blocks.
// Block: BM=32 -> 128 thr; BM=48 -> 192 thr; BM=64 -> 256 thr.
// ---------------------------------------------------------------------------
template <int BM>
__global__ void __launch_bounds__(BM * 4, BM == 32 ? 4 : 2) wide_mix_down(const __grid_constant__ WideArgs a) {
  constexpr int Threads = BM * 4;
  extern __shared__ __align__(256) char smem[];
  auto& hall = *reinterpret_cast<Panel32Hall<BM>*>(smem);
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int wy = warp * 8;
  const Seat seat(lane);
  const int col_blk = blockIdx.x, k_blk = blockIdx.y;  // 8 col tiles x 16 k_splits (4 units each)
  constexpr int TotalUnits = (mixer::Streams * Hidden) / 128;  // 64
  const int u0 = k_blk * 4;

  const int strip = warp & 3;
  const int u_off = warp >> 2;
  const uint4* const w_base = a.mix_down + (size_t(col_blk * 4 + strip) * TotalUnits + u0) * Twelve::UnitWords + lane;
  const uint4* const x_glob = as<uint4>(a.work->stage.m.x_norm[0]);
  const int c_w = strip * 8 + seat.line;
  const int wc = seat.group * 8 + seat.line;

  const auto load_x_regs = [&](uint4 (&xr)[2], int half_k) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = i * Threads + t;
      const int k8 = idx & 7;
      const int r = min(idx >> 3, a.rows - 1);
      xr[i] = x_glob[r * (mixer::Streams * Hidden / 8) + half_k * 8 + k8];
    }
  };
  const auto store_x_smem = [&](int buf, const uint4 (&xr)[2]) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = i * Threads + t;
      const int k8 = idx & 7;
      const int r = idx >> 3;
      hall.x[buf][r][panel_slot(r, k8)] = xr[i];
    }
  };
  const auto store_w_half = [&](int buf, const Twelve::ProjectHeld& h, int j0) {
    const uint4 a0 = h.v[0], b0 = h.v[1], c0v = h.v[2];
    uint4 v0 = j0 == 0 ? twelve::open(a0.x, a0.y, a0.z) : twelve::open(b0.z, b0.w, c0v.x);
    uint4 v1 = j0 == 0 ? twelve::open(a0.w, b0.x, b0.y) : twelve::open(c0v.y, c0v.z, c0v.w);
    hall.w[buf][c_w][panel_slot(c_w, seat.group)] = v0;
    hall.w[buf][c_w][panel_slot(c_w, 4 + seat.group)] = v1;
  };

  const int r_mma = wy + seat.line;
  const auto mma_half = [&](int buf, Tile (&acc)[4]) {
#pragma unroll 4
    for (int k = 0; k < 8; ++k) {
      const uint4 b = hall.w[buf][wc][panel_slot(wc, k)];
      const uint4 v = hall.x[buf][r_mma][panel_slot(r_mma, k)];
      eight(acc[k & 3], v, b);
    }
  };

  const int r_lo = min(wy + seat.row, a.rows - 1);
  const int r_hi = min(wy + seat.row + 2, a.rows - 1);
  const float scale = a.scale[2];
  const auto scale_unit = [&](const Tile& s, int u) -> Tile {
    const float sb_lo = a.work->stage.m.back[r_lo][u0 + u] * scale;
    const float sb_hi = a.work->stage.m.back[r_hi][u0 + u] * scale;
    Tile out;
    out.v0 = s.v0 * sb_lo;
    out.v1 = s.v1 * sb_lo;
    out.v2 = s.v2 * sb_hi;
    out.v3 = s.v3 * sb_hi;
    out.v4 = s.v4 * sb_lo;
    out.v5 = s.v5 * sb_lo;
    out.v6 = s.v6 * sb_hi;
    out.v7 = s.v7 * sb_hi;
    return out;
  };

  Twelve::ProjectHeld held;
  uint4 xr[2];
  Tile v01, v23;

  if constexpr (BM == 64) {
    Twelve::load_unit(held, w_base + u_off * Twelve::UnitWords);
    load_x_regs(xr, u0 * 2);
    store_x_smem(0, xr);
    if (u_off == 0) store_w_half(0, held, 0);
    __syncthreads();

#pragma unroll 1
    for (int p = 0; p < 2; ++p) {
      Tile acc0[4];
#pragma unroll
      for (int g = 0; g < 4; ++g) acc0[g].clear();

      if (u_off == 0) {
        store_w_half(1, held, 2);
        if (p == 0) Twelve::load_unit(held, w_base + 2 * Twelve::UnitWords);
      }
      load_x_regs(xr, (u0 + 2 * p) * 2 + 1);
      mma_half(0, acc0);
      store_x_smem(1, xr);
      __syncthreads();

      if (u_off == 1) store_w_half(0, held, 0);
      load_x_regs(xr, (u0 + 2 * p + 1) * 2);
      mma_half(1, acc0);
      store_x_smem(0, xr);
      __syncthreads();

      const Tile t0 = scale_unit(tile_add4_linear(acc0), 2 * p);

      Tile acc1[4];
#pragma unroll
      for (int g = 0; g < 4; ++g) acc1[g].clear();

      if (u_off == 1) {
        store_w_half(1, held, 2);
        if (p == 0) Twelve::load_unit(held, w_base + 3 * Twelve::UnitWords);
      }
      load_x_regs(xr, (u0 + 2 * p + 1) * 2 + 1);
      mma_half(0, acc1);
      store_x_smem(1, xr);
      __syncthreads();

      if (p == 0) load_x_regs(xr, (u0 + 2) * 2);
      mma_half(1, acc1);
      if (p == 0) {
        store_x_smem(0, xr);
        if (u_off == 0) store_w_half(0, held, 0);
        __syncthreads();
      }

      const Tile t1 = scale_unit(tile_add4_linear(acc1), 2 * p + 1);
      if (p == 0) v01 = tile_add(t0, t1);
      else v23 = tile_add(t0, t1);
    }
  } else {
    const bool loads_w = (BM == 32) || (warp < 4);
    if (loads_w) Twelve::load_unit(held, w_base);
    load_x_regs(xr, u0 * 2);
    store_x_smem(0, xr);
    if (loads_w) store_w_half(0, held, 0);
    __syncthreads();

    Tile prev;
#pragma unroll 1
    for (int u = 0; u < 4; ++u) {
      Tile acc[4];
#pragma unroll
      for (int g = 0; g < 4; ++g) acc[g].clear();

      if (loads_w) {
        store_w_half(1, held, 2);
        if (u + 1 < 4) Twelve::load_unit(held, w_base + (u + 1) * Twelve::UnitWords);
      }
      load_x_regs(xr, (u0 + u) * 2 + 1);
      mma_half(0, acc);
      store_x_smem(1, xr);
      __syncthreads();

      if (u + 1 < 4) load_x_regs(xr, (u0 + u + 1) * 2);
      mma_half(1, acc);
      if (u + 1 < 4) {
        store_x_smem(0, xr);
        if (loads_w) store_w_half(0, held, 0);
        __syncthreads();
      }

      const Tile cur = scale_unit(tile_add4_linear(acc), u);
      if ((u & 1) == 0) prev = cur;
      else if (u == 1) v01 = tile_add(prev, cur);
      else v23 = tile_add(prev, cur);
    }
  }

  const Tile v = tile_add(v01, v23);
  const int c_out = col_blk * 32 + seat.column;
  const int r = wy + seat.row;
  if (r < a.rows) {
    a.work->stage.partial[k_blk][r][c_out + 0] = v.v0;
    a.work->stage.partial[k_blk][r][c_out + 1] = v.v1;
    a.work->stage.partial[k_blk][r][c_out + 4] = v.v4;
    a.work->stage.partial[k_blk][r][c_out + 5] = v.v5;
  }
  if (r + 2 < a.rows) {
    a.work->stage.partial[k_blk][r + 2][c_out + 0] = v.v2;
    a.work->stage.partial[k_blk][r + 2][c_out + 1] = v.v3;
    a.work->stage.partial[k_blk][r + 2][c_out + 4] = v.v6;
    a.work->stage.partial[k_blk][r + 2][c_out + 5] = v.v7;
  }
}

// ---------------------------------------------------------------------------
// Kernel 4c: Bit-exact Mixer Reduce (complete 16-leaf tree per stream + over_streams fmaf + SiLU) + finalize gains.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 4) wide_mix_inner(const __grid_constant__ WideArgs a) {
  const int row = blockIdx.x, c = threadIdx.x;
  const float4 sz = *reinterpret_cast<const float4*>(a.work->stage.m.size[row]);
  const auto over_streams = [sz](float4 of) {
    return fmaf(sz.w, of.w, fmaf(sz.z, of.z, fmaf(sz.y, of.y, fmaf(sz.x, of.x, 0.f))));
  };
  float st_sum[4];
#pragma unroll
  for (int st = 0; st < 4; ++st) {
    const float p0 = a.work->stage.partial[st * 4 + 0][row][c];
    const float p1 = a.work->stage.partial[st * 4 + 1][row][c];
    const float p2 = a.work->stage.partial[st * 4 + 2][row][c];
    const float p3 = a.work->stage.partial[st * 4 + 3][row][c];
    st_sum[st] = (p0 + p1) + (p2 + p3);
  }
  const float y = .25f * over_streams(make_float4(st_sum[0], st_sum[1], st_sum[2], st_sum[3]));
  a.work->stage.m.inner[row][c] = __float2half_rn(y / (1.f + expf(-y)));
  if (c < mixer::Streams) {
    if (a.mix_block) {
      const float4 gs = *reinterpret_cast<const float4*>(a.work->stage.m.gain_stream[row][c]);
      a.gains[row * mixer::Streams + c] = 2.f / (1.f + expf(-.25f * over_streams(gs)));
    } else {
      a.gains[row * mixer::Streams + c] = 0.f;
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 4d: Bit-exact 4-accumulator Mixer Up [rows, 256] x [8192, 256]^T (12-bit, 3.15 MB) + FP32 wide tree blend.
// Grid: 256 blocks (8 channels x 4 streams = 32 cols/blk).
// Block: BM=32 -> 128 thr; BM=48 -> 192 thr; BM=64 -> 256 thr.
// ---------------------------------------------------------------------------
template <int BM>
struct alignas(256) PanelUp32Hall {
  union {
    struct {
      uint4 x[2][BM][8];  // 8, 12, or 16 KiB
      uint4 w[2][32][8];  // 8 KiB
    } mul;
    float gates[BM][32];  // [row][stream*8 + ch], 4, 6, or 8 KiB
  };
};
static_assert(sizeof(PanelUp32Hall<32>) == 16384);
static_assert(sizeof(PanelUp32Hall<48>) == 20480);
static_assert(sizeof(PanelUp32Hall<64>) == 24576);

template <int BM>
__global__ void __launch_bounds__(BM * 4, BM == 32 ? 4 : 2) wide_mix_up(const __grid_constant__ WideArgs a) {
  constexpr int Threads = BM * 4;
  extern __shared__ __align__(256) char smem[];
  auto& hall = *reinterpret_cast<PanelUp32Hall<BM>*>(smem);
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int wy = warp * 8;
  const Seat seat(lane);
  const int ch_base = blockIdx.x * 8;

  const int strip = warp & 3;
  const int u_off = warp >> 2;
  const int s_glob = strip * (Hidden / 8) + blockIdx.x;
  const uint4* const w_base = a.mix_up + size_t(s_glob) * 2 * Twelve::UnitWords + lane;
  const uint4* const x_glob = as<uint4>(a.work->stage.m.inner[0]);
  const int c_w = strip * 8 + seat.line;
  const int wc = seat.group * 8 + seat.line;

  const auto load_x_regs = [&](uint4 (&xr)[2], int half_k) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = i * Threads + t;
      const int k8 = idx & 7;
      const int r = min(idx >> 3, a.rows - 1);
      xr[i] = x_glob[r * (mixer::Inner / 8) + half_k * 8 + k8];
    }
  };
  const auto store_x_smem = [&](int buf, const uint4 (&xr)[2]) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = i * Threads + t;
      const int k8 = idx & 7;
      const int r = idx >> 3;
      hall.mul.x[buf][r][panel_slot(r, k8)] = xr[i];
    }
  };
  const auto store_w_half = [&](int buf, const Twelve::ProjectHeld& h, int j0) {
    const uint4 a0 = h.v[0], b0 = h.v[1], c0v = h.v[2];
    uint4 v0 = j0 == 0 ? twelve::open(a0.x, a0.y, a0.z) : twelve::open(b0.z, b0.w, c0v.x);
    uint4 v1 = j0 == 0 ? twelve::open(a0.w, b0.x, b0.y) : twelve::open(c0v.y, c0v.z, c0v.w);
    hall.mul.w[buf][c_w][panel_slot(c_w, seat.group)] = v0;
    hall.mul.w[buf][c_w][panel_slot(c_w, 4 + seat.group)] = v1;
  };

  const int r_mma = wy + seat.line;
  const auto mma_half = [&](int buf, Tile (&acc)[4]) {
#pragma unroll 4
    for (int k = 0; k < 8; ++k) {
      const uint4 b = hall.mul.w[buf][wc][panel_slot(wc, k)];
      const uint4 v = hall.mul.x[buf][r_mma][panel_slot(r_mma, k)];
      eight(acc[k & 3], v, b);
    }
  };

  Twelve::ProjectHeld held;
  uint4 xr[2];
  Tile acc[4];
#pragma unroll
  for (int g = 0; g < 4; ++g) acc[g].clear();
  Tile s0;

  if constexpr (BM == 64) {
    Twelve::load_unit(held, w_base + u_off * Twelve::UnitWords);
    load_x_regs(xr, 0);
    store_x_smem(0, xr);
    if (u_off == 0) store_w_half(0, held, 0);
    __syncthreads();

    if (u_off == 0) store_w_half(1, held, 2);
    load_x_regs(xr, 1);
    mma_half(0, acc);
    store_x_smem(1, xr);
    __syncthreads();

    if (u_off == 1) store_w_half(0, held, 0);
    load_x_regs(xr, 2);
    mma_half(1, acc);
    store_x_smem(0, xr);
    __syncthreads();

    s0 = tile_add4_linear(acc);
#pragma unroll
    for (int g = 0; g < 4; ++g) acc[g].clear();

    if (u_off == 1) store_w_half(1, held, 2);
    load_x_regs(xr, 3);
    mma_half(0, acc);
    store_x_smem(1, xr);
    __syncthreads();

    mma_half(1, acc);
  } else {
    const bool loads_w = (BM == 32) || (warp < 4);
    if (loads_w) Twelve::load_unit(held, w_base);
    load_x_regs(xr, 0);
    store_x_smem(0, xr);
    if (loads_w) store_w_half(0, held, 0);
    __syncthreads();

    if (loads_w) {
      store_w_half(1, held, 2);
      Twelve::load_unit(held, w_base + Twelve::UnitWords);
    }
    load_x_regs(xr, 1);
    mma_half(0, acc);
    store_x_smem(1, xr);
    __syncthreads();

    load_x_regs(xr, 2);
    mma_half(1, acc);
    store_x_smem(0, xr);
    if (loads_w) store_w_half(0, held, 0);
    __syncthreads();

    s0 = tile_add4_linear(acc);
#pragma unroll
    for (int g = 0; g < 4; ++g) acc[g].clear();

    if (loads_w) store_w_half(1, held, 2);
    load_x_regs(xr, 3);
    mma_half(0, acc);
    store_x_smem(1, xr);
    __syncthreads();

    mma_half(1, acc);
  }

  const Tile v = tile_scale(tile_add(tile_add(tile_add(tile_add(s0, acc[0]), acc[1]), acc[2]), acc[3]), a.scale[3]);

  __syncthreads();
  const int c_local = seat.column;
  const int r = wy + seat.row;
  if (r < a.rows) {
    hall.gates[r][c_local + 0] = v.v0;
    hall.gates[r][c_local + 1] = v.v1;
    hall.gates[r][c_local + 4] = v.v4;
    hall.gates[r][c_local + 5] = v.v5;
  }
  if (r + 2 < a.rows) {
    hall.gates[r + 2][c_local + 0] = v.v2;
    hall.gates[r + 2][c_local + 1] = v.v3;
    hall.gates[r + 2][c_local + 4] = v.v6;
    hall.gates[r + 2][c_local + 5] = v.v7;
  }
  __syncthreads();

  const int ch = t & 7, r_step = t >> 3;
  float n_lift[mixer::Streams];
#pragma unroll
  for (int st = 0; st < mixer::Streams; ++st) n_lift[st] = 1.f + __half2float(a.mix_norm[st * Hidden + ch_base + ch]);
  for (int row = r_step; row < a.rows; row += Threads / 8) {
    float vs[mixer::Streams];
#pragma unroll
    for (int st = 0; st < mixer::Streams; ++st) {
      float own = __ldcg(&a.wide[(row * mixer::Streams + st) * Hidden + ch_base + ch]) * n_lift[st];
      own *= a.work->stage.m.size[row][st];
      vs[st] = own / (1.f + expf(-hall.gates[row][st * 8 + ch]));
    }
    const float tot = (vs[0] + vs[1]) + (vs[2] + vs[3]);
    a.mixed[row * Hidden + ch_base + ch] = __float2half_rn(.25f * tot);
  }
}

}  // namespace honeypot::qwen::delta_wide
