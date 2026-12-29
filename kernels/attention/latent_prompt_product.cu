// SPDX-License-Identifier: Apache-2.0
// PLI Labs' v41cut programs 2 and 3 (engine 4784adc3), with native
// tensor steps. As in v41few each warp's four groups cover a square.
// Two 32-wide panels fit in 48 KiB even at 256 columns. Each FP32
// accumulator runs from the first K step to the last, including OA.
#include "../include/attention_doors.h"
#include "../links/exchange.cuh"
#include "../multiply/half_tiles.cuh"

namespace {
using namespace honeypot;

template <int Columns>
struct Stage {
  uint4 x[4][128], w[32 * Columns / 8];

  // A warp reads rows 0..3 and 8..11 together. Exchange bits two
  // and three so all eight vectors occupy different banks. When staging
  // a panel each of four adjacent threads contributes a different k.
  __device__ static int row(int r, int k) {
    return ((r & ~12) | ((r & 4) * 2) | ((r & 8) / 2)) ^ (k * 2);
  }

  // Four consecutive K rows must give the warp four different pairs of
  // vectors. Within each pair, the two halves of the warp read low/high.
  __device__ static int slot(int k, int c) { return k * (Columns / 8) + (c ^ ((k & 3) * 2)); }
};

struct Fragment {
  uint2 a[4], b[4];

  template <int Columns, bool Down>
  __device__ __forceinline__ void read(const Stage<Columns>& s, int y, int x, const Seat& seat, int k) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if constexpr (Down) {
        const int r = 8 * (seat.group / 2) + seat.line;
        const uint4* p = &s.w[k / 2 * Columns + x + j * 16 + s.row(r, k / 2)];
        b[j] = reinterpret_cast<const uint2*>(p)[k & 1];
      } else {
        const int c = x / 8 + 4 * (j / 2) + 2 * (seat.group / 2) + seat.line / 4;
        const int r = k * 4 + (seat.line & 3);
        const auto* p = reinterpret_cast<const uint2*>(&s.w[s.slot(seat.line & 3, c) + (r & ~3) * (Columns / 8)]);
        b[j] = p[j % 2];
      }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = (seat.group & 1) * 8 + seat.line;
      const uint4* p = &s.x[k / 2][y + 16 * i + s.row(r, k / 2)];
      a[i] = reinterpret_cast<const uint2*>(p)[k & 1];
    }
  }

  template <bool Down>
  __device__ __forceinline__ void apply(Tile (&acc)[4][4]) const {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
      for (int col = 0; col < 4; ++col) {
        const int j = i & 1 ? 3 - col : col;
        if constexpr (Down) acc[i][j].add_row_column(a[i], b[j]);
        else acc[i][j].add_row_row(a[i], b[j]);
      }
    }
  }
};

using Product = attention_latent_prompt_product_t;

template <int Columns, bool Down, class Args = Product>
__global__ __launch_bounds__(Columns, 1) void product(Args args) {
  constexpr bool Post = requires { args.rank; };
  int tile = blockIdx.x / 8;
  Product d;
  if constexpr (Post) {
    // Interleave the four recipients in the row walk. Keep every tile
    // inside one quarter, including the last partial 128-row block.
    const int to = tile % 4, count = links::owned(args.rows, to);
    tile /= 4;
    if (tile * 128 >= count) return;
    auto* output = links::destination(args, to);
    if (!output) return;
    const auto* input = static_cast<const half*>(args.input) + to * links::quarter(args.rows) * 2048;
    d = Product{count, 2048, 5120, 1, input, args.matrix, output};
  } else {
    d = args;
  }
  __shared__ Stage<Columns> stages[2];
  constexpr int Left = 128 * 4 / Columns, Right = 4;
  // Down needs both panels of column vectors. Giving the compiler the
  // thread range here keeps its address arithmetic in registers.
  const int t = Down ? threadIdx.x & (Columns - 1) : threadIdx.x;
  const int warp = t / 32;
  const Seat seat(t % 32);
  const int y = warp % 2 * 64, x = warp / 2 * 64;
  // Eight neighbouring blocks can share the same input rows in L2.
  const int first = tile * 128, col = (blockIdx.y * 8 + blockIdx.x % 8) * Columns;
  if (col >= d.columns) return;
  const int ldx = Down ? 576 : d.groups * d.inner;
  const int ldw = Down ? 5120 : d.groups * d.columns;
  const int g = Down || Post ? 0 : blockIdx.z;
  const auto* in = static_cast<const half*>(d.input) + g * d.inner;
  const auto* w = static_cast<const half*>(d.matrix) + g * d.columns;
  auto* out = static_cast<half*>(d.output) + g * d.columns;
  uint4 left[Left], right[Right];
  const uint4* input[Left];
  const uint4* weight[Right];
#pragma unroll
  for (int i = 0; i < Left; ++i) {
    const int r = min(first + t / 4 + i * (Columns / 4), d.rows - 1);
    input[i] = reinterpret_cast<const uint4*>(in + r * ldx) + t % 4;
  }
#pragma unroll
  for (int i = 0; i < Right; ++i) {
    if constexpr (Down) {
      const int c = col + t / 4 + i * (Columns / 4);
      if (i == 0) weight[0] = reinterpret_cast<const uint4*>(w + c * 576) + t % 4;
    } else {
      const int c = min(col + t % (Columns / 8) * 8, d.columns - 8);
      const int k = t / (Columns / 8) + i * 8;
      weight[i] = reinterpret_cast<const uint4*>(w + k * ldw + c);
    }
  }

  auto fetch = [&](bool advance) {
#pragma unroll
    for (int i = 0; i < Left; ++i) {
      if (advance) input[i] += 4;
      left[i] = *input[i];
    }
#pragma unroll
    for (int i = 0; i < Right; ++i) {
      if constexpr (Down) {
        // Four strips of the transposed plane share one moving address.
        if (advance && i == 0) weight[0] += 4;
        right[i] = weight[0][i * (Columns / 4) * (576 / 8)];
      } else {
        if (advance) weight[i] += ldw * 4;
        right[i] = *weight[i];
      }
    }
  };
  auto put = [&](Stage<Columns>& s) {
#pragma unroll
    for (int i = 0; i < Left; ++i) {
      const int r = t / 4 + i * (Columns / 4);
      s.x[t % 4][s.row(r, t % 4)] = left[i];
    }
#pragma unroll
    for (int i = 0; i < Right; ++i) {
      if constexpr (Down) {
        const int r = t / 4 + i * (Columns / 4);
        s.w[t % 4 * Columns + s.row(r, t % 4)] = right[i];
      } else {
        const int k = t / (Columns / 8) + i * 8;
        s.w[s.slot(k, t % (Columns / 8))] = right[i];
      }
    }
  };

  fetch(false);
  put(stages[0]);
  Tile acc[4][4]{};
  __syncthreads();
  const int steps = Down ? 576 / 32 : d.inner / 32;
  // Read the next panel's first fragment while the current panel's last
  // one is in flight. On the final iteration the stores just repeat
  // the last panel in the other bank. No load passes the end of K.
  Fragment f[2];
  f[0].read<Columns, Down>(stages[0], y, x, seat, 0);
#pragma unroll 1
  for (int step = 0; step < steps; ++step) {
    const Stage<Columns>& now = stages[step & 1];
    Stage<Columns>& next = stages[(step + 1) & 1];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      if (k < 7) f[(k + 1) & 1].read<Columns, Down>(now, y, x, seat, k + 1);
      if (k == 0 && step + 1 < steps) fetch(true);
      if (k == (Down ? 6 : 5)) put(next);
      if (k == 7) {
        __syncthreads();
        f[0].read<Columns, Down>(next, y, x, seat, 0);
      }
      f[k & 1].apply<Down>(acc);
    }
  }
  __syncthreads();
  // Each warp reuses its part of shared memory to collect two sets
  // of 32 rows. Lay each vector's pairs in one group of banks. Row
  // bit 3 swaps its two halves, so exchange them back before storing.
  auto* pack = reinterpret_cast<unsigned (*)[32]>(stages) + warp * 32;
  const int lane = t % 32;
  const auto shift = [](int r) { return ((r & 1) << 4) | ((r & 4) << int(Down)) | ((r & 8) >> 2); };
#pragma unroll
  for (int part = 0; part < 2; ++part) {
    if (part) __syncwarp();
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int r = i * 16 + (seat.group & 1) * 8 + seat.row;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int c = (Down ? j * 8 + seat.group / 2 * 4 : j / 2 * 16 + seat.group / 2 * 8 + j % 2 * 2)
                     + (lane & 2) / 2;
        const Tile& v = acc[2 * part + i][j];
        const auto pair = [](float a, float b) {
          const half2 halves = __floats2half2_rn(a, b);
          return reinterpret_cast<const unsigned&>(halves);
        };
        const int p = c ^ shift(r);
        pack[r][p] = pair(v.v0, v.v1);
        pack[r + 2][p] = pair(v.v2, v.v3);
        pack[r][p ^ (Down ? 2 : 4)] = pair(v.v4, v.v5);
        pack[r + 2][p ^ (Down ? 2 : 4)] = pair(v.v6, v.v7);
      }
    }
    __syncwarp();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r = 4 * i + lane / 8, p = lane % 8;
      const uint4 v = reinterpret_cast<uint4*>(pack[r])[p ^ (shift(r) >> 2)];
      const int row = first + y + part * 32 + r, c = col + x + p * 8;
      if (row < d.rows && (Down || c < d.columns)) {
        const uint4 vals = i & 2 ? make_uint4(v.z, v.w, v.x, v.y) : v;
        auto* dst = reinterpret_cast<unsigned*>(out + row * ldw + c);
        // The caller may supply an offset of one pair.
        if (Post || uintptr_t(out) % 16 == 0) {
          *reinterpret_cast<uint4*>(dst) = vals;
        } else {
          dst[0] = vals.x;
          dst[1] = vals.y;
          dst[2] = vals.z;
          dst[3] = vals.w;
        }
      }
    }
  }
}

template <int Columns, bool Down = false>
int run(const char* name, const Product& d, void* q) {
  const dim3 grid((d.rows + 127) / 128 * 8, (d.columns + Columns * 8 - 1) / (Columns * 8), d.groups);
  return launch(name, product<Columns, Down>, grid, Columns, d, q);
}
constexpr auto post = product<256, false, attention_latent_prompt_output_t>;
Kernels brought(product<128, false>, product<256, false>, product<256, true>, post);
}  // namespace

int32_t attention_latent_prompt_product(const attention_latent_prompt_product_t* d, void* q) {
  if (d->inner % 32 || d->columns % 32)
    return honeypot::refuse(__func__, "expected whole 32 by 32 tiles");
  if (d->columns < 1024 || d->groups == 2)
    return run<128>(__func__, *d, q);
  return run<256>(__func__, *d, q);
}

int32_t attention_latent_prompt_output(const attention_latent_prompt_output_t* d, void* q) {
  if (const char* error = honeypot::links::invalid_post(*d)) return honeypot::refuse(__func__, error);
  const dim3 grid((honeypot::links::quarter(d->rows) + 127) / 128 * 4 * 8, (5120 + 2047) / 2048);
  return honeypot::launch(__func__, post, grid, 256, *d, q);
}

int32_t attention_latent_prompt_down(const attention_latent_prompt_down_t* d, void* q) {
  static_assert(5120 % 256 == 0);
  return run<256, true>(__func__, Product{d->rows, 576, 5120, 1, d->input, d->matrix, d->output}, q);
}
