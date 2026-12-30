// SPDX-License-Identifier: Apache-2.0
// DeepSeek V4.1's tower for still pictures: its products of FP16 rows and FP16 weights. The sums stay FP32 up to what is done with them, and so does the residual: a V100 has no BF16, and
// FP16 is the closer of the two as long as nothing leaves its range.
#include "../include/vision_doors.h"
#include "../multiply/half_tiles.cuh"

#include <type_traits>

namespace honeypot {
namespace {

using dense::eight;
using dense::Stage;

constexpr int Side = 128;       // a block's rows and columns
constexpr int Count = 2 * Side;  // its threads

__device__ __forceinline__ const half* halves(const void* p) { return static_cast<const half*>(p); }

// The sums of a block. A warp has 32 rows and 64 columns of them, in total[eight rows][32 columns]: so a thread holds a number together with the one 32 columns on.
template <class Product>
__device__ __forceinline__ void sums(const Product& a, int first, Stage (&stage)[2], Tile (&total)[4][2]) {
  const int t = threadIdx.x, warp = t / 32;
  const Seat seat(t % 32);
  const int y = (warp / 2) * 32, x = (warp % 2) * 64;
  uint4 left[2], right[2];
  const auto fetch = [&](int step) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int r = t / 4 + i * 64, k = step * 32 + (t % 4) * 8;
      left[i] = first + r < a.rows ? a.left(first + r, k) : uint4{};
      right[i] = a.right(r, k);
    }
  };
  const auto put = [&](Stage& s) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int r = t / 4 + i * 64, k = Stage::slot(r, t % 4);
      s.x[r][k] = left[i];
      s.w[r][k] = right[i];
    }
  };
  fetch(0);
  put(stage[0]);
  const int steps = a.width() / 32;
  __syncthreads();
#pragma unroll 1
  for (int step = 0; step < steps; ++step) {
    if (step + 1 < steps) fetch(step + 1);
    const Stage& now = stage[step & 1];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      uint4 b[2];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int c = x + j * 32 + seat.group * 8 + seat.line;
        b[j] = now.w[c][Stage::slot(c, k)];
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int r = y + i * 8 + seat.line;
        const uint4 v = now.x[r][Stage::slot(r, k)];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          total[i][j].add_row_column(make_uint2(v.x, v.y), make_uint2(b[j].x, b[j].y));
          total[i][j].add_row_column(make_uint2(v.z, v.w), make_uint2(b[j].z, b[j].w));
        }
      }
    }
    if (step + 1 < steps) put(stage[(step + 1) & 1]);
    __syncthreads();
  }
}

// What a thread holds of two tiles beside each other, two rows by four pairs of columns: `take(row, column, x, y, x', y')` gets the sums of column and column + 1 and those 32 columns on.
template <class Take>
__device__ __forceinline__ void each(const Tile (&total)[4][2], Take take) {
  const Seat seat(threadIdx.x % 32);
  const int warp = threadIdx.x / 32, y = (warp / 2) * 32, c = (warp % 2) * 64 + seat.column;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r = y + i * 8 + seat.row;
    const Tile &a = total[i][0], &b = total[i][1];
    take(r, c, a.v0, a.v1, b.v0, b.v1);
    take(r, c + 4, a.v4, a.v5, b.v4, b.v5);
    take(r + 2, c, a.v2, a.v3, b.v2, b.v3);
    take(r + 2, c + 4, a.v6, a.v7, b.v6, b.v7);
  }
}

// The block's halves before they leave: many small pieces over a link to another card would cost it, so they go as whole vectors.
struct Page {
  half at[Side][Side];

  __device__ __forceinline__ void put(int row, int column, float x, float y) { *reinterpret_cast<half2*>(&at[row][column]) = __floats2half2_rn(x, y); }

  // `to(row)`: where the first of `columns` halves of this row goes, on up to four cards; null for none.
  template <int Columns, class To>
  __device__ __forceinline__ void leave(int rows, To to) const {
    constexpr int Vectors = Columns / 8;
#pragma unroll
    for (int i = 0; i < Side * Vectors / Count; ++i) {
      const int n = i * Count + threadIdx.x, row = n / Vectors, k = n % Vectors;
      if (row >= rows) return;
      const uint4 v = *reinterpret_cast<const uint4*>(&at[row][k * 8]);
#pragma unroll
      for (int card = 0; card < 4; ++card)
        if (half* out = to(card, row)) reinterpret_cast<uint4*>(out)[k] = v;
    }
  }
};
static_assert(sizeof(Page) == 2 * sizeof(Stage));

template <class Door>
__device__ __forceinline__ half* copy_of(const Door& d, int card) {
  if constexpr (requires { d.kv0; }) return static_cast<half*>(card == 0 ? d.kv0 : card == 1 ? d.kv1 : card == 2 ? d.kv2 : d.kv3);
  else return static_cast<half*>(card == 0 ? d.out0 : card == 1 ? d.out1 : card == 2 ? d.out2 : d.out3);
}

struct Split : vision_flash_split_t {
  __device__ __forceinline__ static constexpr int width() { return 1024; }
  __device__ __forceinline__ uint4 left(int row, int k) const { return eight(halves(input) + row * 1024 + k); }
  __device__ __forceinline__ uint4 right(int column, int k) const { return eight(halves(weight) + (blockIdx.x * Side + column) * 1024 + k); }

  __device__ __forceinline__ void finish(const Tile (&total)[4][2], int top, Page& page) const {
    const int part = blockIdx.x / 8;  // Q, K, V
    const half* more = halves(bias) + blockIdx.x * Side;
    each(total, [&](int row, int column, float x0, float x1, float y0, float y1) {
      const int c = column % 32;
      x0 += __half2float(more[column]);
      x1 += __half2float(more[column + 1]);
      y0 += __half2float(more[column + 32]);
      y1 += __half2float(more[column + 33]);
      if (part < 2 && top + row < rows) {
        const int patch = first + top + row, place = c < 16 ? patch / columns : patch % columns;
        const float* turn = static_cast<const float*>(angles) + place * 32 + c % 16;
        const float c0 = turn[0], c1 = turn[1], s0 = turn[16], s1 = turn[17];
        const float a0 = x0 * c0 - y0 * s0, a1 = x1 * c1 - y1 * s1;
        y0 = y0 * c0 + x0 * s0;
        y1 = y1 * c1 + x1 * s1;
        x0 = a0;
        x1 = a1;
      }
      page.put(row, column, x0, x1);
      page.put(row, column + 32, y0, y1);
    });
    __syncthreads();
    const int at = blockIdx.x % 8 * Side;
    page.leave<Side>(rows - top, [&](int card, int row) -> half* {
      if (part == 0) return card ? nullptr : static_cast<half*>(q) + (top + row) * 1024 + at;
      half* kv = copy_of(*this, card);
      return kv ? kv + (first + top + row) * 2048 + (part - 1) * 1024 + at : nullptr;
    });
  }
};

struct Gate : vision_flash_gate_t {
  // A warp's 64 columns are 32 of the first half and the 32 of the second half that they are multiplied with.
  __device__ __forceinline__ static int place(int column) { return blockIdx.x * 64 + column / 64 * 32 + column % 32; }
  __device__ __forceinline__ static constexpr int width() { return 1024; }
  __device__ __forceinline__ uint4 left(int row, int k) const { return eight(halves(input) + row * 1024 + k); }
  __device__ __forceinline__ uint4 right(int column, int k) const { return eight(halves(weight) + (place(column) + column / 32 % 2 * 2816) * 1024 + k); }

  __device__ __forceinline__ void finish(const Tile (&total)[4][2], int top, Page& page) const {
    const auto both = [this](float gate, float up) { return gate / (1.f + expf(-gate)) * up * factor; };
    each(total, [&](int row, int column, float x0, float x1, float y0, float y1) {
      page.put(row, column / 64 * 32 + column % 32, both(x0, y0), both(x1, y1));
    });
    __syncthreads();
    page.leave<64>(rows - top, [&](int card, int row) -> half* { return card ? nullptr : static_cast<half*>(output) + (top + row) * 2816 + blockIdx.x * 64; });
  }
};

template <int Width>
struct Add : vision_flash_add_t {
  __device__ __forceinline__ static constexpr int width() { return Width; }
  __device__ __forceinline__ uint4 left(int row, int k) const { return eight(halves(input) + row * Width + k); }
  __device__ __forceinline__ uint4 right(int column, int k) const { return eight(halves(weight) + (blockIdx.x * Side + column) * Width + k); }

  __device__ __forceinline__ void finish(const Tile (&total)[4][2], int top, Page&) const {
    each(total, [&](int row, int column, float x0, float x1, float y0, float y1) {
      if (top + row >= rows) return;
      column += blockIdx.x * Side;
      const half* more = halves(bias);
      const auto add = [&](int c, float x) {
        float* at = static_cast<float*>(past) + (top + row) * 1024 + c;
        *at += more ? fmaf(x, factor, __half2float(more[c])) : x * factor;
      };
      add(column, x0);
      add(column + 1, x1);
      add(column + 32, y0);
      add(column + 33, y1);
    });
  }
};

struct Widen : vision_flash_widen_t {
  __device__ __forceinline__ static constexpr int width() { return 9216; }
  __device__ __forceinline__ uint4 left(int row, int k) const { return eight(halves(input) + row * 9216 + k); }
  __device__ __forceinline__ uint4 right(int column, int k) const { return eight(halves(weight) + (blockIdx.x * Side + column) * 9216 + k); }

  __device__ __forceinline__ void finish(const Tile (&total)[4][2], int top, Page& page) const {
    const half* more = halves(bias) + blockIdx.x * Side;
    const auto gelu = [](float x) { return 0.5f * x * (1.f + erff(x * 0.7071067811865475f)); };
    each(total, [&](int row, int column, float x0, float x1, float y0, float y1) {
      page.put(row, column, gelu(x0 + __half2float(more[column])), gelu(x1 + __half2float(more[column + 1])));
      page.put(row, column + 32, gelu(y0 + __half2float(more[column + 32])), gelu(y1 + __half2float(more[column + 33])));
    });
    __syncthreads();
    page.leave<Side>(rows - top, [&](int card, int row) -> half* { return card ? nullptr : static_cast<half*>(output) + (top + row) * 5120 + blockIdx.x * Side; });
  }
};

struct Rows : vision_flash_rows_t {
  __device__ __forceinline__ static constexpr int width() { return 5120; }
  __device__ __forceinline__ uint4 left(int row, int k) const { return eight(halves(input) + row * 5120 + k); }
  __device__ __forceinline__ uint4 right(int column, int k) const { return eight(halves(weight) + (blockIdx.x * Side + column) * 5120 + k); }

  __device__ __forceinline__ void finish(const Tile (&total)[4][2], int top, Page& page) const {
    const half* more = halves(bias) + blockIdx.x * Side;
    each(total, [&](int row, int column, float x0, float x1, float y0, float y1) {
      page.put(row, column, x0 + __half2float(more[column]), x1 + __half2float(more[column + 1]));
      page.put(row, column + 32, y0 + __half2float(more[column + 32]), y1 + __half2float(more[column + 33]));
    });
    __syncthreads();
    page.leave<Side>(rows - top, [&](int card, int row) -> half* {
      const int cell = first + top + row;
      half* out = copy_of(*this, card);
      return out ? out + (1 + cell / across * (across + 1) + cell % across) * 5120 + blockIdx.x * Side : nullptr;
    });
  }
};

template <class Product>
__global__ __launch_bounds__(Count, 1) void product(Product a) {
  __shared__ __align__(16) Stage stage[2];
  Tile total[4][2]{};
  const int top = blockIdx.y * Side;
  sums(a, top, stage, total);
  a.finish(total, top, reinterpret_cast<Page&>(stage));
}

const Kernels kernels(product<Split>, product<Gate>, product<Add<1024>>, product<Add<2816>>, product<Widen>, product<Rows>);

template <class Product, class Door>
int32_t run(const char* name, const Door& d, int blocks, void* queue) {
  return launch(name, product<Product>, dim3(blocks, (d.rows + Side - 1) / Side), Count, Product{d}, queue);
}

}  // namespace
}  // namespace honeypot

using namespace honeypot;

int32_t vision_flash_split(const vision_flash_split_t* d, void* queue) {
  if (d->first + d->rows > d->all || d->columns > d->places || (d->all - 1) / d->columns >= d->places) return refuse("vision_flash_split", "a patch beyond the picture or the table of angles");
  return run<Split>("vision_flash_split", *d, 3072 / Side, queue);
}

int32_t vision_flash_gate(const vision_flash_gate_t* d, void* queue) { return run<Gate>("vision_flash_gate", *d, 2816 / 64, queue); }

int32_t vision_flash_add(const vision_flash_add_t* d, void* queue) {
  if (d->width == 1024) return run<Add<1024>>("vision_flash_add", *d, 1024 / Side, queue);
  if (d->width == 2816) return run<Add<2816>>("vision_flash_add", *d, 1024 / Side, queue);
  return refuse("vision_flash_add", "expected 1024 or 2816 columns");
}

int32_t vision_flash_widen(const vision_flash_widen_t* d, void* queue) { return run<Widen>("vision_flash_widen", *d, 5120 / Side, queue); }

int32_t vision_flash_rows(const vision_flash_rows_t* d, void* queue) {
  const int last = d->first + d->rows - 1;
  if (1 + last / d->across * (d->across + 1) + last % d->across + 2 > d->taken) return refuse("vision_flash_rows", "a cell beyond the picture's rows");
  return run<Rows>("vision_flash_rows", *d, 5120 / Side, queue);
}
