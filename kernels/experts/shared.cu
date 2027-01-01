// SPDX-License-Identifier: Apache-2.0
#include "../state/rows.cuh"
#include "../include/experts_doors.h"
#include "../common/tiles.cuh"
#include "../multiply/half_tiles.cuh"

namespace {
using namespace honeypot::rows;
namespace dense = honeypot::dense;

// Adjacent columns compute gate and up for the same hidden unit.
// Only the product is rounded, so no second intermediate is needed.
template <class D>
struct GateOf : D {
  static constexpr int width = 2048, columns = 1024;
  __device__ void side() const;
  __device__ uint4 left(int r, int k) const { return dense::eight(h(this->hidden) + r * width + k); }
  __device__ uint4 right(int c, int k) const {
    return dense::eight(h(c & 1 ? this->up : this->gate) + (c / 2) * width + k);
  }
  __device__ void store(int r, int c, float x, float y) const {
    h(this->middle)[r * 512 + c / 2] = __float2half_rn(silu(x) * y);
  }
};

template <class D>
struct GateTileOf : D {
  static constexpr int width = 2048, columns = 1024;
  __device__ __forceinline__ const half* row(int r) const { return h(this->hidden) + r * width; }
  __device__ __forceinline__ const half* column(int c) const {
    return h(c & 1 ? this->up : this->gate) + (c / 2) * width;
  }
  __device__ __forceinline__ void store(int r, int c, const honeypot::lines::Eight& e) const {
    const auto pair = [](float g0, float u0, float g1, float u1) {
      return honeypot::as_bits(__floats2half2_rn(silu(g0) * u0, silu(g1) * u1));
    };
    *reinterpret_cast<uint2*>(h(this->middle) + r * 512 + c / 2) =
        make_uint2(pair(e[0], e[1], e[2], e[3]), pair(e[4], e[5], e[6], e[7]));
  }
};

// One FP32 gain fits in each pair's destination. The down projection
// can consume and replace its own copy without waiting for another block.
template <class D>
__device__ void write_gain(D a, int r) {
  const int t = threadIdx.x;
  __shared__ float gain;
  if (t < 32) {
    const float value = dot(h(a.hidden) + r * 2048, h(a.bypass), 2048);
    if (!t) gain = sigmoid(value);
  }
  __syncthreads();
#pragma unroll
  for (int i = t; i < 1024; i += blockDim.x) f(a.result)[r * 1024 + i] = gain;
}

template <class D>
__global__ void bypass(D a) { write_gain(a, blockIdx.x); }

// Eight additional blocks share the gate launch. Each owns one row.
template <class D>
__device__ void GateOf<D>::side() const { write_gain(*this, blockIdx.x - columns / 8); }

using Gate = GateOf<experts_shared_t>;
using GateTile = GateTileOf<experts_shared_t>;
using GateTileParts = GateTileOf<experts_qwen_shared_one_t>;

struct Add : experts_shared_t {
  static constexpr int width = 512, columns = 2048;
  __device__ uint4 left(int r, int k) const { return dense::eight(h(middle) + r * width + k); }
  __device__ uint4 right(int c, int k) const { return dense::eight(h(down) + c * width + k); }
  __device__ void store(int r, int c, float x, float y) const {
    const int at = r * columns + c;
    auto* p = static_cast<uint32_t*>(result) + at / 2;
    const float gain = __uint_as_float(*p);
    const float a = f(routed)[at] + gain * x;
    const float b = f(routed)[at + 1] + gain * y;
    *p = honeypot::as_bits(__floats2half2_rn(a, b));
  }
};

struct AddTile : experts_shared_t {
  static constexpr int width = 512, columns = 2048;
  __device__ __forceinline__ const half* row(int r) const { return h(middle) + r * width; }
  __device__ __forceinline__ const half* column(int c) const { return h(down) + c * width; }
  __device__ __forceinline__ void store(int r, int c, const honeypot::lines::Eight& e) const {
    const int at = r * columns + c;
    auto* p = static_cast<uint32_t*>(result) + at / 2;
    const float gain = __uint_as_float(*p);
    const float* rt = f(routed) + at;
    honeypot::lines::Eight out;
#pragma unroll
    for (int i = 0; i < 8; ++i) out[i] = rt[i] + gain * e[i];
    *reinterpret_cast<uint4*>(p) = honeypot::lines::close(out);
  }
};

struct AddPartsTile : experts_qwen_shared_one_t {
  static constexpr int width = 512, columns = 2048;
  __device__ __forceinline__ const half* row(int r) const { return h(middle) + r * width; }
  __device__ __forceinline__ const half* column(int c) const { return h(down) + c * width; }
  __device__ __forceinline__ void store(int r, int c, const honeypot::lines::Eight& e) const {
    const int at = r * columns + c;
    auto* p = static_cast<uint32_t*>(result) + at / 2;
    const float gain = __uint_as_float(*p);
    const half* base = h(parts) + size_t(r) * 8 * columns + c;
    honeypot::lines::Eight out{};
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const honeypot::lines::Eight v = honeypot::lines::open(honeypot::lines::eight(base + k * columns));
#pragma unroll
      for (int i = 0; i < 8; ++i) out[i] += v[i];
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) out[i] += gain * e[i];
    *reinterpret_cast<uint4*>(p) = honeypot::lines::close(out);
  }
};

// 32 x 64 tensor-core tile (64 threads = 2 warps, 4 accumulators per warp) with the
// exact same linear K=32 HMMA.884 accumulation order as honeypot::tiles::multiply():
// bit-identical across 9..4096 rows while filling all 80 SMs at 64..512 rows.
template <class Product>
__device__ __forceinline__ void small_multiply_32x64(const Product& a, int first, int start) {
  static_assert(Product::width % 32 == 0 && Product::width >= 64);
  constexpr int Steps = Product::width / 32;
  constexpr int Rows = 4 * 32, Cols = 4 * 64, Turn = Rows + Cols;
  __shared__ uint4 room[2 * Turn];

  const int t = threadIdx.x, warp = t >> 5, l = t & 31;
  const int own = t >> 2, eighth = t & 3;
  const honeypot::Seat seat(l);

  const uint4* r_ptr[2];
  const uint4* c_ptr[4];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    r_ptr[i] = reinterpret_cast<const uint4*>(a.row(min(first + own + 16 * i, a.rows - 1))) + eighth;
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int cl = own + 16 * i;
    c_ptr[i] = reinterpret_cast<const uint4*>(a.column(min(start + honeypot::lines::column_of(cl), a.columns - 1))) + eighth;
  }

  uint4 r_in[2], c_in[4];
  const auto fetch = [&](int step) {
#pragma unroll
    for (int i = 0; i < 2; ++i) r_in[i] = r_ptr[i][4 * step];
#pragma unroll
    for (int i = 0; i < 4; ++i) c_in[i] = __ldg(c_ptr[i] + 4 * step);
  };
  int r_dst[2], c_dst[4];
#pragma unroll
  for (int i = 0; i < 2; ++i) r_dst[i] = honeypot::lines::spot(own + 16 * i, eighth);
#pragma unroll
  for (int i = 0; i < 4; ++i) c_dst[i] = Rows + honeypot::lines::spot(own + 16 * i, eighth);

  const auto put = [&](int buf) {
    uint4* const dst = room + buf * Turn;
#pragma unroll
    for (int i = 0; i < 2; ++i) dst[r_dst[i]] = honeypot::tiles::as_laid(own + 16 * i, r_in[i]);
#pragma unroll
    for (int i = 0; i < 4; ++i) dst[c_dst[i]] = honeypot::tiles::as_laid(own + 16 * i, c_in[i]);
  };

  fetch(0);
  put(0);
  honeypot::Tile sum[2][2]{};
  const uint2* const room2 = reinterpret_cast<const uint2*>(room);
  const int r_base0 = honeypot::tiles::place(warp * 16 + seat.line, 0);
  const int r_base1 = honeypot::tiles::place(warp * 16 + 8 + seat.line, 0);
  const int c_base = 2 * Rows + honeypot::tiles::place(seat.group * 8 + seat.line, 0);
  __syncthreads();

#pragma unroll 1
  for (int step = 0; step < Steps; ++step) {
    if (step + 1 < Steps) fetch(step + 1);
    const uint2* const src = room2 + (step & 1) * (2 * Turn);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const uint2 u0 = src[r_base0 ^ k];
      const uint2 u1 = src[r_base1 ^ k];
      const int cb = c_base ^ k;
      const uint2 v0 = src[cb];
      const uint2 v1 = src[cb + 256];
      sum[0][0].add_row_column(u0, v0);
      sum[0][1].add_row_column(u0, v1);
      sum[1][0].add_row_column(u1, v0);
      sum[1][1].add_row_column(u1, v1);
    }
    if (step + 1 < Steps) {
      put((step + 1) & 1);
      __syncthreads();
    }
  }

  const int c = start + honeypot::lines::column_of(seat);
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int r = first + warp * 16 + i * 8 + seat.row;
    if (r < a.rows) a.store(r, c, honeypot::lines::upper(sum[i][0], sum[i][1]));
    if (r + 2 < a.rows) a.store(r + 2, c, honeypot::lines::lower(sum[i][0], sum[i][1]));
  }
}

template <class D>
__global__ __launch_bounds__(128, 2) void shared_gate_tiles(GateTileOf<D> a) {
  honeypot::tiles::multiply(a, 128 * blockIdx.y, 128 * blockIdx.x);
}

__global__ __launch_bounds__(64, 5) void shared_gate_parts_small(GateTileParts a) {
  constexpr int gx = GateTileParts::columns / 64;
  const int tiles = gx * ((a.rows + 31) / 32);
  if (blockIdx.x >= tiles) {
    write_gain(a, blockIdx.x - tiles);
    return;
  }
  small_multiply_32x64(a, 32 * (blockIdx.x / gx), 64 * (blockIdx.x % gx));
}

__global__ __launch_bounds__(128, 2) void shared_add_tiles(AddTile a) {
  honeypot::tiles::multiply(a, 128 * blockIdx.y, 128 * blockIdx.x);
}

__global__ __launch_bounds__(128, 2) void shared_add_parts_tiles(AddPartsTile a) {
  honeypot::tiles::multiply(a, 128 * blockIdx.y, 128 * blockIdx.x);
}

__global__ __launch_bounds__(64, 5) void shared_add_parts_small(AddPartsTile a) {
  small_multiply_32x64(a, 32 * blockIdx.y, 64 * blockIdx.x);
}

honeypot::Kernels brought(dense::few<Gate, 16>, dense::many<Gate, 16>, bypass<experts_shared_t>, dense::few<Add, 8>, dense::many<Add, 8>,
                          shared_gate_tiles<experts_shared_t>, shared_add_tiles,
                          bypass<experts_qwen_shared_one_t>, shared_gate_tiles<experts_qwen_shared_one_t>, shared_add_parts_tiles,
                          shared_gate_parts_small, shared_add_parts_small);
}

int32_t experts_shared(const experts_shared_t* d, void* queue) {
  if (d->rows <= 8) {
    if (int e = honeypot::launch("experts_shared", dense::few<Gate, 16>, Gate::columns / 8 + d->rows, 128, Gate{*d}, queue)) return e;
  } else if (d->rows > 32) {
    const int gy = (d->rows + 127) / 128;
    if (int e = honeypot::launch("experts_shared", shared_gate_tiles<experts_shared_t>, dim3(GateTile::columns / 128, gy), 128, GateTile{*d}, queue)) return e;
    if (int e = honeypot::launch("experts_shared", bypass<experts_shared_t>, d->rows, 256, *d, queue)) return e;
    return honeypot::launch("experts_shared", shared_add_tiles, dim3(AddTile::columns / 128, gy), 128, AddTile{*d}, queue);
  } else {
    if (int e = dense::run<16>("experts_shared", Gate{*d}, queue)) return e;
    if (int e = honeypot::launch("experts_shared", bypass<experts_shared_t>, d->rows, 256, *d, queue)) return e;
  }
  return dense::run<8>("experts_shared", Add{*d}, queue);
}

int32_t experts_qwen_shared_one(const experts_qwen_shared_one_t* d, void* queue) {
  constexpr auto name = "experts_qwen_shared_one";
  if (d->rows < 9 || d->rows > 4096) return honeypot::refuse(name, "invalid rows");
  if (honeypot::bad_ptrs(d->hidden, d->parts, d->gate, d->up, d->down, d->bypass, d->middle, d->result))
    return honeypot::refuse(name, "null or misaligned pointer");
  if (d->rows <= 512) {
    const int gy = (d->rows + 31) / 32;
    if (int e = honeypot::launch(name, shared_gate_parts_small, (GateTileParts::columns / 64) * gy + d->rows, 64, GateTileParts{*d}, queue)) return e;
    return honeypot::launch(name, shared_add_parts_small, dim3(AddPartsTile::columns / 64, gy), 64, AddPartsTile{*d}, queue);
  }
  const int gy = (d->rows + 127) / 128;
  if (int e = honeypot::launch(name, shared_gate_tiles<experts_qwen_shared_one_t>, dim3(GateTileParts::columns / 128, gy), 128, GateTileParts{*d}, queue)) return e;
  if (int e = honeypot::launch(name, bypass<experts_qwen_shared_one_t>, d->rows, 256, *d, queue)) return e;
  return honeypot::launch(name, shared_add_parts_tiles, dim3(AddPartsTile::columns / 128, gy), 128, AddPartsTile{*d}, queue);
}
