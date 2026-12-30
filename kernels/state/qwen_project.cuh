// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../round/half_rows.cuh"
#ifndef HONEYPOT_QWEN_WALK
#include "../common/tiles.cuh"
#include "../multiply/half_tiles.cuh"
#endif

namespace honeypot::qwen {

// Map each local row back into the intact matrix. All boundaries are
// multiples of eight, including the two eight-element Delta gates on TP4.
template <int Cards>
__device__ __forceinline__ int delta_column(int rank, int c) {
  constexpr int q = 2048 / Cards, v = 2 * q, b = 32 / Cards;
  if (c < v) return (c / q * Cards + rank) * q + c % q;
  if (c < 3 * v) return (c / v * Cards + rank) * v + c % v;
  const int gate = c - 3 * v;
  return 12288 + (gate / b * Cards + rank) * b + gate % b;
}

template <int Cards>
__device__ __forceinline__ int index_column(int rank, int c) {
  constexpr int queries = 8192 / Cards;
  if (c < queries) return rank * queries + c;
  const int side = c - queries;
  if (side >= 512) return 9216 + side - 512;
  return 8192 + (side / 256 * 2 + rank * 2 / Cards) * 256 + side % 256;
}

template <class Door, int Cards, bool Indexed>
struct Projection : Door {
  static constexpr int width = 2048;
  static constexpr int columns = Indexed ? 8192 / Cards + 1152 : 12352 / Cards;
  __device__ int source(int c) const {
    return Indexed ? index_column<Cards>(this->rank, c) : delta_column<Cards>(this->rank, c);
  }
  __device__ uint4 left(int r, int k) const {
    return *reinterpret_cast<const uint4*>(static_cast<const half*>(this->hidden) + r * width + k);
  }
  __device__ uint4 right(int c, int k) const {
    return *reinterpret_cast<const uint4*>(static_cast<const half*>(this->matrix) + source(c) * width + k);
  }
  __device__ void store(int r, int c, float x, float y) const {
    auto* p = static_cast<half*>(this->projected) + r * columns + c;
    *reinterpret_cast<half2*>(p) = __floats2half2_rn(x, y);
  }
};

template <class P>
__device__ __forceinline__ P panel(P p, int index) {
  int c = 8 * index;
  p.matrix = static_cast<const half*>(p.matrix) + (p.source(c) - c) * P::width;
  return p;
}

#ifndef HONEYPOT_QWEN_WALK
template <class P>
__global__ void project_heads(P p) {
  __shared__ project::Strip<false> room;
  project::multiply<false>(panel(p, blockIdx.x), blockIdx.x, threadIdx.x / 32, threadIdx.x % 32, room);
}

#endif

// One walk report per block. The two strips may straddle a head boundary.
template <class P, class Here>
__device__ __forceinline__ void project_step(Here& here, P p) {
  auto* strips = reinterpret_cast<project::Strip<false>*>(here.room());
  const int warp = threadIdx.x / 32, side = warp / 4;
  // Each lane requests one cache line of the first pair. The mixer
  // may still be writing hidden, but the matrix is already final.
  const int lane = threadIdx.x % 32, first = 2 * here.block() + side;
  const int col = 8 * first + lane % 8;
  if (col < P::columns) {
    const int offset = (4 * (warp % 4) + lane / 8) * (P::width / 16);
    const auto* w = static_cast<const half*>(p.matrix) + p.source(col) * P::width + offset;
    asm volatile("prefetch.global.L2 [%0];" :: "l"(w));
  }
  here.wait();
  for (int i = first; i < P::columns / 8; i += 2 * here.step().blocks) {
    project::multiply<false>(panel(p, i), i, warp % 4, threadIdx.x % 32, strips[side]);
    if (i + 2 * here.step().blocks < P::columns / 8) __syncthreads();
  }
  here.block_tells();
}

#ifndef HONEYPOT_QWEN_WALK
// A long prompt's rows: common/tiles.cuh. Each of them has the same bits in every prompt of so many rows or more.
constexpr int LongPrompt = 512;
template <class P>
struct Long : P {
  __device__ __forceinline__ const half* row(int r) const { return static_cast<const half*>(this->hidden) + size_t(r) * P::width; }
  __device__ __forceinline__ const half* column(int c) const { return static_cast<const half*>(this->matrix) + size_t(this->source(c)) * P::width; }
  __device__ __forceinline__ void store(int r, int c, const lines::Eight& v) const {
    *reinterpret_cast<uint4*>(static_cast<half*>(this->projected) + size_t(r) * P::columns + c) = lines::close(v);
  }
};

template <class P>
__global__ __launch_bounds__(128, 2) void project_long(Long<P> p) {
  tiles::multiply(p, 128 * blockIdx.y, 128 * blockIdx.x);
}

template <class P>
Kernels projections() {
  return Kernels(project_heads<P>, dense::few<P, 16>, dense::many<P, 16>, project_long<P>);
}

template <class P>
int project_rows(const char* name, P p, void* queue) {
  if (p.rows <= 8) return launch(name, project_heads<P>, P::columns / 8, 128, p, queue);
  if (p.rows < LongPrompt) return dense::run<16>(name, p, queue);
  if (uintptr_t(p.projected) % 16) return refuse(name, "a long prompt's results start at a multiple of sixteen bytes");
  return launch(name, project_long<P>, dim3((P::columns + 127) / 128, (p.rows + 127) / 128), 128, Long<P>{p}, queue);
}

template <bool Indexed, class Door>
int project_rank(const char* name, const Door& d, void* queue) {
  if ((d.cards != 2 && d.cards != 4) || d.rank < 0 || d.rank >= d.cards) return refuse(name, "invalid Qwen4 rank");
  if (d.cards == 2) return project_rows(name, Projection<Door, 2, Indexed>{d}, queue);
  return project_rows(name, Projection<Door, 4, Indexed>{d}, queue);
}
#endif
}  // namespace honeypot::qwen
