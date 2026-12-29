// SPDX-License-Identifier: Apache-2.0
// PLI Labs' twelve-card build e1bc3acc3a2a355b, v41few/few.cu. Changed for Honeypot.
// A dense multiply for few rows on SM70 (VLLM_V41_FEW_ROWS): out[rows, n] = x[rows, k] w[k, n], all FP16, FP32 sums, k a multiple of 64.
//
// cuBLAS cuts a product into tiles of 128 x 128 outputs. A turn has 65 to about 1,000 rows, so its matrices of 1,024 to 1,792 columns make fewer tiles than the
// card has units, and the others stand still. Here a block makes a smaller tile, four warps, one on each quarter of a unit; what it needs of x and w for 64 numbers
// of k lies ready in shared memory while the loads of the next 64 are under way. Every sum is one chain in the order of k, four products a step, as in the cuBLAS
// programs that give the packed multiply's bytes (fixed_blas.EXACT): the same bits in every form and at every row count.
//
// MEASURED (r2pattn fewp1, fewt4, few5t, 2026-12-26): such a tile waits for its loads and stores in shared memory, not for its products (without the products the
// same time). Two warps of twice the size are slower (one warp a quarter waits for itself), and so is reading x and w through the first cache without the staging.
#include "../common/door.hpp"
#include "../include/attention_doors.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {
struct Few {
  const half* x;  // [rows, k], ldx halves apart, 16-byte aligned
  const half* w;  // [k, n], ldw halves apart, 16-byte aligned
  half* out;      // [rows, n], ldo halves apart
  int64_t ldx, ldw, ldo;
  int rows, k, n;
  int groups;     // so many products side by side: x lies k, w and out lie n halves behind the one before
};

__device__ __forceinline__ void mma(float (&v)[8], uint2 a, uint2 b) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3]), "+f"(v[4]), "+f"(v[5]), "+f"(v[6]), "+f"(v[7])
      : "r"(a.x), "r"(a.y), "r"(b.x), "r"(b.y));
}
__device__ __forceinline__ int least(int a, int b) { return a < b ? a : b; }

// A warp's tile is 16 A rows by 16 B columns, a block's High by Wide of them; Stage numbers of k lie in shared memory at a time, twice.
template <int A, int B, int High, int Wide, int Stage>
__global__ void __launch_bounds__(32 * High * Wide) multiply(const Few s) {
  constexpr int Threads = 32 * High * Wide, Rows = 16 * A * High, Columns = 16 * B * Wide, Steps = Stage / 4;
  constexpr int LoadsX = Rows * (Stage / 8) / Threads, LoadsW = Stage * (Columns / 8) / Threads;
  static_assert(LoadsX * Threads == Rows * (Stage / 8) && LoadsW * Threads == Stage * (Columns / 8));
  // [step][16 rows][row, turned on by the step so that a line of x goes to all banks]: four numbers of a row
  __shared__ uint2 sx[2][Steps][Rows / 16][16];
  // [step][16 columns][k in the step][half]: eight numbers of a line of w
  __shared__ uint4 sw[2][Steps][Columns / 16][4][2];
  const int tid = threadIdx.x, l = tid & 31, warp = tid >> 5;
  const half *x = s.x + int64_t(blockIdx.z) * s.k, *w = s.w + int64_t(blockIdx.z) * s.n;
  const int row0 = blockIdx.x * Rows, col0 = blockIdx.y * Columns;

  // Rows and columns behind the last are the last once more; nobody writes them.
  int fx[LoadsX], fw[LoadsW];
#pragma unroll
  for (int i = 0; i < LoadsX; ++i) {
    const int at = tid + i * Threads;
    fx[i] = least(row0 + at / (Stage / 8), s.rows - 1) * int(s.ldx) + at % (Stage / 8) * 8;
  }
#pragma unroll
  for (int i = 0; i < LoadsW; ++i) {
    const int at = tid + i * Threads;
    fw[i] = at / (Columns / 8) * int(s.ldw) + least(col0 + at % (Columns / 8) * 8, s.n - 8);
  }
  uint4 cx[LoadsX], cw[LoadsW];
  auto fetch = [&](int stage) {
    const half *nx = x + stage * Stage, *nw = w + stage * Stage * s.ldw;
#pragma unroll
    for (int i = 0; i < LoadsX; ++i) cx[i] = __ldg(reinterpret_cast<const uint4*>(nx + fx[i]));
#pragma unroll
    for (int i = 0; i < LoadsW; ++i) cw[i] = __ldg(reinterpret_cast<const uint4*>(nw + fw[i]));
  };
  auto keep = [&](int side) {
#pragma unroll
    for (int i = 0; i < LoadsX; ++i) {
      const int at = tid + i * Threads, row = at / (Stage / 8), eight = at % (Stage / 8);
      sx[side][2 * eight][row / 16][(row + 2 * eight) & 15] = make_uint2(cx[i].x, cx[i].y);
      sx[side][2 * eight + 1][row / 16][(row + 2 * eight) & 15] = make_uint2(cx[i].z, cx[i].w);
    }
#pragma unroll
    for (int i = 0; i < LoadsW; ++i) {
      const int at = tid + i * Threads, line = at / (Columns / 8), eight = at % (Columns / 8);
      sw[side][line / 4][eight / 2][line & 3][eight & 1] = cw[i];
    }
  };

  const int down = (l >> 2 & 1) * 8, right = l >> 3 & 1;  // the lane's panel among the warp's 2 x 2
  const int lane = down + (l & 3) + (l >> 4) * 4;         // its row of x in the 16
  const int high = warp % High * A, wide = warp / High * B;
  float acc[A][B][8] = {};
  const int stages = s.k / Stage;
  fetch(0);
  keep(0);
#pragma unroll 1
  for (int stage = 0; stage < stages; ++stage) {
    const int side = stage & 1;
    __syncthreads();
    if (stage + 1 < stages) fetch(stage + 1);
    uint2 a[A], b[B];
    auto take = [&](int step) {
#pragma unroll
      for (int i = 0; i < A; ++i) a[i] = sx[side][step][high + i][(lane + (step & ~1)) & 15];
#pragma unroll
      for (int j = 0; j < B; ++j) b[j] = reinterpret_cast<const uint2*>(sw[side][step][wide + j][l & 3])[right * 2 + (l >> 4)];
    };
    take(0);
#pragma unroll 4
    for (int step = 0; step < Steps; ++step) {
      uint2 p[A], q[B];
#pragma unroll
      for (int i = 0; i < A; ++i) p[i] = a[i];
#pragma unroll
      for (int j = 0; j < B; ++j) q[j] = b[j];
      if (step + 1 < Steps) take(step + 1);
#pragma unroll
      for (int i = 0; i < A; ++i)
#pragma unroll
        for (int j = 0; j < B; ++j) mma(acc[i][j], p[i], q[j]);
    }
    if (stage + 1 < stages) keep(side ^ 1);
  }
  half* out = s.out + int64_t(blockIdx.z) * s.n;
#pragma unroll
  for (int i = 0; i < A; ++i)
#pragma unroll
    for (int j = 0; j < B; ++j)
#pragma unroll
      for (int v = 0; v < 8; v += 2) {
        const int row = row0 + 16 * (high + i) + down + (l & 1) + (v & 2) + (l >> 4) * 4, col = col0 + 16 * (wide + j) + 8 * right + (v & 4) + (l & 2);
        if (row < s.rows && col < s.n)
          *reinterpret_cast<half2*>(out + row * s.ldo + col) = __floats2half2_rn(acc[i][j][v], acc[i][j][v + 1]);
      }
}

template <int A, int B>
int32_t start(const char* name, const Few& s, void* queue) {
  const dim3 grid((s.rows + 32*A - 1) / (32*A), (s.n + 32*B - 1) / (32*B), s.groups);
  return honeypot::launch(name, multiply<A,B,2,2,64>, grid, 128, s, queue);
}
}  // namespace

static honeypot::Kernels ready(multiply<2,2,2,2,64>, multiply<2,3,2,2,64>, multiply<4,2,2,2,64>);

int32_t attention_latent_few(const attention_latent_few_t* d, void* queue) {
  const int k = d->inner, n = d->columns, g = d->groups;
  if (k % 64 || n % 8) return honeypot::refuse(__func__, "need whole 64-wide steps and eight-column loads");
  const Few s{static_cast<const half*>(d->input), static_cast<const half*>(d->matrix),
              static_cast<half*>(d->output), g*k, g*n, g*n, d->rows, k, n, g};
  switch (d->tile) {
    case 0: return start<2,2>(__func__, s, queue);
    case 1: return start<2,3>(__func__, s, queue);
    case 2: return start<4,2>(__func__, s, queue);
    default: return honeypot::refuse(__func__, "unknown FEW_ROWS tile");
  }
}
