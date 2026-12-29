// SPDX-License-Identifier: Apache-2.0
// How fast a V100 reads its memory, by the size of the pieces that lie behind each other in one load instruction, and by how many such loads a warp has on their way.
//
// Every warp goes through a stretch of its own. An instruction asks for 32 x 16 bytes: one piece of 512, or 2 of 256, 4 of 128, 8 of 64, 16 of 32, from as many places of the stretch. As soon as
// a load is used, the next one goes out in its place. First table: the next instruction asks for what lies behind each piece. Second table: for pieces far from there, so that nobody asks for a
// piece's neighbours at about the same time.
//   nvcc -O3 -arch=sm_70 -o lines lines.cu && ./lines
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

constexpr int Laps = 5;
static void must(cudaError_t e) {
  if (e != cudaSuccess) fprintf(stderr, "%s\n", cudaGetErrorString(e)), exit(1);
}

template <int Deep>
__global__ void __launch_bounds__(256, 2) reads(const uint4* from, int instructions, int piece, int works, int step, uint32_t* out) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, each = piece / 16, places = 512 / piece;
  if (warp >= works) return;
  const size_t mine = size_t(blockIdx.x * works + warp) * instructions * 32;  // the warp's stretch
  const size_t stretch = size_t(instructions) * 32 / places;                  // and one place's part of it
  const uint4* const start = from + mine + (lane / each) * stretch + lane % each;
  int place = 0;
  const auto next = [&] {
    const uint4* const at = start + place * each;
    if ((place += step) >= instructions) place -= instructions;
    return __ldcs(at);
  };
  uint4 x[Deep], sum = {};
#pragma unroll
  for (int k = 0; k < Deep; ++k) x[k] = next();
#pragma unroll 1
  for (int i = Deep; i < instructions + Deep; i += Deep)
#pragma unroll
    for (int k = 0; k < Deep; ++k) {
      sum.x ^= x[k].x, sum.y ^= x[k].y, sum.z ^= x[k].z, sum.w ^= x[k].w;
      if (i + k < instructions) x[k] = next();
    }
  if ((sum.x ^ sum.y ^ sum.z ^ sum.w) == 0x12345678u) *out = sum.x;
}

template <int Deep>
void row(const uint4* from, size_t bytes, int blocks, int works, bool far, uint32_t* out, cudaStream_t queue) {
  printf("%4d x %d warps, %4.1f KB a warp, %4.0f KB in all:", blocks, works, Deep * .5, blocks * works * Deep * .5);
  for (int piece : {512, 256, 128, 64, 32}) {
    const int instructions = int(bytes / 512 / (blocks * works)) / 48 * 48, step = far ? instructions / 3 / 2 * 2 + 1 : 1;  // no divisor in common: instructions is a multiple of 48
    std::vector<double> found;
    for (int lap = 0; lap < Laps; ++lap) {
      cudaEvent_t a, b;
      must(cudaEventCreate(&a)), must(cudaEventCreate(&b)), must(cudaEventRecord(a, queue));
      reads<Deep><<<blocks, 256, 0, queue>>>(from, instructions, piece, works, step, out);
      must(cudaEventRecord(b, queue)), must(cudaEventSynchronize(b));
      float ms;
      must(cudaEventElapsedTime(&ms, a, b)), cudaEventDestroy(a), cudaEventDestroy(b);
      found.push_back(double(instructions) * 512 * blocks * works / ms / 1e6);
    }
    std::sort(found.begin(), found.end());
    printf("  %4.0f", found[Laps / 2]);
  }
  printf("\n");
}

int main() {
  constexpr size_t Bytes = size_t(128) << 20;
  uint4* from;
  uint32_t* out;
  must(cudaMalloc(&from, Bytes)), must(cudaMalloc(&out, 4)), must(cudaMemset(from, 0, Bytes));
  cudaStream_t queue;
  must(cudaStreamCreate(&queue));
  printf("GB/s by pieces of                                 512   256   128    64    32 bytes\n");
  for (bool far : {false, true}) {
    printf(far ? "each piece alone\n" : "one piece behind the other\n");
    for (int blocks : {80, 160})
      for (int works : {4, 8}) {
        row<2>(from, Bytes, blocks, works, far, out, queue);
        row<4>(from, Bytes, blocks, works, far, out, queue);
        row<8>(from, Bytes, blocks, works, far, out, queue);
        row<12>(from, Bytes, blocks, works, far, out, queue);
      }
  }
}
