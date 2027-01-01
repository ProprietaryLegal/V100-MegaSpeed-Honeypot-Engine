// SPDX-License-Identifier: Apache-2.0
// N blocks each load one word from the host's memory, `stride` bytes from block to block: do loads of one place wait for each other?
//   nvcc -O3 -std=c++20 -arch=sm_70 -o same_word same_word.cu && ./same_word
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#define GOOD(x) do { auto e = x; if (e) { fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e)); exit(1); } } while (0)
__global__ void one(const unsigned* host, int stride, unsigned* out) {
  const unsigned t0 = clock();
  const unsigned v = *(const volatile unsigned*)(host + blockIdx.x * stride);
  out[blockIdx.x] = (v == 0xffffffff) + (unsigned)clock() - t0;
}
int main() {
  unsigned* own; GOOD(cudaHostAlloc(&own, 84 << 20, cudaHostAllocMapped));
  unsigned* out; GOOD(cudaMalloc(&out, 4096));
  for (int blocks : {1, 5, 20, 80})
    for (int stride : {0, 1, 8, 16, 32, 64, 128, 1024}) {
      unsigned got[80];
      for (int lap = 0; lap < 3; ++lap) { one<<<blocks, 1>>>(own, stride, out); GOOD(cudaMemcpy(got, out, blocks * 4, cudaMemcpyDeviceToHost)); }
      std::sort(got, got + blocks);
      printf("%d blocks, %4d bytes apart: clocks %u/%u/%u\n", blocks, stride * 4, got[0], got[blocks / 2], got[blocks - 1]);
    }
}
