// SPDX-License-Identifier: Apache-2.0
// Which addresses of a 2 MiB page lie in the same slice of a V100's second cache.
//
// All 80 processors load 256 bytes at the page's start and 256 bytes k * 256 further on, at the same moment. If one slice holds both, that takes about twice as long. The places that share a
// slice with the first are a group under exclusive or, so the slice's number is made of parities of address bits: the masks that are even for all of the group.
//   nvcc -O3 -arch=sm_70 -o slices slices.cu && ./slices
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

constexpr int Places = 8192, Processors = 80, Page = 2 << 20;

__device__ __forceinline__ void meet(uint32_t* count, uint32_t upto) {
  __syncthreads();
  if (threadIdx.x == 0) {
    atomicAdd(count, 1u);
    uint32_t now;
    do asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(now) : "l"(count) : "memory");
    while (now < upto);
  }
  __syncthreads();
}

// For each k the cycles of a block's slowest warp.
__global__ void pairs(const char* page, uint32_t* count, uint32_t* took) {
  __shared__ uint32_t last;
  const char* const first = page + (threadIdx.x & 31) * 8;
  for (int k = 0; k < Places; ++k) {
    const char* const other = first + k * 256;
    if (threadIdx.x == 0) last = 0;
    meet(count, (2 * k + 1) * Processors);
    const uint32_t start = clock();
    unsigned long long x[8], sum = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(x[i]) : "l"(i & 1 ? other : first));
#pragma unroll
    for (int i = 0; i < 8; ++i) sum += x[i];
    if (sum == 0x123456789abcdefull) took[Places * Processors] = 1;  // never: so that the compiler keeps the loads
    __syncwarp();
    atomicMax(&last, uint32_t(clock()) - start);
    __syncthreads();
    if (threadIdx.x == 0) took[k * Processors + blockIdx.x] = last;
    meet(count, (2 * k + 2) * Processors);
  }
}

int main() {
  char* room;
  uint32_t *count, *took;
  cudaMalloc(&room, 4 * Page);
  cudaMalloc(&count, 4);
  cudaMalloc(&took, (Places * Processors + 1) * 4);
  cudaMemset(room, 0, 4 * Page);
  char* page = reinterpret_cast<char*>((reinterpret_cast<uintptr_t>(room) + Page - 1) & ~uintptr_t(Page - 1));
  for (int turn = 0; turn < 2; ++turn, page += Page) {
    std::vector<uint32_t> all(Places * Processors), middle(Places);
    for (int lap = 0; lap < 2; ++lap) {  // the second one counts: the first brings the lines and the addresses
      cudaMemset(count, 0, 4);
      pairs<<<Processors, 256>>>(page, count, took);
      cudaMemcpy(all.data(), took, all.size() * 4, cudaMemcpyDeviceToHost);
    }
    for (int k = 0; k < Places; ++k) {
      const auto from = all.begin() + k * Processors;
      std::nth_element(from, from + Processors / 2, from + Processors);
      middle[k] = from[Processors / 2];
    }
    std::vector<uint32_t> sorted = middle;
    std::sort(sorted.begin(), sorted.end());
    const uint32_t usual = sorted[Places / 2], edge = (usual + middle[0]) / 2;
    std::vector<int> same;
    std::vector<char> in(Places);
    for (int k = 0; k < Places; ++k)
      if (middle[k] > edge) same.push_back(k), in[k] = 1;
    size_t outside = 0;
    for (int a : same)
      for (int b : same) outside += !in[a ^ b];
    printf("a pair in one slice %u cycles, other pairs %u; %zu of %d places share the first one's slice, %zu sums of two are outside\n", middle[0], usual, same.size(), Places, outside);
    std::vector<int> made{0};
    for (int mask = 1; mask < Places; ++mask) {
      if (std::find(made.begin(), made.end(), mask) != made.end()) continue;
      if (std::any_of(same.begin(), same.end(), [&](int k) { return __builtin_parity(mask & k); })) continue;
      for (size_t i = 0, n = made.size(); i < n; ++i) made.push_back(made[i] ^ mask);
      printf("  a bit of the slice's number: the parity of address bits");
      for (int bit = 0; bit < 13; ++bit)
        if (mask >> bit & 1) printf(" %d", bit + 8);
      printf("\n");
    }
  }
  printf("%s\n", cudaGetErrorString(cudaGetLastError()));
}
