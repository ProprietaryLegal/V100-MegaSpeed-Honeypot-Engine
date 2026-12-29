// SPDX-License-Identifier: Apache-2.0
// What a tensor step (mma.sync.m8n8k4 with FP32 sums) costs on a V100: in one chain, where each waits for the one before, and in several chains beside each other; cycles a step of a warp, by the
// number of warps on a processor. And the same for the instructions that make the FP16 weights: hmul2 and three-way logic.
//   nvcc -O3 -std=c++17 -arch=sm_70 -o tensor tensor.cu && ./tensor
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void must(cudaError_t e) {
  if (e != cudaSuccess) fprintf(stderr, "%s\n", cudaGetErrorString(e)), exit(1);
}
constexpr int Turns = 256;

__device__ __forceinline__ void step(float (&v)[8], uint2 a, uint2 b) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3]), "+f"(v[4]), "+f"(v[5]), "+f"(v[6]), "+f"(v[7])
      : "r"(a.x), "r"(a.y), "r"(b.x), "r"(b.y));
}

// Kind 0: tensor steps. 1: hmul2. 2: three-way logic. 3: a tensor step and eight of each other kind.
template <int Kind, int Chains>
__global__ void __launch_bounds__(512) run(uint32_t* took, float* out, uint2 a, uint2 b) {
  float v[Chains][8] = {};
  uint32_t w[Chains][8];
#pragma unroll
  for (int c = 0; c < Chains; ++c)
#pragma unroll
    for (int i = 0; i < 8; ++i) w[c][i] = a.x + c * 8 + i + threadIdx.x;
  __syncthreads();
  const uint32_t start = clock();
#pragma unroll 1
  for (int n = 0; n < Turns; ++n)
#pragma unroll
    for (int k = 0; k < 4; ++k)
#pragma unroll
      for (int c = 0; c < Chains; ++c) {
        if (Kind == 0 || Kind == 3) step(v[c], a, b);
        if (Kind == 1 || Kind == 3)
#pragma unroll
          for (int i = 0; i < 8; ++i) asm volatile("mul.f16x2 %0, %0, %1;" : "+r"(w[c][i]) : "r"(b.x));
        if (Kind == 2 || Kind == 3)
#pragma unroll
          for (int i = 0; i < 8; ++i) asm volatile("lop3.b32 %0, %0, %1, %2, 0x6a;" : "+r"(w[c][i]) : "r"(b.x), "r"(b.y));
      }
  __syncthreads();
  const uint32_t end = clock();
  float all = 0;
#pragma unroll
  for (int c = 0; c < Chains; ++c)
#pragma unroll
    for (int i = 0; i < 8; ++i) all += v[c][i] + float(w[c][i]);
  if (threadIdx.x == 0) took[blockIdx.x] = end - start;
  if (all == 12345.f) out[0] = all;
}

template <int Kind, int Chains>
void one(const char* what, uint32_t* took, float* out, cudaStream_t queue) {
  printf("%-40s %d chains:", what, Chains);
  for (int warps : {1, 4, 8, 16}) {
    run<Kind, Chains><<<80, warps * 32, 0, queue>>>(took, out, {0x3c003c00, 0x34003400}, {0x2c002c00, 0x28002800});
    std::vector<uint32_t> t(80);
    must(cudaMemcpyAsync(t.data(), took, 320, cudaMemcpyDeviceToHost, queue)), must(cudaStreamSynchronize(queue));
    std::sort(t.begin(), t.end());
    const double steps = double(Turns) * 4 * Chains * (Kind == 0 || Kind == 3 ? 1 : 8);
    printf("  %6.2f", t[40] / steps);
  }
  printf("\n");
}

int main() {
  uint32_t* took;
  float* out;
  must(cudaMalloc(&took, 320)), must(cudaMalloc(&out, 4));
  cudaStream_t queue;
  must(cudaStreamCreate(&queue));
  printf("cycles until a warp's next one, by warps on a processor:       1       4       8      16\n");
  one<0, 1>("tensor step", took, out, queue);
  one<0, 2>("tensor step", took, out, queue);
  one<0, 4>("tensor step", took, out, queue);
  one<1, 1>("hmul2 (eight beside each other)", took, out, queue);
  one<2, 1>("three-way logic (eight beside each other)", took, out, queue);
  one<3, 1>("a tensor step, 8 hmul2, 8 logic", took, out, queue);
  one<3, 2>("a tensor step, 8 hmul2, 8 logic", took, out, queue);
}
