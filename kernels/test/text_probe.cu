// SPDX-License-Identifier: Apache-2.0
// Minimal text-cache measurement probes for kernels/test/layer_text.py:
//   - small_moe_proxy (< 2 KB SASS): reads `read_bytes` of weights with __ldcs and writes `out_bytes`
//   - flush_text_64k (~64 KB straight-line SASS, 4 independent chains, 0 memory traffic, 1 block per SM)
//   - flush_text_113k (~113 KB straight-line SASS, 4 independent chains, 0 memory traffic, 1 block per SM)
#include <cuda_runtime.h>
#include <cstdint>

// Four independent non-foldable IMAD chains (4 SASS insns = 64 B per STEP4), 1 issue/clock per warp.
#define STEP4(x0, x1, x2, x3, a, b)                                     \
  asm volatile("mad.lo.u32 %0, %0, %1, %2;" : "+r"(x0) : "r"(a), "r"(b)); \
  asm volatile("mad.lo.u32 %0, %0, %1, %2;" : "+r"(x1) : "r"(a), "r"(b)); \
  asm volatile("mad.lo.u32 %0, %0, %1, %2;" : "+r"(x2) : "r"(a), "r"(b)); \
  asm volatile("mad.lo.u32 %0, %0, %1, %2;" : "+r"(x3) : "r"(a), "r"(b));
#define STEP16(x0, x1, x2, x3, a, b) STEP4(x0,x1,x2,x3,a,b) STEP4(x0,x1,x2,x3,a,b) STEP4(x0,x1,x2,x3,a,b) STEP4(x0,x1,x2,x3,a,b)
#define STEP64(x0, x1, x2, x3, a, b) STEP16(x0,x1,x2,x3,a,b) STEP16(x0,x1,x2,x3,a,b) STEP16(x0,x1,x2,x3,a,b) STEP16(x0,x1,x2,x3,a,b)
#define STEP256(x0, x1, x2, x3, a, b) STEP64(x0,x1,x2,x3,a,b) STEP64(x0,x1,x2,x3,a,b) STEP64(x0,x1,x2,x3,a,b) STEP64(x0,x1,x2,x3,a,b)
#define STEP1024(x0, x1, x2, x3, a, b) STEP256(x0,x1,x2,x3,a,b) STEP256(x0,x1,x2,x3,a,b) STEP256(x0,x1,x2,x3,a,b) STEP256(x0,x1,x2,x3,a,b)

namespace {

__global__ void __launch_bounds__(256, 2)
small_moe_proxy_kernel(const uint4* __restrict__ weights, size_t n_vec,
                       uint4* __restrict__ out, size_t out_vec) {
  const size_t tid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = size_t(gridDim.x) * blockDim.x;
  uint32_t acc = 0;
  for (size_t i = tid; i < n_vec; i += stride) {
    const uint4 v = __ldcs(weights + i);
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (tid < out_vec) {
    out[tid] = make_uint4(acc, acc, acc, acc);
  }
}

// 4096 straight-line IMAD insns * 16 B = 65,536 B (64 KB), 0 memory traffic.
__global__ void __launch_bounds__(32, 1) flush_text_64k_kernel(uint32_t* sink, uint32_t a, uint32_t b) {
  uint32_t x0 = a + threadIdx.x, x1 = b + blockIdx.x, x2 = (a ^ b) + threadIdx.x, x3 = (a + b) ^ blockIdx.x;
  STEP1024(x0, x1, x2, x3, a, b)
  STEP1024(x0, x1, x2, x3, a, b)
  STEP1024(x0, x1, x2, x3, a, b)
  STEP1024(x0, x1, x2, x3, a, b)
  const uint32_t r = x0 ^ x1 ^ x2 ^ x3;
  if (threadIdx.x == 0 && r == 0xdeadbeefu) *sink = r;
}

// 7168 straight-line IMAD insns * 16 B = 114,688 B (112 KB), 0 memory traffic.
__global__ void __launch_bounds__(32, 1) flush_text_113k_kernel(uint32_t* sink, uint32_t a, uint32_t b) {
  uint32_t x0 = a + threadIdx.x, x1 = b + blockIdx.x, x2 = (a ^ b) + threadIdx.x, x3 = (a + b) ^ blockIdx.x;
  STEP1024(x0, x1, x2, x3, a, b)
  STEP1024(x0, x1, x2, x3, a, b)
  STEP1024(x0, x1, x2, x3, a, b)
  STEP1024(x0, x1, x2, x3, a, b)
  STEP1024(x0, x1, x2, x3, a, b)
  STEP1024(x0, x1, x2, x3, a, b)
  STEP1024(x0, x1, x2, x3, a, b)
  const uint32_t r = x0 ^ x1 ^ x2 ^ x3;
  if (threadIdx.x == 0 && r == 0xdeadbeefu) *sink = r;
}

}  // namespace

extern "C" {

int32_t probe_small_moe(const void* weights, uint64_t read_bytes, void* out, uint64_t out_bytes, void* stream) {
  small_moe_proxy_kernel<<<160, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint4*>(weights), read_bytes / 16, static_cast<uint4*>(out), out_bytes / 16);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int32_t probe_flush_64k(void* sink, uint32_t a, uint32_t b, void* stream) {
  flush_text_64k_kernel<<<80, 32, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<uint32_t*>(sink), a, b);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int32_t probe_flush_113k(void* sink, uint32_t a, uint32_t b, void* stream) {
  flush_text_113k_kernel<<<80, 32, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<uint32_t*>(sink), a, b);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

}  // extern "C"
