// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "door.hpp"
#include <cuda_fp16.h>

namespace honeypot::flash {
using Byte = unsigned char;
constexpr int H = 5120, V = 129280, N = 128;
__host__ __device__ constexpr int pad(int n) { return (n + 255) & ~255; }
__host__ __device__ constexpr int plane(int rows, int width) { return rows * width + pad(rows * width / 1024); }
template<class T> __device__ inline T* ptr(void* p) { return static_cast<T*>(p); }
template<class T> __device__ inline const T* ptr(const void* p) { return static_cast<const T*>(p); }
__device__ inline float bf(const void* p, int i) { return __uint_as_float(unsigned(ptr<unsigned short>(p)[i]) << 16); }
__device__ inline float round_b(float x) {
  unsigned u = __float_as_uint(x);
  return __uint_as_float((u + 32767 + ((u >> 16) & 1)) & 0xffff0000u);
}
__device__ inline float sig(float x) { return 1.f / (1.f + expf(-x)); }
__device__ inline float e8(Byte b) { return __uint_as_float(unsigned(b) << 23); }
__device__ inline float f8(Byte b) {
  int a = b & 127;
  float x = a < 8 ? a * (1.f/512) : __uint_as_float((a + 120*8) << 20);
  return (b & 128) ? -x : x;
}
__device__ inline Byte code(float x) {
  float v = fminf(fabsf(x),448.f);
  unsigned u = __float_as_uint(v);
  int b = v < 0.015625f ? __float2int_rn(v*512) : int((u + 0x7ffff + ((u >> 20)&1)) >> 20) - 960;
  return Byte(b | (x < 0 ? 128 : 0));
}
__device__ inline float f4(int c) {
  int a = c & 7;
  return (c & 8 ? -1.f : 1.f) * (a < 5 ? a*.5f : a == 5 ? 3.f : a == 6 ? 4.f : 6.f);
}
__device__ inline int nibble(float x) {
  float a = fminf(fabsf(x),6.f);
  int b = a < 2 ? __float2int_rn(2*a) : a < 4 ? 2 + __float2int_rn(a) : 4 + __float2int_rn(a*.5f);
  return b | (x < 0 ? 8 : 0);
}
__device__ inline float warpmax(float x, int n=32) {
  for(int j=n/2;j;j/=2) x=fmaxf(x,__shfl_xor_sync(~0u,x,j));
  return x;
}
__device__ inline float warp(float x) {
#pragma unroll
  for(int j=16;j;j/=2) x+=__shfl_xor_sync(~0u,x,j);
  return x;
}
// Exactly N threads call this and receive the same sum.
__device__ inline float sum(float x) {
  __shared__ float v[N/32];
  int t=threadIdx.x;
  x=warp(x);
  __syncthreads();
  if (!(t%32)) v[t/32]=x;
  __syncthreads();
  float r=0;
#pragma unroll
  for (int i=0;i<N/32;i++) r+=v[i];
  return r;
}
__device__ inline float quant(float x) {
  float m=warpmax(fabsf(x));
  float s=exp2f(ceilf(log2f(fmaxf(m,1.e-4f)/448.f)));
  return f8(code(x/s))*s;
}
__device__ inline float weight(const Byte* m,int row,int k,int n,int width) {
  return f8(m[row*width+k])*e8(m[n*width+(row/32)*(width/32)+k/32]);
}
template<class Read>
__device__ inline float linear(const Byte* m,int row,int n,int width,Read read) {
  float total=0;
  for(int k=threadIdx.x%32;k<width;k+=32)
    total+=quant(read(k))*weight(m,row,k,n,width);
  return warp(total);
}
__device__ inline float dot(const void* w,const half* x,int width) {
  float s=0;
  for(int k=threadIdx.x%32;k<width;k+=32) s+=bf(w,k)*float(x[k]);
  return warp(s);
}
__device__ inline float collapse(const float* x,const float* pre,int k) {
  return round_b(x[k]*pre[0]+x[k+H]*pre[1]+x[k+2*H]*pre[2]+x[k+3*H]*pre[3]);
}
__device__ inline int output() { return (blockIdx.x*blockDim.x+threadIdx.x)/32; }
__device__ inline bool lead() { return threadIdx.x%32==0; }
inline dim3 grid(int n,int rows) { return dim3((n+3)/4,rows); }
} // namespace honeypot::flash
