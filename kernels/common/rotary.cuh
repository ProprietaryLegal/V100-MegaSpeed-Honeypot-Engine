// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "deepseek.cuh"
namespace honeypot::flash {
__device__ inline float rotate(float x,int k,int n,int pos,bool indexed) {
  if(k<n-64) return x;
  int i=(k-n+64)/2;
  float angle=pos*powf(indexed?160000.f:10000.f,-i/32.f);
  // floor(d32)=15, ceil(d1)=25.
  if(indexed) angle*=1.f-0.9375f*fminf(1.f,fmaxf(0.f,(i-15)*.1f));
  float y=__shfl_xor_sync(~0u,x,1);
  // Reduce the bounded phase here. libdevice range reduction spills on sm_70.
  constexpr double tau=6.2831853071795864769;
  float reduced=float(double(angle)-nearbyint(double(angle)/tau)*tau);
  float sn,cs; __sincosf(reduced,&sn,&cs);
  return round_b(x*cs+(k&1?y:-y)*sn);
}
__device__ inline void normalize(half* x,int n,const Byte* weights) {
  float a=0;
  for(int i=threadIdx.x;i<n;i+=N) a+=float(x[i])*float(x[i]);
  float scale=rsqrtf(sum(a)/n+1.e-20f);
  __syncthreads();
  for(int i=threadIdx.x;i<n;i+=N) x[i]=round_b(float(x[i])*scale*bf(weights,i));
  __syncthreads();
}
} // namespace honeypot::flash
