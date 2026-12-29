// SPDX-License-Identifier: Apache-2.0
// PLI Labs. Nemo 3891324fc1 gemm/prompt_tn.cuh and prompt_tn.cu,
// specialized to the Nano prompt product with a predicated last tile.
#pragma once
#include <cuda_fp16.h>
#include "../common/door.hpp"

namespace honeypot::nano_tn {
// FP16 inputs, FP32 accumulation. Each warp covers a rectangle of 16x16
// fragments. Each of the four lane groups owns an 8x8 quadrant.

__device__ __forceinline__ void dot(float* v,unsigned a,unsigned b,unsigned c,unsigned d) {
  asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7},{%8,%9},{%10,%11},{%0,%1,%2,%3,%4,%5,%6,%7};"
      :"+f"(v[0]),"+f"(v[1]),"+f"(v[2]),"+f"(v[3]),"+f"(v[4]),"+f"(v[5]),"+f"(v[6]),"+f"(v[7])
      :"r"(a),"r"(b),"r"(c),"r"(d));
}
__device__ __forceinline__ int swizzle(int r) {
  return r*4+((r&2)>>1)+((r&8)>>2);
}

template<int k, int BM, int BN, int WM, int WN, bool FullRows=false, int Pieces=1,
         bool Paired=false, class Job>
__device__ __forceinline__ void multiply(Job d, uint4* tile) {
  const int n=d.columns;
  const half* a=d.left();
  const half* b=d.right();
  constexpr int T=32*(BM/WM)*(BN/WN), A=4*BM/T, B=4*BN/T, S=4*(BM+BN);
  constexpr int R=WM/16,F=WN/16;
  static_assert(A*T==4*BM && B*T==4*BN && T%64==0 && k%32==0);
  const int t=threadIdx.x,w=t>>5,l=t&31;
  int m0=blockIdx.x*BM, n0=blockIdx.y*BN;
  int row=t/4,col=t%4;
  int ar=m0+row, br=n0+row;
  const uint4* x=reinterpret_cast<const uint4*>(a)+col;
  int sw=swizzle(row)^col;
  auto* y=reinterpret_cast<const uint4*>(b)+col;
  const int am=(w/(BN/WN))*WM, bn=(w%(BN/WN))*WN;
  const int lane=(l&3)+((l&16)>>2);
  const int ai=swizzle(am+lane+((l&4)<<1)), bi=4*BM+swizzle(bn+lane+(l&8));
  static_assert(k % (32 * Pieces) == 0);
  float acc[R][F][8]{}, sums[R][F][8]{};
  uint4 xa[A],yb[B];
  // An incomplete tile has the same product order as the full chunk.
  const int rows=d.rows;
  auto fetch=[&](int d) {
#pragma unroll
    for(int i=0;i<A;++i) {
      const int r=ar+i*(T/4);
      xa[i]=FullRows || r<rows ? x[r*(k/8)+d] : make_uint4(0,0,0,0);
    }
#pragma unroll
    for(int j=0;j<B;++j) {
      int r=br+j*(T/4);
      // The right edge of the GDP tile discards all columns past n.
      // Reuse the last valid row there, keeping bounds out of the loop.
      if constexpr (Paired) yb[j]=y[min(r,n-1)*(k/8)+d];
      else yb[j]=r<n ? y[r*(k/8)+d] : make_uint4(0,0,0,0);
    }
  };
  auto deposit=[&](int d) {
#pragma unroll
    for(int i=0;i<A;++i) tile[d+i*T+sw]=xa[i];
#pragma unroll
    for(int j=0;j<B;++j) tile[d+4*BM+j*T+sw]=yb[j];
  };
  fetch(0);
  deposit(0);
  __syncthreads();
  auto panel=[&](int kk, int phase, bool next) {
    if(next) fetch(kk/8+4);
#pragma unroll
    for(int q=0;q<4;++q) {
      uint4 av[R],bv[F];
#pragma unroll
      for(int i=0;i<R;++i) av[i]=tile[phase+i*64+(ai^q)];
#pragma unroll
      for(int j=0;j<F;++j) bv[j]=tile[phase+j*64+(bi^q)];
#pragma unroll
      for(int i=0;i<R;++i) {
#pragma unroll
        for(int j=0;j<F;++j)
          dot(acc[i][j],av[i].x,av[i].y,bv[j].x,bv[j].y);
      }
#pragma unroll
      for(int i=0;i<R;++i) {
#pragma unroll
        for(int j=0;j<F;++j)
          dot(acc[i][j],av[i].z,av[i].w,bv[j].z,bv[j].w);
      }
    }
    // The routed down projection uses the same 16 FP32 partial
    // products as half_rows. A different sum changes the expert input.
    if constexpr (Pieces > 1) {
      if ((kk + 32) % (k / Pieces) == 0) {
#pragma unroll
        for (int i=0; i<R; ++i)
#pragma unroll
          for (int j=0; j<F; ++j)
#pragma unroll
            for (int h=0; h<8; ++h) {
              sums[i][j][h] += acc[i][j][h];
              acc[i][j][h] = 0.f;
            }
      }
    }
    if(next) deposit(S-phase);
    __syncthreads();
  };
  if constexpr (Paired) {
    static_assert(FullRows && k%64 == 0);
    // Each pair returns to the first buffer.
#pragma unroll 1
    for(int kk=0;kk<k;kk+=64) {
      panel(kk,0,true);
      panel(kk+32,S,kk+64<k);
    }
  } else {
    int phase=0;
#pragma unroll 1
    for(int kk=0;kk<k;kk+=32) {
      panel(kk,phase,kk+32<k);
      phase=S-phase;
    }
  }
  auto& result = Pieces == 1 ? acc : sums;
  int rr=m0+am+((l&4)<<1)+((l&16)>>2)+(l&1);
  int cc=n0+bn+(l&8)+(l&2);
#pragma unroll
  for(int i=0;i<R;++i) {
#pragma unroll
    for(int j=0;j<F;++j) if(cc+j*16<n) {
#pragma unroll
      for(int h=0;h<8;h+=2) {
        const int row=rr+i*16+(h&2), col=cc+j*16+(h&4);
        if constexpr (FullRows) d.store(row,col,result[i][j][h],result[i][j][h+1]);
        else if (row<rows) d.store(row*n+col,result[i][j][h],result[i][j][h+1]);
      }
    }
  }
}

}  // namespace honeypot::nano_tn
