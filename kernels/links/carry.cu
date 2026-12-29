// SPDX-License-Identifier: Apache-2.0
#include "mail.cuh"
#include "../common/deepseek.cuh"

namespace {
using namespace honeypot;
using namespace honeypot::links;
using namespace honeypot::flash;
constexpr int Most=6;
static_assert(Most*(sizeof(MailHead)+16*H)==496128);

__global__ void carry(links_carry_t a) {
  int r=blockIdx.x, t=threadIdx.x;
  Mail m{ptr<Box>(a.status),a.rank,4,Most,H/2,ptr<char>(a.mail0),ptr<char>(a.mail1),ptr<char>(a.mail2),ptr<char>(a.mail3)};
  unsigned turn=m.head(r).turn[0];
  const float* y=ptr<float>(a.mix)+r*20;
  // All rows fit concurrently even at the largest decode. As on the
  // other mail paths, the low bit tags this use of the double buffer.
  for(int j=t;j<H/2;j+=256) {
    float2 x=as_floats(ptr<unsigned>(a.partial)[r*(H/2)+j]);
    unsigned w=pack(x.x,x.y)|mark(turn);
#pragma unroll
    for(int k=0;k<4;k++) {
      auto* dst=m.row(k,a.rank,r,turn)+j;
      asm volatile("st.relaxed.sys.global.u32 [%0], %1;"::"l"(dst),"r"(w):"memory");
    }
  }
  // The next.cuh panel reader is 6656 wide. Request native FP32
  // stream rows here before consuming the incoming words.
  if(a.ahead) for(int j=r*256+t;j<24*4*H*4/128;j+=a.rows*256)
    asm volatile("prefetch.global.L2 [%0];"::"l"(ptr<Byte>(a.ahead)+j*128));
  for(int j=t;j<H/2;j+=256) {
    int word[]={j};
    unsigned result[1];
    words_of_all<4,1>(m,r,word,turn,result);
    float2 v=as_floats(result[0]);
#pragma unroll
    for(int b=0;b<2;b++) {
      float* x=ptr<float>(a.wide)+r*4*H+2*j+b;
      float p=x[0],q=x[H],s=x[2*H],z=x[3*H];
      for(int i=0;i<4;i++) x[i*H]=round_b(y[i]*(b?v.y:v.x)+p*y[i+4]+q*y[i+8]+s*y[i+12]+z*y[i+16]);
    }
  }
  __syncthreads();
  if(!t) m.head(r).turn[0]=turn+1;
}
Kernels brought(carry);
} // namespace
int32_t links_carry(const links_carry_t* d,void* q) {
  return honeypot::launch(__func__,carry,d->rows,256,*d,q);
}
