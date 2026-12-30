// SPDX-License-Identifier: Apache-2.0
#include "../include/experts_doors.h"
#include "../common/deepseek.cuh"

namespace {
using namespace honeypot::flash;
__global__ void choose(experts_rank_slots_t a) {
  __shared__ float u[384];
  int r=blockIdx.x, t=threadIdx.x;
  for(int j=t/32;j<a.count;j+=N/32) {
    float x=dot(ptr<Byte>(a.router)+2*j*H,ptr<half>(a.hidden)+r*H,H);
    if(lead()) u[j]=sqrtf(fmaxf(x,0.f)+log1pf(expf(-fabsf(x))));
  }
  __syncthreads();
  if(t) return;
  const bool picture=a.kinds && ptr<Byte>(a.kinds)[r];
  const auto* bias=ptr<float>(picture?a.picture_bias:a.bias);
  float s=1.e-20f;
  int base=r*a.picks;
  for(int k=0;k<a.picks;k++) {
    int best=0; float top=-INFINITY;
    for(int j=0;j<a.count;j++) {
      float x=u[j]+bias[j];
      if(x>top) { top=x; best=j; }
    }
    ptr<int>(a.ids)[base+k]=best;
    ptr<float>(a.gains)[base+k]=u[best];
    s+=u[best]; u[best]=-INFINITY;
  }
  for(int k=0;k<a.picks;k++) ptr<float>(a.gains)[base+k]*=1.5f/s;
}
// Stable counting sort. The first pass uses ids for the expert of each slot.
__global__ void order(experts_rank_slots_t a) {
  __shared__ int at[384];
  int* ids=ptr<int>(a.ids);
  int n=a.rows*a.picks;
  for(int i=0;i<a.count;i++) at[i]=0;
  for(int i=0;i<n;i++) at[ids[i]]++;
  int base=0;
  for(int i=0;i<a.count;i++) { int m=at[i]; at[i]=base; base+=m; }
  for(int i=0;i<n;i++) ptr<int>(a.perm)[at[ids[i]]++]=i;
  int j=0;
  auto* offsets=ptr<int>(a.offsets);
  offsets[0]=0;
  for(int i=0;i<a.count;i++) if(at[i]>offsets[j]) {
    ids[j]=i; offsets[++j]=at[i];
  }
  for(;j<n;j++) { ids[j]=-1; offsets[j+1]=n; }
}
constexpr int K=576, Whole=2304;
constexpr int Panels=2; // form of an expert in the fast round's planes
struct Expert {
  const Byte* data;
  int form;
  int number;
  __device__ int width() const { return form>=40?Whole:K; }
  __device__ int size() const {
    if(form<0) return plane(K,H);
    if(form<2) return H*K*(form?18:17)/32;
    return (Whole+H)*2 + 256 + (Whole*H/256)*2*form;
  }
};
__device__ Expert entry(experts_bank_t a,int slot) {
  auto* m=ptr<Byte>(a.matrix);
  if(slot>=a.rows*a.picks) return {m,-1};
  int lo=0,hi=min(a.count,a.rows*a.picks);
  auto* offsets=ptr<int>(a.offsets);
  while(lo+1<hi) {
    int j=(lo+hi)/2;
    if(offsets[j]<=slot) lo=j; else hi=j;
  }
  int number=ptr<int>(a.ids)[lo];
  if(a.up) return {m,Panels,number};
  auto line=ptr<unsigned>(a.lines)+4*number;
  return {line[3]&(1u<<a.rank)?m+line[1]:nullptr,int(line[0]),number};
}
// Output c and input k of matrix `index` (gate, up, down) of an expert in panels: 32 outputs to a panel, two groups of eight inputs
// to a lane's eight bytes, the even ones of a group first.
__device__ float panel(experts_bank_t a,int expert,int index,int c,int k) {
  bool last=index==2;
  size_t n=last?H:2*K, width=last?K:H;
  auto* codes=ptr<Byte>(last?a.down:a.up);
  auto* scales=codes+a.count*(n*width/2)+expert*(n*width/32);
  codes+=expert*(n*width/2);
  if(index==1) c+=K;
  int lane=c%4+c%32/8*4+c/4%2*16, tile=c/32, i=k%16;
  int at=i/8*8+i%8/2+i%2*4;
  Byte code=codes[((tile*(width/16)+k/16)*32+lane)*8+at/2]>>(4*(at%2));
  return f4(code)*e8(scales[(tile*(width/32)+k/32)*32+lane]);
}
__device__ float exl(const unsigned* m,int k,int c,int width,int bits) {
  int r=k%16, j=c%16;
  int i=(r%8/2)*8+j%8*32+r%2+r/8*2+j/8*4;
  int end=(i+1)*bits/16-1, word=end/32;
  auto tile=m+((k/16)*(width/16)+c/16)*(bits/2);
  unsigned v=__funnelshift_r(tile[word],tile[word?word-1:bits/2-1],31-(end%32));
  unsigned z=(v&65535)*0x83dcd12du;
  int d=__dp4a(z,0x01010101u,0u);
  return __half2float(__hfma(__int2half_rn(1024+d),__ushort_as_half(0x1eee),__ushort_as_half(0xc931)));
}
__device__ float had(float x,float* v) {
  int t=threadIdx.x;
  for(int i=1;i<N;i*=2) {
    __syncthreads(); v[t]=x; __syncthreads();
    x=(t&i)?v[t^i]-x:x+v[t^i];
  }
  return x*rsqrtf(float(N));
}
// One CTA owns one 128-wide output block. Trellis multiplication keeps
// both Hadamard transforms inside the block. Local 576 panels end in 64.
__device__ float multiply(experts_bank_t a,Expert e,int index,int first,const half* input) {
  __shared__ float v[N];
  int t=threadIdx.x, c=first+t;
  int n=index==2?H:e.width(), width=index==2?e.width():H;
  const auto* w=e.data+index*e.size();
  float acc=0;
  if(e.form>=40) {
    const auto* codes=ptr<unsigned>(w+2*(width+n)+256);
    for(int i=0;i<width;i+=N) {
      float x=had(float(input[i+t])*float(ptr<half>(w)[i+t]),v);
      __syncthreads(); v[t]=x; __syncthreads();
#pragma unroll 1
      for(int k=0;k<N;k++) acc+=v[k]*exl(codes,i+k,c,n,e.form);
    }
    return had(acc,v)*float(ptr<half>(w)[width+c]);
  }
  for(int i=0;i<width;i+=N) {
    float x=i+t<width?float(input[i+t]):0.f;
    __syncthreads(); v[t]=quant(x); __syncthreads();
    if(c<n) {
#pragma unroll 4
      for(int j=0;j<min(N,width-i);j++) {
        int k=i+j;
        float coeff;
        if(e.form<0) coeff=weight(w,c,k,n,width);
        else if(e.form==Panels) coeff=panel(a,e.number,index,c,k);
        else {
          int at=c*width+k;
          Byte s=w[n*width/2+at/(e.form?16:32)];
          coeff=f4(w[at/2]>>(4*(at%2)))*(e.form?f8(s)/256:e8(s));
        }
        acc+=v[j]*coeff;
      }
    }
  }
  return round_b(acc);
}
__device__ int original(experts_bank_t a,int slot) {
  return slot<a.rows*a.picks?ptr<int>(a.perm)[slot]:slot;
}
__global__ void up(experts_bank_t a) {
  int slot=blockIdx.y, base=blockIdx.x*N, i=base+threadIdx.x;
  Expert e=entry(a,slot);
  if(!e.data || base>=e.width()) return;
  int k=original(a,slot), r=e.form==-1?slot-a.rows*a.picks:k/a.picks;
  auto* x=ptr<half>(a.hidden)+r*H;
  float gate=fminf(10.f,multiply(a,e,0,base,x));
  float val=fminf(10.f,fmaxf(-10.f,multiply(a,e,1,base,x)));
  float gain=e.form==-1?1.f:ptr<float>(a.gains)[k];
  if(i<e.width()) ptr<half>(a.temp)[slot*Whole+i]=round_b(gate*sig(gate)*val*gain);
}
// Invert the stable permutation into the last 256 halves of each row.
__global__ void invert(experts_bank_t a) {
  int slot=blockIdx.x*N+threadIdx.x, n=a.rows*a.picks;
  if(slot<n) ptr<int>(a.temp)[a.rows*(Whole*7/2)+original(a,slot)]=slot;
}
__global__ void down(experts_bank_t a) {
  int r=blockIdx.y, base=blockIdx.x*N;
  float y=0;
  for(int i=0;i<=a.picks;i++) {
    int slot=i==a.picks?a.rows*a.picks+r:ptr<int>(a.temp)[a.rows*(Whole*7/2)+r*a.picks+i];
    Expert e=entry(a,slot);
    if(e.data) y+=multiply(a,e,2,base,ptr<half>(a.temp)+slot*Whole);
  }
  ptr<half>(a.partial)[r*H+base+threadIdx.x]=y;
}
honeypot::Kernels brought(choose,order,up,invert,down);
} // namespace
int32_t experts_rank_slots(const experts_rank_slots_t* d, void* q) {
  if(!((d->count==384 && d->picks==6)||(d->count==128 && d->picks==3)))
    return honeypot::refuse(__func__,"router shape");
  if(!d->kinds != !d->picture_bias)
    return honeypot::refuse(__func__,"kinds of rows and the pictures' bias, or neither");
  if(int e=honeypot::launch(__func__,choose,d->rows,N,*d,q)) return e;
  return honeypot::launch(__func__,order,1,1,*d,q);
}
int32_t experts_bank(const experts_bank_t* d, void* q) {
  if(!((d->count==384 && d->picks==6)||(d->count==128 && d->picks==3)))
    return honeypot::refuse(__func__,"bank shape");
  if(!d->up!=!d->down || !d->up==!d->lines)
    return honeypot::refuse(__func__,"lines, or both panels");
  if(int e=honeypot::launch(__func__,up,dim3(Whole/N,d->rows*(d->picks+1)),N,*d,q)) return e;
  if(int e=honeypot::launch(__func__,invert,(d->rows*d->picks+N-1)/N,N,*d,q)) return e;
  return honeypot::launch(__func__,down,dim3(H/N,d->rows),N,*d,q);
}
