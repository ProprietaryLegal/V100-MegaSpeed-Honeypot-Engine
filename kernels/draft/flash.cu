// SPDX-License-Identifier: Apache-2.0
#include "../common/rotary.cuh"
#include "../include/draft_doors.h"

namespace {
using namespace honeypot::flash;
struct Head { const void *wide,*pre,*norm,*head; void* logits; };
// The same FP32 head applies to target and draft. A block shares a
// normalized read over a strip of the vocabulary.
__global__ void score(Head a) {
  int r=blockIdx.y,t=threadIdx.x;
  __shared__ float x[H];
  float s=0;
  for(int i=t;i<H;i+=N) {
    float v=collapse(ptr<float>(a.wide)+r*4*H,ptr<float>(a.pre)+r*4,i);
    x[i]=v; s+=v*v;
  }
  float scale=rsqrtf(sum(s)/H+1.e-20f);
  for(int i=t;i<H;i+=N) x[i]=round_b(x[i]*scale*bf(a.norm,i));
  __syncthreads();
  for(int j=t/32;j<32;j+=4) {
    int id=blockIdx.x*32+j;
    float v=0;
    for(int k=t%32;k<H;k+=32) v+=x[k]*bf(a.head,id*H+k);
    v=warp(v);
    if(lead()) ptr<float>(a.logits)[r*V+id]=v;
  }
}
__device__ int best(const float* x) {
  __shared__ float values[N];
  __shared__ int ids[N];
  int t=threadIdx.x, id=t;
  float maximum=-INFINITY;
  for(int j=t;j<V;j+=N) {
    float s=x[j];
    if(!isfinite(s)) { maximum=INFINITY; id=-1; }
    if(s>maximum) { maximum=s; id=j; }
  }
  values[t]=maximum; ids[t]=id; __syncthreads();
  for(int i=N/2;i;i/=2) {
    if(t<i && (values[t+i]>values[t] || (values[t+i]==values[t] && ids[t+i]<ids[t]))) {
      ids[t]=ids[t+i]; values[t]=values[t+i];
    }
    __syncthreads();
  }
  int result=ids[0]; __syncthreads();
  return result;
}
__global__ void accept(draft_verify_t a) {
  int t=threadIdx.x;
  int* out=ptr<int>(a.report);
  const int* meta=ptr<int>(a.meta);
  int keep=0,id=0;
  if(t<14) out[t]=t<2?meta[4+t]:-1;
  __syncthreads();
  for(int r=0;r<a.rows;r++) {
    id=best(ptr<float>(a.logits)+r*V);
    if(id<0) { keep=0; id=0; break; }
    if(!t) out[3+r]=id;
    keep++;
    if(keep==a.rows || id!=ptr<int>(a.words)[keep]) break;
  }
  if(!t) out[2]=keep;
  if(t<8) ptr<int>(a.next)[t]=t==1?meta[1]+meta[7]-a.rows+keep:t==7?5:meta[t];
  if(t<5) ptr<int>(a.noise)[t]=t?128799:id;
}
__global__ void project(draft_context_t a) {
  int r=blockIdx.y,j=output();
  float x=linear(ptr<Byte>(a.matrix),j,H,3*H,[&](int k){
    return float(ptr<half>(k<H?a.a:k<2*H?a.b:a.c)[r*H+k%H]);
  });
  if(lead()) ptr<half>(a.temp)[r*H+j]=round_b(x);
}
__global__ void remember(draft_context_t a) {
  int r=blockIdx.x,t=threadIdx.x,first=ptr<int>(a.meta)[1];
  int committed=a.next?ptr<int>(a.next)[1]-first:a.rows;
  if(r>=committed || r+256<committed) return;
  half* x=ptr<half>(a.temp)+r*H;
  normalize(x,H,ptr<Byte>(a.matrix)+plane(H,3*H));
  __shared__ half key[512];
  auto* w=ptr<Byte>(a.projection);
  for(int j=t/32;j<512;j+=4) {
    float v=linear(w,j,512,H,[&](int k){return float(x[k]);});
    if(lead()) key[j]=round_b(v);
  }
  __syncthreads();
  normalize(key,512,w+plane(512,H));
  for(int k=t;k<512;k+=N) ptr<half>(a.ring)[(first+r)%256*512+k]=quant(rotate(key[k],k,512,first+r,false));
}
struct Draw : draft_markov_t { int row; };
__device__ int previous(Draw a) { return a.row?max(0,ptr<int>(a.report)[8+a.row]):ptr<int>(a.noise)[0]; }
__global__ void mark(Draw a) {
  int j=output(),prev=previous(a);
  const auto* emb=ptr<Byte>(a.matrix)+2*H;
  const auto* w=emb+V*512;
  float s=0;
  for(int k=threadIdx.x%32;k<256;k+=32) s+=bf(emb,prev*256+k)*bf(w,j*256+k);
  s=warp(s);
  if(lead()) ptr<float>(a.logits)[a.row*V+j]+=s;
}
__global__ void draw(Draw a) {
  int id=best(ptr<float>(a.logits)+a.row*V), prev=previous(a);
  const auto* emb=ptr<Byte>(a.matrix)+2*H;
  const auto* w=emb+V*1024;
  float v=0;
  for(int k=threadIdx.x;k<H+256;k+=N) {
    float x=k<H?collapse(ptr<float>(a.wide)+4*H*a.row,ptr<float>(a.pre)+4*a.row,k):bf(emb,prev*256+k-H);
    v+=x*bf(w,k);
  }
  v=sum(v);
  if(!threadIdx.x) {
    if(id<0 || !isfinite(v)) ptr<int>(a.report)[2]=0;
    ptr<int>(a.report)[9+a.row]=id;
    ptr<float>(a.confidence)[a.row]=v;
  }
}
honeypot::Kernels kernels(score,accept,project,remember,mark,draw);
} // namespace

int32_t draft_verify(const draft_verify_t* d,void* q) {
  Head h{d->wide,d->pre,d->norm,d->head,d->logits};
  if(int e=honeypot::launch(__func__,score,dim3(V/32,d->rows),N,h,q)) return e;
  return honeypot::launch(__func__,accept,1,N,*d,q);
}
int32_t draft_context(const draft_context_t* d,void* q) {
  if(d->span!=plane(H,3*H)+2*H || d->bytes_kv!=plane(512,H)+1024)
    return honeypot::refuse(__func__,"draft projections");
  if(int e=honeypot::launch(__func__,project,grid(H,d->rows),N,*d,q)) return e;
  return honeypot::launch(__func__,remember,d->rows,N,*d,q);
}
int32_t draft_markov(const draft_markov_t* d,void* q) {
  if(d->span!=2*H+1024*V+2*(H+256)) return honeypot::refuse(__func__,"Markov extent");
  Head h{d->wide,d->pre,d->matrix,d->head,d->logits};
  if(int e=honeypot::launch(__func__,score,dim3(V/32,5),N,h,q)) return e;
  for(int i=0;i<5;i++) {
    Draw a{*d,i};
    if(int e=honeypot::launch(__func__,mark,grid(V,1),N,a,q)) return e;
    if(int e=honeypot::launch(__func__,draw,1,N,a,q)) return e;
  }
  return 0;
}

namespace {
__global__ void stamp(draft_spark_stamp_t a) {
  int t=blockIdx.x*N+threadIdx.x;
  const int first=ptr<int>(a.meta)[1];
  if(!t) *ptr<int>(a.kept)=a.following?ptr<int>(a.following)[1]-first:a.rows;
  if(t<4162) ptr<int>(a.clear)[t]=0;
  int r=t/32,k=t%32;
  if(r>=a.rows) return;
  if(!k) ptr<uint64_t>(a.positions)[r]=first+r;
  // Position < 2^20, so quadrant reduction in double suffices. Avoid
  // libdevice's unbounded-angle slow path and its local stack on Volta.
  double theta=double(first+r)*exp2(-0.4152410118609203*double(k));
  constexpr double quarter=1.57079632679489661923;
  double n=nearbyint(theta/quarter);
  double z=theta-n*quarter,z2=z*z;
  // On [-pi/4,pi/4] the first omitted term is below 4e-13.
  double x=1.,y=1.;
#pragma unroll
  for(int i=12;i>=2;i-=2) {
    x=1.-z2*x/(i*(i+1));
    y=1.-z2*y/(i*(i-1));
  }
  x*=z;
  double s=(int(n)&1)?y:x,c=(int(n)&1)?-x:y;
  if(int(n)&2) { s=-s; c=-c; }
  ptr<float>(a.angles)[64*r+k]=float(c);
  ptr<float>(a.angles)[64*r+32+k]=float(s);
}
__global__ void confirm(draft_spark_confirm_t a) {
  const int t=threadIdx.x,n=*ptr<int>(a.kept);
  const int* m=ptr<int>(a.meta);
  auto* ids=ptr<uint64_t>(a.tokens);
  int* out=ptr<int>(a.report);
  if(t<14) out[t]=t<2?m[t+4]:t==2?n:t<3+n?int(ids[t-3]):-1;
  if(t<8) ptr<int>(a.following)[t]=t==1?m[1]+m[7]-a.rows+n:t==7?5:m[t];
  if(t<5) ptr<int>(a.noise)[t]=t?128799:int(ids[n-1]);
}
__global__ void flat(draft_spark_flat_t a) {
  int t=threadIdx.x+N*blockIdx.x,r=t/H;
  const int* m=ptr<int>(a.meta);
  if(t<10) ptr<float>(a.trust)[t]=0;
  if(t<16) ptr<int>(a.control)[t]=!t&&a.anchor?*ptr<int>(a.anchor):
      t>=2&&t<=5?ptr<int>(a.dice)[t-2]:t>=6&&t<=10?INT_MIN:0;
  if(t<a.rows) ptr<uint64_t>(a.positions)[t]=m[1]+m[7]-a.rows+t+(a.anchor?1:0);
  if(a.hidden&&r<a.rows) ptr<float>(a.hidden)[t]=collapse(ptr<float>(a.wide)+4*H*r,ptr<float>(a.pre)+4*r,t%H);
}
__global__ void note(draft_spark_note_t a) {
  int t=threadIdx.x;
  if(t<5) {
    float value=ptr<float>(a.trust)[t+5];
    auto id=ptr<uint64_t>(a.tokens)[t];
    // The chain writes all ones for a guess that is not worth its row, so also for every one from the first certainty on that is no number: -2 tells the host.
    // The words of a round never hang on a guess. A guess that counts and has no certainty, or is no word, does not come from that chain.
    const bool none=id==~0ull,number=isfinite(value);
    if(!none&&(!number||id>=V)) atomicExch(ptr<int>(a.report)+2,0);
    ptr<int>(a.report)[9+t]=none&&!number?-2:int(id);
    ptr<float>(a.confidence)[t]=value;
  }
}
honeypot::Kernels adapters(stamp,confirm,flat,note);
}
int32_t draft_spark_stamp(const draft_spark_stamp_t* d,void* q) {
  int n=d->rows*32;
  return honeypot::launch(__func__,stamp,((n<4162?4162:n)+N-1)/N,N,*d,q);
}
int32_t draft_spark_confirm(const draft_spark_confirm_t* d,void* q) {
  return honeypot::launch(__func__,confirm,1,32,*d,q);
}
int32_t draft_spark_flat(const draft_spark_flat_t* d,void* q) {
  if(bool(d->wide)!=bool(d->hidden)||bool(d->pre)!=bool(d->hidden)) return honeypot::refuse(__func__,"rows to collapse, or none");
  return honeypot::launch(__func__,flat,d->hidden?d->rows*H/N:1,N,*d,q);
}
int32_t draft_spark_note(const draft_spark_note_t* d,void* q) {
  return honeypot::launch(__func__,note,1,32,*d,q);
}

namespace {
// The vocabulary is input-major. One warp streams four adjacent columns
// per lane, reusing them for all active rows. Reduce eight K stripes once.
template<int Rows>
__global__ void __launch_bounds__(256) vocabulary(draft_spark_logits_t a) {
  __shared__ float4 partial[Rows][8][32];
  int lane=threadIdx.x%32, warp=threadIdx.x/32;
  int width=a.columns/4, col=blockIdx.x*32+lane;
  if(col>=width) return; // only a quarter vocabulary has a partial tile
  const uint2* w=ptr<uint2>(a.matrix)+col;
  float4 acc[Rows]={};
#pragma unroll 4
  for(int k=warp;k<H;k+=8) {
    uint2 b=__ldg(w+k*width);
    float2 l=__half22float2(*reinterpret_cast<half2*>(&b.x));
    float2 h=__half22float2(*reinterpret_cast<half2*>(&b.y));
#pragma unroll
    for(int r=0;r<Rows;r++) {
      float x=__ldg(ptr<half>(a.input)+min(a.rows-1,r)*H+k);
      acc[r].x+=x*l.x; acc[r].y+=x*l.y;
      acc[r].z+=x*h.x; acc[r].w+=x*h.y;
    }
  }
#pragma unroll
  for(int r=0;r<Rows;r++) partial[r][warp][lane]=acc[r];
  __syncthreads();
  if(warp>=a.rows) return;
  float4 sum=partial[warp][0][lane];
#pragma unroll
  for(int i=1;i<8;i++) {
    float4 v=partial[warp][i][lane];
    sum.x+=v.x; sum.y+=v.y; sum.z+=v.z; sum.w+=v.w;
  }
  half2 pair[2]={__floats2half2_rn(sum.x,sum.y),__floats2half2_rn(sum.z,sum.w)};
  ptr<uint2>(a.output)[warp*width+col]=*reinterpret_cast<uint2*>(pair);
}
honeypot::Kernels heads(vocabulary<1>,vocabulary<3>,vocabulary<6>);
}
int32_t draft_spark_logits(const draft_spark_logits_t* d,void* q) {
  if(d->columns!=V&&d->columns!=V/4) return honeypot::refuse(__func__,"need one quarter or all words");
  auto kernel=d->rows==1?vocabulary<1>:d->rows<=3?vocabulary<3>:vocabulary<6>;
  return honeypot::launch(__func__,kernel,(d->columns+127)/128,256,*d,q);
}
