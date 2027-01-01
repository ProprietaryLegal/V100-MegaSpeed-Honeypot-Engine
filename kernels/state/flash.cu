// SPDX-License-Identifier: Apache-2.0
#include "../common/deepseek.cuh"
#include "../include/state_doors.h"
#include "../links/mail.cuh"

namespace {
using namespace honeypot::flash;
__global__ void seed(state_seed_t d) {
  int r=blockIdx.y,k=blockIdx.x*N+threadIdx.x;
  float x=bf(d.table,ptr<int>(d.ids)[r]*H+k);
  for(int i=0;i<4;i++) ptr<float>(d.wide)[(4*r+i)*H+k]=x;
  if(k<4) ptr<float>(d.pre)[4*r+k]=k==0;
  if(k<20 && d.mix) ptr<float>(d.mix)[20*r+k]=k>=4 && (k-4)%5==0;
}
__global__ void project(state_engram_t d) {
  int j=output(),r=blockIdx.y;
  const Byte* f=ptr<Byte>(d.features)+r*24*264;
  float x=linear(ptr<Byte>(d.matrix),j,5*H,6144,[&](int k){
    const auto* p=f+(k/256)*264;
    return f8(p[k%256])*e8(p[256+(k%256)/32]);
  });
  if(lead()) ptr<float>(d.temp)[r*5*H+j]=round_b(x);
}
__global__ void apply(state_engram_t d) {
  int i=blockIdx.x,r=blockIdx.y;
  const Byte* w=ptr<Byte>(d.matrix)+plane(5*H,6144);
  const float* keys=ptr<float>(d.temp)+r*5*H;
  float* stream=ptr<float>(d.wide)+(r*4+i)*H;
  float a=0,b=0,c=0;
  for(int j=threadIdx.x;j<H;j+=N) {
    float x=stream[j],y=keys[i*H+j];
    a+=x*x; b+=y*y; c+=x*y*bf(w,i*H+j)*bf(w,(4+i)*H+j);
  }
  a=sum(a); b=sum(b); c=sum(c);
  float dot=c*rsqrtf(a/H+1.e-20f)*rsqrtf(b/H+1.e-20f)*rsqrtf(float(H));
  float gain=sig(copysignf(sqrtf(fmaxf(fabsf(dot),1.e-6f)),dot));
  for(int j=threadIdx.x;j<H;j+=N) stream[j]=round_b(stream[j]+gain*keys[4*H+j]);
}
__global__ void mix(state_sinkhorn_t d) {
  int r=blockIdx.x,t=threadIdx.x;
  const float* x=ptr<float>(d.wide)+r*4*H;
  const float* fn=ptr<float>(d.matrix);
  const float* scale=fn+24*4*H;
  const float* base=scale+64;
  float* pre=ptr<float>(d.pre)+4*r;
  float* y=ptr<float>(d.mix)+20*r;
  __shared__ float logits[24], incoming[4];
  if(t<4) incoming[t]=pre[t];
  float a=0;
  for(int i=t;i<4*H;i+=N) a+=x[i]*x[i];
  a=rsqrtf(sum(a)/(4*H)+1.e-20f);
  for(int j=t/32;j<24;j+=N/32) {
    float v=0;
    for(int i=t%32;i<4*H;i+=32) v+=x[i]*fn[j*4*H+i];
    v=warp(v);
    if(lead()) logits[j]=v*a*scale[j<4?0:j<8?1:2]+base[j];
  }
  __syncthreads();
  if(t<4) {
    pre[t]=sig(logits[t])+1.e-6f;
    y[t]=2*sig(logits[t+4]);
    float* row=logits+8+t*4;
    float peak=fmaxf(fmaxf(row[0],row[1]),fmaxf(row[2],row[3]));
    float den=0;
    for(int j=0;j<4;j++) den+=(row[j]=expf(row[j]-peak));
    for(int j=0;j<4;j++) row[j]=row[j]/den+1.e-6f;
  }
  for(int phase=0;phase<39;phase++) {
    __syncthreads();
    if(t<4) {
      int stride=phase%2?1:4;
      float* p=logits+8+(phase%2?4*t:t);
      float den=p[0]+p[stride]+p[2*stride]+p[3*stride]+1.e-6f;
      for(int j=0;j<4;j++) p[j*stride]/=den;
    }
  }
  __syncthreads();
  if(t<16) y[t+4]=logits[t+8];
  float b=0;
  for(int j=t;j<H;j+=N) {
    float v=collapse(x,incoming,j);
    b+=v*v;
  }
  b=rsqrtf(sum(b)/H+1.e-20f);
  for(int j=t;j<H;j+=N) ptr<half>(d.hidden)[r*H+j]=round_b(collapse(x,incoming,j)*b*bf(base+64,j));
}
__global__ void transport(state_transport_t d) {
  int r=blockIdx.y,k=blockIdx.x*N+threadIdx.x;
  float* x=ptr<float>(d.wide)+r*4*H+k;
  const float* y=ptr<float>(d.mix)+20*r;
  // The two-card cut must lose exactly the same marker bit as a real turn.
  float v=0;
  for(int i=0;i<d.shares;i++) {
    float u=ptr<half>(d.result)[(i*d.rows+r)*H+k];
    if(d.shares==4 && d.rows<=6 && !(k&1))
      u=honeypot::as_floats(honeypot::links::pack(u,0.f)).x;
    v+=u;
  }
  v=__half2float(__float2half_rn(v));
  float a=x[0],b=x[H],c=x[2*H],e=x[3*H];
  for(int i=0;i<4;i++) x[i*H]=round_b(y[i]*v+y[4+i]*a+y[8+i]*b+y[12+i]*c+y[16+i]*e);
}
__global__ void tap(state_tap_t d) {
  int r=blockIdx.y,k=blockIdx.x*N+threadIdx.x;
  const float* x=ptr<float>(d.wide)+r*4*H+k;
  // As flash_read_tap: the mean times 2^-6, rounded once. The mean itself goes beyond FP16 at some words, and one key of the drafter that is no number spoils its
  // next 128 rows.
  ptr<half>(d.mean)[r*H+k]=__float2half_rn((x[0]+x[H]+x[2*H]+x[3*H])*0x1p-8f);
}
__global__ void seed_stamp(state_seed_stamp_t d) {
  const int r = blockIdx.y, k = blockIdx.x * N + threadIdx.x;
  const float x = bf(d.table, ptr<int>(d.ids)[r] * H + k);
  for (int i = 0; i < 4; i++) ptr<float>(d.wide)[(4 * r + i) * H + k] = x;
  if (k < 4) ptr<float>(d.pre)[4 * r + k] = k == 0;
  if (k < 20) ptr<float>(d.mix)[20 * r + k] = k >= 4 && (k - 4) % 5 == 0;
  const int t = r * H + k;
  const int first = ptr<int>(d.meta)[1];
  if (!t) *ptr<int>(d.kept) = d.rows;
  if (t < 4162) ptr<int>(d.clear)[t] = 0;
  const int sr = t / 32, sk = t % 32;
  if (sr >= d.rows) return;
  if (!sk) ptr<uint64_t>(d.positions)[sr] = uint64_t(first + sr);
  const double theta = double(first + sr) * exp2(-0.4152410118609203 * double(sk));
  constexpr double quarter = 1.57079632679489661923;
  const double n = nearbyint(theta / quarter);
  const double z = theta - n * quarter, z2 = z * z;
  double sx = 1., sy = 1.;
#pragma unroll
  for (int i = 12; i >= 2; i -= 2) {
    sx = 1. - z2 * sx / (i * (i + 1));
    sy = 1. - z2 * sy / (i * (i - 1));
  }
  sx *= z;
  double s = (int(n) & 1) ? sy : sx, c = (int(n) & 1) ? -sx : sy;
  if (int(n) & 2) { s = -s; c = -c; }
  ptr<float>(d.angles)[64 * sr + sk] = float(c);
  ptr<float>(d.angles)[64 * sr + 32 + sk] = float(s);
}
__global__ void seed_stamp_many(state_seed_stamp_many_t d) {
  const int r = blockIdx.y, k = blockIdx.x * N + threadIdx.x;
  const int c = r / 5, lr = r - c * 5;
  const int* const ids = ptr<int>(c == 0 ? d.ids0 : c == 1 ? d.ids1 : c == 2 ? d.ids2 : d.ids3);
  const float x = bf(d.table, ids[lr] * H + k);
  for (int i = 0; i < 4; i++) ptr<float>(d.wide)[(4 * r + i) * H + k] = x;
  if (k < 4) ptr<float>(d.pre)[4 * r + k] = k == 0;
  if (k < 20) ptr<float>(d.mix)[20 * r + k] = k >= 4 && (k - 4) % 5 == 0;
  const int t = lr * H + k;
  const int first = ptr<int>(c == 0 ? d.meta0 : c == 1 ? d.meta1 : c == 2 ? d.meta2 : d.meta3)[1];
  if (!t) *ptr<int>(c == 0 ? d.kept0 : c == 1 ? d.kept1 : c == 2 ? d.kept2 : d.kept3) = 5;
  if (t < 4162) ptr<int>(c == 0 ? d.clear0 : c == 1 ? d.clear1 : c == 2 ? d.clear2 : d.clear3)[t] = 0;
  const int sr = t / 32, sk = t % 32;
  if (sr >= 5) return;
  if (!sk) ptr<uint64_t>(c == 0 ? d.positions0 : c == 1 ? d.positions1 : c == 2 ? d.positions2 : d.positions3)[sr] = uint64_t(first + sr);
  const double theta = double(first + sr) * exp2(-0.4152410118609203 * double(sk));
  constexpr double quarter = 1.57079632679489661923;
  const double n = nearbyint(theta / quarter);
  const double z = theta - n * quarter, z2 = z * z;
  double sx = 1., sy = 1.;
#pragma unroll
  for (int i = 12; i >= 2; i -= 2) {
    sx = 1. - z2 * sx / (i * (i + 1));
    sy = 1. - z2 * sy / (i * (i - 1));
  }
  sx *= z;
  double s = (int(n) & 1) ? sy : sx, cv = (int(n) & 1) ? -sx : sy;
  if (int(n) & 2) { s = -s; cv = -cv; }
  float* const ang = ptr<float>(c == 0 ? d.angles0 : c == 1 ? d.angles1 : c == 2 ? d.angles2 : d.angles3);
  ang[64 * sr + sk] = float(cv);
  ang[64 * sr + 32 + sk] = float(s);
}
honeypot::Kernels brought(seed,seed_stamp,seed_stamp_many,project,apply,mix,transport,tap);
} // namespace
int32_t state_seed(const state_seed_t* d, void* q) {
  return honeypot::launch(__func__,seed,dim3(H/N,d->rows),N,*d,q);
}
int32_t state_seed_stamp(const state_seed_stamp_t* d, void* q) {
  return honeypot::launch(__func__,seed_stamp,dim3(H/N,d->rows),N,*d,q);
}
int32_t state_seed_stamp_many(const state_seed_stamp_many_t* d, void* q) {
  if (d->chats < 2 || d->chats > 4) return honeypot::refuse(__func__, "chats must lie in 2..=4");
  const void* is[4] = {d->ids0, d->ids1, d->ids2, d->ids3};
  const void* ms[4] = {d->meta0, d->meta1, d->meta2, d->meta3};
  void* ks[4] = {d->kept0, d->kept1, d->kept2, d->kept3};
  void* ps[4] = {d->positions0, d->positions1, d->positions2, d->positions3};
  void* as[4] = {d->angles0, d->angles1, d->angles2, d->angles3};
  void* cs[4] = {d->clear0, d->clear1, d->clear2, d->clear3};
  for (int c = 0; c < 4; ++c) {
    if (c < d->chats) {
      if (!is[c] || !ms[c] || !ks[c] || !ps[c] || !as[c] || !cs[c])
        return honeypot::refuse(__func__, "missing active chat operand");
    } else if (is[c] || ms[c] || ks[c] || ps[c] || as[c] || cs[c]) {
      return honeypot::refuse(__func__, "extra inactive chat operand");
    }
  }
  return honeypot::launch(__func__, seed_stamp_many, dim3(H / N, d->chats * 5), N, *d, q);
}
int32_t state_engram(const state_engram_t* d, void* q) {
  if(d->span!=plane(5*H,6144)+16*H) return honeypot::refuse(__func__,"Engram extent");
  if(int e=honeypot::launch(__func__,project,grid(5*H,d->rows),N,*d,q)) return e;
  return honeypot::launch(__func__,apply,dim3(4,d->rows),N,*d,q);
}
int32_t state_sinkhorn(const state_sinkhorn_t* d, void* q) {
  if(d->span!=24*4*H*4+512+H*2) return honeypot::refuse(__func__,"stream extent");
  return honeypot::launch(__func__,mix,d->rows,N,*d,q);
}
int32_t state_transport(const state_transport_t* d, void* q) {
  return honeypot::launch(__func__,transport,dim3(H/N,d->rows),N,*d,q);
}
int32_t state_tap(const state_tap_t* d, void* q) {
  return honeypot::launch(__func__,tap,dim3(H/N,d->rows),N,*d,q);
}
