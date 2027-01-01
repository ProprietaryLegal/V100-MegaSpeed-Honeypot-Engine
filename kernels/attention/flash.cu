// SPDX-License-Identifier: Apache-2.0
#include "../common/rotary.cuh"
#include "../include/attention_doors.h"

namespace {
using namespace honeypot::flash;
constexpr int QA=plane(1280,H), QB=QA+2560, KV=QB+plane(8192,1280);
__global__ void project(attention_latent_t a) {
  int j=output(),r=blockIdx.y;
  auto* w=ptr<Byte>(a.matrix);
  auto* x=ptr<half>(a.hidden)+H*r;
  bool low=j<1280;
  float v=linear(w+(low?0:KV),low?j:j-1280,low?1280:512,H,[&](int k){return float(x[k]);});
  if(lead()) (low?ptr<half>(a.low)+1280*r:ptr<half>(a.window)+512*r)[low?j:j-1280]=round_b(v);
}
__global__ void normalize_inputs(attention_latent_t a) {
  int r=blockIdx.y;
  auto* w=ptr<Byte>(a.matrix);
  if(!blockIdx.x) normalize(ptr<half>(a.low)+r*1280,1280,w+QA);
  else {
    half* x=ptr<half>(a.window)+r*512;
    normalize(x,512,w+KV+plane(512,H));
    for(int j=threadIdx.x;j<512;j+=N) x[j]=quant(rotate(x[j],j,512,ptr<int>(a.meta)[1]+r,a.indexed));
  }
}
__global__ void project_q(attention_latent_t a) {
  int j=output(),r=blockIdx.y;
  auto* x=ptr<half>(a.low)+1280*r;
  float v=linear(ptr<Byte>(a.matrix)+QB,j,8192,1280,[&](int k){return float(x[k]);});
  if(lead()) ptr<half>(a.query)[r*8192+j]=round_b(v);
}
__global__ void turn(attention_latent_t a) {
  int j=blockIdx.x*N+threadIdx.x,r=blockIdx.y;
  auto& v=ptr<half>(a.query)[r*8192+j];
  v=rotate(v,j%512,512,ptr<int>(a.meta)[1]+r,a.indexed);
}
__global__ void raw(attention_compress_t a) {
  int j=output(),r=blockIdx.y;
  float x=dot(ptr<Byte>(a.matrix)+2*H*j,ptr<half>(a.hidden)+r*H,H);
  if(lead()) ptr<float>(a.temp)[1024*r+j]=x;
}
template<int G,int D>
__device__ float compress_lane(float x,int k,Byte* row) {
  float m=warpmax(fabsf(x),G)/6.f;
  Byte code_s=G==16?code(fmaxf(m,1.f/512)):Byte(127+int(ceilf(log2f(fmaxf(m,0x1p-126f)))));
  float s=G==16?f8(code_s):e8(code_s);
  int c=nibble(x/s);
  int next=__shfl_xor_sync(~0u,c,1);
  if(row) {
    if(k%G==0) row[D/2+k/G]=code_s;
    if(!(k&1)) row[k/2]=c|(next<<4);
  }
  return round_b(f4(c)*s);
}
__global__ void compress(attention_compress_t a) {
  int r=blockIdx.x,p=ptr<int>(a.meta)[1]+r,t=threadIdx.x;
  if((p+1)%a.ratio) return;
  const auto* w=ptr<Byte>(a.matrix)+a.ratio*512*H*2;
  const float* x=ptr<float>(a.temp)+r*1024;
  auto* out=ptr<Byte>(a.cache)+(p/a.ratio)*356;
  __shared__ half z[512], key[128];
  for(int j=t;j<512;j+=N) {
    float v=x[j];
    if(a.ratio==2) {
      auto* prev=r?x-1024:ptr<float>(a.tails)+((p-1)%256)*1024;
      float g=sig(x[j+512]-prev[j+512]);
      v=prev[j]*(1.f-g)+v*g;
    }
    z[j]=round_b(v);
  }
  __syncthreads();
  normalize(z,512,w);
  for(int j=t/32;j<128;j+=4) {
    float v=dot(w+1024+j*1024,z,512);
    if(lead()) key[j]=round_b(v);
  }
  __syncthreads();
  normalize(key,128,w+1024+128*1024);
  int at=p+1-a.ratio;
  for(int j=t;j<512;j+=N) compress_lane<16,512>(rotate(z[j],j,512,at,true),j,out);
  compress_lane<32,128>(rotate(key[t],t,128,at,true),t,out+288);
}
__global__ void tails(attention_compress_t a) {
  int r=blockIdx.x,p=ptr<int>(a.meta)[1]+r;
  if(p%2 || r+256<a.rows) return;
  for(int j=threadIdx.x;j<1024;j+=N) ptr<float>(a.tails)[(p%256)*1024+j]=ptr<float>(a.temp)[r*1024+j];
}
template<int G,int D>
__device__ float decode(const Byte* p,int k) {
  Byte b=p[D/2+k/G];
  return f4(p[k/2]>>(4*(k%2)))*(G==16?f8(b):e8(b));
}
__global__ void index_projection(attention_select_t a) {
  int r=blockIdx.y,j=output();
  auto* w=ptr<Byte>(a.matrix);
  float x=j<4096?linear(w,j,4096,1280,[&](int k){return float(ptr<half>(a.low)[r*1280+k]);}):
    dot(w+plane(4096,1280)+2*H*(j-4096),ptr<half>(a.hidden)+r*H,H)/64;
  if(lead()) ptr<float>(a.temp)[r*8192+j]=round_b(x);
}
// The native projection is replicated. Keep its BF16 boundary, then
// arrange heads exactly as four ASKs and pad only the inactive rows.
__global__ void frame(attention_latent_frame_t a) {
  const int r=blockIdx.x,t=threadIdx.x;
  const bool live=r<a.rows;
  const int p=live ? ptr<int>(a.meta)[1]+a.first+r : 0;
  if(!t) {
    ptr<uint64_t>(a.positions)[r]=a.narrow && p>=16384 ? 16376+(p&7) : p;
    ptr<Byte>(a.valid)[r]=live;
  }
  if(!r && t<4) ptr<uint64_t>(a.stats)[t]=0;
  const float* x=ptr<float>(a.temp)+8192*r;
  for(int j=0;j<32;j++) {
    const int h=(j/8*6+r)*8+j%8;
    const float q=live?compress_lane<32,128>(rotate(x[128*j+t],t,128,p,true),t,nullptr):0.f;
    ptr<half>(a.query)[128*h+t]=q;
    if(!t) ptr<half>(a.weights)[h]=live?x[4096+j]:0.f;
  }
}
__global__ void remap(attention_latent_remap_t a) {
  int r=blockIdx.x;
  for(int i=threadIdx.x;i<512;i+=N) {
    int& p=ptr<int>(a.chosen)[512*r+i];
    if(p>=0) p=ptr<int>(a.blocks)[2048*r+p/8]*8+p%8;
  }
}
// The root is the least wanted item. A later position loses an equal score.
struct Top {
  int n,cap;
  float* values;
  int* ids;
  __device__ bool worse(int i,float s,int j) const {
    return values[i]<s || (values[i]==s && ids[i]>j);
  }
  __device__ void add(int id,float s) {
    int i;
    if(n==cap) {
      if(!worse(0,s,id)) return;
      i=0;
      while(2*i+1<n) {
        int j=2*i+1;
        if(j+1<n && worse(j+1,values[j],ids[j])) j++;
        if(!worse(j,s,id)) break;
        values[i]=values[j]; ids[i]=ids[j]; i=j;
      }
    } else {
      i=n++;
      while(i && !worse((i-1)/2,s,id)) {
        values[i]=values[(i-1)/2]; ids[i]=ids[(i-1)/2]; i=(i-1)/2;
      }
    }
    values[i]=s; ids[i]=id;
  }
  __device__ void finish() {
    for(int gap=n/2;gap;gap/=2) for(int i=gap;i<n;i++) {
      int id=ids[i],j=i;
      while(j>=gap && ids[j-gap]>id) { ids[j]=ids[j-gap]; j-=gap; }
      ids[j]=id;
    }
    for(int j=n;j<cap;j++) ids[j]=-1;
  }
};
__global__ void select_keys(attention_select_t a) {
  int r=blockIdx.x,p=ptr<int>(a.meta)[1]+r,n=(p+1)/a.ratio,t=threadIdx.x;
  int* picks=ptr<int>(a.chosen)+512*r;
  int* blocks=a.blocks?ptr<int>(a.blocks)+2048*r:nullptr;
  if(n<=512) {
    for(int j=t;j<512;j+=N) picks[j]=j<n?j:-1;
    if(a.level==1) for(int j=t;j<2048;j+=N) blocks[j]=j*8<n?j:-1;
    return;
  }
  __shared__ float q[4096], scores[N], peaks[2560];
  float* x=ptr<float>(a.temp)+8192*r;
  for(int j=t;j<4096;j+=N) q[j]=compress_lane<32,128>(rotate(x[j],t,128,p,true),t,nullptr);
  __syncthreads();
  Top one{0,512,peaks,picks}, large{0,2048,peaks+512,blocks};
  int count=a.level==2?min(n,16384):n;
  for(int b=0;b<count;b+=N) {
    int g=b+t;
    if(a.level==2) g=blocks[g/8]*8+g%8;
    float s=0;
    if(g>=0 && g<n) {
      auto* k=ptr<Byte>(a.cache)+g*356+288;
      for(int h=0;h<32;h++) {
        float v=0;
        for(int j=0;j<128;j++) v+=q[h*128+j]*decode<32,128>(k,j);
        s+=fmaxf(0.f,round_b(v))*x[4096+h];
      }
    }
    scores[t]=s;
    __syncthreads();
    if(!t) {
      float peak=-INFINITY;
      for(int j=0;j<N && b+j<count;j++) {
        int id=a.level==2?blocks[(b+j)/8]*8+j%8:b+j;
        if(id>=0 && id<n) one.add(id,scores[j]);
        peak=fmaxf(peak,scores[j]);
        if(a.level==1 && (j%8==7 || b+j==n-1)) {
          large.add((b+j)/8,b+j==n-1?INFINITY:peak); peak=-INFINITY;
        }
      }
    }
    __syncthreads();
  }
  if(!t) { one.finish(); if(a.level==1) large.finish(); }
}

__global__ void read_heads(attention_attend_t a) {
  int h=blockIdx.x,r=blockIdx.y,t=threadIdx.x;
  int first=ptr<int>(a.meta)[1],p=first+r;
  int lo=max(0,a.draft?first-128:p-127), rows=(a.draft?first+a.rows:p+1)-lo;
  const auto* chosen=a.chosen?ptr<int>(a.chosen)+r*512:nullptr;
  int extra=0;
  if(chosen) while(extra<512 && chosen[extra]>=0) extra++;
  int n=rows+extra;
  auto key=[&](int i,int k) {
    if(i>=rows) return decode<16,512>(ptr<Byte>(a.cache)+356*chosen[i-rows],k);
    int at=lo+i;
    return float(at<first?ptr<half>(a.ring)[at%256*512+k]:ptr<half>(a.window)[(at-first)*512+k]);
  };
  __shared__ float logit[640], scale,den;
  const auto* q=ptr<half>(a.query)+(16*r+h)*512;
  for(int i=t/32;i<n;i+=4) {
    float v=0;
    for(int k=t%32;k<512;k+=32) v+=float(q[k])*key(i,k);
    v=warp(v);
    if(lead()) logit[i]=v*rsqrtf(512.f);
  }
  __syncthreads();
  if(!t) {
    float peak=-INFINITY;
    for(int i=0;i<n;i++) peak=fmaxf(peak,logit[i]);
    scale=peak;
  }
  __syncthreads();
  float total=0;
  for(int i=t;i<n;i+=N) {
    float s=expf(logit[i]-scale);
    logit[i]=round_b(s); total+=s;
  }
  float mass=sum(total);
  if(!t) den=1.f/(mass+expf(ptr<float>(a.matrix)[h]-scale));
  __syncthreads();
  for(int k=t;k<512;k+=N) {
    float v=0;
    for(int j=0;j<n;j++) v+=key(j,k)*logit[j];
    float z=rotate(round_b(v*den),k,512,-p,a.cache!=nullptr);
    ptr<float>(a.temp)[r*10240+h*512+k]=quant(z);
  }
}
__global__ void group_out(attention_attend_t a) {
  int j=output(),r=blockIdx.y;
  auto* z=ptr<float>(a.temp)+r*10240;
  const Byte* w=ptr<Byte>(a.matrix)+256;
  float y=linear(w,j,2048,4096,[&](int k){return z[(j/1024)*4096+k];});
  if(lead()) z[8192+j]=round_b(y);
}
__global__ void result(attention_attend_t a) {
  int j=output(),r=blockIdx.y;
  auto* z=ptr<float>(a.temp)+r*10240+8192;
  float y=linear(ptr<Byte>(a.matrix)+256+plane(2048,4096),j,H,2048,[&](int k){return z[k];});
  if(lead()) ptr<half>(a.partial)[r*H+j]=y;
  // The first 512 outputs publish at most one generation of the ring.
  if(lead() && !a.draft && j<512 && r+256>=a.rows)
    ptr<half>(a.ring)[(ptr<int>(a.meta)[1]+r)%256*512+j]=ptr<half>(a.window)[r*512+j];
}
__global__ void raw_norm(attention_latent_raw_t a) {
  int t=threadIdx.x, r=blockIdx.x;
  auto* w=ptr<Byte>(a.matrix);
  if(r<a.rows) normalize(ptr<half>(a.low)+r*1280,1280,w+QA);
  else {
    for(int i=t;i<8192;i+=N) ptr<half>(a.query)[8192*r+i]=0;
    for(int i=t;i<512;i+=N) ptr<half>(a.raw)[512*r+i]=0;
  }
  if(!r) for(int i=t;i<512;i+=N) ptr<float>(a.norm)[i]=bf(w+KV+plane(512,H),i);
}
__global__ void prepare(attention_latent_clock_t a) {
  int t=blockIdx.x*N+threadIdx.x;
  if(t<192) {
    int r=t/32,i=t%32,p=ptr<int>(a.meta)[1]+a.first+r;
    if(!i) {
      ptr<uint64_t>(a.positions)[r]=p;
      ptr<Byte>(a.valid)[r]=r<a.rows;
    }
    float theta=p*powf(a.indexed?160000.f:10000.f,-i/32.f);
    if(a.indexed) theta*=1.f-0.9375f*fminf(1.f,fmaxf(0.f,(i-15)*.1f));
    float* turns=ptr<float>(a.angles)+64*r;
    sincosf(theta,turns+32+i,turns+i);
  }
  if(!a.scores) return;
  if(t<48) ptr<unsigned>(a.taken)[t]=0;
  if(t<7*512) ptr<half>(a.made)[t]=0;
  if(t<6*16*640) ptr<unsigned>(a.scores)[t]=~0u;
}
__global__ void native_groups(attention_latent_finish_t a) {
  int j=output(),r=blockIdx.y;
  const half* z=ptr<half>(a.seen)+8192*r+(j/1024)*4096;
  const Byte* w=ptr<Byte>(a.matrix)+256;
  float y=linear(w,j,2048,4096,[&](int k){return float(z[k]);});
  if(lead()) ptr<float>(a.temp)[r*10240+8192+j]=round_b(y);
}
__global__ void index_clock(attention_latent_index_clock_t a) {
  int t=threadIdx.x,r=t/32,k=t%32;
  int p=ptr<int>(a.meta)[1]+r;
  if(t<4) ptr<uint64_t>(a.stats)[t]=0;
  if(r>=a.rows) {
    for(int i=k;i<1024;i+=32) ptr<half>(a.query)[r*1024+i]=0;
    if(k<8) ptr<half>(a.weights)[r*8+k]=0;
  }
  if(!k) {
    ptr<Byte>(a.valid)[r]=r<a.rows;
    ptr<uint64_t>(a.positions)[r]=a.narrow && p>=16384 ? 16376+(p&7) : p;
  }
  float f=powf(160000.f,-k/32.f)*(1.f-0.9375f*fminf(1.f,fmaxf(0.f,(k-15)*.1f)));
  float* angle=ptr<float>(a.angles)+r*64;
  sincosf(p*f,angle+32+k,angle+k);
}
__global__ void prepare_both(attention_latent_clock_both_t a) {
  const bool indexed = blockIdx.x >= 2;
  const int t = (blockIdx.x & 1) * N + threadIdx.x;
  if (t >= 192) return;
  const int r = t / 32, i = t % 32, p = ptr<int>(a.meta)[1] + a.first + r;
  if (!i) {
    ptr<uint64_t>(indexed ? a.positions1 : a.positions0)[r] = p;
    ptr<Byte>(indexed ? a.valid1 : a.valid0)[r] = r < a.rows;
  }
  float theta = p * powf(indexed ? 160000.f : 10000.f, -i / 32.f);
  if (indexed) theta *= 1.f - 0.9375f * fminf(1.f, fmaxf(0.f, (i - 15) * .1f));
  float* turns = ptr<float>(indexed ? a.angles1 : a.angles0) + 64 * r;
  sincosf(theta, turns + 32 + i, turns + i);
}
honeypot::Kernels brought(index_clock,raw_norm,prepare,prepare_both,native_groups,frame,remap,project,normalize_inputs,project_q,turn,raw,compress,tails,index_projection,select_keys,read_heads,group_out,result);
} // namespace

int32_t attention_latent(const attention_latent_t* d,void* q) {
  if(d->span!=KV+plane(512,H)+1024) return honeypot::refuse(__func__,"projection extent");
  if(int e=honeypot::launch(__func__,project,grid(1792,d->rows),N,*d,q)) return e;
  if(int e=honeypot::launch(__func__,normalize_inputs,dim3(2,d->rows),N,*d,q)) return e;
  if(int e=honeypot::launch(__func__,project_q,grid(8192,d->rows),N,*d,q)) return e;
  return honeypot::launch(__func__,turn,dim3(8192/N,d->rows),N,*d,q);
}
int32_t attention_compress(const attention_compress_t* d,void* q) {
  if(d->span!=d->ratio*512*H*2+1024+128*1024+256 || (d->ratio==2)!=(d->tails!=nullptr))
    return honeypot::refuse(__func__,"compressor extent or tails");
  if(int e=honeypot::launch(__func__,raw,grid(512*d->ratio,d->rows),N,*d,q)) return e;
  if(int e=honeypot::launch(__func__,compress,d->rows,N,*d,q)) return e;
  return d->ratio==2?honeypot::launch(__func__,tails,d->rows,N,*d,q):0;
}
int32_t attention_select(const attention_select_t* d,void* q) {
  if(d->span!=plane(4096,1280)+32*H*2 || (d->level!=0)!=(d->blocks!=nullptr))
    return honeypot::refuse(__func__,"index extent or block list");
  if(int e=honeypot::launch(__func__,index_projection,grid(4128,d->rows),N,*d,q)) return e;
  return honeypot::launch(__func__,select_keys,d->rows,N,*d,q);
}
int32_t attention_attend(const attention_attend_t* d,void* q) {
  if(d->span!=256+plane(2048,4096)+plane(H,2048) || (d->cache!=nullptr)!=(d->chosen!=nullptr) ||
     (d->draft && (d->rows!=5 || d->cache))) return honeypot::refuse(__func__,"attention extent or window");
  if(int e=honeypot::launch(__func__,read_heads,dim3(16,d->rows),N,*d,q)) return e;
  if(int e=honeypot::launch(__func__,group_out,grid(2048,d->rows),N,*d,q)) return e;
  return honeypot::launch(__func__,result,grid(H,d->rows),N,*d,q);
}

int32_t attention_latent_frame(const attention_latent_frame_t* d,void* q) {
  if(d->span!=plane(4096,1280)+32*H*2 || d->first+d->rows>4092)
    return honeypot::refuse(__func__,"index frame shape");
  attention_select_t a{};
  a.matrix=d->matrix; a.low=d->low; a.hidden=d->hidden; a.temp=d->temp;
  if(int e=honeypot::launch(__func__,index_projection,grid(4128,d->rows),N,a,q)) return e;
  return honeypot::launch(__func__,frame,6,N,*d,q);
}
int32_t attention_latent_remap(const attention_latent_remap_t* d,void* q) {
  return honeypot::launch(__func__,remap,d->rows,N,*d,q);
}

int32_t attention_latent_raw(const attention_latent_raw_t* d,void* q) {
  if(d->span!=KV+plane(512,H)+1024) return honeypot::refuse(__func__,"projection extent");
  attention_latent_t a{};
  a.matrix=d->matrix; a.hidden=d->hidden; a.low=d->low; a.query=d->query; a.window=d->raw;
  if(int e=honeypot::launch(__func__,project,grid(1792,d->rows),N,a,q)) return e;
  if(int e=honeypot::launch(__func__,raw_norm,6,N,*d,q)) return e;
  return honeypot::launch(__func__,project_q,grid(8192,d->rows),N,a,q);
}
int32_t attention_latent_clock(const attention_latent_clock_t* d,void* q) {
  if(!d->scores!=!d->taken||!d->scores!=!d->made||(d->scores&&!d->indexed))
    return honeypot::refuse(__func__,"all three scratch banks or none, and none without picks");
  return honeypot::launch(__func__,prepare,d->scores?480:2,N,*d,q);
}
int32_t attention_latent_clock_both(const attention_latent_clock_both_t* d, void* q) {
  return honeypot::launch(__func__, prepare_both, 4, N, *d, q);
}
int32_t attention_latent_finish(const attention_latent_finish_t* d,void* q) {
  if(d->span!=256+plane(2048,4096)+plane(H,2048)) return honeypot::refuse(__func__,"output extent");
  if(int e=honeypot::launch(__func__,native_groups,grid(2048,d->rows),N,*d,q)) return e;
  attention_attend_t a{};
  a.matrix=d->matrix; a.temp=d->temp; a.partial=d->partial;
  a.draft=1; // latent_read or latent_near has published the window
  return honeypot::launch(__func__,result,grid(H,d->rows),N,a,q);
}

int32_t attention_latent_index_clock(const attention_latent_index_clock_t* d,void* q) {
  return honeypot::launch(__func__,index_clock,1,192,*d,q);
}
