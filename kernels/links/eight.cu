// SPDX-License-Identifier: Apache-2.0
// End-of-half settle and Engram gather for multi-chat rounds of up to eight rows: bit-identical to links/six.cu and links/six_gather.cu.
#include "../common/settle.cuh"
#include "exchange.cuh"

namespace {
using namespace honeypot;
using links::Box;
using settle::add, settle::mul, settle::Hidden, settle::Cards, settle::Take;
constexpr int Pieces = streams::Pieces;

struct Round8 {
  static constexpr int Rows = 8, Picks = 6, N = 1, Slot = Hidden / 2 * Rows;
  static constexpr bool End = false;
  using Word = settle::Halves;

  __device__ __forceinline__ static void part(const Take& a, int row, unsigned (&w)[1]) {
    const int at = row * (Hidden / 2) + blockIdx.x * settle::Pairs + (threadIdx.x & 31);
    half2 v = a.part[at];
    if (a.routes) {
      const half2* route = a.routes + at + row * (Picks - 1) * (Hidden / 2);  // row's six routes are 6*row .. 6*row + 5
      const float* weight = a.weights + row * Picks;
      float2 sum = {0.f, 0.f};
#pragma unroll
      for (int i = 0; i < Picks; ++i) {
        const float2 u = as_floats(__ldcs(reinterpret_cast<const unsigned*>(route + i * (Hidden / 2))));
        const float by = __ldg(weight + i);
        sum = make_float2(fmaf(u.x, by, sum.x), fmaf(u.y, by, sum.y));
      }
      v = __hadd2(v, __floats2half2_rn(sum.x, sum.y));
    }
    w[0] = Word::escape(as_bits(v));
  }
  __device__ __forceinline__ static float2 whole(const unsigned (&w)[Cards][1]) {
    float2 sum = as_floats(w[0][0]);
#pragma unroll
    for (int r = 1; r < Cards; ++r) {
      const float2 v = as_floats(w[r][0]);
      sum.x = add(sum.x, v.x), sum.y = add(sum.y, v.y);
    }
    return __half22float2(__floats2half2_rn(sum.x, sum.y));
  }
  __device__ __forceinline__ static float more(float sum, float a, float b) { return add(sum, mul(a, b)); }
  __device__ __forceinline__ static float2 linear(const float2 (&n)[4], const float (&w)[4]) {
    float2 v{mul(n[0].x, w[0]), mul(n[0].y, w[0])};
#pragma unroll
    for (int i = 1; i < 4; ++i) v.x = more(v.x, n[i].x, w[i]), v.y = more(v.y, n[i].y, w[i]);
    return v;
  }
  __device__ __forceinline__ static float2 collapsed(const float2 (&n)[4], const float (&w)[4]) { return linear(n, w); }
  __device__ __forceinline__ static float dot(const float2 (&n)[4], const float2 (&w)[4]) {
    float x = mul(n[0].x, w[0].x), y = mul(n[0].y, w[0].y);
#pragma unroll
    for (int i = 1; i < 4; ++i) x = more(x, n[i].x, w[i].x), y = more(y, n[i].y, w[i].y);
    return add(x, y);
  }
  __device__ __forceinline__ static float squares(const float2 (&n)[4]) { return dot(n, n); }
  __device__ __forceinline__ static float square(float2 c) { return add(mul(c.x, c.x), mul(c.y, c.y)); }
  __device__ __forceinline__ static float length(const settle::Told& told, unsigned* fault) {
    const int lane = threadIdx.x & 31;
    float strip[4];
    told.hear(fault, strip, [&](unsigned (&v)[4]) {
      if (lane < Pieces) asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]) : "l"(told.row + apart(4 * lane)) : "memory");
    });
    const float piece = streams::piece_of(strip[0], strip[1], strip[2], strip[3]);
    float all = 0.f;
#pragma unroll
    for (int i = 0; i < Pieces; ++i) all = add(all, __shfl_sync(~0u, piece, i));
    return all;
  }
};

constexpr int GatherRows = 8, GatherThreads = 256, Quarter = 6400 / 8, Packs = GatherRows * Quarter;
constexpr unsigned Empty = 0x7f7f7f7fu;
struct alignas(16) GatherMail {
  unsigned turn[64];
  uint4 data[2][Cards][Packs];
};
static_assert(sizeof(GatherMail) == 819456);
struct GatherTake {
  GatherMail* mail[Cards];
  Box* status;
  const uint4* part;
  uint4* out;
  int rank, rows;
};
__device__ __forceinline__ unsigned long long now8() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ uint4 get8(const uint4* p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void send8(uint4* p, uint4 v) {
  asm volatile("st.volatile.global.v4.b32 [%0], {%1,%2,%3,%4};" : : "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ unsigned escape8(unsigned word) { return word ^ (__vcmpeq2(word, Empty) & 0x017f017fu); }
__device__ __forceinline__ bool absent8(uint4 v) { return __vcmpeq2(v.x, Empty) | __vcmpeq2(v.y, Empty) | __vcmpeq2(v.z, Empty) | __vcmpeq2(v.w, Empty); }

__global__ void gather8(const __grid_constant__ GatherTake a) {
  const int tid = threadIdx.x, index = blockIdx.x * GatherThreads + tid;
  GatherMail& mine = *a.mail[a.rank];
  const unsigned bank = mine.turn[blockIdx.x];
  if (index < a.rows * Quarter) {
    const uint4 own = a.part[index];
    const uint4 value = make_uint4(escape8(own.x), escape8(own.y), escape8(own.z), escape8(own.w));
#pragma unroll
    for (int r = 0; r < Cards; ++r)
      if (r != a.rank) send8(&a.mail[r]->data[bank][a.rank][index], value);
    uint4* out = a.out + index / Quarter * (Cards * Quarter) + index % Quarter;
    out[a.rank * Quarter] = own;
    const unsigned long long until = now8() + links::Patience;
#pragma unroll
    for (int r = 0; r < Cards; ++r) {
      if (r == a.rank) continue;
      uint4* slot = &mine.data[bank][r][index];
      uint4 w = get8(slot);
      while (absent8(w)) {
        if (now8() > until) {
          a.status->fault = 4u + r;
          break;
        }
        w = get8(slot);
      }
      out[r * Quarter] = w;
      send8(slot, make_uint4(Empty, Empty, Empty, Empty));
    }
  }
  __syncthreads();
  if (tid == 0) mine.turn[blockIdx.x] = bank ^ 1;
}

honeypot::Kernels brought(settle::settle<Round8>, gather8);
}  // namespace

int32_t links_eight_settle(const links_eight_settle_t* d, void* queue) {
  if (!d->routes != !d->weights) return refuse(__func__, "routes need their weights");
  const auto mail = [](void* m) { return static_cast<unsigned*>(m); };
  Take a{};
  a.mail[0] = mail(d->mail0), a.mail[1] = mail(d->mail1), a.mail[2] = mail(d->mail2), a.mail[3] = mail(d->mail3);
  a.fault = &static_cast<Box*>(d->status)->fault, a.rank = d->rank, a.rows = d->rows;
  a.part = static_cast<const half2*>(d->part), a.routes = static_cast<const half2*>(d->routes), a.weights = static_cast<const float*>(d->weights);
  a.wide = static_cast<float*>(d->wide), a.mix = static_cast<const float*>(d->mix), a.pre = static_cast<const float*>(d->pre), a.next = d->next;
  a.hidden = static_cast<half*>(d->hidden), a.sums = static_cast<float*>(d->sums), a.told = static_cast<unsigned*>(d->told);
  return settle::run<Round8>(__func__, a, queue);
}

int32_t links_eight_settle_tap(const links_eight_settle_tap_t* d, void* queue) {
  if (!d->routes != !d->weights) return refuse(__func__, "routes need their weights");
  const auto mail = [](void* m) { return static_cast<unsigned*>(m); };
  Take a{};
  a.mail[0] = mail(d->mail0), a.mail[1] = mail(d->mail1), a.mail[2] = mail(d->mail2), a.mail[3] = mail(d->mail3);
  a.fault = &static_cast<Box*>(d->status)->fault, a.rank = d->rank, a.rows = d->rows;
  a.part = static_cast<const half2*>(d->part), a.routes = static_cast<const half2*>(d->routes), a.weights = static_cast<const float*>(d->weights);
  a.wide = static_cast<float*>(d->wide), a.mix = static_cast<const float*>(d->mix), a.pre = static_cast<const float*>(d->pre), a.next = d->next;
  a.hidden = static_cast<half*>(d->hidden), a.sums = static_cast<float*>(d->sums), a.told = static_cast<unsigned*>(d->told);
  a.tap = static_cast<half*>(d->tap);
  return settle::run<Round8>(__func__, a, queue);
}

int32_t links_eight_gather(const links_eight_gather_t* d, void* queue) {
  const GatherTake take{
      {static_cast<GatherMail*>(d->mail0), static_cast<GatherMail*>(d->mail1), static_cast<GatherMail*>(d->mail2), static_cast<GatherMail*>(d->mail3)},
      static_cast<Box*>(d->status), static_cast<const uint4*>(d->part), static_cast<uint4*>(d->output), d->rank, d->rows};
  return launch_together(__func__, gather8, dim3((d->rows * Quarter + GatherThreads - 1) / GatherThreads), GatherThreads, take, queue);
}
