// SPDX-License-Identifier: Apache-2.0
// The end of a half of a DeepSeek layer for a round of up to six rows, and the start of the next one (common/settle.cuh). PLI Labs' twelve-card
// build e1bc3acc3a2a355b: v41late6/settle.cu. The same sums in the same order. Changed, beside the cut: fewer rows than six; gains and transport
// of a row together, the norm as the pack has it; a wait that ends says so in this card's box as our other links do.
#include "../common/settle.cuh"
#include "exchange.cuh"

namespace {
using namespace honeypot;
using settle::add, settle::mul, settle::Hidden, settle::Cards, settle::Take;
constexpr int Pieces = streams::Pieces;

// Every product and every sum is rounded.
struct Round {
  static constexpr int Rows = streams::Rows, N = 1, Slot = Hidden / 2 * Rows;
  static constexpr bool End = false;
  using Word = settle::Halves;

  // A word of this card's part. After the experts: the shared expert's row plus the weighted sum of the row's six routes, FP32 with one
  // rounding a product and addition, rounded once itself. Nothing else reads the routes, so they leave the second cache first.
  __device__ __forceinline__ static void part(const Take& a, int row, unsigned (&w)[1]) {
    const int at = row * (Hidden / 2) + blockIdx.x * settle::Pairs + (threadIdx.x & 31);
    half2 v = a.part[at];
    if (a.routes) {
      const half2* route = a.routes + at + row * (Rows - 1) * (Hidden / 2);  // the row's routes are 6 row to 6 row + 5
      const float* weight = a.weights + row * Rows;
      float2 sum = {0.f, 0.f};
#pragma unroll
      for (int i = 0; i < Rows; ++i) {
        const float2 u = as_floats(__ldcs(reinterpret_cast<const unsigned*>(route + i * (Hidden / 2))));
        const float by = __ldg(weight + i);
        sum = make_float2(fmaf(u.x, by, sum.x), fmaf(u.y, by, sum.y));
      }
      v = __hadd2(v, __floats2half2_rn(sum.x, sum.y));
    }
    w[0] = Word::escape(as_bits(v));
  }
  // The four cards' sum, rounded once.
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
  // Four strips a lane make a piece, and the twenty pieces are added one after the other.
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
honeypot::Kernels brought(settle::settle<Round>);
}  // namespace

int32_t links_six_settle(const links_six_settle_t* d, void* queue) {
  if (!d->routes != !d->weights) return refuse(__func__, "routes need their weights");
  const auto mail = [](void* m) { return static_cast<unsigned*>(m); };
  Take a{};
  a.mail[0] = mail(d->mail0), a.mail[1] = mail(d->mail1), a.mail[2] = mail(d->mail2), a.mail[3] = mail(d->mail3);
  a.fault = &static_cast<links::Box*>(d->status)->fault, a.rank = d->rank, a.rows = d->rows;
  a.part = static_cast<const half2*>(d->part), a.routes = static_cast<const half2*>(d->routes), a.weights = static_cast<const float*>(d->weights);
  a.wide = static_cast<float*>(d->wide), a.mix = static_cast<const float*>(d->mix), a.pre = static_cast<const float*>(d->pre), a.next = d->next;
  a.hidden = static_cast<half*>(d->hidden), a.sums = static_cast<float*>(d->sums), a.told = static_cast<unsigned*>(d->told);
  return settle::run<Round>(__func__, a, queue);
}
