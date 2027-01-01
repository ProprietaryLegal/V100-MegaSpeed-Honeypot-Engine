// SPDX-License-Identifier: Apache-2.0
// Between two halves of a layer of the V4.1 drafter in one launch (common/settle.cuh): the four-card sum of its five rows, the
// hyper-connection mix, the new residual and the next half's normalized input; or, behind the last half, the five rows collapsed.
// PLI Labs' twelve-card build e1bc3acc3a2a355b, v41draft5/settle.cu, the same sums in the same order. Changed, beside the cut: gains and
// transport of a row together, the norm in BF16 as the pack has it; the next mix is balanced by the launch behind this one (spark_shared.cuh,
// Late), for that is forty divisions one after the other, and nobody waits for them; a wait that ends says so in this card's box.
#include "../common/settle.cuh"
#include "../links/exchange.cuh"
#include "../include/draft_doors.h"

namespace {
using namespace honeypot;
using settle::add, settle::mul, settle::Hidden, settle::Cards, settle::Strips, settle::Take;

// A sum takes a product in unrounded. Experts: the parts are FP32 sums of a row's three routes and the shared expert, not halves.
template <bool Experts, bool Last>
struct Guess {
  static constexpr int Rows = 5, N = Experts ? 2 : 1, Slot = Hidden * Rows;
  static constexpr bool End = Last;
  using Word = std::conditional_t<Experts, settle::Floats, settle::Halves>;

  __device__ __forceinline__ static void part(const Take& a, int row, unsigned (&w)[N]) {
    const int column = blockIdx.x * settle::Pairs + (threadIdx.x & 31);
    if constexpr (Experts) {  // a row's three routes in their order, then the shared expert
      const auto of = [&](int i) { return as_floats(*reinterpret_cast<const unsigned*>(a.routes + i * (Hidden / 2) + column)); };
      float2 v = of(row * 3);
#pragma unroll
      for (int i = 1; i < 4; ++i) {
        const float2 u = of(i < 3 ? row * 3 + i : 3 * Rows + row);
        v.x = add(v.x, u.x), v.y = add(v.y, u.y);
      }
      w[0] = Word::escape(__float_as_uint(v.x)), w[1] = Word::escape(__float_as_uint(v.y));
    } else {
      w[0] = Word::escape(as_bits(a.part[row * (Hidden / 2) + column]));
    }
  }
  __device__ __forceinline__ static float2 whole(const unsigned (&w)[Cards][N]) {
    const auto of = [&](int r) {
      if constexpr (Experts) return make_float2(__uint_as_float(w[r][0]), __uint_as_float(w[r][1]));
      else return as_floats(w[r][0]);
    };
    float2 sum = of(0);
#pragma unroll
    for (int r = 1; r < Cards; ++r) {
      const float2 v = of(r);
      sum.x = add(sum.x, v.x), sum.y = add(sum.y, v.y);
    }
    return sum;
  }
  __device__ __forceinline__ static float more(float sum, float a, float b) { return fmaf(a, b, sum); }
  __device__ __forceinline__ static float2 add_up(float2 v, const float2 (&n)[4], const float (&w)[4], int from) {
#pragma unroll
    for (int i = from; i < 4; ++i) v.x = more(v.x, w[i], n[i].x), v.y = more(v.y, w[i], n[i].y);
    return v;
  }
  __device__ __forceinline__ static float2 linear(const float2 (&n)[4], const float (&w)[4]) { return add_up({mul(n[0].x, w[0]), mul(n[0].y, w[0])}, n, w, 1); }
  __device__ __forceinline__ static float2 collapsed(const float2 (&n)[4], const float (&w)[4]) { return add_up({0.f, 0.f}, n, w, 0); }
  __device__ __forceinline__ static float dot(const float2 (&n)[4], const float2 (&w)[4]) {
    float x = mul(n[0].x, w[0].x), y = mul(n[0].y, w[0].y);
#pragma unroll
    for (int i = 1; i < 4; ++i) x = more(x, n[i].x, w[i].x), y = more(y, n[i].y, w[i].y);
    return add(x, y);
  }
  __device__ __forceinline__ static float squares(const float2 (&n)[4]) {
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) s = more(more(s, n[i].y, n[i].y), n[i].x, n[i].x);
    return s;
  }
  __device__ __forceinline__ static float square(float2 c) { return more(mul(c.y, c.y), c.x, c.x); }
  // The strips 32 and 64 further first, then the warp's.
  __device__ __forceinline__ static float length(const settle::Told& told, unsigned* fault) {
    const int lane = threadIdx.x & 31;
    float strip[3];
    told.hear(fault, strip, [&](unsigned (&v)[3]) {
#pragma unroll
      for (int i = 0; i < 3; ++i)
        if (lane + 32 * i < Strips) v[i] = settle::get(told.row + apart(lane + 32 * i));
    });
    const float two = add(strip[0], strip[1]);
    return settle::fold<1>({lane + 64 < Strips ? add(two, strip[2]) : two});
  }
};
// Multi-chat variant (2..=4 chats -> 10, 15, or 20 rows) in one cooperative 80-block exchange.
// `routes` stores each chat's 20 rows contiguously: 15 routed outputs then 5 shared outputs.
template <bool Experts, bool Last>
struct GuessMany : Guess<Experts, Last> {
  static constexpr int Rows = 20, N = Experts ? 2 : 1, Slot = Hidden * Rows;
  static constexpr bool End = Last;
  using Word = std::conditional_t<Experts, settle::Floats, settle::Halves>;

  __device__ __forceinline__ static void part(const Take& a, int row, unsigned (&w)[N]) {
    const int column = blockIdx.x * settle::Pairs + (threadIdx.x & 31);
    if constexpr (Experts) {
      const int base = (row / 5) * 20, local = row % 5;
      const auto of = [&](int i) { return as_floats(*reinterpret_cast<const unsigned*>(a.routes + i * (Hidden / 2) + column)); };
      float2 v = of(base + local * 3);
#pragma unroll
      for (int i = 1; i < 4; ++i) {
        const float2 u = of(i < 3 ? base + local * 3 + i : base + 15 + local);
        v.x = add(v.x, u.x), v.y = add(v.y, u.y);
      }
      w[0] = Word::escape(__float_as_uint(v.x)), w[1] = Word::escape(__float_as_uint(v.y));
    } else {
      w[0] = Word::escape(as_bits(a.part[row * (Hidden / 2) + column]));
    }
  }
};

honeypot::Kernels brought(
    settle::settle<Guess<false, false>>, settle::settle<Guess<true, false>>, settle::settle<Guess<true, true>>,
    settle::settle<GuessMany<false, false>>, settle::settle<GuessMany<true, false>>, settle::settle<GuessMany<true, true>>);
}  // namespace

int32_t draft_spark_settle(const draft_spark_settle_t* d, void* queue) {
  if (!d->part == !d->routes) return refuse(__func__, "either the attention's part or the experts'");
  const bool last = !d->next;
  if (last && d->part) return refuse(__func__, "the guesses end behind their experts");
  if (last != !!d->flat || last != !d->hidden || last != !d->sums) return refuse(__func__, "either a next half or the flat rows");
  const auto mail = [](void* m) { return static_cast<unsigned*>(m); };
  Take a{};
  a.mail[0] = mail(d->box0), a.mail[1] = mail(d->box1), a.mail[2] = mail(d->box2), a.mail[3] = mail(d->box3);
  a.fault = &static_cast<links::Box*>(d->status)->fault, a.rank = d->rank, a.rows = Guess<false, false>::Rows;
  a.part = static_cast<const half2*>(d->part), a.routes = static_cast<const half2*>(d->routes);
  a.wide = static_cast<float*>(d->wide), a.mix = static_cast<const float*>(d->mix), a.pre = static_cast<const float*>(d->pre), a.next = d->next;
  a.hidden = static_cast<half*>(d->hidden), a.flat = static_cast<float*>(d->flat), a.sums = static_cast<float*>(d->sums), a.told = static_cast<unsigned*>(d->told);
  if (last) return settle::run<Guess<true, true>>(__func__, a, queue);
  return d->part ? settle::run<Guess<false, false>>(__func__, a, queue) : settle::run<Guess<true, false>>(__func__, a, queue);
}

int32_t draft_spark_settle_many(const draft_spark_settle_many_t* d, void* queue) {
  if (d->rows < 10 || d->rows > 20 || d->rows % 5 != 0) return refuse(__func__, "rows must be 10, 15, or 20");
  if (!d->part == !d->routes) return refuse(__func__, "either the attention's part or the experts'");
  const bool last = !d->next;
  if (last && d->part) return refuse(__func__, "the guesses end behind their experts");
  if (last != !!d->flat || last != !d->hidden || last != !d->sums) return refuse(__func__, "either a next half or the flat rows");
  const auto mail = [](void* m) { return static_cast<unsigned*>(m); };
  Take a{};
  a.mail[0] = mail(d->box0), a.mail[1] = mail(d->box1), a.mail[2] = mail(d->box2), a.mail[3] = mail(d->box3);
  a.fault = &static_cast<links::Box*>(d->status)->fault, a.rank = d->rank, a.rows = d->rows;
  a.part = static_cast<const half2*>(d->part), a.routes = static_cast<const half2*>(d->routes);
  a.wide = static_cast<float*>(d->wide), a.mix = static_cast<const float*>(d->mix), a.pre = static_cast<const float*>(d->pre), a.next = d->next;
  a.hidden = static_cast<half*>(d->hidden), a.flat = static_cast<float*>(d->flat), a.sums = static_cast<float*>(d->sums), a.told = static_cast<unsigned*>(d->told);
  if (last) return settle::run<GuessMany<true, true>>(__func__, a, queue);
  return d->part ? settle::run<GuessMany<false, false>>(__func__, a, queue) : settle::run<GuessMany<true, false>>(__func__, a, queue);
}
