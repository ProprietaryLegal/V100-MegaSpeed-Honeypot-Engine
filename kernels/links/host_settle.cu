// SPDX-License-Identifier: Apache-2.0
// links.six_settle behind an expert layer whose missing experts the processor computes (experts.host_six). Each card adds the processor's sums for its own quarter of the
// columns to its part before the four parts meet: so each brings a quarter of them over its own PCIe link, and nobody waits but the blocks of that quarter. After PLI Labs
// V-4, v41ram/card.cu, `sum`.
#include "../common/mailbox.cuh"
#include "six.cuh"

namespace {
namespace mailbox = honeypot::mailbox;

struct Given : Take {
  const unsigned* asked;  // four words: a bit for each route without a result here, then one for each that the processor was asked
  const unsigned* reply;  // the exchange with the processor
  const void* turn;
  int layer;
};

struct Hosted : Round {
  static constexpr unsigned Late = 29;  // the fault of an answer that does not come, as in experts/host.cuh

  static constexpr int Own = settle::Strips / Cards;
  static_assert(Own == mailbox::Waiting);

  __device__ __forceinline__ static bool own(const Given& a) { return blockIdx.x / Own == unsigned(a.rank); }

  // The warps of all six rows come here, also those of rows that are not there. One thread of a block looks over PCIe, the others stand.
  __device__ __forceinline__ static void first(const Given& a) {
    if (!own(a) || !(__ldg(a.asked + 2) | __ldg(a.asked + 3))) return;
    if (!threadIdx.x) {
      const unsigned number = mailbox::number(a.turn, a.layer);
      const unsigned long long until = settle::now() + links::Patience;
      for (unsigned looks = 1;; ++looks) {
        const unsigned done = mailbox::acquire(a.reply + mailbox::Answered + blockIdx.x % Own * mailbox::Apart);
        if (done == number) break;
        if (looks % 64 == 0 && *static_cast<volatile unsigned*>(a.fault)) break;  // in an earlier layer: nothing that comes counts any more
        if (done == mailbox::Broken || settle::now() > until) {
          *a.fault = Late;
          break;
        }
      }
    }
    asm volatile("bar.sync 3, %0;" ::"n"(32 * Rows) : "memory");
  }

  // As Round::part, but only with those of the routes whose results are here, and in this card's own quarter with what the processor has made of the others.
  __device__ __forceinline__ static void part(const Given& a, int row, unsigned (&w)[1]) {
    const int at = row * (Hidden / 2) + blockIdx.x * settle::Pairs + (threadIdx.x & 31);
    const auto six = [&](int first) {  // this row's bits
      const uint64_t all = uint64_t(__ldg(a.asked + first + 1)) << 32 | __ldg(a.asked + first);
      return unsigned(all >> row * Rows) & 63;
    };
    const unsigned without = six(0), sent = six(2);
    unsigned came = 0;
    const bool adds = own(a) && sent;
    if (adds) came = settle::get(a.reply + mailbox::Output + at);
    const half2 v = a.part[at];
    const half2* route = a.routes + at + row * (Rows - 1) * (Hidden / 2);
    const float* weight = a.weights + row * Rows;
    float2 sum = {0.f, 0.f};
#pragma unroll
    for (int i = 0; i < Rows; ++i) {
      const float2 u = as_floats(__ldcs(reinterpret_cast<const unsigned*>(route + i * (Hidden / 2))));
      const float by = __ldg(weight + i);
      if (!(without >> i & 1)) sum = make_float2(fmaf(u.x, by, sum.x), fmaf(u.y, by, sum.y));
    }
    if (adds) {
      const float2 u = as_floats(came);
      sum = make_float2(add(sum.x, u.x), add(sum.y, u.y));
    }
    w[0] = Word::escape(as_bits(__hadd2(v, __floats2half2_rn(sum.x, sum.y))));
  }
};
honeypot::Kernels brought(settle::settle<Hosted, Given>);
}  // namespace

int32_t links_host_settle(const links_host_settle_t* d, void* queue) {
  Given a = taken<Given>(d);
  a.asked = static_cast<const unsigned*>(d->asked), a.reply = static_cast<const unsigned*>(d->reply), a.turn = d->turn, a.layer = d->layer;
  return settle::run<Hosted, Given>(__func__, a, queue);
}

int32_t links_host_settle_tap(const links_host_settle_tap_t* d, void* queue) {
  Given a = taken<Given>(d);
  a.tap = static_cast<half*>(d->tap);
  a.asked = static_cast<const unsigned*>(d->asked), a.reply = static_cast<const unsigned*>(d->reply), a.turn = d->turn, a.layer = d->layer;
  return settle::run<Hosted, Given>(__func__, a, queue);
}
