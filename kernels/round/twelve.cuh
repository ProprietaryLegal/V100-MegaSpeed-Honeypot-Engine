// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../links/mail.cuh"
#include "../multiply/strips.cuh"
#include "step.cuh"

namespace honeypot::walk {
struct TwelveStep {
  strips::Product product;
  strips::Results dst;
  links::Mail mail;
  int exchange;
};

struct Shared {
  const Here& here;
  __device__ __forceinline__ int rows() const { return here.step().rows; }
  __device__ __forceinline__ int block() const { return here.block(); }
  __device__ __forceinline__ int blocks() const { return here.step().blocks; }
};

template<int Tall>
__device__ __forceinline__ void twelve_step(Here& here) {
  const auto& s = here.step().as<TwelveStep>();
  auto& stage = *reinterpret_cast<strips::Stage<Tall>*>(here.room());
  static_assert(sizeof(stage) <= sizeof(Hall::room));
  strips::run<Tall>(s.product, stage, Shared{here}, [&] { here.wait(); }, [&](int row, int col, float2 v) {
    if (!s.mail.cards) {
      strips::store(s.dst, row, col, v);
      return;
    }
    const unsigned turn = here.turns()[row] + unsigned(s.exchange);
    const unsigned word = links::pack(v.x * s.dst.scale[0], v.y * s.dst.scale[0]) | links::mark(turn);
#pragma unroll
    for (int k = 0; k < 4; ++k)
      if (k < s.mail.cards) s.mail.row(k, s.mail.rank, row, turn)[col / 2] = word;
  });
  // Take counts the delivered pieces of a shared product. A local block
  // has one share even if it processed many strips of the head.
  if (!s.mail.cards) here.block_tells();
}
}  // namespace honeypot::walk
