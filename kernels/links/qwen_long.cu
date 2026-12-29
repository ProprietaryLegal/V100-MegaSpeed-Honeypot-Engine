// SPDX-License-Identifier: Apache-2.0
#include "qwen_out.cuh"
#include "../experts/qwen.cuh"
#include "../round/mixer.cuh"

namespace {
using namespace honeypot;
using namespace honeypot::links;

// A row has the same owner from the lexical update to the last mixer.
// Keep the usual two banks, but use one meeting per stripe instead
// of a stamp per value. Each rank still gets the original FP32 bits.
template <class Product, int Cards>
struct Scatter : Product {
  int stripe;
};

template <class Product, int Cards>
struct Located : Product {
  unsigned** addresses;
  float2 first{};

  __device__ __forceinline__ void store(int r, int c, float x, float y) {
    if constexpr (std::is_same_v<Product, qwen::SharedDown<Cards>>) {
      const int i = r * 2048 + c;
      x = this->routed[i] + this->gain[r] * x;
      y = this->routed[i + 1] + this->gain[r] * y;
    }
    // many_tile emits the two pairs of a lane consecutively. Put them
    // on one link transaction. The receiver restores ordinary order.
    if (!(c & 4)) {
      first = make_float2(x, y);
      return;
    }
    auto* dst = addresses[r % 128] + (c & 248) + 2 * (c & 2);
    asm volatile("st.relaxed.sys.global.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(dst), "r"(__float_as_uint(first.x)), "r"(__float_as_uint(first.y)),
                    "r"(__float_as_uint(x)), "r"(__float_as_uint(y)) : "memory");
  }
};

template <class Product, int Cards, int Pieces>
__global__ __launch_bounds__(256, 1) void send_rows(Scatter<Product, Cards> a) {
  // Interleave the destinations so that all links can carry tiles at once.
  const int y = blockIdx.y;
  const int tile = gridDim.y % Cards ? y : (y % Cards) * (gridDim.y / Cards) + y / Cards;
  // All 128 columns in a tile have the same target for a given row.
  // The barrier after the first operand fetch in many_tile also makes
  // these addresses visible to the warps that store the result.
  __shared__ unsigned* addresses[128];
  const int r = 128 * tile + threadIdx.x;
  if (threadIdx.x < 128 && r < a.rows) {
    const Mail& m = a.mail;
    const int owner = r / a.stripe;
    const int row = (r - owner * a.stripe) * 8 + blockIdx.x / 2;
    addresses[threadIdx.x] = m.row(owner, m.rank, row, m.head(row).turn[0]);
  }
  const Located<Product, Cards> product{a, addresses};
  dense::many_tile<Located<Product, Cards>, Pieces>(product, 128 * tile, 128 * blockIdx.x);
}

template <int Cards>
int project(const auto& d, void* queue, const char* name) {
  using P = qwen::Out<Cards>;
  const P p{d.rows, mail_of(d), static_cast<const half*>(d.input), static_cast<const half*>(d.matrix)};
  const Scatter<P, Cards> a{p, (d.rows + Cards - 1) / Cards};
  return launch(name, send_rows<P, Cards, 16 / Cards>, dim3(16, (d.rows + 127) / 128), 256, a, queue);
}

template <int Cards>
int combine(const auto& d, void* queue, const char* name) {
  using P = qwen::SharedDown<Cards>;
  const P p{d.rows, mail_of(d), static_cast<const half*>(d.middle), static_cast<const half*>(d.down),
            static_cast<const float*>(d.gain), static_cast<const float*>(d.routed)};
  const Scatter<P, Cards> a{p, (d.rows + Cards - 1) / Cards};
  return launch(name, send_rows<P, Cards, 4>, dim3(16, (d.rows + 127) / 128), 256, a, queue);
}

struct Share {
  Mail m;
  int first, count, padding;
  const uint4* hidden;
  uint4 *one, *two, *three;
};

__global__ void share(Share a) {
  if (a.m.box->fault) return;
  const int i = (a.first + blockIdx.x) * 256 + threadIdx.x;
  const uint4 v = a.hidden[i];
  a.one[i] = v;
  if (a.m.cards == 4) {
    a.two[i] = v;
    a.three[i] = v;
  }
  // Only a striped receive leaves unused rows in the last bank.
  if (!blockIdx.x && int(threadIdx.x) < a.padding * 8)
    ++a.m.head(8 * a.count + threadIdx.x).turn[0];
}

// Qwen's stamped mail uses only turn[0] of each header. Keep the gather's
// two banks of meeting stamps in the otherwise unused first norm sums.
static_assert(offsetof(MailHead, sum) % alignof(Box) == 0 && sizeof(MailHead::sum) >= sizeof(Box));
__device__ Box* meeting(char* mail) {
  return mail ? reinterpret_cast<Box*>(mail + offsetof(MailHead, sum)) : nullptr;
}

struct Meeting4 { Mail m; int rows; bool gathered; };
__global__ void finish(Meeting4 a) {
  const Mail& m = a.m;
  if (m.box->fault) return;
  const Group g{m.rank, m.cards, 0, meeting(m.zero), meeting(m.one), meeting(m.two), meeting(m.three)};
  // The queue has drained every write before this single block announces
  // completion. No grid ever spins waiting for its own pending blocks.
  if (!meet(g, make_uint4(a.rows, m.cards, m.most, a.gathered ? m.words : 0), 0, 1)) m.box->fault = g.here()->fault;
}

struct Sum { Mail m; half* result; };

template <int Cards>
__device__ __forceinline__ half received(const Mail& m, int row, int lane) {
  const unsigned turn = m.head(row).turn[0];
  const auto load = [&](int k) {
    // Swap bits 1 and 2 within each eight columns, undoing Scatter.
    const int offset = (lane & ~6) + 2 * (lane & 2) + (lane & 4) / 2;
    const auto* src = m.row(m.rank, k, row, turn) + offset;
    unsigned word;
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(word) : "l"(src) : "memory");
    return __uint_as_float(word);
  };
  float value = load(0);
#pragma unroll
  for (int k = 1; k < Cards; ++k) value += load(k);
  return __float2half_rn(value);
}

template <int Cards>
__global__ void reduce(Sum a) {
  const Mail& m = a.m;
  if (m.box->fault) return;
  const int row = blockIdx.x, lane = threadIdx.x;
  a.result[256 * row + lane] = received<Cards>(m, row, lane);
  __syncthreads();
  if (!lane) ++m.head(row).turn[0];
}

#include "qwen_long_mix.cuh"

Kernels programs(send_rows<qwen::Out<2>, 2, 8>, send_rows<qwen::Out<4>, 4, 4>,
                 send_rows<qwen::SharedDown<2>, 2, 4>, send_rows<qwen::SharedDown<4>, 4, 4>, share, finish, reduce<2>, reduce<4>);
}  // namespace

int32_t links_qwen_long_out(const links_qwen_long_out_t* d, void* queue) {
  if (const char* e = qwen::wrong(*d)) return refuse("links_qwen_long_out", e);
  return d->cards == 2 ? project<2>(*d, queue, "links_qwen_long_out") : project<4>(*d, queue, "links_qwen_long_out");
}

int32_t links_qwen_turn_out(const links_qwen_turn_out_t* d, void* queue) {
  if (const char* e = qwen::wrong(*d)) return refuse("links_qwen_turn_out", e);
  return d->cards == 2 ? project<2>(*d, queue, "links_qwen_turn_out") : project<4>(*d, queue, "links_qwen_turn_out");
}

int32_t links_qwen_long_send(const links_qwen_long_send_t* d, void* queue) {
  if (const char* e = qwen::wrong(*d)) return refuse("links_qwen_long_send", e);
  return d->cards == 2 ? combine<2>(*d, queue, "links_qwen_long_send") : combine<4>(*d, queue, "links_qwen_long_send");
}

int32_t links_qwen_turn_send(const links_qwen_turn_send_t* d, void* queue) {
  if (const char* e = qwen::wrong(*d)) return refuse("links_qwen_turn_send", e);
  return d->cards == 2 ? combine<2>(*d, queue, "links_qwen_turn_send") : combine<4>(*d, queue, "links_qwen_turn_send");
}

template <class D>
static int32_t gather_rows(const D* d, void* queue, const char* name) {
  if (const char* e = qwen::wrong(*d)) return refuse(name, e);
  void* ptrs[] = {d->hidden, d->peer0, d->peer1, d->peer2};
  for (int i = 0; i < 4; ++i) {
    if ((i < d->cards) != (ptrs[i] != nullptr) || uintptr_t(ptrs[i]) % 16) return refuse(name, "missing, extra or misaligned rows");
    for (int j = 0; j < i && i < d->cards; ++j)
      if (ptrs[i] == ptrs[j]) return refuse(name, "two cards share the same hidden rows");
  }
  const int stripe = (d->rows + d->cards - 1) / d->cards, first = d->rank * stripe;
  const int count = min(stripe, d->rows - first);
  // Lexical consumes all rows on every card, even when hidden rows
  // are distributed unevenly. Advancing any of those turns twice
  // would select the wrong bank on the following send.
  const int padding = std::is_same_v<D, links_qwen_lexical_gather_t> ? 0 : stripe - count;
  const Share a{mail_of(*d), first, count, padding, static_cast<const uint4*>(d->hidden),
                static_cast<uint4*>(d->peer0), static_cast<uint4*>(d->peer1), static_cast<uint4*>(d->peer2)};
  if (int error = launch(name, share, a.count, 256, a, queue)) return error;
  return launch(name, finish, 1, 1, Meeting4{a.m, d->rows, true}, queue);
}

int32_t links_qwen_long_gather(const links_qwen_long_gather_t* d, void* queue) {
  return gather_rows(d, queue, "links_qwen_long_gather");
}

int32_t links_qwen_turn_gather(const links_qwen_turn_gather_t* d, void* queue) {
  return gather_rows(d, queue, "links_qwen_turn_gather");
}

int32_t links_qwen_lexical_gather(const links_qwen_lexical_gather_t* d, void* queue) {
  return gather_rows(d, queue, "links_qwen_lexical_gather");
}

int32_t links_qwen_long_reduce(const links_qwen_long_reduce_t* d, void* queue) {
  constexpr auto name = "links_qwen_long_reduce";
  if (const char* e = qwen::wrong(*d)) return refuse(name, e);
  const int stripe = (d->rows + d->cards - 1) / d->cards;
  if (d->owned != min(stripe, d->rows - stripe * d->rank)) return refuse(name, "wrong number of owned rows");
  const Mail m = mail_of(*d);
  if (int e = launch(name, finish, 1, 1, Meeting4{m, d->rows, false}, queue)) return e;
  return launch(name, d->cards == 2 ? reduce<2> : reduce<4>, 8 * d->owned, 256, Sum{m, static_cast<half*>(d->result)}, queue);
}

int32_t links_qwen_long_mix(const links_qwen_long_mix_t* d, void* queue) {
  constexpr auto name = "links_qwen_long_mix";
  if (const char* e = qwen::wrong(*d)) return refuse(name, e);
  const int stripe = (d->rows + d->cards - 1) / d->cards;
  if (d->owned != min(stripe, d->rows - stripe * d->rank)) return refuse(name, "wrong number of owned rows");
  const Mail m = mail_of(*d);
  if (int e = launch(name, finish, 1, 1, Meeting4{m, d->rows, false}, queue)) return e;
  return local_mix::run(*d, m, queue);
}
