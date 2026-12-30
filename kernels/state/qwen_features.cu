// SPDX-License-Identifier: Apache-2.0
// What the n-grams of a written round's rows stand for, this card's part: its stream's keys, 2,048 numbers a row that stay here, and a quarter of the values, which all four cards are told.
// The features come from the host in eight bits; as halves they are exact but for a power of two, so the products are the tensor cores'. Nothing has to be there for this but the round's
// words: so it goes first, and what it tells is there long before somebody wants it (links/qwen_lexed.cuh).
#include "../links/qwen_lexed.cuh"

#include "../common/door.hpp"
#include "../include/state_doors.h"

namespace {
using namespace honeypot;
using namespace honeypot::qwen;
constexpr int Blocks = 80, Keys = Hidden / 8, Parts = Keys + Hidden / Cards / 8;  // Keys: the parts, eight columns each, that are keys

struct Launch {
  state_qwen_features_t d;
  Groups chats;
};

// The rows as project() asks for them: eight places in a word.
struct Features {
  const Launch& a;
  static constexpr bool Waits = false;
  __device__ __forceinline__ void sign(int) const {}
  template <int Step, int N>
  __device__ __forceinline__ void every(uint4 (&got)[N], int row, int first) const {
    const int chat = a.chats.chat(row), place = row - a.chats.first(chat);
    const char* const from = static_cast<const char*>(a.d.letters) + size_t(a.chats.slot(chat)) * a.d.stride + a.d.first + place * Hidden;
#pragma unroll
    for (int i = 0; i < N; ++i) {
      const uint2 bytes = *as<uint2>(from + (first + i * Step) * 8);
      // Sign, four bits of exponent, three more: a half's exponent has one bit more in front, and counts from 8 further down.
      const auto two = [](unsigned v) { return (v & 0x7f) << 7 | (v & 0x80) << 8 | (v >> 8 & 0x7f) << 23 | (v >> 8 & 0x80) << 24; };
      got[i] = make_uint4(two(bytes.x), two(bytes.x >> 16), two(bytes.y), two(bytes.y >> 16));
    }
  }
};
constexpr float Counted = 256.f;  // what a byte's number is against its half

template <int Eights>
__global__ void __launch_bounds__(256 * Sides, 1) features(const __grid_constant__ Launch a) {
  extern __shared__ uint4 room[];
  const state_qwen_features_t& d = a.d;
  const auto matrix = [&](int part) {
    return part < Keys ? static_cast<const half*>(d.key) + size_t(d.rank * Hidden + part * 8) * Hidden : static_cast<const half*>(d.value) + size_t(d.rank * (Hidden / Cards) + (part - Keys) * 8) * Hidden;
  };
  const auto late = [&](int part, const float2 (&v)[Eights]) {
    const int lane = self() & 31, pair = lane / 8 * 2, card = lane % 8;
#pragma unroll
    for (int e = 0; e < Eights; ++e) {
      const int row = e * Rows + (in_side() >> 5);
      const float2 y = make_float2(v[e].x * (d.scale * Counted), v[e].y * (d.scale * Counted));
      if (row >= d.rows) continue;
      if (part < Keys) {
        if (!card) *reinterpret_cast<float2*>(static_cast<float*>(d.keys) + row * Hidden + part * 8 + pair) = y;
      } else if (card < Cards) {
        void* const mail = card < 2 ? (card ? d.mail1 : d.mail0) : (card == 2 ? d.mail2 : d.mail3);
        tell(&static_cast<lexed::Mail*>(mail)->values[d.rank][part - Keys][row][pair], make_uint2(shown(y.x), shown(y.y)));
      }
    }
  };
  const auto nothing = [](auto...) {};
  project(Features{a}, d.rows, *reinterpret_cast<Product<Eights>*>(room), int(blockIdx.x) * Sides + side(), matrix, [](int part) { return part + Blocks * Sides < Parts ? part + Blocks * Sides : End; }, nothing,
          nothing, late, nothing);
}
Kernels few(int(sizeof(Product<1>)), features<1>), many(int(sizeof(Product<2>)), features<2>);
}  // namespace

int32_t state_qwen_features(const state_qwen_features_t* d, void* queue) {
  Launch a{*d, {}};
  if (const char* error = take(a.chats, d->rows, d->slots, d->which, d->counts)) return refuse("state_qwen_features", error);
  if (d->stride % 16 || d->first % 16 || d->first + Rows * Hidden > d->stride) return refuse("state_qwen_features", "features outside a slot's letters");
  return launch_together("state_qwen_features", d->rows > Rows ? features<2> : features<1>, Blocks, 256 * Sides, a, queue);
}
