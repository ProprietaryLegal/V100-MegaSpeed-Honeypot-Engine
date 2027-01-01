// SPDX-License-Identifier: Apache-2.0
// The n-gram update of a written round of Qwen4 over four cards, up to sixteen rows, and the mixer that comes behind it. In front of the second layer every stream gets something of what the
// last words' n-grams stand for: a value, the same for all streams, by a gain of its own, and what a convolution over the chat's last rows makes of it.
//
// A card has one stream's keys and a quarter of the values (state/qwen_features.cu), so it reads 10 MB of these matrices and not 42. What hangs on a whole stream, its gain, is worked out by the
// card that has its keys, and told to all.
//   measure  16: 128 columns of this card's stream, with what the first layer's experts add to it: how large they are, how large the key is, and the product of the two
//   steps    two, eight rows each: add these up, and tell all cards the gain of this card's stream
//   then the mixer's parts (qwen_mixer.cuh); its first kind, 128 columns of a stream each, brings the update into them before it takes them
// None waits for one behind it.
#pragma once
#include "qwen_launch.cuh"

namespace honeypot::qwen::lexed {

constexpr int Past = 9, Taps = 4, Apart = 3;  // rows before a chat's own that the convolution reaches; it takes every third
constexpr int Columns = mixer::Columns, Measures = Hidden / Columns, First = Measures + Sides;  // First: the mixer's first part
constexpr int Wide = mixer::Streams * Hidden;
constexpr float Least = 1e-6f;
static_assert(First % Sides == 0);

// What the cards tell each other for this, all 0 before and behind it.
template <int C = Cards>
struct MailT {
  float values[C][Hidden / C / 8][Most][8];  // each card's share of the values: eight places of all rows lie together
  float gains[mixer::Streams][Most];         // each stream's gain
};
using Mail = MailT<Cards>;
static_assert(sizeof(Mail) == 131328 && sizeof(MailT<1>) == 131328);

// Between this card's own blocks, on the mixer's second sheet, which only walks take otherwise.
template <int C = Cards>
struct SheetT {
  float4 measures[4 / C][Most][Measures];  // of 128 columns: the key's squares, the stream's, their product, the values' squares
  float squares[Most];                     // of all values of a row
};
using Sheet = SheetT<Cards>;
static_assert(sizeof(Sheet) <= sizeof(mixer::Sheet) && sizeof(SheetT<1>) <= sizeof(mixer::SheetT<1>));

template <int Eights>
struct Hall {
  mixer::Hall<Eights> mixing[Sides];
  uint2 fresh[Sides][Most][32];  // these rows' normalized values, 128 columns of one stream a side
  int number;
};

__device__ __forceinline__ float2 halved(uint2 v, int second) { return as_floats(second ? v.y : v.x); }
__device__ __forceinline__ float silu(float x) { return x * sigmoid(x); }

template <int C = Cards>
struct RoundT : mixer::RoundT<C> {
  Groups chats;
  MailT<C> *zeroth, *first, *second, *third;
  const float* keys;         // this card's stream(s)' keys, a row behind the other
  const half *nk, *nq, *nc;  // what key, stream and value are multiplied with
  const half* conv;          // four taps a column
  const half* past;          // a slot's nine rows before these
  half* history;             // behind each of these rows the last nine; a slot has room for eight
  uint2 (*fresh)[Most][32];  // of the hall

  __device__ __forceinline__ MailT<C>& mail(int card) const {
    if constexpr (C == 1) return *zeroth;
    else return *(card < 2 ? (card ? first : zeroth) : (card == 2 ? second : third));
  }
  __device__ __forceinline__ SheetT<C>& own_sheet() const { return *reinterpret_cast<SheetT<C>*>(&this->work->sheets[1]); }
  __device__ __forceinline__ const float* value_at(int row, int column) const {
    constexpr int Each = Hidden / C;
    return &mail(C == 1 ? 0 : this->rank).values[column / Each][column % Each / 8][row][column % 8];
  }

  struct Place {
    int row, slot, place;  // place: which one of its chat's
    __device__ __forceinline__ Place(const Groups& chats, int row) : row(row) {
      const int chat = chats.chat(row);
      slot = chats.slot(chat), place = row - chats.first(chat);
    }
  };
  __device__ __forceinline__ const half* old(const Place& is, int back) const { return past + (is.slot * Past + Past + back) * size_t(Wide); }  // back: below 0

  // Four columns of a stream for each lane, with what the experts add. A warp has a row of each eight.
  static constexpr bool Renews = true;
  template <int Eights>
  __device__ __forceinline__ void renew(int stream, int from, float4 (&v)[Eights]) const {
    const int lane = self() & 31, warp = in_side() >> 5, at = stream * Hidden + from + 4 * lane;
    auto& fresh = this->fresh[side()];
    // What was before these rows is asked for before anything is waited for.
    uint2 before[Eights][Taps - 1]{};
#pragma unroll
    for (int e = 0; e < Eights; ++e) {
      const Place is(chats, e * Rows + warp);
#pragma unroll
      for (int k = 0; k < Taps - 1; ++k) {
        const int back = is.place - (Past - k * Apart);
        if (is.row < this->rows && back < 0) before[e][k] = *as<uint2>(old(is, back) + at);
      }
    }
    const uint2 by_value = *as<uint2>(nc + at);
    const uint4 taps[2] = {as<uint4>(conv)[at / 2], as<uint4>(conv)[at / 2 + 1]};  // of two columns each
    float4 grown[Eights]{};
#pragma unroll
    for (int e = 0; e < Eights; ++e) {
      const int row = e * Rows + warp;
      if (row >= this->rows) continue;
      uint4 got{};
      unsigned gain = 0, squares = 0;
      await([&] {
        got = look4(value_at(row, from + 4 * lane)), gain = look(&mail(C == 1 ? 0 : this->rank).gains[stream][row]), squares = look(&own_sheet().squares[row]);
        return there(got) && there(gain) && there(squares);
      }, this->state);
      const float by = __uint_as_float(gain), near = by * rsqrtf(by * by * __uint_as_float(squares) / Hidden + Least);
      const float4 one = floats(got);
      grown[e] = times(one, by);
      const float2 low = as_floats(by_value.x), high = as_floats(by_value.y);
      fresh[row][lane] = make_uint2(as_bits(__floats2half2_rn(one.x * near * (1.f + low.x), one.y * near * (1.f + low.y))), as_bits(__floats2half2_rn(one.z * near * (1.f + high.x), one.w * near * (1.f + high.y))));
    }
    __syncthreads();
#pragma unroll
    for (int e = 0; e < Eights; ++e) {
      const Place is(chats, e * Rows + warp);
      if (is.row >= this->rows) continue;
      float4 sum{};
#pragma unroll
      for (int k = 0; k < Taps; ++k) {
        const int reach = Past - k * Apart;
        const uint2 was = is.place < reach ? before[e][min(k, Taps - 2)] : fresh[max(is.row - reach, 0)][lane];
        const float2 p = as_floats(was.x), q = as_floats(was.y);
        const auto tap = [&](unsigned front, unsigned rear) {
          const float2 two = as_floats(k < 2 ? front : rear);
          return k % 2 ? two.y : two.x;
        };
        sum.x = fmaf(p.x, tap(taps[0].x, taps[0].y), sum.x), sum.y = fmaf(p.y, tap(taps[0].z, taps[0].w), sum.y);
        sum.z = fmaf(q.x, tap(taps[1].x, taps[1].y), sum.z), sum.w = fmaf(q.y, tap(taps[1].z, taps[1].w), sum.w);
      }
      v[e] = make_float4(v[e].x + (grown[e].x + silu(sum.x)), v[e].y + (grown[e].y + silu(sum.y)), v[e].z + (grown[e].z + silu(sum.z)), v[e].w + (grown[e].w + silu(sum.w)));
    }
  }
  // The nine rows that a round finds before its own when the chat goes on behind one of these.
  __device__ __forceinline__ void keep(int stream, int from) const {
    const int lane = self() & 31, warp = in_side() >> 5, at = stream * Hidden + from + 4 * lane;
#pragma unroll 1
    for (int row = warp; row < this->rows; row += Rows) {
      const Place is(chats, row);
      half* const to = history + size_t(is.slot * Rows + is.place) * (Past * Wide) + at;
#pragma unroll
      for (int j = 0; j < Past; ++j) {
        const int back = is.place - (Past - 1) + j;
        *reinterpret_cast<uint2*>(to + j * Wide) = back < 0 ? *as<uint2>(old(is, back) + at) : fresh[side()][max(row - (Past - 1) + j, 0)][lane];
      }
    }
  }
  // All parts of the first kind are through: a share of what they have read becomes nothing again.
  __device__ __forceinline__ void clear_behind(int number) const {
    constexpr int Ups = Hidden / C / 8, Words = sizeof(MailT<C>::values) / 16 / Ups;
    static_assert(Words <= 256);
    const int t = in_side();
    if (t < Words) reinterpret_cast<uint4*>(mail(C == 1 ? 0 : this->rank).values)[number * Words + t] = {};
    if (!number && t < mixer::Streams * Most) mail(C == 1 ? 0 : this->rank).gains[t / Most][t % Most] = 0.f;
    if (!number && t < Most) own_sheet().squares[t] = 0.f;
  }
};
using Round = RoundT<Cards>;

// 128 columns of one stream, a warp a row of each eight, four columns a lane.
template <int Eights, int C>
__device__ __forceinline__ void measure(const RoundT<C>& a, int stream, int number) {
  const int lane = self() & 31, warp = in_side() >> 5, first = number * Columns, column = first + 4 * lane, at = stream * Hidden + column;
  const PageT<C>& page = a.own().pages[a.page()];
  float4 key[Eights]{}, query[Eights]{};
#pragma unroll
  for (int e = 0; e < Eights; ++e) {
    const int row = e * Rows + warp;
    if (row < a.rows) {
      key[e] = *as<float4>(a.keys + (row * (4 / C) + (C == 4 ? 0 : stream)) * Hidden + column);
      query[e] = *as<float4>(a.wide + (row * mixer::Streams + stream) * Hidden + column);
    }
  }
  const uint2 nk = *as<uint2>(a.nk + at), nq = *as<uint2>(a.nq + at);
  first_sign(page.from[number % C].sums[first / Told][number % a.rows]);
#pragma unroll
  for (int e = 0; e < Eights; ++e) {
    const int row = e * Rows + warp;
    if (row >= a.rows) continue;
    const float4 k = key[e], q = mixer::added(a, page, row, stream, first, query[e]);
    uint4 got{};
    await([&] { return there(got = look4(a.value_at(row, column))); }, a.state);
    const auto by = [](float4 v, uint2 n) {
      const float2 low = as_floats(n.x), high = as_floats(n.y);
      return make_float4(v.x * (1.f + low.x), v.y * (1.f + low.y), v.z * (1.f + high.x), v.w * (1.f + high.y));
    };
    const float4 v = floats(got), all = make_float4(warp_sum(dot(k, k)), warp_sum(dot(q, q)), warp_sum(dot(by(k, nk), by(q, nq))), warp_sum(dot(v, v)));
    if (!lane) tell(&a.own_sheet().measures[C == 4 ? 0 : stream][row][number], shown(all));
  }
}

// The gain of one stream for eight rows, half a warp each: a thread has one of the sixteen measures.
template <int C>
__device__ __forceinline__ void steps(const RoundT<C>& a, int stream, int eight) {
  const int t = in_side(), row = eight * Rows + t / Measures, lane = t % Measures;
  if (t >= Rows * Measures) return;
  float4* const from = &a.own_sheet().measures[C == 4 ? 0 : stream][min(row, a.rows - 1)][lane];
  uint4 got{};
  await([&] { return row >= a.rows || there(got = look4(from)); }, a.state);
  if (row < a.rows) *from = {};
  float4 v = floats(got);
#pragma unroll
  for (int far = 1; far < Measures; far *= 2)
    v = make_float4(v.x + __shfl_xor_sync(~0u, v.x, far), v.y + __shfl_xor_sync(~0u, v.y, far), v.z + __shfl_xor_sync(~0u, v.z, far), v.w + __shfl_xor_sync(~0u, v.w, far));
  if (row >= a.rows || lane >= C) return;
  const float d = v.z * rsqrtf(v.x / Hidden + Least) * rsqrtf(v.y / Hidden + Least) * rsqrtf(float(Hidden));
  tell(&a.mail(lane).gains[stream][row], shown(sigmoid(copysignf(d == 0.f ? 0.f : sqrtf(fmaxf(fabsf(d), Least)), d))));
  if (!lane && (C == 4 || !stream)) tell(&a.own_sheet().squares[row], shown(v.w));
}

}  // namespace honeypot::qwen::lexed
