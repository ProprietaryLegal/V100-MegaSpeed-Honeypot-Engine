// SPDX-License-Identifier: Apache-2.0
// What a walk through Nano's layers takes from the mails: a part of the layer for the three streams of a row, and the experts' sum. A block has a whole row, for a row's mean square needs all of it.
#pragma once
#include "../links/nano_mail.cuh"
#include "nano_list.cuh"

namespace honeypot::nano {

// So often a chain's mail was used before the walk; from here on every step knows its own turn.
__device__ __forceinline__ void turns_step(Here& here) {
  const Mail& mail = here.step().as<TurnsStep>().mail;
  const int row = threadIdx.x;
  if (row < Rows && row < mail.most) here.turns()[row] = links::now_here(&mail.head(row).turn[0]);
  here.block_tells();
}

struct TakeRoom {
  float next[2][D];
  float gains[3][4], sums[2][BlockWarps];  // of each stream: what is kept, what is written, what the two readings weigh
};
static_assert(sizeof(TakeRoom) <= sizeof(walk::Hall::room));

template <int Cards>
__device__ __forceinline__ void take_step(Here& here) {
  constexpr int Fours = D / 1024;  // a thread has so many times four columns of a row, 128 apart
  const auto door = [&]() -> const Take& { return here.step().as<Take>(); };
  TakeRoom& room = *reinterpret_cast<TakeRoom*>(here.room());
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, row = here.block();
  const auto place = [&](int f) { return warp * (Fours * 128) + f * 128 + lane * 4; };
  const auto two = [](const half* at) { return *reinterpret_cast<const uint2*>(at); };
  const bool more = door().next[1].output, routes = door().routed;

  // The weights do not wait for anybody.
  if (t < 12) {
    const int s = t % 3, what = t / 3;
    const half* const from = what == 0 ? door().keep : what == 1 ? door().write : what == 2 ? door().next[0].read : door().next[1].read;
    const float g = from ? float(from[s]) : 0.f;
    room.gains[s][what] = what == 0 ? 1.f - .1f * rows::sigmoid(-g) : what == 1 ? 2.f * rows::sigmoid(g) : from ? rows::sigmoid(g) : 0.f;
  }
  uint2 norm[2][Fours] = {};
#pragma unroll
  for (int k = 0; k < 2; ++k)
    if (door().next[k].output)
#pragma unroll
      for (int f = 0; f < Fours; ++f) norm[k][f] = two(door().next[k].norm + place(f));
  here.wait();

  half* const wide = door().wide + size_t(row) * 3 * D;
  uint2 stream[3][Fours], routed[Fours] = {}, got[Cards][Fours] = {};
#pragma unroll
  for (int s = 0; s < 3; ++s)
#pragma unroll
    for (int f = 0; f < Fours; ++f) stream[s][f] = two(wide + s * D + place(f));
  here.wait_until(door().late);
  if (routes)
#pragma unroll
    for (int f = 0; f < Fours; ++f) routed[f] = __ldcg(reinterpret_cast<const uint2*>(door().routed + size_t(row) * D + place(f)));
  const Mail& mail = door().mail;
  {
    const unsigned turn = here.turns()[row] + unsigned(door().exchange), end = links::mark(turn);
    links::wait_for_all<Cards>(
        mail,
        [&](int k) {
          const unsigned* const from = mail.row(mail.rank, k, row, turn);
#pragma unroll
          for (int f = 0; f < Fours; ++f) got[k][f] = links::now(from + place(f) / 2);
        },
        [&](int k) {
          unsigned other = 0;
#pragma unroll
          for (int f = 0; f < Fours; ++f) other |= (got[k][f].x ^ end) | (got[k][f].y ^ end);
          return !(other & 1);
        });
    if (door().raise && t < D / links::PieceWidth) mail.head(row).turn[t] = turn + 1;
  }
#pragma unroll
  for (int f = 0; f < Fours; ++f) {
    float2 y[2] = {as_floats(links::total<Cards>([&](int k) { return got[k][f].x; })), as_floats(links::total<Cards>([&](int k) { return got[k][f].y; }))};
    if (routes) {
      const float2 a = as_floats(routed[f].x), b = as_floats(routed[f].y);
      y[0].x += a.x, y[0].y += a.y, y[1].x += b.x, y[1].y += b.y;
    }
    float4 z[2] = {};
#pragma unroll
    for (int s = 0; s < 3; ++s) {
      const float keep = room.gains[s][0], write = room.gains[s][1];
      const auto mix = [&](uint32_t old, float2 y) {
        // Written out: which of two products a compiler fuses with the sum is its own affair, and links_nano_wide has this one.
        const float2 x = as_floats(old);
        return __floats2half2_rn(__fmaf_rn(keep, x.x, __fmul_rn(write, y.x)), __fmaf_rn(keep, x.y, __fmul_rn(write, y.y)));
      };
      const half2 front = mix(stream[s][f].x, y[0]), back = mix(stream[s][f].y, y[1]);
      *reinterpret_cast<uint2*>(wide + s * D + place(f)) = {as_bits(front), as_bits(back)};
      const float2 a = __half22float2(front), b = __half22float2(back);
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const float by = room.gains[s][2 + k];
        z[k].x += by * a.x, z[k].y += by * a.y, z[k].z += by * b.x, z[k].w += by * b.y;
      }
    }
#pragma unroll
    for (int k = 0; k < 2; ++k) *reinterpret_cast<float4*>(room.next[k] + place(f)) = z[k];
  }
  __syncthreads();

  // The mean squares of both readings. How many threads add up a row between them is the order of the sum: the first is that of links_nano_wide, the second that of state_read_three.
  if (door().next[0].output) {
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int stride = k ? 256 : door().stride;
      float squares = 0;
#pragma unroll 4
      for (int j = t; t < stride && j < D; j += stride) squares += room.next[k][j] * room.next[k][j];
      squares = warp_sum(squares);
      if (lane == 0) room.sums[k][warp] = squares;
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      if (k && !more) break;
      const float scale = rsqrtf(warp_sum(lane < BlockWarps ? room.sums[k][lane] : 0.f) / D + 1.e-5f);
#pragma unroll
      for (int f = 0; f < Fours; ++f) {
        const float4 z = *reinterpret_cast<const float4*>(room.next[k] + place(f));
        const float2 a = as_floats(norm[k][f].x), b = as_floats(norm[k][f].y);
        *reinterpret_cast<uint2*>(door().next[k].output + size_t(row) * D + place(f)) = {
            as_bits(__floats2half2_rn(z.x * scale * a.x, z.y * scale * a.y)), as_bits(__floats2half2_rn(z.z * scale * b.x, z.w * scale * b.y))};
      }
    }
  }
  here.block_tells();
}

// The experts' sum of all cards, normed.
template <int Cards>
__device__ __forceinline__ void norm_step(Here& here) {
  const Norm& a = here.step().as<Norm>();
  half* const values = reinterpret_cast<half*>(here.room() + BlockWarps);
  const int t = threadIdx.x, piece = t >> 5, row = here.block();
  here.wait();
  const unsigned turn = here.turns()[row] + unsigned(a.exchange);
  if (piece < Latents / links::PieceWidth) {
    links::put_fours(reinterpret_cast<uint4*>(values), piece, links::row_of_all<Cards>(a.mail, row, piece, turn));
    if (a.raise && !(t & 31)) a.mail.head(row).turn[piece] += unsigned(a.raise);
  }
  __syncthreads();
  float squares = 0;
#pragma unroll 4
  for (int j = t; t < 64 && j < Latents; j += 64) squares += float(values[j]) * float(values[j]);
  squares = warp_sum(squares);
  if (!(t & 31)) here.room()[t >> 5] = squares;
  __syncthreads();
  const float scale = rsqrtf(warp_sum((t & 31) < BlockWarps ? here.room()[t & 31] : 0.f) / Latents + 1.e-5f);
  for (int j = t; j < Latents; j += 256) a.output[row * Latents + j] = float(values[j]) * scale * float(a.norm[j]);
  here.block_tells();
}
}  // namespace honeypot::nano
