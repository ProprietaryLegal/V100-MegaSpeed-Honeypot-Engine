// SPDX-License-Identifier: Apache-2.0
// The two reads around the first layer and the n-gram step on four cards.
#include "../common/lines.cuh"
#include "../common/nvfp4.cuh"
#include "../include/state_doors.h"
#include "../links/mail.cuh"
#include "rows.cuh"

namespace {
using namespace honeypot;
using links::Box;
using rows::h;
using rows::f;
using Projection = state_qwen_ngram_t;
using Chat = state_qwen_convolve_t;
using Gather = state_qwen_gather_t;
constexpr int Width = 2048, Wide = 4 * Width, Columns = Wide + Width, Past = 9;

template <class D>
bool valid(const D& a) {
  return a.rank >= 0 && a.rank < 4 && a.rows >= 17 && a.rows <= 4096 && a.stripe == links::quarter(a.rows)
         && a.owned == links::owned(a.rows, a.rank);
}

struct Meeting {
  Box* state;
  links::Group group;
  uint4 shape;
};

// The same two banks as Meeting4 in links. A single block follows all producers.
__global__ void finish(Meeting a) {
  if (!a.state->fault && !links::meet(a.group, a.shape, 0, 1)) a.state->fault = a.group.here()->fault;
}

enum class Ready : unsigned { Hidden = 1, Experts, Normalized };

template <class D>
int meet(const D& d, Ready phase, const char* name, void* queue) {
  const auto box = [](void* p) {
    constexpr int at = offsetof(links::MailHead, sum);
    static_assert(at % alignof(Box) == 0 && sizeof(Box) <= sizeof(links::MailHead::sum));
    return reinterpret_cast<Box*>(static_cast<char*>(p) + at);
  };
  const links::Group group{d.rank, 4, 0, box(d.mail0), box(d.mail1), box(d.mail2), box(d.mail3)};
  const uint4 shape = make_uint4(d.rows, 4, d.stripe, unsigned(phase));
  return launch(name, finish, 1, 1, Meeting{static_cast<Box*>(d.state), group, shape}, queue);
}

__global__ void gather(Gather a) {
  if (static_cast<Box*>(a.state)->fault) return;
  const int i = blockIdx.x * 256 + threadIdx.x;
  const uint4 v = static_cast<const uint4*>(a.local)[i];
  static_cast<uint4*>(a.hidden)[a.rank * a.stripe * 256 + i] = v;
  static_cast<uint4*>(a.peer0)[i] = v;
  static_cast<uint4*>(a.peer1)[i] = v;
  static_cast<uint4*>(a.peer2)[i] = v;
}

__global__ void inject(Projection a) {
  if (static_cast<Box*>(a.state)->fault) return;
  const int r = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x;
  const auto byte = static_cast<const uint8_t*>(a.features)[r * Width + i];
  // Apply the common scale once after the product. E4M3 values are exact halves.
  h(a.gated)[r * Width + i] = __float2half_rn(value_of_scale(byte));
  float added = 0;
#pragma unroll
  for (int k = 0; k < 4; ++k) added += float(h(a.share)[(k * a.stripe + r) * Width + i]);
#pragma unroll
  for (int s = 0; s < 4; ++s) f(a.wide)[r * Wide + s * Width + i] += f(a.gains)[r * 4 + s] * added;
}

__device__ __forceinline__ float* projected(const Projection& a, int r) {
  return f(a.scratch) + r * (Wide + 2 * Width);
}

#include "qwen_ngram_product.cuh"

__device__ __forceinline__ double reduce(double x) {
  __shared__ double partial[8];
  const auto fold = [](double v) {
#pragma unroll
    for (int i = 16; i; i >>= 1) v += __shfl_xor_sync(~0u, v, i);
    return v;
  };
  x = fold(x);
  if (!rows::lane()) partial[threadIdx.x / 32] = x;
  __syncthreads();
  const double total = fold(rows::lane() < 8 ? partial[rows::lane()] : 0.);
  __syncthreads();
  return total;
}

// Factor the two RMS divisors out of the dot. The projection's value row
// is common to the four streams. Only its gate and normalization differ.
__global__ void normalize(Projection a) {
  const int r = blockIdx.y, off = blockIdx.x * Width;
  const float* key = projected(a, r) + off;
  const double* value = reinterpret_cast<const double*>(projected(a, r) + Wide);
  const float* query = f(a.wide) + r * Wide + off;
  double kk = 0, qq = 0, vv = 0, dot = 0;
#pragma unroll
  for (int i = threadIdx.x; i < Width; i += 256) {
    const double k = key[i], q = query[i], v = value[i];
    kk += k * k;
    qq += q * q;
    vv += v * v;
    dot += k * q * (1. + float(h(a.nk)[off + i])) * (1. + float(h(a.nq)[off + i]));
  }
  const double k2 = reduce(kk) / Width + 1e-6;
  const double q2 = reduce(qq) / Width + 1e-6;
  const double d = reduce(dot) / sqrt(k2 * q2 * Width);
  const double gain = 1. / (1. + exp(d == 0 ? 0. : -copysign(sqrt(fmax(fabs(d), 1e-6)), d)));
  const double scale = gain / sqrt(gain * gain * (reduce(vv) / Width) + 1e-6);
  // The four input shares are dead. Their room holds exactly four streams.
#pragma unroll
  for (int i = threadIdx.x; i < Width; i += 256) {
    const int at = r * Wide + off + i;
    f(a.gated)[at] = float(value[i] * gain);
    h(a.share)[at] = __double2half(value[i] * scale * (1. + float(h(a.nc)[off + i])));
  }
}

// A peer is read only across a stripe edge or for a saved snapshot. All
// readers finish before the next hidden gather lets anyone reuse the shares.
__device__ __forceinline__ half sample(const Chat& a, int r, int i) {
  if (r < a.start) return h(a.past)[(Past + r - a.start) * Wide + i];
  const int owner = r / a.stripe;
  const void* p = owner < 2 ? (owner ? a.share1 : a.share0) : (owner == 2 ? a.share2 : a.share3);
  return h(p)[(r - owner * a.stripe) * Wide + i];
}

struct Piece { Chat chat; int first, count; };

__global__ void convolve(Piece piece) {
  const Chat& a = piece.chat;
  if (static_cast<const Box*>(a.state)->fault) return;
  const int i = blockIdx.x * 256 + threadIdx.x, j = blockIdx.y;
  if (j >= piece.count) {
    const int line = j - piece.count;
    const int end = a.start + a.count - a.keep + line / Past;
    h(a.history)[line * Wide + i] = sample(a, end - (Past - 1) + line % Past, i);
    return;
  }
  const int r = piece.first + j, at = (r - a.rank * a.stripe) * Wide + i;
  float c = 0;
#pragma unroll
  for (int k = 0; k < 4; ++k) c += float(sample(a, r - Past + 3 * k, i)) * float(h(a.conv)[i * 4 + k]);
  f(a.wide)[at] += f(a.gated)[at] + rows::silu(c);
}

Kernels programs(finish, gather, inject, project, normalize, convolve);
}  // namespace

int32_t state_qwen_gather(const Gather* d, void* queue) {
  constexpr auto name = "state_qwen_gather";
  if (!valid(*d)) return refuse(name, "wrong Qwen stripe");
  if (int e = launch(name, gather, d->owned, 256, *d, queue)) return e;
  return meet(*d, Ready::Hidden, name, queue);
}

int32_t state_qwen_ngram(const Projection* d, void* queue) {
  constexpr auto name = "state_qwen_ngram";
  if (!valid(*d)) return refuse(name, "wrong Qwen stripe");
  if (int e = meet(*d, Ready::Experts, name, queue)) return e;
  if (int e = launch(name, inject, dim3(8, d->owned), 256, *d, queue)) return e;
  if (int e = launch(name, project, dim3(Columns / 128, (d->owned + 127) / 128), 256, *d, queue)) return e;
  if (int e = launch(name, normalize, dim3(4, d->owned), 256, *d, queue)) return e;
  return meet(*d, Ready::Normalized, name, queue);
}

int32_t state_qwen_convolve(const Chat* d, void* queue) {
  constexpr auto name = "state_qwen_convolve";
  if (!valid(*d) || d->start < 0 || d->count < 1 || d->count > d->rows || d->start > d->rows - d->count ||
      d->keep != (d->count <= 8 ? d->count : 1)) return refuse(name, "wrong Qwen chat or snapshot count");
  const int base = d->rank * d->stripe, first = max(base, d->start);
  const int count = max(0, min(base + d->owned, d->start + d->count) - first);
  return launch(name, convolve, dim3(32, count + Past * d->keep), 256, Piece{*d, first, count}, queue);
}
