// SPDX-License-Identifier: Apache-2.0
#include "../common/lines.cuh"
#include "../round/qwen_lexical.cuh"
#include "../links/qwen_mail.cuh"

namespace {
using namespace honeypot::rows;
using honeypot::lexicon::stride;

__global__ void unpack(state_lexical_t a) { honeypot::lexicon::unpack(a, blockIdx.x, blockIdx.y); }
__global__ void gate(state_lexical_t a) { honeypot::lexicon::gate(a, blockIdx.x, blockIdx.y); }
__global__ void convolve(state_lexical_t a) { honeypot::lexicon::convolve(a, blockIdx.x, blockIdx.y); }

struct Lexical {
  state_lexical_t layer;
  honeypot::links::Mail mail;
  const float* gains;
  int start;
};

template <int Cards>
__global__ void receive(Lexical a) {
  honeypot::lexicon::unpack(a.layer, blockIdx.x, blockIdx.y);
  const int row = blockIdx.y, col = blockIdx.x * 256 + threadIdx.x;
  const int first = (a.start + row) * 2048;
  const float v = honeypot::qwen::take<Cards>(a.mail, first + col);
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const int stream = 4 * row + s;
    f(a.layer.wide)[stream * 2048 + col] += a.gains[stream] * v;
  }
  __syncthreads();
  if (!threadIdx.x) ++a.mail.head(first / 256 + blockIdx.x).turn[0];
}

template <int Tile>
__global__ void project(state_lexical_t a) {
  const int first = blockIdx.y * Tile, i = warp();
  float* x = f(a.scratch) + first * stride;
  const half* w = i < 8192 ? h(a.key) + 2048 * i : h(a.value) + 2048 * (i - 8192);
  float result[Tile];
  dots(result, x, stride, w, 2048, a.rows - first);
#pragma unroll
  for (int j = 0; j < Tile; ++j) {
    if (!lane() && first + j < a.rows) x[j * stride + 2048 + i] = result[j];
  }
}

#include "read_lexical.cuh"

honeypot::Kernels brought(unpack, receive<2>, receive<4>, project<1>, project<8>, read_lexical, gate, convolve);
}

static int32_t apply(const state_lexical_t* d, void* queue) {
  const bool prompt = d->rows >= 16;
  auto read = prompt ? read_lexical : d->rows == 1 ? project<1> : project<8>;
  const dim3 grid = prompt ? dim3((d->rows + 127) / 128, 10240 / 128) : dim3(1280, (d->rows + 7) / 8);
  if (int e = honeypot::launch("state_lexical", read, grid, 256, *d, queue)) return e;
  if (int e = honeypot::launch("state_lexical", gate, dim3(4, d->rows), 256, *d, queue)) return e;
  return honeypot::launch("state_lexical", convolve, dim3(32, d->rows), 256, *d, queue);
}

int32_t state_lexical(const state_lexical_t* d, void* queue) {
  if (d->keep != (d->rows > 8 ? 1 : d->rows)) return honeypot::refuse("state_lexical", "wrong number of snapshots");
  if (d->rows < 16)
    if (int e = honeypot::launch("state_lexical", unpack, dim3(8, d->rows), 256, *d, queue)) return e;
  return apply(d, queue);
}

int32_t state_qwen_lexical(const state_qwen_lexical_t* d, void* queue) {
  constexpr auto name = "state_qwen_lexical";
  if (const char* error = honeypot::qwen::wrong(*d)) return honeypot::refuse(name, error);
  if (d->keep != (d->rows > 8 ? 1 : d->rows) || d->start + d->rows > d->most / 8)
    return honeypot::refuse(name, "wrong snapshot count or chat outside mail");
  const state_lexical_t layer{d->rows, d->keep, d->scale, d->features, d->key, d->value, d->nk, d->nq, d->nc, d->conv,
                              d->past, d->history, d->wide, d->scratch};
  const Lexical a{layer, honeypot::links::mail_of(*d), static_cast<const float*>(d->gains), d->start};
  if (int e = honeypot::launch(name, d->cards == 2 ? receive<2> : receive<4>, dim3(8, d->rows), 256, a, queue)) return e;
  return apply(&layer, queue);
}
