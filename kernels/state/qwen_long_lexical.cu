// SPDX-License-Identifier: Apache-2.0
#include "../common/lines.cuh"
#include "../round/qwen_lexical.cuh"
#include "../links/qwen_mail.cuh"

namespace {
using namespace honeypot;
using namespace honeypot::rows;
using lexicon::stride;

#include "read_lexical.cuh"

// The first expert still sends a full pass. Consume every stamp so that
// the next send chooses the same bank on every rank.
struct Inbox { state_lexical_t layer; links::Mail mail; const float* gains; };

template <int Cards>
__global__ void receive(Inbox in) {
  const auto& [a, mail, gains] = in;
  const int r = blockIdx.y, col = blockIdx.x * 256 + threadIdx.x;
  lexicon::unpack(a, blockIdx.x, r);
  const float v = qwen::take<Cards>(mail, r * 2048 + col);
#pragma unroll
  for (int s = 4 * r; s < 4 * r + 4; ++s) f(a.wide)[s * 2048 + col] += gains[s] * v;
  __syncthreads();
  if (!threadIdx.x) ++mail.head(r * 8 + blockIdx.x).turn[0];
}

__global__ void normalize(state_lexical_t a) { lexicon::gate(a, blockIdx.x, blockIdx.y); }

struct Stripe { state_lexical_t layer; int first, count; };

__global__ void write_stripe(Stripe stripe) {
  const auto& [a, first, count] = stripe;
  // The last row also records the nine normalized rows for the next pass.
  int row = int(blockIdx.y) == count ? a.rows - 1 : first + blockIdx.y;
  lexicon::convolve(a, blockIdx.x, row);
}

Kernels lexical(read_lexical, receive<2>, receive<4>, normalize, write_stripe);

int project(state_lexical_t part, int first, int rows, void* queue, const char* name) {
  part.rows = rows;
  part.features = static_cast<const uint8_t*>(part.features) + first * 2048;
  part.wide = static_cast<float*>(part.wide) + first * 8192;
  part.scratch = static_cast<float*>(part.scratch) + first * stride;
  if (int e = launch(name, read_lexical, dim3((rows + 127) / 128, 10240 / 128), 256, part, queue)) return e;
  return launch(name, normalize, dim3(4, rows), 256, part, queue);
}

template <int First, int Last, class D>
int apply_stripe(const D* d, void* queue, const char* name) {
  if (const char* error = qwen::wrong(*d)) return refuse(name, error);
  if (d->start || d->keep != 1 || d->rows < First || d->rows > Last)
    return refuse(name, "expected a single prompt with one snapshot");
  const state_lexical_t a{d->rows, 1, d->scale, d->features, d->key, d->value, d->nk, d->nq, d->nc, d->conv,
                          d->past, d->history, d->wide, d->scratch};
  if (int e = launch(name, d->cards == 2 ? receive<2> : receive<4>, dim3(8, a.rows), 256,
                     Inbox{a, links::mail_of(*d), static_cast<const float*>(d->gains)}, queue)) return e;
  // The final owner may be short. Match the following hidden-row gather.
  const int width = (a.rows + d->cards - 1) / d->cards, first = d->rank * width;
  const int count = min(width, a.rows - first);
  // Taps at -9, -6, -3, 0. Reading the nine neighbours locally avoids
  // another exchange. The first card already has them in the past.
  const int left = first ? 9 : 0;
  if (int e = project(a, first - left, count + left, queue, name)) return e;
  const bool extra = first + count < a.rows;
  if (extra)
    if (int e = project(a, a.rows - 10, 10, queue, name)) return e;
  return launch(name, write_stripe, dim3(32, count + extra), 256, Stripe{a, first, count}, queue);
}
}  // namespace

int32_t state_qwen_long_lexical(const state_qwen_long_lexical_t* d, void* queue) {
  return apply_stripe<1024, 4096>(d, queue, "state_qwen_long_lexical");
}

int32_t state_qwen_turn_lexical(const state_qwen_turn_lexical_t* d, void* queue) {
  return apply_stripe<512, 1023>(d, queue, "state_qwen_turn_lexical");
}
