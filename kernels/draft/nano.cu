// SPDX-License-Identifier: Apache-2.0
#include "../state/banks.cuh"
#include "../state/rows.cuh"
#include "../include/draft_doors.h"

namespace {
using namespace honeypot::rows;
__global__ void pair(draft_pair_t a) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  const int j = i / 3072 * 6144 + i % 3072;
  h(a.joined)[j] = h(a.embedding)[i];
  h(a.joined)[j + 3072] = h(a.hidden)[i];
}
honeypot::Kernels brought(pair);
}  // namespace

int32_t draft_pair(const draft_pair_t* d, void* queue) {
  return honeypot::launch("draft_pair", pair, d->rows * 12, 256, *d, queue);
}

namespace {
using namespace honeypot::rows;
// Each thread owns its column of the hidden tape. For a continuation
// refresh the former last position with the word that really followed it.
__global__ void prior(draft_prior_t a) {
  const int* span = ints(a.banked) + 4 * blockIdx.y;
  int j = blockIdx.x * 256 + threadIdx.x, slot = span[2];
  for (int k = 0; k < span[1]; ++k) {
    int r = span[0] + k, i = r * 3072 + j;
    int pos = ints(a.where_at)[2 * r + 1];
    if (!j) ints(a.places)[r] = slot < 0 || !pos ? -2 : slot * a.pitch + pos - 1;
    if (slot < 0) {
      h(a.previous)[i] = 0.f;
      continue;
    }
    const honeypot::nano::Banks banks(span[3]);
    const auto bank = [&](int b) { return h(a.history) + (slot * banks.Each + b) * 3072 + j; };
    h(a.previous)[i] = k ? h(a.target)[i - 3072] : *bank(banks.from);
    if (banks.leaves(k, span[1])) *bank(banks.behind(k, span[1])) = h(a.target)[i];
    if (k + 1 == span[1] && banks.keeps) *bank(banks.Prompt) = h(a.target)[i];
  }
}

__global__ void branch(draft_branch_t a) {
  int g = blockIdx.x, j = ints(a.ranges)[2 * g], n = ints(a.ranges)[2 * g + 1];
  for (int i = 1; i < n; ++i) {
    if (ints(a.best)[j] != ints(a.tokens)[ints(a.ask)[j + 1]]) break;
    ++j;
  }
  int r = n ? ints(a.ask)[j] : 0;
  int slot = n ? ints(a.where_at)[2 * r] : -1;
  int pos = slot < 0 ? 0 : ints(a.where_at)[2 * r + 1] + a.level;
  if (!threadIdx.x) {
    ints(a.order)[g] = g;
    ints(a.positions)[2 * g] = slot;
    ints(a.positions)[2 * g + 1] = pos;
    ints(a.places)[g] = slot < 0 ? -2 : slot * a.pitch + pos;
    ints(a.word)[g] = slot < 0 ? -1 : (a.level ? ints(a.last)[g] : ints(a.best)[j]);
  }
  for (int k = threadIdx.x; k < 3072; k += 256) {
    int i = g * 3072 + k;
    h(a.previous)[i] = slot < 0 ? __float2half(0.f) : (a.level ? h(a.hidden)[i] : h(a.target)[r * 3072 + k]);
  }
}

__global__ void residual(draft_residual_t a) {
  int i = blockIdx.x * 256 + threadIdx.x;
  float x = float(h(a.update)[i]);
  if (a.routed) x += float(h(a.routed)[i]);
  h(a.x)[i] = float(h(a.x)[i]) + x;
}

honeypot::Kernels stages(prior, branch, residual);
}  // namespace

int32_t draft_prior(const draft_prior_t* d, void* queue) {
  return honeypot::launch("draft_prior", prior, dim3(12, d->groups), 256, *d, queue);
}
int32_t draft_branch(const draft_branch_t* d, void* queue) {
  if (!!d->level != !!d->last || !!d->level != !!d->hidden)
    return honeypot::refuse("draft_branch", "later MTP levels require the preceding word and hidden");
  return honeypot::launch("draft_branch", branch, d->groups, 256, *d, queue);
}
int32_t draft_residual(const draft_residual_t* d, void* queue) {
  return honeypot::launch("draft_residual", residual, d->rows * 12, 256, *d, queue);
}
