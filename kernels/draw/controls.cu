// SPDX-License-Identifier: Apache-2.0
#include "doors.cuh"
#include "chance.cuh"

namespace honeypot::draw {
namespace {

// The letter has one entry per changed (row, word), already reduced along
// this draft's ancestors. No two threads own the same score.
__global__ void adjust_kernel(draw_adjust_t a) {
  int i = blockIdx.x * Threads + threadIdx.x;
  if (i >= a.count) return;
  const auto* change = static_cast<const unsigned*>(a.changes) + 5 * i;
  unsigned r = change[0], id = change[1];
  if (r >= unsigned(a.rows) || id >= unsigned(a.words) || id - a.first >= unsigned(a.columns)) return;
  auto* at = static_cast<half*>(a.scores) + r * a.columns + (id - a.first);
  float value = __half2float(*at);
  if (!isfinite(value)) return;
  float bias = __uint_as_float(change[2]), repeat = __uint_as_float(change[3]), debit = __uint_as_float(change[4]);
  float biased = value + bias;
  float repeated = biased > 0 ? biased / repeat : biased * repeat;
  half result = __float2half_rn(repeated - debit);
  // A negative overflow is a fault too. It must not quietly ban this word.
  *at = repeat > 0 && isfinite(repeat) && isfinite(__half2float(result)) ? result : __ushort_as_half(0x7e00);
}

__global__ void mask_kernel(draw_mask_t a) {
  int i = blockIdx.x * Threads + threadIdx.x, id = a.first + i;
  if (i >= a.columns || id >= a.words) return;
  unsigned r = static_cast<const unsigned*>(a.which)[blockIdx.y];
  if (r >= unsigned(a.rows)) return;
  const auto* bits = static_cast<const Key*>(a.allowed) + blockIdx.y * ((a.words + 63) / 64);
  if (!(bits[id / 64] & (1ull << (id % 64)))) {
    auto* at = static_cast<uint16_t*>(a.scores) + r * a.columns + i;
    if ((*at & 0x7fff) < 0x7c00) *at = 0xfc00;
  }
}

__device__ inline double sum(Scratch& s, double mine) {
  int t = threadIdx.x;
  for (int d = 16; d; d /= 2) mine += __shfl_xor_sync(~0u, mine, d);
  if (t % 32 == 0) s.sums[t / 32] = mine;
  __syncthreads();
  double total = 0;
  for (int i = 0; i < Threads / 32; ++i) total += s.sums[i];
  return total;
}

struct Entry {
  int id;
  float log_probability;
};
static_assert(sizeof(Entry) == 8);

// The softmax visits global IDs in a fixed order, even on gathered rows.
// Rank just the requested leaders. The chosen word may be outside that set.
__global__ void logs_kernel(draw_logprobs_t a) {
  __shared__ Scratch s;
  unsigned t = threadIdx.x;
  auto* out = static_cast<Entry*>(a.logs) + 21 * blockIdx.x;
  if (t < 21) out[t] = {-1, -INFINITY};
  __syncthreads();
  const auto* request = static_cast<const unsigned*>(a.requests) + 3 * blockIdx.x;
  unsigned r = request[0], n = request[1], full = request[2];
  if (r >= unsigned(a.rows) || n > 20 || full > 1) return;
  int id = static_cast<const int*>(a.drawn)[r];
  Dice dice = read(a.dice, r);
  if (id < 0 || id >= a.words || !dice.valid()) return;
  if (full) dice = {dice.greedy() ? 1.f : dice.temperature, 1.f, 0.f, 0, {}, {}};
  Scores row = scores(a, r);
  Range kept = filter(s, row, dice);
  if (!kept.best || kept.best == Fault) return;
  Weights weight(kept.best, dice);
  Key chosen = row(id);
  if (chosen < kept.least || weight(chosen) < weight.minimum) return;
  double subtotal = 0;
  for (int i = int(t); i < row.size; i += Threads) {
    Key key = row(i);
    if (key < kept.least) continue;
    double w = weight(key);
    if (w >= weight.minimum) subtotal += exp(w);
  }
  double normalizer = log(sum(s, subtotal));
  if (!t) out[0] = {id, float(weight(chosen) - normalizer)};
  if (!n) return;
  Range leaders = select(s, row, n);
  collect(s, row, max(leaders.least, kept.least));
  if (t < s.filled) {
    Key key = s.kept[t];
    double w = weight(key);
    if (w >= weight.minimum) {
      unsigned ahead = 0;
      for (unsigned i = 0; i < s.filled; ++i) ahead += s.kept[i] > key;
      out[1 + ahead] = {word(key), float(w - normalizer)};
    }
  }
}

const Kernels kernels(adjust_kernel, mask_kernel, logs_kernel);

}  // namespace
}  // namespace honeypot::draw

using namespace honeypot;
using namespace honeypot::draw;

int32_t draw_adjust(const draw_adjust_t* d, void* queue) {
  if (!local(d) || !d->changes || d->count < 1 || d->count > d->rows * d->words)
    return refuse("draw_adjust", "invalid change list or score dimensions");
  return launch("draw_adjust", adjust_kernel, (d->count + Threads - 1) / Threads, Threads, *d, queue);
}

int32_t draw_mask(const draw_mask_t* d, void* queue) {
  if (!local(d) || !d->which || !d->allowed || d->count < 1 || d->count > d->rows)
    return refuse("draw_mask", "invalid mask rows or score dimensions");
  return launch("draw_mask", mask_kernel, dim3((d->columns + Threads - 1) / Threads, d->count), Threads, *d, queue);
}

int32_t draw_logprobs(const draw_logprobs_t* d, void* queue) {
  if (!gathered(d) || !d->scores || !d->requests || !d->logs || d->count < 1 || d->count > d->rows)
    return refuse("draw_logprobs", "invalid log requests, scores or output");
  return launch("draw_logprobs", logs_kernel, d->count, Threads, *d, queue);
}
