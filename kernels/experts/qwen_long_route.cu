// SPDX-License-Identifier: Apache-2.0
#include "qwen.cuh"
#include "qwen_router_product.cuh"

namespace {
using namespace honeypot;
using namespace honeypot::rows;
using qwen::winners;
using links::Box;

#include "read_route.cuh"

// The first 16 words of each row are reserved for sharing the results.
// A stripe covers at most a quarter rounded up, so local scores and all
// 256 router norms fit in the rest of the original score allocation.
struct Screen {
  int rows;
  const half *inputs, *weights;
  float *scores, *norms;
  static constexpr int columns = 256;
  __device__ const half* left() const { return inputs; }
  __device__ const half* right() const { return weights; }
  __device__ void store(int i, float x, float y) {
    reinterpret_cast<float2*>(scores)[i / 2] = make_float2(x, y);
  }
};

__global__ __launch_bounds__(128) void approximate(Screen a) {
  __shared__ uint4 tile[8 * (32 + 64)];
  qwen_screen::multiply<2048, 32, 64, 16, 32>(a, tile);
}

__global__ void lengths(Screen a) {
  const half* x = a.weights + warp() * 2048;
  float norm = 0;
#pragma unroll 8
  for (int k = lane(); k < 2048; k += 32) {
    float y = float(x[k]);
    norm = fmaf(y, y, norm);
  }
  norm = warp_sum(norm);
  if (!lane()) a.norms[warp()] = sqrtf(norm);
}

struct Choice { Screen screen; experts_route_t result; };

// The eighth highest of 256 finite numbers in a block's memory. One warp.
__device__ __forceinline__ float eighth(const float* all) {
  float own[8], highest = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) own[i] = all[lane() + 32 * i];
#pragma unroll 1
  for (int j = 0; j < 8; ++j) {
    float best = own[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) best = fmaxf(best, own[i]);
    highest = warp_max(best);
    // One of those that are equal goes.
    bool mine = lane() == __ffs(__ballot_sync(~0u, best == highest)) - 1;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const bool it = mine && own[i] == highest;
      if (it) own[i] = -CUDART_INF_F;
      mine &= !it;
    }
  }
  return highest;
}

// A block a row. The approximate scores say who can be among the eight at all, nine or ten as a rule; those are added up once
// more in the order of the program for few rows, and these sums choose and weigh.
__global__ __launch_bounds__(256) void choose(Choice job) {
  const Screen& a = job.screen;
  __shared__ uint4 row[256];
  __shared__ float scores[256], squares[8], norms[8], cut;
  __shared__ unsigned mask[8];
  __shared__ int id[256];
  const int r = blockIdx.x, t = threadIdx.x, w = t / 32;
  const uint4 numbers = reinterpret_cast<const uint4*>(a.inputs + r * 2048)[t];
  const float value = a.scores[r * 256 + t];
  row[t] = numbers;
  scores[t] = value;
  float square = 0;
  for (unsigned two : {numbers.x, numbers.y, numbers.z, numbers.w}) {
    const float2 v = honeypot::as_floats(two);
    square = fmaf(v.x, v.x, fmaf(v.y, v.y, square));
  }
  square = warp_sum(square);
  const float norm = warp_max(a.norms[t]);
  if (!lane()) {
    squares[w] = square;
    norms[w] = norm;
  }
  const int bad = __syncthreads_or(!isfinite(value));
  if (!w) {
    const float it = eighth(scores);
    if (!lane()) cut = it;
  }
  float ss = 0, bound = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    ss += squares[i];
    bound = fmaxf(bound, norms[i]);
  }
  __syncthreads();
  // Eight experts have an approximate score of `cut` or more, so whoever is among the eight has at least `cut` less what both
  // sums are off. MEASURED on a V100 with real rows: the tensor cores' sums are off by 2^-19.9 of |row| |expert| in the middle and
  // by 2^-18.8 at most. The room here is seven times that. Two experts nearer to each other than this are as good as equal: the
  // half numbers of the row itself are off by 2^-11.
  const float limit = cut - bound * sqrtf(ss) * 0x1p-16f;
  const bool keep = bad || value >= limit;
  const unsigned bits = __ballot_sync(~0u, keep);
  if (!lane()) mask[w] = bits;
  scores[t] = -CUDART_MAX_NORMAL_F;
  __syncthreads();
  int prior = 0, count = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    int n = __popc(mask[i]);
    if (i < w) prior += n;
    count += n;
  }
  if (keep) id[prior + __popc(bits & ((1u << lane()) - 1))] = t;
  __syncthreads();
  const half* const in = reinterpret_cast<const half*>(row);
  for (int i = w; i < count; i += 8) {
    int expert = id[i];
    const half* weight = a.weights + expert * 2048;
    float sum = 0;
#pragma unroll 16
    for (int k = lane(); k < 2048; k += 32) sum = fmaf(float(in[k]), float(weight[k]), sum);
    sum = warp_sum(sum);
    if (!lane()) scores[expert] = sum;
  }
  __syncthreads();
  if (!w) winners(job.result, r, lane(), scores);
}

constexpr auto name = "experts_qwen_long_route";
using Work = experts_qwen_long_route_t;

struct Barrier {
  links::Group group;
  Box* state;
  int rows, phase;
};

__global__ void wait(Barrier a) {
  const auto shape = make_uint4(a.rows, a.group.cards, 8, a.phase);
  if (!a.state->fault && !links::meet(a.group, shape, 0, 1)) a.state->fault = a.group.here()->fault;
}

__global__ void publish(Work a) {
  const int stripe = (a.rows + a.cards - 1) / a.cards;
  const int i = 2 * a.rank * stripe + blockIdx.x * 256 + threadIdx.x;
  if (i >= 2 * min(a.rows, (a.rank + 1) * stripe) || static_cast<Box*>(a.state)->fault) return;
  const auto send = [&](int j) {
    const auto word = static_cast<const uint4*>(a.scores)[j];
    static_cast<uint4*>(a.peer0)[j] = word;
    if (a.cards == 4) {
      static_cast<uint4*>(a.peer1)[j] = word;
      static_cast<uint4*>(a.peer2)[j] = word;
    }
  };
  send(i);
  send(i + 2 * a.rows);
}

// Scratch holds one ID and weight per slot, then one 256-bin histogram
// per tile. Until the final scatter the IDs stay in original slot order.
__device__ int* bins(const Work& a, int tile) { return ints(a.scores) + 16 * a.rows + tile * 256; }
__device__ int expert(const Work& a, int slot) {
  return static_cast<const Box*>(a.state)->fault ? 0 : ints(a.scores)[slot];
}

__global__ void count(Work a) {
  __shared__ int total[256];
  const int t = threadIdx.x, i = blockIdx.x * 256 + t;
  total[t] = 0;
  __syncthreads();
  if (i < 8 * a.rows) {
    atomicAdd(total + expert(a, i), 1);
    f(a.weights)[i] = static_cast<const Box*>(a.state)->fault ? CUDART_NAN_F : f(a.scores)[8 * a.rows + i];
    ints(a.ids)[i] = -1;
    ints(a.offsets)[i] = 8 * a.rows;
  }
  __syncthreads();
  bins(a, blockIdx.x)[t] = total[t];
}

// A prefix counts both active experts (at most 256) and slots (at most
// 32768). Nine low bits keep the two counts independent in one scan.
__global__ void order(Work a) {
  const int e = threadIdx.x, tiles = (8 * a.rows + 255) / 256;
  int used = 0;
#pragma unroll 8
  for (int i = 0; i < tiles; ++i) {
    int& n = bins(a, i)[e];
    const int next = used + n;
    n = used;
    used = next;
  }
  constexpr int unit = 512;
  int sum = used * unit + (used != 0);
#pragma unroll
  for (int step = 1; step < 32; step *= 2) {
    const int previous = __shfl_up_sync(~0u, sum, step);
    if (lane() >= step) sum += previous;
  }
  __shared__ int totals[8];
  if (lane() == 31) totals[e / 32] = sum;
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 7; ++i)
    if (i < e / 32) sum += totals[i];
  const int start = sum / unit - used;
  bins(a, tiles)[e] = start;
  if (used) {
    const int index = sum % unit - 1;
    ints(a.ids)[index] = e;
    ints(a.offsets)[index] = start;
  }
  if (!e) ints(a.offsets)[8 * a.rows] = 8 * a.rows;
}

__global__ void scatter(Work a) {
  __shared__ unsigned char sizes[8][256];
  const int t = threadIdx.x, w = t / 32, slot = 256 * blockIdx.x + t;
  const int e = slot < 8 * a.rows ? expert(a, slot) : 256;
  const unsigned equal = __match_any_sync(~0u, e);
#pragma unroll
  for (int i = 0; i < 8; ++i) sizes[i][t] = 0;
  __syncthreads();
  if (e < 256 && lane() == __ffs(equal) - 1) sizes[w][e] = __popc(equal);
  __syncthreads();
  if (e >= 256) return;
  int place = bins(a, gridDim.x)[e] + bins(a, blockIdx.x)[e];
#pragma unroll
  for (int i = 0; i < 7; ++i)
    if (i < w) place += sizes[i][e];
  ints(a.perm)[place + __popc(equal & ((1u << lane()) - 1))] = slot;
}

__global__ void bypass(experts_qwen_route_t a) {
  if (warp() < a.rows) qwen::gain(a, warp());
}

using Pair = qwen::SharedGate<2>;
using Board = qwen::SharedGate<4>;
Kernels route(read_route, approximate, lengths, choose, wait, publish, count, order, scatter, bypass, dense::many<Pair, 16>, dense::many<Board, 16>);

Box* box(void* mail) {
  constexpr int at = offsetof(links::MailHead, sum);
  static_assert(at % alignof(Box) == 0 && sizeof(Box) <= 256);
  return mail ? reinterpret_cast<Box*>(static_cast<char*>(mail) + at) : nullptr;
}
}  // namespace

int32_t experts_qwen_long_route(const Work* d, void* queue) {
  if ((d->cards != 2 && d->cards != 4) || d->rank < 0 || d->rank >= d->cards || d->rows < 1024)
    return refuse(name, "bad rank or row count");
  void* boxes[] = {d->mail0, d->mail1, d->mail2, d->mail3};
  void* rows[] = {d->scores, d->peer0, d->peer1, d->peer2};
  for (int i = 0; i < 4; ++i) {
    if ((i < d->cards) != bool(boxes[i]) || (i < d->cards) != bool(rows[i]) ||
        uintptr_t(boxes[i]) % 16 || uintptr_t(rows[i]) % 16)
      return refuse(name, "missing, extra or unaligned peer");
    for (int j = 0; j < i && i < d->cards; ++j)
      if (rows[i] == rows[j] || boxes[i] == boxes[j]) return refuse(name, "duplicate peer");
  }
  const links::Group g{d->rank, d->cards, 0, box(d->mail0), box(d->mail1), box(d->mail2), box(d->mail3)};
  auto* state = static_cast<Box*>(d->state);
  const int stripe = (d->rows + d->cards - 1) / d->cards, first = d->rank * stripe;
  const int n = min(stripe, d->rows - first), tiles = (d->rows * 8 + 255) / 256;
  const experts_route_t own{n, static_cast<const half*>(d->hidden) + first * 2048, d->router,
                            static_cast<float*>(d->scores) + 8 * (d->rows + first), nullptr,
                            static_cast<int*>(d->scores) + 8 * first, nullptr};
  const experts_qwen_route_t all{d->rank, d->cards, d->rows, d->hidden, d->router, d->gate, d->up, d->bypass,
                                 d->middle, d->gain, d->weights, d->perm, d->ids, d->offsets, d->scores};
  if (int e = launch(name, wait, 1, 1, Barrier{g, state, d->rows, 0}, queue)) return e;
  if (d->cards == 4 && d->rows >= 2048) {
    float* work = static_cast<float*>(d->scores) + 16 * d->rows;
    const Screen screen{n, static_cast<const half*>(own.hidden), static_cast<const half*>(own.router),
                        work, work + n * 256};
    if (int e = launch(name, approximate, dim3((n + 31) / 32, 4), 128, screen, queue)) return e;
    if (int e = launch(name, lengths, 32, 256, screen, queue)) return e;
    if (int e = launch(name, choose, n, 256, Choice{screen, own}, queue)) return e;
  } else {
    if (int e = launch(name, read_route, (n + Batch - 1) / Batch, RouteThreads, own, queue)) return e;
  }
  if (int e = launch(name, publish, (n * 2 + 255) / 256, 256, *d, queue)) return e;
  const int err = d->cards == 2 ? dense::run<16>(name, Pair{all}, queue) : dense::run<16>(name, Board{all}, queue);
  if (err) return err;
  if (int e = launch(name, bypass, (d->rows + 7) / 8, 256, all, queue)) return e;
  if (int e = launch(name, wait, 1, 1, Barrier{g, state, d->rows, 1}, queue)) return e;
  if (int e = launch(name, count, tiles, 256, *d, queue)) return e;
  if (int e = launch(name, order, 1, 256, *d, queue)) return e;
  return launch(name, scatter, tiles, 256, *d, queue);
}
