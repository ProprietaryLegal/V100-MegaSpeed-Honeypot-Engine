// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Both projections of a round's queries in one launch. The first, with the window's keys beside it, goes over four cards: each multiplies
// a quarter of its columns, sends them to the others and norms what it has of all four. The second is this card's own heads.
//
// From PLI Labs' twelve-card build e1bc3acc3a2a355b: v41slim/slim_split.cu for the first and v41lean6/lean6.cu for the second. The same
// sums in the same order, so the same bytes.
//
// Why one launch: the first spends its time on its way: ten loads one after the other, then the wires. The second has 7.9 MB to read, and
// those can come meanwhile. Why other blocks: the first asked for a chain's next weights only when it had multiplied the last ones. Here
// four warps share a chain and take turns, so the next weights are unpacked while the current turn multiplies.
//
// 80 blocks of 512 threads. The first 14 have a tile each. Two more take three rows apiece and norm them. The last 64 have four
// tiles each. They wait for the first 14 to start fetching weights, ask for their own, then wait for the normed rows.
//
// A mailbox holds one launch and has no turns. A part may be written again only after all four cards have taken the last one: between two
// launches of this program there must be a four-card sum in the same queue (every layer has two), which no card passes before all have
// finished this launch.
#include "../common/door.hpp"
#include "../common/five.cuh"
#include "../common/patience.cuh"
#include "../common/tensor.cuh"
#include "../include/attention_doors.h"
#include "latent_sums.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "latent_dmv.cuh"

namespace {
using honeypot::Tile;
using honeypot::latent::Rows, honeypot::latent::Panel, honeypot::latent::Sums, honeypot::latent::line_of;
namespace five = honeypot::five;
namespace latent = honeypot::latent;
constexpr int Wide = 1792, Low = 1280, Deep = 5120, Heads = 8192;
constexpr int Chains = 4, Groups = Deep / 128, Turns = Groups / Chains, Short = Low / 128;  // groups of 128 places: a chain has every fourth
constexpr int Cards = 4, Share = Wide / Panel / Cards;                                      // tiles of the first projection on a card
constexpr int Senders = Share, Takers = 2, Tiles = 4, Lasts = Heads / Panel / Tiles, Blocks = Senders + Takers + Lasts, Threads = 512;
constexpr int Pack = 8, Slots = Wide / Pack;  // eight halves are one word of the exchange
constexpr int Mine = Rows / Takers, Line = 64;  // a taker's rows, and the threads of a row
constexpr unsigned Empty = 0x7f7f7f7fu;
static_assert(Blocks == 80 && Threads == 32 * Tiles * Chains && Threads == 32 * Chains * 4);

struct Args {
  unsigned* status;
  uint4* box[Cards];  // [6, 224]
  int rank, rows;
  const uint4* x;     // FP16 [rows, 5120]
  XSeg s[2];          // wq_a, wkv
  const float* norm;  // [1280]
  half *low, *raw;    // [6, 1280], [6, 512]
  five::Plane last;   // wq_b
  half* query;        // [6, 8192]
  unsigned* work;     // senders fetching weights, takers done, last blocks done; zero between launches
};
enum { Asked, Taken, Through };

__device__ __forceinline__ void send(uint4* dst, uint4 value) {
  asm volatile("st.volatile.global.v4.b32 [%0], {%1,%2,%3,%4};"
               : : "l"(dst), "r"(value.x), "r"(value.y), "r"(value.z), "r"(value.w) : "memory");
}
__device__ __forceinline__ uint4 get(const uint4* src) {
  uint4 value;
  asm volatile("ld.volatile.global.v4.b32 {%0,%1,%2,%3}, [%4];"
               : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w) : "l"(src) : "memory");
  return value;
}
// One NaN pattern means "not there yet". Every finite number, zero and infinity passes unchanged.
__device__ __forceinline__ unsigned escape(unsigned word) { return word ^ (__vcmpeq2(word, Empty) & 0x017f017fu); }
__device__ __forceinline__ unsigned missing(uint4 w) {
  return __vcmpeq2(w.x, Empty) | __vcmpeq2(w.y, Empty) | __vcmpeq2(w.z, Empty) | __vcmpeq2(w.w, Empty);
}
// One thread for its block, behind a barrier: what the block wrote before can be read by whoever sees the count (PTX manual, memory
// consistency model: a barrier synchronizes, a release covers all before it).
__device__ __forceinline__ unsigned count_up(unsigned* count) {
  unsigned before;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(before) : "l"(count) : "memory");
  return before;
}
__device__ __forceinline__ void until(const unsigned* count, unsigned wanted) {
  unsigned now;
  do asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(now) : "l"(count) : "memory");
  while (now < wanted);
}

// Rows in shared memory, one word further from row to row than they are long: the rows that a warp reads together lie in different banks.
template <int Width>
struct Laid {
  static constexpr int Quads = Width / 8, Pitch = Quads + 1;
  static_assert(Quads % 8 == 0);
  uint4 of[Rows * Pitch];
};
template <int Width>
struct Rowed {
  using Shared = Laid<Width>;
  static constexpr int Each = (Rows * Shared::Quads + Threads - 1) / Threads;
  uint4 v[Each];
  // The first projection filled all six rows. Read only after the takers have released them.
  __device__ __forceinline__ void ask(const uint4* from) {
#pragma unroll
    for (int n = 0; n < Each; ++n)
      if (const int i = threadIdx.x + n * Threads; i < Rows * Shared::Quads) v[n] = from[i];
  }
  __device__ __forceinline__ void lay(Shared& to) const {
#pragma unroll
    for (int n = 0; n < Each; ++n)
      if (const int i = threadIdx.x + n * Threads; i < Rows * Shared::Quads) to.of[i / Shared::Quads * Shared::Pitch + i % Shared::Quads] = v[n];
    __syncthreads();
  }
};

struct Sending {
  Laid<128> x[Threads / 32];
  Sums chain[Chains];
};
__device__ __forceinline__ void project(const Args& a, Sending& hall) {
  constexpr int Team = Threads / 32 / Chains;
  static_assert(Team == 4);
  // A turn uses four consecutive warps, one per chain. Its predecessor
  // signals just these four. The other turns can unpack while they wait.
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, chain = warp % Chains, mine = warp / Chains;
  const int tile = a.rank * Share + blockIdx.x;
  const XSeg& sg = a.s[tile >= Low / Panel];
  const int own = tile - sg.tile0;
  XLd<kXQ8> held;
  x_load<kXQ8>(held, sg, own, warp, Groups, lane);
#pragma unroll
  for (int next = warp + Team * Chains; next < Groups; next += Team * Chains) {
    const size_t at = size_t(own) * Groups + next;
    const char *codes = reinterpret_cast<const char*>(sg.codes + at * 8 * 32), *scale = reinterpret_cast<const char*>(sg.scale + at * 32);
    asm volatile("prefetch.global.L2 [%0];" :: "l"(codes + lane * 128));
    if (lane < 4) asm volatile("prefetch.global.L2 [%0];" :: "l"(scale + lane * 128));
  }
  if (!t) count_up(a.work + Asked);
  using Shared = Laid<Deep>;
  const int rows = a.rows;
  const uint4* from = a.x;
  Laid<128>& stripe = hall.x[warp];
  const uint4* place = stripe.of + line_of(lane) * Laid<128>::Pitch;
#pragma unroll 1
  for (int turn = 0; turn < Turns; ++turn) {
    if (turn % Team != mine) continue;
    // One warp brings the 128 inputs for its own turn. It never
    // needs a row read by another warp.
#pragma unroll
    for (int pair = 0; pair < Rows / 2; ++pair) {
      const int row = 2 * pair + lane / 16;
      const int i = row * Shared::Quads + (chain + turn * Chains) * 16 + (lane & 15);
      stripe.of[row * Laid<128>::Pitch + (lane & 15)] = __ldg(&from[row < rows ? i : i % Shared::Quads]);
    }
    uint32_t w[4][16];
#pragma unroll
    for (int st = 0; st < 4; ++st) x_decode<kXQ8>(held, st, w[st]);
    __syncwarp();
    // Barrier 0 belongs to the block. Barriers 1..4 each have 128
    // writers and 128 readers. A barrier cannot be reused until the
    // sums have gone around to this team again.
    Tile sum;
    if (turn) {
      asm volatile("barrier.sync %0, 256;" :: "r"(1 + mine) : "memory");
      sum = hall.chain[chain].get();
    } else sum.clear();
#pragma unroll
    for (int st = 0; st < 4; ++st) latent::thirty_two(sum, place + st * 4, w[st]);
    hall.chain[chain].put(sum);
    if (turn + 1 < Turns) asm volatile("barrier.arrive %0, 256;" :: "r"(1 + (mine + 1) % Team) : "memory");
    if (turn + Team < Turns) x_load<kXQ8>(held, sg, own, chain + (turn + Team) * Chains, Groups, lane);
  }
  __syncthreads();
  if (t < Rows * Panel / Pack) {  // eight columns of a row for a thread
    const int row = t / 4, eight = t % 4;
    half2 v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = latent::rounded(latent::chained<Chains>(hall.chain, row, eight * 4 + i));
    const uint4 bits = *reinterpret_cast<const uint4*>(v);
    const uint4 value = make_uint4(escape(bits.x), escape(bits.y), escape(bits.z), escape(bits.w));
#pragma unroll
    for (int r = 0; r < Cards; ++r) send(a.box[r] + row * Slots + tile * 4 + eight, value);
  }
}

__device__ __forceinline__ unsigned long long now() {
  unsigned long long ns;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns));
  return ns;
}

// One row: 224 packets, up to four a thread.
struct Taking {
  float sum[2];
};
struct Held {
  uint4 value[3], weight[3][2];
};
__device__ __forceinline__ void collect(const Args& a, Taking& s, Held& kept, int row) {
  const int t = threadIdx.x % Line;
  // Its packets in the order of the sum: the thread's eight squares, eight more from 1,024 on (as far as the row goes), then those of
  // thread t + 64, which has only eight. Last the key's, which passes through.
  const auto place = [&](int i) { return t + (i == 0 ? 0 : i == 1 ? 2 * Line : i == 2 ? Line : Low / Pack); };
  const auto there = [&](int i) { return i != 1 || t < Low / Pack - 2 * Line; };
#pragma unroll
  for (int i = 0; i < 3; ++i)
    if (there(i)) {
      const uint4* from = reinterpret_cast<const uint4*>(a.norm) + 2 * place(i);
      kept.weight[i][0] = __ldg(from), kept.weight[i][1] = __ldg(from + 1);
    }
  // Ask for all the packets at once. A delayed sender must not hold
  // up the first request to the other three.
  uint4 words[4]{};
  unsigned pending = 0;
  uint4* const mail = a.box[a.rank] + row * Slots;
  const auto until_ns = now() + honeypot::links::Patience;
#pragma unroll
  for (int i = 0; i < 4; ++i)
    if (there(i)) words[i] = get(mail + place(i));
#pragma unroll
  for (int i = 0; i < 4; ++i)
    if (there(i) && missing(words[i])) pending |= 1u << i;
  while (pending) {
    if (now() > until_ns) {
#pragma unroll
      for (int i = 0; i < 4; ++i)
        if (pending & (1u << i)) {
          atomicCAS(a.status, 0u, 4u + place(i) / (Slots / Cards));
          words[i] = {};
        }
      break;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
      if (pending & (1u << i)) words[i] = get(mail + place(i));
#pragma unroll
    for (int i = 0; i < 4; ++i)
      if ((pending & (1u << i)) && !missing(words[i])) pending ^= 1u << i;
  }
  float sum = 0.f, first = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    if (i == 2) first = sum, sum = 0.f;
    if (!there(i)) continue;
    const uint4 w = words[i];
    send(mail + place(i), make_uint4(Empty, Empty, Empty, Empty));
    if (i == 3) {
      reinterpret_cast<uint4*>(a.raw + row * (Wide - Low))[t] = w;
      break;
    }
    kept.value[i] = w;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 v = __half22float2(reinterpret_cast<const half2*>(&w)[j]);
      sum = __fadd_rn(__fadd_rn(sum, __fmul_rn(v.x, v.x)), __fmul_rn(v.y, v.y));
    }
  }
#pragma unroll 1
  for (int step = 16; step; step /= 2) {
    first = __fadd_rn(first, __shfl_xor_sync(0xffffffffu, first, step));
    sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, step));
  }
  if (t % 32 == 0) s.sum[t / 32] = __fadd_rn(first, sum);
}
__device__ __forceinline__ void norm(const Args& a, const Taking& s, const Held& kept, int row) {
  const int t = threadIdx.x % Line;
  float mean, scale;
  asm("div.full.f32 %0,%1,%2;" : "=f"(mean) : "f"(__fadd_rn(s.sum[0], s.sum[1])), "f"(float(Low)));
  asm("rsqrt.approx.ftz.f32 %0,%1;" : "=f"(scale) : "f"(__fadd_rn(mean, 1.0e-20f)));
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    const int place = t + (i == 0 ? 0 : i == 1 ? 2 * Line : Line);
    if (i == 1 && t >= Low / Pack - 2 * Line) continue;
    const uint4 w = kept.value[i], by[2] = {kept.weight[i][0], kept.weight[i][1]};
    half2 out[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 v = __half22float2(reinterpret_cast<const half2*>(&w)[j]), n = reinterpret_cast<const float2*>(by)[j];
      out[j] = __floats2half2_rn(__fmul_rn(__fmul_rn(scale, v.x), n.x), __fmul_rn(__fmul_rn(scale, v.y), n.y));
    }
    reinterpret_cast<uint4*>(a.low + row * Low)[place] = *reinterpret_cast<const uint4*>(out);
  }
}

struct Last {
  Laid<Low> x;
  Sums sums[Tiles][Chains];
};
// Four tiles of the second projection: a warp has a chain of a tile, two or three groups, and all of their weights in its registers when
// the rows come.
__device__ __forceinline__ void heads(const Args& a, Last& hall) {
  constexpr int Most = (Short + Chains - 1) / Chains;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, chain = warp % Chains;
  const int first = (blockIdx.x - Senders - Takers) * Tiles, tile = first + warp / Chains;
#ifndef AT_ONCE
  if (!t) until(a.work + Asked, Senders);
  __syncthreads();
#endif
  five::Group held[Most];
#pragma unroll
  for (int k = 0; k < Most; ++k)
    if (const int group = chain + k * Chains; group < Short) held[k] = five::load(a.last, tile * Short + group, lane);
  if (!t) until(a.work + Taken, Takers);
  __syncthreads();
  Rowed<Low> x;
  x.ask(reinterpret_cast<const uint4*>(a.low));
  x.lay(hall.x);
  const uint4* in = hall.x.of + line_of(lane) * Laid<Low>::Pitch;
  Tile sum;
  sum.clear();
#pragma unroll
  for (int k = 0; k < Most; ++k)
    if (const int group = chain + k * Chains; group < Short) latent::multiply(sum, in + group * 16, held[k]);
  hall.sums[warp / Chains][chain].put(sum);
  __syncthreads();
  if (const int i = t / (Rows * Panel / 2); i < Tiles) {
    const int row = t / (Panel / 2) % Rows, pair = t % (Panel / 2);
    reinterpret_cast<half2*>(a.query + row * Heads + (first + i) * Panel)[pair] = latent::rounded(latent::chained<Chains>(hall.sums[i], row, pair));
  }
  __syncthreads();
  if (!t && count_up(a.work + Through) == Lasts - 1) a.work[Asked] = a.work[Taken] = a.work[Through] = 0;  // the last one leaves them as they were
}

union Hall {
  Sending sending;
  Taking taking[Mine];
  Last last;
};
__global__ void __launch_bounds__(Threads, 1) queries(const __grid_constant__ Args a) {
  extern __shared__ __align__(16) char room[];
  Hall& hall = *reinterpret_cast<Hall*>(room);
  const int t = threadIdx.x, block = blockIdx.x;
  if (block < Senders) {
    project(a, hall.sending);
  } else if (block < Senders + Takers) {
    const int own = t / Line, row = (block - Senders) * Mine + own;
    Held kept{};
    if (own < Mine) collect(a, hall.taking[own], kept, row);
    __syncthreads();
    if (own < Mine) norm(a, hall.taking[own], kept, row);
    __syncthreads();
    if (!t) count_up(a.work + Taken);
  } else {
    heads(a, hall.last);
  }
}
}  // namespace

static honeypot::Kernels ready(sizeof(Hall), queries);

int32_t attention_latent_queries(const attention_latent_queries_t* d, void* queue) {
  if (unsigned(d->rank) >= Cards) return honeypot::refuse(__func__, "rank outside the four-card board");
  Args a{};
  a.status = static_cast<unsigned*>(d->status);
  a.rank = d->rank, a.rows = d->rows;
  a.box[0] = static_cast<uint4*>(d->box0), a.box[1] = static_cast<uint4*>(d->box1), a.box[2] = static_cast<uint4*>(d->box2), a.box[3] = static_cast<uint4*>(d->box3);
  a.x = static_cast<const uint4*>(d->hidden);
  a.s[0].codes = static_cast<const uint4*>(d->qa), a.s[0].scale = static_cast<const uint4*>(d->qa_scale);
  a.s[1].codes = static_cast<const uint4*>(d->kv), a.s[1].scale = static_cast<const uint4*>(d->kv_scale), a.s[1].tile0 = Low / Panel;
  a.norm = static_cast<const float*>(d->norm);
  a.low = static_cast<half*>(d->low), a.raw = static_cast<half*>(d->raw);
  a.last = {static_cast<const uint4*>(d->codes0), static_cast<const uint4*>(d->high0), static_cast<const uint4*>(d->scale0)};
  a.query = static_cast<half*>(d->output);
  a.work = static_cast<unsigned*>(d->work);
  return honeypot::launch_together(__func__, queries, Blocks, Threads, a, queue);
}
