// SPDX-License-Identifier: Apache-2.0
// The four quarters of the Engram's projection for a round of up to six rows, side by side on every card. PLI Labs' twelve-card build,
// v41open6/open6.cu, its gather. Changed: fewer rows than six, and a wait that ends says so in this card's box as our other links do.
//
// A block of one card has a partner in each other card, which writes into the slots that this block alone reads and empties. Which half of
// the slots a launch uses is the block's own turn. A card enters launch i + 2 only after it has every part of i + 1, and a card sends
// those only after its own launch i has ended, its slots empty again.
#include "../common/warp.cuh"
#include "exchange.cuh"

namespace {
using namespace honeypot;
using links::Box;
constexpr int Rows = 6, Cards = 4, Threads = 256;
constexpr int Quarter = 6400 / 8, Packs = Rows * Quarter;  // a card's part of a row and of six, in 16 bytes
constexpr unsigned Empty = 0x7f7f7f7fu;
constexpr unsigned long long Patience = 100'000'000;       // ns, for another card's packet

struct alignas(16) Mail {
  unsigned turn[64];
  uint4 data[2][Cards][Packs];
};
static_assert(sizeof(Mail) == 614656);

struct Take {
  Mail* mail[Cards];
  Box* status;
  const uint4* part;
  uint4* out;
  int rank, rows;
};

__device__ __forceinline__ unsigned long long now() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ uint4 get(const uint4* p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void send(uint4* p, uint4 v) {
  asm volatile("st.volatile.global.v4.b32 [%0], {%1,%2,%3,%4};" : : "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
// One NaN is kept for "nothing yet"; numbers and zeros go as they are.
__device__ __forceinline__ unsigned escape(unsigned word) { return word ^ (__vcmpeq2(word, Empty) & 0x017f017fu); }
__device__ __forceinline__ bool absent(uint4 v) { return __vcmpeq2(v.x, Empty) | __vcmpeq2(v.y, Empty) | __vcmpeq2(v.z, Empty) | __vcmpeq2(v.w, Empty); }

__global__ void gather(const __grid_constant__ Take a) {
  const int tid = threadIdx.x, index = blockIdx.x * Threads + tid;
  Mail& mine = *a.mail[a.rank];
  const unsigned bank = mine.turn[blockIdx.x];
  if (index < a.rows * Quarter) {
    const uint4 own = a.part[index];
    const uint4 value = make_uint4(escape(own.x), escape(own.y), escape(own.z), escape(own.w));
#pragma unroll
    for (int r = 0; r < Cards; ++r)
      if (r != a.rank) send(&a.mail[r]->data[bank][a.rank][index], value);
    uint4* out = a.out + index / Quarter * (Cards * Quarter) + index % Quarter;
    out[a.rank * Quarter] = own;
    const unsigned long long until = now() + Patience;
#pragma unroll
    for (int r = 0; r < Cards; ++r) {
      if (r == a.rank) continue;
      uint4* slot = &mine.data[bank][r][index];
      uint4 w = get(slot);
      while (absent(w)) {
        if (now() > until) {
          a.status->fault = 4u + r;
          break;
        }
        w = get(slot);
      }
      out[r * Quarter] = w;
      send(slot, make_uint4(Empty, Empty, Empty, Empty));
    }
  }
  __syncthreads();
  if (tid == 0) mine.turn[blockIdx.x] = bank ^ 1;
}
Kernels brought(gather);
}  // namespace

int32_t links_six_gather(const links_six_gather_t* d, void* queue) {
  const Take take{{static_cast<Mail*>(d->mail0), static_cast<Mail*>(d->mail1), static_cast<Mail*>(d->mail2), static_cast<Mail*>(d->mail3)},
                  static_cast<Box*>(d->status), static_cast<const uint4*>(d->part), static_cast<uint4*>(d->output), d->rank, d->rows};
  return launch_together(__func__, gather, dim3((d->rows * Quarter + Threads - 1) / Threads), Threads, take, queue);
}
