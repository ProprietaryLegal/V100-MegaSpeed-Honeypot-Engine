// SPDX-License-Identifier: Apache-2.0
// PLI Labs' twelve-card build e1bc3acc3a2a355b, v41best6/best6.cu. Changed for Honeypot.
// VLLM_V41_BEST6: the last launch of a round's index search (v41index.so, VLLM_V41_INDEX_OWN6): of the places the four cards
// sent for a row, the best 512, in ascending order. The same answer and the same emptied mailbox as index_merge; the search's
// other launches do not change.
//
// Larger score first, and among equal ones the lower place. Above 4,096 places a card sends its best 512 and what else is of
// the same size, 1,024 at most; below that all it has.
//
//   the border   The highest of the four cards' lowest scores is a floor for the answer. One count of the 2,047 scores above it
//                finds the 512th. Where that lies higher, and below 4,096 places, a count of 32 scores a bin comes first. A floor that
//                is wrong costs that count and nothing else.
//   equal ones   The border's score may have more places than are wanted. They are laid into a map of the places, a bit each:
//                a place's rank is the number of bits below it, and the lowest stay.
//   the order    The same map with all 512 gives each its rank, which is where it goes. Nothing is sorted.
//
// One block a row. It waits for the four cards' `send` only, and not for ever.
#include "../common/door.hpp"
#include "../include/attention_doors.h"
#include "latent_mail.cuh"
#include <cuda_runtime.h>

#include <cstdint>

namespace {
constexpr int Threads = 1024, Warps = Threads / 32, Each = Cards * Room / Threads, Apart = Threads / Cards;
constexpr int Bins = 2048, Last = Bins - 1, Deal = Bins / Threads, Coarse = 5;
constexpr int Lowest = 65536, Highest = 131071;  // a score's order as it is sent; 0: nothing there
constexpr int Group = 64, Widest = 524800;       // places a count of the map stands for; places a mailbox can have
constexpr unsigned Full = 0xffffffffu;
constexpr uint64_t Patience = 60000000000ull;


struct Args {
  unsigned* status;
  Mail* mail;
  const int64_t* pos;  // [6]
  const bool* valid;   // [6]
  int* out;            // [6, 512]
  const int* blocks;   // [rows, 2048] when remapping, nullptr otherwise
  int rows, places, second;  // second: 1 if only every second token has a place
};
struct alignas(16) Few {
  int bins[Bins];  // the largest scores first
  int4 border;     // the bin with which there are 512; the places down to it; the places in it
  int fall[Cards], warps[Warps];
};
__host__ __device__ constexpr int groups(int places) { return (places + Group - 1) / Group; }
constexpr int shared_bytes(int places) { return sizeof(Few) + (groups(places) * int(sizeof(uint2) + sizeof(uint16_t)) + 15) / 16 * 16; }
static_assert(shared_bytes(Widest) <= 96 * 1024);

__device__ __forceinline__ uint2 look(const void* p) {
  uint2 v;
  asm volatile("ld.volatile.global.v2.b32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void clear(void* p) {
  asm volatile("st.volatile.global.v2.b32 [%0], {%1,%2};" : : "l"(p), "r"(0), "r"(0) : "memory");
}
__device__ __forceinline__ uint64_t now() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// The sum over the threads below this one. A barrier before `warps` may be written, one inside.
__device__ __forceinline__ int threads_below(int v, int* warps) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int own = v;
#pragma unroll
  for (int i = 1; i < 32; i *= 2) {
    const int t = __shfl_up_sync(Full, own, i);
    if (lane >= i) own += t;
  }
  if (lane == 31) warps[warp] = own;
  __syncthreads();
  int all = lane < warp ? warps[lane] : 0;
#pragma unroll
  for (int d = 16; d; d /= 2) all += __shfl_xor_sync(Full, all, d);
  return own - v + all;
}

template <bool Remap>
__global__ void __launch_bounds__(Threads) best6_kernel(const __grid_constant__ Args a) {
  extern __shared__ __align__(16) uint8_t shared[];
  Few& s = *reinterpret_cast<Few*>(shared);
  const int row = blockIdx.x, t = threadIdx.x, card = t & (Cards - 1), first = t / Cards;
  const int n = a.valid[row] ? max(0, min(int(a.pos[row] + 1) >> a.second, a.places)) : 0;
  int* const out = a.out + row * Top;
  const int* const blk = (Remap && row < a.rows) ? a.blocks + row * 2048 : nullptr;
  const auto map_id = [&](int p) { return (Remap && blk) ? blk[p >> 3] * 8 + (p & 7) : p; };
  if (n <= Top) {
    if (t < Top) out[t] = t < n ? map_id(t) : -1;
    return;
  }
  uint2* const map = reinterpret_cast<uint2*>(shared + sizeof(Few));                 // a bit a place
  uint16_t* const below = reinterpret_cast<uint16_t*>(map + groups(a.places));       // of a group: the bits in the groups before it
  const int all_groups = groups(n), per = (all_groups + Threads - 1) / Threads;
  const uint2 none = make_uint2(0, 0);
#pragma unroll
  for (int i = t; i < Bins / 2; i += Threads) reinterpret_cast<uint2*>(s.bins)[i] = none;
#pragma unroll 1
  for (int g = t; g < all_groups; g += Threads) map[g] = none;
  if (t < Cards) s.fall[t] = 0;
  if (!t) s.border = make_int4(0, 0, 0, 0);

  // A thread has every 256th of one card's places, asked for before it is known how many were sent.
  uint2* const from = a.mail->place[card][row] + first;
  volatile unsigned* const flag = &a.mail->count[card][row];
  uint2 e[Each];
  int sent = 0;
  bool bad = false;
  uint64_t until = 0;
#pragma unroll 1
  for (;;) {
#pragma unroll
    for (int j = 0; j < Each; ++j) e[j] = look(from + j * Apart);
    const unsigned count = *flag;
    if (count && !valid_count(count, n, card)) { bad = true; break; }
    sent = int(count) - 1;
    bool there = sent >= 0;
#pragma unroll
    for (int j = 0; j < Each; ++j) there &= first + j * Apart >= sent || (e[j].x && e[j].y);
    if (there) break;
    const uint64_t time = now();
    if (!until) until = time + Patience;
    if (time > until) { bad = true; break; }
  }
  // Every thread must reach the same barrier. No bitmap address may
  // be formed from a damaged or incomplete posting.
#pragma unroll
  for (int j = 0; j < Each; ++j)
    if (first + j * Apart < sent) bad |= e[j].x > unsigned(n) || (e[j].y >> 16) != 1;
  if (__syncthreads_or(bad)) {
    if (!t) atomicCAS(a.status, 0u, 18u);
    if (t < Top) out[t] = -1;
    return;
  }
  if (t < Cards) *flag = 0;
  int u[Each], fall = 0;
#pragma unroll
  for (int j = 0; j < Each; ++j) {
    const bool is = first + j * Apart < sent;
    if (is) clear(from + j * Apart), fall = max(fall, Highest - int(e[j].y));
    u[j] = is ? int(e[j].y) : 0, e[j].x -= 1;
  }

  int base = Lowest;
  const bool cut_by_size = n > Cards * Room;
  if (cut_by_size) {
#pragma unroll
    for (int d = Cards; d < 32; d *= 2) fall = max(fall, __shfl_xor_sync(Full, fall, d));  // lanes four apart are of one card
    if ((t & 31) < Cards) atomicMax(s.fall + card, fall);
    __syncthreads();
    base = Highest - min(min(s.fall[0], s.fall[1]), min(s.fall[2], s.fall[3]));
  }
  int4 border;
#pragma unroll 1
  for (int turn = cut_by_size ? 0 : 1;; ++turn) {
    const int shift = turn == 1 ? Coarse : 0;
#pragma unroll
    for (int j = 0; j < Each; ++j)
      if (u[j] >= base) atomicAdd(s.bins + max(Last - ((u[j] - base) >> shift), 0), 1);
    __syncthreads();
    int x[Deal], sum = 0;
#pragma unroll
    for (int i = 0; i < Deal; ++i) sum += x[i] = s.bins[t * Deal + i];
    int above = threads_below(sum, s.warps);
#pragma unroll
    for (int i = 0; i < Deal; ++i) {
      s.bins[t * Deal + i] = 0;
      if (above < Top && above + x[i] >= Top) s.border = make_int4(t * Deal + i, above + x[i], x[i], 0);
      above += x[i];
    }
    __syncthreads();
    border = s.border;
    if (turn == 2 || (!turn && border.x)) break;
    base = turn ? base + ((Last - border.x) << Coarse) : Lowest;
  }
  base += Last - border.x;  // the 512th score

  bool cut = border.y > Top;
  const int keep = border.z - (border.y - Top);  // so many of the equal ones stay
#pragma unroll 1
  for (;;) {
    const int high = cut ? base : Highest;
#pragma unroll
    for (int j = 0; j < Each; ++j)
      if (u[j] >= base && u[j] <= high) atomicOr(reinterpret_cast<unsigned*>(map) + e[j].x / 32, 1u << (e[j].x & 31));
    __syncthreads();
    int bits = 0;
    const int begin = t * per, end = min(begin + per, all_groups);
#pragma unroll 1
    for (int g = begin; g < end; ++g) {
      below[g] = uint16_t(bits);
      bits += __popc(map[g].x) + __popc(map[g].y);
    }
    const int under = threads_below(bits, s.warps);
#pragma unroll 1
    for (int g = begin; g < end; ++g) below[g] = uint16_t(below[g] + under);
    __syncthreads();
#pragma unroll
    for (int j = 0; j < Each; ++j)
      if (u[j] >= base && u[j] <= high) {
        const unsigned p = e[j].x, g = p / Group;
        const uint64_t lower = (1ull << (p % Group)) - 1;
        const int rank = below[g] + __popc(map[g].x & unsigned(lower)) + __popc(map[g].y & unsigned(lower >> 32));
        if (!cut)
          out[rank] = map_id(int(p));
        else if (rank >= keep)
          u[j] = 0;
      }
    if (!cut) return;
    cut = false;
    __syncthreads();
#pragma unroll 1
    for (int g = t; g < all_groups; g += Threads) map[g] = none;
    __syncthreads();
  }
}
}  // namespace

static_assert(sizeof(Mail) == 196704);
static honeypot::Kernels ready(shared_bytes(Widest), best6_kernel<false>, best6_kernel<true>);

int32_t attention_latent_best(const attention_latent_best_t* d, void* queue) {
  if (d->groups < 1 || d->groups > Widest || d->ratio < 1 || d->ratio > 2)
    return honeypot::refuse(__func__, "the bitmap requires 1 to 524800 groups and ratio one or two");
  const Args a{static_cast<unsigned*>(d->status), static_cast<Mail*>(d->mail), static_cast<const int64_t*>(d->positions),
               static_cast<const bool*>(d->valid), static_cast<int*>(d->chosen), nullptr, Rows, d->groups, d->ratio - 1};
  best6_kernel<false><<<Rows, Threads, shared_bytes(d->groups), static_cast<cudaStream_t>(queue)>>>(a);
  return honeypot::answer(__func__, cudaGetLastError());
}

int32_t attention_latent_best_remap(const attention_latent_best_remap_t* d, void* queue) {
  if (d->rows < 1 || d->rows > Rows || d->groups < 1 || d->groups > 16384 || d->ratio < 1 || d->ratio > 2)
    return honeypot::refuse(__func__, "the bitmap remap requires 1..6 rows, 1 to 16384 groups and ratio one or two");
  const Args a{static_cast<unsigned*>(d->status), static_cast<Mail*>(d->mail), static_cast<const int64_t*>(d->positions),
               static_cast<const bool*>(d->valid), static_cast<int*>(d->chosen), static_cast<const int*>(d->blocks),
               d->rows, d->groups, d->ratio - 1};
  best6_kernel<true><<<Rows, Threads, shared_bytes(d->groups), static_cast<cudaStream_t>(queue)>>>(a);
  return honeypot::answer(__func__, cudaGetLastError());
}
