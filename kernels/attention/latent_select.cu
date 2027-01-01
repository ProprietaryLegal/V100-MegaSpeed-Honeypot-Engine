// SPDX-License-Identifier: Apache-2.0
// PLI Labs' twelve-card build e1bc3acc3a2a355b, v41slim/slim_index.cu. Changed for Honeypot.
// The index search of a round's six rows over a stage's four cards: each row's best 512 places of the conversation, by
// the sum of the four cards' scores. The bytes of v41decode's score_push6 and v41astra's index_select, which are seven
// launches.
//
// Why: today every card gets every sum and then makes the same choice as the other three. Here a card sums a quarter
// of the places, chooses among them and sends the others only what can still be among the best 512: about 530 places a
// row in place of up to 524,288. And no wait needs a fence, because a value says itself that it has come.
//
//   score   each card's part of every place's score, into the mailbox of the card the place belongs to
//   own     waits for the four parts, adds them, counts the sums by size
//   send    the places of the own quarter at or above the size that leaves 512 or a few more, to all four cards
//   merge   waits for the four cards' places, takes the best 512 in the order of their places
//
// Order: larger score first, and among equal ones the lower place. The best 512 of all places lie among the best 512
// of each quarter, so what `send` leaves out can never be chosen.
//
// One launch of each a search, and no turns: no card passes `merge` before the other three have left `own`, and none
// can fill a mailbox of the next search before this card has scored it. That needs a row that waits in `merge`
// whenever there is anything to wait for in `own`: both ask the same number, the longest row's places (Args::end). And
// it needs that every card waits in `own`: above 512 places each has at least the 128 of the first stretch.
// A block waits only for launches before its own, on any card.
#include "../common/door.hpp"
#include "../include/attention_doors.h"
#include "latent_mail.cuh"
#include <cooperative_groups.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {
struct Parts {
  uint16_t* box[Cards];
  int rank, pitch;
};
__device__ __forceinline__ half2 pairbits(unsigned v) {
  return __halves2half2(__ushort_as_half(v & 65535), __ushort_as_half(v >> 16));
}
__device__ __forceinline__ bool expired(long long start) {
  return clock64() - start > 46000000000ll;
}
constexpr int Shift = 5, Bins = 65536 >> Shift;  // a size: 32 neighbouring values
constexpr int OwnBlocks = 26 * Rows, SendBlocks = 13 * Rows;
constexpr int OwnThreads = 256, SendThreads = 512, Last = (1 << 20) - 1;
constexpr unsigned Full = 0xffffffffu;

struct Work {
  int size[Rows][Bins], sent[Rows];
};
struct Args {
  unsigned* status;
  Parts parts;
  Mail* mail[Cards];
  uint16_t* sum;  // [6, pitch / 4], this card's places without the others'
  Work* work;
  const int64_t* pos;    // [6]
  const bool* valid;     // [6]
  int* out;  // [6, 512]
  int places, ratio;
  bool told;  // `latent_share` has filled every card's table
  __device__ __forceinline__ int n(int row) const { return valid[row] ? max(0, min(int(pos[row] + 1) / ratio, places)) : 0; }
  __device__ __forceinline__ int end() const {
    int most = 0;
#pragma unroll
    for (int r = 0; r < Rows; ++r) most = max(most, n(r));
    return most;
  }
};

__device__ __forceinline__ uint2 look(const void* p) {
  uint2 v;
  asm volatile("ld.volatile.global.v2.b32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void post(void* p, unsigned a, unsigned b) {
  asm volatile("st.volatile.global.v2.b32 [%0], {%1,%2};" : : "l"(p), "r"(a), "r"(b) : "memory");
}
// Larger halves first, -0 below +0: index.cu's order.
__host__ __device__ __forceinline__ unsigned order(unsigned u) { return (u & 32768u) ? 65535u - u : u | 32768u; }
// The order of the block search (latent_blocks.cu), which has both zeros at one place; the larger of two neighbours.
__device__ __forceinline__ unsigned larger(unsigned two) {
  const unsigned a = two & 65535u, b = two >> 16;
  return max(order(a & 32767u ? a : 0u), order(b & 32767u ? b : 0u));
}
__device__ __forceinline__ int sum(int v) {
#pragma unroll
  for (int i = 16; i; i /= 2) v += __shfl_xor_sync(Full, v, i);
  return v;
}
__device__ __forceinline__ int before(int v) {  // the lanes below this one
  int all = v;
#pragma unroll
  for (int i = 1; i < 32; i *= 2) {
    const int t = __shfl_up_sync(Full, all, i);
    if (int(threadIdx.x & 31) >= i) all += t;
  }
  return all - v;
}

__device__ __forceinline__ unsigned add(unsigned a, unsigned b, unsigned c, unsigned d) {
  const float2 x = __half22float2(pairbits(a)), y = __half22float2(pairbits(b)), z = __half22float2(pairbits(c)), v = __half22float2(pairbits(d));
  const half2 r = __floats2half2_rn(((x.x + y.x) + z.x) + v.x, ((x.y + y.y) + z.y) + v.y);
  return __half_as_ushort(r.x) | (unsigned(__half_as_ushort(r.y)) << 16);
}
__device__ __forceinline__ bool missing(uint2 v, unsigned low, unsigned high) {
  const unsigned x = ~v.x, y = ~v.y;  // a half that is not there is 0 here
  return ((low & 1) && !(x & 65535)) || ((low & 2) && !(x >> 16)) || ((high & 1) && !(y & 65535)) || ((high & 2) && !(y >> 16));
}

// A block has one row and 1,024 of this card's places at a time, a thread four.
struct Tables { uint16_t* row[Cards]; };
struct Shared { Args a; Tables tables; };
template<bool Local,bool Share=false>
__device__ __forceinline__ void own(const Args& a, uint16_t* scores, Tables tables={}) {
  const int row = blockIdx.x % Rows, t = threadIdx.x, end = a.end(), n = a.n(row), rank = a.parts.rank;
  if (end <= Top) return;
  __shared__ int size[Bins];
#pragma unroll
  for (int i = t; i < Bins; i += OwnThreads) size[i] = 0;
  __syncthreads();
  const bool counted = owned(n, rank) > Room;
  constexpr int Four = 4, Tile = OwnThreads * Four;
  uint16_t* const mine = a.parts.box[rank] + row * a.parts.pitch;
  for (int i = blockIdx.x / Rows * Tile + t * Four; ; i += OwnBlocks / Rows * Tile) {
    const int group = i / Stripe * Top, k = i % Stripe, first = group + rank * Stripe + k;
    const int live = end - first;
    if (group >= end) break;
    if (live <= 0) continue;
    const unsigned low = live > 1 ? 3 : 1, high = live > 3 ? 3 : live > 2 ? 1 : 0;
    uint2 v[Cards];
    if constexpr(Local) {
#pragma unroll
      for(int c=0;c<Cards;c++) v[c]=*reinterpret_cast<const uint2*>(mine+group+c*Stripe+k);
    } else {
    bool wait;
    const auto start = clock64();
    do {
#pragma unroll
      for (int c = 0; c < Cards; ++c) v[c] = look(mine + group + c * Stripe + k);
      wait = false;
#pragma unroll
      for (int c = 0; c < Cards; ++c) wait |= missing(v[c], low, high);
      if (wait && expired(start)) {
        atomicCAS(a.status, 0u, 19u);
#pragma unroll
        for (int c = 0; c < Cards; ++c) v[c] = make_uint2(0, 0);
        break;
      }
    } while (wait);
#pragma unroll
    for (int c = 0; c < Cards; ++c) post(mine + group + c * Stripe + k, Full, Full);
    }
    const unsigned two[2] = {add(v[0].x, v[1].x, v[2].x, v[3].x), add(v[0].y, v[1].y, v[2].y, v[3].y)};
    if constexpr(Local)
      if(scores) *reinterpret_cast<uint2*>(scores + row*a.parts.pitch + first)=make_uint2(two[0],two[1]);
    // The block search on every card wants the largest of each eight neighbours and nothing else: one number for a thread's four, and a warp's in one packet.
    // MEASURED on four linked V100s, 2026-12-29, at 128,000 places: every score to every card, eight bytes a packet, took 325 us a round.
    if constexpr(Share) {
      const uint16_t most = max(larger(two[0]), larger(two[1]));
#pragma unroll
      for(int c=0;c<Cards;c++) tables.row[c][row*(a.parts.pitch/Four)+first/Four]=most;
    }
    *reinterpret_cast<uint2*>(a.sum + row * (a.parts.pitch / Cards) + i) = make_uint2(two[0], two[1]);
    if (counted)
#pragma unroll
      for (int j = 0; j < Four; ++j)
        if (first + j < n) atomicAdd(size + (order(two[j / 2] >> (16 * (j & 1)) & 65535) >> Shift), 1);
  }
  __syncthreads();
  if (!counted) return;
#pragma unroll
  for (int i = t; i < Bins; i += OwnThreads)
    if (const int c = size[i]) atomicAdd(a.work->size[row] + i, c);
}

// From the largest bin down: the first that brings the count to `want`, and the count with it. `warps` and `found` are
// shared; the caller has a barrier before (the bins) and gets one after (found).
template <int Threads, int Count>
__device__ __forceinline__ void find(const int* bins, int want, int* warps, int2* found) {
  constexpr int Each = Count / Threads;
  const int t = threadIdx.x, top = Count - 1 - t * Each;
  int x[Each], all = 0;
#pragma unroll
  for (int j = 0; j < Each; ++j) all += x[j] = bins[top - j];
  int above = before(all);
  if (!t) *found = make_int2(-1, 0);
  if ((t & 31) == 31) warps[t / 32] = above + all;
  __syncthreads();
#pragma unroll
  for (int w = 0; w < Threads / 32; ++w)
    if (w < t / 32) above += warps[w];
#pragma unroll
  for (int j = 0; j < Each; ++j) {
    if (above < want && above + x[j] >= want) *found = make_int2(top - j, above + x[j]);
    above += x[j];
  }
  __syncthreads();
}

struct SendShared {
  int warps[SendThreads / 32], low[1 << Shift];
  int2 found;
};
__device__ __forceinline__ void tell(const Args& a, int row, int slot, int n, unsigned u) {
#pragma unroll
  for (int c = 0; c < Cards; ++c) if(a.mail[c]) post(a.mail[c]->place[a.parts.rank][row] + slot, n + 1, u | 65536u);
}
// The threads of a warp whose bits are set in mask[j] send their place + j; one claim of room for all of them.
template <int Each>
__device__ __forceinline__ void append_to(const Args& a, int row, int* sent_ptr, const unsigned (&mask)[Each], int place, const unsigned (&u)[Each]) {
  const int lane = threadIdx.x & 31;
  int all = 0;
#pragma unroll
  for (int j = 0; j < Each; ++j) all += __popc(mask[j]);
  if (!all) return;
  int slot = lane ? 0 : atomicAdd(sent_ptr, all);
  slot = __shfl_sync(Full, slot, 0);
#pragma unroll
  for (int j = 0; j < Each; ++j) {
    if (mask[j] >> lane & 1) tell(a, row, slot + __popc(mask[j] & ((1u << lane) - 1)), place + j, u[j]);
    slot += __popc(mask[j]);
  }
}
template <int Each>
__device__ __forceinline__ void append(const Args& a, int row, const unsigned (&mask)[Each], int place, const unsigned (&u)[Each]) {
  append_to(a, row, a.work->sent + row, mask, place, u);
}

// Where one size holds more places than a card can send: what is above it goes as always, and block 0 of the row sends
// the best of the places of this size, the lower place first among equal ones, until there are 512.
__device__ __noinline__ void crowded_from(const Args& a, int row, int own, int bin, int want, const uint16_t* sums, int* sent_ptr, SendShared& s) {
  const int t = threadIdx.x, warp = t / 32, lane = t & 31;
  if (t < 1 << Shift) s.low[t] = 0;
  __syncthreads();
  for (int i = t; i < own; i += SendThreads) {
    const unsigned u = order(sums[i]);
    if (int(u >> Shift) == bin) atomicAdd(s.low + (u & ((1 << Shift) - 1)), 1);
  }
  __syncthreads();
  int value = 0, ties = 0;
  for (int j = (1 << Shift) - 1, above = 0; j >= 0; above += s.low[j--])
    if (above < want && above + s.low[j] >= want) value = bin << Shift | j, ties = want - above;
  __syncthreads();
  for (int first = 0, seen = 0; first < own; first += SendThreads) {
    const int i = first + t;
    const unsigned u[1] = {i < own ? order(sums[i]) : 0u};
    const bool in = i < own && int(u[0] >> Shift) == bin;
    const unsigned more = __ballot_sync(Full, in && int(u[0]) > value), same = __ballot_sync(Full, in && int(u[0]) == value);
    if (!lane) s.warps[warp] = __popc(same);
    __syncthreads();
    int rank = seen;
#pragma unroll
    for (int w = 0; w < SendThreads / 32; ++w) {
      if (w < warp) rank += s.warps[w];
      seen += s.warps[w];
    }
    __syncthreads();
    rank += __popc(same & ((1u << lane) - 1));
    const bool goes = more >> lane & 1 || (same >> lane & 1 && rank < ties);
    const unsigned mask[1] = {__ballot_sync(Full, goes)};
    append_to(a, row, sent_ptr, mask, i / Stripe * Top + a.parts.rank * Stripe + i % Stripe, u);
  }
}
__device__ __forceinline__ void crowded(const Args& a, int row, int own, int bin, int want, SendShared& s) {
  crowded_from(a, row, own, bin, want, a.sum + row * (a.parts.pitch / Cards), a.work->sent + row, s);
}

__device__ __forceinline__ void send(const Args& a, SendShared& s) {
  constexpr int Four = 4, Tile = SendThreads * Four;
  const int row = blockIdx.x % Rows, t = threadIdx.x, n = a.n(row), own = owned(n, a.parts.rank);
  if (n <= Top) return;
  const uint16_t* sums = a.sum + row * (a.parts.pitch / Cards);
  int i = blockIdx.x / Rows * Tile + t * Four;
  uint2 v = i < own ? *reinterpret_cast<const uint2*>(sums + i) : make_uint2(0, 0);  // on its way while the size is looked for
  int bin = 0, total = own;
  if (own > Room) {
    find<SendThreads, Bins>(a.work->size[row], Top, s.warps, &s.found);
    bin = s.found.x, total = s.found.y;
  }
  const bool crowd = total > Room;
  if (!t && blockIdx.x < Rows) {
    // The tables of `latent_share`, the launch before this one, do not say themselves that they have come: whoever has seen the four counts
    // reads them. So the counts follow a fence, of the thread that posts them. MEASURED on V100s, 2026-12-29: a fence by every thread of
    // `latent_share` took 270 us of its 282, by one thread of six blocks 0.5 to 2.5.
    if (a.told) asm volatile("fence.acq_rel.sys;" ::: "memory");
#pragma unroll
    for (int c = 0; c < Cards; ++c) if(a.mail[c]) *const_cast<volatile unsigned*>(&a.mail[c]->count[a.parts.rank][row]) = (crowd ? Top : total) + 1;
  }
  if (bin < 0) return;  // No 512th score. A posted count of one signals fault 18 to every reader.
  while (i - t * Four < own) {
    unsigned u[Four], mask[Four];
#pragma unroll
    for (int j = 0; j < Four; ++j) {
      u[j] = order((j < 2 ? v.x : v.y) >> (16 * (j & 1)) & 65535);
      mask[j] = __ballot_sync(Full, i + j < own && int(u[j] >> Shift) >= bin + crowd);
    }
    append(a, row, mask, i / Stripe * Top + a.parts.rank * Stripe + i % Stripe, u);
    i += SendBlocks / Rows * Tile;
    if (i < own) v = *reinterpret_cast<const uint2*>(sums + i);
  }
  if (crowd && blockIdx.x < Rows) {
    int above = 0;  // places in larger sizes than `bin`
#pragma unroll 1
    for (int i = bin + 1 + t; i < Bins; i += SendThreads) above += a.work->size[row][i];
    above = sum(above);
    if (!(t & 31)) s.warps[t / 32] = above;
    __syncthreads();
    above = sum((t & 31) < SendThreads / 32 ? s.warps[t & 31] : 0);
    __syncthreads();
    crowded(a, row, own, bin, Top - above, s);
  }
}

struct MergeShared {
  int count[Cards], warps[SendThreads / 32], bins[Bins], chosen[2][Top], used;
  int2 found;
};
// One row. A thread has up to eight of the places that came. Digit by digit, score first and then the lower place, find
// the 512th; the chosen ones are then sorted by place, one a thread.
__device__ __forceinline__ void merge(const Args& a, int row, MergeShared& s) {
  const int t = threadIdx.x, n = a.n(row);
  int* const out = a.out + row * Top;
  if (n <= Top) {
    out[t] = t < n ? t : -1;
    return;
  }
  Mail& mail = *a.mail[a.parts.rank];
  bool bad = false;
  if (!t) s.used = 0;
  if (t < Cards) {
    volatile unsigned* flag = &mail.count[t][row];
    unsigned c;
    const auto start = clock64();
    do {
      c = *flag;
      if (!c && expired(start)) break;
    } while (!c);
    *flag = 0;
    bad = !valid_count(c, n, t);
    s.count[t] = bad ? 0 : int(c) - 1;
  }
  if (__syncthreads_or(bad)) {
    if (!t) atomicCAS(a.status, 0u, 18u);
    out[t] = -1;
    return;
  }
  constexpr int Each = Cards * Room / SendThreads;
  uint2* at[Each];
  uint2 e[Each]{};
  unsigned open = 0, taken = 0;
#pragma unroll
  for (int j = 0; j < Each; ++j) {
    int i = j * SendThreads + t;
    at[j] = nullptr;
#pragma unroll
    for (int c = 0; c < Cards; ++c) {
      if (i >= 0 && i < s.count[c]) at[j] = mail.place[c][row] + i;
      i -= s.count[c];
    }
    if (at[j]) e[j] = look(at[j]), open |= 1u << j;
  }
#pragma unroll
  for (int j = 0; j < Each; ++j)
    if (at[j]) {
      const auto start = clock64();
      while (!e[j].x || !e[j].y) {
        if (expired(start)) { bad = true; break; }
        e[j] = look(at[j]);
      }
      bad |= e[j].x > unsigned(n) || (e[j].y >> 16) != 1;
      post(at[j], 0, 0);
    }
  if (__syncthreads_or(bad)) {
    if (!t) atomicCAS(a.status, 0u, 18u);
    out[t] = -1;
    return;
  }
  int want = Top;
#pragma unroll 1
  for (int digit = 0; digit < 4; ++digit) {
    // The score's upper 11 bits, its lower 5, the place's upper 11, its lower 9.
    int d[Each];
#pragma unroll
    for (int j = 0; j < Each; ++j) {
      const int u = int(e[j].y & 65535u), low = Last - int(e[j].x - 1);
      d[j] = digit == 0 ? u >> Shift : digit == 1 ? u & ((1 << Shift) - 1) : digit == 2 ? low >> 9 : low & 511;
    }
#pragma unroll
    for (int i = t; i < Bins; i += SendThreads) s.bins[i] = 0;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < Each; ++j)
      if (open >> j & 1) atomicAdd(s.bins + d[j], 1);
    __syncthreads();
    find<SendThreads, Bins>(s.bins, want, s.warps, &s.found);
    const int bin = s.found.x, with = s.found.y;
    if (bin < 0) {
      if (!t) atomicCAS(a.status, 0u, 18u);
      out[t] = -1;
      return;
    }
    const int here = s.bins[bin];
#pragma unroll
    for (int j = 0; j < Each; ++j)
      if (open >> j & 1) {
        if (d[j] > bin || (d[j] == bin && with == want)) taken |= 1u << j;
        if (d[j] != bin) open &= ~(1u << j);
      }
    if (with == want) break;
    want -= with - here;
    __syncthreads();
  }
  __syncthreads();
  const int mine = __popc(taken), lower = before(mine);
  int slot = 0;
  if ((t & 31) == 31) slot = atomicAdd(&s.used, lower + mine);
  slot = __shfl_sync(Full, slot, 31) + lower;
#pragma unroll
  for (int j = 0; j < Each; ++j)
    if (taken >> j & 1) s.chosen[0][slot++] = int(e[j].x) - 1;
  __syncthreads();
  int v = s.chosen[0][t], turn = 1;
#pragma unroll 1
  for (int k = 1; k < Top; k *= 2)
#pragma unroll 1
    for (int j = k; j; j /= 2) {
      int other;
      if (j < 32) {
        other = __shfl_sync(Full, v, (t ^ j) & 31);
      } else {
        s.chosen[turn][t] = v;
        __syncthreads();
        other = s.chosen[turn][t ^ j];
        turn ^= 1;
      }
      v = !(t & j) == !(t & (2 * k)) ? min(v, other) : max(v, other);
    }
  out[t] = v;
}

__global__ void __launch_bounds__(OwnThreads) index_own(const __grid_constant__ Args a) {
  own<false>(a,nullptr);
}
__global__ void __launch_bounds__(OwnThreads) index_share(const __grid_constant__ Shared s) {
  own<false,true>(s.a,nullptr,s.tables);
}
struct Four { Args a[Cards]; uint16_t* scores; };
__global__ void __launch_bounds__(OwnThreads) local_own(const __grid_constant__ Four f) {
  own<true>(f.a[blockIdx.y],f.scores);
}
__global__ void __launch_bounds__(SendThreads) local_send(const __grid_constant__ Four f) {
  __shared__ __align__(16) char data[sizeof(SendShared)];
  send(f.a[blockIdx.y], *reinterpret_cast<SendShared*>(data));
}
__global__ void __launch_bounds__(SendThreads) index_send(const __grid_constant__ Args a) {
  __shared__ __align__(16) char data[sizeof(SendShared)];
  send(a, *reinterpret_cast<SendShared*>(data));
}
// Cooperative path: 78 blocks x 512 threads with one grid.sync().
template <bool Share>
__global__ void __launch_bounds__(SendThreads, 1) index_contend_grid(const __grid_constant__ Shared sh) {
  const Args& a = sh.a;
  const int row = blockIdx.x % Rows, t = threadIdx.x, end = a.end(), n = a.n(row), rank = a.parts.rank;
  __shared__ union {
    int size[Bins];
    SendShared ss;
  } room;
  if (end > Top) {
#pragma unroll
    for (int i = t; i < Bins; i += SendThreads) room.size[i] = 0;
    __syncthreads();
    const bool counted = owned(n, rank) > Room;
    constexpr int Four = 4, Tile = SendThreads * Four;
    uint16_t* const mine = a.parts.box[rank] + row * a.parts.pitch;
    for (int i = blockIdx.x / Rows * Tile + t * Four;; i += SendBlocks / Rows * Tile) {
      const int group = i / Stripe * Top, k = i % Stripe, first = group + rank * Stripe + k;
      const int live = end - first;
      if (group >= end) break;
      if (live <= 0) continue;
      const unsigned low = live > 1 ? 3 : 1, high = live > 3 ? 3 : live > 2 ? 1 : 0;
      uint2 v[Cards];
      bool wait;
      const auto start = clock64();
      do {
#pragma unroll
        for (int c = 0; c < Cards; ++c) v[c] = look(mine + group + c * Stripe + k);
        wait = false;
#pragma unroll
        for (int c = 0; c < Cards; ++c) wait |= missing(v[c], low, high);
        if (wait && expired(start)) {
          atomicCAS(a.status, 0u, 19u);
#pragma unroll
          for (int c = 0; c < Cards; ++c) v[c] = make_uint2(0, 0);
          break;
        }
      } while (wait);
#pragma unroll
      for (int c = 0; c < Cards; ++c) post(mine + group + c * Stripe + k, Full, Full);
      const unsigned two[2] = {add(v[0].x, v[1].x, v[2].x, v[3].x), add(v[0].y, v[1].y, v[2].y, v[3].y)};
      if constexpr (Share) {
        const uint16_t most = max(larger(two[0]), larger(two[1]));
#pragma unroll
        for (int c = 0; c < Cards; ++c) sh.tables.row[c][row * (a.parts.pitch / Four) + first / Four] = most;
      }
      *reinterpret_cast<uint2*>(a.sum + row * (a.parts.pitch / Cards) + i) = make_uint2(two[0], two[1]);
      if (counted)
#pragma unroll
        for (int j = 0; j < Four; ++j)
          if (first + j < n) atomicAdd(room.size + (order(two[j / 2] >> (16 * (j & 1)) & 65535) >> Shift), 1);
    }
    __syncthreads();
    if (counted)
#pragma unroll
      for (int i = t; i < Bins; i += SendThreads)
        if (const int c = room.size[i]) atomicAdd(a.work->size[row] + i, c);
  }
  cooperative_groups::this_grid().sync();
  send(a, room.ss);
}

__global__ void __launch_bounds__(SendThreads) index_merge(const __grid_constant__ Args a) {
  __shared__ __align__(16) char data[sizeof(MergeShared)];
  merge(a, blockIdx.x, *reinterpret_cast<MergeShared*>(data));
}
}  // namespace
static_assert(sizeof(Work) == 12294 * sizeof(int) && sizeof(Mail) == 196704);
static honeypot::Kernels ready(index_share, index_own, index_send, index_contend_grid<false>, index_contend_grid<true>, index_merge, local_own, local_send);

int32_t attention_latent_own(const attention_latent_own_t* d, void* queue) {
  if (unsigned(d->rank) >= 4 || d->groups < 1 || d->groups > 1048576 || d->ratio < 1 || d->ratio > 2)
    return honeypot::refuse(__func__, "invalid rank, group count or ratio");
  Args a{};
  a.status = static_cast<unsigned*>(d->status);
  a.pos = static_cast<const int64_t*>(d->positions);
  a.valid = static_cast<const bool*>(d->valid);
  a.places = d->groups;
  a.ratio = d->ratio;
  a.parts.rank = d->rank;
  a.parts.pitch = (d->groups + Top - 1) / Top * Top;
  a.work = static_cast<Work*>(d->counts);
  a.parts.box[d->rank] = static_cast<uint16_t*>(d->inbox);
  a.sum = static_cast<uint16_t*>(d->sums);
  return honeypot::launch(__func__, index_own, OwnBlocks, OwnThreads, a, queue);
}

int32_t attention_latent_send(const attention_latent_send_t* d, void* queue) {
  if (unsigned(d->rank) >= 4 || d->groups < 1 || d->groups > 1048576 || d->ratio < 1 || d->ratio > 2)
    return honeypot::refuse(__func__, "invalid rank, group count or ratio");
  Args a{};
  a.pos = static_cast<const int64_t*>(d->positions);
  a.valid = static_cast<const bool*>(d->valid);
  a.places = d->groups;
  a.ratio = d->ratio;
  a.told = d->told;
  a.parts.rank = d->rank;
  a.parts.pitch = (d->groups + Top - 1) / Top * Top;
  a.work = static_cast<Work*>(d->counts);
  a.mail[0] = static_cast<Mail*>(d->mail0);
  a.mail[1] = static_cast<Mail*>(d->mail1);
  a.mail[2] = static_cast<Mail*>(d->mail2);
  a.mail[3] = static_cast<Mail*>(d->mail3);
  a.sum = const_cast<uint16_t*>(static_cast<const uint16_t*>(d->sums));
  return honeypot::launch(__func__, index_send, SendBlocks, SendThreads, a, queue);
}

int32_t attention_latent_wide(const attention_latent_wide_t* d, void* queue) {
  if (d->groups <= 524800 || d->groups > 1048576 || d->ratio < 1 || d->ratio > 2)
    return honeypot::refuse(__func__, "wide merge requires 524801 to 1048576 groups and ratio one or two");
  Args a{};
  a.status = static_cast<unsigned*>(d->status);
  a.pos = static_cast<const int64_t*>(d->positions);
  a.valid = static_cast<const bool*>(d->valid);
  a.places = d->groups;
  a.ratio = d->ratio;
  a.mail[0] = static_cast<Mail*>(d->mail);
  a.out = static_cast<int*>(d->chosen);
  return honeypot::launch(__func__, index_merge, Rows, SendThreads, a, queue);
}

namespace {
template<class T> Four partitions(const T* d) {
  Four f{};
  for(int i=0;i<Cards;i++) {
    Args& a=f.a[i];
    a.pos=static_cast<const int64_t*>(d->positions);
    a.valid=static_cast<const bool*>(d->valid);
    a.places=d->groups; a.ratio=d->ratio;
    a.parts.rank=i;
    a.parts.pitch=(d->groups+Top-1)/Top*Top;
    a.work=static_cast<Work*>(d->counts)+i;
    a.sum=static_cast<uint16_t*>(const_cast<void*>(d->sums))+i*Rows*(a.parts.pitch/Cards);
  }
  return f;
}
}
int32_t attention_latent_sum(const attention_latent_sum_t* d,void* q) {
  Four f=partitions(d);
  f.scores=static_cast<uint16_t*>(d->scores);
  for(int i=0;i<Cards;i++) f.a[i].parts.box[i]=static_cast<uint16_t*>(const_cast<void*>(d->parts))+i*Rows*f.a[i].parts.pitch;
  return honeypot::launch(__func__,local_own,dim3(OwnBlocks,Cards),OwnThreads,f,q);
}
int32_t attention_latent_post(const attention_latent_post_t* d,void* q) {
  Four f=partitions(d);
  for(auto& a:f.a) a.mail[0]=static_cast<Mail*>(d->mail);
  return honeypot::launch(__func__,local_send,dim3(SendBlocks,Cards),SendThreads,f,q);
}

int32_t attention_latent_share(const attention_latent_share_t* d, void* queue) {
  if (unsigned(d->rank) >= 4 || d->groups < 1 || d->groups > 1048576 || d->ratio < 1 || d->ratio > 2)
    return honeypot::refuse(__func__, "invalid rank, group count or ratio");
  Args a{};
  a.status = static_cast<unsigned*>(d->status);
  a.pos = static_cast<const int64_t*>(d->positions);
  a.valid = static_cast<const bool*>(d->valid);
  a.places = d->groups;
  a.ratio = d->ratio;
  a.parts.rank = d->rank;
  a.parts.pitch = (d->groups + Top - 1) / Top * Top;
  a.work = static_cast<Work*>(d->counts);
  a.parts.box[d->rank] = static_cast<uint16_t*>(d->inbox);
  a.sum = static_cast<uint16_t*>(d->sums);
  const Shared s{a,{{static_cast<uint16_t*>(d->table0),static_cast<uint16_t*>(d->table1),
                    static_cast<uint16_t*>(d->table2),static_cast<uint16_t*>(d->table3)}}};
  return honeypot::launch(__func__,index_share,OwnBlocks,OwnThreads,s,queue);
}

int32_t attention_latent_contend(const attention_latent_contend_t* d, void* queue) {
  if (unsigned(d->rank) >= 4 || d->groups < 1 || d->groups > 1048576 || d->ratio < 1 || d->ratio > 2)
    return honeypot::refuse(__func__, "invalid rank, group count or ratio");
  const bool share = d->table0 || d->table1 || d->table2 || d->table3;
  if (share && !(d->table0 && d->table1 && d->table2 && d->table3))
    return honeypot::refuse(__func__, "table0..3 must be all present or all absent");
  Args a{};
  a.status = static_cast<unsigned*>(d->status);
  a.pos = static_cast<const int64_t*>(d->positions);
  a.valid = static_cast<const bool*>(d->valid);
  a.places = d->groups;
  a.ratio = d->ratio;
  a.told = share;
  a.parts.rank = d->rank;
  a.parts.pitch = (d->groups + Top - 1) / Top * Top;
  a.work = static_cast<Work*>(d->counts);
  a.parts.box[d->rank] = static_cast<uint16_t*>(d->inbox);
  a.sum = static_cast<uint16_t*>(d->sums);
  a.mail[0] = static_cast<Mail*>(d->mail0);
  a.mail[1] = static_cast<Mail*>(d->mail1);
  a.mail[2] = static_cast<Mail*>(d->mail2);
  a.mail[3] = static_cast<Mail*>(d->mail3);
  const Shared s{a, {{static_cast<uint16_t*>(d->table0), static_cast<uint16_t*>(d->table1),
                      static_cast<uint16_t*>(d->table2), static_cast<uint16_t*>(d->table3)}}};
  return honeypot::launch_together(__func__, share ? index_contend_grid<true> : index_contend_grid<false>, SendBlocks, SendThreads, s, queue);
}
