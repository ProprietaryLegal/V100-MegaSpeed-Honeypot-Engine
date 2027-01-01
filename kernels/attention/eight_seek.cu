// SPDX-License-Identifier: Apache-2.0
// Multi-chat striped index scorer (up to 4 chats, 8 rows) with proportional block allocation by visible places
// (from latent_seek.cu). A 2,000-word chat beside a 500,000-word chat gets ~0.4% of blocks while the long chat
// gets ~99.6%, keeping all 80 SMs balanced and bounding the per-warp exception bitmap to <= 160 steps.
#include "../common/door.hpp"
#include "../include/attention_doors.h"
#include "eight_mail.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {
using namespace honeypot::search8;
constexpr int Heads = 8, Dim = 128, Words = Dim / 8, Keys = 32;
constexpr int Counts = sizeof(Work8) / sizeof(int);
constexpr int Limit = 11, ScaleLow = 114, ScaleHigh = 140, NotTaken = 100;
constexpr unsigned Full = 0xffffffffu, Empty = 0xffffu;
constexpr int MixedStride = 89;  // 356 bytes / 4

struct GroupDesc {
  int chat;
  int row0;
  int each;  // 1 or 2 rows in this group (same chat)
};

struct Args {
  uint16_t* box[Cards];           // [8, pitch]
  const half* q;                  // [8, 8, 128]
  const unsigned* w;              // [8, 4] uint32 (each holds 2 half weights)
  const unsigned* keys[MaxChats]; // [capacity, 89] + 72 (the 68-byte index key inside each 356-byte record)
  const int64_t* pos;             // [8]
  const bool* valid;              // [8]
  unsigned long long* count;      // [4]
  int* work;                      // [16392]
  const int* blocks;              // [8, 2048] or nullptr
  unsigned* status;
  int capacity;
  int rank, pitch, places, second;
  int rows, chats, groups_n;
  int chat_first[MaxChats];
  int chat_rows[MaxChats];
  GroupDesc grp[Rows];
};

template <bool Narrow>
__device__ __forceinline__ const unsigned* key_at(const Args& a, const unsigned* chat_keys, int row, int place) {
  if constexpr (Narrow) {
    if (!a.valid[row] || place > int(a.pos[row])) return chat_keys;
    const unsigned block = a.blocks[row * 2048 + place / 8];
    if (block >= unsigned((a.capacity + 7) / 8) || block * 8 + place % 8 >= unsigned(a.capacity)) {
      atomicCAS(a.status, 0u, 13u);
      return chat_keys;
    }
    place = int(block * 8 + place % 8);
  }
  return chat_keys + size_t(place) * MixedStride;
}

__device__ __forceinline__ half2 halves(unsigned v) { return __halves2half2(__ushort_as_half(v & 65535), __ushort_as_half(v >> 16)); }
__device__ __forceinline__ unsigned bits(half a, half b) { return __half_as_ushort(a) | unsigned(__half_as_ushort(b)) << 16; }
__device__ __forceinline__ unsigned times(unsigned a, unsigned b) {
  unsigned r;
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ void mma(float (&c)[8], unsigned ax, unsigned ay, unsigned bx, unsigned by) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
      : "r"(ax), "r"(ay), "r"(bx), "r"(by));
}

struct Table {
  unsigned low, high;
  __device__ __forceinline__ explicit Table(unsigned scale)
      : low(scale * 0x04040400u + (0x3e3c3800u - 127u * 0x04040400u)),
        high(scale * 0x04040404u + (0x46444240u - 127u * 0x04040404u)) {}
};
__device__ __forceinline__ uint4 unfold(unsigned code, Table t) {
  const unsigned up = code << 4;
  unsigned size;
  asm("and.b32 %0, %1, 0x77777777;" : "=r"(size) : "r"(code));
  const unsigned u = __byte_perm(t.low, t.high, size) | (__byte_perm(up, code, 0x5140) & 0x80808080u);
  const unsigned v = __byte_perm(t.low, t.high, size >> 16) | (__byte_perm(up, code, 0x7362) & 0x80808080u);
  return make_uint4(__byte_perm(0, u, 0x5040), __byte_perm(0, u, 0x7060), __byte_perm(0, v, 0x5040), __byte_perm(0, v, 0x7060));
}

__device__ __forceinline__ int spans(const uint4* q) {
  unsigned ones = 0, rest = 0;
#pragma unroll 1
  for (int j = 0; j < 4; ++j) {
    const uint4 x = __ldg(q + j);
    const unsigned v[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const unsigned a = (v[i] >> 9 & 1) | 2, b = (v[i] >> 25 & 1) | 2;
      ones |= __funnelshift_l(a, a, v[i] >> 10) | __funnelshift_l(b, b, v[i] >> 26);
      rest |= v[i];
    }
  }
#pragma unroll
  for (int d = 4; d < 16; d *= 2) ones |= __shfl_xor_sync(Full, ones, d), rest |= __shfl_xor_sync(Full, rest, d);
  const bool fine = !(ones & 5) && !(rest & 0x01ff01ffu);
  ones &= ~2u;
  int most = !fine ? NotTaken : ones ? 32 - __clz(ones) - __ffs(ones) : 0;
#pragma unroll
  for (int d = 1; d < 32; d = d == 2 ? 16 : 2 * d) most = max(most, int(__shfl_xor_sync(Full, most, d)));
  return most;
}

__device__ __forceinline__ int span(unsigned scales) {
  int low = 255, high = 0;
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    const int e = int(scales >> (8 * g) & 255);
    low = min(low, e), high = max(high, e);
  }
  return low >= ScaleLow && high <= ScaleHigh ? high - low : NotTaken;
}

template <bool Narrow>
__device__ __forceinline__ half chained(
    const Args& a, const unsigned* chat_keys, int row, int place, int slot, int quad, unsigned scales, bool usual, unsigned& ahead) {
  const uint4* q = reinterpret_cast<const uint4*>(a.q + (row * Heads + slot) * Dim);
  const unsigned* key = key_at<Narrow>(a, chat_keys, row, place);
  ahead &= __ldg(key + 4 * quad) & __ldg(&q[2 * quad].x) & __ldg(&q[2 * quad + 8].x);
  float sum = 0.f;
#pragma unroll 1
  for (int j = 0; j < Words; ++j) {
    const uint4 x = __ldg(q + j);
    const unsigned v[4] = {x.x, x.y, x.z, x.w}, code = __ldg(key + j), power = scales >> (j / 4 * 8) & 255;
    uint4 k;
    if (usual) {
      k = unfold(code, Table(power));
    } else {
      const float scale = __uint_as_float(power << 23);
      unsigned pair[4];
#pragma unroll 1
      for (int i = 0; i < 4; ++i) {
        unsigned two = 0;
#pragma unroll
        for (int o = 0; o < 2; ++o) {
          const unsigned n = code >> (8 * i + 4 * o), size = __byte_perm(0x3e3c3800u, 0x46444240u, n & 7) & 255;
          two |= unsigned(__half_as_ushort(__float2half_rn(__half2float(__ushort_as_half((size | (n & 8) << 4) << 8)) * scale))) << (16 * o);
        }
        (i == 0 ? pair[0] : i == 1 ? pair[1] : i == 2 ? pair[2] : pair[3]) = two;
      }
      k = make_uint4(pair[0], pair[1], pair[2], pair[3]);
    }
    const unsigned u[4] = {k.x, k.y, k.z, k.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __half22float2(halves(v[i])), g = __half22float2(halves(u[i]));
      sum = fmaf(f.x, g.x, sum), sum = fmaf(f.y, g.y, sum);
    }
  }
  const float s = fmaxf(__half2float(__float2half_rn(sum)), 0.f);
  const float w = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(a.w) + row * Heads + slot)));
  const float term = __half2float(__float2half_rn(s * w));
  float total = 0.f;
#pragma unroll
  for (int h = 0; h < Heads; ++h) total += __shfl_sync(Full, term, (h & 3) | (h & 4) << 2);
  return __float2half_rn(total);
}

__device__ __forceinline__ unsigned touch(const unsigned* key) { return __ldg(key) & __ldg(key + 8) & __ldg(key + 16); }
__device__ __forceinline__ uint16_t sent(half h) {
  const unsigned u = __half_as_ushort(h);
  return uint16_t(u == Empty ? 0x7fffu : u);
}

template <bool Narrow>
__global__ void __launch_bounds__(Keys, 8) eight_seek_kernel(const __grid_constant__ Args a) {
  constexpr int Each = Narrow ? 1 : 2;
  const int lane = threadIdx.x;
  // Clear histogram & sent counters for all 8 rows unconditionally.
  if (const int idx = blockIdx.x * Keys + lane; idx < Counts) a.work[idx] = 0;

  // Per-chat visible places and proportional block allocation in shared memory (112 B; zero local stack).
  __shared__ int chat_end[MaxChats], weight[Rows], min_b[Rows], alloc[Rows];
  __shared__ uint64_t active_w;
  if (!lane) {
    for (int c = 0; c < MaxChats; ++c) {
      int e = 0;
      if (c < a.chats) {
        const int f = a.chat_first[c], n = a.chat_rows[c];
        for (int r = f; r < f + n; ++r)
          if (a.valid[r]) e = max(e, min(int(a.pos[r] + 1) >> a.second, a.places));
      }
      chat_end[c] = e;
    }
    for (int g = 0; g < Rows; ++g) {
      if (g < a.groups_n) {
        const int e = chat_end[a.grp[g].chat];
        const int tiles = e > Top ? (e + Keys - 1) / Keys : 0;
        weight[g] = tiles;
        min_b[g] = tiles ? (tiles + 159) / 160 : 0;
      } else {
        weight[g] = 0;
        min_b[g] = 0;
      }
    }
    active_w = distribute_blocks<Rows>(a.groups_n, gridDim.x, weight, min_b, alloc);
  }
  __syncwarp();
  if (!active_w) return;

  int g_idx = 0, local = 0, sets = 0;
  if (!locate_block<Rows>(blockIdx.x, a.groups_n, alloc, g_idx, local, sets)) return;

  const GroupDesc gd = a.grp[g_idx];
  const int end = chat_end[gd.chat];
  const int begin = local * Keys, step = sets * Keys;
  if (begin >= end) return;

  const unsigned* const chat_keys = a.keys[gd.chat];
  const int row = gd.row0;
  const int live_each = gd.each;  // 1 or 2 (always 1 for Narrow)
  const int slot = (lane & 3) | (lane >> 2 & 4), quad = lane >> 2 & 3, mine = quad * 8 + slot;
  const bool upper = slot & 2;

  unsigned ahead = touch(key_at<Narrow>(a, chat_keys, row, min(begin + mine, end - 1)));
  uint4 q[Each][Words];
  unsigned w[Each][2];
#pragma unroll
  for (int r = 0; r < Each; ++r) {
    const int rr = r < live_each ? row + r : row;
#pragma unroll
    for (int j = 0; j < Words; ++j) q[r][j] = __ldg(reinterpret_cast<const uint4*>(a.q + (rr * Heads + slot) * Dim) + j);
#pragma unroll
    for (int p = 0; p < 2; ++p) w[r][p] = __ldg(a.w + (rr * Heads + (slot & 2)) / 2 + 2 * p);
  }
  int room[Each];
#pragma unroll
  for (int r = 0; r < Each; ++r) {
    const int rr = r < live_each ? row + r : row;
    room[r] = Limit - spans(reinterpret_cast<const uint4*>(a.q + (rr * Heads + slot) * Dim) + 4 * quad);
  }
  const int least = Each == 1 ? room[0] : (live_each == 2 ? min(room[0], room[1]) : room[0]);

  unsigned left[5] = {};
  int last = begin;
  const unsigned* key = key_at<Narrow>(a, chat_keys, row, min(begin + mine, end - 1));
  for (int first = begin, next;; first = next) {
    next = first + step, last = first;
    const unsigned* const then = key_at<Narrow>(a, chat_keys, row, min(next + mine, end - 1));
    ahead &= touch(then);
    const unsigned scales = __ldg(key + Words);
    float sum[Each][8];
#pragma unroll
    for (int e = 0; e < Each * 8; ++e) sum[e / 8][e % 8] = 0.f;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const Table table(scales >> (8 * g) & 255);
#pragma unroll
      for (int j = 4 * g; j < 4 * g + 4; ++j) {
        const uint4 x = unfold(__ldg(key + j), table);
#pragma unroll
        for (int r = 0; r < Each; ++r) mma(sum[r], x.x, x.y, q[r][j].x, q[r][j].y);
#pragma unroll
        for (int r = 0; r < Each; ++r) mma(sum[r], x.z, x.w, q[r][j].z, q[r][j].w);
      }
    }
    volatile uint16_t* const box =
        a.box[first / Stripe % Cards] + (first & ~(Top - 1)) + a.rank * Stripe + first % Stripe + mine + row * a.pitch;
    const int wide = span(scales);
#pragma unroll
    for (int r = 0; r < Each; ++r) {
      unsigned own[2], other[2];
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        unsigned two[2];
#pragma unroll
        for (int k = 0; k < 2; ++k)
          two[k] = times(bits(__float2half_rn(fmaxf(sum[r][4 * p + 2 * k], 0.f)),
                              __float2half_rn(fmaxf(sum[r][4 * p + 2 * k + 1], 0.f))),
                         w[r][p]);
        own[p] = upper ? two[1] : two[0];
        other[p] = __shfl_xor_sync(Full, upper ? two[0] : two[1], 2);
      }
      const float2 h01 = __half22float2(halves(upper ? other[0] : own[0]));
      const float2 h23 = __half22float2(halves(upper ? own[0] : other[0]));
      const float2 h45 = __half22float2(halves(upper ? other[1] : own[1]));
      const float2 h67 = __half22float2(halves(upper ? own[1] : other[1]));
      const half total = __float2half_rn(0.f + h01.x + h01.y + h23.x + h23.y + h45.x + h45.y + h67.x + h67.y);
      if (r < live_each && first + mine < end && wide <= room[r]) box[r * a.pitch] = sent(total);
    }
    left[4] = __funnelshift_l(left[3], left[4], 1);
    left[3] = __funnelshift_l(left[2], left[3], 1);
    left[2] = __funnelshift_l(left[1], left[2], 1);
    left[1] = __funnelshift_l(left[0], left[1], 1);
    left[0] = left[0] << 1 | (first + mine < end && wide > least);
    if (next >= end) break;
    key = then;
  }

  for (;;) {
    const int back = left[0] ? __ffs(left[0]) - 1
                   : left[1] ? __ffs(left[1]) + 31
                   : left[2] ? __ffs(left[2]) + 63
                   : left[3] ? __ffs(left[3]) + 95
                   : left[4] ? __ffs(left[4]) + 127
                             : -1;
    const unsigned who = __ballot_sync(Full, back >= 0);
    if (!who) break;
    const int from = __ffs(who) - 1;
    const int place = last - __shfl_sync(Full, back, from) * step + (from >> 2 & 3) * 8 + ((from & 3) | (from >> 2 & 4));
    const unsigned scales = __ldg(key_at<Narrow>(a, chat_keys, row, place) + Words);
    const int wide = span(scales);
#pragma unroll 1
    for (int r = 0; r < Each; ++r) {
      if (r >= live_each) continue;
      if (wide <= (r ? room[Each - 1] : room[0])) continue;
      const half exact = chained<Narrow>(a, chat_keys, row + r, place, slot, quad, scales, wide < NotTaken, ahead);
      if (lane) continue;
      static_cast<volatile uint16_t*>(a.box[place / Stripe % Cards])[(row + r) * a.pitch + (place & ~(Top - 1)) + a.rank * Stripe + place % Stripe] = sent(exact);
      atomicAdd(a.count, 1ull), atomicAdd(a.count + 1, (unsigned long long)Heads);
    }
    if (lane == from) {
      const unsigned clr = ~(1u << (back & 31));
      if (back < 32) left[0] &= clr;
      else if (back < 64) left[1] &= clr;
      else if (back < 96) left[2] &= clr;
      else if (back < 128) left[3] &= clr;
      else left[4] &= clr;
    }
  }
  if (ahead == Full) atomicAdd(a.count + 2, 0ull);
  if (!local && !lane) {
    atomicAdd(a.count + 2, 1ull);
    atomicAdd(a.count + 3, (unsigned long long)(live_each) * (unsigned long long)end);
  }
}
}  // namespace

static honeypot::Kernels ready(eight_seek_kernel<true>, eight_seek_kernel<false>);

int32_t attention_eight_seek_mixed(const attention_eight_seek_mixed_t* d, void* queue) {
  if (unsigned(d->rank) >= 4 || d->rows < 1 || d->rows > Rows || d->groups < 1 || d->groups > 1048576 || d->ratio < 1 || d->ratio > 2)
    return honeypot::refuse(__func__, "invalid rank, rows, group count or ratio");
  if (d->groups > d->capacity || (d->blocks && (d->groups > 16384 || d->ratio != 1)))
    return honeypot::refuse(__func__, "invalid shortlist");

  const void* const caches[MaxChats] = {d->cache0, d->cache1, d->cache2, d->cache3};
  Args a{};
  a.box[0] = static_cast<uint16_t*>(d->box0);
  a.box[1] = static_cast<uint16_t*>(d->box1);
  a.box[2] = static_cast<uint16_t*>(d->box2);
  a.box[3] = static_cast<uint16_t*>(d->box3);
  a.q = static_cast<const half*>(d->query);
  a.w = static_cast<const unsigned*>(d->weights);
  a.pos = static_cast<const int64_t*>(d->positions);
  a.valid = static_cast<const bool*>(d->valid);
  a.count = static_cast<unsigned long long*>(d->stats);
  a.work = static_cast<int*>(d->counts);
  a.blocks = static_cast<const int*>(d->blocks);
  a.status = static_cast<unsigned*>(d->status);
  a.capacity = d->capacity;
  a.rank = d->rank;
  a.pitch = (d->groups + Top - 1) / Top * Top;
  a.places = d->groups;
  a.second = d->ratio - 1;
  a.rows = d->rows;

  const bool narrow = d->blocks != nullptr;
  int sum = 0, chats = 0, groups_n = 0;
  bool ended = false;
  for (int c = 0; c < MaxChats; ++c) {
    const int n = d->counts_chat[c];
    if (n < 0 || n > 6) return honeypot::refuse(__func__, "chat row count must be 0..6");
    if (n == 0) {
      if (c == 0) return honeypot::refuse(__func__, "first chat must have at least one row");
      ended = true;
      continue;
    }
    if (ended) return honeypot::refuse(__func__, "nonzero chat count after zero");
    if (!caches[c]) return honeypot::refuse(__func__, "missing cache pointer for active chat");
    a.keys[c] = static_cast<const unsigned*>(caches[c]) + 72;
    a.chat_first[c] = sum;
    a.chat_rows[c] = n;
    if (narrow) {
      for (int r = 0; r < n; ++r) a.grp[groups_n++] = {c, sum + r, 1};
    } else {
      for (int r = 0; r < n; r += 2) a.grp[groups_n++] = {c, sum + r, min(2, n - r)};
    }
    sum += n;
    chats = c + 1;
  }
  if (sum != d->rows) return honeypot::refuse(__func__, "sum of chat counts must equal rows");
  a.chats = chats;
  a.groups_n = groups_n;

  // Guarantee enough blocks both to clear Counts (16392 ints = 513 warps) and keep <= 160 loop steps per warp.
  // For <= 524,288 groups and <= 6 groups, 6 * 103 = 618 <= 640 (one exact 8-blk/SM wave on V100's 80 SMs).
  const int min_per_group = (d->groups + 160 * Keys - 1) / (160 * Keys);
  const int grid = max(640, groups_n * min_per_group);
  return honeypot::launch(__func__, narrow ? eight_seek_kernel<true> : eight_seek_kernel<false>, grid, Keys, a, queue);
}
