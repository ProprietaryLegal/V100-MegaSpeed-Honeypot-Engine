// SPDX-License-Identifier: Apache-2.0
// Multi-chat stage transfer (up to 4 chats, 8 rows) and multi-chat receipt delivery.
#include "exchange.cuh"
#include "rail_crc.cuh"

namespace honeypot::rails_eight {
namespace {
using links::Box;
using links::Group;
using Byte = unsigned char;

enum : unsigned { Empty, Ready, Broken };
enum Error : unsigned { Late = 256, Wrong, Damage, Piece, Rejected, Range };

struct Header {
  unsigned state, lo, hi, slot, first, rows, crc, kind, lane, piece, high, metas_crc;
};
static_assert(sizeof(Header) <= 64);

__device__ __forceinline__ unsigned hash_one_meta(unsigned crc, const unsigned* m) {
#pragma unroll
  for (int i = 0; i < 8; ++i) crc = rails::word(crc, m[i]);
  return crc;
}

__device__ __forceinline__ unsigned hash_metas(const unsigned* m0, const unsigned* m1,
                                               const unsigned* m2, const unsigned* m3,
                                               unsigned chats) {
  unsigned crc = ~0u;
  crc = hash_one_meta(crc, m0);
  if (chats > 1) crc = hash_one_meta(crc, m1);
  if (chats > 2) crc = hash_one_meta(crc, m2);
  if (chats > 3) crc = hash_one_meta(crc, m3);
  return ~crc;
}

__device__ __forceinline__ unsigned long long now() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__device__ __forceinline__ void release(unsigned* at, unsigned value) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(at), "r"(value) : "memory");
}

__device__ void fail(Box* box, unsigned peer, Error reason) {
  box->reserved = peer;
  box->fault = reason;
}

__device__ bool await(Box* box, unsigned peer, unsigned* at, unsigned wanted) {
  const auto start = now();
  for (;;) {
    unsigned state;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(state) : "l"(at) : "memory");
    if (now() - start >= links::Patience - 1000000) {
      fail(box, peer, Late);
      return false;
    }
    if (state == wanted) return true;
    if (state > Ready) {
      fail(box, peer, Rejected);
      return false;
    }
  }
}

struct Frame8 {
  Group g;
  Header* rail;
  const unsigned *meta0, *meta1, *meta2, *meta3;
  unsigned* checks;
  Byte *wide, *pre, *blocks, *chosen;
  Byte *mir0, *mir1, *mir2, *mir3;
  unsigned e0, e1, e2, e3;
  unsigned rows, chats, cap, peer, kind, bytes, tiles;
  bool send;

  __device__ Box* status() const { return g.here(); }

  __device__ __forceinline__ Byte* field(unsigned rank, unsigned i) const {
    const unsigned w = rows * 20480;
    if (i < w) return wide + rank * w + i;
    i -= w;
    if (i < rows * 4) return pre + rank * rows * 4 + i;
    i -= rows * 4;
    if (mir0) {
      if (i < rows * 89) {
        const unsigned b = rank * rows * 89 + i;
        const unsigned r = b / 356;
        const unsigned col = b - r * 356;
        if (r < e0) return mir0 + (meta0[1] + r) * 356 + col;
        if (r < e1) return mir1 + (meta1[1] + (r - e0)) * 356 + col;
        if (r < e2) return mir2 + (meta2[1] + (r - e1)) * 356 + col;
        return mir3 + (meta3[1] + (r - e2)) * 356 + col;
      }
      i -= rows * 89;
    }
    if (blocks && i < rows * 2048) return blocks + rank * rows * 2048 + i;
    if (blocks) i -= rows * 2048;
    return chosen + rank * rows * 512 + i;
  }
};

__device__ __forceinline__ bool bad_meta(const unsigned* mc, unsigned r_c, unsigned cap) {
  return mc[0] != 1 || mc[6] > 255 || mc[7] != r_c || mc[1] > cap - r_c;
}

__global__ void gate8(Frame8 f) {
  Box* b = f.status();
  if (b->fault) return;
  if (bad_meta(f.meta0, f.e0, f.cap) ||
      (f.chats > 1 && bad_meta(f.meta1, f.e1 - f.e0, f.cap)) ||
      (f.chats > 2 && bad_meta(f.meta2, f.e2 - f.e1, f.cap)) ||
      (f.chats > 3 && bad_meta(f.meta3, f.e3 - f.e2, f.cap))) {
    fail(b, f.peer, Range);
    return;
  }
  Header* h = f.rail;
  if (f.tiles <= 256) f.checks[f.tiles] = 0;
  if (!await(b, f.peer, &h->state, f.send ? Empty : Ready) || f.send) return;
  const unsigned* m = f.meta0;
  const unsigned mcrc = hash_metas(f.meta0, f.meta1, f.meta2, f.meta3, f.chats);
  if (__ldcg(&h->lo) != m[2] || __ldcg(&h->hi) != m[3] || __ldcg(&h->slot) != m[6] ||
      __ldcg(&h->first) != m[1] || __ldcg(&h->rows) != f.rows || __ldcg(&h->kind) != f.kind ||
      __ldcg(&h->lane) != unsigned(f.g.rank) || __ldcg(&h->piece) != m[4] || __ldcg(&h->high) != m[5] ||
      __ldcg(&h->metas_crc) != mcrc) {
    fail(b, f.peer, Wrong);
    release(&h->state, Broken);
  }
}

template <bool Send>
__device__ __forceinline__ unsigned tail8(const Frame8& f, Byte* rail, unsigned i) {
  unsigned x = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    if (i + j < f.bytes) {
      const unsigned byte = Send ? *f.field(f.g.rank, i + j) : __ldcg(rail + i + j);
      x |= byte << (8 * j);
    }
  }
  return x;
}

__device__ __forceinline__ void put8(const Frame8& f, unsigned rank, unsigned i, uint4 v) {
  if (i < 20480 * f.rows) {
    *reinterpret_cast<uint4*>(f.field(rank, i)) = v;
    return;
  }
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const unsigned w = j < 8 ? (j < 4 ? v.x : v.y) : (j < 12 ? v.z : v.w);
    if (i + j < f.bytes) *f.field(rank, i + j) = w >> (8 * (j & 3));
  }
}

struct Strip8 {
  Frame8 frame;
  unsigned start;
};

template <bool Send>
__global__ void carry8(Strip8 strip) {
  const Frame8 f = strip.frame;
  if (f.status()->fault) return;
  const unsigned off = 4096 * blockIdx.x + 16 * threadIdx.x, i = strip.start + off;
  auto* rail = reinterpret_cast<Byte*>(f.rail) + 64;
  auto* p = reinterpret_cast<uint4*>(rail + i);
  uint4 v;
  if (!Send && i + 16 <= f.bytes) {
    v = __ldcg(p);
  } else if (Send && i < 20480 * f.rows) {
    v = *reinterpret_cast<uint4*>(f.field(f.g.rank, i));
  } else {
    v = make_uint4(tail8<Send>(f, rail, i), tail8<Send>(f, rail, i + 4),
                   tail8<Send>(f, rail, i + 8), tail8<Send>(f, rail, i + 12));
  }
  if (Send && i < f.bytes) {
    if (i + 16 <= f.bytes) *p = v;
    else {
#pragma unroll
      for (int j = 0; j < 15; ++j) {
        const unsigned w = j < 8 ? (j < 4 ? v.x : v.y) : (j < 12 ? v.z : v.w);
        if (i + j < f.bytes) rail[i + j] = w >> (8 * (j & 3));
      }
    }
  }
  if (!Send && i < f.bytes) {
    put8(f, f.g.rank, i, v);
    for (int k = 0; k < 3; ++k)
      f.g.slot(f.g.peer(k), f.g.rank, f.status()->generation + 1)[off / 16] = v;
  }
  unsigned crc = rails::word(i ? 0 : ~0u, v.x);
  crc = rails::combine(rails::word(rails::word(rails::word(crc, v.y), v.z), v.w), 4);
  if (!threadIdx.x) f.checks[i / 4096] = crc;
}

__global__ void gather8(Strip8 strip) {
  const Frame8 f = strip.frame;
  if (f.status()->fault) return;
  const unsigned off = 4096 * blockIdx.x + 16 * threadIdx.x, i = strip.start + off;
  if (i >= f.bytes) return;
  const int source = f.g.peer(blockIdx.y);
  put8(f, source, i, f.g.slot(f.g.rank, source, f.status()->generation)[off / 16]);
}

__device__ __forceinline__ void seal8_body(const Frame8& f) {
  Box* b = f.status();
  if (b->fault) return;
  // Max bytes <= 8 * 23133 = 185,064 -> tiles <= 46 <= 256.
  const unsigned all = rails::combine(threadIdx.x < f.tiles ? __ldcg(f.checks + threadIdx.x) : 0, 12);
  if (threadIdx.x) return;
  const unsigned crc = rails::finish(all, (1u << 20) - f.bytes);
  Header* h = f.rail;
  if (f.send) {
    const unsigned* m = f.meta0;
    h->lo = m[2];
    h->hi = m[3];
    h->slot = m[6];
    h->first = m[1];
    h->rows = f.rows;
    h->crc = crc;
    h->kind = f.kind;
    h->lane = f.g.rank;
    h->piece = m[4];
    h->high = m[5];
    h->metas_crc = hash_metas(f.meta0, f.meta1, f.meta2, f.meta3, f.chats);
    // Nobody waits here until the packet is taken: the next one that goes into this place looks first. The board that takes it may be in the middle of
    // a layer of somebody's prompt. While this one waited for that, it stood still, and the prompt with it: about 7 of 27 ms from one round to the next.
    release(&h->state, Ready);
  } else if (__ldcg(&h->crc) != crc) {
    fail(b, f.peer, Damage);
    release(&h->state, Broken);
  } else {
    release(&h->state, Empty);
  }
}

__global__ void seal8(Frame8 f) { seal8_body(f); }

__global__ void gather8_seal(Strip8 strip) {
  __shared__ bool last;
  const Frame8 f = strip.frame;
  if (f.status()->fault) return;
  const unsigned off = 4096 * blockIdx.x + 16 * threadIdx.x, i = strip.start + off;
  if (i < f.bytes) {
    const int source = f.g.peer(blockIdx.y);
    put8(f, source, i, f.g.slot(f.g.rank, source, f.status()->generation)[off / 16]);
  }
  __threadfence();
  __syncthreads();
  if (!threadIdx.x) last = atomicAdd(&f.checks[f.tiles], 1u) == 3 * f.tiles - 1;
  __syncthreads();
  if (!last) return;
  if (!threadIdx.x) f.checks[f.tiles] = 0;
  seal8_body(f);
}

__global__ void reply_multi(links_receipt_multi_t d) {
  auto* b = static_cast<Box*>(d.status);
  auto* rail = static_cast<unsigned*>(d.rail);
  auto* report = static_cast<unsigned*>(d.report);
  const auto* m0 = static_cast<const unsigned*>(d.meta0);
  const auto* m1 = static_cast<const unsigned*>(d.meta1);
  const auto* m2 = static_cast<const unsigned*>(d.meta2);
  const auto* m3 = static_cast<const unsigned*>(d.meta3);
  if (b->fault || !await(b, d.peer, rail, d.send ? Empty : Ready)) return;
  const unsigned mcrc = hash_metas(m0, m1, m2, m3, unsigned(d.chats));
  if (!d.send && (__ldcg(rail + 2) != unsigned(d.chats) || __ldcg(rail + 3) != mcrc)) {
    fail(b, d.peer, Wrong);
    release(rail, Broken);
    return;
  }
  const int words = d.chats * 14;
  unsigned crc = ~0u;
  for (int i = 0; i < words; ++i) {
    const unsigned v = d.send ? report[i] : __ldcg(rail + 4 + i);
    const int c = i / 14;
    const int in_chat = i - c * 14;
    const unsigned* mc = c == 0 ? m0 : c == 1 ? m1 : c == 2 ? m2 : m3;
    if (in_chat < 2 && v != mc[in_chat + 4]) {
      fail(b, d.peer, Piece);
      release(rail, Broken);
      return;
    }
    if (d.send) rail[4 + i] = v;
    else report[i] = v;
    crc = rails::word(crc, v);
  }
  if (d.send) {
    rail[1] = ~crc;
    rail[2] = unsigned(d.chats);
    rail[3] = mcrc;
    release(rail, Ready);
  } else if (__ldcg(rail + 1) != ~crc) {
    fail(b, d.peer, Damage);
    release(rail, Broken);
  } else {
    release(rail, Empty);
  }
}

const Kernels programs(gate8, carry8<true>, carry8<false>, gather8, gather8_seal, seal8, reply_multi);

}  // namespace
}  // namespace honeypot::rails_eight

using namespace honeypot;
using namespace honeypot::rails_eight;

int32_t links_stage_eight(const links_stage_eight_t* d, void* q) {
  if (d->rank < 0 || d->rank > 3 || d->peer < 0 || d->peer >= 12 || d->rank != d->peer % 4 ||
      d->send < 0 || d->send > 1 || d->rows < 1 || d->rows > 8 || d->chats < 1 || d->chats > 4 ||
      d->groups < 1 || d->groups > 1048576 || d->stride < 4096 || d->stride > (1 << 30) || d->stride % 4096)
    return refuse("links_stage_eight", "invalid rail, direction, row count, chat count or stride");
  const int rs[4] = {d->rows0, d->rows1, d->rows2, d->rows3};
  const void* ms[4] = {d->meta0, d->meta1, d->meta2, d->meta3};
  void* mir[4] = {d->mirror0, d->mirror1, d->mirror2, d->mirror3};
  int sum = 0, max_rows = 0;
  const bool has_mirror = d->mirror0 != nullptr;
  for (int c = 0; c < 4; ++c) {
    if (c < d->chats) {
      if (rs[c] < 1 || rs[c] > 6 || !ms[c] || bool(mir[c]) != has_mirror)
        return refuse("links_stage_eight", "invalid active chat rows, meta or mirror");
      sum += rs[c];
      if (rs[c] > max_rows) max_rows = rs[c];
    } else if (rs[c] != 0 || ms[c] || mir[c]) {
      return refuse("links_stage_eight", "extra inactive chat rows, meta or mirror");
    }
  }
  if (sum != d->rows || d->groups < max_rows)
    return refuse("links_stage_eight", "chat rows do not sum to total rows or exceed groups");
  if (!d->rail || !d->checks || !d->wide || !d->pre || bool(d->blocks) != has_mirror ||
      (d->chosen && !d->blocks) || (uintptr_t(d->wide) | uintptr_t(d->rail)) % 16)
    return refuse("links_stage_eight", "missing, extra or unaligned field");
  const Group g{d->rank, 4, d->stride, static_cast<Box*>(d->box0), static_cast<Box*>(d->box1),
                static_cast<Box*>(d->box2), static_cast<Box*>(d->box3)};
  void* boxes[] = {d->box0, d->box1, d->box2, d->box3};
  for (int i = 0; i < 4; ++i) {
    if (!boxes[i] || uintptr_t(boxes[i]) % 16) return refuse("links_stage_eight", "invalid box");
    for (int j = 0; j < i; ++j)
      if (boxes[i] == boxes[j]) return refuse("links_stage_eight", "shared box");
  }
  const unsigned bytes = unsigned(d->rows) * (20484u + (has_mirror ? 89u + 2048u : 0u) + (d->chosen ? 512u : 0u));
  const unsigned kind = 1u | (unsigned(has_mirror) << 1) | (1u << 2) | (unsigned(d->chosen != nullptr) << 3) |
                        (unsigned(d->chats - 1) << 4);
  Frame8 f{};
  f.g = g;
  f.rail = static_cast<Header*>(d->rail);
  f.meta0 = static_cast<const unsigned*>(d->meta0);
  f.meta1 = static_cast<const unsigned*>(d->meta1);
  f.meta2 = static_cast<const unsigned*>(d->meta2);
  f.meta3 = static_cast<const unsigned*>(d->meta3);
  f.mir0 = static_cast<Byte*>(d->mirror0);
  f.mir1 = static_cast<Byte*>(d->mirror1);
  f.mir2 = static_cast<Byte*>(d->mirror2);
  f.mir3 = static_cast<Byte*>(d->mirror3);
  f.e0 = unsigned(d->rows0);
  f.e1 = f.e0 + unsigned(d->rows1);
  f.e2 = f.e1 + unsigned(d->rows2);
  f.e3 = f.e2 + unsigned(d->rows3);
  f.checks = static_cast<unsigned*>(d->checks);
  f.wide = static_cast<Byte*>(d->wide);
  f.pre = static_cast<Byte*>(d->pre);
  f.blocks = static_cast<Byte*>(d->blocks);
  f.chosen = static_cast<Byte*>(d->chosen);
  f.rows = unsigned(d->rows);
  f.chats = unsigned(d->chats);
  f.cap = unsigned(d->groups);
  f.peer = unsigned(d->peer);
  f.kind = kind;
  f.bytes = bytes;
  f.tiles = (bytes + 4095) / 4096;
  f.send = bool(d->send);

  if (int e = launch("links_gate8", gate8, 1, 1, f, q)) return e;
  const unsigned step = f.send ? bytes : unsigned(d->stride);
  const int pages = d->stride / 4096 - 1;
  const int detail = int(kind & 3) << 2 | pages >> 16;
  // Send keeps carry8 and seal8 separate: the end of carry8 flushes peer/host stores once. Joining them needs __threadfence_system() per block,
  // which MEASURED on V100 (2027-01-01, 12 laps) lost 11.0 us (31 tiles) to 13.0 us (34 tiles) against a 1.3-1.4 us launch saving.
  const bool fuse_recv = !f.send && f.tiles <= 256 && bytes <= step;
  for (unsigned start = 0; start < bytes; start += step) {
    const unsigned count = (std::min(step, bytes - start) + 4095) / 4096;
    if (int e = launch("links_carry8", f.send ? carry8<true> : carry8<false>, count, 256, Strip8{f, start}, q))
      return e;
    if (f.send) break;
    if (int e = links::publish(g, links::Shape{links::Job::Turn, d->rows, pages & 0xffff, 0, detail}, q, d->meta0))
      return e;
    if (fuse_recv)
      return launch("links_gather8_seal", gather8_seal, dim3(count, 3), 256, Strip8{f, start}, q);
    if (int e = launch("links_gather8", gather8, dim3(count, 3), 256, Strip8{f, start}, q)) return e;
  }
  return launch("links_seal8", seal8, 1, 256, f, q);
}

int32_t links_receipt_multi(const links_receipt_multi_t* d, void* q) {
  if (d->peer < 0 || d->peer >= 12 || d->send < 0 || d->send > 1 || d->chats < 2 || d->chats > 4 ||
      !d->rail || !d->report || !d->status || !d->meta0 || !d->meta1 ||
      (d->chats > 2) != (d->meta2 != nullptr) || (d->chats > 3) != (d->meta3 != nullptr) ||
      uintptr_t(d->rail) % 16)
    return refuse("links_receipt_multi", "invalid partner, direction, chat count, metas, mailbox or report");
  return launch("links_receipt_multi", reply_multi, 1, 1, *d, q);
}
