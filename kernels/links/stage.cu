// SPDX-License-Identifier: Apache-2.0
#include "exchange.cuh"
#include "rail_crc.cuh"

namespace honeypot::rails {
namespace {
using links::Box;
using links::Group;
using Byte = unsigned char;
using Stage = links_stage_t;

enum : unsigned { Empty, Ready, Broken };
enum Error : unsigned { Late = 256, Wrong, Damage, Piece, Rejected, Range };

struct Header {
  unsigned state, lo, hi, slot, first, rows, crc, kind, lane, piece, high;
};
static_assert(sizeof(Header) <= 64);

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
    // Keep one millisecond of the neighbours' patience for dispatch and exit.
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

struct Frame {
  Group g;
  Header* rail;
  const unsigned* meta;
  unsigned* checks;
  Byte *wide, *pre, *mirror, *blocks, *chosen;
  unsigned rows, cap, peer, kind, bytes, tiles;
  bool send, turn;

  __device__ Box* status() const { return g.here(); }

  // All local arrays are flat. A mirror begins at the absolute row
  // being appended, never at the start of the slot's history.
  __device__ __forceinline__ Byte* field(unsigned rank, unsigned i) const {
    if (wide) {
      const unsigned w = rows * 20480;
      if (i < w) return wide + rank * w + i;
      i -= w;
      if (i < rows * 4) return pre + rank * rows * 4 + i;
      i -= rows * 4;
    }
    if (i < rows * 89) return mirror + meta[1] * 356 + rank * rows * 89 + i;
    i -= rows * 89;
    if (i < rows * 2048) return blocks + rank * rows * 2048 + i;
    return chosen + rank * rows * 512 + (i - rows * 2048);
  }
};

__global__ void gate(Frame f) {
  Box* b = f.status();
  if (b->fault) return;
  const unsigned* m = f.meta;
  Header* h = f.rail;
  if (m[0] != 1 || m[6] > 255 || m[7] != f.rows || m[1] > f.cap - f.rows) {
    fail(b, f.peer, Range);
    return;
  }
  if (f.tiles <= 256) f.checks[f.tiles] = 0;
  if (!await(b, f.peer, &h->state, f.send ? Empty : Ready) || f.send) return;
  if (__ldcg(&h->lo) != m[2] || __ldcg(&h->hi) != m[3] || __ldcg(&h->slot) != m[6] ||
      __ldcg(&h->first) != m[1] || __ldcg(&h->rows) != f.rows || __ldcg(&h->kind) != f.kind ||
      __ldcg(&h->lane) != unsigned(f.g.rank) ||
      (f.turn && (__ldcg(&h->piece) != m[4] || __ldcg(&h->high) != m[5]))) {
    fail(b, f.peer, Wrong);
    release(&h->state, Broken);
  }
}

template<bool Send>
__device__ __forceinline__ unsigned tail(Frame f, Byte* rail, unsigned i) {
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

__device__ __forceinline__ void put(Frame f, unsigned rank, unsigned i, uint4 v) {
  if (f.wide && i < 20480 * f.rows) {
    *reinterpret_cast<uint4*>(f.field(rank, i)) = v;
    return;
  }
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const unsigned w = j < 8 ? (j < 4 ? v.x : v.y) : (j < 12 ? v.z : v.w);
    if (i + j < f.bytes) *f.field(rank, i + j) = w >> (8 * (j & 3));
  }
}

struct Strip {
  Frame frame;
  unsigned start;
};

template<bool Send>
__global__ void carry(Strip strip) {
  const Frame f = strip.frame;
  if (f.status()->fault) return;
  const unsigned off = 4096 * blockIdx.x + 16 * threadIdx.x, i = strip.start + off;
  auto* rail = reinterpret_cast<Byte*>(f.rail) + 64;
  auto* p = reinterpret_cast<uint4*>(rail + i);
  uint4 v;
  // A field may start mid-word, but the wire is always aligned. Keep
  // the byte work local except for the single last partial vector.
  if (!Send && i + 16 <= f.bytes) {
    v = __ldcg(p);
  } else if (Send && f.wide && i < 20480 * f.rows) {
    v = *reinterpret_cast<uint4*>(f.field(f.g.rank, i));
  } else {
    v = make_uint4(tail<Send>(f, rail, i), tail<Send>(f, rail, i + 4),
                   tail<Send>(f, rail, i + 8), tail<Send>(f, rail, i + 12));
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
    put(f, f.g.rank, i, v);
    for (int k = 0; k < 3; ++k)
      f.g.slot(f.g.peer(k), f.g.rank, f.status()->generation + 1)[off / 16] = v;
  }
  unsigned crc = word(i ? 0 : ~0u, v.x);
  crc = combine(word(word(word(crc, v.y), v.z), v.w), 4);
  if (!threadIdx.x) f.checks[i / 4096] = crc;
}

__global__ void gather(Strip strip) {
  const Frame f = strip.frame;
  if (f.status()->fault) return;
  const unsigned off = 4096 * blockIdx.x + 16 * threadIdx.x, i = strip.start + off;
  if (i >= f.bytes) return;
  const int source = f.g.peer(blockIdx.y);
  put(f, source, i, f.g.slot(f.g.rank, source, f.status()->generation)[off / 16]);
}

__global__ void megabytes(Frame f) {
  if (f.status()->fault) return;
  const unsigned i = blockIdx.x * 256 + threadIdx.x;
  const unsigned crc = combine(i < f.tiles ? f.checks[i] : 0, 12);
  if (!threadIdx.x) f.checks[f.tiles + blockIdx.x] = crc;
}

__device__ __forceinline__ void seal_body(const Frame& f) {
  Box* b = f.status();
  if (b->fault) return;
  const bool large = f.tiles > 256;
  const unsigned n = large ? (f.tiles + 255) / 256 : f.tiles;
  const unsigned* codes = f.checks + (large ? f.tiles : 0);
  const unsigned all = combine(threadIdx.x < n ? __ldcg(codes + threadIdx.x) : 0, large ? 20 : 12);
  if (threadIdx.x) return;
  const unsigned crc = finish(all, (large ? (1u << 28) : (1u << 20)) - f.bytes);
  Header* h = f.rail;
  if (f.send) {
    const unsigned* m = f.meta;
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

__global__ void seal(Frame f) { seal_body(f); }

__global__ void gather_seal(Strip strip) {
  __shared__ bool last;
  const Frame f = strip.frame;
  if (f.status()->fault) return;
  const unsigned off = 4096 * blockIdx.x + 16 * threadIdx.x, i = strip.start + off;
  if (i < f.bytes) {
    const int source = f.g.peer(blockIdx.y);
    put(f, source, i, f.g.slot(f.g.rank, source, f.status()->generation)[off / 16]);
  }
  __threadfence();
  __syncthreads();
  if (!threadIdx.x) last = atomicAdd(&f.checks[f.tiles], 1u) == 3 * f.tiles - 1;
  __syncthreads();
  if (!last) return;
  if (!threadIdx.x) f.checks[f.tiles] = 0;
  seal_body(f);
}

__global__ void reply(links_receipt_t d) {
  auto* b = static_cast<Box*>(d.status);
  auto* rail = static_cast<unsigned*>(d.rail);
  auto* report = static_cast<unsigned*>(d.report);
  const auto* m = static_cast<const unsigned*>(d.meta);
  if (b->fault || !await(b, d.peer, rail, d.send ? Empty : Ready)) return;
  unsigned crc = ~0u;
  for (int i = 0; i < 14; ++i) {
    const unsigned v = d.send ? report[i] : __ldcg(rail + 2 + i);
    if (i < 2 && v != m[i + 4]) {
      fail(b, d.peer, Piece);
      release(rail, Broken);
      return;
    }
    if (d.send) rail[2 + i] = v;
    else report[i] = v;
    crc = word(crc, v);
  }
  if (d.send) {
    // Nobody waits here until the answer is taken: the next one that goes into this place, two pieces later, looks first.
    rail[1] = ~crc;
    release(rail, Ready);
  } else if (__ldcg(rail + 1) != ~crc) {
    fail(b, d.peer, Damage);
    release(rail, Broken);
  } else {
    release(rail, Empty);
  }
}

const Kernels programs(gate, carry<true>, carry<false>, gather, gather_seal, megabytes, seal, reply);

} // namespace
} // namespace honeypot::rails

using namespace honeypot;
using namespace honeypot::rails;

int32_t links_stage(const links_stage_t* d, void* q) {
  if (d->rank < 0 || d->rank > 3 || d->peer < 0 || d->peer >= 12 || d->rank != d->peer % 4 ||
      d->send < 0 || d->send > 1 || d->turn < 0 || d->turn > 1 || d->rows < 1 ||
      d->rows > (d->turn ? 8 : 4092) || d->groups < d->rows || d->groups > 1048576 ||
      d->stride < 4096 || d->stride > (1 << 30) || d->stride % 4096)
    return refuse("links_stage", "invalid rail, direction, row count or stride");
  if (!d->rail || !d->checks || !d->meta || (!d->wide && !d->mirror) || bool(d->wide) != bool(d->pre) ||
      (d->wide && d->mirror) != bool(d->blocks) || (d->chosen && !d->blocks) ||
      (uintptr_t(d->wide) | uintptr_t(d->rail)) % 16)
    return refuse("links_stage", "missing, extra or unaligned field");
  const Group g{d->rank, 4, d->stride, static_cast<Box*>(d->box0), static_cast<Box*>(d->box1),
                static_cast<Box*>(d->box2), static_cast<Box*>(d->box3)};
  void* boxes[] = {d->box0, d->box1, d->box2, d->box3};
  for (int i = 0; i < 4; ++i) {
    if (!boxes[i] || uintptr_t(boxes[i]) % 16) return refuse("links_stage", "invalid box");
    for (int j = 0; j < i; ++j)
      if (boxes[i] == boxes[j]) return refuse("links_stage", "shared box");
  }
  const unsigned bytes = d->rows * ((d->wide ? 20484 : 0) + (d->mirror ? 89 : 0) +
                                    (d->blocks ? 2048 : 0) + (d->chosen ? 512 : 0));
  const unsigned kind = bool(d->wide) | (bool(d->mirror) << 1) | (d->turn << 2) | (bool(d->chosen) << 3);
  const Frame f{g, static_cast<Header*>(d->rail), static_cast<const unsigned*>(d->meta),
                static_cast<unsigned*>(d->checks), static_cast<Byte*>(d->wide), static_cast<Byte*>(d->pre),
                static_cast<Byte*>(d->mirror), static_cast<Byte*>(d->blocks), static_cast<Byte*>(d->chosen),
                unsigned(d->rows), unsigned(d->groups), unsigned(d->peer), kind, bytes,
                (bytes + 4095) / 4096, bool(d->send), bool(d->turn)};
  if (int e = launch("links_gate", gate, 1, 1, f, q)) return e;
  const unsigned step = f.send ? bytes : unsigned(d->stride);
  // The generation counts successive strips. Agree on all 18 bits of
  // (stride in pages - 1) even if only one strip is needed.
  const int pages = d->stride / 4096 - 1;
  const auto job = d->turn ? links::Job::Turn : links::Job::Stage;
  const int detail = int(kind & 3) << 2 | pages >> 16;
  // Send keeps carry and seal separate: the end of carry flushes peer/host stores once. Joining them needs __threadfence_system() per block,
  // which MEASURED on V100 (2027-01-01, 12 laps) lost 11.0 us (31 tiles) to 13.0 us (34 tiles) against a 1.3-1.4 us launch saving.
  const bool fuse_recv = !f.send && f.tiles <= 256 && bytes <= step;
  for (unsigned start = 0; start < bytes; start += step) {
    const unsigned count = (std::min(step, bytes - start) + 4095) / 4096;
    if (int e = launch("links_carry", f.send ? carry<true> : carry<false>, count, 256, Strip{f, start}, q)) return e;
    if (f.send) break;
    if (int e = links::publish(g, links::Shape{job, d->rows, pages & 0xffff, 0, detail}, q, d->meta)) return e;
    if (fuse_recv)
      return launch("links_gather_seal", gather_seal, dim3(count, 3), 256, Strip{f, start}, q);
    if (int e = launch("links_gather", gather, dim3(count, 3), 256, Strip{f, start}, q)) return e;
  }
  if (f.tiles > 256)
    if (int e = launch("links_crc", megabytes, (f.tiles + 255) / 256, 256, f, q)) return e;
  return launch("links_seal", seal, 1, 256, f, q);
}

int32_t links_receipt(const links_receipt_t* d, void* q) {
  if (d->peer < 0 || d->peer >= 12 || d->send < 0 || d->send > 1 || !d->rail || !d->report || !d->status || !d->meta)
    return refuse("links_receipt", "invalid partner, direction, mailbox or report");
  return launch("links_receipt", reply, 1, 1, *d, q);
}
