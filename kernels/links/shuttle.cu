// SPDX-License-Identifier: Apache-2.0
#include "exchange.cuh"
#include "rail_crc.cuh"

namespace honeypot::rails::shuttle {
using D = links_shuttle_t;
struct Header {
  unsigned state, lo, hi, slot, start, tag, length, lane, crc, origin;
};
static_assert(sizeof(Header) <= 64);

__device__ void post(Header* h, unsigned state) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(&h->state), "r"(state) : "memory");
}

__device__ void reject(D d, unsigned reason) {
  auto* b = static_cast<links::Box*>(d.status);
  if (atomicCAS(&b->fault, 0u, reason) == 0) {
    // Chunk number modulo three selects the same bank at both endpoints.
    // 2^32 = 1 mod 3. Keep the first fault through later queued launches.
    const auto* m = static_cast<const unsigned*>(d.meta);
    const unsigned bank = (m[2] % 3 + m[3] % 3) % 3;
    b->reserved = 0x80000000u | (bank << 16) | (unsigned(d.tag) << 4) | unsigned(d.peer);
  }
}

// The copy queue orders access to the packet. Check its actual contents
// independently on the card, including the full 64-bit chunk number.
__global__ void check(D d) {
  auto* h = static_cast<Header*>(d.rail);
  auto* m = static_cast<const unsigned*>(d.meta);
  unsigned state;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(state) : "l"(&h->state) : "memory");
  if (state != unsigned(!d.send) || m[0] != 1 || m[7] != 4092 || m[1] > 1048576 - 4092 ||
      (!d.send && (__ldcg(&h->lo) != m[2] || __ldcg(&h->hi) != m[3] ||
       __ldcg(&h->slot) != m[6] || __ldcg(&h->start) != m[1] ||
       __ldcg(&h->tag) != unsigned(d.tag) || __ldcg(&h->lane) != unsigned(d.peer % 4) ||
       __ldcg(&h->origin) != unsigned(d.peer) || __ldcg(&h->length) != unsigned(d.length))))
    reject(d, 257);
}

template<bool Send>
__global__ void carry(D d) {
  auto* rail = static_cast<uint4*>(d.rail) + 4;
  const unsigned t = 256 * blockIdx.x + threadIdx.x;
  const unsigned size = d.length;
  const bool good = !static_cast<links::Box*>(d.status)->fault;
  const auto* from = Send ? static_cast<const uint4*>(d.input) : rail;
  auto* to = Send ? rail : static_cast<uint4*>(d.output);
  uint4 v{};
  if (16 * t + 16 <= size) {
    if (good) v = __ldcg(from + t);
    if (good || !Send) to[t] = v;
  } else if (16 * t < size) {
    unsigned w[4] = {};
#pragma unroll
    for (unsigned i = 0; i < 3; ++i) {
      if (16 * t + 4 * i >= size) continue;
      if (good) w[i] = __ldcg(reinterpret_cast<const unsigned*>(from + t) + i);
      if (good || !Send) reinterpret_cast<unsigned*>(to + t)[i] = w[i];
    }
    v = make_uint4(w[0], w[1], w[2], 0);
  }
  unsigned crc = word(t ? 0 : ~0u, v.x);
  crc = combine(word(word(word(crc, v.y), v.z), v.w), 4);
  if (!threadIdx.x) static_cast<unsigned*>(d.checks)[blockIdx.x] = crc;
}

__global__ void fold(D d) {
  auto* checks = static_cast<unsigned*>(d.checks);
  const unsigned n = (d.length + 4095) / 4096;
  const unsigned k = blockIdx.x * 256 + threadIdx.x;
  const unsigned sum = combine(k < n ? checks[k] : 0, 12);
  if (!threadIdx.x) checks[n + blockIdx.x] = sum;
}

__global__ void seal(D d) {
  const unsigned tiles = (d.length + 4095) / 4096;
  auto* h = static_cast<Header*>(d.rail);
  const auto* sums = static_cast<const unsigned*>(d.checks) + tiles;
  const unsigned all = combine(threadIdx.x < (tiles + 255) / 256 ? sums[threadIdx.x] : 0, 20);
  if (threadIdx.x) return;
  const unsigned crc = finish(all, (1u << 28) - d.length);
  if (static_cast<links::Box*>(d.status)->fault) {
    post(h, 2);
  } else if (d.send) {
    const auto* m = static_cast<const unsigned*>(d.meta);
    h->lo = m[2]; h->hi = m[3]; h->slot = m[6]; h->start = m[1];
    h->tag = d.tag; h->length = d.length; h->lane = d.peer % 4;
    h->origin = d.rank; h->crc = crc;
    post(h, 1);
  } else if (__ldcg(&h->crc) != crc) {
    reject(d, 258);
    post(h, 2);
  } else {
    post(h, 0);
  }
}

static Kernels ready(check, carry<true>, carry<false>, fold, seal);
} // namespace honeypot::rails::shuttle

int32_t links_shuttle(const links_shuttle_t* d, void* queue) {
  using namespace honeypot;
  using namespace rails::shuttle;
  if (d->rank == d->peer || (d->rank % 4) != (d->peer % 4) || d->length % 4 || bool(d->input) != bool(d->send) || bool(d->output) == bool(d->send))
    return refuse(__func__, "expected distinct paired ranks and a whole number of words in one direction");
  const unsigned tiles = (d->length + 4095) / 4096;
  if (int err = launch(__func__, check, 1, 1, *d, queue)) return err;
  if (int err = launch(__func__, d->send ? carry<true> : carry<false>, tiles, 256, *d, queue)) return err;
  if (int err = launch(__func__, fold, (tiles + 255) / 256, 256, *d, queue)) return err;
  return launch(__func__, seal, 1, 256, *d, queue);
}
