// SPDX-License-Identifier: Apache-2.0
// The rank and prefix arithmetic of our draft/select.cu. Partition the
// padded head locally. Exchange only the best sixteen of each 1024 words.
// The selector sees compact rows fetched by links_table in candidate order.
#include "exchange.cuh"
#include "../draft/search.cuh"

namespace honeypot::links {
namespace {
using namespace drafting;
using Key = uint64_t;
constexpr Key Bad = ~Key(0);

struct Lists {
  Group group;
  links_rank_t d;
  int columns, blocks;
};

__device__ __forceinline__ Key key(const Lists& a, int row, int index) {
  const int word = a.group.rank * a.columns + index;
  if (index >= a.columns || word >= Words) return 0;
  const half score = read<half>(a.d.logits)[row * a.columns + index];
  if (!isfinite(__half2float(score))) return Bad;
  const unsigned raw = __half_as_ushort(score);
  const unsigned bits = (raw & 32767u) ? raw : 0;
  const unsigned ordered = bits ^ ((bits & 32768u) ? 65535u : 32768u);
  // Carry the raw score below the tie breaker, including negative zero.
  return Key(ordered) << 48 | Key(Words - word) << 16 | raw;
}

__device__ __forceinline__ Key greatest(Key x) {
#pragma unroll
  for (int delta = 16; delta; delta /= 2) {
    const Key y = __shfl_xor_sync(~0u, x, delta);
    x = x > y ? x : y;
  }
  return x;
}

template <bool Merge>
__global__ void rank_lists(Lists a) {
  const Group g = a.group;
  if (g.here()->fault) return;
  __shared__ Key winners[8], packet[16];
  const int row = blockIdx.y, t = threadIdx.x, lane = t % 32;
  const int offset = row * a.blocks * 16;
  Key* local = write<Key>(a.d.partial);
  const Key* list = nullptr;
  Key x = 0, y = 0, z = 0, w = 0;
  if constexpr (Merge) {
    if (t < a.blocks * g.cards) {
      const int from = t / a.blocks;
      const uint4* source = g.source(from, reinterpret_cast<const uint4*>(local));
      list = reinterpret_cast<const Key*>(source) + offset + (t % a.blocks) * 16;
      x = *list;
    }
  } else {
    const int i = 1024 * blockIdx.x + t;
    x = key(a, row, i);
    y = key(a, row, i + 256);
    z = key(a, row, i + 512);
    w = key(a, row, i + 768);
  }
  for (int i = 0; i < 16; ++i) {
    const Key l = x > y ? x : y, r = z > w ? z : w;
    const Key top = greatest(l > r ? l : r);
    if (!lane) winners[t / 32] = top;
    __syncthreads();
    const Key best = greatest(lane < 8 ? winners[lane] : 0);
    __syncthreads();
    if constexpr (Merge) {
      if (!t) {
        const int id = best == Bad || !best ? -1 : Words - int(unsigned(best >> 16));
        write<int>(a.d.ids)[row * 16 + i] = id;
        write<float>(a.d.scores)[row * 16 + i] = id < 0 ? CUDART_NAN_F : __half2float(__ushort_as_half(best & 65535u));
      }
      if (x && x == best && i != 15) x = *++list;
    } else {
      if (!t) packet[i] = best;
      if (x == best) x = 0;
      if (y == best) y = 0;
      if (z == best) z = 0;
      if (w == best) w = 0;
    }
  }
  if constexpr (!Merge) {
    __syncthreads();
    if (t < 16) {
      const int i = offset + blockIdx.x * 16 + t;
      local[i] = packet[t];
      for (int k = 0; k < g.cards - 1; ++k)
        reinterpret_cast<Key*>(g.slot(g.peer(k), g.rank, g.here()->generation + 1))[i] = packet[t];
    }
  }
}

__global__ void transitions(links_propose_t d) {
  const int pos = blockIdx.y;
  const int pair = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
  const int a = pos % d.steps ? index_of(d.ids, (pos - 1) * 16 + pair / 16) : index_of(d.anchor, pos / d.steps);
  const int current = pos * 16 + pair % 16;
  const int b = index_of(d.ids, current);
  float sum = 0;
  // Rank and table lookup enforce the model's vocabulary. Here the two
  // codebooks are already compact and only the slot addresses them.
  // Qwen4's last live ID is 248076, above Muse's 202047.
  constexpr int CompactWords = 248077;
  if (unsigned(a) >= CompactWords || unsigned(b) >= CompactWords) {
    sum = CUDART_NAN_F;
  } else {
#pragma unroll
    for (int i = 0; i < 256; i += 32) {
      const int c = i + lane;
      const int previous = (pos - 1) * 16 + pair / 16;
      const float prior = pos % d.steps ? number(d.before, previous * 256 + c) : number(d.roots, pos / d.steps * 256 + c);
      float x = prior * number(d.projected, pos * 256 + c);
      sum = fmaf(x, number(d.after, current * 256 + c), sum);
    }
  }
  const float edge = warp_sum(sum) + read<float>(d.scores)[current];
  if (lane == 0) write<float>(d.edges)[pos * 256 + pair] = edge;
}

const Kernels kernels(rank_lists<false>, rank_lists<true>, transitions, propose<links_propose_t>);
} // namespace
} // namespace honeypot::links

using namespace honeypot;
using namespace honeypot::links;

int32_t links_rank(const links_rank_t* d, void* queue) {
  constexpr char Door[] = "links_rank";
  if (const char* error = invalid(*d, 0, 64)) return refuse(Door, error);
  const int columns = drafting::Padded / d->cards, blocks = (columns + 1023) / 1024;
  if (blocks * d->cards > 256 || d->stride < d->rows * blocks * 128) return refuse(Door, "candidate lists do not fit");
  const Lists a{group(*d), *d, columns, blocks};
  if (int code = launch(Door, rank_lists<false>, dim3(blocks, d->rows), 256, a, queue)) return code;
  if (int code = publish(a.group, {Job::Rank, d->rows, 16, columns, blocks}, queue)) return code;
  return launch(Door, rank_lists<true>, dim3(1, d->rows), 256, a, queue);
}

int32_t links_propose(const links_propose_t* d, void* queue) {
  constexpr char Door[] = "links_propose";
  if (!proposal_ok(*d)) return refuse(Door, "expected 1 to 15 masks, a tree flag and the numbers of the chances");
  if (int code = launch(Door, transitions, dim3(32, d->chats * d->steps), 256, *d, queue)) return code;
  return launch(Door, propose<links_propose_t>, d->chats, MostSteps * Candidates, *d, queue);
}
