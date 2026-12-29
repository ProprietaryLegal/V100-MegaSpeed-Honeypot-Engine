// SPDX-License-Identifier: Apache-2.0
// The sixteen best words behind each mask and the score of each step from one to the next; search.cuh makes the guesses of them.
#include "search.cuh"

namespace honeypot::drafting {
namespace {
using Key = uint64_t;
constexpr int GroupsOfWords = 256;
constexpr Key Bad = ~Key(0);

// Ordered half in the top half, reverse word number below. Treat both zero representations alike.
template <class D>
__device__ __forceinline__ int live(const D& d) {
  if constexpr (requires { d.words; }) return d.words;
  return Words;
}

template <class D>
__device__ __forceinline__ int stride(const D& d) {
  if constexpr (requires { d.vocab; }) return d.vocab;
  return Padded;
}

template <class D>
__device__ __forceinline__ Key priority(const D& d, int row, int word) {
  if (word >= live(d)) return 0;
  const half x = read<half>(d.logits)[row * stride(d) + word];
  if (!isfinite(__half2float(x))) return Bad;
  const unsigned bits = __half2float(x) == 0 ? 0 : __half_as_ushort(x);
  const unsigned ordered = bits ^ ((bits & 32768u) ? 65535u : 32768u);
  return (Key(ordered) << 32) | unsigned(live(d) - word);
}

__device__ __forceinline__ Key greatest(Key key) {
#pragma unroll
  for (int i = 16; i; i /= 2) {
    const Key next = __shfl_xor_sync(~0u, key, i);
    if (next > key) key = next;
  }
  return key;
}

// Each thread has four words in the first pass and one sorted list in the second.
// The first sixteen winners of a region suffice even when all final words come from it.
template <bool Merge, class D>
__global__ void rank_words(D d) {
  __shared__ Key winners[8];
  const int row = blockIdx.y, t = threadIdx.x, lane = t % 32;
  const int start = row * GroupsOfWords * Candidates;
  Key a = 0, b = 0, c = 0, e = 0;
  int offset = t * Candidates;
  if constexpr (Merge) {
    a = read<Key>(d.partial)[start + offset];
  } else {
    const int word = blockIdx.x * 1024 + t;
    a = priority(d, row, word);
    b = priority(d, row, word + 256);
    c = priority(d, row, word + 512);
    e = priority(d, row, word + 768);
  }
  for (int i = 0; i < Candidates; ++i) {
    const Key ab = a > b ? a : b, ce = c > e ? c : e;
    const Key local = greatest(ab > ce ? ab : ce);
    if (!lane) winners[t / 32] = local;
    __syncthreads();
    const Key best = greatest(lane < 8 ? winners[lane] : 0);
    __syncthreads();
    if constexpr (Merge) {
      if (!t) {
        const int dest = row * Candidates + i;
        const int id = best == Bad || best == 0 ? -1 : live(d) - int(unsigned(best));
        write<int>(d.ids)[dest] = id;
        write<float>(d.scores)[dest] = id < 0 ? CUDART_NAN_F : number(d.logits, row * stride(d) + id);
      }
      if (a == best && i + 1 < Candidates) a = read<Key>(d.partial)[start + ++offset];
    } else {
      if (!t) write<Key>(d.partial)[start + blockIdx.x * Candidates + i] = best;
      if (a == best) a = 0;
      if (b == best) b = 0;
      if (c == best) c = 0;
      if (e == best) e = 0;
    }
  }
}

template <class D>
__global__ void transitions(D d) {
  const int pos = blockIdx.y;
  const int pair = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
  const int a = pos % d.steps ? index_of(d.ids, (pos - 1) * 16 + pair / 16) : index_of(d.anchor, pos / d.steps);
  const int current = pos * 16 + pair % 16;
  const int b = index_of(d.ids, current);
  float sum = 0;
  if (a < 0 || b < 0 || a >= live(d) || b >= live(d)) {
    sum = CUDART_NAN_F;
  } else {
#pragma unroll
    for (int i = 0; i < 256; i += 32) {
      const int c = i + lane;
      float x = number(d.before, a * 256 + c) * number(d.projected, pos * 256 + c);
      sum = fmaf(x, number(d.after, b * 256 + c), sum);
    }
  }
  const float edge = warp_sum(sum) + read<float>(d.scores)[current];
  if (lane == 0) write<float>(d.edges)[pos * 256 + pair] = edge;
}

const Kernels kernels(rank_words<false, draft_lists_t>, rank_words<true, draft_rank_t>, transitions<draft_edges_t>, propose<draft_propose_t>,
                      rank_words<false, draft_sized_lists_t>, rank_words<true, draft_sized_rank_t>, transitions<draft_sized_edges_t>);
}  // namespace
}  // namespace honeypot::drafting

using namespace honeypot;
using namespace honeypot::drafting;

int32_t draft_lists(const draft_lists_t* d, void* queue) {
  if (d->steps < 1 || d->steps > 240) return refuse("draft_lists", "expected 1 to 240 masks");
  return launch("draft_lists", rank_words<false, draft_lists_t>, dim3(GroupsOfWords, d->steps), 256, *d, queue);
}
int32_t draft_rank(const draft_rank_t* d, void* queue) {
  constexpr char Door[] = "draft_rank";
  if (d->steps < 1 || d->steps > 240) return refuse(Door, "expected 1 to 240 masks");
  return launch(Door, rank_words<true, draft_rank_t>, dim3(1, d->steps), 256, *d, queue);
}
int32_t draft_edges(const draft_edges_t* d, void* queue) {
  if (!chats_ok(d->chats) || d->steps < 1 || d->steps > 15) return refuse("draft_edges", "expected 1 to 16 chats of 1 to 15 masks");
  return launch("draft_edges", transitions<draft_edges_t>, dim3(32, d->chats * d->steps), 256, *d, queue);
}
int32_t draft_propose(const draft_propose_t* d, void* queue) {
  constexpr char Door[] = "draft_propose";
  if (!proposal_ok(*d)) return refuse(Door, "expected 1 to 15 masks, a tree flag and the numbers of the chances");
  return launch(Door, propose<draft_propose_t>, d->chats, MostSteps * Candidates, *d, queue);
}

template <class D>
static bool sized(const D& d) {
  return d.words > 0 && d.words <= d.vocab && d.vocab >= 202240 && d.vocab <= GroupsOfWords * 1024 && d.steps > 0 && d.steps <= 240;
}

int32_t draft_sized_lists(const draft_sized_lists_t* d, void* queue) {
  if (!sized(*d)) return refuse("draft_sized_lists", "invalid masks or vocabulary");
  return launch("draft_sized_lists", rank_words<false, draft_sized_lists_t>, dim3(GroupsOfWords, d->steps), 256, *d, queue);
}

int32_t draft_sized_rank(const draft_sized_rank_t* d, void* queue) {
  if (!sized(*d)) return refuse("draft_sized_rank", "invalid masks or vocabulary");
  return launch("draft_sized_rank", rank_words<true, draft_sized_rank_t>, dim3(1, d->steps), 256, *d, queue);
}

int32_t draft_sized_edges(const draft_sized_edges_t* d, void* queue) {
  if (!sized(*d) || !chats_ok(d->chats) || d->steps > 15) return refuse("draft_sized_edges", "invalid selector dimensions");
  return launch("draft_sized_edges", transitions<draft_sized_edges_t>, dim3(32, d->chats * d->steps), 256, *d, queue);
}
