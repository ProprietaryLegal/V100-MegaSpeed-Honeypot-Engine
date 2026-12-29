// SPDX-License-Identifier: Apache-2.0
// Reuse the engine's indexed cache, selection and four-query attention.
#define HONEYPOT_QWEN_WALK
// Keep the non-inline scan local to this translation unit.
#define rank_of qwen_long_rank_of
#include "indexed.cu"
#undef rank_of
#undef HONEYPOT_QWEN_WALK
#include "../links/mail.cuh"

namespace honeypot::indexed::stripes {
#include "read_indexed.cuh"
#include "qwen_four.cuh"

using links::Box;
using links::Group;
constexpr auto name = "attention_qwen_long_index";

// A rank keeps its own K and V. Only the four index queries and their
// group choices are common to all ranks. Keep the local starting position
// between the normalized local heads and index queries of row zero.
constexpr int position = 2048;
struct Cache { A layer; int start; };
template <int Cards>
__global__ void cache(Cache d) {
  const A& a = d.layer;
  static_assert(4096 / Cards <= position && position < 4096);
  cache_row<Cards>(a, warp(), blockIdx.y);
  if (!blockIdx.x && !blockIdx.y && !threadIdx.x) ints(a.sums)[position] = *ints(a.first) + d.start;
}

struct Peers {
  Group group;
  Box* state;
  uint4 *one, *two, *three;
};

struct Picks { A part; Peers peers; int start; };
#include "qwen_screen.cuh"

// Multiple slots can reuse the same chosen rows in a single layer. Wait
// once for old readers, then once for all producers before reading them.
__device__ void fence(Peers p, A a, unsigned phase) {
  const uint4 shape = make_uint4(a.rows, a.slots, *ints(a.first), phase);
  if (!p.state->fault && !links::meet(p.group, shape, 0, 1)) p.state->fault = p.group.here()->fault;
}

struct Fence {
  Peers peers;
  A layer;
  unsigned phase;
};
__global__ void ready(Fence d) {
  if (!threadIdx.x) fence(d.peers, d.layer, d.phase);
  __syncthreads();
  // Even after a fault, a captured queue will issue the attention read.
  // Give it valid group numbers if a writer did not come.
  if (d.phase && d.peers.state->fault)
    for (int i = threadIdx.x; i < d.layer.rows * 512; i += blockDim.x) ints(d.layer.chosen)[i] = 0;
}

template <int Cards>
int run(const attention_qwen_long_index_t& d, void* queue) {
  const A a{d.rows, d.keep, d.pages, d.slots, d.first, d.places, d.table, d.projected,
            d.qnorm, d.knorm, d.iqnorm, d.iknorm, d.angles, d.past, d.history, d.keys, d.values,
            d.index, d.scores, d.chosen, d.sums, d.output};
  const int stripe = (d.rows + Cards - 1) / Cards, start = d.rank * stripe;
  A part = a;
  part.rows = min(stripe, d.rows - start);
  part.first = static_cast<int*>(a.sums) + position;
  part.places = static_cast<const int*>(a.places) + start;
  part.sums = static_cast<float*>(a.sums) + start * stride;
  part.chosen = static_cast<int*>(a.chosen) + start * 512;

  // Qwen uses only turn[0] and the first half of sum in this header.
  const auto box = [](void* p) {
    constexpr int at = offsetof(links::MailHead, sum) + 256;
    static_assert(at % alignof(Box) == 0 && at + sizeof(Box) <= sizeof(links::MailHead));
    return p ? reinterpret_cast<Box*>(static_cast<char*>(p) + at) : nullptr;
  };
  const Group group{d.rank, Cards, 0, box(d.mail0), box(d.mail1), box(d.mail2), box(d.mail3)};
  const Peers p{group, static_cast<Box*>(d.state), static_cast<uint4*>(d.peer0),
                static_cast<uint4*>(d.peer1), static_cast<uint4*>(d.peer2)};
  constexpr int blocks = (Layout<Cards>::queries + 4 + 1 + 1 + 7) / 8;
  if (int e = launch(name, cache<Cards>, dim3(blocks, d.rows), 256, Cache{a, start}, queue)) return e;
  const int count = min(screen::Blocks, (d.slots / 4 + 32 * screen::Warps - 1) / (32 * screen::Warps));
  const screen::Search search{{part, p, start}, count};
  dim3 grid(count, (part.rows + screen::Group - 1) / screen::Group);
  if (int e = launch(name, screen::score, grid, 32 * screen::Warps, search, queue)) return e;
  if (int e = launch(name, ready, 1, 1, Fence{p, a, 0}, queue)) return e;
  if (int e = launch(name, screen::finish, part.rows, screen::Threads, search, queue)) return e;
  if (int e = launch(name, ready, 1, 256, Fence{p, a, 1}, queue)) return e;
  if constexpr (Cards == 4) {
    if (stripe > 512) {
      if (int e = launch(name, arrange_keys, min(1024, a.pages), 256, a, queue)) return e;
      return launch(name, read_four<true>, dim3(1, a.rows), 256, a, queue);
    }
    return launch(name, read_four<false>, dim3(1, a.rows), 256, a, queue);
  }
  return launch(name, read_indexed<2>, dim3(2, a.rows), 256, a, queue);
}

Kernels programs(cache<2>, cache<4>, screen::score, ready, screen::finish, read_indexed<2>,
                 arrange_keys, read_four<false>, read_four<true>);
}  // namespace honeypot::indexed::stripes

int32_t attention_qwen_long_index(const attention_qwen_long_index_t* d, void* queue) {
  using namespace honeypot::indexed::stripes;
  if ((d->cards != 2 && d->cards != 4) || d->rank < 0 || d->rank >= d->cards)
    return honeypot::refuse(name, "expected two or four cards and a rank in the group");
  if (d->rows < 512 || d->rows > 4096 || d->stripe != (d->rows + d->cards - 1) / d->cards)
    return honeypot::refuse(name, "wrong score stripe size");
  if (d->slots % 16 || d->pages > d->slots / 16 || d->keep != 1)
    return honeypot::refuse(name, "bad page or snapshot count");
  void* boxes[] = {d->mail0, d->mail1, d->mail2, d->mail3};
  void* picks[] = {d->chosen, d->peer0, d->peer1, d->peer2};
  for (int i = 0; i < 4; ++i) {
    if ((i < d->cards) != bool(boxes[i]) || (i < d->cards) != bool(picks[i]) ||
        uintptr_t(boxes[i]) % 16 || uintptr_t(picks[i]) % 16)
      return honeypot::refuse(name, "missing, extra or misaligned peer");
    for (int j = 0; j < i && i < d->cards; ++j)
      if (picks[i] == picks[j] || boxes[i] == boxes[j]) return honeypot::refuse(name, "duplicate peer");
  }
  return d->cards == 2 ? run<2>(*d, queue) : run<4>(*d, queue);
}
