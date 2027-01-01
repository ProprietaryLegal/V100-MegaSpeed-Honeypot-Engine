// SPDX-License-Identifier: Apache-2.0
// Reuse the engine's indexed cache, selection and four-query attention.
#define HONEYPOT_QWEN_WALK
// Keep the non-inline scan local to this translation unit.
#define rank_of qwen_long_rank_of
#include "indexed.cu"
#undef rank_of
#undef HONEYPOT_QWEN_WALK
#include "../common/inner.cuh"
#include "../links/mail.cuh"

namespace honeypot::indexed::stripes {
#include "read_indexed.cuh"
#include "qwen_four.cuh"

using links::Box;
using links::Group;
// A rank keeps its own K and V. Only the four index queries and their
// group choices are common to all ranks.
template <int Cards>
__global__ void cache(A a) { cache_row<Cards>(a, warp(), blockIdx.y); }

struct Peers {
  Group group;
  Box* state;
  uint4 *one, *two, *three;
};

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

// `to`: where four cards' heads leave what they make of a row. Two cards have the table `output`.
template <int Cards, class D>
int run(const D& d, void* output, const Inner& to, void* queue, const char* name) {
  const A a{d.rows, d.keep, d.pages, d.slots, d.first, d.places, d.table, d.projected,
            d.qnorm, d.knorm, d.iqnorm, d.iknorm, d.angles, d.past, d.history, d.keys, d.values,
            d.index, d.scores, d.chosen, d.sums, output};

  // Qwen uses only turn[0] and the first half of sum in this header.
  const auto box = [](void* p) {
    constexpr int at = offsetof(links::MailHead, sum) + 256;
    static_assert(at % alignof(Box) == 0 && at + sizeof(Box) <= sizeof(links::MailHead));
    return p ? reinterpret_cast<Box*>(static_cast<char*>(p) + at) : nullptr;
  };
  const Group group{d.rank, Cards, 0, box(d.mail0), box(d.mail1), box(d.mail2), box(d.mail3)};
  const Peers p{group, static_cast<Box*>(d.state), static_cast<uint4*>(d.peer0),
                static_cast<uint4*>(d.peer1), static_cast<uint4*>(d.peer2)};
  constexpr int blocks = (Layout<Cards>::queries + 4 + Layout<Cards>::kv / 256 + 1 + 7) / 8;
  if (int e = launch(name, cache<Cards>, dim3(blocks, d.rows), 256, a, queue)) return e;
  const int count = min(screen::Blocks, (d.slots / 4 + 32 * screen::Warps - 1) / (32 * screen::Warps));
  const screen::Search<Cards> search{a, p, count};
  if (int e = launch(name, screen::score<Cards>, dim3(count, search.bands()), 32 * screen::Warps, search, queue)) return e;
  if (int e = launch(name, ready, 1, 1, Fence{p, a, 0}, queue)) return e;
  if (int e = launch(name, screen::finish<Cards>, search.rows(), screen::Threads, search, queue)) return e;
  if (int e = launch(name, ready, 1, 256, Fence{p, a, 1}, queue)) return e;
  if constexpr (Cards == 4) {
    static_assert(band::Collectors == screen::Threads);
    const int bands = (a.rows + band::Rows - 1) / band::Rows;
    if (int e = launch(name, band::collect<4>, bands, screen::Threads, a, queue)) return e;
    // Two blocks per SM on 80 SMs. Split a short grid along the list.
    const band::Reading reading{a, to};
    if (bands < 160) {
      if (!output) return refuse(name, "a short grid leaves its numbers in a table");
      if (int e = launch(name, band::read<4, 2>, dim3(bands, 2), band::ReadThreads<4>, reading, queue)) return e;
      return launch(name, band::combine<4>, a.rows, 256, a, queue);
    }
    return launch(name, band::read<4, 1>, bands, band::ReadThreads<4>, reading, queue);
  }
  return launch(name, read_indexed<2>, dim3(2, a.rows), 256, a, queue);
}

int run_one(const attention_qwen_long_index_one_t& d, void* queue, const char* name) {
  const A a{d.rows, d.keep, d.pages, d.slots, d.first, d.places, d.table, d.projected,
            d.qnorm, d.knorm, d.iqnorm, d.iknorm, d.angles, d.past, d.history, d.keys, d.values,
            d.index, d.scores, d.chosen, d.sums, d.output};
  constexpr int blocks = (Layout<1>::queries + 4 + Layout<1>::kv / 256 + 1 + 7) / 8;
  if (int e = launch(name, cache<1>, dim3(blocks, d.rows), 256, a, queue)) return e;
  if (!d.output) return 0;
  const int count = min(16, (d.slots / 4 + 32 * screen::Warps - 1) / (32 * screen::Warps));
  const screen::Search<1> search{a, Peers{}, count};
  if (int e = launch(name, screen::score<1>, dim3(search.bands(), count), 32 * screen::Warps, search, queue)) return e;
  if (int e = launch(name, screen::finish<1>, search.rows(), screen::Threads, search, queue)) return e;
  static_assert(band::Collectors == screen::Threads);
  const int bands = (a.rows + band::BandRows<1> - 1) / band::BandRows<1>;
  if (int e = launch(name, band::collect<1>, bands, screen::Threads, a, queue)) return e;
  const band::Reading reading{a, Inner{}};
  if (bands < 80) {
    if (int e = launch(name, band::read<1, 2>, dim3(bands, 2, 2), band::ReadThreads<1>, reading, queue)) return e;
    return launch(name, band::combine<1>, dim3(a.rows, 4), 256, a, queue);
  }
  return launch(name, band::read<1, 1>, dim3(bands, 2), band::ReadThreads<1>, reading, queue);
}

Kernels programs(cache<1>, cache<2>, cache<4>, screen::score<1>, screen::score<2>, screen::score<4>, ready,
                 screen::finish<1>, screen::finish<2>, screen::finish<4>, read_indexed<2>,
                 band::collect<1>, band::collect<4>, band::read<1, 1>, band::read<1, 2>,
                 band::read<4, 1>, band::read<4, 2>, band::combine<1>, band::combine<4>);

template <class D>
const char* wrong(const D* d) {
  if ((d->cards != 2 && d->cards != 4) || d->rank < 0 || d->rank >= d->cards) return "expected two or four cards and a rank in the group";
  if (d->rows < 512 || d->rows > 4096 || d->stripe != (d->rows + d->cards - 1) / d->cards) return "wrong score stripe size";
  if (d->slots % 16 || d->pages > d->slots / 16 || d->keep != 1) return "bad page or snapshot count";
  void* boxes[] = {d->mail0, d->mail1, d->mail2, d->mail3};
  void* picks[] = {d->chosen, d->peer0, d->peer1, d->peer2};
  for (int i = 0; i < 4; ++i) {
    if ((i < d->cards) != bool(boxes[i]) || (i < d->cards) != bool(picks[i]) ||
        uintptr_t(boxes[i]) % 16 || uintptr_t(picks[i]) % 16)
      return "missing, extra or misaligned peer";
    for (int j = 0; j < i && i < d->cards; ++j)
      if (picks[i] == picks[j] || boxes[i] == boxes[j]) return "duplicate peer";
  }
  return nullptr;
}
}  // namespace honeypot::indexed::stripes

int32_t attention_qwen_long_index(const attention_qwen_long_index_t* d, void* queue) {
  using namespace honeypot::indexed::stripes;
  constexpr auto name = "attention_qwen_long_index";
  if (const char* e = wrong(d)) return honeypot::refuse(name, e);
  const auto to = honeypot::inner_here(d->output, d->rows);
  return d->cards == 2 ? run<2>(*d, d->output, to, queue, name) : run<4>(*d, d->output, to, queue, name);
}

int32_t attention_qwen_long_inner(const attention_qwen_long_inner_t* d, void* queue) {
  using namespace honeypot::indexed::stripes;
  constexpr auto name = "attention_qwen_long_inner";
  if (const char* e = d->cards == 4 ? wrong(d) : "expected four cards") return honeypot::refuse(name, e);
  if (const char* e = honeypot::inner_wrong(*d)) return honeypot::refuse(name, e);
  return run<4>(*d, nullptr, honeypot::inner_at(*d), queue, name);
}

int32_t attention_qwen_long_index_one(const attention_qwen_long_index_one_t* d, void* queue) {
  using namespace honeypot;
  using namespace honeypot::indexed::stripes;
  constexpr auto name = "attention_qwen_long_index_one";
  if (d->rows < 9 || d->rows > 4096 || d->slots < 16 || d->slots > 1048576 || d->slots % 16 || d->pages < 1 || d->pages > d->slots / 16 || d->keep != 1)
    return refuse(name, "invalid rows, page or snapshot count");
  if (bad_ptrs<4>(d->first, d->places, d->table) ||
      bad_ptrs(d->projected, d->qnorm, d->knorm, d->iqnorm, d->iknorm, d->angles, d->past, d->history, d->keys, d->values, d->index, d->scores, d->chosen, d->sums) ||
      bad_opt(d->output, 16))
    return refuse(name, "null or misaligned pointer");
  return run_one(*d, queue, name);
}
