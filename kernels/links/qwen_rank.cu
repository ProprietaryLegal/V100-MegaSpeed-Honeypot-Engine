// SPDX-License-Identifier: Apache-2.0
// PLI's split top-k: eight slices per shard. Sixteen winners per slice
// suffice for the drafter even when every winner comes from one slice.
#include "exchange.cuh"
#include "../draw/select.cuh"
#include <math_constants.h>

namespace honeypot::links {
namespace {
using draw::Key;
constexpr int Vocabulary = 248320, Live = 248077, Slices = 8, Candidates = 16;

struct Region {
  const uint16_t* data;
  int first, size;

  __device__ Key operator()(int i) const {
    // Unlike sampling, the draft has no masked -infinities in the live head.
    const unsigned bits = data[i];
    if ((bits & 0x7fff) >= 0x7c00) return draw::Fault;
    return draw::pack(bits, first + i);
  }
};

// Keys in flight carry the original half below the tie breaker so the
// winning score, including the sign of zero, never needs a second lookup.
__global__ void shortlist(links_qwen_rank_t d) {
  const Group g = group(d);
  if (g.here()->fault) return;
  const int row = blockIdx.y, slice = blockIdx.x, lane = threadIdx.x;
  const int columns = Vocabulary / g.cards, width = columns / Slices;
  const int first = g.rank * columns + slice * width;
  const Region region{static_cast<const uint16_t*>(d.logits) + row * columns + slice * width,
                      first, min(width, Live - first)};
  __shared__ draw::Scratch scratch;
  const auto choice = draw::select(scratch, region, Candidates);
  draw::collect(scratch, region, choice.least);
  if (lane >= Candidates) return;
  const bool valid = choice.best != draw::Fault && choice.least != draw::Fault && scratch.filled == Candidates;
  const Key key = valid ? scratch.kept[lane] : 0;
  int place = 0;
#pragma unroll
  for (int i = 0; i < Candidates; ++i) place += key < __shfl_sync(0xffffu, key, i, Candidates);
  Key item = draw::Fault;
  if (valid) {
    const int id = draw::word(key);
    item = (key << 16) | region.data[id - first];
  }
  const int out = (row * Slices + slice) * Candidates + (valid ? place : lane);
  static_cast<Key*>(d.partial)[out] = item;
  for (int peer = 0; peer < g.cards - 1; ++peer)
    reinterpret_cast<Key*>(g.slot(g.peer(peer), g.rank, g.here()->generation + 1))[out] = item;
}

// A lane owns one sorted list. Only the winning lane advances.
__global__ void merge_lists(links_qwen_rank_t d) {
  const Group g = group(d);
  if (g.here()->fault) return;
  const int lane = threadIdx.x, row = blockIdx.x;
  const Key* list = nullptr;
  Key next = 0;
  if (lane < g.cards * Slices) {
    const auto* source = g.source(lane / Slices, static_cast<const uint4*>(d.partial));
    list = reinterpret_cast<const Key*>(source) + (row * Slices + lane % Slices) * Candidates;
    next = *list;
  }
  for (int i = 0; i < Candidates; ++i) {
    Key best = next;
#pragma unroll
    for (int delta = 16; delta; delta >>= 1) best = max(best, __shfl_xor_sync(~0u, best, delta));
    if (lane == i) {
      const int at = row * Candidates + i;
      const bool valid = best && best != draw::Fault;
      static_cast<int*>(d.ids)[at] = valid ? draw::word(best >> 16) : -1;
      static_cast<float*>(d.scores)[at] = valid ? __half2float(__ushort_as_half(best & 65535u)) : CUDART_NAN_F;
    }
    if (next && next == best && i + 1 < Candidates) next = *++list;
  }
}

const Kernels kernels(shortlist, merge_lists);
}  // namespace
}  // namespace honeypot::links

int32_t links_qwen_rank(const links_qwen_rank_t* d, void* queue) {
  using namespace honeypot;
  using namespace honeypot::links;
  constexpr char Door[] = "links_qwen_rank";
  if (const char* error = invalid(*d, size_t(d->rows) * Slices * Candidates * sizeof(Key), 112)) return refuse(Door, error);
  if (int code = launch(Door, shortlist, dim3(Slices, d->rows), draw::Threads, *d, queue)) return code;
  if (int code = publish(group(*d), {Job::Rank, d->rows, Candidates, Vocabulary / d->cards, Slices}, queue)) return code;
  return launch(Door, merge_lists, d->rows, 32, *d, queue);
}
