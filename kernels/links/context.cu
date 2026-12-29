// SPDX-License-Identifier: Apache-2.0
// The drafter's look back on one of two or four cards, and the target mover of draft/context.cu for its single head of keys.
#include "../draft/window.cuh"
#include "soon.cuh"

namespace honeypot::links {
using namespace drafting;
namespace {
// One block owns a complete layer of K or V. All sources are read before any destination changes.
__global__ void shift(links_shift_t d) {
  constexpr int Row = 128 / 8;
  __shared__ uint4 saved[64 * Row];
  uint4* pool = write<uint4>(d.pool) + size_t(blockIdx.x) * d.slots * Row;
  for (int i = threadIdx.x; i < d.rows * Row; i += blockDim.x) {
    const int from = index_of(d.source, i / Row), to = index_of(d.to, i / Row);
    if (from != to && unsigned(from) < unsigned(d.slots))
      saved[i] = pool[size_t(from) * Row + i % Row];
  }
  __syncthreads();
  for (int i = threadIdx.x; i < d.rows * Row; i += blockDim.x) {
    const int from = index_of(d.source, i / Row), to = index_of(d.to, i / Row);
    if (from != to && unsigned(from) < unsigned(d.slots) && unsigned(to) < unsigned(d.slots))
      pool[size_t(to) * Row + i % Row] = saved[i];
  }
}

// The look back, while O comes from the card's memory.
template <int KvHeads>
struct Looking : links_look_t {
  Soon soon;
  __device__ void ahead() const { soon.ask((blockIdx.z * KvHeads + blockIdx.y) * gridDim.x + blockIdx.x, gridDim.x * gridDim.y * gridDim.z); }
};

const Kernels kernels(shift, remember<4, links_remember_t>, remember<2, links_remember_t>, rotate_block<4, links_look_t>, rotate_block<2, links_look_t>,
                      attend<4, Looking<4>>, attend<2, Looking<2>>, combine<4, links_look_t>, combine<2, links_look_t>);

template <int KvHeads>
int32_t look(const char* door, const links_look_t& d, void* queue) {
  const int rows = d.chats * d.block;
  if (int code = launch(door, rotate_block<KvHeads, links_look_t>, dim3((KvHeads * 5 + 7) / 8, rows), 256, d, queue)) return code;
  if (int code = launch(door, attend<KvHeads, Looking<KvHeads>>, dim3(Pieces<KvHeads>, KvHeads, d.chats), 256, {d, soon_of(d)}, queue)) return code;
  return launch(door, combine<KvHeads, links_look_t>, KvHeads * 4 * rows, 128, d, queue);
}
}  // namespace
}  // namespace honeypot::links

using namespace honeypot;
using namespace honeypot::drafting;
using namespace honeypot::links;

int32_t links_shift(const links_shift_t* d, void* queue) {
  if (d->rows < 1 || d->rows > 64 || d->layers < 1 || d->layers > 52 || d->slots < 16 || d->slots % 16)
    return refuse("links_shift", "expected up to 64 accepted rows and whole pages");
  return launch("links_shift", shift, 2 * d->layers, 256, *d, queue);
}

int32_t links_remember(const links_remember_t* d, void* queue) {
  if ((d->cards != 2 && d->cards != 4) || !pass_rows(d->rows) || d->slots < 16 || d->slots % 16)
    return refuse("links_remember", "expected 1 to 8192 rows and whole pages");
  const auto kernel = d->cards == 2 ? remember<4, links_remember_t> : remember<2, links_remember_t>;
  return launch("links_remember", kernel, d->rows, 256 / d->cards, *d, queue);
}

int32_t links_look(const links_look_t* d, void* queue) {
  constexpr char Door[] = "links_look";
  if (const char* error = wrong_look(*d)) return refuse(Door, error);
  if (const char* error = wrong_soon(*d)) return refuse(Door, error);
  return d->cards == 2 ? look<4>(Door, *d, queue) : look<2>(Door, *d, queue);
}
