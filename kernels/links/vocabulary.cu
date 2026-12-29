// SPDX-License-Identifier: Apache-2.0
#include "exchange.cuh"

namespace honeypot::links {
namespace {

struct Gather {
  Group group;
  const uint4* input;
  uint4* output;
  int vectors;
};

__global__ void gather(Gather a) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < a.vectors && !a.group.here()->fault)
    a.output[size_t(blockIdx.y) * a.vectors + i] = a.group.source(blockIdx.y, a.input)[i];
}

template <class Door>
int join(const Door& d, Job job, int vectors, void* queue) {
  if (const char* error = invalid(d, size_t(vectors) * 16, 160)) return refuse("links_gather", error);
  const Group g = group(d);
  if (int code = send(g, d.input, vectors, queue)) return code;
  if (int code = publish(g, {job, d.rows, 0, d.columns, 0}, queue)) return code;
  Gather a{g, static_cast<const uint4*>(d.input), static_cast<uint4*>(d.output), vectors};
  return launch("links_gather", gather, dim3((vectors + 255) / 256, d.cards), 256, a, queue);
}

struct Choice {
  float score;
  int word;
};
static_assert(sizeof(Choice) == 8);

struct Best {
  Group group;
  int rows, columns, words;
  const half* scores;
  const int* local;
  int* output;

  __device__ Choice own(int row) const {
    const int id = local[row];
    if (id < 0 || id >= columns || group.rank * columns + id >= words) return {0.f, -1};
    const float value = __half2float(scores[size_t(row) * columns + id]);
    return {value, isnan(value) ? -1 : group.rank * columns + id};
  }
};

__global__ void offer(Best a) {
  const int row = threadIdx.x;
  const Group g = a.group;
  if (row >= a.rows || g.here()->fault) return;
  const Choice choice = a.own(row);
  for (int k = 0; k < g.cards - 1; ++k)
    reinterpret_cast<Choice*>(g.slot(g.peer(k), g.rank, g.here()->generation + 1))[row] = choice;
}

__global__ void decide(Best a) {
  const int row = threadIdx.x;
  const Group g = a.group;
  if (row >= a.rows || g.here()->fault) return;
  Choice best = a.own(row);
  for (int k = 0; k < g.cards - 1 && best.word >= 0; ++k) {
    const auto* other = reinterpret_cast<const Choice*>(g.slot(g.rank, g.peer(k), g.here()->generation));
    const Choice candidate = other[row];
    if (candidate.word < 0 || candidate.score > best.score ||
        (candidate.score == best.score && candidate.word < best.word)) best = candidate;
  }
  a.output[row] = best.word;
}

struct Lookup {
  Group group;
  int width, entries, words;
  const int* ids;
  const uint4* table;
  uint4* output;
};

// The order gives every rank identical IDs. A row has a single writer.
// Leave holes for the other ranks so no scan or index exchange is needed.
template <bool Sending>
__global__ void lookup(Lookup a) {
  const Group g = a.group;
  if (g.here()->fault) return;
  const int row = blockIdx.y, word = a.ids[row];
  const int owner = word >= 0 && word < a.words ? word / a.entries : -1;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= a.width) return;
  const int out = row * a.width + i;
  if constexpr (Sending) {
    if (owner != g.rank) return;
    const uint4 x = a.table[size_t(word % a.entries) * a.width + i];
    a.output[out] = x;
    for (int k = 0; k < g.cards - 1; ++k) g.slot(g.peer(k), g.rank, g.here()->generation + 1)[out] = x;
  } else if (owner != g.rank) {
    a.output[out] = owner < 0 ? uint4{} : g.slot(g.rank, owner, g.here()->generation)[out];
  }
}

const Kernels kernels(gather, offer, decide, lookup<true>, lookup<false>);

} // namespace
} // namespace honeypot::links

using namespace honeypot;
using namespace honeypot::links;

int32_t links_best(const links_best_t* d, void* queue) {
  if (const char* error = invalid(*d, sizeof(Choice) * d->rows, 160)) return refuse("links_best", error);
  if (d->columns < 8 || d->columns > 524288 || d->columns % 8 || d->words <= (d->cards - 1) * d->columns ||
      d->words > d->cards * d->columns || d->words > 524288)
    return refuse("links_best", "the vocabulary does not fit these parts");
  const Best a{group(*d), d->rows, d->columns, d->words, static_cast<const half*>(d->scores),
               static_cast<const int*>(d->local), static_cast<int*>(d->best)};
  if (int code = launch("links_offer", offer, 1, 160, a, queue)) return code;
  if (int code = publish(a.group, {Job::Best, d->rows, 0, d->columns, d->words}, queue)) return code;
  return launch("links_best", decide, 1, 160, a, queue);
}

int32_t links_tiles(const links_tiles_t* d, void* queue) {
  if (d->columns < 1 || d->columns > 524288 || d->rows < 1 || d->rows > 160) return refuse("links_tiles", "bad candidate shape");
  return join(*d, Job::Tiles, d->rows * ((d->columns + 4095) / 4096) * 32, queue);
}

int32_t links_scores(const links_scores_t* d, void* queue) {
  if (d->columns < 8 || d->columns > 524288 || d->columns % 8 || d->rows < 1 || d->rows > 160)
    return refuse("links_scores", "bad score shape");
  return join(*d, Job::Scores, d->rows * (d->columns / 8), queue);
}

int32_t links_table(const links_table_t* d, void* queue) {
  if (const char* error = invalid(*d, size_t(d->rows) * d->width * 2)) return refuse("links_table", error);
  if (d->width < 8 || d->width > 32768 || d->width % 8 || d->entries < 1 || d->entries > 16777216 ||
      d->words < 1 || d->words > 16777216 || d->words > d->cards * d->entries)
    return refuse("links_table", "bad table shape");
  const Lookup a{group(*d), d->width / 8, d->entries, d->words, static_cast<const int*>(d->word),
                 static_cast<const uint4*>(d->shard), static_cast<uint4*>(d->output)};
  const dim3 grid((a.width + 127) / 128, d->rows);
  if (int code = launch("links_offer_rows", lookup<true>, grid, 128, a, queue)) return code;
  if (int code = publish(a.group, {Job::Table, d->rows, d->width, d->entries, d->words}, queue)) return code;
  return launch("links_table", lookup<false>, grid, 128, a, queue);
}
