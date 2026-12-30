// SPDX-License-Identifier: Apache-2.0
// PLI Labs. The launches of nano_between.cuh, and the two ends of a long pass: the words' numbers go to the cards that keep their rows, and the last read of all rows to every card.
#include "nano_between.cuh"

namespace honeypot::nano_between {

// The card's own desk is cleared before the others hear that it is ready for this launch.
__global__ void ready(Job a) {
  if (threadIdx.x == 0) {
    a.desk(a.d.rank) = {};
    asm volatile("fence.acq_rel.sys;" ::: "memory");
    if (a.d.cards > 1) links::meet(a.g, a.shape, 0, 1);
  }
}

template <bool Packed>
__global__ __launch_bounds__(Tile, 2) void line(Job a) {
  __shared__ uint4 room[tiles::Room];
  __shared__ float gain[Tile];
  __shared__ int next;
  for (;;) {
    if (threadIdx.x == 0) next = take_task<Packed>(a);
    __syncthreads();
    const int task = next;
    if (task < 0) return;
    const Place p = a.place<Packed>(task);
    if (p.kind == Shares)
      shares(a, p);
    else if (p.kind == Choose || p.kind == Give)
      to_all(a, p);
    else
      product<Packed>(a, p, room, gain);
    __syncthreads();
    // The packed projection's tile number can span the entire pass.
    // Neither of these results has a consumer in this launch.
    if (Packed && (p.kind == Ask || p.kind == Choose)) continue;
    if (threadIdx.x == 0) finished(a, p);
  }
}

// A card has a quarter of the words' rows. Each goes to the card that keeps its place in the text; a word that is none is zeros.
struct Words {
  state_nano_words_t d;
  links::Group g;
  uint4 shape;
};
__global__ void words(Words a) {
  const auto& d = a.d;
  const int r = blockIdx.x, word = ints(d.tokens)[r], owner = word >= 0 && word < 4 * d.entries ? word / d.entries : -1;
  int card = 0, first = 0;
  while (r >= first + d.rows / 4 + (card < d.rows % 4)) first += d.rows / 4 + (card < d.rows % 4), ++card;
  if (owner >= 0 ? owner != d.rank : card != d.rank) return;
  half* const to = Job::one<half>(d.mixed0, d.mixed1, d.mixed2, d.mixed3, card) + size_t(r - first) * Width;
#pragma unroll
  for (int i = threadIdx.x; i < Width / 8; i += 128)
    reinterpret_cast<uint4*>(to)[i] = owner < 0 ? uint4{} : reinterpret_cast<const uint4*>(h(d.shard) + size_t(word % d.entries) * Width)[i];
}

struct Final {
  state_nano_final_t d;
  links::Group g;
  uint4 shape;
};
__global__ void final_rows(Final a) {
  const auto& d = a.d;
  const size_t r = d.first + blockIdx.x;
  const float gain = gain_of(f(d.sizes) + r * Sizes);
  const auto at = [&](int k) { return reinterpret_cast<uint4*>(Job::one<half>(d.seen0, d.seen1, d.seen2, d.seen3, k) + r * Width); };
  uint4* const own = at(d.rank);
#pragma unroll
  for (int i = threadIdx.x; i < Width / 8; i += 128) {
    Eight v = lines::open(own[i]);
#pragma unroll
    for (int k = 0; k < 8; ++k) v[k] *= gain;
    const uint4 bits = lines::close(v);
    own[i] = bits;
    if (d.cards == 1) continue;
#pragma unroll
    for (int k = 1; k < 4; ++k) at((d.rank + k) & 3)[i] = bits;
  }
}
template <class Any>
__global__ void met(Any a) {
  if (threadIdx.x == 0) links::meet(a.g, a.shape, 0, 1);
}

static Kernels brought(ready, line<false>, line<true>, words, final_rows, met<Words>, met<Final>);

// A one-card test still takes the quarter of the rank it exercises.
template <class Door>
static const char* invalid_cut(const Door& d) {
  if (d.cards != 1 && d.cards != 4) return "one card or four";
  if (d.rank < 0 || d.rank >= 4 || d.rows < 65 || d.rows > 4096) return "rank or rows outside the pass";
  const int each = d.rows / 4, more = d.rows % 4;
  const int first = d.rank * each + (d.rank < more ? d.rank : more);
  if (d.first != first || d.own != each + (d.rank < more)) return "the rows are cut in four, the first cards have one more";
  return nullptr;
}
}  // namespace honeypot::nano_between

int32_t state_nano_between(const state_nano_between_t* d, void* queue) {
  using namespace honeypot::nano_between;
  namespace links = honeypot::links;
  constexpr char name[] = "state_nano_between";
  if (auto why = invalid_cut(*d)) return honeypot::refuse(name, why);
  Job a{*d, {}, {}, {}, {}, {}, {}};
  if (d->cards > 1) {
    if (auto why = links::invalid(*d, 16)) return honeypot::refuse(name, why);
    a.g = links::group(*d);
    a.shape = links::described(a.g, {links::Job::Stage, d->rows, d->heads, d->inner, 9});
  }
  for (int k = 0, first = 0; k < 4; ++k) {
    a.firsts[k] = first;
    a.owns[k] = d->rows / 4 + (k < d->rows % 4);
    a.tiles[k] = (a.owns[k] + Tile - 1) / Tile;
    first += a.owns[k];
  }
  void* const all[][4] = {{d->desk0, d->desk1, d->desk2, d->desk3}, {d->seen0, d->seen1, d->seen2, d->seen3}, {d->sizes0, d->sizes1, d->sizes2, d->sizes3},
                          {d->latent0, d->latent1, d->latent2, d->latent3}, {d->ids0, d->ids1, d->ids2, d->ids3}, {d->gains0, d->gains1, d->gains2, d->gains3}};
  const bool routes = d->gate, asks = d->project;
  for (int i = 0; i < 6; ++i)
    for (int k = 0; k < 4; ++k) {
      const bool wanted = (d->cards == 4 || k == d->rank) && (i < 3 || routes);
      if (wanted != (all[i][k] != nullptr)) return honeypot::refuse(name, "a place on every card for what goes there, and no more");
    }
  const bool same = !!d->out == !!d->write && !!d->out == !!d->keep && !!d->out == !!d->streams && !d->out == !!d->begun && !!d->inner == !!d->w1 && !!d->w1 == !!d->w2 && !!d->w1 == !!d->feed_read && !!d->w1 == !!d->feed_norm &&
                    !!d->w1 == !!d->feed_write && !!d->w1 == !!d->feed_keep && !!d->w1 == !!d->fed && !!d->w1 == !!d->fed_sizes && !!d->w1 == !!d->hidden && !!d->up == !!d->shares &&
                    !!d->up == !!d->shares_norm && !!d->up == !!d->summed && routes == !!d->down && routes == !!d->bias && routes == !!d->logits && routes == !!d->short_read &&
                    routes == !!d->short_norm && routes == !!d->shortcut && routes == !!d->short_sizes && asks == !!d->projected && (d->inner || !d->up);
  if (!same) return honeypot::refuse(name, "a part of a product is missing");
  if (d->heads % 32 || d->heads < 64 || d->inner % 128 || (!d->out && d->heads != Width)) return honeypot::refuse(name, "a width that no tile takes");
  const int own = a.tiles[d->rank], apart = a.tiles[0] + a.tiles[1] + a.tiles[2] + a.tiles[3];
  const int together = (d->rows + Tile - 1) / Tile;
  // On three tiles a card, save at least two whole tiles. In longer
  // passes the local products pay for waiting on the other cards.
  const bool pack = asks && apart == 12 && together <= 10;
  const int rows = pack ? together : apart;
  const int counts[Kinds] = {d->up ? own * (Tile / Few) : 0,
                             own * Parts,
                             own * (d->inner / Tile),
                             d->inner ? own * Parts : 0,
                             routes ? own * ((Scored + Latent) / Tile) : 0,
                             routes ? own * (Tile / Few) : 0,
                             asks && d->cards > 1 ? own * (Tile / Few) : 0,
                             asks ? rows * ((Asked + Tile - 1) / Tile) : 0};
  for (int k = 0; k < Kinds; ++k) a.from[k + 1] = a.from[k] + counts[k];
  if (int rc = honeypot::launch(name, ready, 1, 32, a, queue)) return rc;
  return honeypot::launch(name, pack ? line<true> : line<false>, d->blocks, Tile, a, queue);
}

int32_t state_nano_words(const state_nano_words_t* d, void* queue) {
  using namespace honeypot::nano_between;
  namespace links = honeypot::links;
  constexpr char name[] = "state_nano_words";
  if (auto why = links::invalid(*d, 16)) return honeypot::refuse(name, why);
  const links::Group g = links::group(*d);
  const Words a{*d, g, links::described(g, {links::Job::Stage, d->rows, Width, Width, 12})};
  if (int rc = honeypot::launch(name, met<Words>, 1, 32, a, queue)) return rc;
  return honeypot::launch(name, words, d->rows, 128, a, queue);
}

int32_t state_nano_final(const state_nano_final_t* d, void* queue) {
  using namespace honeypot::nano_between;
  namespace links = honeypot::links;
  constexpr char name[] = "state_nano_final";
  if (auto why = invalid_cut(*d)) return honeypot::refuse(name, why);
  if (!d->sizes) return honeypot::refuse(name, "missing row sizes");
  void* const seen[] = {d->seen0, d->seen1, d->seen2, d->seen3};
  for (int k = 0; k < 4; ++k) {
    const bool wanted = d->cards == 4 || k == d->rank;
    if (wanted != (seen[k] != nullptr)) return honeypot::refuse(name, "a place on every card for what goes there, and no more");
  }
  Final a{*d, {}, {}};
  if (d->cards > 1) {
    if (auto why = links::invalid(*d, 16)) return honeypot::refuse(name, why);
    a.g = links::group(*d);
    a.shape = links::described(a.g, {links::Job::Stage, d->rows, Width, Width, 10});
  }
  if (int rc = honeypot::launch(name, final_rows, d->own, 128, a, queue)) return rc;
  return d->cards > 1 ? honeypot::launch(name, met<Final>, 1, 32, a, queue) : 0;
}
