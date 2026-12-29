// SPDX-License-Identifier: Apache-2.0
//
// What the drafter keeps of up to sixteen rows, in one program (round.cuh, next.cuh): the five taps' matrix over all cards and a norm; from that K and V of all
// five layers, each card its own heads; K normed and turned, and both into their slots.
#include "next.cuh"
#include "../draft/window.cuh"

namespace honeypot::links {
namespace {

constexpr int Layers = 5;

struct Keep {
  Mail mail;
  Share share;
  int sending, waiting;
  const uint4* weight;  // of the norm
  uint4* normed;
  float eps;
  Next next;  // the panels of K and V of a layer, then those of the next layer
  Matrix matrices[Layers];
  float factors[2 * Layers];  // K and V of the first layer, and so on
  half* kv;                   // [layer][K, V][row][columns]
  links_keep_t slots;
};

// The entry of a small table in the program's own fields, without a copy of it in the card's memory.
template <int Count, class T>
__device__ __forceinline__ T entry(const T (&table)[Count], int i) {
  T v = table[0];
#pragma unroll
  for (int k = 1; k < Count; ++k)
    if (i == k) v = table[k];
  return v;
}

template <int Cards>
__device__ __forceinline__ void take(const Keep& a, int row, int piece) {
  take_normed<Cards>(a.mail, a.weight, a.eps, a.normed, row, piece);
  warp_done(a.mail.head(0).rows);
  if ((threadIdx.x & 31) == 0) {
    MailHead& head = a.mail.head(row);
    head.again[piece] = head.turn[piece] += 1;
  }
}

// Columns of K or of V of a layer on this card.
template <int Cards>
constexpr int Each = 1024 / Cards;

template <int Cards, int Eights>
__device__ __forceinline__ void project(const Keep& a, int block, Room<2, Eights> (&room)[BlockWarps], int& go) {
  constexpr int Panels = Each<Cards> / Panel;  // of K, and of V
  const bool good = multiply_behind<1, Eights>(
      a.mail, a.next, block, room, go, [&](int unit) { return entry(a.matrices, unit / (2 * Panels)).from(unit % (2 * Panels)); },
      [&](int row, int unit, int two, const float2 (&x)[1]) {
        const float factor = entry(a.factors, unit / Panels);
        half* to = a.kv + (size_t(unit / Panels) * a.next.rows + row) * Each<Cards> + unit % Panels * Panel + two;
        *reinterpret_cast<half2*>(to) = __floats2half2_rn(x[0].x * factor, x[0].y * factor);
      });
  if (good) block_done(a.mail.head(0).more);
}

// A warp a head of keys of a row.
template <int Cards>
__device__ __forceinline__ void remember(const Keep& a, int block, int blocks, int& go) {
  constexpr int Heads = Each<Cards> / Head;
  const links_keep_t& d = a.slots;
  if (threadIdx.x == 0) go = all_done(a.mail, a.mail.head(0).more, a.next.blocks, blocks);
  __syncthreads();
  if (!go) return;
  asm volatile("fence.acq_rel.gpu;");
  const int task = block * BlockWarps + int(threadIdx.x >> 5), row = task / (Layers * Heads), layer = task / Heads % Layers, head = task % Heads, lane = threadIdx.x & 31;
  if (row >= d.rows) return;
  const int source = d.path ? drafting::index_of(d.path, row) : row, slot = drafting::index_of(d.places, row);
  if (source < 0 || source >= d.rows || slot < 0 || slot >= d.slots) return;
  const size_t from = (size_t(source) * Heads + head) * Head, to = ((size_t(layer) * d.slots + slot) * Heads + head) * Head;
  const half *k = a.kv + size_t(2 * layer) * d.rows * Each<Cards> + from, *v = k + size_t(d.rows) * Each<Cards>;
  const void* const norms[Layers] = {d.norm0, d.norm1, d.norm2, d.norm3, d.norm4};
  drafting::turn(k, entry(norms, layer), drafting::read<float>(d.angles) + source * Head, drafting::write<half>(d.keys) + to);
#pragma unroll
  for (int c = 0; c < Head; c += 32) drafting::write<half>(d.values)[to + lane + c] = v[lane + c];
}

template <int Cards, int Eights>
__global__ __launch_bounds__(BlockThreads, 2) void keep(Keep a) {
  __shared__ __align__(16) Room<2, Eights> room[BlockWarps];
  __shared__ int go;
  if (a.mail.box->fault) return;
  const int waiting = int(blockIdx.x) - a.sending, next = waiting - a.waiting, last = next - a.next.blocks;
  if (waiting < 0) {
    send(a.mail, a.share, room);
  } else if (next < 0) {
    const int warp = waiting * BlockWarps + int(threadIdx.x >> 5);
    if (warp < a.share.rows * RowPieces) take<Cards>(a, warp / RowPieces, warp % RowPieces);
  } else if (last < 0) {
    project<Cards, Eights>(a, next, room, go);
  } else {
    remember<Cards>(a, last, int(gridDim.x) - a.sending - a.waiting - a.next.blocks, go);
  }
}

const Kernels kernels(keep<2, 1>, keep<2, 2>, keep<4, 1>, keep<4, 2>);

}  // namespace
}  // namespace honeypot::links

using namespace honeypot;
using namespace honeypot::links;

int32_t links_keep(const links_keep_t* d, void* queue) {
  constexpr char Door[] = "links_keep";
  if (const char* error = wrong_mail(*d, d->rows)) return refuse(Door, error);
  if (const char* error = wrong(d->width, d->columns)) return refuse(Door, error);
  if (d->width < BlockWarps * WindowValues) return refuse(Door, "a share has at least 512 values");
  if (d->parts != 1 && d->parts != 2 && d->parts != 4 && d->parts != 8) return refuse(Door, "parts meet in a block: 1, 2, 4 or 8");
  if (!(d->factor > 0) || !(d->eps > 0) || d->slots < 16 || d->slots % 16) return refuse(Door, "bad scale, bad epsilon or no whole pages");
  if (d->rows > 2 * Strip) return refuse(Door, "expected at most sixteen rows");
  const int eights = d->rows > Strip ? 2 : 1;
  const int columns = 1024 / d->cards, units = Layers * 2 * columns / Panel, across = BlockWarps / d->parts, blocks = (units + across - 1) / across;
  Keep a{};
  a.mail = mail_of(*d);
  a.share = share_of(*d, d->cards, d->rows, eights);
  a.sending = a.share.blocks;
  a.waiting = waiting_blocks(d->rows);
  a.weight = static_cast<const uint4*>(d->weight);
  a.normed = static_cast<uint4*>(d->normed);
  a.eps = d->eps;
  a.next.input = static_cast<const half*>(d->normed);
  a.next.rows = d->rows;
  a.next.parts = d->parts;
  a.next.units = units;
  a.next.blocks = blocks;
  a.next.far = far_for(units * d->parts, 1);
  const void* const codes[] = {d->codes0, d->codes1, d->codes2, d->codes3, d->codes4};
  const void* const scales[] = {d->scales0, d->scales1, d->scales2, d->scales3, d->scales4};
  for (int k = 0; k < Layers; ++k) a.matrices[k] = matrix(codes[k], scales[k], RowWidth);
  for (int k = 0; k < 2 * Layers; ++k) a.factors[k] = d->factors[k] * Undone;
  a.kv = static_cast<half*>(d->kv);
  a.slots = *d;
  const int tasks = d->rows * Layers * columns / Head;
  const auto program = d->cards == 2 ? (eights == 1 ? keep<2, 1> : keep<2, 2>) : (eights == 1 ? keep<4, 1> : keep<4, 2>);
  return launch(Door, program, a.sending + a.waiting + blocks + (tasks + BlockWarps - 1) / BlockWarps, BlockThreads, a, queue);
}
