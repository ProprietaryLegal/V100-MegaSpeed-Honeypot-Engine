// SPDX-License-Identifier: Apache-2.0
// The same 128 x 256 multiply as on one card. A whole row tile goes to
// one rank. Pack its local and incoming tiles in the same order.
#include "rows.cuh"
#include "../multiply/tall.cuh"

namespace honeypot {
namespace {

constexpr int Columns = links::Hidden;
static_assert(Rows == links::RowTile && Panels * Panel == 256);

struct Deal : Tall {
  links::Group group;

  __device__ __forceinline__ void store(const Spot& spot, const Tile (&sums)[TileRows][TileColumns], Buffer*) const {
    const auto g = group;
    if (g.here()->fault) return;
    const int owner = spot.down % g.cards;
    // Our previous reads and all peers' previous sends are complete.
    // Only the next bank receives peer stores. Keep our own partials
    // in slot zero of the other bank until Own finishes reading them.
    const auto generation = g.here()->generation;
    auto* output = reinterpret_cast<float*>(owner == g.rank ? g.slot(owner, g.peer(0), generation)
                                                           : g.slot(owner, g.rank, generation + 1));
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int first = (warp >> 2) * WarpRows;
    const int column = spot.across * 256 + (warp & 3) * 64;
    const int left = rows - spot.down * Rows - first;
    // Each eight consecutive lanes own two rows by sixteen columns.
    // Put those 32 floats in a line without going through shared
    // memory. The lane keeps its 0,1,4,5 and then 2,3,6,7 together.
    const int y = (lane >> 4) * 4 + (lane & 8) + (lane & 1);
    const int x = (lane & 1) * 16 + (lane & 6) * 2;
    const int at = (spot.down / g.cards * Rows + first + (y & ~1)) * Columns + column * 2 + x;
#pragma unroll
    for (int i = 0; i < TileRows; ++i) {
      const int row = 16 * i + y;
#pragma unroll
      for (int p = 0; p < TileColumns; ++p) {
        const Tile& v = sums[i][p];
        float* here = output + at + 16 * i * Columns + p * 32;
        if (row < left)
          *reinterpret_cast<float4*>(here) = make_float4(v.v0, v.v1, v.v4, v.v5);
        if (row + 2 < left)
          *reinterpret_cast<float4*>(here + 2 * Columns) = make_float4(v.v2, v.v3, v.v6, v.v7);
      }
    }
  }
};

// Four-way O finishes a block soon enough for eight consecutive sends to
// the same peer to stall the following wave. Rotate the owners by column
// and sender within each group of four row tiles.
struct FourO : Deal {
  __device__ __forceinline__ bool choose(Spot& spot) const {
    const int first = spot.down & ~3;
    const int count = min(4, down - first);
    const int phase = spot.across + group.rank;
    if (count == 3) spot.down = first + (spot.down - first + phase) % 3;
    else spot.down ^= phase & (count - 1);
    return true;
  }
};

const Kernels kernels(tall_kernel<false, Deal>, tall_kernel<false, FourO>);

} // namespace
} // namespace honeypot

using namespace honeypot;

int32_t links_deal(const links_deal_t* d, void* queue) {
  constexpr char Door[] = "links_deal";
  if (const char* error = links::invalid_rows(*d)) return refuse(Door, error);
  if (d->width != 4096 / d->cards && d->width != 19968 / d->cards)
    return refuse(Door, "expected a prompt shard of O or down");
  const Tall a{matrix(d->codes, d->scales, d->width), static_cast<const uint4*>(d->input), {},
               d->rows, Columns / Panel, (d->rows + Rows - 1) / Rows, Columns / 256};
  if (d->cards == 4 && d->width == 4096 / 4)
    return launch(Door, tall_kernel<false, FourO>, a.across * a.down, Threads, FourO{{a, links::group(*d)}}, queue);
  return launch(Door, tall_kernel<false, Deal>, a.across * a.down, Threads,
                Deal{a, links::group(*d)}, queue);
}
