// SPDX-License-Identifier: Apache-2.0
// Start the next projection on tiles that are already here. On a V100
// the last wave of each full-pass projection would have idle processors.
// Put that short wave first, with the last stores of the broadcast.
#include "rows.cuh"
#include "../multiply/tall.cuh"

namespace honeypot::links {
namespace {

constexpr int Processors = 80;
static_assert(Rows == RowTile && Threads == 256);

struct Wave : Tall {
  Box* box;
  uint4 *peer0, *peer1, *peer2;
  int rank, cards, early, copies;
};

__device__ __forceinline__ void send_rows(const Wave& w, int block) {
  const int tile = block / w.copies * w.cards + w.rank;
  constexpr int Vectors = Hidden / 8;
  for (int i = block % w.copies; i < Rows; i += w.copies) {
    for (int col = (w.cards == 4 ? 0 : Sent) + threadIdx.x; col < Vectors; col += Threads) {
      const int at = (tile * Rows + i) * Vectors + col;
      const uint4 v = w.input[at];
      w.peer0[at] = v;
      if (w.cards == 4) {
        w.peer1[at] = v;
        w.peer2[at] = v;
      }
    }
  }
}

// No block waits for another. Only owned rows enter the multiply here.
// Both kinds of block finish before the second meeting stamps all tiles.
struct First : Wave {
  __device__ __forceinline__ bool choose(Spot& spot) const {
    if (box->fault) return false;
    const int compute = int(blockIdx.x) - down / cards * copies;
    if (compute < 0) {
      send_rows(*this, blockIdx.x);
      return false;
    }
    spot.down = compute / early * cards + rank;
    spot.across = across - early + compute % early;
    return true;
  }
};

struct Rest : Wave {
  __device__ __forceinline__ bool choose(Spot& spot) const {
    if (box->fault) return false;
    const int main = across - early;
    const int tail = int(blockIdx.x) - down * main;
    if (tail < 0) {
      Tall remaining = *this;
      remaining.across = main;
      spot = Spot(remaining);
    } else {
      // The last columns on every other rank's tiles.
      const int remote = tail / early;
      const int peer = remote % (cards - 1);
      spot.down = remote / (cards - 1) * cards + peer + (peer >= rank);
      spot.across = main + tail % early;
    }
    return true;
  }
};

const Kernels kernels(tall_kernel<false, First>, tall_kernel<true, First>, tall_kernel<false, Rest>, tall_kernel<true, Rest>);

} // namespace

int ahead(const links_own_t& d, void* queue) {
  const Group g = group(d);
  const int panels = 2 * (d.columns + d.kv_columns) / Panel;
  const Tall a{matrix(d.codes, d.scales, Hidden), static_cast<const uint4*>(d.hidden), parts_of(d),
               d.rows, panels, d.rows / Rows, panels / Panels};
  const bool silu = d.kv_columns == 0;
  const int local = a.down / d.cards;
  const int count = a.down * a.across, early = count % Processors, sends = Processors - early;
  if (!early || early % local || sends % local) return refuse("links_own", "expected whole groups of 4096 rows");
  Box* boxes[] = {g.zero, g.one, g.two, g.three};
  const Wave w{a, boxes[g.rank], static_cast<uint4*>(d.peer0), static_cast<uint4*>(d.peer1),
               static_cast<uint4*>(d.peer2), g.rank, g.cards, early / local, sends / local};
  if (int e = launch("links_own", silu ? tall_kernel<true, First> : tall_kernel<false, First>, Processors, Threads, First{w}, queue)) return e;
  if (int e = publish(g, {Job::Sum, d.rows, Hidden, 2, 2 * d.columns + d.next_gemma}, queue)) return e;
  return launch("links_own", silu ? tall_kernel<true, Rest> : tall_kernel<false, Rest>, count - early, Threads, Rest{w}, queue);
}

} // namespace honeypot::links
