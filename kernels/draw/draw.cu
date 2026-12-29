// SPDX-License-Identifier: Apache-2.0
#include "doors.cuh"
#include "chance.cuh"

namespace honeypot::draw {
namespace {

__global__ void tiles_kernel(draw_tiles_t a) {
  __shared__ Scratch s;
  const int start = blockIdx.x * Width, first = a.first + start;
  const int size = min(Width, min(a.columns - start, a.words - first));
  const auto* data = static_cast<const uint16_t*>(a.scores) + blockIdx.y * a.columns + start;
  Key* out = static_cast<Key*>(a.best) + (blockIdx.y * gridDim.x + blockIdx.x) * Keep;
  Scores row{data, max(0, size), first, 0, 0};
  Range top = select(s, row, Keep);
  if (top.best && top.best != Fault) collect(s, row, top.least);
  unsigned t = threadIdx.x;
  if (t < Keep) {
    Key result = 0;
    if (top.best == Fault) result = Fault;
    else if (top.best && t < s.filled) result = s.kept[t];
    out[t] = result;
  }
}

__global__ void choose_kernel(draw_choose_t a) {
  __shared__ Scratch s;
  const int r = blockIdx.x, n = ((a.columns + Width - 1) / Width) * Keep;
  Tiles row{static_cast<const Key*>(a.best) + r * n, a.parts * n, n, a.parts == 1 ? 0 : n * (a.rows - 1)};
  int id = choose(s, row, read(a.dice, r));
  if (threadIdx.x == 0) static_cast<int*>(a.drawn)[r] = id >= a.words ? -1 : id;
}

const Kernels kernels(tiles_kernel, choose_kernel);

}  // namespace
}  // namespace honeypot::draw

using namespace honeypot;
using namespace honeypot::draw;

uint64_t draw_doors(void) { return DRAW_DOORS; }
int32_t draw_open(void*) { return Kernels::bring("draw_open"); }
const char* draw_why(void) { return why; }

int32_t draw_tiles(const draw_tiles_t* d, void* queue) {
  if (!local(d) || !d->best) return refuse("draw_tiles", "invalid local scores or output");
  return launch("draw_tiles", tiles_kernel, dim3((d->columns + Width - 1) / Width, d->rows), Threads, *d, queue);
}

int32_t draw_choose(const draw_choose_t* d, void* queue) {
  if (!gathered(d) || !d->best) return refuse("draw_choose", "invalid tiles, dice or output");
  return launch("draw_choose", choose_kernel, d->rows, Threads, *d, queue);
}
