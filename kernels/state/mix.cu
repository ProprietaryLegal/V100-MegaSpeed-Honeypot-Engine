// SPDX-License-Identifier: Apache-2.0
#include <cooperative_groups.h>
#include "rows.cuh"
#include "qwen_mix.cuh"
#include "../include/state_doors.h"
#include "../multiply/half_tiles.cuh"

namespace {
using namespace honeypot::rows;
using namespace honeypot::mix;

template <class Input>
constexpr int normalizers = Input::readers;
template <>
constexpr int normalizers<Read> = streams;

template <class Input>
__device__ __forceinline__ void normalize(Input a, int stream, int r) {
  if constexpr (requires { a.receive(stream, r); }) {
    a.receive(stream, r);
    return;
  }
  from_stream(a, stream, r, [&](float value, int i) {
    value += f(a.gains)[r * streams + stream] * float(h(a.result)[r * channels + i]);
    return value;
  }, [](float x) { return honeypot::rows::sum(x); });
}

template <class Input>
__global__ void normalize_stream(Input a) { normalize(a, blockIdx.x, blockIdx.y); }

namespace dense = honeypot::dense;

struct Down : state_mix_t {
  static constexpr int width = channels, columns = rank + 8;
  __device__ uint4 left(int r, int k) const {
    return dense::eight(h(row(*this, r)) + blockIdx.z * width + k);
  }
  __device__ uint4 right(int c, int k) const {
    const int j = blockIdx.z * width + k;
    if (c < rank) return dense::eight(h(down) + c * 8192 + j);
    if (block && c < rank + streams) return dense::eight(h(block) + (c - rank) * 8192 + j);
    return {};
  }
  __device__ void store(int r, int c, float x, float y) const {
    float* p = row(*this, r) + 4096 + columns * blockIdx.z + c;
    p[0] = x;
    p[1] = y;
  }
};

template <class Input>
__device__ __forceinline__ void complete(Input a, int row) {
  if constexpr (requires { a.received(row); }) a.received(row);
  finish(a, row);
}

template <class Input>
__global__ void finish_down(Input a) { complete(a, blockIdx.x); }

__device__ half average(float value) { return __float2half_rn(.25f * value); }

struct Up : UpPanel {
  __device__ void write(int r, int i, float value) const {
    h(hidden)[channels * r + i] = average(value);
  }
};

#include "read_mix.cuh"

template <class Input>
__global__ __launch_bounds__(256, 2) void short_streams(Input a) {
  __shared__ MixerRoom room;
  const int block = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int panel = block / streams, stream = block % streams;
  constexpr int readers = (columns / 8) * streams;
  if (block < readers) load_panel(a, room, panel, stream, warp, lane);
  else {
    constexpr int count = normalizers<Input>;
    for (int i = block - readers; i < count * a.rows; i += 160 - readers)
      normalize(a, i % count, i / count);
  }
  cooperative_groups::this_grid().sync();
  if (block < readers) read_panel(a, room, panel, stream, warp, lane);
  cooperative_groups::this_grid().sync();
  if (block < a.rows) complete(a, block);
  cooperative_groups::this_grid().sync();
  if (block < 128) honeypot::mix::up(Up{a}, 2 * block + warp / 4, warp % 4, lane, room.masks[warp / 4]);
}

#include "together.cuh"

template <class Input>
honeypot::Kernels readers() {
  return honeypot::Kernels(normalize_stream<Input>, finish_down<Input>, short_streams<Input>);
}
const auto original = readers<Read>();
const auto pair = readers<honeypot::qwen::Incoming<2, 1>>();
const auto board = readers<honeypot::qwen::Incoming<4, 1>>();
const auto pair_wide = readers<honeypot::qwen::Incoming<2, 2>>();
const auto board_wide = readers<honeypot::qwen::Incoming<4, 2>>();
honeypot::Kernels brought(dense::few<Down, 8>, dense::many<Down, 8>, together_up);
}

template <class Input>
static int32_t read_mix(Input a, void* queue) {
  // The door promises four-byte alignment. Start the vectors at
  // the next 16-byte boundary within the declared scratch space.
  static_assert(8192 + rank / 2 + streams + 3 <= stride);
  a.scratch = reinterpret_cast<void*>((reinterpret_cast<uintptr_t>(a.scratch) + 15) & ~uintptr_t{15});
  if (a.rows <= 8) return honeypot::launch_together("state_mix", short_streams<Input>, 160, 256, a, queue);
  if (int e = honeypot::launch("state_mix", normalize_stream<Input>, dim3(normalizers<Input>, a.rows), 256, a, queue)) return e;
  const bool small = a.rows <= 256;
  const int tile = small ? 8 : 128;
  const dim3 grid((columns + tile - 1) / tile, (a.rows + tile - 1) / tile, streams);
  auto project = small ? dense::few<Down, 8> : dense::many<Down, 8>;
  if (int e = honeypot::launch("state_mix", project, grid, small ? 64 : 256, Down{a}, queue)) return e;
  if (int e = honeypot::launch("state_mix", finish_down<Input>, a.rows, 256, a, queue)) return e;
  if (a.rows <= 32) return honeypot::launch("state_mix", together_up, dim3(channels / 8, (a.rows + 7) / 8), 128, Up{a}, queue);
  const dim3 tiles(8192 / 128, (a.rows + 127) / 128);
  return honeypot::launch("state_mix", dense::many<Blend, 4>, tiles, 256, Blend{Up{a}}, queue);
}

int32_t state_mix(const state_mix_t* d, void* queue) {
  return read_mix(Read{*d, nullptr, nullptr}, queue);
}

int32_t state_add_mix(const state_add_mix_t* d, void* queue) {
  state_mix_t base{d->rows, d->wide, d->norm, d->down, d->up, d->block, d->hidden, d->gains, d->scratch};
  return read_mix(Read{base, d->result, d->wide}, queue);
}

int32_t state_qwen_mix(const state_qwen_mix_t* d, void* queue) {
  using namespace honeypot;
  if (const char* error = qwen::wrong(*d)) return refuse("state_qwen_mix", error);
  const state_mix_t base{d->rows, d->wide, d->norm, d->down, d->up, d->block, d->hidden, d->gains, d->scratch};
  const auto mail = links::mail_of(*d);
  const Read read{base, nullptr, d->wide};
  // Eight rows need pairs beside the down panels. With a separate
  // normalization grid, keep four streams busy until the 32-row tile ends.
  if (d->rows != 8 && d->rows <= 32)
    return d->cards == 2 ? read_mix(qwen::Incoming<2, 1>{read, mail}, queue)
                         : read_mix(qwen::Incoming<4, 1>{read, mail}, queue);
  return d->cards == 2 ? read_mix(qwen::Incoming<2, 2>{read, mail}, queue)
                       : read_mix(qwen::Incoming<4, 2>{read, mail}, queue);
}
