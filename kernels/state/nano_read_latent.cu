// SPDX-License-Identifier: Apache-2.0
// Reduce the expert sums to the owner of each row. The norm and the
// projection back to 3072 run once. Only striped FFNs need all rows.
#include "../include/state_doors.h"
#include "../links/exchange.cuh"
#include "../multiply/half_tiles.cuh"

namespace honeypot::nano_latent {
using namespace honeypot::links;

struct Quarter {
  Group g;
  state_nano_read_latent_t d;
  int rows;
  uint4 sums, projected;
};

constexpr int Narrow = 768 / 8, Wide = 3072 / 8;

__global__ void distribute(Quarter a) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int to = a.g.peer(blockIdx.y);
  const Epoch next = a.g.here()->generation + 1;
  a.g.slot(to, a.g.rank, next)[i] = static_cast<const uint4*>(a.d.input)[to * a.rows * Narrow + i];
}

// These slots use whole-grid generations. Unlike the short exchange,
// the signal takes no bit from either value. Pair opposite ranks for
// every sum. Group eight adjacent columns per thread as in Nemo's norm.
__global__ void normalize(Quarter a) {
  const Group& g = a.g;
  const int row = g.rank * a.rows + blockIdx.x, t = threadIdx.x;
  __shared__ Epoch ready;
  if (!t) ready = meet(g, a.sums, blockIdx.x, gridDim.x);
  __syncthreads();
  if (!ready) return;
  const auto part = [&](int rank) {
    const auto* input = static_cast<const uint4*>(a.d.input);
    return rank == g.rank ? input[row * Narrow + t]
                          : g.slot(g.rank, rank, ready)[blockIdx.x * Narrow + t];
  };
  const uint4 x = part(0), y = part(1), z = part(2), w = part(3);
  const auto sum = [](unsigned p, unsigned q, unsigned r, unsigned s) {
    const float2 a = as_floats(p), b = as_floats(q), c = as_floats(r), d = as_floats(s);
    return __half22float2(__floats2half2_rn((a.x + c.x) + (b.x + d.x), (a.y + c.y) + (b.y + d.y)));
  };
  const float2 v[] = {sum(x.x, y.x, z.x, w.x), sum(x.y, y.y, z.y, w.y),
                      sum(x.z, y.z, z.z, w.z), sum(x.w, y.w, z.w, w.w)};
  float squares = 0.f;
#pragma unroll
  for (int i = 3; i >= 0; --i) {
    squares = fmaf(v[i].y, v[i].y, squares);
    squares = fmaf(v[i].x, v[i].x, squares);
  }
  __shared__ float warp[3];
  float subtotal = warp_sum(squares);
  if (!(t & 31)) warp[t / 32] = subtotal;
  __syncthreads();
  const float scale = rsqrtf(((warp[0] + warp[2]) + warp[1]) / 768.f + 1.e-5f);
  const uint4 norm = static_cast<const uint4*>(a.d.norm)[t];
  const auto apply = [&](float2 u, unsigned weight) {
    const float2 pair = as_floats(weight);
    return as_bits(__floats2half2_rn(u.x * scale * pair.x, u.y * scale * pair.y));
  };
  static_cast<uint4*>(a.d.mid)[row * Narrow + t] =
      make_uint4(apply(v[0], norm.x), apply(v[1], norm.y), apply(v[2], norm.z), apply(v[3], norm.w));
}

// The installed 768 to 3072 product accumulates all columns in one
// pass. Splitting the dot into eight pieces changes the rounded half.
struct Projection {
  int rows;
  const half *x, *w;
  half* y;
  static constexpr int width = 768, columns = 3072;
  __device__ uint4 left(int r, int k) const { return dense::eight(x + r * width + k); }
  __device__ uint4 right(int c, int k) const { return dense::eight(w + c * width + k); }
  __device__ void store(int r, int c, float a, float b) const {
    *reinterpret_cast<half2*>(y + r * columns + c) = __floats2half2_rn(a, b);
  }
};

__global__ void send_rows(Quarter a) {
  const auto& g = a.g;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const uint4 v = static_cast<uint4*>(a.d.output)[g.rank * a.rows * Wide + i];
  const Epoch next = g.here()->generation + 1;
#pragma unroll
  for (int k = 1; k < 4; ++k) g.slot((g.rank + k) & 3, g.rank, next)[i] = v;
}

__global__ void take_rows(Quarter a) {
  __shared__ Epoch ready;
  const auto& g = a.g;
  if (!threadIdx.x) ready = meet(g, a.projected, blockIdx.x, gridDim.x);
  __syncthreads();
  if (!ready) return;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
#pragma unroll
  for (int k = 1; k < 4; ++k) {
    const int peer = (g.rank + k) & 3;
    static_cast<uint4*>(a.d.output)[peer * a.rows * Wide + i] = g.slot(g.rank, peer, ready)[i];
  }
}

static Kernels brought(distribute, normalize, dense::many<Projection, 1>, send_rows, take_rows);
}  // namespace honeypot::nano_latent

template<bool Local>
static int project_up(const state_nano_read_latent_t* d, void* queue) {
  using namespace honeypot::nano_latent;
  using honeypot::launch;
  constexpr auto name = Local ? "state_nano_read_up" : "state_nano_read_latent";
  if (d->cards != 4 || d->rows < 512 || d->rows > 4096 || d->rows % 512)
    return honeypot::refuse(name, "requires TP4 with whole 512-row tiles");
  const int rows = d->rows / 4;
  if (auto why = invalid(*d, rows * (Local ? 768 : 3072) * sizeof(half))) return honeypot::refuse(name, why);
  const auto g = group(*d);
  const Quarter a{g, *d, rows, described(g, {Job::Stage, d->rows, 768, 3072, Local ? 6 : 4}),
                               described(g, {Job::Turn, d->rows, 3072, 768, 4})};
  const int start = g.rank * rows;
  const Projection up{rows, static_cast<const half*>(d->mid) + start * 768,
                      static_cast<const half*>(d->matrix), static_cast<half*>(d->output) + (Local ? 0 : start * 3072)};
  // One tile of 128 rows is an exact multiple of 256 vectors at either width.
  const int blocks = rows * Wide / 256;
  if (int rc = launch(name, distribute, dim3(rows * Narrow / 256, 3), 256, a, queue)) return rc;
  if (int rc = launch(name, normalize, rows, Narrow, a, queue)) return rc;
  if (int rc = launch(name, honeypot::dense::many<Projection, 1>, dim3(24, rows / 128), 256, up, queue)) return rc;
  if constexpr (Local) return 0;
  if (int rc = launch(name, send_rows, blocks, 256, a, queue)) return rc;
  return launch(name, take_rows, blocks, 256, a, queue);
}

int32_t state_nano_read_latent(const state_nano_read_latent_t* d, void* queue) {
  return project_up<false>(d, queue);
}

int32_t state_nano_read_up(const state_nano_read_up_t* d, void* queue) {
  const state_nano_read_latent_t a{d->rank, d->cards, d->stride, d->box0, d->box1, d->box2, d->box3,
                                  d->rows, d->input, d->norm, d->matrix, d->mid, d->output};
  return project_up<true>(&a, queue);
}
