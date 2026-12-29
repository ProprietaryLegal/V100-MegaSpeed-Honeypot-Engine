// SPDX-License-Identifier: Apache-2.0
// Every fourth 128-row tile of sums belongs to this rank.
// The two transfers of PLI Labs' nvlink_wide_direct.cuh (Nemo 3891324fc1)
// use the engine's two box generations. With whole weights, only the
// owning rank updates each residual and the next mixer gets a full read.
#include "rows.cuh"
#include "../include/state_doors.h"
#include "../links/mail.cuh"
#include "../multiply/half_tiles.cuh"
#include "../multiply/nano_read_tn.cuh"

namespace honeypot::nano_wide {
using namespace honeypot::links;
using rows::h;
using rows::sigmoid;
using Door = state_nano_read_wide_t;
constexpr int Width = 3072, Vectors = Width / 8;

template<class D>
struct Transfer {
  Group g;
  D d;
  uint4 scatter, gather;
  int stripe;
};
using Round = Transfer<Door>;
using Quarter = Transfer<state_nano_read_rows_t>;

// Give each rank complete projection tiles where possible. The row-to-rank
// mapping is independent of when individual producer blocks finish.
template<bool Whole, int Rows = 128, int Columns = 128>
struct Product {
  int rows, width;
  const half *input, *matrix;
  unsigned* tile;
  static constexpr int columns = Width;
  __device__ const half* left() const { return input; }
  __device__ const half* right() const { return matrix; }
  __device__ void store(int offset, float x, float y) const {
    store(offset / Width, offset % Width, x, y);
  }
  __device__ uint4 left(int r, int k) const { return dense::eight(input + r * width + k); }
  __device__ uint4 right(int c, int k) const { return dense::eight(matrix + c * width + k); }
  __device__ void store(int r, int c, float x, float y) const {
    // Keep the same rounding as the short mail. The low bit is already clear.
    // Swap adjacent groups of 32 columns on rows four through seven.
    // This separates their banks while keeping eight halves together.
    const int pair = (c & (Columns - 1)) / 2;
    tile[(r & (Rows - 1)) * (Columns / 2) + (pair ^ ((r & 4) << 2))] =
        Whole ? as_bits(__floats2half2_rn(x, y)) : pack(x, y);
  }
};

template<int Parts>
__global__ void project(Round a) {
  extern __shared__ uint4 slab[];
  const Door& d = a.d;
  const int tile = blockIdx.x, col = blockIdx.y;
  Product<false> p{d.rows, d.width, h(d.input), h(d.matrix), reinterpret_cast<unsigned*>(slab)};
  dense::many_tile<Product<false>, Parts>(p, tile * 128, col * 128);
  __syncthreads();

  // Neighbouring blocks serve different ranks. Each half warp writes
  // 256 consecutive bytes instead of sending scattered pairs of halves.
  const Group& g = a.g;
  const int owner = tile % 4;
  uint4* dst = owner == g.rank ? static_cast<uint4*>(d.partial)
                               : g.slot(owner, g.rank, g.here()->generation + 1);
  const int j = threadIdx.x & 15;
#pragma unroll
  for (int i = 0; i < 128; i += 16) {
    const int r = i + threadIdx.x / 16;
    if (tile * 128 + r < d.rows) {
      const int local = tile / 4 * 128 + r;
      dst[local * Vectors + col * 16 + j] = slab[r * 16 + (j ^ (r & 4))];
    }
  }
}

// A meeting follows each whole grid, never a wait for another block of
// this grid. Only the owning rank rounds the ordered sum to half.
__global__ void gather(Round a) {
  const Group& g = a.g;
  __shared__ Epoch ready;
  if (!threadIdx.x) ready = meet(g, a.scatter, blockIdx.x, gridDim.x);
  __syncthreads();
  const int local = blockIdx.x;
  const int row = (local / 128 * 4 + g.rank) * 128 + local % 128;
  if (!ready || row >= a.d.rows) return;
  auto own = static_cast<uint4*>(a.d.partial);
  const int i = local * Vectors + threadIdx.x;
  const auto source = [&](int rank) { return (rank == g.rank ? own : g.slot(g.rank, rank, ready))[i]; };
  const uint4 x = source(0), y = source(1), z = source(2), w = source(3);
  const auto sum = [](unsigned p, unsigned q, unsigned r, unsigned s) {
    const float2 a = as_floats(p), b = as_floats(q), c = as_floats(r), d = as_floats(s);
    return as_bits(__floats2half2_rn(((a.x+b.x)+c.x)+d.x, ((a.y+b.y)+c.y)+d.y));
  };
  const uint4 word = make_uint4(sum(x.x,y.x,z.x,w.x), sum(x.y,y.y,z.y,w.y),
                               sum(x.z,y.z,z.z,w.z), sum(x.w,y.w,z.w,w.w));
  own[i] = word;
#pragma unroll
  for (int k = 1; k < 4; ++k)
    g.slot((g.rank + k) & 3, g.rank, ready + 1)[i] = word;
}

// Every sender has a fixed slot in each bank, even when the next
// exchange has a different width. No peer overwrites a live source.
__global__ void send_heads(Quarter a) {
  const int to = a.g.peer(blockIdx.y);
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int vectors = a.stripe * (a.d.width / 8);
  if (i < vectors)
    a.g.slot(to, a.g.rank, a.g.here()->generation + 1)[i] =
        static_cast<const uint4*>(a.d.input)[to * vectors + i];
}

__global__ void join_heads(Quarter a) {
  const Group& g = a.g;
  __shared__ Epoch ready;
  if (!threadIdx.x) ready = meet(g, a.scatter, blockIdx.x, gridDim.x);
  __syncthreads();
  if (!ready) return;
  const int width = a.d.width / 8, row = blockIdx.x;
  for (int j = threadIdx.x; j < 4 * width; j += blockDim.x) {
    const int from = j / width, i = row * width + j % width;
    const auto* src = from == g.rank ? static_cast<const uint4*>(a.d.input) + g.rank * a.stripe * width
                                     : g.slot(g.rank, from, ready);
    static_cast<uint4*>(a.d.heads)[row * 4 * width + j] = src[i];
  }
}

// One FP32 accumulator spans all columns. Send the final half, without
// stealing a low bit for signalling or summing rounded partial products.
template<int K, bool Local = false, int Rows = 128, int Columns = 128>
__global__ __launch_bounds__(128) void send_product(Quarter a) {
  extern __shared__ uint4 slab[];
  const int tile = blockIdx.x, col = blockIdx.y;
  const auto& d = a.d;
  Product<true, Rows, Columns> p{a.stripe, 4 * d.width, d.heads ? h(d.heads) : h(d.input),
                                 h(d.matrix), reinterpret_cast<unsigned*>(slab)};
  nano_tn::multiply<K, Rows, Columns, Rows / 2, Columns / 2, Rows == 64>(p, slab);
  __syncthreads();
  const Group& g = a.g;
  const Epoch next = g.here()->generation + 1;
  constexpr int Tile = Columns / 8;
  const int j = threadIdx.x % Tile;
#pragma unroll
  for (int r = threadIdx.x / Tile; r < Rows; r += 128 / Tile) {
    const int i = (tile * Rows + r) * Vectors + col * Tile + j;
    const uint4 v = slab[r * Tile + (j ^ (r & 4))];
    static_cast<uint4*>(d.partial)[i] = v;
    if constexpr (!Local) {
#pragma unroll
      for (int k = 1; k < 4; ++k) g.slot((g.rank + k) & 3, g.rank, next)[i] = v;
    }
  }
}

template<int Parts, class Batch = Round, bool Local = false>
__global__ void residual(Batch a) {
  const Group& g = a.g;
  const auto& d = a.d;
  const int row = blockIdx.x, tid = threadIdx.x;
  constexpr bool whole = std::is_same_v<Batch, Quarter>;
  const half* delta = h(d.partial);
  if constexpr (Local) {
    delta += row * Width;
  } else {
    __shared__ Epoch ready;
    if (!tid) ready = meet(g, a.gather, row, gridDim.x);
    __syncthreads();
    if (!ready) return;
    const int owner = whole ? row / a.stripe : row / 128 % 4;
    const int local = whole ? row % a.stripe : row / 512 * 128 + row % 128;
    if (owner != g.rank) delta = h(g.slot(g.rank, owner, ready));
    delta += local * Width;
  }
  half* x = h(d.wide) + row * 3 * Width;
  const half* routed = d.routed ? h(d.routed) + row * Width : nullptr;
  float keep[3], write[3], read[3];
#pragma unroll
  for (int s = 0; s < 3; ++s) {
    keep[s] = 1.f - .1f * sigmoid(-float(h(d.retention)[s]));
    write[s] = 2.f * sigmoid(float(h(d.write)[s]));
    read[s] = d.read ? sigmoid(float(h(d.read)[s])) : 0.f;
  }
  // Same sum tree as the short exchange. Reuse the unnormalized FP32
  // read, including all three half roundings at the residual boundary.
  constexpr int Stride = 8 * Parts;
  __shared__ float raw[Width], sums[Stride/32];
  float squares = 0;
#pragma unroll 4
  for (int j = tid; j < Width; j += Stride) {
    float y = float(delta[j]);
    if (routed) y += float(routed[j]);
    float z = 0;
#pragma unroll
    for (int s = 0; s < 3; ++s) {
      half& v = x[s * Width + j];
      // The whole-row writer rounds the retained term before the FMA.
      const half next = whole ? fmaf(y, write[s], keep[s] * float(v))
                              : keep[s] * float(v) + write[s] * y;
      v = next;
      z += read[s] * float(next);
    }
    raw[j] = z;
    squares += z * z;
  }
  if (!d.norm) return;
  const int lane = tid & 31;
  const float sum = warp_sum(squares);
  if (!lane) sums[tid / 32] = sum;
  __syncthreads();
  float scale = rsqrtf(warp_sum(lane < Stride/32 ? sums[lane] : 0.f) / Width + 1.e-5f);
  for (int j = tid; j < Width; j += Stride)
    h(d.output)[row * Width + j] = raw[j] * scale * float(h(d.norm)[j]);
}

// The only full-width broadcast between two mixers. The normalized
// quarter lives apart from the input, which peers may still be using.
struct Share {
  Group g;
  uint4 shape;
  const uint4* local;
  uint4* output;
  int vectors;
};

__global__ void give(Share a) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  const auto& g = a.g;
  const uint4 word = a.local[i];
  const Epoch next = g.here()->generation + 1;
  a.output[g.rank * a.vectors + i] = word;
#pragma unroll
  for (int k = 1; k < 4; ++k) g.slot((g.rank + k) & 3, g.rank, next)[i] = word;
}

__global__ void take(Share a) {
  __shared__ Epoch ready;
  const auto& g = a.g;
  if (!threadIdx.x) ready = meet(g, a.shape, blockIdx.x, gridDim.x);
  __syncthreads();
  if (!ready) return;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
#pragma unroll
  for (int k = 1; k < 4; ++k) {
    const int peer = (g.rank + k) & 3;
    a.output[peer * a.vectors + i] = g.slot(g.rank, peer, ready)[i];
  }
}

static Kernels projections(128 * 128 * int(sizeof(half)), project<8>, project<12>, project<16>,
                           send_product<1536>, send_product<4096>, send_product<12288>,
                           send_product<1536, true>, send_product<4096, true>, send_product<12288, true>);
static Kernels half_tiles(8 * (64 + 128) * int(sizeof(uint4)),
                          send_product<4096, true, 64>, send_product<12288, true, 64>);
static Kernels square_tiles(8 * (64 + 64) * int(sizeof(uint4)), send_product<12288, true, 64, 64>);
static Kernels brought(gather, residual<8>, residual<12>, residual<16>, send_heads, join_heads,
                       residual<12, Quarter>, residual<16, Quarter>,
                       residual<12, Quarter, true>, residual<16, Quarter, true>, give, take);

constexpr char Name[] = "state_nano_read_wide";

template<int Parts>
int run(Round a, void* queue) {
  const int tiles = (a.d.rows + 127) / 128;
  if (int rc = launch(Name, project<Parts>, dim3(tiles, Width / 128), 256, a, queue)) return rc;
  if (int rc = launch(Name, gather, a.stripe, Vectors, a, queue)) return rc;
  return launch(Name, residual<Parts, Round>, a.d.rows, 8 * Parts, a, queue);
}
}  // namespace honeypot::nano_wide

template<bool Local>
static int project_rows(const state_nano_read_rows_t* d, void* queue) {
  using namespace honeypot::nano_wide;
  using honeypot::launch;
  constexpr auto name = Local ? "state_nano_read_own" : "state_nano_read_rows";
  if (d->cards != 4 || d->rows < 512 || d->rows > 4096 || d->rows % 512 ||
      !!d->read != !!d->norm || !!d->output != !!d->norm)
    return honeypot::refuse(name, "expected TP4, 512-row tiles and matched read fields");
  if (d->heads ? (d->width != 384 && d->width != 1024) || d->routed
               : (d->width != 1024 && d->width != 3072))
    return honeypot::refuse(name, "expected mixer heads or local feed-forward rows");
  const int n = d->rows / 4;
  if (auto why = invalid(*d, size_t(n) * Width * sizeof(half))) return honeypot::refuse(name, why);
  const Group g = group(*d);
  const Quarter a{g, *d, described(g, {Job::Stage, d->rows, d->width, 4 * d->width, Local ? 6 : 4}),
                         described(g, {Job::Turn, d->rows, 4 * d->width, Width, d->heads ? 4 : 5}), n};
  if (d->heads) {
    int blocks = (n * (d->width / 8) + 255) / 256;
    if (int rc = launch(name, send_heads, dim3(blocks, 3), 256, a, queue)) return rc;
    if (int rc = launch(name, join_heads, n, 256, a, queue)) return rc;
  }
  auto product = d->width == 384 ? send_product<1536, Local> :
                 d->width == 1024 ? send_product<4096, Local> : send_product<12288, Local>;
  dim3 grid(n / 128, Width / 128);
  // A quarter of a 1024-row pass has just 48 full tiles. Give the
  // local feed-forward products more blocks without splitting any sum.
  if (Local && n == 256 && d->width == 3072) {
    grid = dim3(n / 64, Width / 64);
    product = send_product<12288, true, 64, 64>;
  } else if (Local && !d->heads && n == 1024) {
    grid = dim3(n / 64, Width / 128);
    product = d->width == 1024 ? send_product<4096, true, 64> : send_product<12288, true, 64>;
  }
  if (int rc = launch(name, product, grid, 128, a, queue)) return rc;
  const int count = Local ? n : d->rows;
  if (d->width == 384) return launch(name, residual<12, Quarter, Local>, count, 96, a, queue);
  return launch(name, residual<16, Quarter, Local>, count, 128, a, queue);
}

int32_t state_nano_read_rows(const state_nano_read_rows_t* d, void* queue) {
  return project_rows<false>(d, queue);
}

int32_t state_nano_read_own(const state_nano_read_own_t* d, void* queue) {
  const state_nano_read_rows_t a{
      d->rank, d->cards, d->stride, d->box0, d->box1, d->box2, d->box3,
      d->rows, d->width, d->input, d->matrix, d->heads, d->partial, d->wide,
      d->write, d->retention, d->routed, d->read, d->norm, d->output};
  return project_rows<true>(&a, queue);
}

int32_t state_nano_read_share(const state_nano_read_share_t* d, void* queue) {
  using namespace honeypot::nano_wide;
  constexpr char name[] = "state_nano_read_share";
  if (d->cards != 4 || d->rows < 512 || d->rows > 4096 || d->rows % 512)
    return honeypot::refuse(name, "requires TP4 with whole 512-row tiles");
  const int vectors = d->rows / 4 * Vectors;
  if (auto why = invalid(*d, size_t(vectors) * sizeof(uint4))) return honeypot::refuse(name, why);
  const auto g = group(*d);
  const Share a{g, described(g, {Job::Turn, d->rows, Width, Width, 6}),
                static_cast<const uint4*>(d->input), static_cast<uint4*>(d->output), vectors};
  if (int rc = honeypot::launch(name, give, vectors / 256, 256, a, queue)) return rc;
  return honeypot::launch(name, take, vectors / 256, 256, a, queue);
}

int32_t state_nano_read_wide(const state_nano_read_wide_t* d, void* queue) {
  using namespace honeypot::nano_wide;
  if (d->cards != 4 || d->streams != 3 || d->rows < 65 || d->rows > 4096 ||
      !!d->read != !!d->norm || !!d->output != !!d->norm)
    return honeypot::refuse(Name, "expected four cards, three streams and matched read fields");
  if (auto why = invalid(*d, size_t(d->rows) * Width * sizeof(half))) return honeypot::refuse(Name, why);
  const auto g = group(*d);
  const int stripe = (d->rows + 511) / 512 * 128;
  auto shape = [&](Job j) { return described(g, {j, d->rows, d->width, Width, 3}); };
  Round a{g, *d, shape(Job::Stage), shape(Job::Turn), stripe};
  if (d->width == 384) return run<12>(a, queue);
  if (d->width == 768) return run<8>(a, queue);
  if (d->width % 512) return honeypot::refuse(Name, "invalid width");
  return run<16>(a, queue);
}
