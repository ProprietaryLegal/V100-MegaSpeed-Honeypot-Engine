// SPDX-License-Identifier: Apache-2.0
// The first blocks send every piece. Later blocks read those pieces in rank order.
// A row owns its turns. Narrow and wide mail use disjoint storage.
#include "next.cuh"
#include "../include/links_doors.h"
#include "../multiply/half_tiles.cuh"
#include "nano_mail.cuh"

namespace honeypot::links {
namespace {
using rows::h;
using namespace nano;

template <bool Send>
struct Product {
  Mail mail;
  int rows, width;
  const half *input, *matrix;
  half* output;
  static constexpr int columns = 3072;
  __device__ uint4 left(int r, int k) const { return dense::eight(input + r * width + k); }
  __device__ uint4 right(int c, int k) const { return dense::eight(matrix + c * width + k); }
  __device__ void store(int r, int c, float x, float y) const {
    if constexpr (Send) post(mail, r, c, x, y);
    else *reinterpret_cast<half2*>(output + r * columns + c) = __floats2half2_rn(x, y);
  }
};

template <bool Many, int Parts, bool Send>
__device__ __forceinline__ void project(Product<Send> a, int block) {
  constexpr int n = Many ? 128 : 8;
  constexpr int across = 3072 / n;
  int first = block / across * n, col = block % across * n;
  if constexpr (Many) dense::many_tile<Product<Send>, Parts>(a, first, col);
  else dense::few_tile<Product<Send>, Parts>(a, first, col);
}

template <class Door>
struct Work { Mail mail; Door door; int count; };

template <bool Many, int Parts>
__global__ void wide(Work<links_nano_wide_t> work) {
  const auto& m = work.mail;
  const auto& a = work.door;
  const int blocks = work.count;
  const int r = int(blockIdx.x) - blocks;
  if (r < 0) {
    project<Many, Parts>(Product<true>{m, a.rows, a.width, h(a.input), h(a.matrix), nullptr}, blockIdx.x);
    return;
  }
  __shared__ __align__(16) half update[3072];
  residual<Many, Parts>(m, a, r, update);
}

template <bool Many>
__global__ void latent(Work<links_nano_latent_t> work) {
  const auto& m = work.mail;
  const auto& a = work.door;
  const int blocks = work.count;
  const int r = blockIdx.x;
  if (r < a.rows) {
    const half* src = h(a.input) + r * 768;
    for (int j = 2 * threadIdx.x; j < 768; j += 2 * blockDim.x) post(m, r, j, float(src[j]), float(src[j + 1]));
    return;
  }
  Meeting& meeting = m.head(0).rows;
  if (r < a.rows * 2) {
    const int row = r - a.rows;
    __shared__ __align__(16) half values[768];
    normalize_latent(m, a, row, values);
    block_done(meeting);
    return;
  }
  __shared__ int go;
  if (!threadIdx.x) go = all_done(m, meeting, a.rows, blocks);
  __syncthreads();
  if (go) {
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    project<Many, 8>(Product<false>{m, a.rows, 768, h(a.mid), h(a.matrix), h(a.output)}, r - 2 * a.rows);
  }
}
Kernels brought(wide<false, 8>, wide<false, 12>, wide<false, 16>, wide<true, 8>, wide<true, 12>, wide<true, 16>,
                latent<false>, latent<true>);

template <int Parts>
int32_t start_wide(const links_nano_wide_t& d, void* queue) {
  int n = d.rows > 32 ? 128 : 8, blocks = (d.rows + n - 1) / n * (3072 / n);
  return launch("links_nano_wide", n == 128 ? wide<true, Parts> : wide<false, Parts>,
                blocks + d.rows, n == 128 ? 256 : 8 * Parts, Work<links_nano_wide_t>{mail_of(d), d, blocks}, queue);
}
}  // namespace
}  // namespace honeypot::links

int32_t links_nano_wide(const links_nano_wide_t* d, void* queue) {
  using namespace honeypot::links;
  if (auto why = wrong_mail(*d, d->rows)) return honeypot::refuse("links_nano_wide", why);
  bool triple = d->streams == 3;
  if ((!triple && d->streams != 1) || !!d->write != triple || !!d->retention != triple ||
      !!d->norm != !!d->output || !!d->read != (triple && d->norm))
    return honeypot::refuse("links_nano_wide", "inconsistent residual or read fields");
  if (d->width == 384) return start_wide<12>(*d, queue);
  if (d->width == 768) return start_wide<8>(*d, queue);
  if (d->width % 512) return honeypot::refuse("links_nano_wide", "invalid projection width");
  return start_wide<16>(*d, queue);
}

int32_t links_nano_latent(const links_nano_latent_t* d, void* queue) {
  using namespace honeypot::links;
  if (auto why = wrong_mail(*d, d->rows)) return honeypot::refuse("links_nano_latent", why);
  int n = d->rows > 32 ? 128 : 8, blocks = (d->rows + n - 1) / n * (3072 / n);
  return honeypot::launch("links_nano_latent", n == 128 ? latent<true> : latent<false>,
                          blocks + 2 * d->rows, n == 128 ? 256 : 64, Work<links_nano_latent_t>{mail_of(*d), *d, blocks}, queue);
}
