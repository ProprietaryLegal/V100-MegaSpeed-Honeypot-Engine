// SPDX-License-Identifier: Apache-2.0
// Qwen4's draft projections are column-sharded. While the sum is still in
// registers, send the same half pair to every rank. Only the next launch
// meets the other cards, after all the stores on this stream are out.
#include "exchange.cuh"
#include "../round/half_rows.cuh"
#include "../draft/qwen_pair.cuh"

namespace honeypot::links {
namespace {
struct Product : links_qwen_project_t {
  __device__ uint4 left(int r, int k) const {
    return static_cast<const uint4*>(input)[(r * width + k) / 8];
  }
  __device__ void store(int r, int c, float x, float y) const {
    const int pos = (r * columns + c) / 2;
    const half2 value = __floats2half2_rn(x, y);
    static_cast<half2*>(local)[pos] = value;
    const Group g = group(*this);
    const Epoch next = g.here()->generation + 1;
    for (int i = 0; i < g.cards - 1; ++i)
      reinterpret_cast<half2*>(g.slot(g.peer(i), g.rank, next))[pos] = value;
  }
};

__global__ void project_eight(Product d) {
  if (group(d).here()->fault) return;
  __shared__ project::Strip<false> strip;
  project::multiply<false>(d, blockIdx.x, threadIdx.x / 32, threadIdx.x % 32, strip);
}

template<int Width>
__global__ void project_sixteen(Product d) {
  if (group(d).here()->fault) return;
  __shared__ qwen::PairWarp room[4];
  qwen::pair<Width>(d, room);
}

struct Gather {
  links_qwen_project_t d;
  uint4 shape;
};

__global__ void gather_project(Gather work) {
  const auto& d = work.d;
  const Group g = group(d);
  __shared__ Epoch ready;
  if (!threadIdx.x) ready = meet(g, work.shape, blockIdx.x, gridDim.x);
  __syncthreads();
  if (!ready) return;
  const int id = static_cast<const int*>(d.order)[blockIdx.x];
  const int entries = d.rows * d.columns / d.stripe;
  if (unsigned(id) >= unsigned(entries * d.cards)) {
    if (!threadIdx.x) atomicCAS(&g.here()->fault, 0u, 8u + g.rank);
    return;
  }
  const int from = id / entries, n = d.stripe / 8;
  const auto* source = from == g.rank ? static_cast<const uint4*>(d.local) : g.slot(g.rank, from, ready);
  for (int i = threadIdx.x; i < n; i += blockDim.x)
    static_cast<uint4*>(d.output)[blockIdx.x * n + i] = source[(id % entries) * n + i];
}

const Kernels kernels(project_eight, project_sixteen<2048>, project_sixteen<6144>, gather_project);
}  // namespace
}  // namespace honeypot::links

int32_t links_qwen_project(const links_qwen_project_t* d, void* queue) {
  using namespace honeypot;
  using namespace honeypot::links;
  constexpr char Door[] = "links_qwen_project";
  if (const char* error = invalid(*d, size_t(d->rows) * d->columns * 2, 16)) return refuse(Door, error);
  const bool hidden = (d->width == 2048 || d->width == 6144) && d->columns == 2048 / d->cards &&
                      d->stripe == d->columns && d->pieces == d->rows * d->cards;
  const bool kvq = d->width == 2048 && d->columns == 512 + 2048 / d->cards &&
                   d->stripe == 256 && d->pieces == d->rows * 10;
  const bool gate = d->width == 2048 && d->columns == 12288 / d->cards &&
                    d->stripe == 6144 / d->cards && d->pieces == 2 * d->rows * d->cards;
  if (d->rows < 2 || !(hidden || kvq || gate)) return refuse(Door, "unexpected Qwen4 draft projection layout");
  auto kernel = d->rows <= 8 ? project_eight : d->width == 2048 ? project_sixteen<2048> : project_sixteen<6144>;
  if (int code = launch(Door, kernel, d->columns / 8, 128, Product{*d}, queue)) return code;
  // The high bit distinguishes this exchange from table's <= 2^24 words.
  const Shape shape{Job::Table, d->rows, d->width, d->columns, (1 << 27) | d->pieces};
  return launch(Door, gather_project, d->pieces, 128, Gather{*d, described(group(*d), shape)}, queue);
}
