// SPDX-License-Identifier: Apache-2.0
// In column-major order Y = W X. All the columns of W form one expanded matrix.
// Scale once in FP32. Only a plain product can round directly into its destination.
#include "expanded.cuh"
#include "twelve.cuh"
#include "strips.cuh"
#include "../links/rows.cuh"
#include <cublasLt.h>

namespace honeypot {
namespace {

struct Gate {
  const float* sums;
  half* output;
  int rows, columns, first;
  float gate, up;
};

__global__ void finish(Gate d) {
  const int j = 2 * (blockIdx.x * blockDim.x + threadIdx.x), slab = d.columns / 3;
  if (j >= d.rows * slab) return;
  const int row = j / slab, at = j + row * slab;
  const auto one = [&](int i) { return silu(d.sums[i] * d.gate) * (d.sums[i + slab] * d.up); };
  *reinterpret_cast<half2*>(d.output + row * d.columns + d.first + j % slab) = __floats2half2_rn(one(at), one(at + 1));
}

struct Split {
  const float* sums;
  Parts parts;
  int rows, columns;
};

__global__ void separate(Split d) {
  const int j = 2 * (blockIdx.x * blockDim.x + threadIdx.x);
  if (j >= d.rows * d.columns) return;
  int c = j % d.columns;
  const Part part = part_of(d.parts, c);
  *reinterpret_cast<half2*>(part.output + j / d.columns * part.columns + c) =
      __floats2half2_rn(d.sums[j] * part.scale, d.sums[j + 1] * part.scale);
}

__global__ void open_twelve(twelve::Expansion d) {
  __shared__ twelve::Tile tile;
  twelve::read(d, tile, blockIdx.x * 32, blockIdx.y, threadIdx.x);
  __syncthreads();
  twelve::write(d, tile, blockIdx.x * 32, blockIdx.y, threadIdx.x);
}

struct Post {
  links::Group g;
  const float4* sums;
};

__global__ void post_twelve(Post d) {
  const int row = blockIdx.y, col = blockIdx.x * blockDim.x + threadIdx.x;
  const auto g = d.g;
  if (g.here()->fault) return;
  const auto [owner, at] = twelve::destination(g.cards, row, col);
  const auto generation = g.here()->generation;
  auto* dst = reinterpret_cast<float4*>(owner == g.rank ? g.slot(owner, g.peer(0), generation)
                                                         : g.slot(owner, g.rank, generation + 1));
  const auto* p = d.sums + (row * (links::Hidden / 8) + col) * 2;
  const float4 a = p[0], b = p[1];
  dst[at * 2] = make_float4(a.x, a.y, b.x, b.y);
  dst[at * 2 + 1] = make_float4(a.z, a.w, b.z, b.w);
}

struct Direct {
  strips::Product p;
  strips::Results dst;
  int rows;
};

template<int Tall>
__global__ __launch_bounds__(256, 2) void direct(Direct d) {
  __shared__ strips::Stage<Tall> stage;
  const int first = blockIdx.y * 8 * Tall;
  auto p = d.p;
  p.input += first * p.width;
  strips::run<Tall>(p, stage, strips::Alone{d.rows - first}, [] {}, [&](int row, int col, float2 v) {
    strips::store(d.dst, first + row, col, v);
  });
}

const Kernels kernels(expand_nn, finish, separate, open_twelve, post_twelve, direct<1>, direct<2>);

int go(const char* door, const strips::Product& p, const strips::Results& dst, int rows, void* queue) {
  const Direct args{p, dst, rows};
  return launch(door, rows <= 8 ? direct<1> : direct<2>, dim3(min(strips::Blocks, strips::tasks(p)), (rows + 15) / 16), 256, args, queue);
}

template<class Door>
int rows_of(const char* door, const Door& d, int n, const strips::Results& dst, void* queue) {
  if (!strips::valid(d)) return refuse(door, "incomplete fp12 strip or unit");
  return go(door, strips::product(d, n), dst, d.rows, queue);
}

#define LT(call) do { const auto status = (call); if (status != CUBLAS_STATUS_SUCCESS) { \
  std::snprintf(why, sizeof why, "%s: cuBLASLt error %d in %s", door, int(status), #call); return 1; } } while (false)

struct Layout {
  cublasLtMatrixLayoutOpaque_t w, x, y;

  int init(const char* door, int rows, int width, int columns, cudaDataType_t type) {
    LT(cublasLtMatrixLayoutInit(&w, CUDA_R_16F, columns, width, columns));
    LT(cublasLtMatrixLayoutInit(&x, CUDA_R_16F, width, rows, width));
    LT(cublasLtMatrixLayoutInit(&y, type, columns, rows, columns));
    return 0;
  }
};

// One runner thread per card. Only open prepares algorithms, with no split along K
// and no cuBLASLt workspace. Every row count uses the same summation order.
struct Products {
  cublasLtHandle_t handle{};
  cublasLtMatmulDescOpaque_t op{};
  cublasLtMatmulAlgo_t rounded{}, sums{};

  ~Products() { if (handle) cublasLtDestroy(handle); }

  int choose(const char* door, cudaDataType_t type, cublasLtMatmulAlgo_t& algorithm, int major) {
    Layout l;
    if (l.init(door, 128, 128, 256, type)) return 1;
    const uint32_t reduction = CUBLASLT_REDUCTION_SCHEME_NONE;
    if (major == 7) {
      // MEASURED Tesla V100-SXM2 185 W, 2026-12-29, four laps. The Volta NN tile used in the meter.
      LT(cublasLtMatmulAlgoInit(handle, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16F, CUDA_R_16F, type, type, 21, &algorithm));
      const int split = 1, tile = CUBLASLT_MATMUL_TILE_256x128;
      LT(cublasLtMatmulAlgoConfigSetAttribute(&algorithm, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof tile));
      LT(cublasLtMatmulAlgoConfigSetAttribute(&algorithm, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &split, sizeof split));
      LT(cublasLtMatmulAlgoConfigSetAttribute(&algorithm, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &reduction, sizeof reduction));
    } else {
      // The PTX number checks run on a later card, where algorithm numbers have other meanings.
      cublasLtMatmulPreferenceOpaque_t pref{};
      LT(cublasLtMatmulPreferenceInit(&pref));
      LT(cublasLtMatmulPreferenceSetAttribute(&pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &reduction, sizeof reduction));
      cublasLtMatmulHeuristicResult_t result{};
      int count = 0;
      LT(cublasLtMatmulAlgoGetHeuristic(handle, &op, &l.w, &l.x, &l.y, &l.y, &pref, 1, &result, &count));
      if (count != 1 || result.state != CUBLAS_STATUS_SUCCESS) return refuse(door, "cuBLASLt found no unsplit product");
      algorithm = result.algo;
    }
    cublasLtMatmulHeuristicResult_t checked{};
    LT(cublasLtMatmulAlgoCheck(handle, &op, &l.w, &l.x, &l.y, &l.y, &algorithm, &checked));
    if (checked.state != CUBLAS_STATUS_SUCCESS || checked.workspaceSize) return refuse(door, "cuBLASLt refused the product without workspace");
    return 0;
  }

  int run(const char* door, int rows, int width, int columns, const void* w, const void* x, float alpha,
          cudaDataType_t type, void* y, void* queue) {
    Layout l;
    if (l.init(door, rows, width, columns, type)) return 1;
    const float beta = 0;
    const auto* algorithm = type == CUDA_R_16F ? &rounded : &sums;
    LT(cublasLtMatmul(handle, &op, &alpha, w, &l.w, x, &l.x, &beta, y, &l.y, y, &l.y, algorithm,
                      nullptr, 0, static_cast<cudaStream_t>(queue)));
    return 0;
  }
};

thread_local Products products;

template <class Door>
int unpack(const char* name, const Door& d, int n, int first, int gap, void* queue) {
  if (d.parts < 4 || d.parts > 16 || d.parts % 4 || d.width % (d.parts * 32) ||
      n % 8 || first % 8 || gap % 8) return refuse(name, "incomplete fp12 strip or unit");
  const twelve::Expansion args{static_cast<const uint4*>(d.codes), static_cast<uint16_t*>(d.expanded),
                               d.width / d.parts, d.parts, n, first, gap, strips::eight(d)};
  return launch(name, open_twelve, dim3((n + 31) / 32, d.width / 128), 128, args, queue);
}

template <class Door>
int expand(const char* name, const Door& d, int n, int first, int gap, void* queue) {
  const Expand args{matrix(d.codes, d.scales, d.width), n, first, gap, static_cast<half*>(d.expanded)};
  return launch(name, expand_nn, dim3((n + 127) / 128, d.width / 16), 128, args, queue);
}

}  // namespace

int open_products(void* queue) {
  constexpr char door[] = "multiply_open";
  if (products.handle) return 0;
  int device, major;
  if (answer(door, cudaGetDevice(&device)) ||
      answer(door, cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device))) return 1;
  LT(cublasLtCreate(&products.handle));
  LT(cublasLtMatmulDescInit(&products.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  if (products.choose(door, CUDA_R_16F, products.rounded, major) ||
      products.choose(door, CUDA_R_32F, products.sums, major)) return 1;
  // Both library kernels must be resident before any queue waits for another card.
  constexpr int w = 256 * 128 * 2, x = 128 * 128 * 2, bytes = w + x + 256 * 128 * 4;
  uint8_t* buf;
  if (answer(door, cudaMalloc(&buf, bytes))) return 1;
  const int error = answer(door, cudaMemsetAsync(buf, 0, bytes, static_cast<cudaStream_t>(queue))) ||
      products.run(door, 128, 128, 256, buf, buf + w, 1, CUDA_R_16F, buf + w + x, queue) ||
      products.run(door, 128, 128, 256, buf, buf + w, 1, CUDA_R_32F, buf + w + x, queue);
  const auto freed = cudaFree(buf);
  return error ? error : answer(door, freed);
}
#undef LT
}  // namespace honeypot

using namespace honeypot;

int32_t multiply_twelve_rows(const multiply_twelve_rows_t* d, void* queue) {
  return rows_of("multiply_twelve_rows", *d, d->columns, strips::plain(*d), queue);
}

int32_t multiply_twelve_plain(const multiply_twelve_plain_t* d, void* queue) {
  constexpr char door[] = "multiply_twelve_plain";
  if (unpack(door, *d, d->columns, 0, 0, queue)) return 1;
  return products.run(door, d->rows, d->width, d->columns, d->expanded, d->input, d->scale, CUDA_R_16F, d->output, queue);
}

int32_t multiply_twelve_split(const multiply_twelve_split_t* d, void* queue) {
  constexpr char door[] = "multiply_twelve_split";
  if (d->columns % 8 || d->kv_columns % 8) return refuse(door, "incomplete fp12 attention strip");
  const int n = 2 * (d->columns + d->kv_columns);
  if (d->rows <= 80) return rows_of(door, *d, n, strips::split(*d), queue);
  if (unpack(door, *d, n, 0, 0, queue) ||
      products.run(door, d->rows, d->width, n, d->expanded, d->input, 1, CUDA_R_32F, d->sums, queue)) return 1;
  const Parts parts{{static_cast<half*>(d->q), d->columns, d->scale[0]},
                    {static_cast<half*>(d->gate), d->columns, d->scale[1]},
                    {static_cast<half*>(d->k), d->kv_columns, d->scale[2]},
                    {static_cast<half*>(d->v), d->kv_columns, d->scale[3]}};
  const Split args{static_cast<const float*>(d->sums), parts, d->rows, n};
  return launch(door, separate, (d->rows * n + 511) / 512, 256, args, queue);
}

int32_t multiply_twelve_silu(const multiply_twelve_silu_t* d, void* queue) {
  constexpr char door[] = "multiply_twelve_silu";
  if (d->columns % 24) return refuse(door, "each third must contain whole fp12 strips");
  if (d->rows <= 80) {
    if (!strips::valid(*d)) return refuse(door, "incomplete fp12 strip or unit");
    const strips::Results dst{{static_cast<half*>(d->output)}, {1.f}, d->columns, 0};
    return go(door, strips::gated(*d), dst, d->rows, queue);
  }
  const int slab = d->columns / 3;
  for (int first = 0; first < d->columns; first += slab) {
    if (unpack(door, *d, 2 * slab, first, d->columns - slab, queue) ||
        products.run(door, d->rows, d->width, 2 * slab, d->expanded, d->input, 1, CUDA_R_32F, d->sums, queue)) return 1;
    const Gate args{static_cast<const float*>(d->sums), static_cast<half*>(d->output), d->rows, d->columns, first,
                    d->scale[0], d->scale[1]};
    if (launch(door, finish, (d->rows * slab + 511) / 512, 256, args, queue)) return 1;
  }
  return 0;
}

int32_t multiply_twelve_deal(const multiply_twelve_deal_t* d, void* queue) {
  constexpr char door[] = "multiply_twelve_deal";
  if (const char* problem = links::invalid_rows(*d)) return refuse(door, problem);
  if (unpack(door, *d, links::Hidden, 0, 0, queue) ||
      products.run(door, d->rows, d->width, links::Hidden, d->expanded, d->input, d->scale, CUDA_R_32F, d->sums, queue)) return 1;
  const Post args{links::group(*d), static_cast<const float4*>(d->sums)};
  return launch(door, post_twelve, dim3(links::Hidden / (8 * 64), d->rows), 64, args, queue);
}

int32_t multiply_lt_plain(const multiply_lt_plain_t* d, void* queue) {
  constexpr char door[] = "multiply_lt_plain";
  if (const char* problem = wrong(d->width, d->columns)) return refuse(door, problem);
  if (expand(door, *d, d->columns, 0, 0, queue)) return 1;
  return products.run(door, d->rows, d->width, d->columns, d->expanded, d->input, d->scale * Undone, CUDA_R_16F, d->output, queue);
}

int32_t multiply_lt_split(const multiply_lt_split_t* d, void* queue) {
  constexpr char door[] = "multiply_lt_split";
  if (const char* problem = wrong(d->width, d->columns, d->kv_columns)) return refuse(door, problem);
  const int n = 2 * (d->columns + d->kv_columns);
  if (expand(door, *d, n, 0, 0, queue) ||
      products.run(door, d->rows, d->width, n, d->expanded, d->input, 1, CUDA_R_32F, d->sums, queue)) return 1;
  const Split args{static_cast<const float*>(d->sums), parts_of(*d), d->rows, n};
  return launch(door, separate, (d->rows * n + 511) / 512, 256, args, queue);
}

int32_t multiply_lt_silu(const multiply_lt_silu_t* d, void* queue) {
  constexpr char door[] = "multiply_lt_silu";
  if (const char* problem = wrong(d->width, d->columns)) return refuse(door, problem);
  if (d->columns % 96) return refuse(door, "each third must contain whole panels");
  const int slab = d->columns / 3;
  for (int first = 0; first < d->columns; first += slab) {
    if (expand(door, *d, 2 * slab, first, d->columns - slab, queue) ||
        products.run(door, d->rows, d->width, 2 * slab, d->expanded, d->input, 1, CUDA_R_32F, d->sums, queue)) return 1;
    const Gate args{static_cast<const float*>(d->sums), static_cast<half*>(d->output), d->rows, d->columns, first,
                    d->scale[0] * Undone, d->scale[1] * Undone};
    if (launch(door, finish, (d->rows * slab + 511) / 512, 256, args, queue)) return 1;
  }
  return 0;
}
