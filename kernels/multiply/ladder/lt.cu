// SPDX-License-Identifier: Apache-2.0
// Standalone meter. The caller owns the buffers. The plan never allocates on a timed call. Build from here with CUDA 12.8:
// nvcc -std=c++20 -O3 -Wno-deprecated-gpu-targets -gencode arch=compute_70,code=sm_70 -Xcompiler=-fPIC -shared lt.cu -L$CUDA/lib64 -lcublasLt -Xlinker=-rpath,$CUDA/lib64 -o OUT/lt.so
#include "../expanded.cuh"
#include <cublasLt.h>
#include <memory>

namespace honeypot {
namespace {

template <typename T>
__global__ void finish_gate(const T* src, int rows, int slab, int columns, int start, float a, float b, half* out) {
  const int j = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
  if (j >= rows * slab) return;
  const int at = j + j / slab * slab;
  const auto one = [&](int i) { return silu(float(src[i]) * a) * (float(src[i + slab]) * b); };
  *reinterpret_cast<half2*>(out + (j / slab) * columns + start + j % slab) = __floats2half2_rn(one(at), one(at + 1));
}

template <typename T>
__global__ void finish_split(const T* src, int rows, int n, Parts parts) {
  const int j = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
  if (j >= rows * n) return;
  int col = j % n;
  const Part p = part_of(parts, col);
  *reinterpret_cast<half2*>(p.output + j / n * p.columns + col) =
      __floats2half2_rn(float(src[j]) * p.scale, float(src[j + 1]) * p.scale);
}

}  // namespace

struct Plan {
  cublasLtHandle_t handle{};
  cublasLtMatmulDescOpaque_t multiply{};
  cublasLtMatrixLayoutOpaque_t w{}, x{}, y{};
  cublasLtMatmulAlgo_t algo{};
  int rows, width, columns, n, kv;
  bool full;
  ~Plan() { if (handle) cublasLtDestroy(handle); }
};

#define REQUIRE(call) do { const auto rc = (call); if (rc != CUBLAS_STATUS_SUCCESS) { \
  std::snprintf(why, sizeof why, "%s failed, cuBLAS status %d", #call, int(rc)); return why; } } while (false)

}  // namespace honeypot

using namespace honeypot;

// kv = -1 for gate/up, 0 for a plain product, otherwise the K or V column count.
extern "C" const char* prepare(Plan** result, int rows, int width, int columns, int kv, int slabs, int tile, bool full) {
  if (rows < 1 || width % 128 || columns % 32 || slabs < 1 || columns % slabs || (columns / slabs) % 32 ||
      (kv != -1 && slabs != 1) || kv < -1 || (kv > 0 && kv % 32) || (full && !kv)) return "bad product";
  auto p = std::make_unique<Plan>();
  p->rows = rows;
  p->columns = columns;
  p->width = width;
  p->kv = kv;
  p->full = full;
  const int n = p->n = kv == -1 ? 2 * (columns / slabs) : kv ? 2 * (columns + kv) : columns;
  const auto type = full ? CUDA_R_32F : CUDA_R_16F;
  REQUIRE(cublasLtCreate(&p->handle));
  REQUIRE(cublasLtMatmulDescInit(&p->multiply, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  REQUIRE(cublasLtMatrixLayoutInit(&p->w, CUDA_R_16F, n, width, n));
  REQUIRE(cublasLtMatrixLayoutInit(&p->x, CUDA_R_16F, width, rows, width));
  REQUIRE(cublasLtMatrixLayoutInit(&p->y, type, n, rows, n));
  if (tile) {
    REQUIRE(cublasLtMatmulAlgoInit(p->handle, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16F, CUDA_R_16F, type, type, 21, &p->algo));
    const int split = 1;
    const uint32_t reduction = CUBLASLT_REDUCTION_SCHEME_NONE;
    REQUIRE(cublasLtMatmulAlgoConfigSetAttribute(&p->algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof tile));
    REQUIRE(cublasLtMatmulAlgoConfigSetAttribute(&p->algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &split, sizeof split));
    REQUIRE(cublasLtMatmulAlgoConfigSetAttribute(&p->algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &reduction, sizeof reduction));
  } else {
    cublasLtMatmulPreferenceOpaque_t pref{};
    REQUIRE(cublasLtMatmulPreferenceInit(&pref));
    const uint32_t mask = CUBLASLT_REDUCTION_SCHEME_NONE;
    REQUIRE(cublasLtMatmulPreferenceSetAttribute(&pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &mask, sizeof mask));
    cublasLtMatmulHeuristicResult_t choice{};
    int found = 0;
    REQUIRE(cublasLtMatmulAlgoGetHeuristic(p->handle, &p->multiply, &p->w, &p->x, &p->y, &p->y, &pref, 1, &choice, &found));
    if (found != 1 || choice.state != CUBLAS_STATUS_SUCCESS) return "no eligible cuBLASLt algorithm";
    p->algo = choice.algo;
  }
  cublasLtMatmulHeuristicResult_t check{};
  REQUIRE(cublasLtMatmulAlgoCheck(p->handle, &p->multiply, &p->w, &p->x, &p->y, &p->y, &p->algo, &check));
  if (check.state != CUBLAS_STATUS_SUCCESS || check.workspaceSize != 0) return "cuBLASLt plan needs workspace or is unsupported";
  *result = p.release();
  return nullptr;
}

extern "C" void close_plan(Plan* p) { delete p; }

extern "C" const char* product(Plan* p, cudaStream_t stream, const void* codes, const void* scales, const half* x,
                               half* expanded, void* temp, const float* by, half* a, half* b, half* k, half* v) {
  const int n = p->n, rows = p->rows, width = p->width;
  const bool gate = p->kv < 0;
  const int step = gate ? n / 2 : p->columns;
  const int apart = gate ? p->columns - step : 0;
  const float alpha = p->full ? 1.f : by[0] * Undone, beta = 0;
  void* y = p->kv ? temp : a;
  for (int start = 0; start < p->columns; start += step) {
    expand_nn<<<dim3((n + 127) / 128, width / 16), 128, 0, stream>>>({matrix(codes, scales, width), n, start, apart, expanded});
    if (auto e = cudaGetLastError()) return cudaGetErrorString(e);
    REQUIRE(cublasLtMatmul(p->handle, &p->multiply, &alpha, expanded, &p->w, x, &p->x, &beta, y, &p->y,
                          y, &p->y, &p->algo, nullptr, 0, stream));
    const auto finish = [&](auto* src) {
      const auto factor = [&](int j) { return p->full ? by[j] * Undone : 1.f; };
      if (gate) {
        finish_gate<<<(rows * step + 511) / 512, 256, 0, stream>>>(src, rows, step, p->columns, start, factor(0), factor(1), a);
      } else {
        const Parts parts{{a, p->columns, factor(0)}, {b, p->columns, factor(1)}, {k, p->kv, factor(2)}, {v, p->kv, factor(3)}};
        finish_split<<<(rows * n + 511) / 512, 256, 0, stream>>>(src, rows, n, parts);
      }
    };
    if (p->kv) {
      if (p->full) finish(static_cast<float*>(temp));
      else finish(static_cast<half*>(temp));
      if (auto e = cudaGetLastError()) return cudaGetErrorString(e);
    }
  }
  return nullptr;
}
