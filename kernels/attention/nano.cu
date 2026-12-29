// SPDX-License-Identifier: Apache-2.0
#include "nano_search.cuh"

namespace {
using namespace honeypot::rows;
using namespace honeypot::nano::attention;
using namespace honeypot::nano::search;

__global__ void prepare(attention_index_keys_t a) { prepare_row(a, blockIdx.x); }

__global__ void __launch_bounds__(Threads) select_keys(attention_sparse_mqa_t a) {
  __shared__ Pool pool;
  int r = blockIdx.x, slot = ints(a.where_at)[r * 2], count = ints(a.where_at)[r * 2 + 1] + 1;
  int* dest = ints(a.picked) + r * K;
  if (slot < 0) return;
  if (count <= K) {
    for (int j = threadIdx.x; j < K; j += Threads) dest[j] = j < count ? j : -1;
    return;
  }
  float* saved = f(a.scores) + r * K;
  // Any position discarded by a prefix already has K better predecessors.
  for (int start = 0; start < count;) {
    int kept = start ? K : 0;
    int n = min(8192, count - start + kept);
    for (int i = threadIdx.x; i < kept; i += Threads) {
      pool.prior[i] = dest[i];
      pool.at(i) = ordered(saved[i]);
    }
    const Index index(a, r);
    for (int j = kept + threadIdx.x / 32; j < n; j += Threads / 32) {
      unsigned key = index.key(lookup(a, slot, start + j - kept) + 512);
      if (!lane()) pool.at(j) = key;
    }
    __syncthreads();
    pool.cut(n);
    pool.keep(n, kept, start, dest, saved);
    start += n - kept;
  }
}

template <int Heads>
__global__ void attend(attention_sparse_mqa_t a) {
  __shared__ float scratch[Heads * 8 * 258];
  attend_row<Heads>(a, blockIdx.x, scratch);
}

honeypot::Kernels brought(prepare, select_keys, attend<1>, attend<2>,
                          regions::held<false>);
}  // namespace

int32_t attention_index_keys(const attention_index_keys_t* d, void* queue) {
  return honeypot::launch("attention_index_keys", prepare, d->rows, 256, *d, queue);
}
int32_t attention_sparse_mqa(const attention_sparse_mqa_t* d, void* queue) {
  // The launch plan knows the table stride. Actual lengths are on
  // device and can differ even between neighbouring rows.
  int code = d->rows <= 64 && d->pages > 256
      ? regions::select<false>(*d, queue)
      : honeypot::launch("attention_sparse_mqa", select_keys, d->rows, Threads, *d, queue);
  if (code) return code;
  if (d->rows >= 64 && !(d->heads & 1))
    return honeypot::launch("attention_sparse_mqa", attend<2>, d->rows * d->heads / 2, 256, *d, queue);
  return honeypot::launch("attention_sparse_mqa", attend<1>, d->rows * d->heads, 256, *d, queue);
}
