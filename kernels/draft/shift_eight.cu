// SPDX-License-Identifier: Apache-2.0
// A single block moves one plane. Read all accepted rows before writing
// any of them. The ninth 16-byte piece holds all four scale-offset pairs.
#include "shared.cuh"
#include "../common/ink_kv8.cuh"

namespace honeypot::drafting {
namespace {

__device__ __forceinline__ uint4* piece(const draft_shift_eight_t& d, int slot, int j) {
  const auto kind = int(blockIdx.x) < d.layers ? ink::kv8::Key : ink::kv8::Value;
  const int place = slot * d.kv_heads + j / 9;
  const auto byte = j % 9 == 8 ? ink::kv8::scales_at(place) : ink::kv8::codes_at(kind, place, j % 9);
  auto* plane = write<unsigned char>(d.pool) + size_t(blockIdx.x) * d.slots * d.kv_heads * 144;
  return reinterpret_cast<uint4*>(plane + byte);
}

__global__ void move_eight(draft_shift_eight_t d) {
  __shared__ uint4 saved[64 * 2 * 9];
  const int row = d.kv_heads * 9;
  for (int i = threadIdx.x; i < d.rows * row; i += blockDim.x) {
    const int from = index_of(d.source, i / row);
    if (unsigned(from) < unsigned(d.slots)) saved[i] = *piece(d, from, i % row);
  }
  __syncthreads();
  for (int i = threadIdx.x; i < d.rows * row; i += blockDim.x) {
    const int from = index_of(d.source, i / row), to = index_of(d.to, i / row);
    if (from != to && unsigned(from) < unsigned(d.slots) && unsigned(to) < unsigned(d.slots))
      *piece(d, to, i % row) = saved[i];
  }
}

const Kernels kernels(move_eight);

}  // namespace
}  // namespace honeypot::drafting

int32_t draft_shift_eight(const draft_shift_eight_t* d, void* queue) {
  using namespace honeypot;
  if (d->rows < 1 || d->rows > 64 || d->layers < 1 || d->layers > 52 || d->slots < 16 ||
      d->slots > 67108848 || d->slots % 16 || d->kv_heads < 1 || d->kv_heads > 2)
    return refuse("draft_shift_eight", "expected up to 64 accepted rows, one or two KV heads and whole pages");
  return launch("draft_shift_eight", drafting::move_eight, 2 * d->layers, 256, *d, queue);
}
