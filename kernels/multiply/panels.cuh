// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2025-2026 1CatAI and contributors. Changed by PLI Labs.
// The panels and the gate's function are those of 1CatRT at 651a55f5cd (Apache-2.0): csrc/sm70/kernels/gemm/nvfp4_qpn2_sota.cu.
//
// A matrix in NVFP4 panels, and where what is multiplied goes. Panels: docs/formats.md.
#pragma once

#include "../common/door.hpp"
#include "../common/nvfp4.cuh"
#include "../common/tensor.cuh"
#include "../include/multiply_doors.h"

namespace honeypot {

constexpr int Panel = 32;  // columns

struct Matrix {
  const uint2* codes;     // [panel][stride / 16][32]: sixteen codes each
  const uint8_t* scales;  // [panel][stride / 16][32]
  const uint8_t* bases;   // [panel][32], or null. With them the scales can be told from the codes: docs/formats.md, "Bases"
  int width;              // so many values of each column
  int stride;             // from one column to the next: more than the width if only a share of a whole matrix is meant

  Matrix() = default;
  __host__ __device__ Matrix(const void* codes, const void* scales, int width, const void* bases = nullptr)
      : codes(static_cast<const uint2*>(codes)), scales(static_cast<const uint8_t*>(scales)), bases(static_cast<const uint8_t*>(bases)), width(width), stride(width) {}

  // The same from this panel on.
  __host__ __device__ Matrix from(int panel) const {
    Matrix m = *this;
    m.codes += size_t(panel) * (stride >> 4) * Panel;
    m.scales += size_t(panel) * (stride >> 4) * Panel;
    if (bases) m.bases += size_t(panel) * Panel;
    return m;
  }
};

// Panels beside each other that go to one place and have one global scale.
struct Part {
  half* output;
  int columns;
  float scale;
};

// Q, the gate, K and V, their panels behind each other. A plain matrix is a split one with nothing behind Q.
struct Parts {
  Part q, gate, k, v;
};

// The part that a column belongs to; `column` then counts from the part's first one.
__device__ __forceinline__ Part part_of(const Parts& parts, int& column) {
  if (column < parts.q.columns) return parts.q;
  column -= parts.q.columns;
  if (column < parts.gate.columns) return parts.gate;
  column -= parts.gate.columns;
  if (column < parts.k.columns) return parts.k;
  column -= parts.k.columns;
  return parts.v;
}

__device__ __forceinline__ float silu(float x) { return x / (1.f + expf(-x)); }

// What the doors of matrices ask for beyond doors.def; null if all is well.
inline const char* wrong(int width, int columns, int more_columns = 0) {
  if (width % 128) return "width is no multiple of 128";
  if (columns % Panel || more_columns % Panel) return "columns are no multiple of 32";
  return nullptr;
}

inline Matrix matrix(const void* codes, const void* scales, int width, const void* bases = nullptr) { return {codes, scales, width, bases}; }

template <class Door>
Parts parts_of(const Door& d) {
  return {{static_cast<half*>(d.q), d.columns, d.scale[0] * Undone},
          {static_cast<half*>(d.gate), d.columns, d.scale[1] * Undone},
          {static_cast<half*>(d.k), d.kv_columns, d.scale[2] * Undone},
          {static_cast<half*>(d.v), d.kv_columns, d.scale[3] * Undone}};
}

}  // namespace honeypot
