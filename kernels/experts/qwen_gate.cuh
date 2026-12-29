// SPDX-License-Identifier: Apache-2.0
#pragma once

// One tile of up and gate together. Reuse the input load while keeping
// the two accumulators and the order of all eight partial sums.
__device__ __forceinline__ void pair_eight(Tile& even, Tile& odd, uint4 x, unsigned code, half2 by) {
  half2 a, b, c, d;
  values_of_panel(code, by, a, b, c, d);
  even.add_row_column(make_uint2(x.x, x.y), make_uint2(as_bits(a), as_bits(b)));
  odd.add_row_column(make_uint2(x.z, x.w), make_uint2(as_bits(c), as_bits(d)));
}
