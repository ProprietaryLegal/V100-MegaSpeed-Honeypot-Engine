// SPDX-License-Identifier: Apache-2.0
#pragma once

// CRC32C of the same consecutive bytes as pack::Crc32c. For independent
// chunks A,B (only the first starts at ~0), crc(AB) = advance(crc(A),
// length(B)) xor crc(B). Combine equal powers of two in parallel. Undo
// trailing zeros once, even for an odd quarter of a mirror row.
namespace honeypot::rails {

constexpr unsigned step(unsigned x) {
  return (x >> 1) ^ (0x82f63b78u & -(x & 1));
}

struct Matrix {
  unsigned column[32]{};
  constexpr unsigned apply(unsigned x) const {
    unsigned y = 0;
    for (unsigned i = 0; x; x >>= 1, ++i)
      if (x & 1) y ^= column[i];
    return y;
  }
};

struct Shift {
  unsigned table[8][16]{};
  constexpr void build(const Matrix& m) {
    for (int i = 0; i < 8; ++i)
      for (unsigned j = 1; j < 16; ++j)
        table[i][j] = m.apply(j << (4 * i));
  }
};

struct Maps {
  Shift plus[28]{}, minus[28]{};
  unsigned byte[256]{};
  constexpr Maps() {
    Matrix f{}, b{};
    for (unsigned i = 0; i < 32; ++i) {
      unsigned x = 1u << i, y = x;
      for (int bit = 0; bit < 8; ++bit) {
        x = step(x);
        const unsigned low = y >> 31;
        y = ((y ^ (0x82f63b78u & -low)) << 1) | low;
      }
      f.column[i] = x;
      b.column[i] = y;
    }
    for (unsigned i = 0; i < 256; ++i) byte[i] = f.apply(i);
    for (int k = 0; k < 28; ++k) {
      plus[k].build(f);
      minus[k].build(b);
      const Matrix old = f, back = b;
      for (int i = 0; i < 32; ++i) {
        f.column[i] = old.apply(old.column[i]);
        b.column[i] = back.apply(back.column[i]);
      }
    }
  }
};

__device__ const Maps maps{};

__device__ __forceinline__ unsigned shift(unsigned x, const Shift& m) {
  unsigned out = 0;
#pragma unroll
  for (int k = 0; k < 8; ++k) out ^= m.table[k][(x >> (4 * k)) & 15];
  return out;
}

__device__ __forceinline__ unsigned word(unsigned crc, unsigned x) {
  crc ^= x;
#pragma unroll
  for (int i = 0; i < 4; ++i) crc = maps.byte[crc & 255] ^ (crc >> 8);
  return crc;
}

// 256 threads. The result belongs to thread zero.
__device__ __forceinline__ unsigned combine(unsigned x, int power) {
  __shared__ unsigned warps[8];
  const unsigned lane = threadIdx.x & 31;
#pragma unroll
  for (int k = 0; k < 5; ++k) {
    const unsigned right = __shfl_down_sync(0xffffffff, x, 1 << k);
    if (!(lane & ((2 << k) - 1))) x = shift(x, maps.plus[power + k]) ^ right;
  }
  if (!lane) warps[threadIdx.x >> 5] = x;
  __syncthreads();
  if (threadIdx.x < 32) {
    x = warps[lane & 7];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const unsigned right = __shfl_down_sync(0xffffffff, x, 1 << k);
      if (!(lane & ((2 << k) - 1))) x = shift(x, maps.plus[power + 5 + k]) ^ right;
    }
  }
  return x;
}

__device__ __forceinline__ unsigned finish(unsigned crc, unsigned padding) {
  for (unsigned k = 0; padding; padding >>= 1, ++k)
    if (padding & 1) crc = shift(crc, maps.minus[k]);
  return ~crc;
}

} // namespace honeypot::rails
