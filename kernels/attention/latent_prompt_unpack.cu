// SPDX-License-Identifier: Apache-2.0
// VLLM_V41_UNPACK16: a resident packed matrix (Q5_K or 8 bits) to row-major FP16 in one pass, or two side by side.
//
// The planes lie as gguf_dense_segments_sm70.cuh reads them: tiles of 32 columns, in a tile groups of 128 rows, in a
// group four steps of 32 rows; a column has a lane of 16 bytes: a step's codes (8 bits: two such), the group's four
// high-bit words and its four scale words. The values are those of segment_native_restore and
// gguf_affine_dequant_kernel, which did this through card memory: (1024 + q) - 1024, times scale plus minimum, FP16.
//
// A thread makes two neighbouring columns of a group, so a warp writes whole lines of 128 bytes.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include "../common/door.hpp"
#include "../include/attention_doors.h"

// PLI Labs' twelve-card build e1bc3acc3a2a355b, v41unpack16. Use four warps and contiguous
// output for the planes produced by pack. No host scratch or workspace.
namespace {
struct Bank {
  const uint4 *codes, *high, *scale;
  int64_t n;  // columns
};
struct Args {
  half* out;
  int64_t ld;  // FP16 words from one row of out to the next
  Bank bank[2];
  int64_t k, bits;
};

constexpr uint32_t Low = 0x5410, High = 0x7632;  // the low, the high halves of two words, side by side
constexpr uint32_t Magic = 0x64006400;           // 1024 twice in FP16: its mantissa takes a code as it is

__device__ __forceinline__ uint32_t word(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
__device__ __forceinline__ half2 both(uint32_t v) { return __halves2half2(__ushort_as_half(uint16_t(v)), __ushort_as_half(uint16_t(v >> 16))); }

struct Column2 {  // where two neighbouring columns stand and how their next row is written
  half* at;
  int64_t ld;
  half2 scale, minimum;
  __device__ __forceinline__ void put(uint32_t codes) {
    *reinterpret_cast<half2*>(at) = __hfma2(__hsub2(both(codes | Magic), both(Magic)), scale, minimum);
    at += ld;
  }
};

template <int Bits>
__global__ void unpack16(Args a) {
  const int first = a.bank[0].n / 32, tiles = first + a.bank[1].n / 32, pairs = (tiles + 1) / 2, groups = a.k / 128;
  const int unit = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (unit >= pairs * groups) return;
  const int g = unit / pairs, column = unit % pairs * 32 + threadIdx.x % 32, tile = column / 16, c = column % 16 * 2;
  if (tile >= tiles) return;
  const bool second = tile >= first;
  const Bank b = {second ? a.bank[1].codes : a.bank[0].codes, second ? a.bank[1].high : a.bank[0].high,
                  second ? a.bank[1].scale : a.bank[0].scale, 0};  // an index would put the arguments on the stack
  const int64_t group = int64_t(second ? tile - first : tile) * groups + g;
  const int lane = (c & 3) | c >> 3 << 2 | (c & 4) << 2;  // its neighbour's is the next one
  const uint4 sa = __ldcs(b.scale + group * 32 + lane), sb = __ldcs(b.scale + group * 32 + lane + 1);
  uint4 ha = {}, hb = {};
  if (Bits == 5) ha = __ldcs(b.high + group * 32 + lane), hb = __ldcs(b.high + group * 32 + lane + 1);
  Column2 to = {a.out + int64_t(g) * 128 * a.ld + tile * 32 + c, a.ld};
  constexpr int Parts = Bits == 8 ? 2 : 1;
  for (int step = 0; step < 4; ++step) {
    to.scale = both(__byte_perm(word(sa, step), word(sb, step), Low));
    to.minimum = Bits == 5 ? both(__byte_perm(word(sa, step), word(sb, step), High))
                           : __hmul2(to.scale, both(0xd800d800));  // -128 twice
    const uint32_t even = __byte_perm(word(ha, step), word(hb, step), Low), odd = __byte_perm(word(ha, step), word(hb, step), High);
#pragma unroll
    for (int part = 0; part < Parts; ++part) {
      const uint4* from = b.codes + ((group * 4 + step) * Parts + part) * 32 + lane;
      const uint4 ca = __ldcs(from), cb = __ldcs(from + 1);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint32_t x = word(ca, i) ^ (Bits == 8 ? 0x80808080 : 0), y = word(cb, i) ^ (Bits == 8 ? 0x80808080 : 0);
        const uint32_t low = __byte_perm(x, y, Low), high = __byte_perm(x, y, High);
        if (Bits == 8) {  // rows in the order of the bytes
          to.put(low & 0x00ff00ff), to.put(low >> 8 & 0x00ff00ff), to.put(high & 0x00ff00ff), to.put(high >> 8 & 0x00ff00ff);
        } else {  // the low half of a word has the codes of four even rows, the high half those of the odd ones between
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int bit = i * 4 + j;
            to.put((low >> 4 * j & 0x000f000f) | ((bit < 4 ? even << (4 - bit) : even >> (bit - 4)) & 0x00100010));
            to.put((high >> 4 * j & 0x000f000f) | ((bit < 4 ? odd << (4 - bit) : odd >> (bit - 4)) & 0x00100010));
          }
        }
      }
    }
  }
}
honeypot::Kernels brought(unpack16<5>, unpack16<8>);

Bank bank(const void* codes, const void* high, const void* scale, int n) {
  return {static_cast<const uint4*>(codes), static_cast<const uint4*>(high), static_cast<const uint4*>(scale), n};
}

template <int Bits>
int32_t unpack(const char* name, void* out, int k, Bank first, Bank second, void* q) {
  Args a{static_cast<half*>(out), first.n + second.n, {first, second}, k, Bits};
  const int units = (a.ld / 32 + 1) / 2 * (k / 128);
  return honeypot::launch(name, unpack16<Bits>, (units + 3) / 4, 128, a, q);
}
}  // namespace

int32_t attention_latent_prompt8(const attention_latent_prompt8_t* a, void* q) {
  return unpack<8>(__func__, a->output, 5120, bank(a->codes0, nullptr, a->scale0, 1280), bank(a->codes1, nullptr, a->scale1, 512), q);
}

int32_t attention_latent_prompt5(const attention_latent_prompt5_t* a, void* q) {
  const bool both = a->parts == 2;
  if (a->width % 128 || a->columns % 32 || bool(a->codes1) != both || bool(a->high1) != both || bool(a->scale1) != both)
    return honeypot::refuse(__func__, "expected whole 128 by 32 tiles and one complete plane set per part");
  return unpack<5>(__func__, a->output, a->width, bank(a->codes0, a->high0, a->scale0, a->columns),
                   bank(a->codes1, a->high1, a->scale1, both ? a->columns : 0), q);
}
