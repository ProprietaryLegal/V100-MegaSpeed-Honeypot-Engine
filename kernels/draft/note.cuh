// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include <math.h>

namespace honeypot::draft {

// Bit 32 marks a draft cut by the card's solo `worth` rule while keeping the word id in the low 17 bits.
constexpr uint64_t kDraftCutBit = 1ull << 32;

// Mark a draft cut by solo `worth`: keep its word id with bit 32 set unless a NaN/Inf certainty ended the line.
__device__ __forceinline__ int64_t mark_cut_draft(int64_t tok, bool bad, int64_t dead) {
  return bad ? dead : (tok | static_cast<int64_t>(kDraftCutBit));
}

// Pack one draft slot into report[9 + slot] (non-negative i32):
//   bit 30 = 1 (packed marker; 0 = legacy plain word id)
//   bits 18..30 = 12-bit quantized sigmoid(value) in 0..=4095
//   bit 17 = 1 if kept by solo `worth`, 0 if cut
//   bits 0..17 = word id (< vocab < 2^17)
// All-ones (`~0ull`) marks no guess (-1) or non-finite certainty (-2).
__device__ __forceinline__ int pack_draft_word(uint64_t id, float value, int vocab, int* report) {
  const bool none = id == ~0ull, number = isfinite(value);
  const bool cut = !none && ((id >> 32) == 1ull);
  const uint64_t tok = cut ? (id & 0xffffffffull) : id;
  if (none) return number ? -1 : -2;
  if (!number || tok >= static_cast<uint64_t>(vocab)) {
    atomicExch(report + 2, 0);
    return static_cast<int>(tok);
  }
  const float p = 1.f / (1.f + expf(-value));
  const unsigned q = min(4095u, static_cast<unsigned>(__float2uint_rn(p * 4095.f)));
  return static_cast<int>((1u << 30) | (q << 18) | (static_cast<unsigned>(!cut) << 17) | static_cast<unsigned>(tok));
}

// Write one chat's five packed draft words and raw confidences into its report.
// Called by `flash.cu:note` and by multi-chat chain kernels (same 5-argument interface as `old-decode`).
template <class TokenT>
__device__ __forceinline__ void write_chat_note(int* report, float* confidence, const TokenT* tokens, const float* trust, int vocab) {
#pragma unroll
  for (int i = 0; i < 5; ++i) {
    const float value = trust[i + 5];
    const uint64_t id = static_cast<uint64_t>(tokens[i]);
    report[9 + i] = pack_draft_word(id, value, vocab, report);
    if (confidence) confidence[i] = value;
  }
}

}  // namespace honeypot::draft
