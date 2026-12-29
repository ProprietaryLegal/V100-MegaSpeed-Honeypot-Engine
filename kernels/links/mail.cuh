// SPDX-License-Identifier: Apache-2.0
// Sums from card to card without a meeting: every word says in its lowest bit whether it has come.
//
// Each card has a mail. In its head stands for each row how often it was sent; all cards count the same, because all do
// the same launches. The count says in which of two banks the row lies, and what its words end with: the other bit than
// the words that lay there the time before. So a reader takes a word as soon as it is there, and no fence and no stamp
// is needed, which cost more than the numbers. Two banks are enough: a card sends a row again only after it has read
// what its neighbours sent, and they sent that after they had read the bank that is written over now.
//
// A word is two halves: the links are full with 8 rows already. The bit is cut off before anything is added, and a card
// takes its own share from its own mail like the others. So no result depends on how often was sent, and all cards add
// the same numbers.
#pragma once

#include "exchange.cuh"

namespace honeypot::links {

// A row is read in 26 pieces, a warp each. What the head of a mail holds for a row: how often it was sent, a count for every piece and
// every reader of it, all equal between two programs, because only one warp reads and raises each of them: `turn` for who reads the piece in
// its own row, `again` for who reads it beside the row behind it. Then what the pieces of a norm add up, see row_sum. In the head of the first row
// blocks of one program meet that need what others make, see next.cuh.
constexpr int RowWidth = 6656, RowPieces = 26, PieceWidth = 256;
struct Meeting {
  unsigned done, seen;  // zero between two programs
};
struct MailHead {
  unsigned turn[RowPieces];
  Meeting rows, more;
  unsigned spare[2], again[32];
  Epoch sum[2][32];
};
static_assert(sizeof(MailHead) == 768 && RowPieces * PieceWidth == RowWidth);

struct Mail {
  Box* box;  // of this card; a fault is written there
  int rank, cards, most, words;  // rows, and the words of a row: two columns each
  char *zero, *one, *two, *three;

  __device__ __forceinline__ char* at(int card) const { return card < 2 ? (card == 0 ? zero : one) : (card == 2 ? two : three); }
  __device__ __forceinline__ MailHead& head(int row) const { return reinterpret_cast<MailHead*>(at(rank))[row]; }

  // Where card `from` puts a row for card `to`.
  __device__ __forceinline__ unsigned* row(int to, int from, int row, unsigned turn) const {
    const int bank = int(turn & 1) * cards + from;
    return reinterpret_cast<unsigned*>(at(to) + most * sizeof(MailHead)) + (size_t(bank) * most + row) * words;
  }
};

// What the words of this turn end with. The memory is all zeros at first.
__device__ __forceinline__ unsigned mark(unsigned turn) { return ~(turn >> 1) & 1; }

// Two columns as halves. The first is rounded to a bit less, for the mark.
__device__ __forceinline__ unsigned pack(float even, float odd) {
  const float less = __uint_as_float((__float_as_uint(even) + 0x2000u) & ~0x3fffu);
  return as_bits(__floats2half2_rn(less, odd)) & ~1u;
}

template <class Door>
Mail mail_of(const Door& d) {
  return {static_cast<Box*>(d.state), d.rank, d.cards, d.most, d.columns / 2, static_cast<char*>(d.mail0), static_cast<char*>(d.mail1),
          static_cast<char*>(d.mail2), static_cast<char*>(d.mail3)};
}

template <class Door>
const char* wrong_mail(const Door& d, int rows) {
  if ((d.cards != 2 && d.cards != 4) || d.rank < 0 || d.rank >= d.cards) return "need two or four cards and a rank among them";
  if (rows > d.most) return "more rows than a mail has room for";
  const void* mails[] = {d.mail0, d.mail1, d.mail2, d.mail3};
  for (int i = 0; i < 4; ++i) {
    if ((i < d.cards) != (mails[i] != nullptr) || uintptr_t(mails[i]) % 16) return "missing, extra or misaligned mail";
    for (int j = 0; j < i && i < d.cards; ++j)
      if (mails[i] == mails[j]) return "two cards share a mail";
  }
  return nullptr;
}

// A thread has two fours of its piece, 32 fours apart, so that what a warp reads at a time are whole lines: past the first
// cache a processor gets no more than 32 bytes a cycle.
__device__ __forceinline__ int first_four(int piece) { return piece * 64 + (threadIdx.x & 31); }
constexpr int NextFour = 32;

__device__ __forceinline__ uint2 now(const unsigned* at) {
  uint2 v;
  asm volatile("ld.relaxed.sys.global.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(at) : "memory");
  return v;
}

constexpr Epoch Patience = 100000000, Unease = 50000;  // ns

// A number that only this card's blocks write.
__device__ __forceinline__ unsigned now_here(const unsigned* at) {
  unsigned v;
  asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(at) : "memory");
  return v;
}

// The sum of one word over all cards, without the marks.
template <int Cards, class Of>
__device__ __forceinline__ uint32_t total(const Of& of) {
  float2 sum = as_floats(of(0) & ~1u);
#pragma unroll
  for (int k = 1; k < Cards; ++k) {
    const float2 more = as_floats(of(k) & ~1u);
    sum.x += more.x;
    sum.y += more.y;
  }
  return as_bits(__floats2half2_rn(sum.x, sum.y));
}

// Looks for the words of every card until all are there, at most 100 ms; then the box says who was missing, and what comes out is of no use
// to anybody. Whoever is missing is looked for again at once, all of them together: one look takes as long as eight.
template <int Cards, class Look, class There>
__device__ __forceinline__ void wait_for_all(const Mail& m, const Look& look, const There& there) {
  bool missing[Cards];
#pragma unroll
  for (int k = 0; k < Cards; ++k) missing[k] = true;
  Epoch start = 0;
  while (true) {
#pragma unroll
    for (int k = 0; k < Cards; ++k)
      if (missing[k]) look(k);
    bool any = false;
#pragma unroll
    for (int k = 0; k < Cards; ++k) {
      missing[k] = !there(k);
      any |= missing[k];
    }
    if (!any) return;
    if (!start) start = nanos();
    const Epoch waited = nanos() - start;
    if (waited >= Patience) {
#pragma unroll
      for (int k = 0; k < Cards; ++k)
        if (missing[k]) m.box->fault = 4u + k;
      return;
    }
    if (waited >= Unease && now_here(&m.box->fault)) return;  // in a walk (kernels/round) more of them come behind one that was in vain
  }
}

// `Words` words of one row over all cards, which this thread knows by their numbers: added in the order of the ranks, rounded once.
template <int Cards, int Words>
__device__ __forceinline__ void words_of_all(const Mail& m, int row, const int (&word)[Words], unsigned turn, uint32_t (&sums)[Words]) {
  const unsigned end = mark(turn);
  unsigned got[Cards][Words] = {};  // with a value in every case, see rows_of_all()
  wait_for_all<Cards>(
      m,
      [&](int k) {
#pragma unroll
        for (int i = 0; i < Words; ++i)
          asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(got[k][i]) : "l"(m.row(m.rank, k, row, turn) + word[i]) : "memory");
      },
      [&](int k) {
        unsigned other = 0;
#pragma unroll
        for (int i = 0; i < Words; ++i) other |= got[k][i] ^ end;
        return !(other & 1);
      });
#pragma unroll
  for (int i = 0; i < Words; ++i) sums[i] = total<Cards>([&](int k) { return got[k][i]; });
}

// This thread's eight sums of a piece of a row: two fours of halves. Every thread of the warp calls it.
template <int Cards>
__device__ __forceinline__ uint4 row_of_all(const Mail& m, int row, int piece, unsigned turn) {
  const unsigned end = mark(turn);
  uint2 lo[Cards] = {}, hi[Cards] = {};  // with a value in every case: in a walk (kernels/round) they would count as in use through all other steps
  wait_for_all<Cards>(
      m,
      [&](int k) {
        const unsigned* from = m.row(m.rank, k, row, turn) + 2 * first_four(piece);
        lo[k] = now(from);
        hi[k] = now(from + 2 * NextFour);
      },
      [&](int k) { return !((((lo[k].x ^ end) | (lo[k].y ^ end)) | ((hi[k].x ^ end) | (hi[k].y ^ end))) & 1); });
  return make_uint4(total<Cards>([&](int k) { return lo[k].x; }), total<Cards>([&](int k) { return lo[k].y; }),
                    total<Cards>([&](int k) { return hi[k].x; }), total<Cards>([&](int k) { return hi[k].y; }));
}

}  // namespace honeypot::links
