// SPDX-License-Identifier: Apache-2.0
//
// The pieces of a letter (letter.h). A block brings up to a thousand bytes of one piece, a word a thread, so that the card asks the host for all of them at once: one
// question to the host takes it more than a microsecond, however little it asks for.
#include "../common/door.hpp"
#include "letter.h"

namespace honeypot {
namespace {

constexpr int Threads = 256;

struct Piece {
  uint32_t* to;
  const uint32_t* from;
  uint32_t words;
  uint32_t block;  // the first of those that bring it
};

template <int Most>
struct Pieces {
  Piece piece[Most];
  int count;
};

template <int Most>
__global__ void letter(Pieces<Most> a) {
  int low = 0, high = a.count - 1;
  while (low < high) {  // the last piece whose first block is this one or stands before it
    const int middle = (low + high + 1) / 2;
    if (a.piece[middle].block <= blockIdx.x) low = middle;
    else high = middle - 1;
  }
  const uint32_t word = (blockIdx.x - a.piece[low].block) * Threads + threadIdx.x;
  if (word < a.piece[low].words) a.piece[low].to[word] = a.piece[low].from[word];
}

const Kernels listed(letter<16>, letter<48>, letter<ROUND_PIECES>);

// The driver takes 4 KiB with a launch at most, and every byte of them costs.
static_assert(sizeof(Pieces<ROUND_PIECES>) <= 4096);

template <int Most>
int32_t send(const round_piece_t* pieces, int32_t count, void* queue) {
  Pieces<Most> a{};
  uint64_t blocks = 0;
  for (int i = 0; i < count; ++i) {
    const round_piece_t& p = pieces[i];
    if (!p.to || !p.from || !p.words || (uintptr_t(p.to) | uintptr_t(p.from)) % 4) return refuse("round_letter", "a piece is no words of four bytes");
    a.piece[i] = {p.to, p.from, p.words, uint32_t(blocks)};
    blocks += (uint64_t(p.words) + Threads - 1) / Threads;
    if (blocks > 65535) return refuse("round_letter", "more than 64 MB");
  }
  a.count = count;
  return launch("round_letter", letter<Most>, dim3(uint32_t(blocks)), Threads, a, queue);
}

}  // namespace
}  // namespace honeypot

using namespace honeypot;

extern "C" int32_t round_letter(const round_piece_t* pieces, int32_t count, void* queue) {
  if (!pieces || count < 1 || count > ROUND_PIECES) return refuse("round_letter", "1 to 160 pieces go in one launch");
  return count <= 16 ? send<16>(pieces, count, queue) : count <= 48 ? send<48>(pieces, count, queue) : send<ROUND_PIECES>(pieces, count, queue);
}
