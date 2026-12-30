// SPDX-License-Identifier: Apache-2.0
// PLI Labs V-12 7cc56eb3, links/kernels/inkling2_settle/settle.cu.
// Adapted to the three exits in the public 17/16/15 cut. Only the last
// half of a board executes outside a list. No block closes at these exits.
// One half of a layer ends and the next begins, one launch, the same bits on all four cards of a board:
//   the four cards' parts are added; the sum's convolution with the three rows before joins the partial sum; the mix of the partial and the
//   completed blocks, normed, is the next multiply's input (three inputs before a global layer).
//
// 72 blocks have 64 channels each of all eight rows, a warp one row, a lane two channels: the convolution never leaves the block.
// What crosses blocks is one exchange. With n = s / rms(s) the normalized partial and P = sum_j w_j n_j over the completed blocks, the mixed row is
// (P + u s) / (sum w + t): t = exp(score of n - top), u = t / rms(s). The four sums s.s, s.q, s.P, P.P over a row's channels give rms(s), t, and the mixed
// row's own rms. The weights w_j do not depend on this half of the layer: the launch before has made their scores.
// So this launch makes the scores for the next one: every block adds n_j . q' over its channels beside its other work, and eight more blocks, one a row, for which
// the card has room anyway, add those up. The next board fetches its own history.
//
// The exchange: each block puts its sums of a row into slots that held 0x7f7f7f7f; whoever needs them reads all slots of the row until none is left and adds them
// in an order that is the same everywhere. Nobody empties what others may still read: the next launch does. So there are two sets of slots, and a word a block in
// card memory says whose turn it is. No fence is needed: every word shows by itself whether it has come.
#include "../common/door.hpp"
#include "../common/ink_round.cuh"
#include "../include/links_doors.h"
#include "ink_exit_ops.cuh"

namespace {
using namespace volta;
constexpr int Rows = ink::Rows, Cards = ink::Cards, Pairs = ink::Hidden / 2, Chunks = Pairs / 32, Lags = ink::Taps - 1, Asks = 3, Most = ink::MaxBlocks;
constexpr int Threads = Rows * 32, Blocks = Chunks + Rows;
constexpr float Mean = 1.f / ink::Hidden, Eps = 1e-6f, Log2e = 1.44269504f, Full = 1e30f, Hole = 1e38f;  // sums stay below Full; an empty slot reads 3.4e38
static_assert(Chunks == 72 && Most == 8 && ink::History % 32 == 0);

struct Meet {
  uint32_t turn[Blocks];  // bit 0: the set of slots this block uses in this launch
  uint32_t pad[16];
  float sum[2][Asks][Rows][Chunks][4];    // [set]: s.s, s.q, s.P, P.P over a block's channels
  float next[2][Asks][Rows][Chunks][Most];  // n_j . q'; at the place of the block that is being completed: s . q'
};
static_assert(offsetof(Meet, sum) == 384);

struct Args {
  ink::Round* round;
  uint32_t* from[Cards];  // where card c's part lies: this epoch's mail, `part` for this card itself
  const float4 *table, *next_table;  // [72 chunks][2 + asks][32 lanes]
  const uint32_t* before;
  char* history;
  int64_t slot_bytes;
  float2* partial;
  const uint32_t* blocks;
  uint32_t* tap;
  const float* scores;
  float* next_scores;
  uint32_t* x;
  Meet* meet;
  uint32_t* status;
  int64_t limit;
  int32_t slots, asks, next_asks, done;
};

// Which cards' words still hold 0x7f7f in a half.
__device__ __forceinline__ uint32_t missing(const uint32_t (&p)[Cards]) {
  uint32_t gone = 0;
#pragma unroll
  for (int c = 0; c < Cards; ++c) {
    const uint32_t t = p[c] ^ ink::Empty;
    if ((t - 0x00010001u) & ~t & 0x80008000u) gone |= 1u << c;
  }
  return gone;
}
// True when a wait has lasted too long; then the caller goes on and the card does nothing more in this round. Blocks wait for each other a quarter longer than for the
// letters: when a letter is missing, those who read letters say so, go on and leave their sums, and nobody who waits for those sums overwrites the cause.
constexpr uint32_t Inside = 0x100;  // and above: a wait for blocks of this card
// Always inlined: as a function of its own it had the deadline by address, so by the stack, 24 bytes a thread, and a program with a stack costs its launch 1 to 3 us (MEASURED, eight-card build, mix).
__device__ __forceinline__ bool given_up(const Args& a, int64_t& until, uint32_t what) {
  const int64_t now = clock64();
  if (!until) until = now + a.limit + (what >= Inside ? a.limit >> 2 : 0);
  if (now <= until) return false;
  post(a.status, 0x5E770000u | what);
  post(reinterpret_cast<uint32_t*>(&a.round->live), 0);
  return true;
}
__device__ __forceinline__ float bounded(float v) { return fmaxf(fminf(v, Full), -Full); }
__device__ __forceinline__ bool empty(float sum) { return sum >= Hole; }

// One row's scores for the next launch: 72 blocks' eight sums, read until all are there. One warp.
__device__ __forceinline__ void score(const Args& a, int row, int live) {
  const int lane = threadIdx.x;
  if (lane >= 32) return;
  uint32_t* mine = &a.meet->turn[Chunks + row];
  const uint32_t turn = *mine & 1;
  if (!live) return;
  if (lane == 0) post(mine, turn ^ 1);
  if (row >= live) return;
  int64_t until = 0;
#pragma unroll 1
  for (int q = 0; q < a.next_asks; ++q) {
    const float4* half = reinterpret_cast<const float4*>(a.meet->next[turn][q][row]) + lane;  // even lanes: blocks 0 to 3, odd ones 4 to 7
    float v[4];
    do {
      const float4 c0 = fresh(half), c1 = fresh(half + 32), c2 = fresh(half + 64), c3 = fresh(half + 96);
      float4 c4 = {};
      if (lane < 2 * Chunks - 128) c4 = fresh(half + 128);
      v[0] = c0.x + c1.x + c2.x + c3.x + c4.x, v[1] = c0.y + c1.y + c2.y + c3.y + c4.y;
      v[2] = c0.z + c1.z + c2.z + c3.z + c4.z, v[3] = c0.w + c1.w + c2.w + c3.w + c4.w;
    } while (empty(v[0] + v[1] + v[2] + v[3]) && !given_up(a, until, 2 * Inside));
    over_warp<4, 2>(v);
    if (lane < 2) {
      float* to = a.next_scores + (q * Rows + row) * Most + 4 * lane;
#pragma unroll
      for (int j = 0; j < 4; ++j) to[j] = v[j];
    }
  }
}

__global__ void __launch_bounds__(Threads, 1) settle(const __grid_constant__ Args a) {
  const int lane = threadIdx.x & 31, row = threadIdx.x >> 5, chunk = blockIdx.x;
  const int4 head = *reinterpret_cast<const int4*>(a.round);
  if (!ink::fits(head.y, head.z, head.w, a.slots, ink::Longest)) {
    if (!chunk && !threadIdx.x) post(a.status, 0x5e770400u);
    return;
  }
  if (chunk >= Chunks) return score(a, chunk - Chunks, head.w);
  const int at = chunk * 32 + lane, word = row * Pairs + at;
  __shared__ uint32_t lines[Lags + Rows][32];  // the sums before the convolution: rows -3 to 7

  // Everything whose place is known is asked for at once, the letters first.
  uint32_t p[Cards], old[Most];
  float4 ask[Asks];
  float2 next_ask[Asks];
  float key[Asks];
#pragma unroll
  for (int c = 0; c < Cards; ++c) p[c] = fresh(a.from[c] + word);
  const uint32_t turn = a.meet->turn[chunk] & 1;
  const float4 *constant = a.table + chunk * (2 + a.asks) * 32 + lane;
  const float4 near = constant[0], far = constant[32];  // lags 0 and 1, lags 2 and 3, two channels each
  float2 s = a.partial[word];
#pragma unroll
  for (int q = 0; q < Asks; ++q) {
    ask[q] = {}, next_ask[q] = {}, key[q] = -Full;
    if (q < a.asks) {
      ask[q] = constant[64 + q * 32];  // the query, the norm
      if ((lane & 7) < a.done) key[q] = a.scores[(q * Rows + row) * Most + (lane & 7)];
    }
    if (q < a.next_asks) {
      const float4* next = a.next_table + (chunk * (2 + a.next_asks) + 2 + q) * 32 + lane;
      next_ask[q] = *reinterpret_cast<const float2*>(next);
    }
  }
#pragma unroll
  for (int j = 0; j < Most; ++j) old[j] = j < a.done ? a.blocks[j * Rows * Pairs + word] : 0;
  uint32_t was = 0;
  if (row < Lags) was = a.before[word];
  const int live = head.w;
  if (!live) return;

  // The other set of slots is emptied for the next launch, whatever rows it had.
  const float none = __uint_as_float(ink::Empty);
  {
    if (lane < Asks) post(reinterpret_cast<float4*>(a.meet->sum[turn ^ 1][lane][row][chunk]), none, none, none, none);
    if (lane < 2 * Asks) post(reinterpret_cast<float4*>(a.meet->next[turn ^ 1][lane >> 1][row][chunk]) + (lane & 1), none, none, none, none);
  }

  int64_t until = 0, inside = 0;
  float2 y = {}, m[Asks], n[Most];
  float top[Asks], total[Asks];
  const bool alive = row < live;
  if (alive) {
    // the completed blocks' share of the mix
#pragma unroll
    for (int j = 0; j < Most; ++j) n[j] = floats(old[j]);
#pragma unroll
    for (int q = 0; q < Asks; ++q) {
      m[q] = {}, top[q] = key[q];
      if (q >= a.asks) continue;
#pragma unroll
      for (int apart = 4; apart; apart >>= 1) top[q] = fmaxf(top[q], swap(top[q], apart));
      const float w = two_to((key[q] - top[q]) * Log2e);
      total[q] = w;
#pragma unroll
      for (int apart = 4; apart; apart >>= 1) total[q] += swap(total[q], apart);
#pragma unroll
      for (int j = 0; j < Most; ++j) {
        const float one = from_lane(w, j);
        m[q].x = fmaf(one, n[j].x, m[q].x), m[q].y = fmaf(one, n[j].y, m[q].y);
      }
    }
    while (true) {
      const float2 b = floats(p[0]), f1 = floats(p[1]), f2 = floats(p[2]), f3 = floats(p[3]);
      y = make_float2(b.x + f1.x + f2.x + f3.x, b.y + f1.y + f2.y + f3.y);
      const float both = y.x + y.y;
      if (both == both) break;  // 0x7f7f is a NaN: no NaN, nothing missing
      const uint32_t gone = missing(p);
      if (!gone || given_up(a, until, gone)) break;
#pragma unroll
      for (int c = 0; c < Cards; ++c) p[c] = fresh(a.from[c] + word);
    }
#pragma unroll
    for (int c = 0; c < Cards; ++c) post(a.from[c] + word, ink::Empty);
    const uint32_t line = halves(y.x, y.y);
    lines[Lags + row][lane] = line;
    reinterpret_cast<uint32_t*>(a.history + head.y * a.slot_bytes)[((head.z + row) & (ink::History - 1)) * Pairs + at] = line;
  }
  if (row < Lags) lines[row][lane] = was;
  __syncthreads();

  if (alive) {
    const float2 y1 = floats(lines[Lags - 1 + row][lane]), y2 = floats(lines[Lags - 2 + row][lane]), y3 = floats(lines[Lags - 3 + row][lane]);
    s.x = fmaf(near.x, y.x, fmaf(near.z, y1.x, fmaf(far.x, y2.x, fmaf(far.z, y3.x, s.x))));
    s.y = fmaf(near.y, y.y, fmaf(near.w, y1.y, fmaf(far.y, y2.y, fmaf(far.w, y3.y, s.y))));
    a.partial[word] = s;
    if (a.tap) a.tap[word] = halves(s.x, s.y);
#pragma unroll
    for (int q = 0; q < Asks; ++q)
      if (q < a.asks) {
        const float v = one_of<4>({fmaf(s.x, s.x, s.y * s.y), fmaf(s.x, ask[q].x, s.y * ask[q].y), fmaf(s.x, m[q].x, s.y * m[q].y), fmaf(m[q].x, m[q].x, m[q].y * m[q].y)}, lane);
        if (lane < 4) post(a.meet->sum[turn][q][row][chunk] + lane, bounded(v));
      }
#pragma unroll
    for (int q = 0; q < Asks; ++q)
      if (q < a.next_asks) {
        Many<Most> d;
#pragma unroll
        for (int j = 0; j < Most; ++j) {
          const float2 of = n[j];
          d.v[j] = fmaf(of.x, next_ask[q].x, of.y * next_ask[q].y);
        }
        const float v = one_of<Most>(d, lane);
        if (lane < Most) post(a.meet->next[turn][q][row][chunk] + lane, bounded(v));
      }
  }
  if (alive) {
#pragma unroll
    for (int q = 0; q < Asks; ++q)
      if (q < a.asks) {
        const float4* slot = reinterpret_cast<const float4*>(a.meet->sum[turn][q][row]) + lane;
        float v[4];
        do {
          const float4 c0 = fresh(slot), c1 = fresh(slot + 32);
          float4 c2 = {};
          if (lane < Chunks - 64) c2 = fresh(slot + 64);
          v[0] = c0.x + c1.x + c2.x, v[1] = c0.y + c1.y + c2.y, v[2] = c0.z + c1.z + c2.z, v[3] = c0.w + c1.w + c2.w;
        } while (empty(v[0] + v[1] + v[2] + v[3]) && !given_up(a, inside, Inside));
        over_warp(v);
        const float inverse = one_over_root(fmaf(v[0], Mean, Eps));
        const float t = two_to(fminf(fmaxf(v[1] * inverse - top[q], -80.f), 80.f) * Log2e);
        const float u = t * inverse, share = one_over(total[q] + t);
        const float square = fmaf(u, fmaf(u, v[0], 2.f * v[2]), v[3]) * Mean;
        const float scale = share * one_over_root(fmaf(share * share, square, Eps));
        a.x[q * Rows * Pairs + word] = halves(fmaf(u, s.x, m[q].x) * scale * ask[q].z, fmaf(u, s.y, m[q].y) * scale * ask[q].w);
      }
  }
  if (row == 0 && lane == 0) post(&a.meet->turn[chunk], turn ^ 1);
}

struct PrepareArgs {
  const float *taps, *query, *norm;
  float4* table;
  int32_t asks;
};
__global__ void prepare(const PrepareArgs a) {
  const int pair = blockIdx.x * 256 + threadIdx.x, chunk = pair / 32, lane = pair % 32;
  float4* to = a.table + chunk * (2 + a.asks) * 32 + lane;
  const double root = 1. / sqrt(double(ink::Taps + 1)), wide = 1. / sqrt(double(ink::Hidden));
  auto tap = [&](int lag, int i) { return float((a.taps[lag * ink::Hidden + 2 * pair + i] + (lag == 0 ? 1. : 0.)) * root); };
  to[0] = make_float4(tap(0, 0), tap(0, 1), tap(1, 0), tap(1, 1));
  to[32] = make_float4(tap(2, 0), tap(2, 1), tap(3, 0), tap(3, 1));
  for (int q = 0; q < a.asks; ++q) {
    const float *query = a.query + q * ink::Hidden + 2 * pair, *norm = a.norm + q * ink::Hidden + 2 * pair;
    to[64 + q * 32] = make_float4(float(query[0] * wide), float(query[1] * wide), norm[0], norm[1]);
  }
}

static_assert(sizeof(Meet) == 166272);
static_assert(Chunks * 32 * sizeof(float4) == 36864);
static_assert(ink::History * ink::Hidden * sizeof(half) == 294912);
const honeypot::Kernels kernels(prepare, settle);

template <int Layer, class Door>
int32_t leave(const char* name, const Door& d, void* queue) {
  static_assert(Layer == 16 || Layer == 32 || Layer == 47);
  if (d.slot_bytes % 16 || (d.slots > 1 && d.slot_bytes < 294912))
    return honeypot::refuse(name, "misaligned or overlapping history slots");
  Args k{};
  k.round = static_cast<ink::Round*>(d.head);
  for (int c = 0; c < Cards; ++c)
    k.from[c] = c == d.card ? static_cast<uint32_t*>(d.part) : static_cast<uint32_t*>(d.mail) + c * Rows * Pairs;
  k.table = static_cast<const float4*>(d.table);
  k.before = static_cast<const uint32_t*>(d.before);
  k.history = static_cast<char*>(d.history);
  k.slot_bytes = d.slot_bytes;
  k.partial = static_cast<float2*>(d.partial);
  k.blocks = static_cast<const uint32_t*>(d.blocks);
  k.scores = static_cast<const float*>(d.scores);
  k.x = static_cast<uint32_t*>(d.x);
  k.meet = static_cast<Meet*>(d.meet);
  k.status = static_cast<uint32_t*>(d.status);
  k.limit = d.limit;
  k.slots = d.slots;
  k.asks = Layer == 16 ? 3 : 1;
  k.done = (Layer + 6) / 6;
  if constexpr (Layer == 16) k.tap = static_cast<uint32_t*>(d.tap);
  if constexpr (Layer != 47) {
    k.next_table = static_cast<const float4*>(d.next_table);
    k.next_scores = static_cast<float*>(d.next_scores);
    k.next_asks = 1;
  }
  return honeypot::launch_together(name, settle, Blocks, Threads, k, queue);
}
}  // namespace

int32_t links_ink_mix(const links_ink_mix_t* d, void* queue) {
  if (d->asks != 1 && d->asks != Asks)
    return honeypot::refuse("links_ink_mix", "one or three queries required");
  PrepareArgs a{static_cast<const float*>(d->taps), static_cast<const float*>(d->query),
                static_cast<const float*>(d->gain), static_cast<float4*>(d->table), d->asks};
  return honeypot::launch("links_ink_mix", prepare, Pairs / 256, 256, a, queue);
}

int32_t links_ink_exit_16(const links_ink_exit_16_t* d, void* queue) {
  return leave<16>("links_ink_exit_16", *d, queue);
}

int32_t links_ink_exit_32(const links_ink_exit_32_t* d, void* queue) {
  return leave<32>("links_ink_exit_32", *d, queue);
}

int32_t links_ink_exit_47(const links_ink_exit_47_t* d, void* queue) {
  return leave<47>("links_ink_exit_47", *d, queue);
}
