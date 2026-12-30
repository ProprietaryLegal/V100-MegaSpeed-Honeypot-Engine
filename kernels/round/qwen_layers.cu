// SPDX-License-Identifier: Apache-2.0
// Half layers of a written round of Qwen4 that follow each other, state layers and their experts by turns, on one of four cards in one program: a block on
// each processor that stays from the first turn to the last. A turn is what the launch of its kind does (links/qwen_delta.cuh, links/qwen_moe.cuh),
// with the same numbers in the same order; how the turns overlap: links/qwen_walk.cuh. Blocks take what there is to do in a turn by number as they come:
// those that have nothing left to do in this mixer begin with the next turn's first weights, and those that come from its last parts find
// what has time.
//
// Two companies of chats go beside each other, each through its own turns with half of the blocks: a chain. For a half layer is a row of waits, for what the other
// cards tell and for what other blocks do, and the memory works for less than half of its time. So two chains take little longer than one, and nothing
// has to know of the other: each has its own letters and its own places for what goes from block to block.
#include "../links/qwen_delta.cuh"
#include "../links/qwen_moe.cuh"
#include "../links/qwen_walk.cuh"

#include "../common/door.hpp"
#include "../include/draft_doors.h"
#include "../include/experts_doors.h"
#include "../include/round_doors.h"
#include "../include/state_doors.h"
#include "list.h"

#include <algorithm>

extern "C" round_list_t round_qwen_layers_list(const round_launch_t*, int32_t, void*, int32_t);

namespace {
using namespace honeypot;
using namespace honeypot::qwen;
using walked::Count;
using walked::Turn;

// The launches that are turns, as crates/doors/src/walk.rs numbers them. A tap is none of its own: the turn before it puts its rows there.
enum Kind { State = 1, Experts, Tap };

// What the list has for a turn: two of its steps.
struct Half {
  Turn turn;
  int kind;
  union {
    delta::Round state;
    moe::Round experts;
  };
};
constexpr int Steps = 2, Words = Steps * ROUND_STEP_BYTES / 16, Turns = ROUND_COUNTS / 2, Blocks = delta::Blocks;
static_assert(sizeof(Half) <= Words * 16 && Turns * sizeof(Count) == ROUND_COUNTS * 4 && moe::Threads == 256 * Sides);

template <int Eights>
struct Hall {
  union {
    delta::Hall<Eights> state;
    moe::Hall<Eights> experts;
    mixer::Hall<Eights> mixing[Sides];
  };
  union {
    Half half;
    uint4 words[Words];
  };
  void* status;
  unsigned first;  // the page of the walk's first turn
  int turns;       // that the block has begun
  int role;        // the first number that it has taken in this turn
  int number;      // the last one
  bool over;       // whether it was the last to leave the turn before
};
static_assert(sizeof(Hall<1>) <= 96 << 10 && sizeof(Hall<2>) <= 96 << 10);

// What a block goes through: its chain's turns, and their counts.
struct Chain {
  const uint4* list;
  Count* counts;
  int turns;
  __device__ __forceinline__ Chain(const round_qwen_layers_t& d, bool second) {
    const int first = second ? d.second / Steps : 0;
    list = static_cast<const uint4*>(d.list) + first * Words, counts = static_cast<Count*>(d.counts) + first;
    turns = (d.second && !second ? d.second : d.steps) / Steps - first;
  }
};

// The last block that leaves a turn clears what it has left in the card's memory and nobody reads any more.
template <int Eights>
__device__ __forceinline__ void clear_up(const Half& half, const moe::Plan<Eights>& plan, Count* counts) {
  const Turn& turn = half.turn;
  const int t = self();
  if (turn.number) {
    // What the turn before had told. Some block may have read it late and for nothing: only now is nobody left who might.
    constexpr int Each = Hidden / 8 / Cards;
    Page& heard = turn.own().pages[turn.before];
#pragma unroll 1
    for (int i = t; i < Cards * Each * turn.rows; i += 256 * Sides) *reinterpret_cast<uint4*>(heard.from[i / Each % Cards].hidden[i % Each][i / (Cards * Each)]) = {};
    if (t < Cards * turn.rows) {
      float* const told = &heard.from[t % Cards].gains[t / Cards];
      if (!turn.down) turn.gains[t / Cards * mixer::Streams + t % Cards] = 2.f / (1.f + expf(-.25f * __uint_as_float(look(told))));  // for the launch that takes this turn's sums
      *told = 0.f;
    }
    if (!t) turn.work->ready[turn.before] = 0;
  }
  if (half.kind == Experts) moe::clear(half.experts, plan);
  if (half.kind == State && !t) ++half.state.work->page;
  __syncthreads();
  if (turn.number < turn.last) {
    if (!t) add_after(&counts[turn.number].through);
    return;
  }
  if (t <= turn.last) counts[t] = {};
  if (!t) turn.work->ready[turn.now] = 0, turn.own().page = turn.down ? (turn.now + 1) % 3 : turn.now;
}

// `Crewed`: how many blocks a chain has: all of them, or half where there are two.
template <int Eights, int Crewed>
__global__ void __launch_bounds__(256 * Sides, 1) layers(const __grid_constant__ round_qwen_layers_t d) {
  extern __shared__ uint4 room[];
  auto& hall = *reinterpret_cast<Hall<Eights>*>(room);
  if (!threadIdx.x) hall.turns = 0;
  for (;;) {
    __syncthreads();
    const int n = hall.turns;
    const Chain chain(d, Crewed < Blocks && blockIdx.x % 2);
    Count* const counts = chain.counts;
    // All at once: out of one turn, into the next.
    const bool more = n < chain.turns;
    const int t = self(), from = t - 32;
    unsigned told = 0;
    uint4 word{};
    if (n && !t) told = count_up(&counts[n - 1].through);
    if (more) {
      if (t == 1) told = atomicAdd(&counts[n].next, 1u);
      if (t == 2 && n > 1) until(&counts[n - 2].through, Crewed + 1, hall.status, Silence);
      if (from >= 0 && from < Words) word = __ldcg(chain.list + n * Words + from);
    }
    if (n) {
      if (!t) hall.over = told == Crewed - 1;
      __syncthreads();
      if (hall.over) clear_up(hall.half, hall.experts.plan, counts);
      __syncthreads();
    }
    if (!more) break;
    if (t == 1) hall.role = told;
    if (from >= 0 && from < Words) hall.words[from] = word;
    __syncthreads();
    Turn& turn = hall.half.turn;
    if (!t) {
      hall.turns = n + 1;
      if (!n) hall.status = turn.state, hall.first = look(&turn.own().page);
      turn.open(hall.first);
    }
    __syncthreads();
    const Turn& next = turn;
    const walked::Rows given{next};
    const auto take = [&] { return atomicAdd(&chain.counts[next.number].next, 1u); };
    mixer::Number at;
    if (hall.half.kind == State) {
      const delta::Round& a = hall.half.state;
      at = delta::layer<Crewed>(a, given, next, hall.state, delta::Now(a, look(&a.work->page)), hall.role, take);
    } else {
      at = moe::layer(hall.half.experts, given, next, hall.experts, hall.role, take);
    }
    mixer::all_parts(next, hall.mixing, hall.number, at, take);
  }
}
Kernels few(int(sizeof(Hall<1>)), layers<1, Blocks>, layers<1, Blocks / 2>), many(int(sizeof(Hall<2>)), layers<2, Blocks>, layers<2, Blocks / 2>);

const half* halves(const void* p) { return static_cast<const half*>(p); }

// What both kinds of launches say of the mixer at their end; experts may have none, and are then their chain's last turn. False if its rows would go to another place than they come from.
template <class D>
bool begin(Half& half, Kind kind, const D& d) {
  const auto post = [](void* p) { return static_cast<Post*>(p); };
  half.kind = kind;
  static_cast<mixer::Round&>(half.turn) = {d.rank, d.rows, 1, d.state, post(d.post0), post(d.post1), post(d.post2), post(d.post3), static_cast<float*>(d.wide),
                                           halves(d.mix_norm), halves(d.mix_down), halves(d.mix_up), halves(d.mix_block), static_cast<::half*>(d.hidden),
                                           static_cast<float*>(d.gains), static_cast<mixer::Work*>(d.mix_work)};
  return !d.mixed || d.mixed == d.hidden;
}
bool begin(Half& half, const state_qwen_delta_t& d) {
  Groups chats;
  if (d.stride % 16 || take(chats, d.rows, d.slots, d.which, d.counts) || !begin(half, State, d)) return false;
  half.state = {d.rank, d.rows, chats, d.state, halves(d.matrix), halves(d.conv), halves(d.decay), halves(d.bias), halves(d.norm), halves(d.last),
                static_cast<delta::Work*>(d.work), static_cast<float*>(d.before), halves(d.tail), static_cast<char*>(d.tapes), size_t(d.stride),
                static_cast<const unsigned*>(d.pending)};
  return true;
}
bool begin(Half& half, const experts_qwen_moe_t& d) {
  if (!begin(half, Experts, d)) return false;
  const auto floats = [](const void* p) { return static_cast<const float*>(p); };
  const auto codes = [](const void* p) { return static_cast<const uint2*>(p); };
  const auto scales = [](const void* p) { return static_cast<const uint8_t*>(p); };
  half.experts = {d.rank, d.rows, d.state, halves(d.router), halves(d.gate), halves(d.up), halves(d.bypass), halves(d.down), codes(d.w13), codes(d.w2),
                  scales(d.s13), scales(d.s2), floats(d.g13), floats(d.g2), static_cast<float4*>(d.scores), static_cast<::half*>(d.middle), static_cast<unsigned*>(d.work)};
  return true;
}

// Whether a turn takes what the one before it gives.
bool follows(const Half& a, const Half& b) {
  const Turn &s = a.turn, &t = b.turn;
  return s.down && a.kind != b.kind && s.rank == t.rank && s.rows == t.rows && s.state == t.state && s.zero == t.zero && s.one == t.one && s.two == t.two && s.three == t.three &&
         s.wide == t.wide && s.hidden == t.hidden && s.gains == t.gains && s.work == t.work;
}

// Whether two turns can go beside each other: neither writes where the other one reads or writes. Which rows and chats they have the launches say; the weights are nobody's.
bool apart(const Half& a, const Half& b) {
  const Turn &s = a.turn, &t = b.turn;
  const auto clear = [](const void* p, const void* q, size_t of_p, size_t of_q) {
    const auto x = uintptr_t(p), y = uintptr_t(q);
    return x + of_p <= y || y + of_q <= x;
  };
  const auto by_rows = [&](const auto* p, const auto* q, size_t each) { return clear(p, q, s.rows * each * sizeof(*p), t.rows * each * sizeof(*q)); };
  if (s.rank != t.rank || s.state != t.state || !clear(s.at(s.rank), t.at(t.rank), sizeof(Post), sizeof(Post)) || !clear(s.work, t.work, sizeof(mixer::Work), sizeof(mixer::Work)) ||
      !by_rows(s.wide, t.wide, mixer::Streams * Hidden) || !by_rows(s.hidden, t.hidden, Hidden) || !by_rows(s.gains, t.gains, mixer::Streams))
    return false;
  if (a.kind != b.kind) return true;
  if (a.kind == State) {
    const delta::Round &p = a.state, &q = b.state;
    for (int i = 0; i < p.chats.count; ++i)
      for (int k = 0; k < q.chats.count; ++k)
        if (p.chats.slot(i) == q.chats.slot(k)) return false;
    return clear(p.work, q.work, sizeof(delta::Work), sizeof(delta::Work));
  }
  const moe::Round &p = a.experts, &q = b.experts;
  const size_t lines = size_t(Rows) * (std::max(s.rows, t.rows) > Rows ? 2 : 1), jobs = lines * moe::Picks + 1;
  return clear(p.work, q.work, moe::Counts * 4, moe::Counts * 4) && clear(p.scores, q.scores, s.rows * moe::Scored * 48, t.rows * moe::Scored * 48) &&
         clear(p.middle, q.middle, jobs * lines * moe::Middle * 2, jobs * lines * moe::Middle * 2);
}
}  // namespace

int32_t round_qwen_layers(const round_qwen_layers_t* d, void* queue) {
  if (d->steps % Steps || d->steps > Steps * Turns || d->second % Steps || d->second >= d->steps) return refuse("round_qwen_layers", "no such list");
  const bool many = d->rows > Rows;
  return launch_together("round_qwen_layers", d->second ? (many ? layers<2, Blocks / 2> : layers<1, Blocks / 2>) : many ? layers<2, Blocks> : layers<1, Blocks>, Blocks, 256 * Sides, *d, queue);
}

round_list_t round_qwen_layers_list(const round_launch_t* in, int32_t count, void* list, int32_t room) {
  if (!in || count < 1 || !list || uintptr_t(list) % 16) return refuse("round_qwen_layers_list", "missing launches or aligned list"), round_list_t{};
  auto* const words = static_cast<uint4*>(list);
  const auto at = [&](int turn) -> Half& { return *reinterpret_cast<Half*>(words + turn * Words); };
  int turns = 0, taken = 0, first = 0;  // first: the chain's; more than two there are not
  for (; taken < count; ++taken) {
    if (in[taken].kind == Tap) {
      const auto& d = *static_cast<const draft_sized_tap_t*>(in[taken].door);
      if (turns == first) break;
      Turn& turn = at(turns - 1).turn;
      if (!turn.down || turn.taps || d.hidden != Hidden || d.rows != turn.rows || d.input != turn.hidden) break;
      turn.taps = static_cast<::half*>(d.taps) + d.tap * Hidden;
      continue;
    }
    if (turns == Turns || (turns + 1) * Steps > room) break;
    Half next{};
    const void* const door = in[taken].door;
    if (in[taken].kind == State ? !begin(next, *static_cast<const state_qwen_delta_t*>(door)) : !begin(next, *static_cast<const experts_qwen_moe_t*>(door))) break;
    if (turns > first && !follows(at(turns - 1), next)) {
      if (first) break;
      first = turns;
    }
    bool beside = true;
    for (int i = 0; i < first; ++i) beside = beside && apart(at(i), next);
    if (!beside) {
      if (turns == first) first = 0;
      break;
    }
    next.turn.number = turns - first;
    at(turns++) = next;
  }
  int rows = 0;
  for (int i = 0; i < turns; ++i) at(i).turn.last = (i < first ? first : turns - first) - 1, rows = std::max(rows, at(i).turn.rows);
  if (!turns) refuse("round_qwen_layers_list", "not a state layer or experts that go by letters");
  return {turns ? taken : 0, turns * Steps, first * Steps, Cards, 0, rows > Rows ? Most : Rows};
}
