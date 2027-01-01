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
#include <cmath>

extern "C" round_list_t round_qwen_layers_list(const round_launch_t*, int32_t, void*, int32_t);

namespace {
using namespace honeypot;
using namespace honeypot::qwen;
using walked::Count;
using walked::Turn;

// The launches that are turns, as crates/doors/src/walk.rs numbers them. A tap is none of its own: the turn before it puts its rows there.
enum Kind { State = 1, Experts, Tap, StateOne, ExpertsOne, StateTwelveOne, ExpertsTwelveOne };

// What the list has for a turn: two of its steps.
template <int C, class Loader = weights::Half>
struct HalfT {
  walked::TurnT<C, Loader> turn;
  int kind;
  union {
    delta::RoundT<C, Loader> state;
    moe::RoundT<Loader> experts;
  };
};
constexpr int Steps = 2, Words = Steps * ROUND_STEP_BYTES / 16, Turns = ROUND_COUNTS / 2, Blocks = delta::Blocks;
static_assert(sizeof(HalfT<Cards>) <= Words * 16 && sizeof(HalfT<1>) <= Words * 16 && sizeof(HalfT<1, weights::Twelve>) <= Words * 16 &&
              Turns * sizeof(Count) == ROUND_COUNTS * 4 && moe::Threads == 256 * Sides);

template <int Eights, int C, class Loader = weights::Half>
struct Hall {
  union {
    delta::Hall<Eights> state;
    moe::Hall<Eights, C> experts;
    mixer::Hall<Eights> mixing[Sides];
  };
  union {
    HalfT<C, Loader> half;
    uint4 words[Words];
  };
  void* status;
  unsigned first;  // the page of the walk's first turn
  int turns;       // that the block has begun
  int role;        // the first number that it has taken in this turn
  int number;      // the last one
  bool over;       // whether it was the last to leave the turn before
};
static_assert(sizeof(Hall<1, Cards>) <= 96 << 10 && sizeof(Hall<2, Cards>) <= 96 << 10);
static_assert(sizeof(Hall<1, 1>) <= 96 << 10 && sizeof(Hall<2, 1>) <= 96 << 10);
static_assert(sizeof(Hall<1, 1, weights::Twelve>) <= 96 << 10 && sizeof(Hall<2, 1, weights::Twelve>) <= 96 << 10);

// What a block goes through: its chain's turns, and their counts.
struct Chain {
  const uint4* list;
  Count* counts;
  int turns;
  template <class D>
  __device__ __forceinline__ Chain(const D& d, bool second) {
    const int first = second ? d.second / Steps : 0;
    list = static_cast<const uint4*>(d.list) + first * Words, counts = static_cast<Count*>(d.counts) + first;
    turns = (d.second && !second ? d.second : d.steps) / Steps - first;
  }
};

// The last block that leaves a turn clears what it has left in the card's memory and nobody reads any more.
template <int Eights, int C, class Loader>
__device__ __forceinline__ void clear_up(const HalfT<C, Loader>& half, const moe::Plan<Eights, C>& plan, Count* counts) {
  const walked::TurnT<C, Loader>& turn = half.turn;
  const int t = self();
  if (turn.number) {
    // What the turn before had told. Some block may have read it late and for nothing: only now is nobody left who might.
    constexpr int Each = Hidden / 8 / C;
    PageT<C>& heard = turn.own().pages[turn.before];
#pragma unroll 1
    for (int i = t; i < C * Each * turn.rows; i += 256 * Sides) *reinterpret_cast<uint4*>(heard.from[i / Each % C].hidden[i % Each][i / (C * Each)]) = {};
    if (t < mixer::Streams * turn.rows) {
      float* const told = gain_of(heard, t % mixer::Streams, t / mixer::Streams);
      if (!Loader::present(turn.down)) turn.gains[t] = 2.f / (1.f + expf(-.25f * __uint_as_float(look(told))));  // for the launch that takes this turn's sums
      *told = 0.f;
    }
    if (!t) turn.work->ready[turn.before] = 0;
  }
  if (half.kind == Experts || half.kind == ExpertsOne || half.kind == ExpertsTwelveOne) moe::clear(half.experts, plan);
  if ((half.kind == State || half.kind == StateOne || half.kind == StateTwelveOne) && !t) ++half.state.work->page;
  __syncthreads();
  if (turn.number < turn.last) {
    if (!t) add_after(&counts[turn.number].through);
    return;
  }
  if (t <= turn.last) counts[t] = {};
  if (!t) turn.work->ready[turn.now] = 0, turn.own().page = Loader::present(turn.down) ? (turn.now + 1) % 3 : turn.now;
}

// `Crewed`: how many blocks a chain has: all of them, or half where there are two.
template <int Eights, int Crewed, int C, class Loader = weights::Half, class D>
__device__ __forceinline__ void layers_body(const D& d) {
  extern __shared__ uint4 room[];
  auto& hall = *reinterpret_cast<Hall<Eights, C, Loader>*>(room);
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
    walked::TurnT<C, Loader>& turn = hall.half.turn;
    if (!t) {
      hall.turns = n + 1;
      if (!n) hall.status = turn.state, hall.first = look(&turn.own().page);
      turn.open(hall.first);
    }
    __syncthreads();
    const walked::TurnT<C, Loader>& next = turn;
    const walked::RowsT<C, Loader> given{next};
    const auto take = [&] { return atomicAdd(&chain.counts[next.number].next, 1u); };
    mixer::Number at;
    if (hall.half.kind == State || hall.half.kind == StateOne || hall.half.kind == StateTwelveOne) {
      const delta::RoundT<C, Loader>& a = hall.half.state;
      at = delta::layer<Crewed>(a, given, next, hall.state, delta::NowT<C>(a, look(&a.work->page)), hall.role, take);
    } else {
      at = moe::layer(hall.half.experts, given, next, hall.experts, hall.role, take);
    }
    mixer::all_parts(next, hall.mixing, hall.number, at, take);
  }
}

template <int Eights, int Crewed>
__global__ void __launch_bounds__(256 * Sides, 1) layers(const __grid_constant__ round_qwen_layers_t d) {
  layers_body<Eights, Crewed, Cards>(d);
}
template <int Eights, int Crewed>
__global__ void __launch_bounds__(256 * Sides, 1) layers_one(const __grid_constant__ round_qwen_layers_one_t d) {
  layers_body<Eights, Crewed, 1>(d);
}
template <int Eights, int Crewed>
__global__ void __launch_bounds__(256 * Sides, 1) layers_twelve_one(const __grid_constant__ round_qwen_layers_twelve_one_t d) {
  layers_body<Eights, Crewed, 1, weights::Twelve>(d);
}
Kernels few(int(sizeof(Hall<1, Cards>)), layers<1, Blocks>, layers<1, Blocks / 2>),
    many(int(sizeof(Hall<2, Cards>)), layers<2, Blocks>, layers<2, Blocks / 2>),
    few_one(int(sizeof(Hall<1, 1>)), layers_one<1, Blocks>, layers_one<1, Blocks / 2>),
    many_one(int(sizeof(Hall<2, 1>)), layers_one<2, Blocks>, layers_one<2, Blocks / 2>),
    few_twelve_one(int(sizeof(Hall<1, 1, weights::Twelve>)), layers_twelve_one<1, Blocks>, layers_twelve_one<1, Blocks / 2>),
    many_twelve_one(int(sizeof(Hall<2, 1, weights::Twelve>)), layers_twelve_one<2, Blocks>, layers_twelve_one<2, Blocks / 2>);

const half* halves(const void* p) { return static_cast<const half*>(p); }
const uint4* codes12(const void* p) { return static_cast<const uint4*>(p); }
bool good_scale(float s) { return std::isfinite(s) && s > 0.f; }

// What both kinds of launches say of the mixer at their end; experts may have none, and are then their chain's last turn. False if its rows would go to another place than they come from.
template <class D>
bool begin(HalfT<Cards>& half, Kind kind, const D& d) {
  const auto post = [](void* p) { return static_cast<Post*>(p); };
  half.kind = kind;
  static_cast<mixer::Round&>(half.turn) = {d.rank, d.rows, 1, d.state, post(d.post0), post(d.post1), post(d.post2), post(d.post3), static_cast<float*>(d.wide),
                                           halves(d.mix_norm), halves(d.mix_down), halves(d.mix_up), halves(d.mix_block), static_cast<::half*>(d.hidden),
                                           static_cast<float*>(d.gains), static_cast<mixer::Work*>(d.mix_work)};
  return !d.mixed || d.mixed == d.hidden;
}
template <class D>
bool begin(HalfT<1>& half, Kind kind, const D& d) {
  const auto post = [](void* p) { return static_cast<PostT<1>*>(p); };
  half.kind = kind;
  static_cast<mixer::RoundT<1>&>(half.turn) = {0, d.rows, 1, d.state, post(d.post), nullptr, nullptr, nullptr, static_cast<float*>(d.wide),
                                               halves(d.mix_norm), halves(d.mix_down), halves(d.mix_up), halves(d.mix_block), static_cast<::half*>(d.hidden),
                                               static_cast<float*>(d.gains), static_cast<mixer::WorkT<1>*>(d.mix_work)};
  return !d.mixed || d.mixed == d.hidden;
}
bool begin(HalfT<Cards>& half, const state_qwen_delta_t& d) {
  Groups chats;
  if (d.stride % 16 || take(chats, d.rows, d.slots, d.which, d.counts) || !begin(half, State, d)) return false;
  half.state = {d.rank, d.rows, chats, d.state, halves(d.matrix), halves(d.conv), halves(d.decay), halves(d.bias), halves(d.norm), halves(d.last),
                static_cast<delta::Work*>(d.work), static_cast<float*>(d.before), halves(d.tail), static_cast<char*>(d.tapes), size_t(d.stride),
                static_cast<const unsigned*>(d.pending)};
  return true;
}
bool begin(HalfT<1>& half, const state_qwen_delta_one_t& d) {
  Groups chats;
  if (d.stride % 16 || take(chats, d.rows, d.slots, d.which, d.counts) || !begin(half, StateOne, d)) return false;
  half.state = {0, d.rows, chats, d.state, halves(d.matrix), halves(d.conv), halves(d.decay), halves(d.bias), halves(d.norm), halves(d.last),
                static_cast<delta::WorkT<1>*>(d.work), static_cast<float*>(d.before), halves(d.tail), static_cast<char*>(d.tapes), size_t(d.stride),
                static_cast<const unsigned*>(d.pending)};
  return true;
}
bool begin(HalfT<Cards>& half, const experts_qwen_moe_t& d) {
  if (!begin(half, Experts, d)) return false;
  const auto floats = [](const void* p) { return static_cast<const float*>(p); };
  const auto codes = [](const void* p) { return static_cast<const uint2*>(p); };
  const auto scales = [](const void* p) { return static_cast<const uint8_t*>(p); };
  half.experts = {d.rank, d.rows, d.state, halves(d.router), halves(d.gate), halves(d.up), halves(d.bypass), halves(d.down), codes(d.w13), codes(d.w2),
                  scales(d.s13), scales(d.s2), floats(d.g13), floats(d.g2), static_cast<float4*>(d.scores), static_cast<::half*>(d.middle), static_cast<unsigned*>(d.work)};
  return true;
}
bool begin(HalfT<1>& half, const experts_qwen_moe_one_t& d) {
  if (!begin(half, ExpertsOne, d)) return false;
  const auto floats = [](const void* p) { return static_cast<const float*>(p); };
  const auto codes = [](const void* p) { return static_cast<const uint2*>(p); };
  const auto scales = [](const void* p) { return static_cast<const uint8_t*>(p); };
  half.experts = {0, d.rows, d.state, halves(d.router), halves(d.gate), halves(d.up), halves(d.bypass), halves(d.down), codes(d.w13), codes(d.w2),
                  scales(d.s13), scales(d.s2), floats(d.g13), floats(d.g2), static_cast<float4*>(d.scores), static_cast<::half*>(d.middle), static_cast<unsigned*>(d.work)};
  return true;
}
template <class D>
bool begin_twelve(HalfT<1, weights::Twelve>& half, Kind kind, const D& d, float s_down, float s_up) {
  const auto post = [](void* p) { return static_cast<PostT<1>*>(p); };
  half.kind = kind;
  static_cast<mixer::RoundT<1, weights::Twelve>&>(half.turn) = {0, d.rows, 1, d.state, post(d.post), nullptr, nullptr, nullptr, static_cast<float*>(d.wide),
                                                                halves(d.mix_norm), {codes12(d.mix_down), s_down}, {codes12(d.mix_up), s_up},
                                                                halves(d.mix_block), static_cast<::half*>(d.hidden), static_cast<float*>(d.gains),
                                                                static_cast<mixer::WorkT<1>*>(d.mix_work)};
  return !d.mixed || d.mixed == d.hidden;
}
bool begin(HalfT<1, weights::Twelve>& half, const state_qwen_delta_twelve_one_t& d) {
  Groups chats;
  if (d.stride % 16 || take(chats, d.rows, d.slots, d.which, d.counts)) return false;
  for (int i = 0; i < 4; ++i)
    if (!good_scale(d.scale[i])) return false;
  if (!begin_twelve(half, StateTwelveOne, d, d.scale[2], d.scale[3])) return false;
  half.state = {0, d.rows, chats, d.state, {codes12(d.matrix), d.scale[0]}, halves(d.conv), halves(d.decay), halves(d.bias), halves(d.norm),
                {codes12(d.last), d.scale[1]}, static_cast<delta::WorkT<1>*>(d.work), static_cast<float*>(d.before), halves(d.tail),
                static_cast<char*>(d.tapes), size_t(d.stride), static_cast<const unsigned*>(d.pending)};
  return true;
}
bool begin(HalfT<1, weights::Twelve>& half, const experts_qwen_moe_twelve_one_t& d) {
  if (!d.mix_norm != !d.mix_down || !d.mix_up != !d.mix_down || (d.mix_block && !d.mix_down)) return false;
  for (int i = 0; i < (d.mix_down ? 5 : 3); ++i)
    if (!good_scale(d.scale[i])) return false;
  if (!begin_twelve(half, ExpertsTwelveOne, d, d.scale[3], d.scale[4])) return false;
  const auto floats = [](const void* p) { return static_cast<const float*>(p); };
  const auto codes = [](const void* p) { return static_cast<const uint2*>(p); };
  const auto scales = [](const void* p) { return static_cast<const uint8_t*>(p); };
  half.experts = {0, d.rows, d.state, halves(d.router), {codes12(d.gate), d.scale[0]}, {codes12(d.up), d.scale[1]}, halves(d.bypass),
                  {codes12(d.down), d.scale[2]}, codes(d.w13), codes(d.w2), scales(d.s13), scales(d.s2), floats(d.g13), floats(d.g2),
                  static_cast<float4*>(d.scores), static_cast<::half*>(d.middle), static_cast<unsigned*>(d.work)};
  return true;
}

// Whether a turn takes what the one before it gives.
template <int C, class Loader>
bool follows(const HalfT<C, Loader>& a, const HalfT<C, Loader>& b) {
  const walked::TurnT<C, Loader> &s = a.turn, &t = b.turn;
  const bool s_has_down = [&] {
    if constexpr (!Loader::Scaled) return s.down != nullptr;
    else return s.down.codes != nullptr;
  }();
  return s_has_down && a.kind != b.kind && s.rank == t.rank && s.rows == t.rows && s.state == t.state && s.zero == t.zero && s.one == t.one && s.two == t.two && s.three == t.three &&
         s.wide == t.wide && s.hidden == t.hidden && s.gains == t.gains && s.work == t.work;
}

// Whether two turns can go beside each other: neither writes where the other one reads or writes. Which rows and chats they have the launches say; the weights are nobody's.
template <int C, class Loader>
bool apart(const HalfT<C, Loader>& a, const HalfT<C, Loader>& b) {
  const walked::TurnT<C, Loader> &s = a.turn, &t = b.turn;
  const auto clear = [](const void* p, const void* q, size_t of_p, size_t of_q) {
    const auto x = uintptr_t(p), y = uintptr_t(q);
    return x + of_p <= y || y + of_q <= x;
  };
  const auto by_rows = [&](const auto* p, const auto* q, size_t each) { return clear(p, q, s.rows * each * sizeof(*p), t.rows * each * sizeof(*q)); };
  if (s.rank != t.rank || s.state != t.state || !clear(s.at(s.rank), t.at(t.rank), sizeof(PostT<C>), sizeof(PostT<C>)) || !clear(s.work, t.work, sizeof(mixer::WorkT<C>), sizeof(mixer::WorkT<C>)) ||
      !by_rows(s.wide, t.wide, mixer::Streams * Hidden) || !by_rows(s.hidden, t.hidden, Hidden) || !by_rows(s.gains, t.gains, mixer::Streams))
    return false;
  if (a.kind != b.kind) return true;
  if (a.kind == State || a.kind == StateOne || a.kind == StateTwelveOne) {
    const delta::RoundT<C, Loader> &p = a.state, &q = b.state;
    for (int i = 0; i < p.chats.count; ++i)
      for (int k = 0; k < q.chats.count; ++k)
        if (p.chats.slot(i) == q.chats.slot(k)) return false;
    return clear(p.work, q.work, sizeof(delta::WorkT<C>), sizeof(delta::WorkT<C>));
  }
  const moe::RoundT<Loader> &p = a.experts, &q = b.experts;
  const size_t lines = size_t(Rows) * (std::max(s.rows, t.rows) > Rows ? 2 : 1), jobs = lines * moe::Picks + 1;
  return clear(p.work, q.work, moe::Counts * 4, moe::Counts * 4) && clear(p.scores, q.scores, s.rows * moe::Scored * 48, t.rows * moe::Scored * 48) &&
         clear(p.middle, q.middle, jobs * lines * moe::Dims<C>::Middle * 2, jobs * lines * moe::Dims<C>::Middle * 2);
}

template <int C, class Loader = weights::Half>
round_list_t make_list(const round_launch_t* in, int32_t count, void* list, int32_t room) {
  auto* const words = static_cast<uint4*>(list);
  const auto at = [&](int turn) -> HalfT<C, Loader>& { return *reinterpret_cast<HalfT<C, Loader>*>(words + turn * Words); };
  int turns = 0, taken = 0, first = 0;  // first: the chain's; more than two there are not
  for (; taken < count; ++taken) {
    if (in[taken].kind == Tap) {
      const auto& d = *static_cast<const draft_sized_tap_t*>(in[taken].door);
      if (turns == first) break;
      walked::TurnT<C, Loader>& turn = at(turns - 1).turn;
      const bool has_down = [&] {
        if constexpr (!Loader::Scaled) return turn.down != nullptr;
        else return turn.down.codes != nullptr;
      }();
      if (!has_down || turn.taps || d.hidden != Hidden || d.rows != turn.rows || d.input != turn.hidden) break;
      turn.taps = static_cast<::half*>(d.taps) + d.tap * Hidden;
      continue;
    }
    if (turns == Turns || (turns + 1) * Steps > room) break;
    HalfT<C, Loader> next{};
    const void* const door = in[taken].door;
    bool ok = false;
    if constexpr (C == Cards) {
      if (in[taken].kind == State) ok = begin(next, *static_cast<const state_qwen_delta_t*>(door));
      else if (in[taken].kind == Experts) ok = begin(next, *static_cast<const experts_qwen_moe_t*>(door));
    } else if constexpr (!Loader::Scaled) {
      if (in[taken].kind == StateOne) ok = begin(next, *static_cast<const state_qwen_delta_one_t*>(door));
      else if (in[taken].kind == ExpertsOne) ok = begin(next, *static_cast<const experts_qwen_moe_one_t*>(door));
    } else {
      if (in[taken].kind == StateTwelveOne) ok = begin(next, *static_cast<const state_qwen_delta_twelve_one_t*>(door));
      else if (in[taken].kind == ExpertsTwelveOne) ok = begin(next, *static_cast<const experts_qwen_moe_twelve_one_t*>(door));
    }
    if (!ok) break;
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
  return {turns ? taken : 0, turns * Steps, first * Steps, C, Loader::Scaled ? 1 : 0, rows > Rows ? Most : Rows};
}
}  // namespace

int32_t round_qwen_layers(const round_qwen_layers_t* d, void* queue) {
  if (d->steps < Steps || d->steps % Steps || d->steps > Steps * Turns || d->second < 0 || d->second % Steps || d->second >= d->steps ||
      d->rows < Rows || d->rows > Most || bad_ptrs(d->list, d->counts))
    return refuse("round_qwen_layers", "no such list");
  const bool many = d->rows > Rows;
  return launch_together("round_qwen_layers", d->second ? (many ? layers<2, Blocks / 2> : layers<1, Blocks / 2>) : many ? layers<2, Blocks> : layers<1, Blocks>, Blocks, 256 * Sides, *d, queue);
}

int32_t round_qwen_layers_one(const round_qwen_layers_one_t* d, void* queue) {
  if (d->steps < Steps || d->steps % Steps || d->steps > Steps * Turns || d->second < 0 || d->second % Steps || d->second >= d->steps ||
      d->rows < Rows || d->rows > Most || bad_ptrs(d->list, d->counts))
    return refuse("round_qwen_layers_one", "no such list");
  const bool many = d->rows > Rows;
  return launch_together("round_qwen_layers_one", d->second ? (many ? layers_one<2, Blocks / 2> : layers_one<1, Blocks / 2>) : many ? layers_one<2, Blocks> : layers_one<1, Blocks>, Blocks, 256 * Sides, *d, queue);
}

int32_t round_qwen_layers_twelve_one(const round_qwen_layers_twelve_one_t* d, void* queue) {
  if (d->steps < Steps || d->steps % Steps || d->steps > Steps * Turns || d->second < 0 || d->second % Steps || d->second >= d->steps ||
      d->rows < Rows || d->rows > Most || bad_ptrs(d->list, d->counts))
    return refuse("round_qwen_layers_twelve_one", "no such list");
  const bool many = d->rows > Rows;
  return launch_together("round_qwen_layers_twelve_one",
                         d->second ? (many ? layers_twelve_one<2, Blocks / 2> : layers_twelve_one<1, Blocks / 2>) : many ? layers_twelve_one<2, Blocks> : layers_twelve_one<1, Blocks>,
                         Blocks, 256 * Sides, *d, queue);
}

round_list_t round_qwen_layers_list(const round_launch_t* in, int32_t count, void* list, int32_t room) {
  if (!in || count < 1 || !list || uintptr_t(list) % 16) return refuse("round_qwen_layers_list", "missing launches or aligned list"), round_list_t{};
  if (in[0].kind == StateTwelveOne || in[0].kind == ExpertsTwelveOne) return make_list<1, weights::Twelve>(in, count, list, room);
  if (in[0].kind == StateOne || in[0].kind == ExpertsOne) return make_list<1>(in, count, list, room);
  return make_list<Cards>(in, count, list, room);
}
