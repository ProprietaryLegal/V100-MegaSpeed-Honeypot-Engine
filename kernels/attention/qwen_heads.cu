// SPDX-License-Identifier: Apache-2.0
// All of a layer of heads that comes before its experts, on one of four cards in one launch: a block on each processor, whose two sides begin with
// the projection (links/qwen_heads.cuh). Between its parts the blocks choose what the rows far in a chat read (links/qwen_choice.cuh). Then they take
// parts by number: the reading of the cache, the last matrix, the mixer behind it (links/qwen_mixer.cuh), and what has to be kept. A part waits
// only for what all blocks do before they ask for a number, or for lower numbers, here or on another card: so nobody waits for ever.
#include "../links/qwen_choice.cuh"

#include "../common/door.hpp"
#include "../include/attention_doors.h"

namespace {
using namespace honeypot;
namespace heads = qwen::heads;
namespace mixer = qwen::mixer;
using qwen::Crew;
using qwen::Sides;

template <class D>
struct LaunchT {
  D d;
  qwen::Groups chats;
};

template <int Eights, int C = qwen::Cards>
struct Hall {
  union {
    struct {
      qwen::Product<Eights> carrying;
      union {
        heads::Scoring scoring;
        heads::NarrowingT<C> narrowing;
      };
    } first_parts;
    heads::Telling telling;
    heads::Reading reading;
    heads::Gathering gathering[Sides];
    heads::Keeping keeping[Sides];
    qwen::Last<Eights> last;
    mixer::Hall<Eights> mixing[Sides];
  };
  int first[qwen::Chats], number;
};
static_assert(sizeof(Hall<1>) <= 96 << 10 && sizeof(Hall<2>) <= 96 << 10);
static_assert(sizeof(Hall<1, 1>) <= 96 << 10 && sizeof(Hall<2, 1>) <= 96 << 10);

template <int Eights, int C>
__device__ __forceinline__ void layer_body(const heads::RoundT<C>& a, const mixer::RoundT<C>& next) {
  using D = heads::Dims<C>;
  extern __shared__ uint4 room[];
  auto& hall = *reinterpret_cast<Hall<Eights, C>*>(room);
  heads::WorkT<C>& work = *a.work;
  const int t = threadIdx.x, own = blockIdx.x * Sides + qwen::side();
  // A chat a lane: does it have a row that chooses?
  bool far = false;
  if (const int chat = t & 31; chat < a.chats.count) {
    const int first = *a.template letter<int>(chat, a.first);
    const heads::Lines c(a.chats, chat, first);
    far = c.near() < c.rows;
    if (t < 32) hall.first[chat] = first;
  }
  far = __any_sync(~0u, far);
  const heads::NowT<C> now(a, qwen::look4(&work.page));
  unsigned number = 0;
  // Whoever asks early gets a number that he is late for, and nobody else can take it: so each asks when only little is left to do.
  const auto ask = [&] { if (!t) number = atomicAdd(&work.next, 1u); };
  const auto turn = [&] {
    __syncthreads();
    if (!t) hall.number = number;
    __syncthreads();
    return hall.number;
  };
  constexpr int Busy = heads::FarAgain / Sides;  // blocks with three parts; the others have one
  heads::carry(a, hall.first_parts.carrying, now, own, far, ask, [&](int part) {
    if constexpr (C == 1) {
      if (!far || part >= 2 * Crew) return;
      if (part < Crew) heads::score(a, hall.first_parts.scoring, now, hall.first);
      else heads::narrow(a, hall.first_parts.narrowing, now, hall.first, int(blockIdx.x));
    } else {
      if (!far || part >= Crew + heads::FarAgain) return;
      if (part >= 0 && part < Crew) heads::score(a, hall.first_parts.scoring, now, hall.first);
      else heads::narrow(a, hall.first_parts.narrowing, now, hall.first, int(blockIdx.x) - Busy);
    }
  });
  if (far) heads::tell_pages(a, hall.telling, now, hall.first), ask();
  const auto lines = [&](int chat) { return heads::Lines(a.chats, chat, hall.first[chat]); };
  const auto of_row = [&](int row) { return lines(a.chats.chat(row)); };
  // The card's number is read again for each part, as self(): what hangs on it is then worked out there, and not kept in registers through all of them.
  const auto fresh = [](mixer::RoundT<C> all) {
    asm volatile("" : "+r"(all.rank));
    return all;
  };
  // A number is a part for the block or one for each side.
#pragma unroll 1
  for (int n = turn();; n = turn()) {
    int chat = 0, told = 0;
#pragma unroll 1
    for (; chat < a.chats.count; ++chat) {
      const heads::Lines c = lines(chat);
      const int reads = c.shares() * D::GroupsPerShare;
      if (n < reads) break;
      n -= reads, told += c.near() < c.rows ? c.pages() : 0;
    }
    if (chat < a.chats.count) {
      heads::read(a, hall.reading, now, lines(chat), n / D::GroupsPerShare, n % D::GroupsPerShare, told, ask);
      continue;
    }
    int part = n * Sides + qwen::side();
    if (part < a.rows * D::Heads) {
      const int row = part / D::Heads;
      const heads::Lines c = of_row(row);
      heads::gather(a, hall.gathering[qwen::side()], now, row, part % D::Heads, c.first + row - c.row, ask);
      continue;
    }
    part -= a.rows * D::Heads;
    if (part < mixer::Outs) {
      qwen::last<Eights>(fresh(next), a.last, now.own.output, hall.last, part, ask);
      continue;
    }
    part -= mixer::Outs;
    if (part < mixer::parts(next)) {
      mixer::part(fresh(next), hall.mixing[qwen::side()], part, ask);
      continue;
    }
    part -= mixer::parts(next);
    if (part >= (a.rows + 1) / Sides * Sides) break;
    ask();
    const heads::Lines c = of_row(min(part, a.rows - 1));
    heads::keep(a, hall.keeping[qwen::side()], now, c, part < a.rows ? part - c.row : c.rows);
  }
  if (!t && count_up(&work.through) == unsigned(gridDim.x) - 1) {
    work.next = work.through = 0;
    ++work.page, work.choice += far;
    mixer::turn_page(next);
  }
}

template <int Eights>
__global__ void __launch_bounds__(256 * Sides, Crew / Sides / 80) layer(const __grid_constant__ LaunchT<attention_qwen_heads_t> launch) {
  const attention_qwen_heads_t& d = launch.d;
  const auto post = [](void* p) { return static_cast<qwen::Post*>(p); };
  const auto halves = [](const void* p) { return static_cast<const half*>(p); };
  const auto choice = [](void* p) { return static_cast<heads::Choice*>(p); };
  const heads::Round a{d.rank, d.rows, launch.chats, d.state, halves(d.hidden), halves(d.matrix), halves(d.qnorm), halves(d.knorm), halves(d.iqnorm), halves(d.iknorm),
                       halves(d.last), static_cast<heads::Work*>(d.work), choice(d.far0), choice(d.far1), choice(d.far2), choice(d.far3), static_cast<half*>(d.keys), static_cast<half*>(d.values), static_cast<half*>(d.index), static_cast<const char*>(d.letters),
                       size_t(d.stride), d.first, d.places, d.angles, d.table, halves(d.past), static_cast<half*>(d.history)};
  const mixer::Round next{d.rank, d.rows, 1, d.state, post(d.post0), post(d.post1), post(d.post2), post(d.post3), static_cast<float*>(d.wide),
                          halves(d.mix_norm), halves(d.mix_down), halves(d.mix_up), halves(d.mix_block), static_cast<half*>(d.mixed),
                          static_cast<float*>(d.gains), static_cast<mixer::Work*>(d.mix_work)};
  layer_body<Eights, qwen::Cards>(a, next);
}

template <int Eights>
__global__ void __launch_bounds__(256 * Sides, Crew / Sides / 80) layer_one(const __grid_constant__ LaunchT<attention_qwen_heads_one_t> launch) {
  const attention_qwen_heads_one_t& d = launch.d;
  const auto post = [](void* p) { return static_cast<qwen::PostT<1>*>(p); };
  const auto halves = [](const void* p) { return static_cast<const half*>(p); };
  const auto choice = [](void* p) { return static_cast<heads::ChoiceT<1>*>(p); };
  const heads::RoundT<1> a{0, d.rows, launch.chats, d.state, halves(d.hidden), halves(d.matrix), halves(d.qnorm), halves(d.knorm), halves(d.iqnorm), halves(d.iknorm),
                           halves(d.last), static_cast<heads::WorkT<1>*>(d.work), choice(d.far), nullptr, nullptr, nullptr, static_cast<half*>(d.keys), static_cast<half*>(d.values), static_cast<half*>(d.index), static_cast<const char*>(d.letters),
                           size_t(d.stride), d.first, d.places, d.angles, d.table, halves(d.past), static_cast<half*>(d.history)};
  const mixer::RoundT<1> next{0, d.rows, 1, d.state, post(d.post), nullptr, nullptr, nullptr, static_cast<float*>(d.wide),
                              halves(d.mix_norm), halves(d.mix_down), halves(d.mix_up), halves(d.mix_block), static_cast<half*>(d.mixed),
                              static_cast<float*>(d.gains), static_cast<mixer::WorkT<1>*>(d.mix_work)};
  layer_body<Eights, 1>(a, next);
}

Kernels few(int(sizeof(Hall<1, qwen::Cards>)), layer<1>), many(int(sizeof(Hall<2, qwen::Cards>)), layer<2>),
    few_one(int(sizeof(Hall<1, 1>)), layer_one<1>), many_one(int(sizeof(Hall<2, 1>)), layer_one<2>);
}  // namespace

int32_t attention_qwen_heads(const attention_qwen_heads_t* d, void* queue) {
  const void* posts[] = {d->post0, d->post1, d->post2, d->post3, d->far0, d->far1, d->far2, d->far3};
  for (int i = 0; i < 8; ++i)
    for (int j = 0; j < i; ++j)
      if (posts[i] == posts[j]) return refuse("attention_qwen_heads", "two cards share a post");
  for (const int at : {d->stride, d->first, d->places, d->angles, d->table})
    if (at % 16) return refuse("attention_qwen_heads", "letters at odd places");
  LaunchT<attention_qwen_heads_t> all{*d, {}};
  if (!d->mixed) all.d.mixed = all.d.hidden;  // the mixer's rows come when all cards have what every projection went into
  if (const char* wrong = qwen::take(all.chats, d->rows, d->slots, d->which, d->counts)) return refuse("attention_qwen_heads", wrong);
  return launch_together("attention_qwen_heads", d->rows > qwen::Rows ? layer<2> : layer<1>, Crew / Sides, 256 * Sides, all, queue);
}

int32_t attention_qwen_heads_one(const attention_qwen_heads_one_t* d, void* queue) {
  if (d->room < heads::Leaf || d->room > heads::ChatPages<1> * heads::Leaf || d->room % heads::Leaf) return refuse("attention_qwen_heads_one", "invalid room");
  for (const int at : {d->stride, d->first, d->places, d->angles, d->table})
    if (at < 0 || at % 16) return refuse("attention_qwen_heads_one", "letters at odd places");
  if (bad_ptrs(d->state, d->post, d->far, d->hidden, d->matrix, d->qnorm, d->knorm, d->iqnorm, d->iknorm, d->letters, d->past, d->history, d->keys, d->values, d->index, d->last, d->wide, d->mix_norm, d->mix_down, d->mix_up, d->gains, d->mix_work, d->work) ||
      bad_opts(d->mix_block, d->mixed))
    return refuse("attention_qwen_heads_one", "null or misaligned pointer");
  LaunchT<attention_qwen_heads_one_t> all{*d, {}};
  if (!d->mixed) all.d.mixed = all.d.hidden;
  if (const char* wrong = qwen::take(all.chats, d->rows, d->slots, d->which, d->counts)) return refuse("attention_qwen_heads_one", wrong);
  return launch_together("attention_qwen_heads_one", d->rows > qwen::Rows ? layer_one<2> : layer_one<1>, Crew / Sides, 256 * Sides, all, queue);
}
