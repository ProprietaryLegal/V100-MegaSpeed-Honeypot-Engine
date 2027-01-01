// SPDX-License-Identifier: Apache-2.0
// Twelve-bit projection, output and mixer weights for a Qwen4 indexed attention layer on one card (links/qwen_heads.cuh + links/qwen_twelve.cuh).
#include "../links/qwen_choice.cuh"

#include "../common/door.hpp"
#include "../include/attention_doors.h"

#include <cmath>

namespace {
using namespace honeypot;
namespace heads = qwen::heads;
namespace mixer = qwen::mixer;
namespace weights = qwen::weights;
using qwen::Crew;
using qwen::Sides;

struct LaunchTwelve {
  attention_qwen_heads_twelve_one_t d;
  qwen::Groups chats;
};

template <int Eights>
struct Hall {
  union {
    struct {
      qwen::Product<Eights> carrying;
      union {
        heads::Scoring scoring;
        heads::NarrowingT<1> narrowing;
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

template <int Eights>
__global__ void __launch_bounds__(256 * Sides, Crew / Sides / 80) layer_twelve_one(const __grid_constant__ LaunchTwelve launch) {
  using D = heads::Dims<1>;
  const attention_qwen_heads_twelve_one_t& d = launch.d;
  const auto post = [](void* p) { return static_cast<qwen::PostT<1>*>(p); };
  const auto halves = [](const void* p) { return static_cast<const half*>(p); };
  const auto codes = [](const void* p) { return static_cast<const uint4*>(p); };
  const auto choice = [](void* p) { return static_cast<heads::ChoiceT<1>*>(p); };
  const heads::RoundT<1> a{0, d.rows, launch.chats, d.state, halves(d.hidden), nullptr, halves(d.qnorm), halves(d.knorm), halves(d.iqnorm), halves(d.iknorm),
                           nullptr, static_cast<heads::WorkT<1>*>(d.work), choice(d.far), nullptr, nullptr, nullptr, static_cast<half*>(d.keys), static_cast<half*>(d.values), static_cast<half*>(d.index), static_cast<const char*>(d.letters),
                           size_t(d.stride), d.first, d.places, d.angles, d.table, halves(d.past), static_cast<half*>(d.history)};
  const weights::Twelve::Source mat{codes(d.matrix), d.scale[0]}, out_mat{codes(d.last), d.scale[1]};
  const mixer::RoundT<1, weights::Twelve> next{
      0,
      d.rows,
      1,
      d.state,
      post(d.post),
      nullptr,
      nullptr,
      nullptr,
      static_cast<float*>(d.wide),
      halves(d.mix_norm),
      {codes(d.mix_down), d.scale[2]},
      {codes(d.mix_up), d.scale[3]},
      halves(d.mix_block),
      static_cast<half*>(d.mixed),
      static_cast<float*>(d.gains),
      static_cast<mixer::WorkT<1>*>(d.mix_work),
  };
  extern __shared__ uint4 room[];
  auto& hall = *reinterpret_cast<Hall<Eights>*>(room);
  heads::WorkT<1>& work = *a.work;
  const int t = threadIdx.x, own = blockIdx.x * Sides + qwen::side();
  bool far = false;
  if (const int chat = t & 31; chat < a.chats.count) {
    const int first = *a.template letter<int>(chat, a.first);
    const heads::Lines c(a.chats, chat, first);
    far = c.near() < c.rows;
    if (t < 32) hall.first[chat] = first;
  }
  far = __any_sync(~0u, far);
  const heads::NowT<1> now(a, qwen::look4(&work.page));
  unsigned number = 0;
  const auto ask = [&] { if (!t) number = atomicAdd(&work.next, 1u); };
  const auto turn = [&] {
    __syncthreads();
    if (!t) hall.number = number;
    __syncthreads();
    return hall.number;
  };
  constexpr int NearCarriers = Eights == 1 ? 48 : Crew / Sides;
  if (far || int(blockIdx.x) < NearCarriers) {
    heads::carry_with<Eights, weights::Twelve, NearCarriers>(a, mat, hall.first_parts.carrying, now, own, far, ask, [&](int part) {
      if (!far || part >= 2 * Crew) return;
      if (part < Crew) heads::score(a, hall.first_parts.scoring, now, hall.first);
      else heads::narrow(a, hall.first_parts.narrowing, now, hall.first, int(blockIdx.x));
    });
  } else {
    ask();
  }
  if (far) heads::tell_pages(a, hall.telling, now, hall.first), ask();
  const auto lines = [&](int chat) { return heads::Lines(a.chats, chat, hall.first[chat]); };
  const auto of_row = [&](int row) { return lines(a.chats.chat(row)); };
  const auto fresh = [](mixer::RoundT<1, weights::Twelve> all) {
    asm volatile("" : "+r"(all.rank));
    return all;
  };
#pragma unroll 1
  for (int n = turn();; n = turn()) {
    int do_read = 0, r_part = 0, r_group = 0, r_told = 0, r_chat = 0;
    int do_gather = 0, g_row = 0, g_head = 0;
    if (a.chats.count == 1) {
      // Single-chat L2-hot pipeline: read g0, read g1, gather c0, read g2, gather c1, read g3, gather c2..c3, last.
      // Keeps each group's found.sums (1-2 MB) resident in L2 from read to gather and overlaps gather/last with read.
      const int sh = lines(0).shares(), gblks = a.rows * 2;
      int k = n;
      if (k < 2 * sh) {
        do_read = 1, r_part = k % sh, r_group = k / sh;
      } else if ((k -= 2 * sh) < gblks) {
        do_gather = 1;
        const int p = k * Sides + qwen::side();
        g_row = p / 4, g_head = p % 4;
      } else if ((k -= gblks) < sh) {
        do_read = 1, r_part = k, r_group = 2;
      } else if ((k -= sh) < gblks) {
        do_gather = 1;
        const int p = k * Sides + qwen::side();
        g_row = p / 4, g_head = 4 + p % 4;
      } else if ((k -= gblks) < sh) {
        do_read = 1, r_part = k, r_group = 3;
      } else if ((k -= sh) < 2 * gblks) {
        do_gather = 1;
        const int p = k * Sides + qwen::side(), grp = 2 + p / (a.rows * 4), in_g = p % (a.rows * 4);
        g_row = in_g / 4, g_head = grp * 4 + in_g % 4;
      } else {
        n = k - 2 * gblks;
      }
    } else {
      int chat = 0, told = 0;
#pragma unroll 1
      for (; chat < a.chats.count; ++chat) {
        const heads::Lines c = lines(chat);
        const int reads = c.shares() * D::GroupsPerShare;
        if (n < reads) break;
        n -= reads, told += c.near() < c.rows ? c.pages() : 0;
      }
      if (chat < a.chats.count) {
        do_read = 1, r_chat = chat, r_part = n / D::GroupsPerShare, r_group = n % D::GroupsPerShare, r_told = told;
      } else if (int p = n * Sides + qwen::side(); p < a.rows * D::Heads) {
        do_gather = 1, g_row = p / D::Heads, g_head = p % D::Heads;
      } else {
        n -= a.rows * (D::Heads / Sides);
      }
    }
    if (do_read) {
      heads::read(a, hall.reading, now, lines(r_chat), r_part, r_group, r_told, ask);
      continue;
    }
    if (do_gather) {
      const heads::Lines c = of_row(g_row);
      heads::gather(a, hall.gathering[qwen::side()], now, g_row, g_head, c.first + g_row - c.row, ask);
      continue;
    }
    int part = n * Sides + qwen::side();
    if (part < mixer::Outs) {
      qwen::last<Eights, weights::Twelve>(fresh(next), out_mat, now.own.output, hall.last, part, ask);
      continue;
    }
    part -= mixer::Outs;
    if (part < mixer::block_parts<Eights>(next)) {
      mixer::block_part(fresh(next), hall.mixing, part / Sides, ask);
      continue;
    }
    part -= mixer::block_parts<Eights>(next);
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

Kernels few_twelve_one(int(sizeof(Hall<1>)), layer_twelve_one<1>), many_twelve_one(int(sizeof(Hall<2>)), layer_twelve_one<2>);
}  // namespace

int32_t attention_qwen_heads_twelve_one(const attention_qwen_heads_twelve_one_t* d, void* queue) {
  if (d->room < heads::Leaf || d->room > heads::ChatPages<1> * heads::Leaf || d->room % heads::Leaf) return refuse("attention_qwen_heads_twelve_one", "invalid room");
  for (const int at : {d->stride, d->first, d->places, d->angles, d->table})
    if (at < 0 || at % 16) return refuse("attention_qwen_heads_twelve_one", "letters at odd places");
  for (int i = 0; i < 4; ++i)
    if (!std::isfinite(d->scale[i]) || d->scale[i] <= 0.f) return refuse("attention_qwen_heads_twelve_one", "invalid twelve-bit scale");
  if (bad_ptrs(d->state, d->post, d->far, d->hidden, d->matrix, d->qnorm, d->knorm, d->iqnorm, d->iknorm, d->letters, d->past, d->history, d->keys, d->values, d->index, d->last, d->wide, d->mix_norm, d->mix_down, d->mix_up, d->gains, d->mix_work, d->work) ||
      bad_opts(d->mix_block, d->mixed))
    return refuse("attention_qwen_heads_twelve_one", "null or misaligned pointer");
  LaunchTwelve all{*d, {}};
  if (!d->mixed) all.d.mixed = all.d.hidden;
  if (const char* wrong = qwen::take(all.chats, d->rows, d->slots, d->which, d->counts)) return refuse("attention_qwen_heads_twelve_one", wrong);
  return launch_together("attention_qwen_heads_twelve_one", d->rows > qwen::Rows ? layer_twelve_one<2> : layer_twelve_one<1>, Crew / Sides, 256 * Sides, all, queue);
}
