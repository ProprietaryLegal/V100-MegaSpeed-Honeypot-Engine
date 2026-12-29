// SPDX-License-Identifier: Apache-2.0
// What both lists of Nano's walks do: nano_list.cu that of the model's layers, nano_draft_list.cu that of the drafter's.
#pragma once
#include "nano_list.cuh"
#include <algorithm>
#include <new>
#include <vector>

namespace honeypot::nano {

enum Chain { Main, Side };

class Lists {
 protected:
  Lists(int room, int most) : room_(room), most_(most) {}

  // The main chain, a step that ends it, the side chain; the first step says where that begins, as a number below nothing: of any other step the same field is what it wants of the third count.
  int write(void* out) {
    push(Main, Op::End, 0, 0, 0);
    Step* const to = static_cast<Step*>(out);
    int n = 0;
    for (const auto& chain : steps_)
      for (const Step& step : chain) new (to + n++) Step(step);
    to[0].spare = -int(steps_[Main].size());
    return n;
  }

  template <class T>
  static const T& get(const round_launch_t* p) { return *static_cast<const T*>(p->door); }
  static const half* h(const void* p) { return static_cast<const half*>(p); }
  template <class T>
  bool few(const T& d) const { return d.rows >= 1 && d.rows <= most_; }
  int eights() const { return most_ / 8; }
  int size() const { return int(steps_[Main].size() + steps_[Side].size()) + 1; }

  template <class T>
  Step& push(Chain chain, Op op, int rows, int blocks, const T& data) {
    Step& step = steps_[chain].emplace_back();
    step.kind = static_cast<walk::Kind>(op);
    step.first = 0;
    step.blocks = std::min(blocks, Team);
    step.rows = rows;
    step.tells = chain;
    step.wants[chain] = done_[chain];
    step.wants[!chain] = chain == Side ? shortcut_ : 0;
    step.as<T>() = data;
    done_[chain] += step.blocks;
    return step;
  }
  // Few columns: two warps a strip, or too few bytes are on their way; for more than eight rows several have one anyway. The strips lie as evenly over the blocks as they go.
  Step& dense(Chain chain, int rows, Dense work, int most = Team) {
    const int strips = work.columns / 8;
    work.team = most_ == FewRows && work.parts == 16 && strips < 4 * Team ? 2 : 1;
    work.each = std::min((strips + most - 1) / most, most_ == FewRows ? BlockWarps / work.team : 2 * BlockWarps / eights());
    if (work.put == Put::Sigmoids) work.each = std::min(work.each, BlockWarps / eights());
    return push(chain, Op::Dense, rows, (strips + work.each - 1) / work.each, work);
  }

  // A product of the main chain that a launch of its own asks for, with the squares behind it if they come next. So many launches, or none.
  int product(const round_launch_t* in, int left) {
    const auto& a = get<multiply_half_rows_t>(in);
    if (!few(a) || (a.width != D && a.width != 2 * D) || a.columns < 8 || a.columns % 8) return 0;
    const bool squared = left > 1 && Door(in[1].kind) == Door::Square && in[1].door && get<experts_squared_t>(in + 1).hidden == a.output &&
                         get<experts_squared_t>(in + 1).width == a.columns && get<experts_squared_t>(in + 1).rows == a.rows;
    dense(Main, a.rows, Dense{h(a.input), a.width, 16, 0, 0, a.columns, a.columns, {h(a.matrix), nullptr}, squared ? Put::Squares : Put::Halves, Put::Halves, {a.output, nullptr}, {}, 0});
    return squared ? 2 : 1;
  }

  // A layer that looks back: the keys of `rows` rows, and for the first `asking` of them all that comes behind. Whether a text is longer than what a head looks at the blocks see for themselves: only
  // then they make the queries of a search, and search.
  void look_back(const attention_index_keys_t& keys, const half* kv, const half* q, const half* raw, const half* iq, const attention_sparse_mqa_t& all, int asking) {
    const int rows = keys.rows;
    const auto before = done_[Main];
    const bool longer = all.pages * 16 > MostKeys, few = longer && most_ == FewRows;
    // What a search asks hangs on the layer's input alone, so that goes beside the first products: made ready by a block for each row, which tells the third count, and multiplied by those that wait for
    // it. Of few rows each block has one share: forty-eight the product of the keys and the queries, sixteen that of the search, sixteen the index keys. Of many it is a matter of how much a block
    // can multiply, so each has some of all. Who has told the third count says nothing to a step that waits for the products, or nobody could say whose shares are done.
    constexpr int Asking = 16;
    int inquired = 0;
    const auto inquiry = [&](int behind_these) {
      inquire(before, behind(keys, 0, asking), raw + 128 * D, all.where_at).first = behind_these - asking;
      inquired = beside_ += asking;
    };
    if (few) inquiry(Team - Asking);
    dense(Main, rows, Dense{h(keys.input), D, 16, 0, 0, (2 + Heads) * HeadWidth, 2 * HeadWidth, {kv, q}, Put::Halves, Put::Halves, {const_cast<void*>(keys.kv), const_cast<void*>(all.q)}, {}, 0},
          few ? Team - 2 * Asking : Team);
    index(before, keys, raw);
    if (longer && !few) inquiry(Team);
    if (longer) {
      Dense asks{h(keys.normalized), D, 16, 0, 0, 2 * HeadWidth, 2 * HeadWidth, {iq, nullptr}, Put::Halves, Put::Halves, {const_cast<void*>(all.iq), nullptr}, {}, 0};
      asks.texts = all.where_at;
      Step& step = beside(dense(Main, asking, asks, few ? Asking : Team));
      step.kind = static_cast<walk::Kind>(Op::Asks), step.wants[Main] = before, step.spare = inquired, step.first = few ? Team - 2 * Asking : 0;
    }
    // First those of the others: one of them may lie where a row that asks leaves its own (nano_draft_list.cu).
    if (rows > asking) aside(push(Main, Op::Keys, rows - asking, rows - asking, Keys{behind(keys, asking, rows - asking), nullptr, nullptr}));
    aside(push(Main, Op::Keys, asking, asking, Keys{behind(keys, 0, asking), longer ? static_cast<float*>(all.scores) : nullptr, longer ? all.where_at : nullptr}));
    // Of few rows a block has few leaves, or many blocks would have nothing. A search needs all blocks.
    const Look look{all, asking == 1 ? 1 : asking == 2 ? 2 : asking <= 4 ? 4 : MostLeaves};
    push(Main, Op::Look, asking, longer ? Team : asking * (Leaves / look.leaves), look).spare = longer ? beside_ : 0;
    push(Main, Op::Gather, asking, asking * Heads * halves_of(look.leaves), look);
  }
  // The launch for some of its rows.
  static attention_index_keys_t behind(attention_index_keys_t keys, int from, int rows) {
    const auto on = [&](const void* room, int each) { return static_cast<half*>(const_cast<void*>(room)) + size_t(from) * each; };
    keys.rows = rows, keys.places = static_cast<const int*>(keys.places) + from, keys.input = on(keys.input, D), keys.kv = on(keys.kv, 2 * HeadWidth), keys.raw = on(keys.raw, 132);
    keys.normalized = on(keys.normalized, D);
    return keys;
  }
  // On the last blocks: the first ones have most of the products.
  static Step& aside(Step& step) {
    step.first = Team - step.blocks;
    return step;
  }
  void index(uint32_t before, const attention_index_keys_t& keys, const half* raw) {
    aside(push(Main, Op::Columns, keys.rows, 16 * eights(), Columns{h(keys.input), raw, 128, static_cast<half*>(const_cast<void*>(keys.raw)), 132})).wants[Main] = before;
  }
  Step& inquire(uint32_t before, const attention_index_keys_t& keys, const half* weights, const void* texts) {
    Step& step = push(Main, Op::Inquire, keys.rows, keys.rows, Inquire{h(keys.input), h(keys.qw), h(keys.qb), weights, static_cast<half*>(const_cast<void*>(keys.normalized)),
                                                          static_cast<half*>(const_cast<void*>(keys.raw)), texts});
    step.wants[Main] = before;
    return step;
  }
  // The step pushed last tells the third count, not the main chain's.
  Step& beside(Step& step) {
    step.tells = Third;
    done_[Main] -= step.blocks, beside_ += step.blocks;
    return step;
  }
  static bool searches(const attention_sparse_mqa_t& all) { return all.heads == Heads && all.pages <= Team * MostShare / 16; }

  // The side chain's part of a layer, four launches: the router, the ten experts of each row, and what they give to all cards.
  int experts(const round_launch_t* in, int left) {
    if (left < 4 || Door(in[1].kind) != Door::Project || Door(in[2].kind) != Door::Experts || Door(in[3].kind) != Door::Latent || !in[1].door || !in[2].door || !in[3].door) return 0;
    const auto& gate = get<experts_choose_ten_t>(in);
    const auto& down = get<multiply_half_rows_t>(in + 1);
    const auto& expert = get<experts_latent_t>(in + 2);
    const auto& up = get<links_nano_latent_t>(in + 3);
    if (!few(gate) || down.rows != gate.rows || expert.rows != gate.rows || up.rows != gate.rows || down.width != D || down.columns != Latents || down.input != gate.shortcut ||
        down.output != expert.x || expert.ids != gate.ids || expert.gains != gate.gains || expert.width != 1024 || up.input != expert.output || links::wrong_mail(up, up.rows) || up.columns != Latents)
      return 0;
    const int rows = gate.rows;
    // Until the first products come, their room holds the scores.
    float* const scores = static_cast<float*>(expert.mid);
    float* const sums = reinterpret_cast<float*>(static_cast<half*>(expert.mid) + rows * Choices * 1024);
    dense(Side, rows, Dense{h(gate.shortcut), D, 16, 0, 0, Scores + Latents, Scores, {h(gate.gate), h(down.matrix)}, Put::Sigmoids, Put::Halves, {scores, down.output}, {}, 0});
    // Where the main chain has no share in the recurrence, a search or a take: a processor keeps 128 KB of program text, and these steps have much of it.
    const auto apart = [](Step& step) { step.first = std::min(64, Team - step.blocks); };
    apart(push(Side, Op::Choose, rows, rows, Router{scores, static_cast<const float*>(gate.bias), static_cast<int*>(gate.ids), static_cast<float*>(gate.gains)}));
    const auto bytes = [](const void* p) { return static_cast<const uint8_t*>(p); };
    Experts all{static_cast<const int*>(gate.ids), h(expert.x), {bytes(expert.w1), bytes(expert.w2)}, {bytes(expert.s1), bytes(expert.s2)}, static_cast<half*>(expert.mid), sums};
    push(Side, Op::Experts, rows, Team, all);
    apart(push(Side, Op::Combine, rows, (rows * 3 + 1) / 2, Combine{links::mail_of(up), static_cast<const float*>(gate.gains), sums, used_[Side]}));
    last_[Side] = int(steps_[Side].size());
    apart(push(Side, Op::Norm, rows, rows, Norm{links::mail_of(up), h(up.norm), static_cast<half*>(up.mid), used_[Side]++, 0}));
    dense(Side, rows, Dense{h(up.mid), Latents, 8, 0, 0, D, D, {h(up.matrix), nullptr}, Put::Halves, Put::Halves, {up.output, nullptr}, {}, 0});
    return 4;
  }
  // Behind the last of these: the last exchange of a walk says in the mail how many there were.
  void raise_side() {
    if (last_[Side] >= 0) steps_[Side][last_[Side]].as<Norm>().raise = used_[Side];
  }

  // The parts in which links_nano_wide adds up a row of this width; none for a width that it does not have.
  static int parts_of(int width) {
    return width == 384 ? 12 : width == 768 ? 8 : width == 1024 || width == 2048 || width == 3072 || width == 6144 ? 16 : 0;
  }

  std::vector<Step> steps_[2];
  int room_, most_;  // steps that there is room for; rows of the program that will go through them
  uint32_t done_[2] = {}, shortcut_ = 0;
  int beside_ = 0;  // how far the third count will be
  int used_[2] = {}, last_[2] = {-1, -1};  // how often the wide and the latent mail were used, and the last step that takes from each
};

// The list of the drafter's walk, if the launches begin with the drafter's. None but whole levels.
round_list_t draft_list(const round_launch_t* in, int count, void* list, int room);

}  // namespace honeypot::nano
