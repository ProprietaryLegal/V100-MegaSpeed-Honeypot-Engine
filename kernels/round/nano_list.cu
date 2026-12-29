// SPDX-License-Identifier: Apache-2.0
#include "nano_list.cuh"
#include <algorithm>
#include <new>
#include <vector>

namespace honeypot::nano {
namespace {
enum Chain { Main, Side };

// Every door of a layer begins with its rows, but for those that begin with a mail.
int rows_of(const round_launch_t& in) {
  switch (Door(in.kind)) {
    case Door::Wide: return static_cast<const links_nano_wide_t*>(in.door)->rows;
    case Door::Latent: return static_cast<const links_nano_latent_t*>(in.door)->rows;
    default: return *static_cast<const int32_t*>(in.door);
  }
}

class List {
 public:
  List(const round_launch_t* in, int count, int room, int most) : room_(room), most_(most) {
    const links_nano_wide_t* wide = nullptr;
    const links_nano_latent_t* latent = nullptr;
    for (int i = 0; i < count && in[i].door; ++i) {
      if (!wide && Door(in[i].kind) == Door::Wide) wide = &get<links_nano_wide_t>(in + i);
      if (!latent && Door(in[i].kind) == Door::Latent) latent = &get<links_nano_latent_t>(in + i);
    }
    if (wide) push(Main, Op::Turns, 0, Team, TurnsStep{links::mail_of(*wide)});
    if (latent) push(Side, Op::Turns, 0, Team, TurnsStep{links::mail_of(*latent)});
  }

  // So many launches, from the first on, as the next steps do; 0 if the walk ends before them.
  int take(const round_launch_t* in, int left) {
    if (!in->door || size() + 8 > room_) return 0;
    if (raw_ && !(Door(in->kind) == Door::Wide && norms_itself(get<links_nano_wide_t>(in)))) finish();
    switch (Door(in->kind)) {
      case Door::Project: {
        const int looks = look(in, left);
        return looks ? looks : project(in, left);
      }
      case Door::Read: {
        const auto& a = get<state_read_three_t>(in);
        if (!few(a)) return 0;
        after_side(push(Main, Op::Read, a.rows, a.rows, a), a.output);
        return 1;
      }
      case Door::State: {
        const auto& a = get<state_gdp_t>(in);
        if (!few(a) || (a.heads != 6 && a.heads != 12) || a.groups < 1 || a.groups > a.rows) return 0;
        push(Main, Op::Recur, a.rows, a.groups * a.heads * 4, a);
        raw_ = &a;
        return 1;
      }
      case Door::Wide: return wide(in, left);
      case Door::Choose: return experts(in, left);
      case Door::Keys: {
        const auto& a = get<attention_index_keys_t>(in);
        if (!few(a)) return 0;
        push(Main, Op::Keys, a.rows, a.rows, Keys{a, nullptr});
        return 1;
      }
      default: return 0;
    }
  }

  // The main chain, a step that ends it, the side chain; the first step says where that begins.
  int write(void* out) {
    if (raw_) finish();
    if (last_[Main] >= 0) steps_[Main][last_[Main]].as<Take>().raise = used_[Main];
    if (last_[Side] >= 0) steps_[Side][last_[Side]].as<Norm>().raise = used_[Side];
    push(Main, Op::End, 0, 0, 0);
    Step* const to = static_cast<Step*>(out);
    int n = 0;
    for (const auto& chain : steps_)
      for (const Step& step : chain) new (to + n++) Step(step);
    to[0].spare = int(steps_[Main].size());
    return n;
  }

 private:
  template <class T>
  static const T& get(const round_launch_t* p) { return *static_cast<const T*>(p->door); }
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
    work.each = std::min((strips + most - 1) / most, BlockWarps / work.team);
    if (work.put == Put::Sigmoids) work.each = std::min(work.each, BlockWarps / eights());
    return push(chain, Op::Dense, rows, (strips + work.each - 1) / work.each, work);
  }
  // A step of the main chain that writes what the side chain reads begins when that is through. The next round of the side chain begins behind it.
  void after_side(Step& step, const void* output) {
    if (!output) return;
    step.wants[Side] = done_[Side];
    shortcut_ = done_[Main];
  }

  // The mixer's values are normed by a step of their own, or by the blocks that multiply them, where these have room for the rows.
  void finish() {
    push(Main, Op::Finish, raw_->rows, (raw_->rows * raw_->heads + 7) / 8, *raw_);
    raw_ = nullptr;
  }
  bool norms_itself(const links_nano_wide_t& a) const { return most_ == FewRows && a.input == raw_->output && a.rows == raw_->rows && a.width == raw_->heads * 64 && a.rows * (a.width + 8) <= 4096; }

  int project(const round_launch_t* in, int left) {
    const auto& a = get<multiply_half_rows_t>(in);
    if (!few(a) || (a.width != D && a.width != 2 * D)) return 0;
    if (a.columns == 132) {
      push(Main, Op::Columns, a.rows, 17 * eights(), Columns{h(a.input), h(a.matrix), a.columns, static_cast<half*>(a.output), a.columns, nullptr});
      return 1;
    }
    if (a.columns < 8 || a.columns % 8) return 0;
    const bool squared = left > 1 && Door(in[1].kind) == Door::Square && in[1].door && get<experts_squared_t>(in + 1).hidden == a.output &&
                         get<experts_squared_t>(in + 1).width == a.columns && get<experts_squared_t>(in + 1).rows == a.rows;
    dense(Main, a.rows, Dense{h(a.input), a.width, 16, 0, 0, a.columns, a.columns, {h(a.matrix), nullptr}, squared ? Put::Squares : Put::Halves, Put::Halves, {a.output, nullptr}, {}, 0});
    return squared ? 2 : 1;
  }

  // A layer that looks back, from its keys to what it gives. Whether a text is longer than what a head looks at the blocks see for themselves: only then they make the queries of a search, and search.
  int look(const round_launch_t* in, int left) {
    const Door kinds[] = {Door::Project, Door::Project, Door::Keys, Door::Project, Door::Project, Door::Sparse};
    if (left < 6) return 0;
    for (int i = 0; i < 6; ++i)
      if (Door(in[i].kind) != kinds[i] || !in[i].door) return 0;
    const auto &kv = get<multiply_half_rows_t>(in), &raw = get<multiply_half_rows_t>(in + 1), &q = get<multiply_half_rows_t>(in + 3), &iq = get<multiply_half_rows_t>(in + 4);
    const auto& keys = get<attention_index_keys_t>(in + 2);
    const auto& all = get<attention_sparse_mqa_t>(in + 5);
    if (!few(kv) || raw.rows != kv.rows || q.rows != kv.rows || iq.rows != kv.rows || keys.rows != kv.rows || all.rows != kv.rows || kv.columns != 2 * HeadWidth || raw.columns != 132 ||
        q.columns != Heads * HeadWidth || all.heads != Heads || all.pages > Team * MostShare / 16 || kv.width != D || raw.width != D || q.width != D || raw.input != kv.input || q.input != kv.input ||
        keys.input != kv.input || keys.kv != kv.output || keys.raw != raw.output || all.q != q.output || all.iq != iq.output || all.cache != keys.cache)
      return 0;
    const auto before = done_[Main];
    dense(Main, kv.rows, Dense{h(kv.input), D, 16, 0, 0, kv.columns + q.columns, kv.columns, {h(kv.matrix), h(q.matrix)}, Put::Halves, Put::Halves, {kv.output, q.output}, {}, 0});
    const bool longer = all.pages * 16 > MostKeys;
    // Beside the product, on the blocks that it leaves free.
    Step& index = push(Main, Op::Columns, kv.rows, 16 * eights(), Columns{h(raw.input), h(raw.matrix), 128, static_cast<half*>(raw.output), raw.columns, longer ? all.where_at : nullptr});
    index.first = Team - index.blocks;
    index.wants[Main] = before;
    push(Main, Op::Keys, kv.rows, kv.rows, Keys{keys, longer ? static_cast<float*>(all.scores) : nullptr});
    if (longer) {
      // They want the rows as keys_step() has normed them. These blocks tell nobody: they are through when all meet for the search.
      Dense asks{h(iq.input), D, 16, 0, 0, iq.columns, iq.columns, {h(iq.matrix), nullptr}, Put::Halves, Put::Halves, {iq.output, nullptr}, {}, 0};
      asks.texts = all.where_at;
      const auto told = done_[Main];
      dense(Main, kv.rows, asks).kind = static_cast<walk::Kind>(Op::Asks);
      done_[Main] = told;
    }
    // A search needs all blocks.
    push(Main, Op::Score, kv.rows, longer ? Team : kv.rows * (all.pages * 16 / KeyTile), all);
    push(Main, Op::Value, kv.rows, kv.rows * Slices, all);
    return 6;
  }

  int wide(const round_launch_t* in, int left) {
    const auto& a = get<links_nano_wide_t>(in);
    if (!few(a) || links::wrong_mail(a, a.rows) || a.columns != D || a.streams != 3 || !a.retention || !a.write || !!a.norm != !!a.output || !!a.read != !!a.norm ||
        (a.width != 384 && a.width != 768 && a.width != 1024 && a.width != 2048 && a.width != 3072 && a.width != 6144)) return 0;
    const int parts = a.width == 384 ? 12 : a.width == 768 ? 8 : 16;
    Dense work{h(a.input), a.width, parts, 0, 0, D, D, {h(a.matrix), nullptr}, Put::Words, Put::Words, {}, links::mail_of(a), used_[Main]};
    if (raw_) work.raw = static_cast<const float*>(raw_->gated), work.norm = h(raw_->norm), raw_ = nullptr;
    // Few rows are taken by blocks that the product leaves free, more by the last ones when their part of it is done.
    const int apart = most_ == FewRows ? Team - FewRows : Team - a.rows;
    const auto began = dense(Main, a.rows, work, most_ == FewRows ? apart : Team).wants[Main];
    Take take{links::mail_of(a), static_cast<half*>(a.wide), h(a.write), h(a.retention), h(a.routed), {{h(a.read), h(a.norm), static_cast<half*>(a.output)}, {}}, used_[Main]++, 0, {}, 8 * parts};
    const state_read_three_t* more = left > 1 && a.output && Door(in[1].kind) == Door::Read && in[1].door ? &get<state_read_three_t>(in + 1) : nullptr;
    if (more && (more->wide != a.wide || more->rows != a.rows || more->output == a.output)) more = nullptr;
    if (more) take.next[1] = {h(more->read), h(more->norm), static_cast<half*>(more->output)};
    // The words say themselves when they are there: this only sees to it that nobody looks for them all the time that the product takes.
    take.late[Main] = done_[Main] - steps_[Main].back().blocks / 4;
    // The last take of a layer writes what the side chain has read, and that begins its next round behind it.
    const bool closes = a.output && (more || a.routed);
    if (closes || a.routed) take.late[Side] = done_[Side];
    last_[Main] = int(steps_[Main].size());
    Step& step = push(Main, Op::Take, a.rows, a.rows, take);
    // The streams are there since the product began.
    step.first = apart;
    step.wants[Main] = began;
    if (closes) shortcut_ = done_[Main];
    return more ? 2 : 1;
  }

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
    const auto aside = [](Step& step) { step.first = std::min(64, Team - step.blocks); };
    aside(push(Side, Op::Choose, rows, rows, Router{scores, static_cast<const float*>(gate.bias), static_cast<int*>(gate.ids), static_cast<float*>(gate.gains)}));
    const auto bytes = [](const void* p) { return static_cast<const uint8_t*>(p); };
    Experts all{static_cast<const int*>(gate.ids), h(expert.x), {bytes(expert.w1), bytes(expert.w2)}, {bytes(expert.s1), bytes(expert.s2)}, static_cast<half*>(expert.mid), sums};
    push(Side, Op::Experts, rows, Team, all);
    aside(push(Side, Op::Combine, rows, (rows * 3 + 1) / 2, Combine{links::mail_of(up), static_cast<const float*>(gate.gains), sums, used_[Side]}));
    last_[Side] = int(steps_[Side].size());
    aside(push(Side, Op::Norm, rows, rows, Norm{links::mail_of(up), h(up.norm), static_cast<half*>(up.mid), used_[Side]++, 0}));
    dense(Side, rows, Dense{h(up.mid), Latents, 8, 0, 0, D, D, {h(up.matrix), nullptr}, Put::Halves, Put::Halves, {up.output, nullptr}, {}, 0});
    return 4;
  }

  static const half* h(const void* p) { return static_cast<const half*>(p); }

  std::vector<Step> steps_[2];
  int room_, most_;  // steps that there is room for; rows of the program that will go through them
  uint32_t done_[2] = {}, shortcut_ = 0;
  const state_gdp_t* raw_ = nullptr;  // the mixer whose values nobody has normed yet
  int used_[2] = {}, last_[2] = {-1, -1};  // how often the wide and the latent mail were used, and the last step that takes from each
};
}  // namespace
}  // namespace honeypot::nano

extern "C" round_list_t round_nano_list(const round_launch_t* in, int32_t count, void* list, int32_t room) {
  using namespace honeypot;
  if (!in || count < 1 || !list || uintptr_t(list) % alignof(walk::Step) || room < 1)
    return refuse("round_nano_list", "missing launches or aligned list"), round_list_t{};
  // The rows of the first launch say which of the two programs it will be: all launches of a walk are for that one.
  const int most = in->door && nano::rows_of(*in) > nano::FewRows ? nano::MoreRows : nano::FewRows;
  nano::List made(in, count, std::min(room, 16384), most);
  int used = 0;
  while (used < count) {
    const int n = made.take(in + used, count - used);
    if (!n) break;
    used += n;
  }
  if (!used) return refuse("round_nano_list", "no supported Nano prefix"), round_list_t{};
  return {used, made.write(list), 0, 0, 0, most};
}
