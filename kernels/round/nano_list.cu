// SPDX-License-Identifier: Apache-2.0
#include "nano_lists.cuh"

namespace honeypot::nano {
namespace {

// Every door of a layer begins with its rows, but for those that begin with a mail.
int rows_of(const round_launch_t& in) {
  switch (Door(in.kind)) {
    case Door::Wide: return static_cast<const links_nano_wide_t*>(in.door)->rows;
    case Door::Latent: return static_cast<const links_nano_latent_t*>(in.door)->rows;
    default: return *static_cast<const int32_t*>(in.door);
  }
}

class List : Lists {
 public:
  List(const round_launch_t* in, int count, int room, int most) : Lists(room, most) {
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
        inquire(done_[Main], a, nullptr, nullptr);
        push(Main, Op::Keys, a.rows, a.rows, Keys{a, nullptr, nullptr});
        return 1;
      }
      default: return 0;
    }
  }

  int write(void* out) {
    if (raw_) finish();
    if (last_[Main] >= 0) steps_[Main][last_[Main]].as<Take>().raise = used_[Main];
    raise_side();
    return Lists::write(out);
  }

 private:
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
    if (few(a) && a.width == D && a.columns == 132) {
      push(Main, Op::Columns, a.rows, 17 * eights(), Columns{h(a.input), h(a.matrix), a.columns, static_cast<half*>(a.output), a.columns});
      return 1;
    }
    return product(in, left);
  }

  int look(const round_launch_t* in, int left) {
    const Door kinds[] = {Door::Project, Door::Project, Door::Keys, Door::Project, Door::Project, Door::Sparse};
    if (left < 6) return 0;
    for (int i = 0; i < 6; ++i)
      if (Door(in[i].kind) != kinds[i] || !in[i].door) return 0;
    const auto &kv = get<multiply_half_rows_t>(in), &raw = get<multiply_half_rows_t>(in + 1), &q = get<multiply_half_rows_t>(in + 3), &iq = get<multiply_half_rows_t>(in + 4);
    const auto& keys = get<attention_index_keys_t>(in + 2);
    const auto& all = get<attention_sparse_mqa_t>(in + 5);
    if (!few(kv) || raw.rows != kv.rows || q.rows != kv.rows || iq.rows != kv.rows || keys.rows != kv.rows || all.rows != kv.rows || kv.columns != 2 * HeadWidth || raw.columns != 132 ||
        q.columns != Heads * HeadWidth || iq.columns != 2 * HeadWidth || !searches(all) || kv.width != D || raw.width != D || q.width != D || iq.width != D || raw.input != kv.input ||
        q.input != kv.input || iq.input != keys.normalized || keys.input != kv.input || keys.kv != kv.output || keys.raw != raw.output || all.q != q.output || all.iq != iq.output ||
        all.raw != raw.output || all.cache != keys.cache)
      return 0;
    look_back(keys, h(kv.matrix), h(q.matrix), h(raw.matrix), h(iq.matrix), all, kv.rows);
    return 6;
  }

  int wide(const round_launch_t* in, int left) {
    const auto& a = get<links_nano_wide_t>(in);
    const int parts = parts_of(a.width);
    if (!few(a) || links::wrong_mail(a, a.rows) || a.columns != D || a.streams != 3 || !a.retention || !a.write || !!a.norm != !!a.output || !!a.read != !!a.norm || !parts) return 0;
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

  const state_gdp_t* raw_ = nullptr;  // the mixer whose values nobody has normed yet
};
}  // namespace
}  // namespace honeypot::nano

extern "C" round_list_t round_nano_list(const round_launch_t* in, int32_t count, void* list, int32_t room) {
  using namespace honeypot;
  if (!in || count < 1 || !list || uintptr_t(list) % alignof(walk::Step) || room < 1)
    return refuse("round_nano_list", "missing launches or aligned list"), round_list_t{};
  if (in->door && nano::Door(in->kind) == nano::Door::Prior) return nano::draft_list(in, count, list, room);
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
