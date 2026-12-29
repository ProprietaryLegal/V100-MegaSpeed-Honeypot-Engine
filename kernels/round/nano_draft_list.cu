// SPDX-License-Identifier: Apache-2.0
// The drafter's launches of a round as the runner makes them (crates/nano/src/round.rs, propose), and the walk through all of them.
#include "../head/codes.cuh"
#include "nano_lists.cuh"

namespace honeypot::nano {
namespace {

constexpr int MostLevels = 3, MostGuesses = 24;

// From the words of some rows to their keys.
struct Intake {
  const links_table_t* table;
  const norm_rms_t *word, *hidden;
  const draft_pair_t* pair;
  const multiply_half_rows_t* join;
  const norm_rms_t *input, *shortcut;  // the second only for rows that guess
  const multiply_half_rows_t *kv, *raw;
  const draft_nano_keys_t* keys;
};
// One guess for each chat.
struct Level {
  const draft_branch_t* branch;
  Intake in;
  const multiply_half_rows_t *q, *iq;
  const draft_nano_search_t* search;
  const links_nano_wide_t *mixed, *fed;
  const round_launch_t *experts, *shared;  // four launches, and two
  const multiply_half_rows_t* reduced;
  const head_guess_t* guess;
  const links_tiles_t* tiles;
  const head_winner_t* winner;
};

class Reader {
 public:
  Reader(const round_launch_t* in, int count) : at(in), end(in + count) {}
  const round_launch_t *at, *end;

  template <class T>
  bool next(Door kind, const T*& to) {
    if (at == end || Door(at->kind) != kind || !at->door) return false;
    to = static_cast<const T*>(at++->door);
    return true;
  }
  bool next(int many, const round_launch_t*& to) {
    if (end - at < many) return false;
    to = at, at += many;
    return true;
  }
  bool next(Intake& in, bool guesses) {
    return next(Door::Table, in.table) && next(Door::Rms, in.word) && next(Door::Rms, in.hidden) && next(Door::Pair, in.pair) && next(Door::Project, in.join) && next(Door::Rms, in.input) &&
           (!guesses || next(Door::Rms, in.shortcut)) && next(Door::Project, in.kv) && next(Door::Project, in.raw) && next(Door::DraftKeys, in.keys);
  }
  bool next(Level& l) {
    return next(Door::Branch, l.branch) && next(l.in, true) && next(Door::Project, l.q) && next(Door::Project, l.iq) && next(Door::DraftSparse, l.search) && next(Door::Wide, l.mixed) &&
           next(4, l.experts) && next(2, l.shared) && next(Door::Wide, l.fed) && next(Door::Project, l.reduced) && next(Door::Guess, l.guess) && next(Door::Tiles, l.tiles) &&
           next(Door::Winner, l.winner);
  }
};

bool plain(const norm_rms_t& n, int rows, const void* input) { return n.rows == rows && n.width == D && n.eps == 1e-5f && !n.gemma && n.input == input; }
bool product(const multiply_half_rows_t& p, int rows, const void* input, int width, int columns) { return p.rows == rows && p.input == input && p.width == width && p.columns == columns; }

bool fits(const Intake& in, int rows, const void* before) {
  return in.table->rows == rows && in.table->cards == 4 && in.table->width == D && in.table->entries == head::Columns && plain(*in.word, rows, in.table->output) && plain(*in.hidden, rows, before) && in.pair->rows == rows &&
         in.pair->embedding == in.word->output && in.pair->hidden == in.hidden->output && product(*in.join, rows, in.pair->joined, 2 * D, D) && plain(*in.input, rows, in.join->output) &&
         (!in.shortcut || plain(*in.shortcut, rows, in.join->output)) && product(*in.kv, rows, in.input->output, D, 2 * HeadWidth) && product(*in.raw, rows, in.input->output, D, 132) &&
         in.keys->rows == rows && in.keys->input == in.input->output && in.keys->kv == in.kv->output && in.keys->raw == in.raw->output;
}
// The walk keeps the rows of a round and those that guess beside each other: that goes where the launches use the same rooms for both.
bool beside(const Intake& a, const Intake& b) {
  return a.pair->joined == b.pair->joined && a.join->output == b.join->output && a.join->matrix == b.join->matrix && a.input->output == b.input->output && a.kv->output == b.kv->output &&
         a.raw->output == b.raw->output && a.keys->normalized == b.keys->normalized && a.keys->cache == b.keys->cache && a.keys->places == b.keys->places && a.table->shard == b.table->shard;
}
bool sums(const links_nano_wide_t& a, int rows, const void* input, const void* wide) {
  return a.rows == rows && a.input == input && a.wide == wide && a.streams == 1 && a.columns == D && a.cards == 4 && a.norm && a.output && !a.read && !links::wrong_mail(a, rows);
}
bool fits(const Level& l, int number, const Level* before, const draft_prior_t& prior, const Intake& context) {
  const auto& b = *l.branch;
  const int rows = b.groups;
  const auto& s = *l.search;
  const auto& gate = *static_cast<const experts_choose_ten_t*>(l.experts->door);
  return rows >= 1 && rows <= MostGuesses && b.level == number && b.rows == prior.rows && b.pitch == prior.pitch && b.target == prior.target && b.where_at == prior.where_at &&
         b.tokens == context.table->word && fits(l.in, rows, b.previous) && beside(l.in, context) && l.in.keys->places == b.places && l.in.table->word == b.word &&
         (!before || (b.last == before->winner->best && b.hidden == before->fed->output && b.positions == before->branch->positions)) &&
         product(*l.q, rows, l.in.input->output, D, Heads * HeadWidth) && product(*l.iq, rows, l.in.keys->normalized, D, 2 * HeadWidth) && s.rows == rows && s.heads == Heads && s.where_at == b.positions &&
         s.q == l.q->output && s.iq == l.iq->output && s.raw == l.in.raw->output && s.cache == l.in.keys->cache && s.pages <= Team * MostShare / 16 &&
         sums(*l.mixed, rows, s.output, l.in.join->output) && !l.mixed->routed && l.mixed->output == l.in.input->output && gate.rows == rows && gate.shortcut == l.in.shortcut->output &&
         Door(l.shared->kind) == Door::Project && l.shared->door && static_cast<const multiply_half_rows_t*>(l.shared->door)->input == l.mixed->output &&
         sums(*l.fed, rows, static_cast<const multiply_half_rows_t*>(l.shared->door)->output, l.in.join->output) && l.fed->routed && l.fed->mail0 == l.mixed->mail0 &&
         l.fed->output == l.in.input->output && product(*l.reduced, rows, l.fed->output, D, 768) && l.guess->rows == rows && l.guess->first == l.in.table->rank * l.in.table->entries && l.in.table->rank == l.mixed->rank && l.guess->projected == l.reduced->output && l.guess->input == l.fed->output &&
         l.tiles->rows == rows && l.tiles->input == l.guess->offers && l.winner->rows == rows && l.winner->offers == l.tiles->output;
}

class Guessing : Lists {
 public:
  Guessing(int room, int most, const draft_prior_t& prior, const Intake& context, const Level& first)
      : Lists(room, most), prior_(prior), in_(context), mail_(links::mail_of(*first.mixed)), joined_(static_cast<half*>(const_cast<void*>(context.pair->joined))),
        wide_(static_cast<half*>(context.join->output)), input_(static_cast<half*>(context.input->output)), guesses_(first.branch->groups) {
    push(Main, Op::Turns, 0, Team, TurnsStep{mail_});
    push(Side, Op::Turns, 0, Team, TurnsStep{links::mail_of(*static_cast<const links_nano_latent_t*>(first.experts[3].door))});
  }

  // The rows that guess have the first places everywhere, those of the round the ones behind. As many as the program has room for go together. In the cache a row of the round that came behind a wrong
  // word lies where the first guess of its chat will lie: that one is written later.
  bool together() const { return guesses_ + prior_.rows <= most_; }

  // What needs no product: the words, and what the layers left before them.
  void start(const Level& level) {
    const auto& b = *level.branch;
    const int rows = prior_.rows;
    const auto began = done_[Main];
    int at = 0;
    const auto place = [&](Step& step) {
      if (at + step.blocks > Team) at = 0;
      step.first = at, step.wants[Main] = began, at += step.blocks;
    };
    const Checked checked{static_cast<const int2*>(b.ranges), static_cast<const int*>(b.ask), static_cast<const int*>(b.best), static_cast<const int*>(b.tokens), static_cast<const int2*>(b.where_at)};
    place(push(Main, Op::Start, guesses_, guesses_, Start{checked, h(prior_.target), static_cast<int2*>(b.positions), static_cast<int*>(b.places), h(level.in.hidden->weight), joined_, b.pitch}));
    place(push(Main, Op::Prior, rows, rows, Prior{prior_, h(in_.hidden->weight), joined_, guesses_}));
    place(push(Main, Op::Words, guesses_, guesses_, Words{mail_, words(level.in, WordLines), checked}));
    place(push(Main, Op::Words, rows, rows, Words{mail_, words(in_, WordLines + 2 * guesses_), {nullptr, nullptr, nullptr, static_cast<const int*>(in_.table->word), nullptr}}));
    if (together()) {
      place(push(Main, Op::Join, guesses_ + rows, guesses_ + rows, Join{mail_, joined_, nullptr, WordLines}));
    } else {
      place(push(Main, Op::Join, guesses_, guesses_, Join{mail_, joined_, nullptr, WordLines}));
      place(push(Main, Op::Join, rows, rows, Join{mail_, joined_ + size_t(guesses_) * 2 * D, nullptr, WordLines + 2 * guesses_}));
    }
  }

  // The rows of the round by themselves leave their keys.
  void context() {
    const int rows = prior_.rows, from = guesses_;
    settle(in_, from, rows, 0);
    const auto keys = keys_of(in_, from, rows);
    const auto before = done_[Main];
    dense(Main, rows, Dense{h(keys.input), D, 16, 0, 0, 2 * HeadWidth, 2 * HeadWidth, {h(in_.kv->matrix), nullptr}, Put::Halves, Put::Halves, {const_cast<void*>(keys.kv), nullptr}, {}, 0});
    index(before, keys, h(in_.raw->matrix));
    push(Main, Op::Keys, rows, rows, Keys{keys, nullptr, nullptr});
  }

  // One guess. `beside`: rows of the round that go with it up to their keys. False if a launch is none that a walk does.
  bool guess(const Level& l, int beside, const Level* next) {
    const int rows = guesses_;
    const auto& s = *l.search;
    settle(l.in, 0, rows + beside, rows);
    shortcut_ = done_[Main];
    look_back(keys_of(l.in, 0, rows + beside), h(l.in.kv->matrix), h(l.q->matrix), h(l.in.raw->matrix), h(l.iq->matrix),
              attention_sparse_mqa_t{rows, s.heads, s.pages, s.slots, s.chats, s.where_at, s.table, s.q, s.iq, s.raw, s.cache, s.picked, s.scores, s.output}, rows);
    if (!experts(l.experts, 4)) return false;
    take(*l.mixed);
    if (product(l.shared, 2) != 2) return false;
    take(*l.fed);
    // Where the next guess stands. It writes where the search of this one reads: that is through.
    const auto fed = done_[Main];
    if (next) {
      const auto& b = *next->branch;
      push(Side, Op::Again, rows, rows, Again{static_cast<int2*>(b.positions), static_cast<int*>(b.places), h(l.fed->output), h(next->in.hidden->weight), joined_, b.pitch}).wants[Main] = fed;
    }
    dense(Main, rows, Dense{h(l.reduced->input), D, 16, 0, 0, 768, 768, {h(l.reduced->matrix), nullptr}, Put::Halves, Put::Halves, {l.reduced->output, nullptr}, {}, 0});
    // Both chains look at the words, and who has done that tells nobody but the step that waits for all.
    const auto reduced = done_[Main];
    push(Side, Op::Guess, rows, Team, Guess{*l.guess}).wants[Main] = reduced;
    push(Main, Op::Guess, rows, Team, Guess{*l.guess});
    Table table = words(next ? next->in : l.in, WordLines);
    if (!next) table.shard = nullptr;
    push(Main, Op::Best, rows, rows, Best{mail_, table, static_cast<const uint64_t*>(l.guess->offers), static_cast<const int2*>(l.branch->positions)}).wants[Side] = done_[Side];
    push(Main, Op::Join, rows, rows, Join{mail_, next ? joined_ : nullptr, static_cast<int*>(l.winner->best), WordLines});
    return true;
  }

  int write(void* out) {
    steps_[Main][last_[Main]].as<TakeOne>().raise = used_[Main];
    raise_side();
    return Lists::write(out);
  }

 private:
  static Table words(const Intake& in, int first) { return {h(in.table->shard), h(in.word->weight), in.table->entries, in.table->words, first}; }

  static attention_index_keys_t keys_of(const Intake& in, int from, int rows) {
    const auto& k = *in.keys;
    return behind({rows, k.slots, k.places, k.input, k.kv, k.raw, k.qw, k.qb, k.kw, k.kb, k.normalized, k.cache}, from, rows);
  }

  // Words and what came before them through one matrix, a quarter of its columns on each card, and what the layer reads of that.
  void settle(const Intake& in, int from, int rows, int asking) {
    constexpr int Part = D / 4;
    const Dense work{joined_ + size_t(from) * 2 * D, 2 * D, 16, 0, 0, Part, Part, {h(in.join->matrix) + size_t(mail_.rank) * Part * 2 * D, nullptr}, Put::Exact, Put::Exact, {}, mail_, PartLines + from};
    Step& product = dense(Main, rows, work, free());
    product.wants[Side] = done_[Side];
    const auto began = product.wants[Main];
    const auto late = done_[Main] - product.blocks / 4;
    Settle settle{mail_, wide_ + size_t(from) * D, {{h(in.input->weight), input_ + size_t(from) * D}, {}}, PartLines + from, asking, late};
    if (asking) settle.next[1] = {h(in.shortcut->weight), static_cast<half*>(in.shortcut->output)};
    Step& step = push(Main, Op::Settle, rows, rows, settle);
    step.first = apart(rows), step.wants[Main] = began, step.wants[Side] = done_[Side];
  }

  // A part of the layer for its one stream.
  void take(const links_nano_wide_t& a) {
    const int parts = parts_of(a.width);
    const Dense work{h(a.input), a.width, parts, 0, 0, D, D, {h(a.matrix), nullptr}, Put::Words, Put::Words, {}, mail_, used_[Main]};
    const auto began = dense(Main, a.rows, work, free()).wants[Main];
    TakeOne take{mail_, wide_, h(a.routed), h(a.norm), static_cast<half*>(a.output), used_[Main]++, 0, {}, 8 * parts};
    take.late[Main] = done_[Main] - steps_[Main].back().blocks / 4;
    take.late[Side] = a.routed ? done_[Side] : 0;
    last_[Main] = int(steps_[Main].size());
    Step& step = push(Main, Op::TakeOne, a.rows, a.rows, take);
    step.first = apart(a.rows), step.wants[Main] = began;
  }
  // Few rows are taken by blocks that a product leaves free, more by the last ones when their part of it is done.
  int free() const { return most_ == FewRows ? Team - FewRows : Team; }
  int apart(int rows) const { return most_ == FewRows ? Team - FewRows : Team - rows; }

  const draft_prior_t& prior_;
  const Intake& in_;
  const Mail mail_;
  half *const joined_, *const wide_, *const input_;
  const int guesses_;
};
}  // namespace

round_list_t draft_list(const round_launch_t* in, int count, void* list, int room) {
  const auto none = [](const char* why) { return refuse("round_nano_list", why), round_list_t{}; };
  Reader from(in, count);
  const draft_prior_t* prior;
  Intake context{};
  if (!from.next(Door::Prior, prior) || !from.next(context, false) || prior->rows < 1 || prior->rows > MoreRows || !fits(context, prior->rows, prior->previous) || context.keys->places != prior->places)
    return none("the drafter's keys begin in another way");
  Level levels[MostLevels];
  int many = 0, used = 0;
  for (Level level{}; many < MostLevels && from.next(level) && fits(level, many, many ? levels + many - 1 : nullptr, *prior, context); level = {}) levels[many++] = level, used = int(from.at - in);
  if (!many) return none("no guess behind the drafter's keys");
  if (levels[0].mixed->most < Lines) return none("the mail has no lines for words");
  if (room < 4 * used) return none("no room for the steps");
  const int most = std::max(prior->rows, levels[0].branch->groups) > FewRows ? MoreRows : FewRows;
  Guessing made(room, most, *prior, context, levels[0]);
  made.start(levels[0]);
  if (!made.together()) made.context();
  for (int i = 0; i < many; ++i)
    if (!made.guess(levels[i], i == 0 && made.together() ? prior->rows : 0, i + 1 < many ? levels + i + 1 : nullptr)) return none("a guess that no walk makes");
  return {used, made.write(list), 0, 0, 1, most};
}
}  // namespace honeypot::nano
