// SPDX-License-Identifier: Apache-2.0
// Makes the list of a walk from the launches of a round. Each launch becomes one step, an attention two, and each step waits for all before it: so a walk does
// what the launches would have done in one queue. This is for the host alone.
#include "list.h"

#include <cstring>
#include <new>

#include "../include/draft_doors.h"
#include "../include/links_doors.h"
#include "../include/norm_doors.h"
#include "draft.cuh"
#include "head.cuh"
#include "look.cuh"
#include "shared.cuh"
#include "twelve.cuh"

namespace honeypot::walk {
namespace {

// The steps as they are written down: what the lists of the target's layers and of the drafter's have in common.
class Steps {
 public:
  int steps() const { return count_; }

 protected:
  // `opens`: there is a step before the first one, which looks up how often the rows were sent before.
  Steps(void* to, int room, bool opens) : steps_(static_cast<Step*>(to)), room_(room), opens_(opens) {}
  ~Steps() = default;
  virtual void open() = 0;

  // `shares`: how often its blocks will say that they have done one.
  Step& step(Kind kind, int rows, int first, int blocks, int shares) {
    if (!count_ && opens_ && kind != Kind::Turns) open();
    Step& s = *new (steps_ + count_++) Step{};
    s.kind = kind;
    s.first = first;
    s.blocks = blocks;
    s.rows = rows;
    rows_ = max(rows_, rows);
    s.wants[0] = done_;
    done_ += uint32_t(shares);
    return s;
  }
  const char* full(int more) const { return count_ + more + (!count_ && opens_) > room_ ? "the list has no room for more" : nullptr; }

  static constexpr int Nowhere = 1 << 30;
  static Places one_place(void* to, int columns, float scale, float up = 0.f) {
    return {{static_cast<half*>(to)}, {0, Nowhere, Nowhere, Nowhere}, {columns}, {scale * Undone}, up * Undone};
  }
  static Places places_of(const Parts& parts, int& panels) {
    Places places{};
    int k = 0;
    for (const Part& p : {parts.q, parts.gate, parts.k, parts.v}) {
      places.to[k] = p.output;
      places.first[k] = panels;
      places.columns[k] = p.columns;
      places.scale[k++] = p.scale;
      panels += p.columns / Panel;
    }
    return places;
  }
  // The matrix that a launch has behind its rows.
  struct Behind {
    Places places{};
    int panels = 0;
    bool together = false;  // gate and up
  };
  template <class Door>
  static Behind behind(const Door& d) {
    Behind b;
    const auto part = [&](void* to, int columns, int k) { return Part{static_cast<half*>(to), to ? columns : 0, d.next_scale[k] * Undone}; };
    if (links::What(d.what) == links::What::Split) {
      b.places = places_of({part(d.q, d.more_columns, 0), part(d.gate, d.more_columns, 1), part(d.k, d.kv_columns, 2), part(d.v, d.kv_columns, 3)}, b.panels);
    } else if (links::What(d.what) != links::What::Nothing) {
      b = {one_place(d.q, d.more_columns, d.next_scale[0], d.next_scale[1]), 2 * d.more_columns / Panel, true};
    }
    return b;
  }

  // On several cards: a matrix that this card has its columns of.
  const char* within(const void* codes, const void* scales, const void* bases, const void* input, int width, int panels, bool together, int parts, int rows, const Places& places) {
    if (parts != 1 && parts != 2 && parts != 4 && parts != 8) return "on several cards the parts of a matrix meet in a block: 1, 2, 4 or 8";
    const int units = together ? panels / 2 : panels, across = BlockWarps / parts, blocks = (units + across - 1) / across;
    if (blocks > Blocks) return TooMany;
    if (const char* what = full(1)) return what;
    step(Kind::Within, rows, 0, blocks, blocks).as<WithinStep>() = {
        {static_cast<const uint2*>(codes), static_cast<const uint8_t*>(scales), static_cast<const uint8_t*>(bases), static_cast<const half*>(input), width / 16, units, parts, 1,
         together ? units : 0},
        places};
    return nullptr;
  }
  static constexpr const char* TooMany = "more parts and columns than a walk has blocks for";

  // The head of a card that has its columns of it.
  static bool is_head(const multiply_plain_t& d) { return d.parts == 1 && head_fits(d.width, d.columns / Panel); }
  const char* head(const multiply_plain_t& d) {
    if (const char* what = full(1)) return what;
    step(Kind::Head, d.rows, 0, Blocks, Blocks).as<HeadStep>() = {static_cast<const uint2*>(d.codes), static_cast<const uint8_t*>(d.scales), static_cast<const uint8_t*>(d.bases),
                                                                  static_cast<const half*>(d.input), static_cast<half*>(d.output), d.columns / Panel, d.columns, d.scale * Undone};
    return nullptr;
  }

  Step* const steps_;
  const int room_;
  const bool opens_;
  int count_ = 0, rows_ = 0;
  uint32_t done_ = 0;
};

class List : public Steps {
 public:
  // `shared`: a launch in which this card and others share a matrix, if there is one; then the whole list is for the program of several cards.
  List(void* to, int room, Mail mail) : Steps(to, room, mail.cards != 0), cards_(mail.cards ? mail.cards : 1), mail_(mail) {}

  // Takes a launch in, or says why it cannot stand in this walk and leaves the list as it was.
  const char* add(const round_launch_t& l) {
    // The one-card program has no room for the paired product's registers.
    if (cards_ == 1 && l.kind >= ROUND_TWELVE_ROWS && l.kind <= ROUND_TWELVE_SHARED)
      return "one-card fp12 products use their own launches";
    switch (l.kind) {
      case ROUND_SPLIT: return add(*static_cast<const multiply_split_t*>(l.door));
      case ROUND_PLAIN: return add(*static_cast<const multiply_plain_t*>(l.door));
      case ROUND_SILU: return add(*static_cast<const multiply_silu_t*>(l.door));
      case ROUND_WINDOW: return add_look<true>(*static_cast<const attention_round_window_t*>(l.door));
      case ROUND_ALL: return add_look<false>(*static_cast<const attention_round_all_t*>(l.door));
      case ROUND_WINDOWS: return add_look<true>(*static_cast<const attention_rounds_window_t*>(l.door));
      case ROUND_ALLS: return add_look<false>(*static_cast<const attention_rounds_all_t*>(l.door));
      case ROUND_SANDWICH: return add(*static_cast<const norm_sandwich_t*>(l.door));
      case ROUND_TAP: return add(*static_cast<const draft_tap_t*>(l.door));
      case ROUND_ATTEND: return add_attend(*static_cast<const links_attend_t*>(l.door), false);
      case ROUND_EIGHT: return add_look<false>(*static_cast<const attention_round_eight_t*>(l.door), true);
      case ROUND_EIGHTS: return add_look<false>(*static_cast<const attention_rounds_eight_t*>(l.door), true);
      case ROUND_ATTEND_EIGHT: return add_attend(*static_cast<const links_attend_eight_t*>(l.door), true);
      case ROUND_SHARED: return add(*static_cast<const links_sandwich_t*>(l.door));
      case ROUND_TWELVE_ROWS: {
        const auto& d = *static_cast<const multiply_twelve_rows_t*>(l.door);
        return exact(d, d.columns, strips::plain(d));
      }
      case ROUND_TWELVE_SPLIT: {
        const auto& d = *static_cast<const multiply_twelve_split_t*>(l.door);
        if (d.kv_columns % 8) return "incomplete fp12 KV strip";
        return exact(d, 2 * (d.columns + d.kv_columns), strips::split(d));
      }
      case ROUND_TWELVE_SHARED: return add(*static_cast<const links_twelve_t*>(l.door));
      case ROUND_TWELVE_SILU: {
        const auto& d = *static_cast<const multiply_twelve_silu_t*>(l.door);
        if (const char* what = too_many(d.rows)) return what;
        if (!strips::valid(d) || d.columns % 24) return "incomplete fp12 gate or up";
        if (const char* what = full(1)) return what;
        const strips::Results dst{{static_cast<half*>(d.output)}, {1.f}, d.columns, 0};
        const auto product = strips::gated(d);
        const int blocks = min(Blocks, strips::tasks(product));
        step(Kind::Twelve, d.rows, 0, blocks, blocks).as<TwelveStep>() = {product, dst, {}, 0};
        return nullptr;
      }
      default: return "a walk does not know this kind of launch";
    }
  }
  int heads() const { return heads_; }
  int cards() const { return cards_; }
  bool several() const { return several_; }
  int rows() const { return rows_ > 8 ? MostRows : 8; }

 private:
  void open() override { step(Kind::Turns, 0, 0, Blocks, Blocks).as<TurnsStep>() = {mail_}; }

  // The programs for more than eight rows are for several chats.
  const char* too_many(int rows) const {
    if (rows > (cards_ > 1 ? MostRows : 8)) return "a walk is for up to eight rows, on several cards for sixteen";
    return rows > 8 && heads_ && !several_ ? "more rows than one chat has in a walk" : nullptr;
  }

  template<class Door>
  const char* exact(const Door& d, int columns, const strips::Results& dst) {
    if (const char* what = too_many(d.rows)) return what;
    if (!strips::valid(d)) return "incomplete fp12 strip or unit";
    if (const char* what = full(1)) return what;
    const auto product = strips::product(d, columns);
    const int blocks = min(Blocks, strips::tasks(product));
    step(Kind::Twelve, d.rows, 0, blocks, blocks).as<TwelveStep>() = {product, dst, {}, 0};
    return nullptr;
  }

  template <class Door>
  const char* multiply(const Door& d, int panels, bool together, const Places& places) {
    if (const char* what = too_many(d.rows)) return what;
    if (cards_ > 1) return within(d.codes, d.scales, d.bases, d.input, d.width, panels, together, d.parts, d.rows, places);
    if (d.parts < 1 || d.parts > d.width / 64) return "more parts than 64 values of the width";
    if (d.parts > 1 && (!d.sums || !d.met)) return "more than one part needs sums and met";
    const int blocks = d.parts > Blocks ? 0 : blocks_for(panels, d.parts);
    if (!blocks) return TooMany;
    if (const char* what = full(1)) return what;
    Step& s = step(Kind::Matrix, d.rows, 0, blocks, together ? panels / 2 : panels);
    s.as<MatrixStep>() = {{static_cast<const uint2*>(d.codes), static_cast<const uint8_t*>(d.scales), static_cast<const uint8_t*>(d.bases), static_cast<const half*>(d.input),
                           static_cast<uint4*>(d.sums), static_cast<uint32_t*>(d.met), d.width / 16, panels, d.parts, together},
                          places};
    return nullptr;
  }
  const char* add(const multiply_plain_t& d) {
    if (const char* what = wrong(d.width, d.columns)) return what;
    if (const char* what = too_many(d.rows)) return what;
    if (cards_ > 1 && is_head(d)) return head(d);
    return multiply(d, d.columns / Panel, false, one_place(d.output, d.columns, d.scale));
  }
  const char* add(const multiply_silu_t& d) {
    if (const char* what = wrong(d.width, d.columns)) return what;
    return multiply(d, 2 * d.columns / Panel, true, one_place(d.output, d.columns, d.scale[0], d.scale[1]));
  }
  const char* add(const multiply_split_t& d) {
    if (const char* what = wrong(d.width, d.columns, d.kv_columns)) return what;
    int panels = 0;
    const Places places = places_of(parts_of(d), panels);
    return multiply(d, panels, false, places);
  }

  template <bool Window, class Door>
  const char* add_look(const Door& d, bool eight = false) {
    if (cards_ > 1) return "the attention of one card among the launches of several";
    const char* what = nullptr;
    const auto go = [&]<class F>(F) { return what = look<F>(d, round_from<Window>(d, eight)), 0; };
    if (with_form<Window>("round_list", d.heads, d.kv_heads, go)) return "attention has 8 or 16 heads over one head of K and V, or 32 over two";
    return what;
  }
  template <bool Window, class Door>
  static Round round_from(const Door& d, bool eight) {
    if constexpr (Window) return round_in_window(d);
    else return round_of(d, eight);
  }
  template <class Door>
  const char* add_attend(const Door& d, bool eight) {
    if (eight && d.angles) return "a Muse window keeps FP16 keys and values";
    if (cards_ == 1) return "a share of the attention, and nothing behind it that cards share";
    if (bool(d.starts) != bool(d.whose) || (!d.starts && (d.chats != 1 || d.tables != 1))) return "several chats have starts and a line of the tables each";
    if (bool(d.angles) != bool(d.positions) || bool(d.reach) != bool(d.angles)) return "a window has angles, positions and a reach";
    if (d.heads != 8 && d.heads != 16) return "one of several cards has 8 or 16 heads";
    if (d.angles) return d.heads == 8 ? look<Slice<true, 1>>(d, round_in_window(d)) : look<Slice<true, 2>>(d, round_in_window(d));
    return d.heads == 8 ? look<Slice<false, 1>>(d, round_of(d, eight)) : look<Slice<false, 2>>(d, round_of(d, eight));
  }
  template <class F, class Door>
  const char* look(const Door& d, const Round& round) {
    grouped::Rounds rounds{round, nullptr, nullptr, 0, 1};
    if constexpr (requires { d.starts; }) rounds = {round, static_cast<const int*>(d.starts), static_cast<const int*>(d.whose), d.pages, d.chats};
    const bool several = rounds.starts;
    if (const char* what = too_many(round.rows)) return what;
    if (!several && max(round.rows, rows_) > 8) return "more rows than one chat has in a walk";
    if (heads_ && heads_ != d.heads) return "all attention of a walk has the same heads";
    if (heads_ && several_ != several) return "all attention of a walk is of one chat, or all of it of several";
    for (int i = 0; i < count_; ++i)
      if (steps_[i].kind == Kind::Look && steps_[i].as<LookStep>().rounds.all.keys == round.keys) return "keys are read before the steps of a walk that would write them";
    if (const char* what = full(2)) return what;
    const int rows = round.rows, sums = added_up<F>(rows), blocks = several ? min(Blocks, rounds.chats * looks<F>) : sharing<F>(rows) * looks<F>;
    heads_ = d.heads;
    several_ = several;
    step(Kind::Look, rows, 0, blocks, before_looking<F>(rows) + blocks).template as<LookStep>() = {rounds, F::Window};
    // On several cards by blocks that do not send O, which have nothing on its way then.
    const int first = cards_ > 1 ? min(Senders, Blocks - sums) : 0;
    step(Kind::Sums, rows, first, sums, sums).template as<LookStep>() = {rounds, F::Window};
    return nullptr;
  }

  // O or down over all cards, the norms behind it, and the next part's first matrix if the launch has one.
  const char* add(const links_sandwich_t& d) {
    if (const char* what = too_many(d.rows)) return what;
    if (const char* what = links::wrong_mail(d, d.rows)) return what;
    const Mail mail = links::mail_of(d);
    if (std::memcmp(&mail, &mail_, sizeof mail)) return "another mail than that of the launches before";
    if (const char* what = wrong(d.width, d.columns)) return what;
    if (d.width < 512 || !(d.factor > 0) || !(d.post_eps > 0) || !(d.next_eps > 0)) return "a share of less than 512 values, a bad scale or a bad epsilon";
    if (take_ && d.rows > take_->rows) return "a row that was not in the exchange before has another count than the others";
    if (const char* what = full(d.what ? 3 : 2)) return what;
    if (links::What(d.what) == links::What::Drafted) return "no walk has this matrix behind the norms";
    if (const char* what = links::wrong_next(d, d.rows, MostRows)) return what;
    const auto [places, panels, silu] = behind(d);
    // Before anything is written: a launch that cannot stand here leaves the list as it was.
    if (d.what && links::next_of(d, d.hidden, d.rows).blocks > Blocks) return TooMany;
    // Behind the blocks that send stand those that have parts of theirs. What these add up lies in `hidden`: nobody reads that any more, and it is written when every word of a row has come.
    step(Kind::Send, d.rows, 0, Senders + 2 * Doubled, 0).as<SendStep>() = {
        {static_cast<const uint2*>(d.codes), static_cast<const uint8_t*>(d.scales), static_cast<const uint8_t*>(d.bases), static_cast<const half*>(d.input), d.width / 16, Senders,
         BlockWarps, 2, 1},
        mail, d.factor * Undone, exchanges_, Doubled, static_cast<uint4*>(d.hidden)};
    receive(d, mail);
    return d.what ? within(d.next_codes, d.next_scales, d.next_bases, d.hidden, RowWidth, panels, silu, d.parts, d.rows, places) : nullptr;
  }

  const char* add(const links_twelve_t& d) {
    if (const char* what = too_many(d.rows)) return what;
    if (const char* what = links::wrong_mail(d, d.rows)) return what;
    const Mail mail = links::mail_of(d);
    if (std::memcmp(&mail, &mail_, sizeof mail)) return "another mail than that of the launches before";
    if (!strips::valid(d) || d.columns != RowWidth || !(d.factor > 0) || !(d.post_eps > 0) || !(d.next_eps > 0))
      return "bad fp12 shape, factor or epsilon";
    if (take_ && d.rows > take_->rows) return "more rows than in the preceding exchange";
    if (const char* what = full(2)) return what;
    strips::Results dst{};
    dst.scale[0] = d.factor;
    static_assert(Senders * strips::BlockStrips * 8 == RowWidth);
    step(Kind::Twelve, d.rows, 0, Senders, 0).as<TwelveStep>() = {strips::product(d, RowWidth), dst, mail, exchanges_};
    receive(d, mail);
    return nullptr;
  }

  template<class Door>
  void receive(const Door& d, const Mail& mail) {
    // The last exchange of a row brings its count in the mail up to date. Until now the one before this was the last.
    if (take_ && d.rows == take_->rows) take_->as<TakeStep>().raise = 0;
    else since_ = 0;
    Step& takes = step(Kind::Take, d.rows, Senders, Blocks - Senders, taking(d.rows));
    takes.as<TakeStep>() = {mail, static_cast<uint4*>(d.hidden), static_cast<uint4*>(d.past), static_cast<const uint4*>(d.post), static_cast<const uint4*>(d.next), nullptr,
                            d.post_eps, d.next_eps, exchanges_, ++since_, d.next_gemma};
    ++exchanges_;
    take_ = &takes;
  }

  const char* add(const norm_sandwich_t& d) {
    if (cards_ > 1) return "a norm of one card among the launches of several";
    if (const char* what = too_many(d.rows)) return what;
    if (d.width != NormedWidth) return "rows of another width";
    if (const char* what = full(1)) return what;
    // Whoever wrote `past` last in this walk: the same threads, or others?
    bool own = true;
    for (int i = 0; i < count_; ++i)
      if (steps_[i].kind == Kind::Norms) own = steps_[i].rows == d.rows && steps_[i].as<NormsStep>().past == d.past;
    step(Kind::Norms, d.rows, Blocks - d.rows, d.rows, d.rows).as<NormsStep>() = {static_cast<uint4*>(d.hidden), static_cast<uint4*>(d.past), static_cast<const uint4*>(d.post),
                                                                                  static_cast<const uint4*>(d.next), nullptr, d.post_eps, d.next_eps, d.next_gemma, own};
    return nullptr;
  }

  // What the drafter takes is what the last norms have added up: they write it down once more. On several cards the next matrix may stand between them and the drafter's launch.
  const char* add(const draft_tap_t& d) {
    if (d.tap < 0 || d.tap >= Taps) return "the drafter reads at five places";
    const auto also = [&](const Step& s, auto& norms) -> const char* {
      if (norms.tap || s.rows != d.rows || norms.past != d.input) return "the norm before it gives other rows than the drafter reads";
      norms.tap = static_cast<uint4*>(d.taps) + d.tap * NormedEights;
      return nullptr;
    };
    if (take_) return also(*take_, take_->as<TakeStep>());
    if (!count_ || steps_[count_ - 1].kind != Kind::Norms) return "in a walk the drafter reads behind a norm";
    return also(steps_[count_ - 1], steps_[count_ - 1].as<NormsStep>());
  }

  const int cards_;
  Mail mail_{};
  Step* take_ = nullptr;  // the last one
  int heads_ = 0;
  bool several_ = false;  // chats
  int exchanges_ = 0, since_ = 0;  // all of them, and those that the mail's counts do not know of yet
};

// The drafter's layers on two or four cards. All its launches are for the same rows, so every exchange has all of them.
class DraftList : public Steps {
 public:
  static bool knows(int kind) { return kind == ROUND_INLET || kind == ROUND_BACK || kind == ROUND_OUTLET; }

  DraftList(void* to, int room, const round_launch_t* launches, int count) : Steps(to, room, true) {
    for (int i = count - 1; i >= 0; --i)
      if (launches[i].kind == ROUND_INLET) filters_ = links::mail_of(*static_cast<const links_inlet_t*>(launches[i].door));
      else if (launches[i].kind == ROUND_OUTLET) mail_ = links::mail_of(*static_cast<const links_outlet_t*>(launches[i].door));
  }

  const char* add(const round_launch_t& l) {
    switch (l.kind) {
      case ROUND_INLET: return add(*static_cast<const links_inlet_t*>(l.door));
      case ROUND_BACK: return add(*static_cast<const links_look_t*>(l.door));
      case ROUND_OUTLET: return add(*static_cast<const links_outlet_t*>(l.door));
      case ROUND_PLAIN: return add(*static_cast<const multiply_plain_t*>(l.door));
      default: return "a walk through the drafter's layers does not know this kind of launch";
    }
  }
  int cards() const { return cards_; }
  int rows() const { return rows_ > 8 ? MostRows : 8; }

 private:
  void open() override { step(Kind::Turns, 0, 0, Blocks, Blocks).as<DraftTurnsStep>() = {mail_, filters_}; }

  template <class Door>
  const char* other(const Door& d) {
    if (d.chats * d.block > MostRows) return "a walk through the drafter's layers is for up to sixteen rows";
    if (!count_) cards_ = d.cards, chats_ = d.chats, block_ = d.block;
    return d.cards == cards_ && d.chats == chats_ && d.block == block_ ? nullptr : "all of the drafter's launches in a walk are for the same cards and rows";
  }
  static bool same(const Mail& a, const Mail& b) { return !std::memcmp(&a, &b, sizeof a); }

  const char* add(const links_inlet_t& d) {
    if (const char* what = links::filter::wrong_inlet(d)) return what;
    if (const char* what = other(d)) return what;
    if (!same(links::mail_of(d), filters_)) return "another mail than that of the filters before";
    const int rows = d.chats * d.block;
    if (d.what && links::next_of(d, d.output, rows).blocks > Blocks) return TooMany;
    if (const char* what = full(d.what ? 3 : 2)) return what;
    step(Kind::Deltas, rows, 0, links::filter::DeltaBlocks, 0).as<DeltasStep>() = {filters_, static_cast<const uint4*>(d.weight), static_cast<const uint4*>(d.input), rows, filtered_};
    if (first_) first_->as<FirstStep>().raise = 0;
    first_ = &step(Kind::First, rows, links::filter::DeltaBlocks, Blocks - links::filter::DeltaBlocks, rows * RowPieces);
    first_->as<FirstStep>() = {filters_, static_cast<const uint4*>(d.input), static_cast<const uint4*>(d.base), static_cast<uint32_t*>(d.delta), static_cast<uint4*>(d.output),
                               d.scale, d.block, filtered_, filtered_ + 1};
    ++filtered_;
    const auto [places, panels, together] = behind(d);
    return d.what ? within(d.next_codes, d.next_scales, d.next_bases, d.output, RowWidth, panels, together, d.parts, rows, places) : nullptr;
  }

  const char* add(const links_look_t& d) {
    if (const char* what = drafting::wrong_look(d)) return what;
    if (const char* what = other(d)) return what;
    if (const char* what = full(2)) return what;
    return d.cards == 4 ? look<2>(d) : look<4>(d);
  }
  template <int KvHeads>
  const char* look(const links_look_t& d) {
    const int rows = d.chats * d.block, looking = min(Blocks, d.chats * LooksBack<KvHeads>), adding = rows * 2 * KvHeads;  // two heads a block
    step(Kind::Back, rows, 0, looking, rows * TurnedHeads<KvHeads> + looking).template as<BackStep>() = d;
    step(Kind::Heads, rows, min(links::filter::DeltaBlocks, Blocks - adding), adding, adding).template as<BackStep>() = d;  // by blocks that do not send O, if there are enough
    return nullptr;
  }

  const char* add(const links_outlet_t& d) {
    if (const char* what = links::filter::wrong_outlet(d)) return what;
    if (const char* what = other(d)) return what;
    if (!same(links::mail_of(d), mail_)) return "another mail than that of the launches before";
    if (const char* what = full(2)) return what;
    const int rows = d.chats * d.block;
    step(Kind::Send, rows, 0, Senders, 0).as<SendStep>() = {
        {static_cast<const uint2*>(d.codes), static_cast<const uint8_t*>(d.scales), static_cast<const uint8_t*>(d.bases), static_cast<const half*>(d.input), d.width / 16, Senders,
         BlockWarps, 2, 1},
        mail_, d.factor * Undone, sent_, 0, nullptr};
    if (second_) second_->as<SecondStep>().raise = 0;
    second_ = &step(Kind::Second, rows, Senders, Blocks - Senders, rows * RowPieces);
    second_->as<SecondStep>() = {mail_, static_cast<const half*>(d.delta), static_cast<const uint4*>(d.base), static_cast<const uint4*>(d.weight), static_cast<float*>(d.past),
                                 static_cast<uint4*>(d.hidden), d.block, sent_, sent_ + 1};
    ++sent_;
    return nullptr;
  }

  // The head behind the last layer. It may leave out a row of each block, the one with the word that is known.
  const char* add(const multiply_plain_t& d) {
    if (const char* what = wrong(d.width, d.columns)) return what;
    if (!count_ || !is_head(d)) return "of the drafter's own matrices none but the head behind its layers";
    return d.rows > MostRows ? "a walk through the drafter's layers is for up to sixteen rows" : head(d);
  }

  Mail mail_{}, filters_{};
  Step *first_ = nullptr, *second_ = nullptr;  // the last ones, which bring the counts in the mails up to date
  int cards_ = 0, chats_ = 0, block_ = 0;
  int filtered_ = 0, sent_ = 0;  // exchanges by each of the two mails
};

// How many launches, from the first on, find a place.
template <class Made>
int32_t take_in(Made& made, const round_launch_t* launches, int32_t count) {
  int32_t taken = 0;
  const char* wrong = nullptr;
  while (taken < count && !(wrong = made.add(launches[taken]))) ++taken;
  if (!taken) refuse("round_list", wrong);
  return taken;
}

}  // namespace
}  // namespace honeypot::walk

using namespace honeypot;

extern "C" round_list_t round_list(const round_launch_t* launches, int32_t count, void* list, int32_t room) {
  if (count < 1 || !launches || !list) return refuse("round_list", "no launches, or no list"), round_list_t{};
  if (walk::DraftList::knows(launches[0].kind)) {
    walk::DraftList made(list, room, launches, count);
    const int32_t taken = walk::take_in(made, launches, count);
    return {taken, made.steps(), 0, made.cards(), ROUND_DRAFTS, made.rows()};
  }
  links::Mail shared{};
  for (int32_t i = 0; i < count && !shared.cards; ++i) {
    if (launches[i].kind == ROUND_SHARED) shared = links::mail_of(*static_cast<const links_sandwich_t*>(launches[i].door));
    if (launches[i].kind == ROUND_TWELVE_SHARED) shared = links::mail_of(*static_cast<const links_twelve_t*>(launches[i].door));
  }
  walk::List made(list, room, shared);
  const int32_t taken = walk::take_in(made, launches, count);
  return {taken, made.steps(), made.heads(), made.cards(), made.several() ? ROUND_SEVERAL : ROUND_ONE, made.rows()};
}
