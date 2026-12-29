// SPDX-License-Identifier: Apache-2.0
// In qwen_list.cu. A local projection and its state must cover exactly
// the same rows. A group of chats instead has one state per chat.
class CardList {
 public:
  template <class First>
  CardList(void* data, int room, const First& first)
      : list(static_cast<Step*>(data)), room(room), rank(first.rank), cards(first.cards), rows(first.rows) {}

  int size = 0;

  int add(const round_launch_t* in, int left) {
    if (!in->door || !fits(1)) return 0;
    switch (Door(in->kind)) {
      case Door::Expand: {
        const auto& d = get<state_expand_t>(in);
        if (d.rows != rows) return 0;
        push(Op::Expand, d, 8 * rows);
        break;
      }
      case Door::M8: {
        const auto& d = get<state_m8_t>(in);
        if (d.rows != rows) return 0;
        push(Op::M8, d, Blocks, 128 + rows);
        break;
      }
      case Door::ReceiveM8: {
        const auto& d = get<state_qwen_m8_t>(in);
        if (!mail(d)) return 0;
        push(Op::ReceiveM8, d, Blocks, 128 + 9 * rows);
        break;
      }
      case Door::Mix: {
        const auto& d = get<state_mix_t>(in);
        if (d.rows != rows) return 0;
        push(Op::Mix, d, Blocks, 128 + rows);
        break;
      }
      case Door::PlaneDelta:
        return delta(in, left, get<links_qwen_delta_t>(in), Op::PlaneDelta, cards == 4 ? 98 : Blocks);
      case Door::DeltaProject:
        return delta(in, left, get<state_delta_project_t>(in), Op::DeltaProject, Blocks);
      case Door::PlaneIndex:
        return indexed(in, left, get<links_qwen_indexed_t>(in), Op::PlaneIndex, cards == 4 ? 100 : Blocks);
      case Door::IndexedProject:
        return indexed(in, left, get<attention_indexed_project_t>(in), Op::IndexedProject, Blocks);
      case Door::PlaneOut: {
        const auto& d = get<links_qwen_packed_out_t>(in);
        if (!mail(d)) return 0;
        push(Op::PlaneOut, d, 64);
        break;
      }
      case Door::Out: {
        const auto& d = get<links_qwen_out_t>(in);
        if (!mail(d)) return 0;
        push(Op::Out, d, cards == 4 ? 128 : 64);
        break;
      }
      case Door::Receive: {
        const auto& d = get<state_qwen_mix_t>(in);
        if (!mail(d)) return 0;
        push(Op::Receive, d, Blocks, 128 + 9 * rows);
        break;
      }
      case Door::SplitLexical: {
        const auto& d = get<state_qwen_lexical_t>(in);
        if (!fits(4) || !mail(d) || d.keep != rows || d.start) return 0;
        const state_lexical_t a{d.rows, d.keep, d.scale, d.features, d.key, d.value, d.nk, d.nq, d.nc, d.conv,
                                d.past, d.history, d.wide, d.scratch};
        push(Op::SplitLexical, LexReceive{links::mail_of(d), static_cast<const float*>(d.gains),
                                          d.features, d.wide, d.scratch, d.scale}, 8 * rows);
        push(Op::LexProject, a, Blocks);
        push(Op::LexGate, a, 4 * rows);
        push(Op::Convolve, a, rows < 5 ? 32 * rows : Blocks);
        break;
      }
      case Door::SplitRoute: {
        if (!fits(4) || !next(in, left, Door::Skinny) || !next(in + 1, left - 1, Door::Send)) return 0;
        const auto& d = get<experts_qwen_route_t>(in);
        const auto& a = get<experts_skinny_t>(in + 1);
        const auto& b = get<experts_qwen_send_t>(in + 2);
        if (!same(d) || a.width != 512 / cards || a.rows != rows || !mail(b) ||
            uintptr_t(a.partial) % alignof(float2) || uintptr_t(a.routed) % alignof(float2) ||
            d.hidden != a.hidden || d.weights != a.weights || d.ids != a.ids || d.offsets != a.offsets ||
            d.perm != a.perm || d.middle != b.middle || d.gain != b.gain || a.routed != b.routed) return 0;
        auto route = d;
        route.scores = a.routed;
        const int tile = cards == 4 || rows <= 6 ? 2 : 4;
        push(Op::SplitRoute, route, 32 * ((rows + tile - 1) / tile) + 64 / cards + 1, 1);
        const int panels = 8 * rows * 16 / cards;
        push(Op::Gate, a, 2 * panels <= Blocks ? 2 * panels : (panels < Blocks ? panels : Blocks));
        // The shared down product needs no word from the routed one.
        // Run it in the last 32 blocks and wait only for the sum.
        push(Op::Down, a, Blocks - 32);
        push(Op::Send, Routed{b, static_cast<const float*>(a.partial), static_cast<float*>(a.routed)}, 32);
        list[size - 1].first = Blocks - 32;
        list[size - 1].wants[0] = list[size - 2].wants[0];
        return 3;
      }
      case Door::Scan: {
        if (!fits(3) || !next(in, left, Door::Pick)) return 0;
        const auto& d = get<head_scan_t>(in);
        const auto& b = get<links_qwen_pick_t>(in + 1);
        const int columns = 248320 / cards;
        if (d.take != 1 || d.rows < 1 || d.rows > rows || b.rows != d.rows || b.cards != cards || b.rank != rank ||
            b.columns != 1024 || links::wrong_mail(b, 1) || d.first != rank * columns || d.columns != columns ||
            d.live != (rank + 1 == cards ? 248077 - d.first : columns) || d.ids != b.local || d.scores != b.scores)
          return 0;
        push(Op::Scan, d, Blocks);
        push(Op::Rescore, d, d.rows);
        push(Op::Pick, b, 1);
        return 2;
      }
      case Door::Head: {
        if (!fits(4) || !next(in, left, Door::PeerBest)) return 0;
        const auto& d = get<head_greedy_half_t>(in);
        const auto& b = get<links_qwen_best_t>(in + 1);
        const int columns = 248320 / cards;
        if (d.rows < 1 || d.rows > rows || b.rows != d.rows || b.cards != cards || b.rank != rank ||
            b.columns != 1024 || links::wrong_mail(b, 1) || d.first != rank * columns || d.columns != b.width ||
            d.columns != (rank + 1 == cards ? 248077 - d.first : columns) || d.first != b.first ||
            d.best != b.local || d.scores != b.scores) return 0;
        push(Op::Head, d, Blocks);
        push(Op::Shortlist, d, d.rows * Shards);
        push(Op::Best, d, d.rows);
        push(Op::PeerBest, b, 1);
        return 2;
      }
      default: return 0;
    }
    return 1;
  }

 private:
  template <class P>
  int delta(const round_launch_t* in, int left, const P& p, Op op, int blocks) {
    if (!fits(4) || !next(in, left, Door::DeltaPart)) return 0;
    const auto& d = get<state_delta_part_t>(in + 1);
    if (!same(p) || !same(d) || d.keep != rows || d.projected != p.projected || uintptr_t(d.scratch) % 16) return 0;
    push(op, p, blocks);
    push(Op::Prepare, d, 8 * rows / cards);
    push(Op::Verify, d, 64);
    push(Op::Norm, d, 4 * rows / cards);
    return 2;
  }

  template <class P>
  int indexed(const round_launch_t* in, int left, const P& p, Op op, int blocks) {
    if (!fits(5) || !next(in, left, Door::IndexedPart)) return 0;
    const auto& d = get<attention_indexed_part_t>(in + 1);
    if (!same(p) || d.cards != cards || d.rows != rows || d.keep != rows || d.projected != p.projected ||
        d.slots % 16 || d.pages > d.slots / 16) return 0;
    const attention_indexed_t a{d.rows, d.keep, d.pages, d.slots, d.first, d.places, d.table, d.projected,
                                d.qnorm, d.knorm, d.iqnorm, d.iknorm, d.angles, d.past, d.history, d.keys, d.values,
                                d.index, d.scores, d.chosen, d.sums, d.output};
    push(op, p, blocks);
    push(Op::Cache, a, 2 * rows);
    push(Op::Score, a, 16 * rows);
    push(Op::Select, a, rows);
    if (a.slots / 4 >= 2048 * (16 / cards)) push(Op::Attend, a, 16 * rows, 16 * rows);
    else push(Op::Attend, a, 16 * rows / cards);
    return 2;
  }

  static bool next(const round_launch_t* in, int left, Door kind) {
    return left >= 2 && in[1].door && Door(in[1].kind) == kind;
  }
  template <class D>
  static const D& get(const round_launch_t* in) { return *static_cast<const D*>(in->door); }
  template <class D>
  bool same(const D& d) const { return d.rank == rank && d.cards == cards && d.rows == rows; }
  template <class D>
  bool mail(const D& d) const { return same(d) && d.columns == 1024 && !links::wrong_mail(d, 8 * rows); }
  bool fits(int n) const { return n <= room - size; }

  template <class D>
  void push(Op op, const D& d, int blocks, int extra = 0) {
    auto& s = *new (list + size++) Step{};
    s.kind = static_cast<walk::Kind>(op);
    s.rows = rows;
    s.blocks = blocks;
    s.wants[0] = done;
    done += blocks + extra;
    s.as<D>() = d;
  }

  Step* list;
  int room, rank, cards, rows;
  uint32_t done = 0;
};

template <class D>
bool fit(const D& first) {
  return (first.cards == 2 || first.cards == 4) && first.rank >= 0 && first.rank < first.cards && first.rows >= 1 && first.rows <= 8;
}

template <class D>
round_list_t cards_from(const D& first, const round_launch_t* in, int count, void* list, int room) {
  CardList joined(list, room, first);
  int n = 0;
  while (n < count) {
    const int used = joined.add(in + n, count - n);
    if (!used) break;
    n += used;
  }
  return {n, joined.size, 0, first.cards, 0, 8};
}

template <class D>
round_list_t cards_prefix(const round_launch_t* in, int count, void* list, int room) {
  const auto& first = *static_cast<const D*>(in[2].door);
  if (!fit(first)) return {};
  // The one-card builder may keep only Expand on a rejected M8 pair.
  // Check the first six steps before writing past that shorter prefix.
  if (room < 6) return {};
  Step prefix[6];
  CardList probe(prefix, 6, first);
  if (probe.add(in, count) != 1 || probe.add(in + 1, count - 1) != 1 ||
      probe.add(in + 2, count - 2) != 2) return {};
  const auto all = cards_from(first, in, count, list, room);
  return all.launches < 4 ? round_list_t{} : all;
}

// A walk in the middle of a round: from a local projection on, or from the head. What stands before it is a launch of its own.
inline round_list_t cards_middle(const round_launch_t* in, int count, void* list, int room) {
  if (count < 2 || !in[0].door || !in[1].door) return {};
  const auto from = [&](const auto& first) { return fit(first) ? cards_from(first, in, count, list, room) : round_list_t{}; };
  switch (Door(in[0].kind)) {
    case Door::DeltaProject: return from(*static_cast<const state_delta_project_t*>(in[0].door));
    case Door::IndexedProject: return from(*static_cast<const attention_indexed_project_t*>(in[0].door));
    case Door::PlaneDelta: return from(*static_cast<const links_qwen_delta_t*>(in[0].door));
    case Door::PlaneIndex: return from(*static_cast<const links_qwen_indexed_t*>(in[0].door));
    case Door::Head: return Door(in[1].kind) == Door::PeerBest ? from(*static_cast<const links_qwen_best_t*>(in[1].door)) : round_list_t{};
    default: return {};
  }
}
