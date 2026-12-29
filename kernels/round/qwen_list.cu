// SPDX-License-Identifier: Apache-2.0
#include "qwen_list.cuh"
#include "../common/door.hpp"
#include <new>

namespace honeypot::qwen {
namespace {
#include "qwen_cards_list.cuh"

class List {
 public:
  List(void* data, int room) : list(static_cast<Step*>(data)), room(room) {}

  // Stop at the first unsupported shape. In particular a split expert
  // cannot take over the routed buffer before its exchange.
  int add(const round_launch_t* in, int left) {
    if (!in->door) return 0;
    const int rows = *static_cast<const int32_t*>(in->door);
    if (rows < 1 || rows > 8) return 0;
    switch (Door(in->kind)) {
      case Door::Expand:
        if (!fits(1)) return 0;
        push(Op::Expand, get<state_expand_t>(in), rows, rows * 8);
        break;
      case Door::Lexical: {
        const auto& d = get<state_lexical_t>(in);
        if (!fits(4) || d.keep != rows) return 0;
        push(Op::Unpack, d, rows, rows * 8);
        push(Op::LexProject, d, rows, Blocks);
        push(Op::LexGate, d, rows, rows * 4);
        push(Op::Convolve, d, rows, rows < 5 ? rows * 32 : Blocks);
        break;
      }
      case Door::Project: {
        const auto& d = get<multiply_half_rows_t>(in);
        if ((d.width != 2048 && d.width != 4096) || d.columns < 16 || d.columns % 16 || !fits(1)) return 0;
        push(Op::Project, d, rows, d.columns < Blocks * 16 ? d.columns / 16 : Blocks);
        break;
      }
      case Door::Mix:
        if (!fits(1)) return 0;
        push(Op::Mix, get<state_mix_t>(in), rows, Blocks, 128 + rows);
        break;
      case Door::AddMix:
        if (!fits(1)) return 0;
        push(Op::AddMix, get<state_add_mix_t>(in), rows, Blocks, 128 + rows);
        break;
      case Door::Delta: {
        const auto& d = get<state_delta_t>(in);
        if (!fits(3) || d.keep != rows || uintptr_t(d.scratch) % 16) return 0;
        push(Op::Prepare, d, rows, 8 * rows);
        push(Op::Verify, d, rows, 64);
        push(Op::Norm, d, rows, 4 * rows);
        break;
      }
      case Door::Direct:
        return experts(in, left, rows);
      case Door::Skinny:
      case Door::Shared:
        return 0;
      case Door::Inject:
        if (!fits(1)) return 0;
        push(Op::Inject, get<state_inject_t>(in), rows, 8 * rows);
        break;
      case Door::Indexed: {
        const auto& d = get<attention_indexed_t>(in);
        if (!fits(4) || d.keep != rows || d.slots % 16 || d.pages > d.slots / 16) return 0;
        push(Op::Cache, d, rows, 3 * rows);
        push(Op::Score, d, rows, 16 * rows);
        push(Op::Select, d, rows, rows);
        push(Op::Attend, d, rows, 16 * rows);
        break;
      }
      case Door::Head: {
        const auto& d = get<head_greedy_half_t>(in);
        if (!fits(3) || d.first != 0 || (d.columns != 248077 && d.columns != 248320)) return 0;
        push(Op::Head, d, rows, Blocks);
        push(Op::Shortlist, d, rows, rows * Shards);
        push(Op::Best, d, rows, rows);
        break;
      }
      default: return 0;
    }
    return 1;
  }

  int size = 0;

 private:
  template <class D>
  static const D& get(const round_launch_t* in) { return *static_cast<const D*>(in->door); }

  bool fits(int n) const { return n <= room - size; }

  template <class D>
  void push(Op op, const D& d, int rows, int blocks, int extra = 0) {
    auto& s = *new (list + size++) Step{};
    s.kind = static_cast<walk::Kind>(op);
    s.rows = rows;
    s.blocks = blocks;
    s.wants[0] = done;
    done += blocks + extra;
    s.as<D>() = d;
  }

  int experts(const round_launch_t* in, int left, int rows) {
    if (left < 3 || !fits(rows == 1 ? 7 : 8) || Door(in[1].kind) != Door::Skinny || Door(in[2].kind) != Door::Shared ||
        !in[1].door || !in[2].door) return 0;
    const auto& d = get<experts_direct_t>(in);
    const auto& a = get<experts_skinny_t>(in + 1);
    const auto& b = get<experts_shared_t>(in + 2);
    if (a.width != 512 || a.rows != rows || b.rows != rows || a.routed != b.routed ||
        d.hidden != a.hidden || d.hidden != b.hidden || d.weights != a.weights ||
        d.ids != a.ids || d.offsets != a.offsets || d.perm != a.perm) return 0;
    // Until combine, the first half of routed holds router scores then
    // group indices. The other half holds the shared expert's gate.
    auto* tmp = static_cast<float*>(a.routed);
    const Router route{d, tmp};
    const int start = size;
    push(Op::Route, route, rows, rows <= 2 ? 32 : 64);
    push(Op::Winners, route, rows, rows);
    if (rows > 1) push(Op::Collect, a, rows, 1);
    const int gate = size;
    auto shared_gate = b;
    shared_gate.middle = tmp + 1024 * rows;
    push(Op::SharedGate, shared_gate, rows, 64 + rows);
    // This independent branch starts alongside the router. Its reports
    // cannot satisfy any of the router's waits.
    list[gate].first = Blocks - list[gate].blocks;
    list[gate].wants[0] = list[start].wants[0];
    list[gate].tells = 1;
    done -= list[gate].blocks;
    shared += list[gate].blocks;
    push(Op::Gate, a, rows, rows == 1 ? 128 : Blocks);
    push(Op::Down, a, rows, Blocks);
    push(Op::Combine, Combine{static_cast<const float*>(a.partial), tmp, b.middle}, rows, rows * 8);
    list[size - 1].wants[1] = shared;
    push(Op::SharedAdd, b, rows, 64);
    return 3;
  }

  Step* list;
  int room;
  uint32_t done = 0, shared = 0;
};
}  // namespace
}  // namespace honeypot::qwen

static round_list_t prefix(const round_launch_t* in, int32_t count, void* list, int32_t room) {
  using namespace honeypot::qwen;
  if (count >= 4 && Door(in[0].kind) == Door::Expand && in[2].door) {
    round_list_t prefix{};
    const auto mix = Door(in[1].kind), input = Door(in[2].kind);
    if (mix == Door::M8 && input == Door::PlaneDelta)
      prefix = cards_prefix<links_qwen_delta_t>(in, count, list, room);
    if ((mix == Door::Mix || mix == Door::M8) && input == Door::DeltaProject)
      prefix = cards_prefix<state_delta_project_t>(in, count, list, room);
    if (prefix.launches) return prefix;
  }
  if (const auto middle = cards_middle(in, count, list, room); middle.launches) return middle;
  honeypot::qwen::List builder(list, room);
  int n = 0;
  while (n < count) {
    const int used = builder.add(in + n, count - n);
    if (!used) break;
    n += used;
  }
  if (!n) honeypot::refuse("round_qwen_list", "no supported Qwen prefix");
  return {n, builder.size, 0, 1, 0, 8};
}

extern "C" round_list_t round_qwen_list(const round_launch_t* in, int32_t count, void* list, int32_t room) {
  using namespace honeypot::qwen;
  if (!in || count < 1 || !list || uintptr_t(list) % alignof(Step) || room < 1)
    return honeypot::refuse("round_qwen_list", "missing launches or aligned list"), round_list_t{};

  // Zero means a known shape that must run separately. A negative count
  // makes the runner reject the order before it can reach the card.
  const auto invalid = [](const char* why) {
    round_list_t result{};
    result.launches = -honeypot::refuse("round_qwen_list", why);
    return result;
  };
  for (int i = 0; i < count; ++i)
    if (in[i].kind < int(Door::Project) || in[i].kind >= int(Door::Limit))
      return invalid("unknown Qwen door");

  const auto made = prefix(in, count, list, room);
  const auto* steps = static_cast<const Step*>(list);
  for (int i = 0; i < made.steps; ++i)
    if (int(steps[i].kind) < int(Op::Project) || int(steps[i].kind) >= int(Op::Limit))
      return invalid("unknown Qwen step");
  return made;
}
