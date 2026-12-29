// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../links/qwen_step.cuh"
#include "qwen_history.cuh"
#include "../links/qwen_planes.cuh"
#include "../links/qwen_m8.cuh"
#include "../links/qwen_scan.cuh"

namespace honeypot::qwen {
// Reserve one warp per output panel, across 32 blocks. While the
// other 128 form the routed experts this group can already load its
// shared weights and finish its product.
template <int Cards>
struct AddLocal : SharedDown<Cards> {
  Here& here;
  const float* partial;
  float* result;
  __device__ void before_sum() const { here.wait_for_own(Blocks - 32); }
  __device__ void store(int r, int c, float x, float y) const {
    const auto* p = reinterpret_cast<const float2*>(partial + r * 8 * 2048 + c);
    float2 pair[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 even = p[2048 * i], odd = p[2048 * i + 1024];
      pair[i] = make_float2(even.x + odd.x, even.y + odd.y);
    }
    const float u = (pair[0].x + pair[1].x) + (pair[2].x + pair[3].x);
    const float v = (pair[0].y + pair[1].y) + (pair[2].y + pair[3].y);
    const int at = r * 2048 + c;
    *reinterpret_cast<float2*>(result + at) = make_float2(u, v);
    post_pair<Cards>(this->mail, at, u + this->gain[r] * x, v + this->gain[r] * y);
  }
};
template <int Cards>
__device__ __forceinline__ void add_local(Here& here) {
  const auto& a = here.step().as<Routed>();
  const auto& d = a.send;
  const SharedDown<Cards> down{d.rows, step_mail(d), h(d.middle), h(d.down), f(d.gain), f(d.routed)};
  post_step<4>(here, AddLocal<Cards>{down, here, a.partial, a.output});
}

template <int Cards>
__device__ __forceinline__ void receive_words(const LexReceive& a, int block) {
  const int t = threadIdx.x, row = block / 8;
  const int col = block % 8 * 256 + t;
  const auto bits = static_cast<const uint8_t*>(a.features)[2048 * row + col];
  f(a.scratch)[row * lexicon::stride + col] = value_of_scale(bits) * a.scale;
  add_stripe<Cards>(a.mail, block, f(a.wide), a.gains);
}

// Each lane posts the winning score and global word of a row together.
// Rank order breaks a tie towards the lower vocabulary interval.
__device__ __forceinline__ float score(const links_qwen_best_t& a, int row, int id) {
  const int col = id - a.first;
  return col >= 0 && col < a.width ? f(a.scores)[row * a.width + col] : 0.f;
}
__device__ __forceinline__ float score(const links_qwen_pick_t& a, int row, int) { return f(a.scores)[row]; }
template <int Cards, class Best>
__device__ __forceinline__ void peer_best(const Best& a) {
  const Mail m = step_mail(a);
  const int r = threadIdx.x;
  if (r < a.rows) {
    const int word = ints(a.local)[r];
    const float value = score(a, r, word);
    const unsigned turn = m.head(0).turn[0];
    const Epoch stamp = Epoch(turn + 1) << 32;
    const Epoch x = stamp | __float_as_uint(value), y = stamp | unsigned(word);
#pragma unroll
    for (int k = 0; k < Cards; ++k) {
      if (k == m.rank) continue;
      auto* to = m.row(k, m.rank, 0, turn) + 4 * r;
      asm volatile("st.relaxed.sys.global.v2.u64 [%0], {%1,%2};" :: "l"(to), "l"(x), "l"(y) : "memory");
    }
    Epoch scores[Cards], words[Cards];
    links::wait_for_all<Cards>(m, [&](int k) {
      if (k == m.rank) {
        scores[k] = x;
        words[k] = y;
      } else {
        auto* from = m.row(m.rank, k, 0, turn) + 4 * r;
        asm volatile("ld.relaxed.sys.global.v2.u64 {%0,%1}, [%2];" : "=l"(scores[k]), "=l"(words[k]) : "l"(from) : "memory");
      }
    }, [&](int k) {
      return unsigned(scores[k] >> 32) == turn + 1 && unsigned(words[k] >> 32) == turn + 1;
    });
    bool valid = true;
    int id = -1;
    float high = -CUDART_INF_F;
#pragma unroll
    for (int k = 0; k < Cards; ++k) {
      const float s = __uint_as_float(unsigned(scores[k]));
      valid &= int(words[k]) >= 0 && isfinite(s);
      if (s > high) {
        high = s;
        id = int(words[k]);
      }
    }
    ints(a.best)[r] = valid ? id : -1;
  }
  __syncthreads();
  if (!r) ++m.head(0).turn[0];
}

template <int Cards, bool Indexed, class Door>
__device__ __forceinline__ void packed_heads(Here& here, const Door& a) {
  auto& room = *reinterpret_cast<planes::Sums*>(here.room());
  here.wait();
  for (int b = here.block(); b < planes::panels<Cards, Indexed>; b += here.step().blocks) {
    planes::take_input<Cards, Indexed>(room, b, 0, a);
    __syncthreads();
  }
  here.block_tells();
}

// When all products fit, gate and up need not follow each other.
// Only the second group of blocks waits for the gate. Its first
// product can stay in shared memory until that point.
template <int Width>
__device__ __forceinline__ void short_gate(Here& here) {
  constexpr int panels = Width / 32;
  const auto& a = here.step().as<experts_skinny_t>();
  const int total = a.rows * 8 * panels;
  if (total * 2 > Blocks) return gate_up<Width>(here);
  const auto& groups = *static_cast<const ShortGroups*>(a.routed);
  auto& parts = *reinterpret_cast<Parts*>(here.room());
  const int t = threadIdx.x, lane = t % 32, warp = t / 32;
  const Seat seat(lane);
  const bool up = here.block() >= total;
  const int panel = here.block() - (up ? total : 0);
  const int group = panel / panels, col = panel % panels;
  here.wait();
  const int first = groups.offsets[group], count = groups.offsets[group + 1] - first;
  const int e = count ? groups.ids[group] : 0;
  if (count) {
    const int slot = groups.perm[first + (seat.line < count ? seat.line : 0)];
    const half* x = h(a.hidden) + slot / 8 * 2048;
    parts.put(seat, warp, product<2048>(a.w13, a.s13, x, (2 * e + int(up)) * panels + col, warp, lane));
  }
  __syncthreads();
  const float x = warp < count ? parts.at(t) * (f(a.g13)[e] * Undone) : 0.f;
  if (up) here.wait_for_own(total);
  if (warp < count) {
    const int at = groups.perm[first + warp] * Width + col * 32 + lane;
    if (up) h(a.middle)[at] = __float2half_rn(honeypot::silu(f(a.partial)[at]) * x);
    else f(a.partial)[at] = x;
  }
  here.block_tells();
}

template <int Cards>
__device__ __forceinline__ void run_cards(Here& here) {
  const auto& s = here.step();
  const int b = here.block(), w = threadIdx.x / 32;
  const Op op = static_cast<Op>(s.kind);
  switch (op) {
    case Op::PlaneDelta: return packed_heads<Cards, false>(here, s.as<links_qwen_delta_t>());
    case Op::PlaneIndex: return packed_heads<Cards, true>(here, s.as<links_qwen_indexed_t>());
    case Op::PlaneOut: {
      const auto& d = s.as<links_qwen_packed_out_t>();
      here.wait();
      planes::send<Cards>(*reinterpret_cast<planes::Sums*>(here.room()), b, 0, d, step_mail(d));
      here.block_tells();
      return;
    }
    case Op::Verify: {
      // Spread independent value columns across 64 blocks. The
      // previous state can be read while prepare is still running.
      const auto& d = s.as<state_delta_part_t>();
      constexpr int warps = 8 / Cards;
      const int first = b * warps * 8;
      const auto* before = f(d.before) + first / 128 * 16384 + first % 128;
#pragma unroll
      for (int i = threadIdx.x; i < 128 * warps; i += 256) {
        const auto* a = before + (i / warps) * 128 + (i % warps) * 8;
        asm volatile("prefetch.global.L2 [%0];" :: "l"(a));
      }
      here.wait();
      if (w < warps) delta::verify_columns<true, false, Cards>(d, b * warps + w);
      here.block_tells();
      return;
    }
    case Op::DeltaProject:
      return project_step(here, Projection<state_delta_project_t, Cards, false>{s.as<state_delta_project_t>()});
    case Op::IndexedProject:
      return project_step(here, Projection<attention_indexed_project_t, Cards, true>{s.as<attention_indexed_project_t>()});
    case Op::M8: return m8::step(here,s.as<state_m8_t>());
    case Op::ReceiveM8: {
      const auto& d = s.as<state_qwen_m8_t>();
      Receiver<Cards, Here, state_qwen_m8_t> incoming{here,d};
      return m8::step(incoming,d);
    }
    case Op::Mix: return mix::step<false>(here);
    case Op::Out: return output_step<Cards>(here);
    case Op::Receive: return mixer_step<Cards>(here);
    case Op::SplitRoute: return route_step<Cards, true>(here);
    case Op::Gate: return short_gate<512 / Cards>(here);
    case Op::Down: return down_warp<512 / Cards>(here);
    case Op::Send: return add_local<Cards>(here);
    default: break;
  }
  here.wait();
  switch (op) {
    case Op::Prepare:
      delta::prepare_row<true, false, Cards>(s.as<state_delta_part_t>(), b % (8 / Cards) * 8 + w, b / (8 / Cards));
      break;
    case Op::Norm: delta::norm_row<Cards>(s.as<state_delta_part_t>(), b % (4 / Cards) * 8 + w, b / (4 / Cards)); break;
    case Op::Expand: expand(s.as<state_expand_t>(), b); break;
    case Op::SplitLexical: receive_words<Cards>(s.as<LexReceive>(), b); break;
    case Op::LexProject: project_words(s.as<state_lexical_t>(), b * 8 + w); break;
    case Op::LexGate: lexicon::gate(s.as<state_lexical_t>(), b % 4, b / 4); break;
    case Op::Convolve:
      for (int j = b; j < s.rows * 32; j += Blocks)
        lexicon::convolve(s.as<state_lexical_t>(), j % 32, j / 32);
      break;
    case Op::Cache: indexed::cache_row<Cards>(s.as<attention_indexed_t>(), b % 2 * 8 + w, b / 2); break;
    case Op::Score: indexed::score_row(s.as<attention_indexed_t>(), b % 16 * 8 + w, 128, b / 16); break;
    case Op::Select: indexed::select_row(s.as<attention_indexed_t>(), b); break;
    case Op::Attend: {
      auto& scratch = *reinterpret_cast<indexed::Scratch<1>*>(here.room());
      if (s.blocks == 16 * s.rows) history<Cards>(here, s.as<attention_indexed_t>(), scratch);
      else indexed::attend_row<Cards>(s.as<attention_indexed_t>(), b % (16 / Cards), b / (16 / Cards), scratch);
      break;
    }
    case Op::Scan: scan::find(s.as<head_scan_t>(), b, *reinterpret_cast<scan::Scratch*>(here.room())); break;
    case Op::Rescore: scan::choose(s.as<head_scan_t>(), b, *reinterpret_cast<scan::Result*>(here.room())); break;
    case Op::Pick: peer_best<Cards>(s.as<links_qwen_pick_t>()); break;
    case Op::Head: head(s.as<head_greedy_half_t>(), b, here.room()); break;
    case Op::Shortlist: shortlist(here, s.as<head_greedy_half_t>(), b); break;
    case Op::Best: best(here, s.as<head_greedy_half_t>(), b); break;
    case Op::PeerBest: peer_best<Cards>(s.as<links_qwen_best_t>()); break;
    default: break;
  }
  here.block_tells();
}
}  // namespace honeypot::qwen
