// SPDX-License-Identifier: Apache-2.0
// What the launches of a round's layers have in common, the state layers' (qwen_delta.cuh) and the heads' (qwen_heads.cuh): the chats whose rows
// they take, the projection that they begin with, and the last matrix of the half layer, which stands in front of the mixer.
#pragma once
#include "qwen_mixer.cuh"

namespace honeypot::qwen {

using mixer::as;
constexpr int Chats = 8;              // in a launch
constexpr int Crew = 160, Sides = 2;  // sides of 256 threads, of which a block has two

// Whose rows a launch has: one chat's stand together. Worked out by the door.
struct Groups {
  int count;
  unsigned long long slots;   // where a chat's state is: eight bits each
  unsigned long long firsts;  // its first row, and behind the last chat's the number of rows: six bits each
  unsigned long long whose;   // a row's chat: four bits each
  __host__ __device__ __forceinline__ int slot(int chat) const { return int(slots >> 8 * chat) & 255; }
  __host__ __device__ __forceinline__ int first(int chat) const { return int(firsts >> 6 * chat) & 63; }
  __host__ __device__ __forceinline__ int chat(int row) const { return int(whose >> 4 * row) & 15; }
};

// Says what is wrong with a door's chats, or nothing.
inline const char* take(Groups& g, int all, int slots, const int32_t* which, const int32_t* counts) {
  if (all < 1 || all > Most) return "rows out of range";
  if (slots < 1 || slots > 64) return "slots out of range";
  int rows = 0;
  for (g = {}; g.count < Chats && counts[g.count]; ++g.count) {
    const int slot = which[g.count], many = counts[g.count];
    if (many < 1 || many > Rows) return "more than eight rows of a chat";
    if (slot < 0 || slot >= slots || rows + many > all) return "a chat that is not there";
    for (int i = 0; i < g.count; ++i)
      if (which[i] == slot) return "a chat stands here twice";
    g.slots |= uint64_t(slot) << 8 * g.count;
    for (int i = 0; i < many; ++i) g.whose |= uint64_t(g.count) << 4 * rows++;
    g.firsts |= uint64_t(rows) << 6 * (g.count + 1);
  }
  return rows == all ? nullptr : "rows that belong to nobody";
}

__device__ __forceinline__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float4 floats(uint4 v) { return make_float4(__uint_as_float(v.x), __uint_as_float(v.y), __uint_as_float(v.z), __uint_as_float(v.w)); }
__device__ __forceinline__ float4 times(float4 v, float by) { return make_float4(v.x * by, v.y * by, v.z * by, v.w * by); }

// `Eights`: of rows, one or two.
template <int Eights>
struct Product {
  uint4 x[Hidden / 8][Rows * Eights];  // the launch's rows, all of them together for every eight places, and at every other of these turned()
  Piece sums[Sides][8][Eights];
};

// The launch's rows times eight columns a part and side, from `part` on; `then` says which part comes behind one: `End` if none does, `Idle` for a turn
// without one. Both sides of a block have parts, or both have none. `from` gives the line of the matrix where a part begins. A warp has an eighth of
// the places; at the end it has a row of each eight, and eight lanes a pair of columns, as `late` gets them. A step's weights are asked for when
// the place of those four steps before is empty, also over the end of a part. `begin` is called when the first ones are on their way, `early`
// when a part begins, `between` when it is over, and behind a turn without one.
constexpr int End = -1, Idle = -2;

// Of a part's eight lines the second four steps of every warp as far as the second cache, 64 bytes a thread: that is what a prefetch brings on this card (MEASURED, a V100, 2026-12-29; a line has 128).
__device__ __forceinline__ void nearer(const half* part) {
  const int t = in_side();
  asm volatile("prefetch.global.L2 [%0];" :: "l"(as<char>(part + size_t(t >> 5) * Hidden) + ((t >> 2 & 7) * 8 + 4 + (t & 3)) * 64));
}
template <int Eights, class Loader = weights::Half, class Given, class From, class Then, class Begin, class Early, class Late, class Between>
__device__ __forceinline__ void project(const Given& given, int rows, Product<Eights>& hall, int part, const From& from, const Then& then, const Begin& begin, const Early& early, const Late& late,
                                        const Between& between, float scale = 1.f) {
  constexpr int Units = Hidden / 8 / 32 / 4, Lines = Rows * Eights, Threads = 256 * Sides;
  const int t = in_side(), lane = t & 31, warp = t >> 5;
  const Seat seat(lane);
  const auto bring = [&] {
    const int all = self();
    uint4 got[Hidden / 8 * Lines / Threads];
    given.template every<Threads / Lines>(got, min(all % Lines, rows - 1), all / Lines);
#pragma unroll
    for (int i = 0; i < Hidden / 8 * Lines / Threads; ++i) (&hall.x[0][0])[turned(all, all / Lines) + i * Threads] = got[i];
  };
  if (!Given::Waits) bring();
  auto& own = hall.sums[side()];
  const auto by_warp = [](int w) { return Turned(w * 4 + w / 4); };  // who adds up takes from all eight warps' pieces at once
  const auto weights = [&](int part) { return Loader::project_ptr(from(part), warp, lane, seat); };
  const uint4* w = weights(part);
  typename Loader::ProjectHeld held;
  Loader::load_unit(held, w);
  begin();
  // Rows that somebody still works on are asked for when the first weights are on their way. Until they come the card's memory has little to do: so the rest of this part's weights comes nearer.
  // More than that is no gain: with the next part's as well a layer and its experts took 4 us longer (MEASURED, a V100, 2026-12-30).
  if (Given::Waits) {
    if (part != Idle) Loader::prefetch_project(from(part), t);
    given.sign(part), bring();
  }
  __syncthreads();
#pragma unroll 1
  for (int behind; part != End; part = behind) {
    behind = then(part);
    if (part != Idle) {
      const bool more = behind >= 0;
      early(part, more);
      const uint4* const next = weights(more ? behind : part);
      Tile sum[Eights];
#pragma unroll
      for (int e = 0; e < Eights; ++e) sum[e].clear();
#pragma unroll 1
      for (int u = 0; u < Units; ++u) {
        const bool inside = u + 1 < Units;
        const uint4* const then_w = inside ? Loader::next_unit(w, u + 1) : next;
        Loader::step_unit(held, then_w, inside || more, [&](int j, uint4 ww) {
          const uint4* const x = hall.x[warp * 32 + seat.group + 4 * (u * 4 + j)] + turned(seat.line, seat.group);
#pragma unroll
          for (int e = 0; e < Eights; ++e) eight(sum[e], x[e * Rows], ww);
        });
      }
      w = next;
      // The warp's four groups of lanes, then the eight warps.
#pragma unroll
      for (int e = 0; e < Eights; ++e) {
        add_groups(sum[e]);
        if (!(lane & 12)) put_group(own[warp][e], sum[e], by_warp(warp));
      }
      __syncthreads();
      float2 v[Eights];
#pragma unroll
      for (int e = 0; e < Eights; ++e) {
        v[e] = by_warp(lane % 8).of(own[lane % 8][e], warp, lane / 8);
#pragma unroll
        for (int far = 1; far < 8; far *= 2) v[e].x += __shfl_xor_sync(~0u, v[e].x, far), v[e].y += __shfl_xor_sync(~0u, v[e].y, far);
        if constexpr (Loader::Scaled) v[e].x *= scale, v[e].y *= scale;
      }
      late(part, v);
    }
    between(part);
    __syncthreads();
  }
}

// 32 columns of the half layer's last matrix a side, as `part` counts them. The block's sides share the rows that it takes, 1,024 places
// at a time, which its blocks have put into `output`.
template <int Eights>
struct Last {
  uint4 seen[Rows * Eights][mixer::Seen / 8];  // as turned_place() has them
  mixer::Outcome<Eights> ours[Sides];
};
template <int Eights, class Loader = weights::Half, int Width, class Next, class Ask>
__device__ __forceinline__ void last(const Next& next, typename Loader::Source matrix, const half (*output)[Width], Last<Eights>& hall, int part, const Ask& ask) {
  constexpr int Chunk = mixer::Seen, Each = Chunk / 8 / 32;
  const int lane = self() & 31, row = self() >> 5;
  mixer::out<Eights, Loader>(next, hall.ours[side()], part, matrix, [&](int chunk) {
    const int base = chunk * Chunk;
    first_sign(output[part % next.rows] + base + part % (Chunk / 16) * 16);
    if (row < next.rows) {
      uint4 got[Each];
      await([&] {
        bool all = true;
#pragma unroll
        for (int i = 0; i < Each; ++i) got[i] = look4(output[row] + base + (lane + 32 * i) * 8), all = all && there(got[i]);
        return all;
      }, next.state);
#pragma unroll
      for (int i = 0; i < Each; ++i) hall.seen[row][turned_place(lane + 32 * i, row)] = got[i];
    }
    __syncthreads();
    return [&](int row, int half, int group) { return Fourths(hall.seen[row] + half * (Chunk / 16), row, group); };
  }, ask);
}

}  // namespace honeypot::qwen
