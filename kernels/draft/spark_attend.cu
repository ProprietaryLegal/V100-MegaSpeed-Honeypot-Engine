// SPDX-License-Identifier: Apache-2.0
// PLI Labs' twelve-card build e1bc3acc3a2a355b, v41draft5/attend.cu. Changed for Honeypot.
// The attention of a layer of the V4.1 drafter in one launch, from the half's normalized input to wo_b's output. v41dk23 does it in seven (dense8, prepare,
// a comparison, dense8, draft_attend, dense8 twice), and between two launches the card runs empty and fills again.
//
// 64 blocks stay from the first multiply to the last and wait for each other five times. That leaves 16 units to anyone else, so a block of another launch
// that waits for something never keeps one of these out. The four multiplies are the same one: 1,280 warps share a phase's steps of 32 inputs as evenly as
// its tiles allow, eight a warp, where dense8 has eight to thirty.
//
// The rounding points are dense8.cuh's, prepare's and attend.cu's. The order of a sum is not everywhere: an output's 160, 40, 128 or 64 steps are cut into 20, 5, 20 or 6
// parts instead of 16, 8, 16 or 8, and the query's square sum is taken in another order. So the last bit can differ, never the text: the target checks every guess.
#include "spark_shared.cuh"

namespace {
constexpr int Dim = KeyDim, Low = 1280, Wide = Heads * Dim, Mid = 2048, Turned = 64;
constexpr int Blocks = 64, Warps = 20, Threads = Warps * 32;
// The attention proper: 40 blocks, each a row, eight heads and a group of 128 of the 512 dimensions, whose keys it holds itself.
constexpr int Group = 128, Groups = Dim / Group, Seekers = Rows * 2 * Groups, Keys = Context + 8, KeyWarps = 5, Slots = KeyWarps * 32, Halves = 2;
static_assert(Slots >= Keys && Keys >= Context + Rows && Seekers <= Blocks);
constexpr int Longest = 1 << 20;  // so many places the page table speaks for

struct Attend {
  Dense wq_a, wkv, wq_b, wo_a[2], wo_b;
  const half* x;                  // [5, 5120]
  const float *q_norm, *k_norm;   // [1280], [512]
  const int64_t *positions, *slots;  // [5]; a row whose slot is negative has no key and no answer
  const float* rope;              // [5, 64] cosines and sines for these positions
  half* cache;                    // [pages, block, 512], a page every `stride` values: read before the rows, and the rows' own keys go in at their places
  const int* table;               // the page of each `block` positions, negative: none
  const float* sink;              // [16]
  half *qa, *kv, *keys, *q, *seen, *low, *out;  // [5, 1280 / 512 / 512 / 8192 / 8192 / 2048 / 5120]; all but `out` are work space
  float *turn, *scores;           // work space: [5, 64], a row's cosines and sines; [5, 16 heads, 4 groups, 160 keys], a group's share of the scores
  unsigned* arrived;              // [1], counts the blocks' arrivals, 320 a launch: needs no reset
  int64_t stride;
  int block;
  honeypot::streams::Late late;  // by a block more, if it has rows
};

struct Scores {
  half key[Keys][Group];
  union {
    struct {
      half query[8][Group];
      float part[Halves][8][Slots];
    };
    struct {
      half prob[8][Slots];
      float share[8][KeyWarps], peak[Group / 32][8], turn[Turned];
    };
  };
  bool known[Slots];  // false: no key, or one the drafter may not look at
};
struct Norms {
  float square[Rows + 1][Warps], most[2][4];
};
struct Sums {
  half own[Rows][Low];  // the normalized query latent, each block its own copy, for the second multiply
  float2 part[Warps][Rows][16];
  Norms norms;  // not in the room of `part`: the second multiply writes there while others still read these
};
union Room {  // the scores come after the second multiply and are gone before the third
  Sums sums;
  Scores scores;
};
static_assert(sizeof(Room) <= 48 << 10);

// Every block has come this far, and what each wrote is there for all.
__device__ __forceinline__ void all_here(const Attend& a) {
  __threadfence();
  __syncthreads();
  if (!threadIdx.x) {
    const unsigned until = (atomicAdd(a.arrived, 1u) / Blocks + 1u) * Blocks;
    unsigned seen;
    for (const long long since = now(); int((seen = *static_cast<volatile unsigned*>(a.arrived)) - until) < 0;) look(since, "attention: the launch's other blocks", seen);
    __threadfence();
  }
  __syncthreads();
}

// The phases of the multiply: how many tiles, tiles a block, warps a tile, steps of 32 inputs.
struct Phase {
  int tiles, each, warps, steps;
};
__constant__ const Phase phases[4] = {{(Low + Dim) / 32, 1, 20, Hidden / 32}, {Wide / 32, 4, 5, Low / 32}, {Mid / 32, 1, 20, Wide / 2 / 32}, {Hidden / 32, 3, 6, Mid / 32}};
struct Part {
  Dense m;
  const half* x;
  half* y;
  int x_line, y_line, tile;
};
__device__ __forceinline__ Part part_of(const Attend& a, const half* own, int p, int tile) {
  constexpr int Half = Mid / 2 / 32;
  if (p == 0 && tile < Low / 32) return {a.wq_a, a.x, a.qa, Hidden, Low, tile};
  if (p == 0) return {a.wkv, a.x, a.kv, Hidden, Dim, tile - Low / 32};
  if (p == 1) return {a.wq_b, own, a.q, Low, Wide, tile};
  if (p == 2) return {a.wo_a[tile / Half], a.seen + tile / Half * (Wide / 2), a.low + tile / Half * (Mid / 2), Wide, Mid, tile % Half};
  return {a.wo_b, a.low, a.out, Mid, Hidden, tile};
}

struct Step {
  uint4 w[2], x[4];
  int unit;
};

__device__ __forceinline__ void multiply(const Attend& a, Sums& room, int p) {
  const int t = own_thread(), lane = t & 31, warp = t >> 5;
  const Phase& f = phases[p];
  const int first = own_block() * f.each;
  {
    const int nth = warp / f.warps, w = warp % f.warps, tile = first + nth, row = (lane & 3) + (lane >> 4) * 4;
    if (nth < f.each && tile < f.tiles) {
      const Part m = part_of(a, room.own[0], p, tile);
      const int from = w * f.steps / f.warps, to = (w + 1) * f.steps / f.warps;
      const uint4* wp = m.m.codes + size_t(m.tile) * (f.steps * 2) * 32 + lane;
      const uint8_t* sp = m.m.scale + m.tile * f.steps;
      const uint4* xp = reinterpret_cast<const uint4*>(m.x + row * m.x_line);
      const auto fetch = [&](Step& s, int j) {
        s.unit = __ldg(sp + j);
#pragma unroll
        for (int i = 0; i < 2; ++i) s.w[i] = __ldcs(wp + (j * 2 + i) * 32);
#pragma unroll
        for (int i = 0; i < 4; ++i) s.x[i] = row < Rows ? xp[j * 4 + i] : make_uint4(0u, 0u, 0u, 0u);
      };
      float c[8] = {};
      Step here, next;
      fetch(here, from);
      int unit = here.unit;
#pragma unroll 1
      for (int j = from; j < to; ++j) {
        if (j + 1 < to) fetch(next, j + 1);  // is on its way while this step is multiplied
        const float move = two_to(unit - here.unit);
        unit = here.unit;
#pragma unroll
        for (int i = 0; i < 8; ++i) c[i] = __fmul_rn(c[i], move);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const uint32_t q[4] = {here.w[i].x, here.w[i].y, here.w[i].z, here.w[i].w};
          const uint4 x0 = here.x[2 * i], x1 = here.x[2 * i + 1];
          const uint32_t x[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            uint32_t lo, hi;
            pairs(q[k], lo, hi);
            MMA(c, x[2 * k], x[2 * k + 1], lo, hi);
          }
        }
        here = next;
      }
      const float last = two_to(unit - 127 + 8);
#pragma unroll
      for (int i = 0; i < 8; i += 2) {
        const int r = (lane & 1) + (i & 2) + (lane >> 4) * 4, pair = (lane & 12) + (lane & 2) / 2 + (i >> 2) * 2;
        if (r < Rows) room.part[warp][r][pair] = make_float2(__fmul_rn(c[i], last), __fmul_rn(c[i + 1], last));
      }
    }
  }
  __syncthreads();
  const int nth = t / (Rows * 16), row = t / 16 % Rows, pair = t % 16, tile = first + nth;
  if (nth < f.each && tile < f.tiles) {
    const Part m = part_of(a, room.own[0], p, tile);
    float2 v = room.part[nth * f.warps][row][pair];
#pragma unroll 1
    for (int w = 1; w < f.warps; ++w) {
      const float2 u = room.part[nth * f.warps + w][row][pair];
      v.x = __fadd_rn(v.x, u.x), v.y = __fadd_rn(v.y, u.y);
    }
    reinterpret_cast<uint32_t*>(m.y + row * m.y_line)[m.tile * 16 + pair] = rounded(v);
  }
}

// The query latent's norm, every block for itself. Blocks 0 to 4 beside it a row's key: norm, rotation, round trip.
__device__ __forceinline__ void prepare(const Attend& a, Room& room) {
  const int t = own_thread(), warp = t >> 5, lane = t & 31, b = own_block();
  const bool key = b < Rows && t < Dim / 4;
  Norms& n = room.sums.norms;
  float2 v[Rows], k[2] = {};
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
    v[r] = halves(__ldcg(reinterpret_cast<const uint32_t*>(a.qa + r * Low) + t));
    const float s = warp_sum(__fadd_rn(__fmul_rn(v[r].x, v[r].x), __fmul_rn(v[r].y, v[r].y)));
    if (!lane) n.square[r][warp] = s;
  }
  if (key) {
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      k[i] = halves(__ldcg(reinterpret_cast<const uint32_t*>(a.kv + b * Dim) + t + i * 128));
      s = __fadd_rn(s, __fadd_rn(__fmul_rn(k[i].x, k[i].x), __fmul_rn(k[i].y, k[i].y)));
    }
    s = warp_sum(s);
    if (!lane) n.square[Rows][warp] = s;
  }
  __syncthreads();
  const float2 w = __ldg(reinterpret_cast<const float2*>(a.q_norm) + t);
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
    float s = n.square[r][0];
#pragma unroll
    for (int i = 1; i < Warps; ++i) s = __fadd_rn(s, n.square[r][i]);
    const float inv = rsqrt_ftz(__fadd_rn(s / float(Low), NormEps));
    reinterpret_cast<uint32_t*>(room.sums.own[r])[t] = rounded(make_float2(__fmul_rn(__fmul_rn(v[r].x, inv), w.x), __fmul_rn(__fmul_rn(v[r].y, inv), w.y)));
  }
  if (key) {
    const float s = __fadd_rn(__fadd_rn(n.square[Rows][0], n.square[Rows][2]), __fadd_rn(n.square[Rows][1], n.square[Rows][3]));
    const float inv = rsqrt_ftz(__fadd_rn(s / float(Dim), NormEps));
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const float2 u = __ldg(reinterpret_cast<const float2*>(a.k_norm) + t + i * 128);
      k[i] = halves(rounded(make_float2(__fmul_rn(__fmul_rn(k[i].x, inv), u.x), __fmul_rn(__fmul_rn(k[i].y, inv), u.y))));
    }
    if (warp == 3) {  // pairs 224 to 255 turn
      const float c = __ldg(a.rope + b * 64 + lane), s = __ldg(a.rope + b * 64 + 32 + lane);
      a.turn[b * 64 + lane] = c, a.turn[b * 64 + 32 + lane] = s;
      k[1] = halves(rounded(rotate(k[1], c, s)));
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const float m = warp_most(fmaxf(fabsf(k[i].x), fabsf(k[i].y)));
      if (!lane) n.most[i][warp] = m;
    }
  }
  __syncthreads();
  if (key) {
    // The next guesses may stand behind these, before the target has checked them (desk::Order::Guess). When it has, spark_context writes over them.
    // Behind the longest text's last place the table has no page, and nobody guesses on from there.
    const int place = int(__ldg(a.positions + b)), page = __ldg(a.slots + b) >= 0 && place < Longest ? __ldg(a.table + place / a.block) : -1;
    half* const ring = page >= 0 ? a.cache + page * a.stride + size_t(place % a.block) * Dim : nullptr;
#pragma unroll
    for (int i = 0; i < 2; ++i) {  // two warps hold one group of 128 values
      const int lowest = trip_exponent(fmaxf(n.most[i][warp & 2], n.most[i][(warp & 2) + 1]));
      const uint32_t pair = rounded(make_float2(trip(k[i].x, lowest), trip(k[i].y, lowest)));
      reinterpret_cast<uint32_t*>(a.keys + b * Dim)[t + i * 128] = pair;
      if (ring) reinterpret_cast<uint32_t*>(ring)[t + i * 128] = pair;
    }
  }
}

struct Seat {
  int token, head0, group;
};
__device__ __forceinline__ Seat own_seat() {
  const int b = own_block();
  return {b / (2 * Groups), b / Groups % 2 * 8, b % Groups};
}

// attend.cu's launch in two halves. First the share of a block's 128 dimensions in the scores of eight heads against the 128 keys before the round and the rows'
// own. All that a block needs of the card's memory it asks for at once and keeps.
__device__ __forceinline__ void score(const Attend& a, Scores& m) {
  const int t = own_thread(), lane = t & 31, warp = t >> 5, r = (lane & 3) + (lane >> 4) * 4;
  const Seat at = own_seat();
  {
    constexpr int Each = (Keys * Group / 8 + Threads - 1) / Threads;
    const int first = int(__ldg(a.positions)) - Context;
    uint4 v[Each];
    bool known[Each];
#pragma unroll
    for (int i = 0; i < Each; ++i) {
      const int n = t + i * Threads, row = n / (Group / 8), place = first + row;
      const half* from = nullptr;
      if (row < Context) {
        const int page = place >= 0 ? __ldg(a.table + place / a.block) : -1;
        if (page >= 0) from = a.cache + page * a.stride + size_t(place % a.block) * Dim;
      } else if (row < Context + Rows && __ldg(a.slots + (row - Context)) >= 0) {
        from = a.keys + (row - Context) * Dim;
      }
      known[i] = from != nullptr;
      v[i] = from ? __ldcg(reinterpret_cast<const uint4*>(from + at.group * Group) + n % (Group / 8)) : make_uint4(0u, 0u, 0u, 0u);
    }
    if (t < 8 * Group / 2) {
      const int head = t / (Group / 2), pair = t % (Group / 2), turned = pair - (Group - Turned) / 2;
      uint32_t q = __ldcg(reinterpret_cast<const uint32_t*>(a.q + (size_t(at.token) * Heads + at.head0 + head) * Dim + at.group * Group) + pair);
      if (at.group == Groups - 1 && turned >= 0) {
        const float* const cs = a.turn + at.token * 64 + turned;
        q = rounded(rotate(halves(q), __ldcg(cs), __ldcg(cs + 32)));
      }
      reinterpret_cast<uint32_t*>(m.query[head])[pair] = q;
    }
#pragma unroll
    for (int i = 0; i < Each; ++i) {
      const int n = t + i * Threads, row = n / (Group / 8), column = n % (Group / 8);
      if (row >= Keys) break;
      reinterpret_cast<uint4*>(m.key[row])[column] = v[i];
      if (!column) m.known[row] = known[i];
    }
  }
  __syncthreads();
  if (warp < Halves * KeyWarps) {
    constexpr int Steps = Group / Halves / 4;
    const int half_ = warp / KeyWarps, keys = warp % KeyWarps * 32, k = keys + ((lane >> 2) & 3) * 8 + r;
    const uint2* const q = reinterpret_cast<const uint2*>(m.query[r]) + half_ * Steps;
    const uint2* const key = reinterpret_cast<const uint2*>(m.key[k < Keys ? k : 0]) + half_ * Steps;
    float c[8] = {};
#pragma unroll 4
    for (int j = 0; j < Steps; ++j) {
      const uint2 x = q[j], y = k < Keys ? key[j] : make_uint2(0u, 0u);
      MMA(c, x.x, x.y, y.x, y.y);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) m.part[half_][(lane & 1) + (i & 2) + (lane >> 4) * 4][keys + ((lane >> 2) & 3) * 8 + (lane & 2) + (i >> 2) * 4 + (i & 1)] = c[i];
  }
  __syncthreads();
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int n = t + p * Threads, q = n / Slots, k = n % Slots;
    a.scores[((size_t(at.token) * Heads + at.head0 + q) * Groups + at.group) * Slots + k] = __fadd_rn(m.part[0][q][k], m.part[1][q][k]);
  }
}

// Then the odds of the eight heads, by each of the four blocks for itself, and the keys' sum under them in the block's own 128 columns, one group of the round trip.
__device__ __forceinline__ void answer(const Attend& a, Scores& m) {
  const int t = own_thread(), lane = t & 31, warp = t >> 5, r = (lane & 3) + (lane >> 4) * 4;
  const Seat at = own_seat();
  float e[2], top[2], sink[2];  // forty pieces of (query, 32 keys), two a warp
  {
    const bool answers = __ldg(a.slots + at.token) >= 0;
    float s[2][Groups];
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int piece = warp + p * Warps, q = at.head0 + piece / KeyWarps, k = piece % KeyWarps * 32 + lane;
      sink[p] = __ldg(a.sink + q);
#pragma unroll
      for (int g = 0; g < Groups; ++g) s[p][g] = __ldcg(a.scores + ((size_t(at.token) * Heads + q) * Groups + g) * Slots + k);
    }
    if (t < Turned) m.turn[t] = __ldcg(a.turn + at.token * 64 + t);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int piece = warp + p * Warps, k = piece % KeyWarps * 32 + lane;
      const float sum = __fmul_rn(__fadd_rn(__fadd_rn(__fadd_rn(s[p][0], s[p][1]), s[p][2]), s[p][3]), 0.04419417382415922f);
      e[p] = answers && k < Keys && m.known[k] ? sum : -INFINITY;
      top[p] = warp_most(e[p]);
      if (!lane) m.share[piece / KeyWarps][piece % KeyWarps] = top[p];
    }
  }
  __syncthreads();
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    top[p] = sink[p];
#pragma unroll
    for (int g = 0; g < KeyWarps; ++g) top[p] = fmaxf(top[p], m.share[(warp + p * Warps) / KeyWarps][g]);
    e[p] = expf(__fsub_rn(e[p], top[p]));
  }
  __syncthreads();
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int piece = warp + p * Warps;
    const float s = warp_sum(e[p]);
    if (!lane) m.share[piece / KeyWarps][piece % KeyWarps] = s;
  }
  __syncthreads();
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int piece = warp + p * Warps, q = piece / KeyWarps, g = piece % KeyWarps;
    float sum = m.share[q][0];
#pragma unroll
    for (int i = 1; i < KeyWarps; ++i) sum = __fadd_rn(sum, m.share[q][i]);
    sum = __fadd_rn(sum, expf(__fsub_rn(sink[p], top[p])));
    m.prob[q][g * 32 + lane] = __float2half_rn(e[p] / sum);
  }
  __syncthreads();
  constexpr int SumWarps = Group / 32;
  const bool sums = warp < SumWarps;
  uint32_t w[4];
  if (sums) {  // the weighted sum: 32 columns a warp, keys four at a time in rising order
    const int col = warp * 32 + ((lane >> 2) & 3) * 8 + (lane >> 4) * 4;
    float c[8] = {};
#pragma unroll 2
    for (int k = 0; k < Keys; k += 4) {
      const uint2 p = *reinterpret_cast<const uint2*>(&m.prob[r][k]), y = *reinterpret_cast<const uint2*>(&m.key[k + (lane & 3)][col]);
      MMA_ROWS(c, p.x, p.y, y.x, y.y);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      w[i] = rounded(make_float2(c[2 * i], c[2 * i + 1]));
      const int pair = warp * 16 + (((lane >> 2) & 3) * 8 + (lane & 2) + (i >> 1) * 4) / 2, turned = pair - (Group - Turned) / 2;
      if (at.group == Groups - 1 && turned >= 0)
        w[i] = rounded(rotate(halves(w[i]), m.turn[turned], __fsub_rn(0.f, m.turn[turned + 32])));  // 0 - s: at position 0 the sine stays +0
    }
    // The largest value of each query's 128. A lane's rows are (lane & 1) + (0 or 2) + 4 (lane >> 4), so lanes that differ in bits 1 to 3 share.
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const float2 u = halves(w[h]), v = halves(w[h + 2]);
      float most = fmaxf(fmaxf(fabsf(u.x), fabsf(u.y)), fmaxf(fabsf(v.x), fabsf(v.y)));
#pragma unroll
      for (int i = 2; i <= 8; i <<= 1) most = fmaxf(most, __shfl_xor_sync(~0u, most, i));
      if (!(lane & 14)) m.peak[warp][(lane & 1) + h * 2 + (lane >> 4) * 4] = most;
    }
  }
  __syncthreads();
  if (sums)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int row = (lane & 1) + (i & 1) * 2 + (lane >> 4) * 4;
      const int lowest = trip_exponent(fmaxf(fmaxf(m.peak[0][row], m.peak[1][row]), fmaxf(m.peak[2][row], m.peak[3][row])));
      const int col = at.group * Group + warp * 32 + ((lane >> 2) & 3) * 8 + (lane & 2) + (i >> 1) * 4;
      const float2 v = halves(w[i]);
      reinterpret_cast<uint32_t*>(a.seen + (size_t(at.token) * Heads + at.head0 + row) * Dim)[col / 2] = rounded(make_float2(trip(v.x, lowest), trip(v.y, lowest)));
    }
}

// Eight blocks have no tile of the first multiply. They bring what the later steps ask for a few bytes at a time, the cached keys above all, into the shared cache.
__device__ __forceinline__ void foresee(const Attend& a) {
  constexpr int Line = 32, Lines = Dim * 2 / Line, Q = Low * 4 / Line, K = Dim * 4 / Line, Turn = 64 * 4 / Line;
  int n = (own_block() - phases[0].tiles) * Threads + own_thread();
  const int64_t* const at = a.positions;
  if (n < Context * Lines) {
    const int place = int(__ldg(at)) - Context + n / Lines, page = place >= 0 ? __ldg(a.table + place / a.block) : -1;
    if (page >= 0) warm(a.cache + page * a.stride + size_t(place % a.block) * Dim + n % Lines * (Line / 2));
  } else if ((n -= Context * Lines) < Q) {
    warm(a.q_norm + n * 8);
  } else if ((n -= Q) < K) {
    warm(a.k_norm + n * 8);
  } else if ((n -= K) < Rows * Turn) {
    warm(a.rope + (n / Turn) * 64 + n % Turn * 8);
  } else if ((n -= Rows * Turn) < Heads / 8) {
    warm(a.sink + n * 8);
  }
}

__global__ void __launch_bounds__(Threads, 1) attend_kernel(const __grid_constant__ Attend a) {
  __shared__ __align__(16) Room room;
  if (blockIdx.x == Blocks) return weigh(a.late);
#pragma unroll 1
  for (int p = 0; p < 4; ++p) {
    if (p == 0 && blockIdx.x >= phases[0].tiles) foresee(a);
    if (p == 1) prepare(a, room);
    if (p == 2) {
      if (blockIdx.x < Seekers) score(a, room.scores);
      all_here(a);
      if (blockIdx.x < Seekers) answer(a, room.scores);
      all_here(a);
    }
    multiply(a, room.sums, p);
    if (p < 3) all_here(a);
  }
}

// Multi-chat drafter attention (2..=4 chats -> 10, 15, or 20 rows) in one cooperative launch.
// Reads the five attention weight matrices (38.7 MB) once across all chats and computes each chat's
// norms, rotations, cache updates, scores, softmax, and late hyper-connection coefficients with
// identical floating-point order and 0 bytes other than single-chat `draft_spark_attend`.
constexpr int MaxChats = 4;

struct AttendMany {
  Dense wq_a, wkv, wq_b, wo_a[2], wo_b;
  const half* x;
  const float *q_norm, *k_norm;
  const int64_t* positions[MaxChats];
  const int64_t* slots[MaxChats];
  const float* rope[MaxChats];
  half* cache[MaxChats];
  const int* table[MaxChats];
  const float* sink;
  half *qa, *kv, *keys, *q, *seen, *low, *out;
  float *turn, *scores;
  unsigned* arrived;
  int64_t stride;
  int block, chats;
  honeypot::streams::Late late;
};

struct NormsMany {
  float square[2][Warps], most[2][4];
};
struct SumsMany {
  float2 part[Warps][8][16];
  NormsMany norms;
};
union RoomMany {
  SumsMany sums;
  Scores scores;
};
static_assert(sizeof(RoomMany) <= 48 << 10);

__device__ __forceinline__ void all_here_many(const AttendMany& a) {
  __threadfence();
  __syncthreads();
  if (!threadIdx.x) {
    const unsigned until = (atomicAdd(a.arrived, 1u) / Blocks + 1u) * Blocks;
    unsigned seen;
    for (const long long since = now(); int((seen = *static_cast<volatile unsigned*>(a.arrived)) - until) < 0;)
      look(since, "attention_many: the launch's other blocks", seen);
    __threadfence();
  }
  __syncthreads();
}

__device__ __forceinline__ Part part_of_many(const AttendMany& a, int p, int tile) {
  constexpr int Half = Mid / 2 / 32;
  if (p == 0 && tile < Low / 32) return {a.wq_a, a.x, a.qa, Hidden, Low, tile};
  if (p == 0) return {a.wkv, a.x, a.kv, Hidden, Dim, tile - Low / 32};
  if (p == 1) return {a.wq_b, a.qa, a.q, Low, Wide, tile};
  if (p == 2) return {a.wo_a[tile / Half], a.seen + tile / Half * (Wide / 2), a.low + tile / Half * (Mid / 2), Wide, Mid, tile % Half};
  return {a.wo_b, a.low, a.out, Mid, Hidden, tile};
}

struct WeightStep {
  uint4 w[2];
  int unit;
};

template <int Bands>
__device__ __forceinline__ void multiply_many(const AttendMany& a, SumsMany& room, int p) {
  const int t = own_thread(), lane = t & 31, warp = t >> 5;
  const Phase& f = phases[p];
  const int first = own_block() * f.each;
  const int rows = a.chats * Rows;
  const int nth = warp / f.warps, w = warp % f.warps, tile = first + nth, row = (lane & 3) + (lane >> 4) * 4;
  const bool active = nth < f.each && tile < f.tiles;
  float c[Bands][8] = {};
  int unit = 0;
  if (active) {
    const Part m = part_of_many(a, p, tile);
    const int from = w * f.steps / f.warps, to = (w + 1) * f.steps / f.warps;
    const uint4* wp = m.m.codes + size_t(m.tile) * (f.steps * 2) * 32 + lane;
    const uint8_t* sp = m.m.scale + m.tile * f.steps;
    const auto fetch_w = [&](WeightStep& s, int j) {
      s.unit = __ldg(sp + j);
#pragma unroll
      for (int i = 0; i < 2; ++i) s.w[i] = __ldcs(wp + (j * 2 + i) * 32);
    };
    WeightStep here, next;
    fetch_w(here, from);
    unit = here.unit;
#pragma unroll 1
    for (int j = from; j < to; ++j) {
      if (j + 1 < to) fetch_w(next, j + 1);
      const float move = two_to(unit - here.unit);
      unit = here.unit;
#pragma unroll
      for (int b = 0; b < Bands; ++b)
#pragma unroll
        for (int i = 0; i < 8; ++i) c[b][i] = __fmul_rn(c[b][i], move);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint32_t q0 = (i & 1) ? here.w[i >> 1].z : here.w[i >> 1].x;
        const uint32_t q1 = (i & 1) ? here.w[i >> 1].w : here.w[i >> 1].y;
        uint32_t lo0, hi0, lo1, hi1;
        pairs(q0, lo0, hi0);
        pairs(q1, lo1, hi1);
#pragma unroll
        for (int b = 0; b < Bands; ++b) {
          const int r = b * 8 + row;
          const uint4 x = r < rows ? __ldcg(reinterpret_cast<const uint4*>(m.x + size_t(r) * m.x_line) + j * 4 + i) : make_uint4(0u, 0u, 0u, 0u);
          MMA(c[b], x.x, x.y, lo0, hi0);
          MMA(c[b], x.z, x.w, lo1, hi1);
        }
      }
      here = next;
    }
  }
  const float last = two_to(unit - 127 + 8);
  const int r_nth = t / (8 * 16), r_in_band = t / 16 % 8, r_pair = t % 16, r_tile = first + r_nth;
  const bool r_active = r_nth < f.each && r_tile < f.tiles;
#pragma unroll
  for (int b = 0; b < Bands; ++b) {
    if (active) {
#pragma unroll
      for (int i = 0; i < 8; i += 2) {
        const int r = (lane & 1) + (i & 2) + (lane >> 4) * 4, pair = (lane & 12) + (lane & 2) / 2 + (i >> 2) * 2;
        if (b * 8 + r < rows) room.part[warp][r][pair] = make_float2(__fmul_rn(c[b][i], last), __fmul_rn(c[b][i + 1], last));
      }
    }
    __syncthreads();
    const int gr = b * 8 + r_in_band;
    if (r_active && gr < rows) {
      const Part m = part_of_many(a, p, r_tile);
      float2 v = room.part[r_nth * f.warps][r_in_band][r_pair];
#pragma unroll 1
      for (int ww = 1; ww < f.warps; ++ww) {
        const float2 u = room.part[r_nth * f.warps + ww][r_in_band][r_pair];
        v.x = __fadd_rn(v.x, u.x), v.y = __fadd_rn(v.y, u.y);
      }
      reinterpret_cast<uint32_t*>(m.y + size_t(gr) * m.y_line)[m.tile * 16 + r_pair] = rounded(v);
    }
    if (b + 1 < Bands) __syncthreads();
  }
}

// Each block b < rows normalizes row b's query latent in-place in `a.qa` (L2) and prepares row b's key
// into `a.keys[b]` and chat `b / 5`'s ring cache.
__device__ __forceinline__ void prepare_many(const AttendMany& a, RoomMany& room) {
  const int b = own_block(), rows = a.chats * Rows;
  if (b >= rows) return;
  const int t = own_thread(), warp = t >> 5, lane = t & 31;
  const int chat = b / Rows, local = b % Rows;
  const bool key = t < Dim / 4;
  NormsMany& n = room.sums.norms;
  const float2 v = halves(__ldcg(reinterpret_cast<const uint32_t*>(a.qa + b * Low) + t));
  {
    const float s = warp_sum(__fadd_rn(__fmul_rn(v.x, v.x), __fmul_rn(v.y, v.y)));
    if (!lane) n.square[0][warp] = s;
  }
  float2 k[2] = {};
  if (key) {
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      k[i] = halves(__ldcg(reinterpret_cast<const uint32_t*>(a.kv + b * Dim) + t + i * 128));
      s = __fadd_rn(s, __fadd_rn(__fmul_rn(k[i].x, k[i].x), __fmul_rn(k[i].y, k[i].y)));
    }
    s = warp_sum(s);
    if (!lane) n.square[1][warp] = s;
  }
  __syncthreads();
  {
    const float2 w = __ldg(reinterpret_cast<const float2*>(a.q_norm) + t);
    float s = n.square[0][0];
#pragma unroll
    for (int i = 1; i < Warps; ++i) s = __fadd_rn(s, n.square[0][i]);
    const float inv = rsqrt_ftz(__fadd_rn(s / float(Low), NormEps));
    reinterpret_cast<uint32_t*>(a.qa + b * Low)[t] = rounded(make_float2(__fmul_rn(__fmul_rn(v.x, inv), w.x), __fmul_rn(__fmul_rn(v.y, inv), w.y)));
  }
  if (key) {
    const float s = __fadd_rn(__fadd_rn(n.square[1][0], n.square[1][2]), __fadd_rn(n.square[1][1], n.square[1][3]));
    const float inv = rsqrt_ftz(__fadd_rn(s / float(Dim), NormEps));
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const float2 u = __ldg(reinterpret_cast<const float2*>(a.k_norm) + t + i * 128);
      k[i] = halves(rounded(make_float2(__fmul_rn(__fmul_rn(k[i].x, inv), u.x), __fmul_rn(__fmul_rn(k[i].y, inv), u.y))));
    }
    if (warp == 3) {
      const float c = __ldg(a.rope[chat] + local * 64 + lane), sn = __ldg(a.rope[chat] + local * 64 + 32 + lane);
      a.turn[b * 64 + lane] = c, a.turn[b * 64 + 32 + lane] = sn;
      k[1] = halves(rounded(rotate(k[1], c, sn)));
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const float m = warp_most(fmaxf(fabsf(k[i].x), fabsf(k[i].y)));
      if (!lane) n.most[i][warp] = m;
    }
  }
  __syncthreads();
  if (key) {
    const int place = int(__ldg(a.positions[chat] + local));
    const int page = __ldg(a.slots[chat] + local) >= 0 && place >= 0 && place < Longest ? __ldg(a.table[chat] + place / a.block) : -1;
    half* const ring = page >= 0 ? a.cache[chat] + page * a.stride + size_t(place % a.block) * Dim : nullptr;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int lowest = trip_exponent(fmaxf(n.most[i][warp & 2], n.most[i][(warp & 2) + 1]));
      const uint32_t pair = rounded(make_float2(trip(k[i].x, lowest), trip(k[i].y, lowest)));
      reinterpret_cast<uint32_t*>(a.keys + b * Dim)[t + i * 128] = pair;
      if (ring) reinterpret_cast<uint32_t*>(ring)[t + i * 128] = pair;
    }
  }
}

__device__ __forceinline__ void score_many(const AttendMany& a, Scores& m, int seat) {
  const int t = own_thread(), lane = t & 31, warp = t >> 5, r = (lane & 3) + (lane >> 4) * 4;
  const int gtok = seat / (2 * Groups), chat = gtok / Rows;
  const int head0 = seat / Groups % 2 * 8, group = seat % Groups;
  {
    constexpr int Each = (Keys * Group / 8 + Threads - 1) / Threads;
    const int first = int(__ldg(a.positions[chat])) - Context;
    const int* const table = a.table[chat];
    const half* const cache = a.cache[chat];
    const int64_t* const slots = a.slots[chat];
    uint4 v[Each];
    bool known[Each];
#pragma unroll
    for (int i = 0; i < Each; ++i) {
      const int n = t + i * Threads, row = n / (Group / 8), place = first + row;
      const half* from = nullptr;
      if (row < Context) {
        const int page = place >= 0 && place < Longest ? __ldg(table + place / a.block) : -1;
        if (page >= 0) from = cache + page * a.stride + size_t(place % a.block) * Dim;
      } else if (row < Context + Rows && __ldg(slots + (row - Context)) >= 0) {
        from = a.keys + (chat * Rows + (row - Context)) * Dim;
      }
      known[i] = from != nullptr;
      v[i] = from ? __ldcg(reinterpret_cast<const uint4*>(from + group * Group) + n % (Group / 8)) : make_uint4(0u, 0u, 0u, 0u);
    }
    if (t < 8 * Group / 2) {
      const int head = t / (Group / 2), pair = t % (Group / 2), turned = pair - (Group - Turned) / 2;
      uint32_t q = __ldcg(reinterpret_cast<const uint32_t*>(a.q + (size_t(gtok) * Heads + head0 + head) * Dim + group * Group) + pair);
      if (group == Groups - 1 && turned >= 0) {
        const float* const cs = a.turn + gtok * 64 + turned;
        q = rounded(rotate(halves(q), __ldcg(cs), __ldcg(cs + 32)));
      }
      reinterpret_cast<uint32_t*>(m.query[head])[pair] = q;
    }
#pragma unroll
    for (int i = 0; i < Each; ++i) {
      const int n = t + i * Threads, row = n / (Group / 8), column = n % (Group / 8);
      if (row >= Keys) break;
      reinterpret_cast<uint4*>(m.key[row])[column] = v[i];
      if (!column) m.known[row] = known[i];
    }
  }
  __syncthreads();
  if (warp < Halves * KeyWarps) {
    constexpr int Steps = Group / Halves / 4;
    const int half_ = warp / KeyWarps, keys = warp % KeyWarps * 32, k = keys + ((lane >> 2) & 3) * 8 + r;
    const uint2* const q = reinterpret_cast<const uint2*>(m.query[r]) + half_ * Steps;
    const uint2* const key = reinterpret_cast<const uint2*>(m.key[k < Keys ? k : 0]) + half_ * Steps;
    float c[8] = {};
#pragma unroll 4
    for (int j = 0; j < Steps; ++j) {
      const uint2 x = q[j], y = k < Keys ? key[j] : make_uint2(0u, 0u);
      MMA(c, x.x, x.y, y.x, y.y);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) m.part[half_][(lane & 1) + (i & 2) + (lane >> 4) * 4][keys + ((lane >> 2) & 3) * 8 + (lane & 2) + (i >> 2) * 4 + (i & 1)] = c[i];
  }
  __syncthreads();
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int n = t + p * Threads, q = n / Slots, k = n % Slots;
    a.scores[((size_t(gtok) * Heads + head0 + q) * Groups + group) * Slots + k] = __fadd_rn(m.part[0][q][k], m.part[1][q][k]);
  }
}

__device__ __forceinline__ void answer_many(const AttendMany& a, Scores& m, int seat) {
  const int t = own_thread(), lane = t & 31, warp = t >> 5, r = (lane & 3) + (lane >> 4) * 4;
  const int gtok = seat / (2 * Groups), chat = gtok / Rows, local = gtok % Rows;
  const int head0 = seat / Groups % 2 * 8, group = seat % Groups;
  float e[2], top[2], sink[2];
  {
    const bool answers = __ldg(a.slots[chat] + local) >= 0;
    float s[2][Groups];
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int piece = warp + p * Warps, q = head0 + piece / KeyWarps, k = piece % KeyWarps * 32 + lane;
      sink[p] = __ldg(a.sink + q);
#pragma unroll
      for (int g = 0; g < Groups; ++g) s[p][g] = __ldcg(a.scores + ((size_t(gtok) * Heads + q) * Groups + g) * Slots + k);
    }
    if (t < Turned) m.turn[t] = __ldcg(a.turn + gtok * 64 + t);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int piece = warp + p * Warps, k = piece % KeyWarps * 32 + lane;
      const float sum = __fmul_rn(__fadd_rn(__fadd_rn(__fadd_rn(s[p][0], s[p][1]), s[p][2]), s[p][3]), 0.04419417382415922f);
      e[p] = answers && k < Keys && m.known[k] ? sum : -INFINITY;
      top[p] = warp_most(e[p]);
      if (!lane) m.share[piece / KeyWarps][piece % KeyWarps] = top[p];
    }
  }
  __syncthreads();
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    top[p] = sink[p];
#pragma unroll
    for (int g = 0; g < KeyWarps; ++g) top[p] = fmaxf(top[p], m.share[(warp + p * Warps) / KeyWarps][g]);
    e[p] = expf(__fsub_rn(e[p], top[p]));
  }
  __syncthreads();
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int piece = warp + p * Warps;
    const float s = warp_sum(e[p]);
    if (!lane) m.share[piece / KeyWarps][piece % KeyWarps] = s;
  }
  __syncthreads();
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int piece = warp + p * Warps, q = piece / KeyWarps, g = piece % KeyWarps;
    float sum = m.share[q][0];
#pragma unroll
    for (int i = 1; i < KeyWarps; ++i) sum = __fadd_rn(sum, m.share[q][i]);
    sum = __fadd_rn(sum, expf(__fsub_rn(sink[p], top[p])));
    m.prob[q][g * 32 + lane] = __float2half_rn(e[p] / sum);
  }
  __syncthreads();
  constexpr int SumWarps = Group / 32;
  const bool sums = warp < SumWarps;
  uint32_t w[4];
  if (sums) {
    const int col = warp * 32 + ((lane >> 2) & 3) * 8 + (lane >> 4) * 4;
    float c[8] = {};
#pragma unroll 2
    for (int k = 0; k < Keys; k += 4) {
      const uint2 p = *reinterpret_cast<const uint2*>(&m.prob[r][k]), y = *reinterpret_cast<const uint2*>(&m.key[k + (lane & 3)][col]);
      MMA_ROWS(c, p.x, p.y, y.x, y.y);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      w[i] = rounded(make_float2(c[2 * i], c[2 * i + 1]));
      const int pair = warp * 16 + (((lane >> 2) & 3) * 8 + (lane & 2) + (i >> 1) * 4) / 2, turned = pair - (Group - Turned) / 2;
      if (group == Groups - 1 && turned >= 0)
        w[i] = rounded(rotate(halves(w[i]), m.turn[turned], __fsub_rn(0.f, m.turn[turned + 32])));
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const float2 u = halves(w[h]), v = halves(w[h + 2]);
      float most = fmaxf(fmaxf(fabsf(u.x), fabsf(u.y)), fmaxf(fabsf(v.x), fabsf(v.y)));
#pragma unroll
      for (int i = 2; i <= 8; i <<= 1) most = fmaxf(most, __shfl_xor_sync(~0u, most, i));
      if (!(lane & 14)) m.peak[warp][(lane & 1) + h * 2 + (lane >> 4) * 4] = most;
    }
  }
  __syncthreads();
  if (sums)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int row = (lane & 1) + (i & 1) * 2 + (lane >> 4) * 4;
      const int lowest = trip_exponent(fmaxf(fmaxf(m.peak[0][row], m.peak[1][row]), fmaxf(m.peak[2][row], m.peak[3][row])));
      const int col = group * Group + warp * 32 + ((lane >> 2) & 3) * 8 + (lane & 2) + (i >> 1) * 4;
      const float2 v = halves(w[i]);
      reinterpret_cast<uint32_t*>(a.seen + (size_t(gtok) * Heads + head0 + row) * Dim)[col / 2] = rounded(make_float2(trip(v.x, lowest), trip(v.y, lowest)));
    }
}

__device__ __forceinline__ void foresee_many(const AttendMany& a) {
  constexpr int Line = 32, Lines = Dim * 2 / Line, Q = Low * 4 / Line, K = Dim * 4 / Line, Turn = 64 * 4 / Line;
  const int stride_t = (Blocks - phases[0].tiles) * Threads;
  const int total_keys = a.chats * Context * Lines;
  const int total_rope = a.chats * Rows * Turn;
  const int total = total_keys + Q + K + total_rope + Heads / 8;
  for (int idx = (own_block() - phases[0].tiles) * Threads + own_thread(); idx < total; idx += stride_t) {
    int n = idx;
    if (n < total_keys) {
      const int chat = n / (Context * Lines), rem = n % (Context * Lines);
      const int place = int(__ldg(a.positions[chat])) - Context + rem / Lines;
      const int page = place >= 0 && place < Longest ? __ldg(a.table[chat] + place / a.block) : -1;
      if (page >= 0) warm(a.cache[chat] + page * a.stride + size_t(place % a.block) * Dim + rem % Lines * (Line / 2));
    } else if ((n -= total_keys) < Q) {
      warm(a.q_norm + n * 8);
    } else if ((n -= Q) < K) {
      warm(a.k_norm + n * 8);
    } else if ((n -= K) < total_rope) {
      const int chat = n / (Rows * Turn), rem = n % (Rows * Turn);
      warm(a.rope[chat] + (rem / Turn) * 64 + rem % Turn * 8);
    } else if ((n -= total_rope) < Heads / 8) {
      warm(a.sink + n * 8);
    }
  }
}

template <int Bands>
__global__ void __launch_bounds__(Threads, 1) attend_many_kernel(const __grid_constant__ AttendMany a) {
  __shared__ __align__(16) RoomMany room;
  if (blockIdx.x == Blocks) return weigh(a.late);
#pragma unroll 1
  for (int p = 0; p < 4; ++p) {
    if (p == 0 && blockIdx.x >= phases[0].tiles) foresee_many(a);
    if (p == 1) {
      prepare_many(a, room);
      all_here_many(a);
    }
    if (p == 2) {
      const int total_seats = a.chats * Seekers;
      for (int pass = 0; pass * Blocks < total_seats; ++pass) {
        const int seat = pass * Blocks + own_block();
        if (seat < total_seats) score_many(a, room.scores, seat);
        all_here_many(a);
        if (seat < total_seats) answer_many(a, room.scores, seat);
        if ((pass + 1) * Blocks < total_seats) __syncthreads();
      }
      all_here_many(a);
    }
    multiply_many<Bands>(a, room.sums, p);
    if (p < 3) all_here_many(a);
  }
}
}  // namespace

static honeypot::Kernels ready(attend_kernel, attend_many_kernel<2>, attend_many_kernel<3>);

int32_t draft_spark_attend(const draft_spark_attend_t* d, void* queue) {
  const auto weight = [](const void* codes, const void* scale) {
    return Dense{static_cast<const uint4*>(codes), static_cast<const uint8_t*>(scale)};
  };
  Attend a{
      weight(d->qa, d->qa_scale), weight(d->kv, d->kv_scale), weight(d->qb, d->qb_scale),
      {weight(d->oa0, d->oa0_scale), weight(d->oa1, d->oa1_scale)}, weight(d->ob, d->ob_scale),
      static_cast<const half*>(d->input), static_cast<const float*>(d->qnorm), static_cast<const float*>(d->knorm),
      static_cast<const int64_t*>(d->positions), static_cast<const int64_t*>(d->slots), static_cast<const float*>(d->angles),
      static_cast<half*>(d->cache), static_cast<const int*>(d->table), static_cast<const float*>(d->sink),
      static_cast<half*>(d->low), static_cast<half*>(d->raw), static_cast<half*>(d->keys),
      static_cast<half*>(d->query), static_cast<half*>(d->seen), static_cast<half*>(d->mid),
      static_cast<half*>(d->output), static_cast<float*>(d->turn), static_cast<float*>(d->scores),
      static_cast<unsigned*>(d->arrived), int64_t{d->block} * Dim, d->block, {}};
  if (!honeypot::streams::late(*d, a.late)) return honeypot::refuse(__func__, "late coefficients want sums, half, pre and mix, all or none");
  return honeypot::launch_together(__func__, attend_kernel, Blocks + !!a.late.rows, Threads, a, queue);
}

int32_t draft_spark_attend_many(const draft_spark_attend_many_t* d, void* queue) {
  if (d->chats < 2 || d->chats > MaxChats) return honeypot::refuse(__func__, "chats must be 2..=4");
  const auto weight = [](const void* codes, const void* scale) {
    return Dense{static_cast<const uint4*>(codes), static_cast<const uint8_t*>(scale)};
  };
  AttendMany a{};
  a.wq_a = weight(d->qa, d->qa_scale);
  a.wkv = weight(d->kv, d->kv_scale);
  a.wq_b = weight(d->qb, d->qb_scale);
  a.wo_a[0] = weight(d->oa0, d->oa0_scale);
  a.wo_a[1] = weight(d->oa1, d->oa1_scale);
  a.wo_b = weight(d->ob, d->ob_scale);
  a.x = static_cast<const half*>(d->input);
  a.q_norm = static_cast<const float*>(d->qnorm);
  a.k_norm = static_cast<const float*>(d->knorm);
  a.positions[0] = static_cast<const int64_t*>(d->positions0);
  a.positions[1] = static_cast<const int64_t*>(d->positions1);
  a.positions[2] = static_cast<const int64_t*>(d->positions2);
  a.positions[3] = static_cast<const int64_t*>(d->positions3);
  a.slots[0] = static_cast<const int64_t*>(d->slots0);
  a.slots[1] = static_cast<const int64_t*>(d->slots1);
  a.slots[2] = static_cast<const int64_t*>(d->slots2);
  a.slots[3] = static_cast<const int64_t*>(d->slots3);
  a.rope[0] = static_cast<const float*>(d->angles0);
  a.rope[1] = static_cast<const float*>(d->angles1);
  a.rope[2] = static_cast<const float*>(d->angles2);
  a.rope[3] = static_cast<const float*>(d->angles3);
  a.cache[0] = static_cast<half*>(d->cache0);
  a.cache[1] = static_cast<half*>(d->cache1);
  a.cache[2] = static_cast<half*>(d->cache2);
  a.cache[3] = static_cast<half*>(d->cache3);
  a.table[0] = static_cast<const int*>(d->table0);
  a.table[1] = static_cast<const int*>(d->table1);
  a.table[2] = static_cast<const int*>(d->table2);
  a.table[3] = static_cast<const int*>(d->table3);
  for (int c = 0; c < d->chats; ++c) {
    if (!a.positions[c] || !a.slots[c] || !a.rope[c] || !a.cache[c] || !a.table[c])
      return honeypot::refuse(__func__, "every active chat wants positions, slots, angles, cache and table");
  }
  a.sink = static_cast<const float*>(d->sink);
  a.qa = static_cast<half*>(d->low);
  a.kv = static_cast<half*>(d->raw);
  a.keys = static_cast<half*>(d->keys);
  a.q = static_cast<half*>(d->query);
  a.seen = static_cast<half*>(d->seen);
  a.low = static_cast<half*>(d->mid);
  a.out = static_cast<half*>(d->output);
  a.turn = static_cast<float*>(d->turn);
  a.scores = static_cast<float*>(d->scores);
  a.arrived = static_cast<unsigned*>(d->arrived);
  a.stride = int64_t{d->block} * Dim;
  a.block = d->block;
  a.chats = d->chats;
  if (!honeypot::streams::late(*d, a.late)) return honeypot::refuse(__func__, "late coefficients want sums, half, pre and mix, all or none");
  const int grid = Blocks + !!a.late.rows;
  if (d->chats <= 3) return honeypot::launch_together(__func__, attend_many_kernel<2>, grid, Threads, a, queue);
  return honeypot::launch_together(__func__, attend_many_kernel<3>, grid, Threads, a, queue);
}
