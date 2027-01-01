// SPDX-License-Identifier: Apache-2.0
// PLI Labs. A prompt's gated DeltaNet on one or four cards, 32 rows at a time, on the tensor cores.
//
// A value head with the state S (key x value) takes a row (q, k, v; decay g, gate b) like this:
//   S <- g S,  d = b (v - S'k),  S <- S + k d',  y = S'q / sqrt(128).
// For 32 rows that find S, with P_t = g_1 ... g_t and G(s,t) = g_{s+1} ... g_t:
//   r_t = v_t - P_t S'k_t
//   d   = T r           T = (1 + A)^-1 diag(b),  A[t][s] = b_t G(s,t) (k_s.k_t) for s < t
//   y   = (P S'q + M r) / sqrt(128)   M = B T,      B[t][s] = G(s,t) (k_s.q_t) for s <= t
//   S  <- P_32 S + sum_s G(s,32) k_s d_s'
// `prepare` makes K, Q, T and M for all rows at once. `sweep` walks down the text with products of half matrices only,
// 16 values of a head in a block. `settle` norms and gates.
//
// Every k is at most of length 1 and b lies between 0 and 1, so a step makes no column of S longer than g times its
// old length plus |v|. This bound gives the halves their scale; nobody has to look for the largest number on the way.
#pragma once
#include "../common/tensor.cuh"

namespace tensor {
using honeypot::Seat;
using honeypot::Tile;
constexpr int kRows = 32;
constexpr float kTop = 16384.f;  // a quarter of what a half can hold

template <int Cards>
struct Dims {
  static_assert(Cards == 1 || Cards == 4);
  using Job = Delta<Cards>;
  static constexpr int kHeads = 32 / Cards;     // value heads on this card
  static constexpr int kSources = 16 / Cards;   // two value heads share one head of keys and queries
  static constexpr int kProjected = 12352 / Cards;
  static constexpr int kQkv = 8192 / Cards;
  static constexpr int kOut = 4096 / Cards;
  static constexpr int kK = 2048 / Cards;
  static constexpr int kV = 4096 / Cards;
  static constexpr int kZ = 8192 / Cards;
  static constexpr int kB = 12288 / Cards;
};

template <int Cards>
__device__ __forceinline__ int conv_source(const Delta<Cards>& a, int column) {
  if constexpr (Cards == 1) return column;
  else return honeypot::qwen::delta_column<Cards>(a.rank, column);
}

// Of one head and 32 rows.
struct Marks {
  float keep[kRows];  // P_t
  float rest[kRows];  // G(t,32)
  float largest[8];   // of |v|, sixteen values each
  float end;          // P_32
  float unused[7];
};
static_assert(sizeof(Marks) == 320);
static_assert((16 * 64 * 128 * 2 + 32 * 64 * 32 * 2 + 32 * 32 * 128 * 4 + 32 * sizeof(Marks)) == 231936 * 4);

template <int Cards>
struct Plan {
  using D = Dims<Cards>;
  int blocks;
  half *sides, *mixes;
  float* values;
  Marks* marks;
  __device__ __forceinline__ explicit Plan(const Delta<Cards>& a) : blocks((a.rows + kRows - 1) / kRows) {
    sides = h(a.scratch);                                                     // [source][block]: keys and queries, 64 x 128
    mixes = sides + blocks * D::kSources * 64 * 128;                          // [head][block]: T and M, 64 x 32
    values = reinterpret_cast<float*>(mixes + blocks * D::kHeads * 64 * 32);  // [head][block][8][row][16]: v, later y
    marks = reinterpret_cast<Marks*>(values + blocks * D::kHeads * kRows * 128);
  }
  __device__ __forceinline__ uint4* side(int source, int block) const {
    return reinterpret_cast<uint4*>(sides) + (source * blocks + block) * 1024;
  }
  __device__ __forceinline__ uint4* mix(int head, int block) const {
    return reinterpret_cast<uint4*>(mixes) + (head * blocks + block) * 256;
  }
  __device__ __forceinline__ float* value(int head, int block, int part) const {
    return values + ((head * blocks + block) * 8 + part) * kRows * 16;
  }
};

// 64 rows of `Width` halves lie as the products ask for them, eight halves a place: a warp's groups take a quarter of the
// columns each, and its 32 places lie side by side. The two lower groups begin with the even eight rows of a pair, the two
// upper ones with the odd, see sweep().
template <int Width>
__device__ __forceinline__ int place(int row, int column) {
  constexpr int quarter = Width / 4;
  const int group = column / quarter;
  return (((row / 8 ^ group / 2) * (quarter / 8) + column % quarter / 8) * 4 + group) * 8 + row % 8;
}

// One column of the projection behind its convolution, 32 rows. A row past the end of the text is nought.
// Everything is asked for before the first number is used, so that a thread waits for the memory once and not 32 times.
template <int Cards>
__device__ __forceinline__ void shape(const Delta<Cards>& a, int column, int first, float (&x)[kRows]) {
  using D = Dims<Cards>;
  const half* w = h(a.conv) + conv_source<Cards>(a, column) * 4;
  half taps[4], v[kRows + 3];
#pragma unroll
  for (int j = 0; j < 4; ++j) taps[j] = w[j];
#pragma unroll
  for (int r = 0; r < kRows + 3; ++r) {
    const int row = first + r - 3;
    v[r] = r < 3 ? raw<Cards>(a, row, column) : row < a.rows ? h(a.projected)[row * D::kProjected + column] : half{};
  }
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    const float c = fmaf(float(v[r + 3]), float(taps[3]), fmaf(float(v[r + 2]), float(taps[2]),
                    fmaf(float(v[r + 1]), float(taps[1]), float(v[r]) * float(taps[0]))));
    x[r] = first + r < a.rows ? silu(c) : 0.f;
  }
  if (first + kRows >= a.rows) {
#pragma unroll
    for (int j = 0; j < 3; ++j) h(a.history)[j * D::kQkv + column] = raw<Cards>(a, a.rows - 3 + j, column);
  }
}

// Each lane brings a number for each of 32 rows and leaves with the sum of row `lane`.
template <int Half>
__device__ __forceinline__ void fold(float (&x)[kRows], int l) {
  const bool upper = l & Half;
#pragma unroll
  for (int j = 0; j < Half; ++j) {
    const float low = x[j], high = x[j + Half];
    x[j] = (upper ? high : low) + __shfl_xor_sync(~0u, upper ? low : high, Half);
  }
  if constexpr (Half > 1) fold<Half / 2>(x, l);
}

struct Relations {
  half side[64][136];           // keys, then queries
  float tie[2][kRows][kRows];   // A of both value heads, by columns: [s][t]
  float read[2][kRows][kRows];  // B, by rows: [t][s]
  float solve[2][kRows][kRows];  // T, by rows
  float decay[2][kRows], gate[2][kRows];
  float norm[8][kRows];
};

template <int Cards>
__device__ __forceinline__ void relate(const Delta<Cards>& a, Relations& m, int source, int block) {
  using D = Dims<Cards>;
  const Plan<Cards> p(a);
  const int t = threadIdx.x, w = t / 32, l = t % 32, first = block * kRows;
  const bool query = w >= 4;
  float x[kRows], sum[kRows];
  shape<Cards>(a, (query ? 0 : D::kK) + source * 128 + t % 128, first, x);
#pragma unroll
  for (int r = 0; r < kRows; ++r) sum[r] = x[r] * x[r];
  fold<16>(sum, l);
  m.norm[w][l] = sum[0];
  __syncthreads();
  if (w == 0 || w == 4) {
    m.norm[w][l] = rsqrtf((m.norm[w][l] + m.norm[w + 1][l]) + (m.norm[w + 2][l] + m.norm[w + 3][l]) + 1e-6f);
  } else if (w < 3) {
    const int which = w - 1, head = 2 * source + which, row = first + l;
    float decay = 0.f, gate = 0.f;
    if (row < a.rows) {
      const half* b = h(a.projected) + row * D::kProjected + D::kB + head;
      const float dt = float(b[D::kHeads]) + float(h(a.bias)[head]);
      decay = -expf(float(h(a.decay)[head])) * (fmaxf(dt, 0.f) + log1pf(expf(-fabsf(dt))));
      // At e^-30 nothing of the state is left. A row that says more takes the last places from the sums of the rows behind it.
      if (decay < -30.f) decay = -30.f;
      gate = sigmoid(float(b[0]));
    }
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
      const float before = __shfl_up_sync(~0u, decay, d);
      if (l >= d) decay += before;
    }
    m.decay[which][l] = decay;
    m.gate[which][l] = gate;
    const float all = __shfl_sync(~0u, decay, 31);
    Marks& marks = p.marks[head * p.blocks + block];
    marks.keep[l] = expf(decay);
    marks.rest[l] = expf(all - decay);
    if (l == 0) marks.end = expf(all);
  }
  __syncthreads();
#pragma unroll
  for (int r = 0; r < kRows; ++r)
    m.side[(query ? kRows : 0) + r][t % 128] = __float2half_rn(x[r] * m.norm[query ? 4 : 0][r]);
  __syncthreads();
  uint4* out = p.side(source, block);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int n = t + 256 * j, group = n / 8 % 4;
    out[n] = *reinterpret_cast<const uint4*>(&m.side[(n / 128 ^ group / 2) * 8 + n % 8][group * 32 + n / 32 % 4 * 8]);
  }
  // Every key with every key, or with every query. A warp makes eight rows of one of the two matrices.
  const Seat seat(l);
  Tile y;
  y.clear();
  const half* left = m.side[(query ? kRows : 0) + 8 * (w % 4) + seat.line];
  const half* right = m.side[8 * seat.group + seat.line];
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const uint4 u = reinterpret_cast<const uint4*>(left)[j], v = reinterpret_cast<const uint4*>(right)[j];
    y.add_row_column(make_uint2(u.x, u.y), make_uint2(v.x, v.y));
    y.add_row_column(make_uint2(u.z, u.w), make_uint2(v.z, v.w));
  }
  const auto put = [&](int now, int then, float product) {
#pragma unroll
    for (int which = 0; which < 2; ++which) {
      const float fade = expf(m.decay[which][now] - m.decay[which][then]) * product;
      if (query) m.read[which][now][then] = then <= now ? fade : 0.f;
      else if (then < now) m.tie[which][then][now] = m.gate[which][now] * fade;
    }
  };
  const int now = 8 * (w % 4) + seat.row, then = seat.column;
  put(now, then, y.v0);
  put(now, then + 1, y.v1);
  put(now + 2, then, y.v2);
  put(now + 2, then + 1, y.v3);
  put(now, then + 4, y.v4);
  put(now, then + 5, y.v5);
  put(now + 2, then + 4, y.v6);
  put(now + 2, then + 5, y.v7);
  __syncthreads();
  // T by forward substitution, a column in a lane.
  const int which = w / 4;
  if (w % 4 == 0) {
#pragma unroll
    for (int r = 0; r < kRows; ++r) x[r] = r == l ? 1.f : 0.f;
#pragma unroll
    for (int r = 0; r < kRows - 1; ++r) {
#pragma unroll
      for (int g = (r + 1) / 4; g < kRows / 4; ++g) {
        const float4 c = reinterpret_cast<const float4*>(m.tie[which][r])[g];
        if (4 * g + 0 > r) x[4 * g + 0] = fmaf(-c.x, x[r], x[4 * g + 0]);
        if (4 * g + 1 > r) x[4 * g + 1] = fmaf(-c.y, x[r], x[4 * g + 1]);
        if (4 * g + 2 > r) x[4 * g + 2] = fmaf(-c.z, x[r], x[4 * g + 2]);
        x[4 * g + 3] = fmaf(-c.w, x[r], x[4 * g + 3]);
      }
    }
    const float gate = m.gate[which][l];
#pragma unroll
    for (int r = 0; r < kRows; ++r) m.solve[which][r][l] = x[r] * gate;
  }
  __syncthreads();
#pragma unroll
  for (int r = 0; r < kRows; ++r) x[r] = m.solve[which][r][l];
  half* mix = h(static_cast<void*>(p.mix(2 * source + which, block)));
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int row = 8 * (w % 4) + j;
    float z = 0.f;
#pragma unroll
    for (int g = 0; g < kRows / 4; ++g) {
      if (4 * g > row) break;
      const float4 c = reinterpret_cast<const float4*>(m.read[which][row])[g];
      z = fmaf(c.x, x[4 * g], fmaf(c.y, x[4 * g + 1], fmaf(c.z, x[4 * g + 2], fmaf(c.w, x[4 * g + 3], z))));
    }
    mix[place<32>(row, l) * 8 + l % 8] = __float2half_rn(m.solve[which][row][l]);
    mix[place<32>(kRows + row, l) * 8 + l % 8] = __float2half_rn(z);
  }
}

// The values of two heads.
template <int Cards>
__device__ __forceinline__ void spread(const Delta<Cards>& a, int pair, int block) {
  using D = Dims<Cards>;
  const Plan<Cards> p(a);
  const int t = threadIdx.x, head = 2 * pair + t / 128, column = t % 128, l = t % 32;
  float x[kRows], most = 0.f;
  shape<Cards>(a, D::kV + head * 128 + column, block * kRows, x);
  float* to = p.value(head, block, column / 16) + column % 16;
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    to[16 * r] = x[r];
    most = fmaxf(most, fabsf(x[r]));
  }
#pragma unroll
  for (int d = 8; d; d /= 2) most = fmaxf(most, __shfl_xor_sync(~0u, most, d));
  if (l % 16 == 0) p.marks[head * p.blocks + block].largest[column / 16] = most;
}

template <int Cards>
__global__ void prepare(Delta<Cards> a) {
  __shared__ __align__(16) char room[sizeof(Relations)];
  if (blockIdx.x < Dims<Cards>::kSources) relate<Cards>(a, *reinterpret_cast<Relations*>(room), blockIdx.x, blockIdx.y);
  else spread<Cards>(a, blockIdx.x - Dims<Cards>::kSources, blockIdx.y);
}

struct Board {
  half state[16][136];   // [value][key]
  half rest[kRows][16];  // r, [row][value]
  half step[kRows][16];  // d, faded to the end of the 32 rows
};

__device__ __forceinline__ void put(half* to, float x, float y) {
  *reinterpret_cast<half2*>(to) = __floats2half2_rn(x, y);
}

__device__ __forceinline__ void exchange(Tile& mine, const Tile& theirs, int with) {
  mine.v0 += __shfl_xor_sync(~0u, theirs.v0, with);
  mine.v1 += __shfl_xor_sync(~0u, theirs.v1, with);
  mine.v2 += __shfl_xor_sync(~0u, theirs.v2, with);
  mine.v3 += __shfl_xor_sync(~0u, theirs.v3, with);
  mine.v4 += __shfl_xor_sync(~0u, theirs.v4, with);
  mine.v5 += __shfl_xor_sync(~0u, theirs.v5, with);
  mine.v6 += __shfl_xor_sync(~0u, theirs.v6, with);
  mine.v7 += __shfl_xor_sync(~0u, theirs.v7, with);
}

// A warp makes 16 rows by 16 columns, four tiles, and each of its groups has a quarter of every sum. x[i][j] is the tile
// i rows and j columns away from the one that this group keeps, so all groups can hand over at once.
__device__ __forceinline__ void gather(Tile (&x)[2][2]) {
  exchange(x[0][0], x[1][0], 8);
  exchange(x[0][1], x[1][1], 8);
  exchange(x[0][0], x[0][1], 4);
}

// One head and 16 of its values: 128 threads. A product's sum is ready some 36 clocks after it began and the next one may
// begin after eight, so a warp always has four sums under way.
template <int Cards>
__global__ __launch_bounds__(128, 1) void sweep(Delta<Cards> a) {
  using D = Dims<Cards>;
  __shared__ __align__(16) char room[sizeof(Board)];
  __shared__ float highest[4];
  Board& m = *reinterpret_cast<Board*>(room);
  const Plan<Cards> p(a);
  const int head = blockIdx.x / 8, part = blockIdx.x % 8;
  const int w = threadIdx.x / 32, l = threadIdx.x % 32;
  // A later value must never change how an earlier row rounds. The
  // projection holds finite halves and SiLU cannot increase magnitude,
  // so |v| <= 65504 times the sum of the four absolute taps. Bound all
  // sixteen columns once, using only weights. With the incoming state's
  // length added below, kTop / span still fits v - P S'k in a half.
  const int channel = D::kV + head * 128 + part * 16 + l % 16;
  const half* taps = h(a.conv) + conv_source<Cards>(a, channel) * 4;
  const float gain_bound = fabsf(float(taps[0])) + fabsf(float(taps[1])) + fabsf(float(taps[2])) + fabsf(float(taps[3]));
  const float value_span = kTop * honeypot::warp_max(gain_bound);
  const Seat seat(l);
  const int g = seat.group, down = g / 2, across = g % 2, upper = l / 16;
  // My piece of the state: twice eight values and, a group, eight keys.
  const int key = 32 * w + seat.column, home = (head * 128 + key) * 128 + part * 16 + seat.row;
  Tile s[2];
  float most = 0.f;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const float* x = f(a.before) + home + 8 * i;
    s[i] = {x[0], x[128], x[2], x[130], x[512], x[640], x[514], x[642]};
    const float y = fmaxf(fmaxf(fabsf(s[i].v0), fabsf(s[i].v1)), fmaxf(fabsf(s[i].v2), fabsf(s[i].v3)));
    const float z = fmaxf(fmaxf(fabsf(s[i].v4), fabsf(s[i].v5)), fmaxf(fabsf(s[i].v6), fabsf(s[i].v7)));
    most = fmaxf(most, fmaxf(y, z));
  }
  most = honeypot::warp_max(most);
  if (l == 0) highest[w] = most;
  __syncthreads();
  float length = honeypot::warp_max(highest[l % 4]) * 11.3138f;  // sqrt(128): no column is longer than that times its largest number
  // What a thread brings along: two lines of keys or queries and of T or M, a piece of the keys for the new state, and the
  // numbers of the two rows that it finishes: row and row + 2 of its tile, the columns column, +1, +4 and +5.
  uint4 side[2][4], mix[2];
  uint2 lift[8];
  float4 upperv{}, lowerv{};
  float keep[2], rest[2]{}, end;
  const int row = 16 * w + 8 * down + seat.row, column = 8 * across + (l & 2);
  const auto sides = [&](int block) {
    const uint4* x = p.side(head / 2, block) + w * 256 + g * 8 + seat.line;
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int j = 0; j < 4; ++j) side[i][j] = x[(4 * i + j) * 32];
  };
  const auto mixes = [&](int block) {
    const uint4* x = p.mix(head, block) + w * 64 + g * 8 + seat.line;
    mix[0] = x[0];
    mix[1] = x[32];
  };
  const auto keys = [&](int block) {
    const uint2* x = reinterpret_cast<const uint2*>(p.side(head / 2, block)) + upper;
#pragma unroll
    for (int i = 0; i < 8; ++i) lift[i] = x[2 * (((((i / 2) ^ (w / 2)) * 4 + g) * 4 + w) * 8 + i % 2 * 4 + l % 4)];
  };
  const auto numbers = [&](int block) {
    const Marks& marks = p.marks[head * p.blocks + block];
    keep[0] = marks.keep[row % kRows];
    keep[1] = marks.keep[row % kRows + 2];
    most = marks.largest[part];
    end = marks.end;
    if (w < 2) {
      rest[0] = marks.rest[row];
      rest[1] = marks.rest[row + 2];
      const float* v = p.value(head, block, part) + row * 16 + column;
      const float2 x = *reinterpret_cast<const float2*>(v), y = *reinterpret_cast<const float2*>(v + 4);
      const float2 z = *reinterpret_cast<const float2*>(v + 32), u = *reinterpret_cast<const float2*>(v + 36);
      upperv = make_float4(x.x, x.y, y.x, y.y);
      lowerv = make_float4(z.x, z.y, u.x, u.y);
    }
  };
  sides(0);
  mixes(0);
  keys(0);
  numbers(0);
  for (int block = 0; block < p.blocks; ++block) {
    const bool more = block + 1 < p.blocks;
    {
      const float up = __fdividef(kTop, length + 1e-30f);
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        half* line = m.state[8 * i + seat.row] + key;
        put(line, s[i].v0 * up, s[i].v1 * up);
        put(line + 4, s[i].v4 * up, s[i].v5 * up);
        put(line + 2 * 136, s[i].v2 * up, s[i].v3 * up);
        put(line + 2 * 136 + 4, s[i].v6 * up, s[i].v7 * up);
      }
    }
    __syncthreads();
    Tile x[2][2];
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i / 2][i % 2].clear();
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      uint4 z[2];
#pragma unroll
      for (int j = 0; j < 2; ++j)
        z[j] = *reinterpret_cast<const uint4*>(&m.state[8 * (across ^ j) + seat.line][32 * g + 8 * k]);
#pragma unroll
      for (int i = 0; i < 4; ++i)
        x[i / 2][i % 2].add_row_column(make_uint2(side[i / 2][k].x, side[i / 2][k].y), make_uint2(z[i % 2].x, z[i % 2].y));
#pragma unroll
      for (int i = 0; i < 4; ++i)
        x[i / 2][i % 2].add_row_column(make_uint2(side[i / 2][k].z, side[i / 2][k].w), make_uint2(z[i % 2].z, z[i % 2].w));
    }
    if (more) sides(block + 1);
    gather(x);
    Tile& old = x[0][0];
    {
      const float unit = (length + 1e-30f) * (1.f / kTop);
      old.scale(keep[0] * unit, keep[1] * unit);
    }
    const float span = value_span + length + 1e-30f;
    if (w < 2) {
      const float up = __fdividef(kTop, span);
      half* line = m.rest[row] + column;
      put(line, (upperv.x - old.v0) * up, (upperv.y - old.v1) * up);
      put(line + 4, (upperv.z - old.v4) * up, (upperv.w - old.v5) * up);
      put(line + 32, (lowerv.x - old.v2) * up, (lowerv.y - old.v3) * up);
      put(line + 36, (lowerv.z - old.v6) * up, (lowerv.w - old.v7) * up);
    }
    __syncthreads();
    Tile y[2][2];
#pragma unroll
    for (int i = 0; i < 4; ++i) y[i / 2][i % 2].clear();
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      uint2 z[2];
#pragma unroll
      for (int j = 0; j < 2; ++j)
        z[j] = *reinterpret_cast<const uint2*>(&m.rest[8 * g + 4 * k + l % 4][8 * (across ^ j) + 4 * upper]);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint4 t = mix[i / 2];
        y[i / 2][i % 2].add_row_row(k ? make_uint2(t.z, t.w) : make_uint2(t.x, t.y), z[i % 2]);
      }
    }
    if (more) mixes(block + 1);
    gather(y);
    Tile& fresh = y[0][0];
    // Only the state for the next block may use this whole block's maximum.
    const float far = length + 32.f * most + 1e-30f, unit = span * (1.f / kTop);
    if (w < 2) {
      const float up = unit * __fdividef(kTop, far);
      fresh.scale(rest[0] * up, rest[1] * up);
      half* line = m.step[row] + column;
      put(line, fresh.v0, fresh.v1);
      put(line + 4, fresh.v4, fresh.v5);
      put(line + 32, fresh.v2, fresh.v3);
      put(line + 36, fresh.v6, fresh.v7);
    } else {
      const float root = rsqrtf(128.f);
      float* line = p.value(head, block, part) + (row - kRows) * 16 + column;
      const auto out = [&](float* to, float u, float v, float n, float o) {
        *reinterpret_cast<float2*>(to) = make_float2(fmaf(unit, u, n) * root, fmaf(unit, v, o) * root);
      };
      out(line, fresh.v0, fresh.v1, old.v0, old.v1);
      out(line + 4, fresh.v4, fresh.v5, old.v4, old.v5);
      out(line + 32, fresh.v2, fresh.v3, old.v2, old.v3);
      out(line + 36, fresh.v6, fresh.v7, old.v6, old.v7);
    }
    const float stay = end, gain = most;
    if (more) numbers(block + 1);
    __syncthreads();
    Tile d[2][2];
#pragma unroll
    for (int i = 0; i < 4; ++i) d[i / 2][i % 2].clear();
#pragma unroll
    for (int k = 0; k < 8; ++k)
#pragma unroll
      for (int i = 0; i < 2; ++i)
        d[k % 2][i].add_column_row(*reinterpret_cast<const uint2*>(&m.step[4 * k + l % 4][8 * i + 4 * upper]), lift[k]);
    if (more) keys(block + 1);
    const float grow = far * (1.f / kTop);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      Tile& e = d[0][i];
      e.add(d[1][i]);
      s[i].v0 = fmaf(stay, s[i].v0, grow * e.v0);
      s[i].v1 = fmaf(stay, s[i].v1, grow * e.v1);
      s[i].v2 = fmaf(stay, s[i].v2, grow * e.v2);
      s[i].v3 = fmaf(stay, s[i].v3, grow * e.v3);
      s[i].v4 = fmaf(stay, s[i].v4, grow * e.v4);
      s[i].v5 = fmaf(stay, s[i].v5, grow * e.v5);
      s[i].v6 = fmaf(stay, s[i].v6, grow * e.v6);
      s[i].v7 = fmaf(stay, s[i].v7, grow * e.v7);
    }
    length = stay * length + 32.f * gain;
  }
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    float* to = f(a.matrices) + home + 8 * i;
    to[0] = s[i].v0;
    to[128] = s[i].v1;
    to[2] = s[i].v2;
    to[130] = s[i].v3;
    to[512] = s[i].v4;
    to[640] = s[i].v5;
    to[514] = s[i].v6;
    to[642] = s[i].v7;
  }
}

template <int Cards>
struct Settled {
  Delta<Cards> job;
  honeypot::Inner to;
};

// A warp for a row of a head.
template <int Cards>
__global__ void settle(Settled<Cards> s) {
  using D = Dims<Cards>;
  __shared__ uint2 room[256];  // the row leaves in whole lines of the memory, which may be another card's
  const Delta<Cards>& a = s.job;
  const Plan<Cards> p(a);
  const int part = Cards == 1 ? int(blockIdx.y) : 0;
  const int local = threadIdx.x / 32, head = part * 8 + local, l = lane(), row = blockIdx.x;
  const float* y = p.value(head, row / kRows, l / 16) + row % kRows * 16 + l % 16;
  float x[4], sum = 0.f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    x[j] = y[j * 2 * kRows * 16];
    sum += x[j] * x[j];
  }
  const float size = rsqrtf(honeypot::warp_sum(sum) / 128 + 1e-6f);
  const half* z = h(a.projected) + row * D::kProjected + D::kZ + head * 128 + l;
#pragma unroll
  for (int j = 0; j < 4; ++j)
    reinterpret_cast<half*>(room)[local * 128 + 32 * j + l] = __float2half_rn(x[j] * size * float(h(a.norm)[32 * j + l]) * sigmoid(float(z[32 * j])));
  __syncthreads();
  if constexpr (Cards == 1) {
    reinterpret_cast<uint2*>(h(a.output) + size_t(row) * D::kOut + part * 1024)[threadIdx.x] = room[threadIdx.x];
  } else {
    reinterpret_cast<uint2*>(s.to.row(row))[threadIdx.x] = room[threadIdx.x];
  }
}

template <int Cards>
inline int run(const Delta<Cards>& d, const honeypot::Inner& to, void* queue, const char* name) {
  using D = Dims<Cards>;
  const int blocks = (d.rows + kRows - 1) / kRows;
  if (int e = launch(name, prepare<Cards>, dim3(2 * D::kSources, blocks), 256, d, queue)) return e;
  if (int e = launch(name, sweep<Cards>, 8 * D::kHeads, 128, d, queue)) return e;
  return launch(name, settle<Cards>, dim3(d.rows, D::kHeads / 8), 256, Settled<Cards>{d, to}, queue);
}
}  // namespace tensor
