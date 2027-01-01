// SPDX-License-Identifier: Apache-2.0
// Four heads per row (four cards, bands of eight) or all sixteen (one card, bands of four).
// After selection the normalized queries are the only part of each sums row still in use.
// Rows in one band share the union of their top-512 groups, so a neighbour in the same
// band can change the tile boundaries of online softmax and move a row's last bits
// (choices, earlier bands and short prompts <= 2048 tokens are exact).
#pragma once

// Defined in qwen_screen.cuh after the peer layout.
namespace screen {
__device__ unsigned before(unsigned n);
__device__ __forceinline__ void mma(float* v, unsigned a, unsigned b, unsigned c, unsigned d);
}

namespace band {
constexpr int Rows = 8, Warps = Rows / 2;
template <int Cards>
constexpr int BandRows = Cards == 1 ? 4 : Rows;
constexpr int Collectors = Rows * 64;
constexpr int Entries = 640, Partial = 2400, Words = 1024 + 8;
constexpr int OneList = 4112, OneWords = 4096 + 32;

struct Reading {
  A layer;
  Inner to;  // where the 1,024 numbers of a row go on four cards
};

// Two words per group. Four bits per row say which positions it sees.
// Even a band ending after just one row has room for all its groups.
template <int Cards>
struct List {
  unsigned* base;
  __device__ List(A a, int start)
      : base(Cards == 1
                 ? static_cast<unsigned*>(a.sums) + size_t(a.rows) * stride + size_t(start / BandRows<1>) * OneList
                 : static_cast<unsigned*>(a.sums) + start * stride + 1024) {}
  __device__ unsigned& size() const { return base[0]; }
  __device__ unsigned* entry(int i) const {
    if constexpr (Cards == 1) return base + 1 + i * 2;
    return base + (i / Entries) * stride + 1 + (i % Entries) * 2;
  }
};
static_assert(Entries >= 512 + 1 && 1024 + 1 + 2 * Entries <= Partial);
static_assert(OneList >= 1 + 2 * BandRows<1> * 513);

template <int Cards>
__global__ void collect(A a) {
  constexpr int Span = 8192, Run = Span / Collectors;
  constexpr int PerRow = Collectors / BandRows<Cards>;
  __shared__ unsigned seen[Span], total;
  const int t = threadIdx.x, start = blockIdx.x * BandRows<Cards>;
  const int row = t / PerRow, r = start + row;
  const int first = *ints(a.first);
  const int end = r < a.rows && ints(a.places)[r] != -2 ? first + r + 1 : 0;
  const int last = (first + min(start + BandRows<Cards>, a.rows) + 3) / 4;
  const List<Cards> list(a, start);
  // Consecutive runs of sixteen start in different banks.
  const auto slot = [](int i) { return i ^ ((i / Run) & (Run - 1)); };
  int count = 0;
  for (int base = 0; base < last; base += Span) {
#pragma unroll
    for (int j = 0; j < Run; ++j) seen[t + j * Collectors] = 0;
    __syncthreads();
    const int groups = end / 4;
    for (int i = t % PerRow; i < min(groups, 512) + int(end % 4 != 0); i += PerRow) {
      const bool tail = i == min(groups, 512);
      const int g = tail ? groups : groups <= 512 ? i : ints(a.chosen)[512 * r + i];
      const unsigned bits = tail ? (1u << (end % 4)) - 1 : 15;
      if (unsigned(g - base) < Span) atomicOr(seen + slot(g - base), bits << (4 * row));
    }
    __syncthreads();
    unsigned live = 0;
#pragma unroll
    for (int j = 0; j < Run; ++j)
      if (seen[slot(t * Run + j)]) live |= 1u << j;
    int pos = count + screen::before(__popc(live));
    if (t == Collectors - 1) total = pos + __popc(live);
    for (; live; live &= live - 1) {
      const int local = t * Run + __ffs(live) - 1;
      const int g = base + local;
      unsigned* entry = list.entry(pos++);
      entry[0] = ints(a.table)[g / 4] * 16 + (g % 4) * 4;
      entry[1] = seen[slot(local)];
    }
    __syncthreads();
    count = total;
  }
  if (!t) list.size() = count;
}

// Four warps of a block multiply: each owns two text rows, and its four independent tensor products each take a quarter of the head. Two more do nothing but bring
// keys and values, with two steps under way, so that the others never wait for the card's memory. A step is four groups, sixteen positions; the next one is laid beside
// it while it is multiplied. MEASURED on recorded layers of 4,096 rows behind 53,248 and 86,016, V100 at 185 W: 2,552 and 3,662 us where every warp brought its own,
// 2,221 and 3,315 so; 1,024 rows with two blocks a band 647 and 583.
constexpr int Groups = 4, Porters = 2, Each = Groups / Porters, Ahead = 2;
template <int Cards>
constexpr int ReadWarps = Warps;
template <int Cards>
constexpr int ReadThreads = (ReadWarps<Cards> + Porters) * 32;

struct Step {
  uint4 key[4 * Groups][32], value[4 * Groups][32];
  unsigned mask[Groups];
};
struct Window {
  Step step[2];
  int first;  // of the band's rows. It lies here because no thread has a register left for it
};

// Two groups on their way. Never read an unfilled slot of the final
// group, even with a zero weight (the unused value can be a NaN).
struct Fetch {
  uint4 k[Each][4], v[Each][4];
  unsigned mask[Each];

  template <int Cards>
  __device__ __forceinline__ void get(const A& a, List<Cards> list, int first, int count, int kv) {
    constexpr int KvStride = Cards == 1 ? 64 : 32;
#pragma unroll
    for (int e = 0; e < Each; ++e) {
      const int g = first + e;
      const unsigned* entry = list.entry(min(g, count - 1));
      const int start = entry[0];
      mask[e] = g < count ? entry[1] : 0;
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int slot = start + ((mask[e] & (0x11111111u << p)) ? p : 0);
        const int offset = slot * KvStride + kv * 32 + lane();
        k[e][p] = static_cast<const uint4*>(a.keys)[offset];
        v[e][p] = static_cast<const uint4*>(a.values)[offset];
      }
    }
  }

  __device__ __forceinline__ void put(Step& s, int own) const {
#pragma unroll
    for (int e = 0; e < Each; ++e) {
      const int g = own * Each + e;
      if (!lane()) s.mask[g] = mask[e];
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        // Eight adjacent lanes read four positions of two products.
        const int col = lane() ^ (p * 2);
        s.key[4 * g + p][col] = k[e][p];
        s.value[4 * g + p][col] = v[e][p];
      }
    }
  }
};

// Of a shorter grid's two blocks a band one takes the even steps of the list and one the odd ones.
template<int Parts>
struct Steps {
  int part, count;  // of the groups
  __device__ __forceinline__ int size() const { return ((count + Groups - 1) / Groups - part + Parts - 1) / Parts; }
  __device__ __forceinline__ int first(int step) const { return (step * Parts + part) * Groups; }
};

template <int Cards, int Parts>
__device__ __forceinline__ void carry(const A& a, List<Cards> list, Window& s, int own, int kv, Steps<Parts> steps) {
  const int size = steps.size();
  Fetch next[Ahead];
  const auto get = [&](int j, int step) { if (step < size) next[j].get<Cards>(a, list, steps.first(step) + own * Each, steps.count, kv); };
#pragma unroll
  for (int j = 0; j < Ahead; ++j) get(j, j);
  if (size) next[0].put(s.step[0], own);
  get(0, Ahead);
  __syncthreads();
  // One turn a step, each with registers of its own: they are never copied.
#pragma unroll 1
  for (int step = 1;;) {
#pragma unroll
    for (int j = 1; j <= Ahead; ++j, ++step) {
      if (step > size) return;
      if (step < size) next[j % Ahead].put(s.step[j % 2], own);
      get(j % Ahead, step + Ahead);
      __syncthreads();
    }
  }
}
static_assert(Ahead % 2 == 0);

__device__ __forceinline__ uint2 lo(uint4 v) { return make_uint2(v.x, v.y); }
__device__ __forceinline__ uint2 hi(uint4 v) { return make_uint2(v.z, v.w); }

// Fold the four partial scores and leave each product its eight positions.
template<int Step>
__device__ __forceinline__ float fold(float x, float y) {
  const bool upper = lane() & Step;
  return (upper ? y : x) + __shfl_xor_sync(~0u, upper ? x : y, Step);
}

__device__ __forceinline__ float e_to(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x * 1.44269504f));
  return y;
}

// The query as halves: what that leaves out is no more than what the keys, halves too, have left out before.
struct Query {
  uint4 q[8];
  __device__ __forceinline__ void load(const A& a, int r, int head_base, Seat seat, bool live) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      q[i] = uint4{};
      if (!live) continue;
      const float4* p = reinterpret_cast<const float4*>(f(a.sums) + r * stride + (head_base + (seat.line & 3)) * 256 + seat.group * 8 + i * 32);
      const float4 u = p[0], v = p[1];
      const auto two = [](float x, float y) { return as_bits(__floats2half2_rn(x, y)); };
      q[i] = make_uint4(two(u.x, u.y), two(u.z, u.w), two(v.x, v.y), two(v.z, v.w));
    }
  }

  // Each lane ends with two positions of two heads.
  __device__ __forceinline__ void scores(const Step& s, int own, Seat seat, float (&score)[4]) const {
    float dots[2][8]{};
    const int col = seat.group ^ ((lane() & 3) * 2);
    const uint4* const at[2] = {s.key[seat.line] + col, s.key[seat.line] + (col ^ 4)};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint4 k0 = at[i & 1][i / 2 * 8], k1 = at[i & 1][8 * 32 + i / 2 * 8];
      screen::mma(dots[0], q[i].x, q[i].y, k0.x, k0.y);
      screen::mma(dots[1], q[i].x, q[i].y, k1.x, k1.y);
      screen::mma(dots[0], q[i].z, q[i].w, k0.z, k0.w);
      screen::mma(dots[1], q[i].z, q[i].w, k1.z, k1.w);
    }
    const unsigned mask = s.mask[seat.group] >> (own * 4 + (lane() & 2));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float dot = fold<4>(fold<8>(dots[0][i], dots[1][i]), fold<8>(dots[0][i + 4], dots[1][i + 4]));
      score[i] = mask & (1u << (i & 1)) ? dot * (1.f / 16) : -CUDART_INF_F;
    }
  }
};

// Two independent, unnormalized softmax results fit after the list.
// A shorter grid gets twice as many blocks without rereading a key.
static_assert(Partial + 2 * Words <= stride);
template <int Cards>
__device__ __forceinline__ float* partial(const A& a, int r, int part) {
  if constexpr (Cards == 1) {
    const size_t lists_end = size_t(a.rows) * stride + size_t((a.rows + BandRows<1> - 1) / BandRows<1>) * OneList;
    return f(a.sums) + lists_end + (size_t(r) * 2 + part) * OneWords;
  }
  return f(a.sums) + r * stride + Partial + part * Words;
}

// A lane owns two heads in one row of the text. The same heads are
// distributed over eight lanes, by position for QK and by column for PV.
struct Result {
  Tile values[8]{};
  float high[2] = {-1.e30f, -1.e30f}, sum[2]{};

  __device__ __forceinline__ void update(const Step& s, Seat seat, const float (&score)[4]) {
    float top[2], p[4];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      top[h] = fmaxf(score[2 * h], score[2 * h + 1]);
#pragma unroll
      for (int d = 2; d <= 8; d *= 2) top[h] = fmaxf(top[h], __shfl_xor_sync(~0u, top[h], d));
      top[h] = fmaxf(top[h], high[h]);
    }
    // The sums are scaled only when one of the warp's rows has found a larger score.
    if (__any_sync(~0u, top[0] > high[0] || top[1] > high[1])) {
      const float x = e_to(high[0] - top[0]), y = e_to(high[1] - top[1]);
#pragma unroll
      for (int j = 0; j < 8; ++j) values[j].scale(x, y);
      sum[0] *= x, sum[1] *= y;
      high[0] = top[0], high[1] = top[1];
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) p[i] = e_to(score[i] - high[i / 2]);
    sum[0] += p[0] + p[1];
    sum[1] += p[2] + p[3];

    // Swap half of each lane's scores for the other half of its own
    // head, then broadcast the four weights to all the column tiles.
    const bool upper = lane() & 2;
    const unsigned x = as_bits(__floats2half2_rn(p[0], p[1])), y = as_bits(__floats2half2_rn(p[2], p[3]));
    const unsigned z = __shfl_xor_sync(~0u, upper ? x : y, 2);
    const uint2 pair = upper ? make_uint2(z, y) : make_uint2(x, z);
    const uint4* const at = s.value[lane() & 3] + ((seat.group + (lane() >> 4) * 4) ^ ((lane() & 3) * 2));
#pragma unroll
    for (int g = 0; g < Groups; ++g) {
      const int from = (lane() & 19) + g * 4;
      const uint2 weights = make_uint2(__shfl_sync(~0u, pair.x, from), __shfl_sync(~0u, pair.y, from));
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint4 v = at[g * 4 * 32 + i * 8];
        values[i * 2].add_row_row(weights, lo(v));
        values[i * 2 + 1].add_row_row(weights, hi(v));
      }
    }
  }

  // A whole row leaves in lines of the memory, which may be another card's: so it is laid together where the last window was.
  template <int Cards, int Parts>
  __device__ __forceinline__ void store(const Reading& d, Window& s, Seat seat, int kv, int hg, int part) {
    constexpr int Lanes = Warps * 32;
    static_assert(offsetof(Step, mask) == size_t(Rows) * 1024 * sizeof(half) && Lanes * sizeof(uint4) == 1024 * sizeof(half));
    const A& a = d.layer;
    half* const room = reinterpret_cast<half*>(&s.step[hg]);
    const int local_t = Cards == 1 ? (threadIdx.x & 63) : (threadIdx.x & 127);
    const int own = local_t / 16, first = s.first, r = first + own;
    const int head_base = Cards == 1 ? kv * 8 + hg * 4 : 0;
    const bool live = r < a.rows && ints(a.places)[r] != -2;
    float inv[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float mass = sum[h];
#pragma unroll
      for (int d = 2; d <= 8; d *= 2) mass += __shfl_xor_sync(~0u, mass, d);
      if constexpr (Parts == 1) {
        inv[h] = live ? 1.f / mass : 0.f;
      } else if (r < a.rows && !(lane() & 14)) {
        const int j = head_base + (lane() & 1) + 2 * h;
        float* stats = partial<Cards>(a, r, part) + (Cards == 1 ? 4096 : 1024) + 2 * j;
        stats[0] = high[h];
        stats[1] = mass;
      }
    }
    const auto save = [&](int head, int col, float x, float y) {
      const int j = (lane() & 1) + head * 2;
      if constexpr (Parts == 2) {
        float* p = partial<Cards>(a, r, part) + (head_base + j) * 256 + col;
        *reinterpret_cast<float2*>(p) = make_float2(x, y);
      } else {
        half2 result = __float2half2_rn(0.f);
        if (live) {
          const half* gate = h(a.projected) + r * Layout<Cards>::columns + (head_base + j) * 512 + 256 + col;
          result = __halves2half2(gated_value(x, inv[head], float(gate[0])),
                                  gated_value(y, inv[head], float(gate[1])));
        }
        *reinterpret_cast<half2*>(room + own * 1024 + j * 256 + col) = result;
      }
    };
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (r >= a.rows) break;
      const int c = (i / 2) * 64 + seat.column + (i & 1) * 4;
      const Tile& v = values[i];
      save(0, c, v.v0, v.v1);
      save(1, c, v.v2, v.v3);
      save(0, c + 32, v.v4, v.v5);
      save(1, c + 32, v.v6, v.v7);
    }
    if constexpr (Parts == 1) {
      __syncthreads();
#pragma unroll
      for (int i = 0; i < BandRows<Cards>; ++i) {
        if (first + i < a.rows) {
          if constexpr (Cards == 1) {
            uint4* dst = reinterpret_cast<uint4*>(h(a.output) + size_t(first + i) * 4096 + head_base * 256);
            const uint4* src = reinterpret_cast<const uint4*>(room) + i * Lanes;
            dst[local_t] = src[local_t];
            dst[local_t + 64] = src[local_t + 64];
          } else {
            reinterpret_cast<uint4*>(d.to.row(first + i))[local_t] =
                reinterpret_cast<const uint4*>(room)[i * Lanes + local_t];
          }
        }
      }
    }
  }
};

template <int Cards, int Parts>
__global__ __launch_bounds__(ReadThreads<Cards>, 2) void read(Reading d) {
  static_assert(Parts == 1 || Parts == 2);
  static_assert(Cards == 1 || Cards == 4);
  __shared__ Window s;
  const A& a = d.layer;
  // Before selection starts the earliest rows have the shortest lists.
  // Start the longer bands first on full grids.
  const int band = Parts == 1 && *ints(a.first) < 2048 ? gridDim.x - 1 - blockIdx.x : blockIdx.x;
  const int kv = Cards == 1 ? int(blockIdx.y) : 0;
  const int part = Parts == 1 ? 0 : (Cards == 1 ? int(blockIdx.z) : int(blockIdx.y));
  const int start = band * BandRows<Cards>, w = threadIdx.x / 32, porter = w - ReadWarps<Cards>;
  if (!threadIdx.x) s.first = start;
  const List<Cards> list(a, start);
  const Steps<Parts> steps{part, int(list.size())};
  if (porter >= 0) {
    carry<Cards, Parts>(a, list, s, porter, kv, steps);
    if (Parts == 1) __syncthreads();
    __syncthreads();
    return;
  }
  const int hg = Cards == 1 ? w / 2 : 0;
  const int wrow = Cards == 1 ? (w & 1) : w;
  const int own = wrow * 2 + (lane() >> 4), r = start + own;
  const int head_base = Cards == 1 ? kv * 8 + hg * 4 : 0;
  const Seat seat(lane());
  Query query;
  query.load(a, r, head_base, seat, r < a.rows && ints(a.places)[r] != -2);
  Result result;
  __syncthreads();
  int now = 0;
#pragma unroll 1
  for (int left = steps.size(); left > 0; --left) {
    const unsigned warp_mask = (s.step[now].mask[0] | s.step[now].mask[1] | s.step[now].mask[2] | s.step[now].mask[3]) &
                               (0xffu << (8 * wrow));
    if (warp_mask) {
      float score[4];
      query.scores(s.step[now], own, seat, score);
      result.update(s.step[now], seat, score);
    }
    __syncthreads();
    now ^= 1;
  }
  __syncthreads();
  result.store<Cards, Parts>(d, s, seat, kv, hg, part);
}

template <int Cards>
__global__ void combine(A a) {
  const int r = blockIdx.x, part = Cards == 1 ? int(blockIdx.y) : 0;
  const int j = part * 4 + threadIdx.x / 64, col = threadIdx.x % 64 * 4;
  const int off = j * 256 + col;
  const bool live = ints(a.places)[r] != -2;
  const float* x = partial<Cards>(a, r, 0);
  const float* y = partial<Cards>(a, r, 1);
  const int stat = (Cards == 1 ? 4096 : 1024) + j * 2;
  const float high = fmaxf(x[stat], y[stat]);
  const float u = __expf(x[stat] - high), v = __expf(y[stat] - high);
  const float inv = live ? 1.f / (x[stat + 1] * u + y[stat + 1] * v) : 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    half z = __float2half_rn(0.f);
    if (live) {
      const half gate = h(a.projected)[r * Layout<Cards>::columns + j * 512 + 256 + col + i];
      z = gated_value(x[off + i] * u + y[off + i] * v, inv, float(gate));
    }
    h(a.output)[r * (4096 / Cards) + off + i] = z;
  }
}
}  // namespace band
