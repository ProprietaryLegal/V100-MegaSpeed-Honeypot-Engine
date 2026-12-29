// SPDX-License-Identifier: Apache-2.0
// PLI Labs. Between two halves of a layer, for a long prompt on four cards. Every row has one card that keeps its four
// residual streams.
//
//   send    each card adds its share of a result to every row: as halves, straight into the memory of the row's card
//   inlet   a row's card adds the four shares to the four streams, takes their norms and leaves them as halves; the gains too
//   down    8,192 numbers of a row to 256, a stream at a time
//   middle  the four streams' parts added, SiLU
//   outlet  256 to 8,192 masks, the four streams weighed and added; the finished row goes to all four cards
//
// In a round every word says for itself that it has come (mail.cuh). Here one meeting of the cards says it for all of them. A card's
// shares are written over only behind the meeting that ends the mixer, so each has one place.
#pragma once

namespace stripes {
using namespace honeypot::mix;
using namespace honeypot::lines;
constexpr int Cards = 4, Width = channels;

struct Shares {
  const Box* box;
  int rank, stripe;  // rows a card, the last one may have fewer
  half *zero, *one, *two, *three;
  __device__ __forceinline__ half* at(int card) const { return card < 2 ? (card == 0 ? zero : one) : (card == 2 ? two : three); }
  // Where card `from` puts its share of row `row` of card `to`.
  __device__ __forceinline__ half* line(int to, int from, int row) const { return at(to) + size_t(from * stripe + row) * Width; }
};

// 128 rows by 128 columns, 256 threads. A step holds 32 numbers of each row and each column. While its first half is
// multiplied the rows of the next step are on their way, then the columns: a thread has no registers for both. A thread
// ends with eight columns beside each other of two rows in each of four tiles: which column of the matrix stands where in
// the tile is ours to choose.
template <class Product>
__device__ __forceinline__ void tile(const Product& a, int first, int start) {
  constexpr int Lines = 128, Matrix = 4 * Lines, Turn = 2 * Matrix, steps = Product::width / 32;
  __shared__ uint4 room[2 * Turn];  // a step's rows and columns, and the next step's
  const int t = threadIdx.x, warp = t / 32, own = first + t / 4;
  const Seat seat(t % 32);
  const int y = (warp / 2) * 32, x = (warp % 2) * 64;
  const half* row = a.row(own) + t % 4 * 8;
  const half* column = a.column(start + column_of(t / 4)) + t % 4 * 8;
  uint4 next[2];
  int to = spot(t / 4, t % 4), left = spot(y + seat.line, 0), right = Matrix + spot(x + seat.group * 8 + seat.line, 0);
  const auto fetch = [&](bool matrix) {
#pragma unroll
    for (int i = 0; i < 2; ++i)
      next[i] = matrix ? eight(column + i * 64 * Product::column_apart) : own + i * 64 < a.rows ? eight(row + i * 64 * Product::row_apart) : uint4{};
    (matrix ? column : row) += 32;
  };
  const auto lay = [&](bool matrix) {
#pragma unroll
    for (int i = 0; i < 2; ++i) room[to + i * 256 + matrix * Matrix] = next[i];
  };
  fetch(false);
  lay(false);
  fetch(true);
  lay(true);
  to ^= Turn;
  Tile sum[4][2]{};
  __syncthreads();
#pragma unroll 1
  for (int step = 0; step < steps; ++step) {
    const bool more = step + 1 < steps;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      if (more) fetch(half);
#pragma unroll
      for (int k = 2 * half; k < 2 * half + 2; ++k) {
        const uint4* const w = room + (right ^ k);
        const uint4 b[2] = {w[0], w[128]};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const uint4 v = room[(left ^ k ^ (i & 1) * 2) + 32 * i];
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            sum[i][j].add_row_column(make_uint2(v.x, v.y), make_uint2(b[j].x, b[j].y));
            sum[i][j].add_row_column(make_uint2(v.z, v.w), make_uint2(b[j].z, b[j].w));
          }
        }
      }
      if (more) lay(half);
    }
    to ^= Turn;
    left ^= Turn;
    right ^= Turn;
    __syncthreads();
  }
  const int c = start + x + column_of(seat);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r = first + y + i * 8 + seat.row;
    const Tile &l = sum[i][0], &m = sum[i][1];
    if (r < a.rows) a.store(r, c, upper(l, m));
    if (r + 2 < a.rows) a.store(r + 2, c, lower(l, m));
  }
}

// A card's share of a half layer's result, handed to the rows' cards.
template <class Of>
struct Share : Of {
  __device__ __forceinline__ void store(int r, int c, const Eight& v) const {
    const Shares& s = this->shares;
    const int owner = r / s.stripe;
    half* to = s.line(owner, s.rank, r - owner * s.stripe) + c;
    const uint4 bits = close(this->whole(r, c, v));
    asm volatile("st.relaxed.sys.global.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(to), "r"(bits.x), "r"(bits.y), "r"(bits.z), "r"(bits.w) : "memory");
  }
};

// The heads' own columns of an output projection.
struct Heads {
  static constexpr int width = 4096 / Cards, row_apart = width, column_apart = 4096;
  int rows;
  Shares shares;
  const half *input, *matrix;
  __device__ __forceinline__ const half* row(int r) const { return input + size_t(r) * row_apart; }
  __device__ __forceinline__ const half* column(int c) const { return matrix + size_t(c) * column_apart + shares.rank * width; }
  __device__ __forceinline__ Eight whole(int, int, const Eight& v) const { return v; }
};

// A quarter of the shared expert's middle, and what the row's eight routed experts add.
struct Experts {
  static constexpr int width = 512 / Cards, row_apart = width, column_apart = 512;
  int rows;
  Shares shares;
  const half *middle, *matrix, *parts;
  const float* gain;
  __device__ __forceinline__ const half* row(int r) const { return middle + size_t(r) * row_apart; }
  __device__ __forceinline__ const half* column(int c) const { return matrix + size_t(c) * column_apart + shares.rank * width; }
  __device__ __forceinline__ Eight whole(int r, int c, const Eight& v) const {
    const half* const part = parts + size_t(r) * 8 * Width + c;
    const float g = gain[r];
    Eight sum;
#pragma unroll
    for (int i = 0; i < 8; ++i) sum[i] = g * v[i];
#pragma unroll
    for (int k = 0; k < 8; k += 4) {
      const uint4 four[] = {eight(part + k * Width), eight(part + (k + 1) * Width), eight(part + (k + 2) * Width), eight(part + (k + 3) * Width)};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const Eight x = open(four[j]);
#pragma unroll
        for (int i = 0; i < 8; ++i) sum[i] += x[i];
      }
    }
    return sum;
  }
};

template <class Of>
__global__ __launch_bounds__(256, 2) void send(Share<Of> a) {
  if (a.shares.box->fault) return;
  // The four cards' rows by turns, so that all links carry at once.
  const int y = blockIdx.y, band = gridDim.y % Cards ? y : (y % Cards) * (gridDim.y / Cards) + y / Cards;
  tile(a, 128 * band, 128 * blockIdx.x);
}

template <class Of>
int post(const Of& of, void* queue, const char* name) {
  const Share<Of> a{of};
  return launch(name, send<Of>, dim3(Width / 128, (of.rows + 127) / 128), 256, a, queue);
}

// Four numbers a thread to their four sums over the block; thread t gets sum t % 4.
__device__ __forceinline__ float four_sums(float4 v, float (&room)[32]) {
  const int l = threadIdx.x % 32, w = threadIdx.x / 32;
  const auto fold = [](bool second, float x, float y, int far) {
    const float mine = second ? y : x, other = second ? x : y;
    return mine + __shfl_xor_sync(~0u, other, far);
  };
  const auto down = [](float s) {
    s += __shfl_xor_sync(~0u, s, 4);
    s += __shfl_xor_sync(~0u, s, 8);
    return s + __shfl_xor_sync(~0u, s, 16);
  };
  const float s = down(fold(l & 2, fold(l & 1, v.x, v.y, 1), fold(l & 1, v.z, v.w, 1), 2));
  __syncthreads();
  if (l < 4) room[4 * w + l] = s;
  __syncthreads();
  return down(room[l]);
}

struct Inlet {
  Shares shares;
  state_mix_t mix;
  float* wide;
};

// A block a row, eight channels of all four streams a thread.
__global__ __launch_bounds__(256, 3) void inlet(Inlet in) {
  const Shares& from = in.shares;
  if (from.box->fault) return;
  const state_mix_t& a = in.mix;
  const int r = blockIdx.x, t = threadIdx.x;
  float* const wide = in.wide + size_t(r) * streams * Width + 8 * t;
  const float4 gain = reinterpret_cast<const float4*>(f(a.gains))[r];
  uint4 part[Cards], scale[streams];
  Eight x[streams];
#pragma unroll
  for (int k = 0; k < Cards; ++k) part[k] = eight(from.line(from.rank, k, r) + 8 * t);
#pragma unroll
  for (int s = 0; s < streams; ++s) {
    x[s] = take(wide + s * Width);
    scale[s] = __ldg(reinterpret_cast<const uint4*>(h(a.norm) + s * Width + 8 * t));
  }
  Eight add{};
#pragma unroll
  for (int k = 0; k < Cards; ++k) {
    const Eight v = open(part[k]);
#pragma unroll
    for (int i = 0; i < 8; ++i) add[i] += v[i];
  }
  const auto update = [&](int s, float g) {
    float square = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      x[s][i] = fmaf(g, add[i], x[s][i]);
      square = fmaf(x[s][i], x[s][i], square);
    }
    put(wide + s * Width, x[s]);
    return square;
  };
  const float4 square{update(0, gain.x), update(1, gain.y), update(2, gain.z), update(3, gain.w)};
  __shared__ float room[32];
  // Every fourth thread has the norm of one stream; the others get it from their neighbours.
  const float mine = rsqrtf(four_sums(square, room) / Width + 1e-6f), next = __shfl_xor_sync(~0u, mine, 1);
  const float2 own = t & 1 ? make_float2(next, mine) : make_float2(mine, next);
  const float2 other = make_float2(__shfl_xor_sync(~0u, own.x, 2), __shfl_xor_sync(~0u, own.y, 2));
  const float2 low = t & 2 ? other : own, high = t & 2 ? own : other;
  half* const out = h(row(a, r)) + 8 * t;
  float4 votes{};
  const auto normalize = [&](int s, float inverse) {
    const Eight u = open(scale[s]);
    Eight v;
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = x[s][i] * inverse * (1.f + u[i]);
    *reinterpret_cast<uint4*>(out + s * Width) = close(v);
    if (!a.block) return;
    const auto vote = [&](int c, float sum) {
      const Eight w = open(__ldg(reinterpret_cast<const uint4*>(h(a.block) + (c * streams + s) * Width + 8 * t)));
#pragma unroll
      for (int i = 0; i < 8; ++i) sum = fmaf(w[i], v[i], sum);
      return sum;
    };
    votes = make_float4(vote(0, votes.x), vote(1, votes.y), vote(2, votes.z), vote(3, votes.w));
  };
  normalize(0, low.x);
  normalize(1, low.y);
  normalize(2, high.x);
  normalize(3, high.y);
  const float vote = four_sums(votes, room);
  if (t < streams) f(a.gains)[r * streams + t] = a.block ? 2 * sigmoid(.25f * vote) : 0;
}

// A stream of 128 rows by 128 of the 256 columns.
struct Down {
  static constexpr int width = Width, row_apart = 2 * stride, column_apart = streams * Width;
  int rows, stream;
  float* scratch;
  const half* matrix;
  __device__ __forceinline__ const half* row(int r) const { return h(scratch + size_t(r) * stride) + stream * Width; }
  __device__ __forceinline__ const half* column(int c) const { return matrix + size_t(c) * column_apart + stream * Width; }
  __device__ __forceinline__ void store(int r, int c, const Eight& v) const { put(scratch + size_t(r) * stride + 4096 + rank * stream + c, v); }
};

__global__ __launch_bounds__(256, 2) void down(state_mix_t a) {
  tile(Down{a.rows, int(blockIdx.x) % streams, f(a.scratch), h(a.down)}, 128 * blockIdx.y, 128 * (blockIdx.x / streams));
}

// A row a block.
__global__ void middle(state_mix_t a) {
  const float* y = row(a, blockIdx.x) + 4096 + threadIdx.x;
  h(row(a, blockIdx.x) + 8192)[threadIdx.x] = __float2half_rn(silu(.25f * ((y[0] + y[rank]) + (y[2 * rank] + y[3 * rank]))));
}

struct Outlet {
  state_mix_t mix;
  half *zero, *one, *two, *three;  // the finished rows on every card
};

// 64 rows by 64 channels of the four streams: 256 columns of masks. A thread ends with four channels beside each other of
// all four streams for four rows, so it can add them up itself.
__global__ __launch_bounds__(256, 2) void outlet(Outlet a) {
  constexpr int Lines = 64, Matrix = 4 * Lines, Turn = streams * Matrix, Rows = 2 * Turn;
  __shared__ uint4 room[Rows + 2 * Matrix];  // a step's columns and the next step's, then the rows
  const state_mix_t& m = a.mix;
  const int t = threadIdx.x, warp = t / 32, line = t / 4, first = Lines * blockIdx.x, start = Lines * blockIdx.y;
  const Seat seat(t % 32);
  const int y = (warp / 2) * 16, x = (warp % 2) * 32;
  // Tile column 64 s + 32 X + 8 g + 4 b + 2 q + a stands for channel 32 X + 8 g + 4 q + 2 b + a of stream s.
  const int channel = start + ((line & 57) | (line & 2) << 1 | (line & 4) >> 1);
  const bool real = first + line < m.rows;
  const half* row = h(mix::row(m, first + line) + 8192) + t % 4 * 8;
  const half* column = h(m.up) + size_t(channel) * rank + t % 4 * 8;
  uint4 next[3];
  int to = spot(line, t % 4), left = Rows + spot(y + seat.line, 0), right = spot(x + seat.group * 8 + seat.line, 0), turn = 0;
  const auto fetch = [&](bool second) {
    next[0] = eight(column + (2 * second) * Width * rank);
    next[1] = eight(column + (2 * second + 1) * Width * rank);
    if (second) {
      column += 32;
    } else {
      next[2] = real ? eight(row) : uint4{};
      row += 32;
    }
  };
  const auto lay = [&](bool second) {
    uint4* const w = room + to + turn * Turn;
    w[(2 * second) * Matrix] = next[0];
    w[(2 * second + 1) * Matrix] = next[1];
    if (!second) room[Rows + to + turn * Matrix] = next[2];
  };
  fetch(false);
  lay(false);
  fetch(true);
  lay(true);
  Tile sum[2][streams]{};
  __syncthreads();
#pragma unroll 1
  for (int step = 0; step < rank / 32; ++step) {
    const bool more = step + 1 < rank / 32;
    turn ^= 1;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      if (more) fetch(half);
#pragma unroll
      for (int k = 2 * half; k < 2 * half + 2; ++k) {
        const uint4 u[2] = {room[left ^ k], room[(left ^ k ^ 2) + 32]};
#pragma unroll
        for (int s = 0; s < streams; ++s) {
          const uint4 v = room[(right ^ k) + s * Matrix];
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            sum[i][s].add_row_column(make_uint2(u[i].x, u[i].y), make_uint2(v.x, v.y));
            sum[i][s].add_row_column(make_uint2(u[i].z, u[i].w), make_uint2(v.z, v.w));
          }
        }
      }
      if (more) lay(half);
    }
    left ^= Matrix;
    right ^= Turn;
    __syncthreads();
  }
  half* const done = reinterpret_cast<half*>(room);
  const int beside = x + seat.group * 8 + (seat.column & 2) * 2;
  const auto weigh = [&](int r, const float4 (&mask)[streams]) {
    float v[4]{};
    if (first + r < m.rows) {
      const half* from = h(mix::row(m, first + r)) + start + beside;
#pragma unroll
      for (int s = 0; s < streams; ++s) {
        const uint2 bits = *reinterpret_cast<const uint2*>(from + s * Width);
        const float2 p = as_floats(bits.x), q = as_floats(bits.y);
        v[0] = fmaf(p.x, sigmoid(mask[s].x), v[0]);
        v[1] = fmaf(p.y, sigmoid(mask[s].y), v[1]);
        v[2] = fmaf(q.x, sigmoid(mask[s].z), v[2]);
        v[3] = fmaf(q.y, sigmoid(mask[s].w), v[3]);
      }
    }
    const auto two = [](float x, float y) { return as_bits(__floats2half2_rn(.25f * x, .25f * y)); };
    *reinterpret_cast<uint2*>(done + r * Lines + beside) = make_uint2(two(v[0], v[1]), two(v[2], v[3]));
  };
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    float4 up[streams], low[streams];
#pragma unroll
    for (int s = 0; s < streams; ++s) {
      const Tile& v = sum[i][s];
      up[s] = make_float4(v.v0, v.v1, v.v4, v.v5);
      low[s] = make_float4(v.v2, v.v3, v.v6, v.v7);
    }
    weigh(y + 8 * i + seat.row, up);
    weigh(y + 8 * i + seat.row + 2, low);
  }
  __syncthreads();
  // Whole lines to every card.
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int n = t + 256 * i, r = n / 8;
    if (first + r >= m.rows) continue;
    const uint4 v = eight(done + n * 8);
    const size_t at = size_t(first + r) * Width + start + n % 8 * 8;
    for (half* to : {a.zero, a.one, a.two, a.three}) *reinterpret_cast<uint4*>(to + at) = v;
  }
}

Kernels programs(send<Heads>, send<Experts>, inlet, down, middle, outlet);

template <class D>
Shares shares_of(const D& d) {
  return {static_cast<const Box*>(d.state), d.rank, d.stripe,
          static_cast<half*>(d.share0), static_cast<half*>(d.share1), static_cast<half*>(d.share2), static_cast<half*>(d.share3)};
}

template <class D>
const char* wrong(const D& d) {
  if (d.stripe != (d.rows + Cards - 1) / Cards) return "a stripe is a quarter of the rows";
  const void* const places[] = {d.share0, d.share1, d.share2, d.share3};
  for (int i = 0; i < Cards; ++i)
    for (int j = 0; j < i; ++j)
      if (places[i] == places[j]) return "two cards share a place";
  return nullptr;
}

int mix(const links_qwen_long_mix_t& d, void* queue) {
  constexpr auto name = "links_qwen_long_mix";
  if (d.stripe != (d.rows + Cards - 1) / Cards || d.owned != min(d.stripe, d.rows - d.rank * d.stripe)) return refuse(name, "wrong number of rows for this card");
  half* const rows[] = {static_cast<half*>(d.hidden), static_cast<half*>(d.peer0), static_cast<half*>(d.peer1), static_cast<half*>(d.peer2)};
  for (int i = 0; i < Cards; ++i)
    for (int j = 0; j < i; ++j)
      if (rows[i] == rows[j]) return refuse(name, "two cards share the finished rows");
  const Mail m{static_cast<Box*>(d.state), d.rank, Cards, d.stripe, 0, static_cast<char*>(d.mail0), static_cast<char*>(d.mail1),
               static_cast<char*>(d.mail2), static_cast<char*>(d.mail3)};
  const state_mix_t a{d.owned, d.wide, d.norm, d.down, d.up, d.block, d.hidden, d.gains, d.scratch};
  // Everybody's shares are here.
  if (int e = launch(name, finish, 1, 1, Meeting4{m, d.rows, false}, queue)) return e;
  half* const own = static_cast<half*>(const_cast<void*>(d.share));
  const Shares shares{m.box, d.rank, d.stripe, own, own, own, own};
  if (int e = launch(name, inlet, d.owned, 256, Inlet{shares, a, static_cast<float*>(d.wide)}, queue)) return e;
  if (int e = launch(name, down, dim3(2 * streams, (d.owned + 127) / 128), 256, a, queue)) return e;
  if (int e = launch(name, middle, d.owned, 256, a, queue)) return e;
  const Outlet out{a, rows[0], rows[1], rows[2], rows[3]};
  if (int e = launch(name, outlet, dim3((d.owned + 63) / 64, Width / 64), 256, out, queue)) return e;
  // Everybody's finished rows are here.
  return launch(name, finish, 1, 1, Meeting4{m, d.rows, true}, queue);
}
}  // namespace stripes
