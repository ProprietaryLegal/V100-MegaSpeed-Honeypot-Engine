// SPDX-License-Identifier: Apache-2.0
// PLI Labs. Between two halves of a layer, for a long prompt on four cards. Every row has one card that keeps its four
// residual streams.
//
//   send    each card adds its share of a result to every row: as halves, straight into the memory of the row's card
//   inlet   a row's card adds the four shares to the four streams and multiplies them: 8,192 numbers of a row to 256
//   middle  the streams' norms, their parts added, SiLU; the gains
//   outlet  256 to 8,192 masks, the four streams weighed and added; the finished row goes to all four cards
//
// Behind the first layer the streams are halves, a sixteenth of what they are. The model's own arithmetic keeps eight digits of them (BF16), these are eleven; as FP32 they were
// half of all that a mixer moves through the card's memory.
//
// In a round every word says for itself that it has come (mail.cuh). Here one meeting of the cards says it for all of them. A card's
// shares are written over only behind the meeting that ends the mixer, so each has one place.
//
// From 2,048 rows on the heads do better: a card hands on the 1,024 numbers that its heads made of a row and not the 2,048 they come to (common/inner.cuh), and own_heads() multiplies a
// row's 4,096 on the row's card. That is half the way over the links and one share to add in place of four. The experts cannot: each card holds a quarter of every one of them.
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

// This card's rows of what the heads of four cards made, by the whole projection.
struct Own {
  static constexpr int width = 4096, columns = Width;
  int rows;
  const Box* box;
  const half *inner, *matrix;
  half* share;
  __device__ __forceinline__ const half* row(int r) const { return inner + size_t(r) * width; }
  __device__ __forceinline__ const half* column(int c) const { return matrix + size_t(c) * width; }
  __device__ __forceinline__ void store(int r, int c, const Eight& v) const { *reinterpret_cast<uint4*>(share + size_t(r) * Width + c) = close(v); }
};
__global__ __launch_bounds__(128, 2) void own_heads(Own a) {
  if (!a.box->fault) tiles::multiply(a, 128 * blockIdx.y, 128 * blockIdx.x);
}

// What a row's 8,448 floats of scratch hold: what each piece of a stream adds to the 256 (floats 4,096 on); the 256 as halves (8,192 on); then for each stream what outlet()
// multiplies it with, and for each piece the sum of its squares and its votes.
constexpr int Pieces = 2, Few = 8192 + rank / 2, Squares = Few + 4, Votes = Few + 32;
// The streams as halves: a sixteenth of them, which keeps every digit of streams of an rms from 2^-8 to 2^13 and a single number of 2^20.
constexpr float Low = 1.f / 16;

struct Inlet {
  const Box* box;
  const half* shares[Cards];  // what each card has left for this one's rows, or the one that is the whole
  state_mix_t mix;
  float* wide;  // the streams in FP32 where the first layer still works on them, otherwise nothing
  half* slim;   // and as halves
};

// 64 rows of one stream by all 256 columns, half of the stream's channels: tiles::Sixteen a warp, four warps a block. The card's memory is what this waits for, 48 KB a
// row. So half a step's rows and columns are always on their way while the tensor cores multiply what came with the step before. A thread brings the same eight channels
// of two rows, from the four cards' shares and from the stream, and of eight columns.
struct Votes4 {  // a Tile's first four columns: the other four would take four registers that are not there
  float v0, v1, v2, v3;
  __device__ __forceinline__ void add(uint2 a, uint2 b) {
    [[maybe_unused]] float none[4];
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%12,%12,%12,%12};\n"
        : "+f"(v0), "+f"(v1), "+f"(v2), "+f"(v3), "=f"(none[0]), "=f"(none[1]), "=f"(none[2]), "=f"(none[3])
        : "r"(a.x), "r"(a.y), "r"(b.x), "r"(b.y), "f"(0.f));
  }
};
__device__ __forceinline__ int thread_again() {  // read anew: what only the end asks for takes no register before it
  int t;
  asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t));
  return t;
}
__device__ __forceinline__ int2 block_again() {
  int2 b;
  asm volatile("mov.u32 %0, %%ctaid.x; mov.u32 %1, %%ctaid.y;" : "=r"(b.x), "=r"(b.y));
  return b;
}

// What the threads hold at the end, into the rows' scratch.
template <bool Voting>
__device__ __forceinline__ void leave(const state_mix_t& a, const tiles::Sixteen& sum, const Votes4& votes, float (&squares)[2]) {
  const int t = thread_again(), warp = t / 32;
  const int2 block = block_again();
  const int piece = block.x, first = 64 * block.y, upper_half = first + warp % 2 * 32;
  const Seat seat(t % 32);
  const auto store = [&](int r, int c, const Eight& v) {
    if (r < a.rows) put(row(a, r) + 4096 + piece * rank + c, v);
  };
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r = upper_half + i * 8 + seat.row;
#pragma unroll
    for (int j = 0; j < 4; j += 2) {
      const int c = warp / 2 * 128 + 32 * j + column_of(seat);
      store(r, c, upper(sum.of[i][j], sum.of[i][j + 1]));
      store(r + 2, c, lower(sum.of[i][j], sum.of[i][j + 1]));
    }
  }
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    float square = squares[i];
    square += __shfl_xor_sync(~0u, square, 1);
    square += __shfl_xor_sync(~0u, square, 2);
    const int r = first + t / 4 + 32 * i;
    if (r < a.rows && t % 4 == 0) row(a, r)[Squares + piece] = square;
  }
  if constexpr (Voting) {
    const int r = upper_half + seat.group * 8 + seat.row, at = Votes + 4 * (2 * piece + warp / 2) + (seat.column & 2);
    if (r < a.rows) *reinterpret_cast<float2*>(row(a, r) + at) = float2{votes.v0, votes.v1};
    if (r + 2 < a.rows) *reinterpret_cast<float2*>(row(a, r + 2) + at) = float2{votes.v2, votes.v3};
  }
}

template <bool Voting, bool Exact, int Given>
__global__ __launch_bounds__(128, 2) void inlet(Inlet in) {
  if (in.box->fault) return;
  constexpr int Lines = 64, Rows = 4 * Lines, Turn = Rows + 4 * rank, steps = Width / Pieces / 32;
  static_assert(steps == 32);
  __shared__ uint4 room[2 * Turn];  // a step's rows and columns, and the next step's
  __shared__ uint4 ballots[Voting ? 4 * steps * streams : 1];
  const state_mix_t& a = in.mix;
  const int t = threadIdx.x, warp = t / 32, line = t / 4, eighth = t % 4, to = spot(line, eighth);
  const int s = blockIdx.x % streams, first = Lines * blockIdx.y, start = s * Width + blockIdx.x / streams * (Width / Pieces);
  const Seat seat(t % 32);
  if constexpr (Voting) {
#pragma unroll
    for (int c = 0; c < streams; ++c) ballots[c * 128 + (t ^ c)] = __ldg(reinterpret_cast<const uint4*>(h(a.block) + size_t(c) * streams * Width + start) + t);
  }

  struct Row {
    bool real;  // a line beyond the last row reads that row's numbers and leaves nothing
    int row;
    float gain;
  } own[2];
  float square[2]{};
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int asked = first + line + 32 * i, r = min(asked, a.rows - 1);
    own[i] = {asked < a.rows, r, f(a.gains)[size_t(r) * streams + s]};
  }
  // Where a thread's eight channels lie among a row's 8,192. Every place follows from this one number: a pointer to each, moved along, takes more registers than there are.
  int at = start + 8 * eighth;
  const auto further = [&] { asm volatile("add.s32 %0, %0, 32;" : "+r"(at)); };  // the compiler makes pointers of what it can see through
  const auto wide = [&] { return in.wide + size_t(own[0].row) * (streams * Width) + at; };
  const auto slim = [&] { return in.slim + size_t(own[0].row) * (streams * Width) + at; };
  uint4 share[Given], was[Exact ? 2 : 1], gains, four[4];
  // One of the two rows and half of the columns, asked for and then taken. The row is always own[0]: behind every half step the two change places.
  const auto ask = [&](int i) {
#pragma unroll
    for (int k = 0; k < Given; ++k) share[k] = eight(in.shares[k] + size_t(own[0].row * Width + at % Width));
    if constexpr (Exact) {
      was[0] = reinterpret_cast<const uint4*>(wide())[0];
      was[1] = reinterpret_cast<const uint4*>(wide())[1];
    } else {
      was[0] = eight(slim());
    }
    gains = __ldg(reinterpret_cast<const uint4*>(h(a.norm) + at));
    const half* const column = h(a.down) + size_t(column_of(line) + 128 * i) * (streams * Width) + at;
#pragma unroll
    for (int j = 0; j < 4; ++j) four[j] = __ldg(reinterpret_cast<const uint4*>(column + size_t(64 * (j / 2) + 4 * (j % 2)) * (streams * Width)));
  };
  // Which half of `room` a step of the channels from `at` on lies in, and the step's own four numbers of sixteen bytes a column.
  const auto half_of = [](int at) { return at / 32 % 2 * Turn; };
  const auto take = [&](int i) {
    const int turn = half_of(at);
    Eight now{};
#pragma unroll
    for (int k = 0; k < Given; ++k) {
      const Eight v = open(share[k]);
#pragma unroll
      for (int j = 0; j < 8; ++j) now[j] += v[j];
    }
    const Eight u = open(gains);
    if constexpr (Exact) {
      const uint4 x = was[0], y = was[1];
      const float before[8] = {__uint_as_float(x.x), __uint_as_float(x.y), __uint_as_float(x.z), __uint_as_float(x.w),
                               __uint_as_float(y.x), __uint_as_float(y.y), __uint_as_float(y.z), __uint_as_float(y.w)};
#pragma unroll
      for (int j = 0; j < 8; ++j) now[j] = fmaf(own[0].gain, now[j], before[j]);
      if (own[0].real) put(wide(), now);
#pragma unroll
      for (int j = 0; j < 8; ++j) now[j] *= Low;
    } else {
      const Eight before = open(was[0]);
#pragma unroll
      for (int j = 0; j < 8; ++j) now[j] = fmaf(own[0].gain * Low, now[j], before[j]);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) square[0] = fmaf(now[j], now[j], square[0]);
    if (own[0].real) *reinterpret_cast<uint4*>(slim()) = close(now);
#pragma unroll
    for (int j = 0; j < 8; ++j) now[j] *= 1.f + u[j];
    const uint4 bits = close(now);
    room[turn + to + 128 * i] = tiles::as_laid(line, bits);
#pragma unroll
    for (int j = 0; j < 4; ++j) room[turn + Rows + to + 128 * (4 * i + j)] = tiles::as_laid(line, four[j]);
    const Row other = own[0];
    own[0] = own[1];
    own[1] = other;
    const float squared = square[0];
    square[0] = square[1];
    square[1] = squared;
  };
#pragma unroll 1
  for (int i = 0; i < 2; ++i) {
    ask(i);
    take(i);
  }
  further();
  tiles::Sixteen sum;
  sum.clear();
  Votes4 votes{};
  const int rows = tiles::place(warp % 2 * 32 + seat.line, 0), columns = 2 * Rows + tiles::place(warp / 2 * 128 + seat.group * 8 + seat.line, 0);
  // The votes are four columns more. Every group takes eight rows, and a warp half of a step's channels.
  const int voters = tiles::place(warp % 2 * 32 + seat.group * 8 + seat.line, 0);
  // Half a step is a turn of the loop: a whole one is 17 KB of text, and a scheduler keeps 12 KB at hand. `at` is a step ahead of what is multiplied.
  const auto multiply = [&](auto end) {
    constexpr bool last = decltype(end)::value;
    [[maybe_unused]] const int here = 4 * ((at / 32 - 1) % steps);  // the step, in sixteen bytes of a ballot
    const auto* const now = reinterpret_cast<const uint2*>(room + half_of(at - 32));
#pragma unroll 1
    for (int i = 0; i < 2; ++i) {
      if (!last) ask(i);
#pragma unroll
      for (int k = 0; k < 4; ++k) sum.add(now, rows ^ 4 * i ^ k, columns ^ 4 * i ^ k);
      if constexpr (Voting) {
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          const int four = warp / 2 * 4 + 2 * i + k;
          const uint2* const ballot = reinterpret_cast<const uint2*>(ballots + seat.line * 128 + ((here + four / 2) ^ seat.line)) + four % 2;
          votes.add(now[voters ^ four], seat.line < streams ? *ballot : uint2{});
        }
      }
      if (!last) take(i);
    }
    if (!last) further();
  };
  __syncthreads();
#pragma unroll 1
  while (at / 32 % steps) {
    multiply(std::false_type{});
    __syncthreads();
  }
  multiply(std::true_type{});
  leave<Voting>(a, sum, votes, square);
}
// A row a block.
__global__ void middle(state_mix_t a) {
  const int t = threadIdx.x, r = blockIdx.x;
  float* const p = row(a, r);
  float y = 0, vote = 0;
#pragma unroll
  for (int s = 0; s < streams; ++s) {
    float square = 0, part = 0, ballot = 0;
#pragma unroll
    for (int k = s; k < Pieces * streams; k += streams) {
      square += p[Squares + k];
      part += p[4096 + k * rank + t];
      if (t < streams && a.block) ballot += p[Votes + 8 * k + t] + p[Votes + 8 * k + 4 + t];
    }
    const float level = rsqrtf(square / Width + 1e-6f * Low * Low);
    y = fmaf(level, part, y);
    vote = fmaf(level, ballot, vote);
    if (t == s) p[Few + s] = level;
  }
  h(p + 8192)[t] = __float2half_rn(silu(.25f * y));
  if (t < streams) f(a.gains)[r * streams + t] = a.block ? 2 * sigmoid(.25f * vote) : 0;
}

struct Outlet {
  state_mix_t mix;
  const half* slim;
  half *zero, *one, *two, *three;  // the finished rows on every card
};

// 1 / (1 + e^-x), as near as what it is multiplied with: that has eleven bits, and this about twenty.
__device__ __forceinline__ float opened(float x) {
  float e, v;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(x * -1.44269504f));
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(v) : "f"(1.f + e));
  return v;
}

// 64 rows by 64 channels of all four streams at a time, 256 columns of masks: a thread ends with four channels beside each other of the four streams for eight rows, so it adds
// them up itself. A block stays for several such pieces, and what it has added up goes to the cards while it multiplies the next piece. A store to a card whose link is busy holds up all that a
// processor wants of any memory; when every block stores behind its product, all of them do that at once.
constexpr int Stay = 160;  // blocks: two for each processor of a V100
__global__ __launch_bounds__(128, 2) void outlet(Outlet a) {
  constexpr int Lines = 64, Rows = 4 * Lines, Turn = Rows + 4 * streams * Lines, Steps = rank / 32;
  __shared__ uint4 room[2 * Turn];   // a step's rows and columns, and the next step's
  __shared__ uint4 done[8 * Lines];  // the finished rows of a piece
  const state_mix_t& m = a.mix;
  const int t = threadIdx.x, warp = t / 32, line = t / 4, to = spot(line, t % 4);
  const Seat seat(t % 32);
  // Line 128 X + 32 s + 8 g + 4 b + 2 q + a of the columns is channel 32 X + 8 g + 4 q + 2 b + a of stream s.
  const int channel = (line & 25) | (line & 2) << 1 | (line & 4) >> 1;
  const int rows = tiles::place(warp % 2 * 32 + seat.line, 0), columns = 2 * Rows + tiles::place(warp / 2 * 128 + seat.group * 8 + seat.line, 0);
  const int bands = (m.rows + Lines - 1) / Lines, pieces = bands * (Width / Lines);
  int at = 0;  // of a line's 256 numbers
  const auto further = [&] { asm volatile("add.s32 %0, %0, 32;" : "+r"(at)); };  // the compiler makes pointers of what it can see through
  const auto half_of = [](int at) { return at / 32 % 2 * Turn; };
  int first = 0, start = 0;
  uint4 row, four[streams];
  // One of a thread's two rows and half of its columns, asked for and then taken.
  const auto ask = [&](int i) {
    const int own = min(first + line + 32 * i, m.rows - 1), eighth = at + t % 4 * 8;  // a line beyond the last row reads that row's numbers
    row = eight(h(mix::row(m, own) + 8192) + eighth);
#pragma unroll
    for (int s = 0; s < streams; ++s) four[s] = __ldg(reinterpret_cast<const uint4*>(h(m.up) + size_t(s * Width + start + 32 * i + channel) * rank + eighth));
  };
  const auto take = [&](int i) {
    uint4* const mine = room + half_of(at) + to;
    mine[128 * i] = tiles::as_laid(line, row);
#pragma unroll
    for (int s = 0; s < streams; ++s) mine[Rows + 128 * (streams * i + s)] = tiles::as_laid(line, four[s]);
    if (i == 1) further();
  };
  int gone = -1, beside_gone = 0;  // the piece in `done`
  // Two of the sixteen stores that take a thread's part of `done` to four cards: whole lines.
  const auto send = [&](int k) {
    const int r = gone + t / 8 + k / 2 * 16;
    if (gone < 0 || r >= m.rows) return;
    const uint4 v = done[t + k / 2 * 128];
    const size_t place = size_t(r) * Width + beside_gone + t % 8 * 8;
    *reinterpret_cast<uint4*>((k % 2 ? a.two : a.zero) + place) = v;
    *reinterpret_cast<uint4*>((k % 2 ? a.three : a.one) + place) = v;
  };
#pragma unroll 1
  for (int piece = blockIdx.x; piece < pieces; piece += gridDim.x) {
    first = piece % bands * Lines;
    start = piece / bands * Lines;
    at = 0;
    ask(0);
    take(0);
    ask(1);
    take(1);
    tiles::Sixteen sum;
    sum.clear();
    // `at` is a step ahead of what is multiplied.
    const auto multiply = [&](auto end) {
      constexpr bool last = decltype(end)::value;
      const auto* const now = reinterpret_cast<const uint2*>(room + half_of(at - 32));
      send(at / 32 - 1);
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        if (!last && k == 0) ask(0);
        if (!last && k == 4) {
          take(0);
          __syncwarp();  // the compiler would ask before it has taken, and has no registers for both
          ask(1);
        }
        sum.add(now, rows ^ k, columns ^ k);
      }
      if (!last) take(1);
    };
    __syncthreads();
#pragma unroll 1
    while (at < 32 * Steps) {
      multiply(std::false_type{});
      __syncthreads();
    }
    multiply(std::true_type{});
    __syncthreads();  // what was in `done` has gone
    const int beside = warp / 2 * 32 + seat.group * 8 + (seat.column & 2) * 2;
    uint2 gains[streams];
#pragma unroll
    for (int s = 0; s < streams; ++s) gains[s] = __ldg(reinterpret_cast<const uint2*>(h(m.norm) + s * Width + start + beside));
    const auto weigh = [&](int r, const float4 (&mask)[streams]) {
      const int real = min(first + r, m.rows - 1);
      const half* const from = a.slim + size_t(real) * (streams * Width) + start + beside;
      const float4 levels = *reinterpret_cast<const float4*>(mix::row(m, real) + Few);
      const float level[] = {levels.x, levels.y, levels.z, levels.w};
      float v[4]{};
#pragma unroll
      for (int s = 0; s < streams; ++s) {
        const uint2 bits = *reinterpret_cast<const uint2*>(from + s * Width);
        const float2 p = as_floats(bits.x), q = as_floats(bits.y), g = as_floats(gains[s].x), f = as_floats(gains[s].y);
        v[0] = fmaf(p.x * (1.f + g.x), level[s] * opened(mask[s].x), v[0]);
        v[1] = fmaf(p.y * (1.f + g.y), level[s] * opened(mask[s].y), v[1]);
        v[2] = fmaf(q.x * (1.f + f.x), level[s] * opened(mask[s].z), v[2]);
        v[3] = fmaf(q.y * (1.f + f.y), level[s] * opened(mask[s].w), v[3]);
      }
      const auto two = [](float x, float y) { return as_bits(__floats2half2_rn(.25f * x, .25f * y)); };
      reinterpret_cast<uint2*>(done)[r * 16 + beside / 4] = make_uint2(two(v[0], v[1]), two(v[2], v[3]));
    };
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float4 up[streams], low[streams];
#pragma unroll
      for (int s = 0; s < streams; ++s) {
        const Tile& v = sum.of[i][s];
        up[s] = make_float4(v.v0, v.v1, v.v4, v.v5);
        low[s] = make_float4(v.v2, v.v3, v.v6, v.v7);
      }
      const int r = warp % 2 * 32 + 8 * i + seat.row;
      weigh(r, up);
      weigh(r + 2, low);
    }
    gone = first;
    beside_gone = start;
  }
  __syncthreads();
#pragma unroll
  for (int k = 0; k < 8; ++k) send(k);
}

Kernels programs(send<Heads>, send<Experts>, own_heads, inlet<true, true, Cards>, inlet<true, false, Cards>, inlet<false, false, Cards>, inlet<true, true, 1>, inlet<true, false, 1>, middle, outlet);

// The shares into the streams, and the streams to the 256 numbers between the two matrices.
template <int Given>
int read(const Inlet& in, void* queue, const char* name) {
  const state_mix_t& a = in.mix;
  auto program = in.wide ? inlet<true, true, Given> : inlet<true, false, Given>;
  if constexpr (Given == Cards) {
    if (!a.block) program = inlet<false, false, Cards>;
  } else if (!a.block) {
    return refuse(name, "the last read of a pass is behind the experts, and they come as four shares");
  }
  if (int e = launch(name, program, dim3(Pieces * streams, (a.rows + 63) / 64), 128, in, queue)) return e;
  return launch(name, middle, a.rows, 256, a, queue);
}

template <class D>
Shares shares_of(const D& d) {
  return {static_cast<const Box*>(d.state), d.rank, d.stripe,
          static_cast<half*>(d.share0), static_cast<half*>(d.share1), static_cast<half*>(d.share2), static_cast<half*>(d.share3)};
}

template <class D>
bool counted(const D& d) { return d.stripe == (d.rows + Cards - 1) / Cards && d.owned == min(d.stripe, d.rows - d.rank * d.stripe); }

template <class D>
Mail mail(const D& d) {
  return {static_cast<Box*>(d.state), d.rank, Cards, d.stripe, 0, static_cast<char*>(d.mail0), static_cast<char*>(d.mail1), static_cast<char*>(d.mail2), static_cast<char*>(d.mail3)};
}

int own(const links_qwen_own_heads_t& d, void* queue, const char* name) {
  if (!counted(d)) return refuse(name, "wrong number of rows for this card");
  // Everybody's numbers are here.
  if (int e = launch(name, finish, 1, 1, Meeting4{mail(d), d.rows, false}, queue)) return e;
  const Own a{d.owned, static_cast<const Box*>(d.state), static_cast<const half*>(d.inner), static_cast<const half*>(d.matrix), static_cast<half*>(d.share)};
  return launch(name, own_heads, dim3(Width / 128, (d.owned + 127) / 128), 128, a, queue);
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
}  // namespace stripes

#include "qwen_short.cuh"

namespace stripes {
template <class D>
int mix(const D& d, void* wide, void* queue, const char* name) {
  if (!counted(d)) return refuse(name, "wrong number of rows for this card");
  if (d.given != Cards && (d.given != 1 || d.rows < 512)) return refuse(name, "four shares, or in a long prompt one that is the whole");
  half* const rows[] = {static_cast<half*>(d.hidden), static_cast<half*>(d.peer0), static_cast<half*>(d.peer1), static_cast<half*>(d.peer2)};
  for (int i = 0; i < Cards; ++i)
    for (int j = 0; j < i; ++j)
      if (rows[i] == rows[j]) return refuse(name, "two cards share the finished rows");
  const Mail m = mail(d);
  const state_mix_t a{d.owned, wide, d.norm, d.down, d.up, d.block, d.hidden, d.gains, d.scratch};
  Inlet in{m.box, {}, a, static_cast<float*>(wide), static_cast<half*>(d.slim)};
  for (int k = 0; k < d.given; ++k) in.shares[k] = static_cast<const half*>(d.share) + size_t(k) * d.stripe * Width;
  if (d.given == 1) {
    if (int e = read<1>(in, queue, name)) return e;
  } else {
    // Everybody's shares are here.
    if (int e = launch(name, finish, 1, 1, Meeting4{m, d.rows, false}, queue)) return e;
    if (int e = d.rows < 512 ? few::read(in, queue, name) : read<Cards>(in, queue, name)) return e;
  }
  const Outlet out{a, in.slim, rows[0], rows[1], rows[2], rows[3]};
  if (int e = launch(name, outlet, min(Stay, (d.owned + 63) / 64 * (Width / 64)), 128, out, queue)) return e;
  // Everybody's finished rows are here.
  return launch(name, finish, 1, 1, Meeting4{m, d.rows, true}, queue);
}
}  // namespace stripes
