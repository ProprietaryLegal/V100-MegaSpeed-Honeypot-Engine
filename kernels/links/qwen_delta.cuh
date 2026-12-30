// SPDX-License-Identifier: Apache-2.0
// The first half of a state layer for the rows of up to eight chats, on one of four cards: the projection, the convolution over a row and the
// three before it, the recurrence of this card's eight heads of values, and the layer's last matrix.
//
// A layer reads 18 MB here, 20 us at the card's best, and only the last 4 MB of them wait for anything: for the recurrence, which has few
// numbers to do and many answers to wait for. So the memory is kept at work from the first moment to the last, and never gets more than it
// can do in its own answering time: what is asked beyond that only stands in everybody's way, and a small question behind 5 MB of weights
// comes back after 6 us. Every side of a block knows from the start what it does; only behind that are parts given out by number.
//   64 states     sixteen columns of one head's values with all its keys, a chat's rows one after the other, and what the last matrix takes
//   96 carriers   4 x 8 columns each of the projection: the heads' own two gates, then queries, keys and values with the convolution, then the last gate. A
//                 carrier waits for nobody and has the launch's rows with it
//   out 64        32 columns of the last matrix, this card's share, for all cards
// As in the mixer (qwen_mixer.cuh) no count stands between them: what a block wants says itself that it is there.
//
// A tile of the tensor cores has eight rows, whoever they belong to, and a second one for eight more rows costs no weights. Only the
// convolution and the recurrence go by chats. So several chats share a launch, and a row has the same bits as alone.
//
// A chat's state has 128 x 128 FP32 a head. How many rows of a round stay is known when the next round begins. So a round leaves the state as
// it was before its rows and writes down what each of them does to it, 24 KB a row and not 512; the next launch does that first for the rows
// that stayed, with the same numbers in the same order. So a state has the same bits whatever rounds its rows came in.
#pragma once
#include "qwen_launch.cuh"

namespace honeypot::qwen::delta {

constexpr int Wide = 128, Heads = 32 / Cards, Keys = 16 / Cards * Wide, Values = Heads * Wide, Mixed = 2 * Keys + Values;
constexpr int Past = 3;                      // the rows before a row that its convolution takes
constexpr int Kept = 4;                      // so many of a launch's states a block has at hand at once
constexpr int States = Values / 16, Carriers = Crew - States;  // sides
constexpr int Carried = (Mixed + Values) / 8, Projects = Carried + 2;      // eights of columns: what the carriers have, then the heads' gates
static_assert(Keys == 512 && Values == 1024 && Mixed == 2048 && States == 64 && Carried == 4 * Carriers && mixer::Seen == Values);

// What the rows of a chat's round do to its state, and the projected values that the convolution of the next rows takes: those of the three
// rows before the round come first.
struct Tape {
  half window[Past + Rows][Mixed];
  float keys[Rows][Keys];
  float rises[Rows][Values];  // times the keys, this is added
  float stays[Rows][Heads];   // by this the state is multiplied before
};
static_assert(sizeof(Tape) == 94464);

// The word that says how a chat's round begins: how many rows of the last one stayed, in which of the two tapes they are, and whether the
// state is there as it is and only its past has to be taken from `tail`.
struct Pending {
  int rows, tape;
  bool fresh;
  __device__ __forceinline__ explicit Pending(unsigned word) : rows(word & 15), tape(word >> 4 & 1), fresh(word >> 5 & 1) {}
};

// Between this card's own blocks, in words that announce themselves. Two pages in turn: a launch clears the one of the launch before.
struct Page {
  float mixed[Most][Mixed];         // queries, keys, values behind the convolution
  float gates[2][Most][Heads];      // how much of the new comes in; how much of the state stays
  float opened[Most][Values];       // the last gate
  float squares[Most][Heads][32];   // of what the queries find in the state: of four columns each
  half output[Most][Values];        // what the last matrix takes
};
struct Work {
  unsigned page, next, through, spare[61];
  Page pages[2];
};
static_assert(sizeof(Work) == 493824);

// `Eights`: of rows, one or two.
template <int Eights>
struct Carrying {
  Product<Eights> rows;
  unsigned raw[Sides][Past * Chats + Rows * Eights][4];  // the chats' windows for eight columns, one behind the other, see Line
};
// A block's columns of a state in shared memory. A key has 128 bytes here, one turn through the banks (qwen_tiles.cuh), and sixteen lanes want one column of keys that are eight apart: all of
// one bank, if the keys lay alike. So a key's columns are turned by fours, by its number and once more for every eight keys.
struct Held {
  static constexpr int Columns = 16 * Sides, Fours = Columns / 4;
  float4 keys[Wide][Fours];
  __device__ __forceinline__ float4& four(int key, int i) { return keys[key][(i + key + (key >> 3)) & (Fours - 1)]; }
  __device__ __forceinline__ float& one(int key, int column) { return reinterpret_cast<float*>(&four(key, column >> 2))[column & 3]; }
};
// Four numbers of each query or key: a thread wants two that follow each other, and of all threads the first ones lie together, then the second ones.
__device__ __forceinline__ int apart(int four) { return (four & 1) * (Wide / 8) + (four >> 1); }
template <int Eights>
struct Steps {
  static constexpr int Columns = Held::Columns;
  Held state[Kept];
  float4 keys[Rows * Eights][Wide / 4], queries[Rows * Eights][Wide / 4];  // see apart()
  float4 values[Rows * Eights][Columns / 4];  // or what the last round's rows add
  float2 gates[Rows * Eights];
  float4 found[Rows * Eights][Columns / 4];
  half done[Rows * Eights][Columns];
  unsigned was[Chats];
};
struct Round {
  int rank, rows;
  Groups chats;
  void* state;
  const half *matrix, *conv, *decay, *bias, *norm, *last;
  Work* work;
  // Of all slots, one behind the other.
  float* states;
  const half* tails;
  char* tapes;  // two each, `stride` bytes from one slot's to the next one's
  size_t stride;
  const unsigned* pendings;

  __device__ __forceinline__ float* state_of(int chat) const { return states + size_t(chats.slot(chat)) * Heads * Wide * Wide; }
  __device__ __forceinline__ const half* tail_of(int chat) const { return tails + size_t(chats.slot(chat)) * Past * Mixed; }
  __device__ __forceinline__ Tape* tapes_of(int chat) const { return reinterpret_cast<Tape*>(tapes + chats.slot(chat) * stride); }
  __device__ __forceinline__ unsigned pending_of(int chat) const { return look(pendings + 4 * chats.slot(chat)); }
};

// The pages that are this launch's and the last one's.
struct Now {
  Page &own, &old;
  __device__ __forceinline__ explicit Now(const Round& a, unsigned turn) : own(a.work->pages[turn & 1]), old(a.work->pages[~turn & 1]) {}
};

// Where a column of this card's stands in the whole matrix: queries and keys 512 together, values and the last gate 1,024, the heads' gates 8.
__device__ __forceinline__ int source(int rank, int c) {
  if (c < 2 * Keys) return (c / Keys * Cards + rank) * Keys + c % Keys;
  if (c < Mixed + Values) return (c / Values * Cards + rank) * Values + c % Values;
  return 3 * Cards * Values + ((c - Mixed - Values) / Heads * Cards + rank) * Heads + c % Heads;
}

__device__ __forceinline__ float squares(float4 v) { return warp_sum(dot(v, v)); }

// A line of the chats' windows: each chat has the three rows before its round's, then those. A row's own line is `of(row)`.
struct Line {
  int chat = 0, place;  // in the chat's window
  bool there;
  __device__ __forceinline__ Line(const Groups& g, int line) : there(line < Past * g.count + g.first(g.count)) {
#pragma unroll
    for (int c = 1; c < Chats; ++c) chat += c < g.count && line >= Past * c + g.first(c);
    place = line - Past * chat - g.first(chat);
  }
  __device__ __forceinline__ static int of(const Groups& g, int row) { return Past * (g.chat(row) + 1) + row; }
};

// Which parts of the projection a side of a block has, one behind the other. The heads' own two gates come first, for every recurrence waits for them. In a crew of
// 80 one block has a turn more for that, and at its end the last gate's last columns, which are wanted last. (When a bearer took those gates in front of its states, one head came
// 7 us behind the others, in every layer: MEASURED, four V100s, 2026-12-30.) In a smaller crew all blocks are carriers first, and the bearers are whoever is through with that.
constexpr int Bearers = States / Sides;  // blocks
template <int Crewed>
constexpr int Loads = Crewed < Carriers / Sides + Bearers ? Crewed : Carriers / Sides;  // blocks that are carriers
template <int Crewed>
struct Parts {
  static constexpr int Gates = Projects - Carried;
  __device__ __forceinline__ static int of(int number) { return number < Gates ? Carried + number : number - Gates; }
  __device__ __forceinline__ static int behind(int part) {
    const int number = (part < Carried ? part + Gates : part - Carried) + Loads<Crewed> * Sides;
    return number < Projects ? of(number) : End;
  }
};

// The projection, from `part` on, and what comes of its columns at once: the convolution, and the gates.
template <int Crewed, int Eights, class Given, class Ask>
__device__ __forceinline__ void carry(const Round& a, const Given& given, Carrying<Eights>& hall, const Now& now, int part, const Ask& ask) {
  const int t = in_side(), lane = t & 31, warp = t >> 5;
  auto& raw = hall.raw[side()];
  // A thread has a line of the windows: from the tape of the last round, or from the tail, into the tape of this one.
  const Line line(a.chats, t);
  const uint4* from = nullptr;
  uint4* to = nullptr;
  uint2 taps{};  // the convolution's four numbers for a column
  uint4 before{};
  const auto begin = [&] {
    if (!line.there) return;
    const Pending was(a.pending_of(line.chat));
    Tape* const tapes = a.tapes_of(line.chat);
    from = as<uint4>(was.fresh ? a.tail_of(line.chat) + line.place * Mixed : tapes[was.tape].window[0] + (was.rows + line.place) * Mixed);
    to = reinterpret_cast<uint4*>(tapes[1 - was.tape].window[line.place]);
  };
  const auto early = [&](int part, bool more) {
    if (!more) ask();
    if (part * 8 >= Mixed) return;
    if (lane < 8 * Eights) taps = as<uint2>(a.conv)[source(a.rank, part * 8) + lane % 8];
    if (line.there && line.place < Past) before = from[part];
  };
  const auto late = [&](int part, const float2(&v)[Eights]) {
    const int column = part * 8;
    if (column < Mixed) {
      if (line.there && line.place < Past) *reinterpret_cast<uint4*>(raw[t]) = before;
#pragma unroll
      for (int e = 0; e < Eights; ++e)
        if (e * Rows + warp < a.rows && lane % 8 == 0) raw[Line::of(a.chats, e * Rows + warp)][lane / 8] = as_bits(__floats2half2_rn(v[e].x, v[e].y));
      __syncthreads();
      const int row = lane / 8 * Rows + warp;
      if (lane < 8 * Eights && row < a.rows) {
        const half* const here = reinterpret_cast<const half*>(raw[Line::of(a.chats, row)]) + lane % 8;
        const auto back = [&](int rows) { return __half2float(here[-8 * rows]); };
        const float2 far = as_floats(taps.x), near = as_floats(taps.y);
        const float c = fmaf(back(0), near.y, fmaf(back(1), near.x, fmaf(back(2), far.y, back(3) * far.x)));
        tell(&now.own.mixed[row][column + lane % 8], shown(c * sigmoid(c)));
      }
      if (line.there) to[part] = *reinterpret_cast<const uint4*>(raw[t]);
      if (t < 2 * Most) *reinterpret_cast<uint4*>(now.old.mixed[t / 2] + column + t % 2 * 4) = {};
      return;
    }
    const int pair = lane / 8 * 2 + lane % 2, stays = part - Carried;
    if (column < Mixed + Values) {
      if (t < 2 * Most) *reinterpret_cast<uint4*>(now.old.opened[t / 2] + column - Mixed + t % 2 * 4) = {};
    } else if (t < 2 * Most) {
      reinterpret_cast<uint4*>(now.old.gates[stays])[t] = {};
    }
#pragma unroll
    for (int e = 0; e < Eights; ++e) {
      const int row = e * Rows + warp;
      if (row >= a.rows || lane % 8 >= 2) continue;
      const float x = lane % 2 ? v[e].y : v[e].x;
      if (column < Mixed + Values) {
        tell(&now.own.opened[row][column - Mixed + pair], shown(sigmoid(x)));
      } else {
        const float from = x + __half2float(a.bias[pair]);
        const float gate = stays ? expf(-expf(__half2float(a.decay[pair])) * (fmaxf(from, 0.f) + log1pf(expf(-fabsf(from))))) : sigmoid(x);
        tell(&now.own.gates[stays][row][pair], shown(gate));
      }
    }
  };
  project(given, a.rows, hall.rows, part, [&](int part) { return a.matrix + size_t(source(a.rank, part * 8)) * Hidden; },
          [](int part) { return Parts<Crewed>::behind(part); }, begin, early, late, [](int) {});
}

// What a row does to eight keys of one column of a state.
__device__ __forceinline__ void take_in(float (&s)[8], float4 k, float4 l, float rise, float stays) {
  const float by[8] = {k.x, k.y, k.z, k.w, l.x, l.y, l.z, l.w};
#pragma unroll
  for (int j = 0; j < 8; ++j) s[j] = fmaf(rise, by[j], stays * s[j]);
}

// Sixteen threads have one column of a block's values, eight keys each.
struct Place {
  int column, eights;
  __device__ __forceinline__ Place() : column(self() >> 4), eights(self() & 15) {}
  __device__ __forceinline__ float& of(float4* line) const { return reinterpret_cast<float*>(line)[column]; }
  __device__ __forceinline__ float& of(Held& state, int j) const { return state.one(8 * eights + j, column); }  // the thread's key j
};

// A block's columns of one head of the values: `part` counts them.
template <int Columns>
struct Part {
  int value, head, first, key;  // `first`: in its head; two heads of values share one of keys
  __device__ __forceinline__ explicit Part(int part) : value(part * Columns), head(value / Wide), first(value % Wide), key(head / 2 * Wide) {}
  // A thread's eight values of a state: in the card's memory, and in the hall.
  __device__ __forceinline__ float4* of(float* state) const { return reinterpret_cast<float4*>(state + (head * Wide + self() % Wide) * Wide + first) + self() / Wide * 2; }
  __device__ __forceinline__ static float4& of(Held& state, int i) { return state.four(self() % Wide, self() / Wide * 2 + i); }
};

// What the last round's rows do to a block's columns, on its way: a warp has a row.
struct Stayed {
  float4 keys{}, rises{};
  float stays = 0.f;
  template <int Columns>
  __device__ __forceinline__ Stayed(const Tape& done, int rows, const Part<Columns>& own) {
    const int lane = self() & 31, row = self() >> 5;
    if (row >= rows) return;
    keys = as<float4>(done.keys[row] + own.key)[lane];
    if (lane < Columns / 4) rises = as<float4>(done.rises[row] + own.value)[lane];
    if (!lane) stays = done.stays[row][own.head];
  }
};

// Brings the rows that stayed into a chat's state, which the hall has as it was before them.
template <class Steps>
__device__ __forceinline__ void bring_in(Steps& in, Held& state, const Stayed& what, int rows) {
  const int lane = self() & 31, row = self() >> 5;
  if (row < rows) {
    in.keys[row][apart(lane)] = what.keys;
    if (lane < Steps::Columns / 4) in.values[row][lane] = what.rises;
    if (!lane) in.gates[row].x = what.stays;
  }
  __syncthreads();
  const Place place;
  float s[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) s[j] = place.of(state, j);
#pragma unroll 1
  for (int r = 0; r < rows; ++r) take_in(s, in.keys[r][place.eights], in.keys[r][place.eights + Wide / 8], place.of(in.values[r]), in.gates[r].x);
#pragma unroll
  for (int j = 0; j < 8; ++j) place.of(state, j) = s[j];
  __syncthreads();
}

// A block that has a part of the states: brings in what stayed of the chats' last rounds, waits for this launch's queries, keys and values,
// takes each chat's rows one after the other, and gives what the last matrix takes of its columns.
template <int Eights>
__device__ __forceinline__ void bear(const Round& a, Steps<Eights>& in, const Now& now, int part) {
  constexpr int Columns = 16 * Sides;
  const int t = self(), lane = t & 31, row = t >> 5, count = a.chats.count;
  const Part<Columns> own(part);
  if (t < 2 * Sides * Most) *reinterpret_cast<uint4*>(now.old.output[t / (2 * Sides)] + own.value + t % (2 * Sides) * 8) = {};
  else if (t < 3 * Sides * Most) *reinterpret_cast<uint4*>(now.old.squares[t / Sides - 2 * Most][own.head] + own.first / 4 + t % Sides * 4) = {};
  const float norm = lane < Columns ? __half2float(a.norm[own.first + lane]) : 0.f;
  // Four chats at a time, those that come first last: with their states the rows go on.
  if (t < count) in.was[t] = a.pending_of(t);
#pragma unroll 1
  for (int begin = (count - 1) / Kept * Kept; begin >= 0; begin -= Kept) {
    const int end = min(begin + Kept, count);
    {
      float4 low[Kept]{}, high[Kept]{};
#pragma unroll
      for (int i = 0; i < Kept; ++i)
        if (begin + i < end) low[i] = own.of(a.state_of(begin + i))[0], high[i] = own.of(a.state_of(begin + i))[1];
#pragma unroll
      for (int i = 0; i < Kept; ++i)
        if (begin + i < end) own.of(in.state[i], 0) = low[i], own.of(in.state[i], 1) = high[i];
    }
    __syncthreads();
    const auto stayed = [&](int chat) {
      const Pending was(in.was[chat]);
      return Stayed(a.tapes_of(chat)[was.tape], was.fresh ? 0 : was.rows, own);
    };
    Stayed next = stayed(begin);
#pragma unroll 1
    for (int chat = begin; chat < end; ++chat) {
      const Stayed what = next;
      if (chat + 1 < end) next = stayed(chat + 1);
      const Pending was(in.was[chat]);
      if (was.fresh || !was.rows) continue;
      Held& state = in.state[chat - begin];
      bring_in(in, state, what, was.rows);
      own.of(a.state_of(chat))[0] = own.of(state, 0), own.of(a.state_of(chat))[1] = own.of(state, 1);
    }
  }
  const auto tape_of = [&](int chat) -> Tape& { return a.tapes_of(chat)[1 - Pending(in.was[chat]).tape]; };
  first_sign(now.own.mixed[part % a.rows] + 2 * Keys + own.value);
  if (row < a.rows) {
    uint4 q, k;
    unsigned v = 1, comes = 1, stays = 1;
    // The values come last: only these are asked for again and again while the memory is busy.
    await([&] {
      if (lane < Columns) v = look(now.own.mixed[row] + 2 * Keys + own.value + lane);
      return there(v);
    }, a.state);
    await([&] {
      q = look4(now.own.mixed[row] + own.key + 4 * lane), k = look4(now.own.mixed[row] + Keys + own.key + 4 * lane);
      if (!lane) comes = look(now.own.gates[0][row] + own.head), stays = look(now.own.gates[1][row] + own.head);
      return there(q) && there(k) && there(comes) && there(stays);
    }, a.state);
    float4 queries = floats(q), keys = floats(k);
    queries = times(queries, rsqrtf(squares(queries) + 1e-6f)), keys = times(keys, rsqrtf(squares(keys) + 1e-6f));
    in.queries[row][apart(lane)] = queries, in.keys[row][apart(lane)] = keys;
    if (lane < Columns) reinterpret_cast<float*>(in.values[row])[lane] = __uint_as_float(v);
    if (!lane) in.gates[row] = make_float2(__uint_as_float(stays), __uint_as_float(comes));
    const int chat = a.chats.chat(row);
    Tape& tape = tape_of(chat);
    if (own.value % (2 * Wide) == 0) reinterpret_cast<float4*>(tape.keys[row - a.chats.first(chat)] + own.key)[lane] = keys;
    if (own.first == 0 && !lane) tape.stays[row - a.chats.first(chat)][own.head] = __uint_as_float(stays);
  }
  __syncthreads();
  const Place place;
  const int ones = place.eights, twos = ones + Wide / 8;
#pragma unroll 1
  for (int chat = 0; chat < count; ++chat) {
    Held& state = in.state[chat % Kept];
    if (chat >= Kept) __syncthreads();
    float s[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) s[j] = place.of(state, j);
    float4 low{}, high{};  // of the chat that comes into this one's place
    if (chat + Kept < count) low = own.of(a.state_of(chat + Kept))[0], high = own.of(a.state_of(chat + Kept))[1];
    const auto over_keys = [&](float4 x, float4 y) {
      return fmaf(s[3], x.w, fmaf(s[2], x.z, fmaf(s[1], x.y, s[0] * x.x))) + fmaf(s[7], y.w, fmaf(s[6], y.z, fmaf(s[5], y.y, s[4] * y.x)));
    };
    const int first = a.chats.first(chat), end = a.chats.first(chat + 1);
    Tape& tape = tape_of(chat);
    float4 k = in.keys[first][ones], l = in.keys[first][twos];
    float sum = over_keys(k, l);
#pragma unroll
    for (int far = 1; far < 16; far *= 2) sum += __shfl_xor_sync(~0u, sum, far);
#pragma unroll 1
    for (int r = first; r < end; ++r) {
      const int then = min(r + 1, Rows * Eights - 1);
      const float4 m = in.keys[then][ones], n = in.keys[then][twos], q = in.queries[r][ones], p = in.queries[r][twos];
      const float2 gate = in.gates[r];
      const float rise = fmaf(-gate.x, sum, place.of(in.values[r])) * gate.y;
      take_in(s, k, l, rise, gate.x);
      // What this row's query finds, and in the same turn what the next row's key does.
      float found = over_keys(q, p);
      sum = over_keys(m, n);
#pragma unroll
      for (int far = 1; far < 16; far *= 2) sum += __shfl_xor_sync(~0u, sum, far), found += __shfl_xor_sync(~0u, found, far);
      if (!place.eights) place.of(in.found[r]) = found * rsqrtf(float(Wide)), tape.rises[r - first][own.value + place.column] = rise;
      k = m, l = n;
    }
    if (chat + Kept < count) {
      __syncthreads();
      own.of(state, 0) = low, own.of(state, 1) = high;
    }
  }
  __syncthreads();
  if (row >= a.rows) return;
  if (lane < Columns / 4) {
    const float4 v = in.found[row][lane];
    tell(&now.own.squares[row][own.head][own.first / 4 + lane], shown(dot(v, v)));
  }
  unsigned square, open = 1;
  await([&] {
    square = look(now.own.squares[row][own.head] + lane);
    if (lane < Columns) open = look(now.own.opened[row] + own.value + lane);
    return there(square) && there(open);
  }, a.state);
  const float size = rsqrtf(warp_sum(__uint_as_float(square)) / Wide + 1e-6f);
  if (lane < Columns) in.done[row][lane] = __float2half_rn(reinterpret_cast<const float*>(in.found[row])[lane] * size * norm * __uint_as_float(open));
  __syncwarp();
  if (lane < Columns / 8) tell(now.own.output[row] + own.value + lane * 8, shown(reinterpret_cast<const uint4*>(in.done[row])[lane]));
}

template <int Eights>
struct Hall {
  union {
    Carrying<Eights> carrying;
    Steps<Eights> steps;
    Last<Eights> last;
    mixer::Hall<Eights> mixing[Sides];
  };
  int number;
};

// What a block does for the layer, until it has a number that belongs to the mixer behind it. It comes with the first number that it has taken: those of the
// carriers are the first, for whoever comes late has time where the states are. Then the blocks take parts by number, two at a time: those of the last matrix and
// those of the mixer. A part waits only for lower numbers, here or on another card: so nobody waits for ever. `Crewed`: how many blocks the layer has.
constexpr int Blocks = Crew / Sides;
template <int Crewed, int Eights, class Given, class Next, class Take>
__device__ __forceinline__ mixer::Number layer(const Round& a, const Given& given, const Next& next, Hall<Eights>& hall, const Now& now, int role, const Take& take) {
  constexpr int Carrying = Loads<Crewed>, Bearing = Carrying + Bearers, Base = Bearing + mixer::Outs / Sides;
  static_assert(Crewed >= Bearers);  // whoever bears waits for all that the carriers do
  unsigned number = 0;
  const auto ask = [&] {
    if (!self()) number = take();
  };
  const auto turn = [&] {
    __syncthreads();
    if (!self()) hall.number = number;
    __syncthreads();
    return hall.number;
  };
#pragma unroll 1
  for (int at = role;; at = turn()) {
    if (at < Carrying) carry<Crewed>(a, given, hall.carrying, now, Parts<Crewed>::of(at * Sides + side()), ask);
    else if (at < Bearing) bear(a, hall.steps, now, at - Carrying), ask();
    else if (at < Base) last(next, a.last, now.own.output, hall.last, (at - Bearing) * Sides + side(), ask);
    else return {at, Base};
  }
}

}  // namespace honeypot::qwen::delta
