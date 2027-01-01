// SPDX-License-Identifier: Apache-2.0
// The words of a round's rows over the four cards' quarters: argmax(score), or argmax(score / T + noise) for a sampled request, lowest
// number on a tie, and how many guesses they confirm. The draw and the exchange are those of PLI Labs' twelve-card build
// e1bc3acc3a2a355b, v41dk23_ops/{accept.cu,pick.cuh}. The scores are the full head's to the last bit, but hardly any of them is made.
//
// spark_scan has a score of every word in five bits, and says how far it can miss (`miss` times the length of the row). So:
//   1. The best few-bit word of every row gets its full score. The four cards tell each other these, and the best of them is one that
//      somebody has for certain. MEASURED on six real rows: by its own best alone a card would keep up to 14,500 words open, by the best
//      of all four 19 to 827.
//   2. A word that could still reach it, few-bit score plus bound, gets its full score too. All others cannot win.
//   3. The four cards tell each other what they have now.
// Score / T + noise never falls when the score rises, in FP32 too, so the bound holds for a sampled word as well. Many open words only take
// longer; there is no limit at which something else would have to be done.
//
// 160 blocks stay on the card, two on a processor. Each of the first 16 a row looks at 2,048 words. Who comes last does what comes once.
#include "../common/count.cuh"
#include "../common/door.hpp"
#include "../include/draft_doors.h"
#include "few.cuh"
#include "spark_pick.cuh"

namespace {
using namespace honeypot;
constexpr int Rows = 6, Words = few::Words, Inputs = few::Inputs, Crew = 160, Threads = 256, Warps = Threads / 32;
constexpr int Each = 8, Chunk = Threads * Each, Chunks = (Words + Chunk - 1) / Chunk;  // a thread's words, a block's
constexpr int Slice = Inputs / Chunks;                                                 // the inputs of its row that a block puts in order
constexpr int Nobody = 0x7fffffff;
constexpr unsigned Fault = 24;  // of a wait that does not end
static_assert(Rows * Chunks <= Crew && Rows <= Warps && Chunks <= 32 && Slice % 8 == 0 && Words % Each == 0);

struct Counts {
  unsigned looked, told, listed, open, done;
};
struct alignas(16) Line {
  float value;
  int id;
  float length;  // of the row; in `found` its square, a chunk's part of it
};
struct Room {
  Line found[Rows][Chunks], sure[Rows];
  unsigned long long best[Rows];
  half ordered[Rows][Inputs];         // a row as the full head has its words
  unsigned open[Rows * Words];        // row << 16 | word
};
static_assert(sizeof(Room) == 838800 && offsetof(Room, ordered) % 16 == 0);
// The two exchanges have a box each, so that each is used once a launch.
struct Mail {
  dk::PickBox box;
  char rest[1280 - sizeof(dk::PickBox)];
};

template <class T>
__device__ __forceinline__ T* at(const void* p) {
  return static_cast<T*>(const_cast<void*>(p));
}

// A value and its word as one number: the larger value first, then the lower word.
__device__ __forceinline__ unsigned long long as_key(Best b) {
  const int bits = __float_as_int(__fadd_rn(b.value, 0.f));  // no -0
  return static_cast<unsigned long long>(bits < 0 ? ~unsigned(bits) : unsigned(bits) | 0x80000000u) << 32 | ~unsigned(b.id);
}
__device__ __forceinline__ Best of_key(unsigned long long key) {
  const unsigned order = key >> 32;
  return {__uint_as_float(order & 0x80000000u ? order & 0x7fffffffu : ~order), int(~unsigned(key))};
}

// The full score of a word for a row, by a warp: the additions of spark_logits in their order, rounded once to a half. A chain goes from lane
// to lane, for no addition of it can be made before the one ahead of it. Only the additions wait: the product of two halves is exact, so a
// sum of products is what the sum of fused steps is.
__device__ __forceinline__ float full(const half* row, const half* word) {
  const int lane = threadIdx.x & 31;
  const uint4 *x = reinterpret_cast<const uint4*>(row) + lane, *w = reinterpret_cast<const uint4*>(word) + lane;
  float sum = 0.f;
#pragma unroll 1
  for (int h = 0; h < few::Halves; ++h) {
    uint4 a[few::Loads], b[few::Loads];
#pragma unroll
    for (int i = 0; i < few::Loads; ++i) a[i] = x[(h * few::Loads + i) * 32], b[i] = __ldcs(w + (h * few::Loads + i) * 32);
    float2 products[few::Loads][4];
#pragma unroll
    for (int i = 0; i < few::Loads; ++i)
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 p = __half22float2(reinterpret_cast<const half2*>(&a[i])[j]), q = __half22float2(reinterpret_cast<const half2*>(&b[i])[j]);
        products[i][j] = {__fmul_rn(p.x, q.x), __fmul_rn(p.y, q.y)};
      }
#pragma unroll 1
    for (int turn = 0; turn < 4; ++turn) {
      if (turn == lane / few::Chains)
#pragma unroll
        for (int i = 0; i < few::Loads; ++i)
#pragma unroll
          for (int j = 0; j < 4; ++j) sum = __fadd_rn(sum, products[i][j].x), sum = __fadd_rn(sum, products[i][j].y);
      sum = __shfl_sync(~0u, sum, turn * few::Chains + lane % few::Chains);
    }
  }
  float all = __shfl_sync(~0u, sum, 0);
#pragma unroll
  for (int i = 1; i < few::Chains; ++i) all = __fadd_rn(all, __shfl_sync(~0u, sum, i));
  return __half2float(__float2half_rn(all));
}

// How a row draws its word.
struct Draw {
  float temperature;
  uint32_t seed;
  template <class T>
  __device__ __forceinline__ Draw(const T& a, int row)
      : temperature(*at<float>(a.temperature)), seed(temperature > 0.f ? row_seed(*at<int64_t>(a.key), at<int64_t>(a.positions)[row] + 1) : 0u) {}
  __device__ __forceinline__ float noise(int id) const { return temperature > 0.f ? keyed_noise(seed, uint32_t(id)) : 0.f; }
  __device__ __forceinline__ float value(float score, float noise) const { return temperature > 0.f ? __fadd_rn(score / temperature, noise) : score; }
};

// The four mails are neighbours in the door's struct, which lies in the launch's constants: an array of them here would lie in local memory.
struct Boxes {
  void* const* mail;
  int which;
  __device__ __forceinline__ dk::PickBox* operator[](int card) const { return &static_cast<Mail*>(mail[card])[which].box; }
};
static_assert(offsetof(draft_spark_sift_t, mail3) == offsetof(draft_spark_sift_t, mail0) + 3 * sizeof(void*));
static_assert(offsetof(draft_spark_sift_confirm_t, mail3) == offsetof(draft_spark_sift_confirm_t, mail0) + 3 * sizeof(void*));
template <class T>
__device__ __forceinline__ void tell(const T& a, int which, Best* part) {
  uint64_t end = 0;
  unsigned looks = 0;
  exchange(Boxes{&a.mail0, which}, a.rank, part, a.rows, [&] {  // whether to look again
    if (++looks & 63) return true;
    uint64_t now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    if (!end) end = now + honeypot::Patience;
    if (now <= end) return true;
    atomicCAS(static_cast<unsigned*>(a.status), 0u, Fault);
    return false;
  });
}

// By the block that has looked last, a warp for a row: the best few-bit word, in full, and the best of the four cards' of these.
template <class T>
__device__ __forceinline__ void agree(const T& a, Room& room, Best* part, float* length) {
  const int t = threadIdx.x, lane = t & 31, row = t >> 5;
  if (row < a.rows) {
    Line line{-INFINITY, Nobody, 0.f};
    if (lane < Chunks) {
      const float4 v = __ldcg(reinterpret_cast<const float4*>(&room.found[row][lane]));
      line = {v.x, __float_as_int(v.y), v.z};
    }
    Best best = warp_best({line.value, line.id});
    float square = line.length;
#pragma unroll
    for (int d = 16; d; d /= 2) square += __shfl_xor_sync(~0u, square, d);
    const bool some = best.id != Nobody;
    const float score = full(room.ordered[row], at<half>(a.words) + size_t(some ? best.id - a.rank * Words : 0) * Inputs);
    const Draw draw(a, row);
    best = better({-INFINITY, Nobody}, {some ? draw.value(score, draw.noise(best.id)) : -INFINITY, best.id});
    if (!lane) part[row] = best, length[row] = sqrtf(square) * (1.f + 1.f / 512);
  }
  __syncthreads();
  tell(a, 0, part);
  __syncthreads();
  if (t < a.rows) {
    *reinterpret_cast<float4*>(&room.sure[t]) = make_float4(part[t].value, __int_as_float(part[t].id), length[t], 0.f);
    room.best[t] = as_key(part[t]);
  }
  __syncthreads();
}

template <bool Confirm, class T>
__global__ void __launch_bounds__(Threads, 2) sift_kernel(const __grid_constant__ T a) {
  __shared__ Best part[Warps];
  __shared__ float squares[Warps];
  __shared__ bool last;
  __shared__ int kept_n;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  Counts& counts = *at<Counts>(a.counts);
  Room& room = *at<Room>(a.room);
  const int first_id = a.rank * Words, lookers = a.rows * Chunks;

  if (blockIdx.x < lookers) {
    const int row = blockIdx.x / Chunks, chunk = blockIdx.x % Chunks, first = chunk * Chunk + t * Each;
    const bool there = first < Words;
    const Draw draw(a, row);
    float score[Each], noise[Each], miss[Each];
    {
      const uint4 s = there ? *reinterpret_cast<const uint4*>(at<half>(a.rough) + row * Words + first) : make_uint4(0, 0, 0, 0);
      float4 m[2] = {};
      if (there) m[0] = __ldg(reinterpret_cast<const float4*>(at<float>(a.miss) + first)), m[1] = __ldg(reinterpret_cast<const float4*>(at<float>(a.miss) + first) + 1);
#pragma unroll
      for (int i = 0; i < Each; ++i) score[i] = __half2float(reinterpret_cast<const half*>(&s)[i]), miss[i] = reinterpret_cast<const float*>(m)[i], noise[i] = draw.noise(first_id + first + i);
    }
    Best best{-INFINITY, Nobody};
    if (there)
#pragma unroll
      for (int i = 0; i < Each; ++i) best = better(best, {draw.value(score[i], noise[i]), first_id + first + i});
    float square = 0.f;
    if (t < Slice / 8) {
      const int input = chunk * Slice + 8 * t;
      const uint4 x = *reinterpret_cast<const uint4*>(at<half>(a.input) + few::woven(row, input));
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const half v = reinterpret_cast<const half*>(&x)[i];
        room.ordered[row][few::chained(input + i)] = v;
        square += __half2float(v) * __half2float(v);
      }
    }
    best = warp_best(best);
#pragma unroll
    for (int d = 16; d; d /= 2) square += __shfl_xor_sync(~0u, square, d);
    if (!lane) part[warp] = best, squares[warp] = square;
    __syncthreads();
    if (!t) {
#pragma unroll
      for (int i = 1; i < Warps; ++i) best = better(best, part[i]), square += squares[i];
      *reinterpret_cast<float4*>(&room.found[row][chunk]) = make_float4(best.value, __int_as_float(best.id), square, 0.f);
    }
    __syncthreads();
    if (!t) last = count_up(&counts.looked) == unsigned(lookers) - 1;
    __syncthreads();
    if (last) {
      agree(a, room, part, squares);
      if (!t) add_after(&counts.told);
    } else if (!t)
      until(&counts.told, 1, a.status, Fault);
    __syncthreads();

    const float4 sure = __ldcg(reinterpret_cast<const float4*>(&room.sure[row]));
    unsigned mine = 0;
    if (there)
#pragma unroll
      for (int i = 0; i < Each; ++i) {
        // Both scores are rounded to halves, each by 2^-11 of itself at most.
        const float most = score[i] + (sure.z * miss[i] + fabsf(score[i]) * (1.f / 1024) + 1e-6f);
        mine |= unsigned(draw.value(most, noise[i]) >= sure.x) << i;
      }
    int before[Each], total = 0;
#pragma unroll
    for (int i = 0; i < Each; ++i) {
      const unsigned who = __ballot_sync(~0u, mine >> i & 1);
      before[i] = total + __popc(who & ((1u << lane) - 1)), total += __popc(who);
    }
    if (total) {
      const unsigned from = __shfl_sync(~0u, lane ? 0u : atomicAdd(&counts.open, unsigned(total)), 0);
#pragma unroll
      for (int i = 0; i < Each; ++i)
        if (mine >> i & 1) room.open[from + before[i]] = unsigned(row) << 16 | unsigned(first + i);
    }
    __syncthreads();
    if (!t) add_after(&counts.listed);
  }

  // The open words, one for a warp at a time, the first 160 to a block each.
  if (!t) until(&counts.listed, lookers, a.status, Fault);
  __syncthreads();
  const int open = __ldcg(&counts.open);
#pragma unroll 1
  for (int i = blockIdx.x + Crew * warp; i < open; i += Crew * Warps) {
    const unsigned entry = __ldcg(&room.open[i]);
    const int row = entry >> 16, word = entry & 0xffff;
    const float score = full(room.ordered[row], at<half>(a.words) + size_t(word) * Inputs);
    if (!lane) {
      const Draw draw(a, row);
      const float value = draw.value(score, draw.noise(first_id + word));
      if (value == value) atomicMax(&room.best[row], as_key({value, first_id + word}));
    }
  }
  __syncthreads();
  if (!t) last = count_up(&counts.done) == Crew - 1;
  __syncthreads();
  if (!last) return;

  if (t < a.rows) part[t] = of_key(__ldcg(&room.best[t]));
  __syncthreads();
  tell(a, 1, part);
  __syncthreads();
  if (!t) {
    int kept = 0;
    bool same = true;
#pragma unroll 1
    for (int r = 0; r < a.rows; ++r) {
      at<int64_t>(a.tokens)[r] = same ? part[r].id : -1;
      if (r + 1 < a.rows) same = same && at<int>(a.drafts)[r + 1] == part[r].id, kept += same;
    }
    kept_n = kept + 1;
    *at<int>(a.kept) = kept + 1;
  }
  if constexpr (Confirm) {
    __syncthreads();
    const int n = kept_n;
    const int* const m = at<int>(a.meta);
    const uint64_t* const ids = at<uint64_t>(a.tokens);
    if (t < 14) at<int>(a.report)[t] = t < 2 ? m[t + 4] : t == 2 ? n : t < 3 + n ? int(ids[t - 3]) : -1;
    if (t < 8) at<int>(a.following)[t] = t == 1 ? m[1] + m[7] - a.rows + n : t == 7 ? 5 : m[t];
    if (t < 5) at<int>(a.noise)[t] = t ? 128799 : int(ids[n - 1]);
    if (a.ctx_kept) {
      const int first = m[1];
      if (!t) *at<int>(a.ctx_kept) = m[7] - a.rows + n;
      if (t < 66) at<int>(a.ctx_arrived)[t] = 0;
      const int r = t / 32, k = t % 32;
      if (r < a.rows) {
        if (!k) at<uint64_t>(a.ctx_positions)[r] = uint64_t(first + r);
        double theta = double(first + r) * exp2(-0.4152410118609203 * double(k));
        constexpr double quarter = 1.57079632679489661923;
        double q = nearbyint(theta / quarter);
        double z = theta - q * quarter, z2 = z * z;
        double x = 1., y = 1.;
#pragma unroll
        for (int i = 12; i >= 2; i -= 2) {
          x = 1. - z2 * x / (i * (i + 1));
          y = 1. - z2 * y / (i * (i - 1));
        }
        x *= z;
        double s = (int(q) & 1) ? y : x, c = (int(q) & 1) ? -x : y;
        if (int(q) & 2) { s = -s; c = -c; }
        at<float>(a.ctx_angles)[64 * r + k] = float(c);
        at<float>(a.ctx_angles)[64 * r + 32 + k] = float(s);
      }
    }
  }
}

// Multi-chat sift + confirm + context stamp for 2..=4 chats (total rows <= 8) in one 160-block cooperative launch.
constexpr int RowsMany = 8;
static_assert(RowsMany * Chunks <= Crew && RowsMany <= Warps);
static_assert(offsetof(draft_spark_sift_confirm_many_t, mail3) == offsetof(draft_spark_sift_confirm_many_t, mail0) + 3 * sizeof(void*));

struct RoomMany {
  Line found[RowsMany][Chunks], sure[RowsMany];
  unsigned long long best[RowsMany];
  half ordered[RowsMany][Inputs];
  unsigned open[RowsMany * Words];
};
static_assert(sizeof(RoomMany) == 1118400 && offsetof(RoomMany, ordered) % 16 == 0);

struct DrawMany {
  float temperature;
  uint32_t seed;
  __device__ __forceinline__ DrawMany(const draft_spark_sift_confirm_many_t& a, int row) {
    const int c = row < a.rows0 ? 0
                  : row < a.rows0 + a.rows1 ? 1
                  : row < a.rows0 + a.rows1 + a.rows2 ? 2
                                                      : 3;
    const int local = row - (c == 0 ? 0 : c == 1 ? a.rows0 : c == 2 ? a.rows0 + a.rows1 : a.rows0 + a.rows1 + a.rows2);
    const int* const ctrl = at<int>(c == 0 ? a.control0 : c == 1 ? a.control1 : c == 2 ? a.control2 : a.control3);
    const int64_t* const pos = at<int64_t>(c == 0 ? a.positions0 : c == 1 ? a.positions1 : c == 2 ? a.positions2 : a.positions3);
    temperature = *reinterpret_cast<const float*>(ctrl + 4);
    seed = temperature > 0.f ? row_seed(*reinterpret_cast<const int64_t*>(ctrl + 2), pos[local] + 1) : 0u;
  }
  __device__ __forceinline__ float noise(int id) const { return temperature > 0.f ? keyed_noise(seed, uint32_t(id)) : 0.f; }
  __device__ __forceinline__ float value(float score, float noise) const { return temperature > 0.f ? __fadd_rn(score / temperature, noise) : score; }
};

__device__ __forceinline__ void agree_many(const draft_spark_sift_confirm_many_t& a, RoomMany& room, Best* part, float* length) {
  const int t = threadIdx.x, lane = t & 31, row = t >> 5;
  if (row < a.rows) {
    Line line{-INFINITY, Nobody, 0.f};
    if (lane < Chunks) {
      const float4 v = __ldcg(reinterpret_cast<const float4*>(&room.found[row][lane]));
      line = {v.x, __float_as_int(v.y), v.z};
    }
    Best best = warp_best({line.value, line.id});
    float square = line.length;
#pragma unroll
    for (int d = 16; d; d /= 2) square += __shfl_xor_sync(~0u, square, d);
    const bool some = best.id != Nobody;
    const float score = full(room.ordered[row], at<half>(a.words) + size_t(some ? best.id - a.rank * Words : 0) * Inputs);
    const DrawMany draw(a, row);
    best = better({-INFINITY, Nobody}, {some ? draw.value(score, draw.noise(best.id)) : -INFINITY, best.id});
    if (!lane) part[row] = best, length[row] = sqrtf(square) * (1.f + 1.f / 512);
  }
  __syncthreads();
  tell(a, 0, part);
  __syncthreads();
  if (t < a.rows) {
    *reinterpret_cast<float4*>(&room.sure[t]) = make_float4(part[t].value, __int_as_float(part[t].id), length[t], 0.f);
    room.best[t] = as_key(part[t]);
  }
  __syncthreads();
}

__global__ void __launch_bounds__(Threads, 2) sift_confirm_many_kernel(const __grid_constant__ draft_spark_sift_confirm_many_t a) {
  __shared__ Best part[Warps];
  __shared__ float squares[Warps];
  __shared__ bool last;
  __shared__ int kept_n;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  Counts& counts = *reinterpret_cast<Counts*>(at<unsigned>(a.control0) + 11);
  RoomMany& room = *at<RoomMany>(a.room);
  const int first_id = a.rank * Words, lookers = a.rows * Chunks;

  if (blockIdx.x < lookers) {
    const int row = blockIdx.x / Chunks, chunk = blockIdx.x % Chunks, first = chunk * Chunk + t * Each;
    const bool there = first < Words;
    const DrawMany draw(a, row);
    float score[Each], noise[Each], miss[Each];
    {
      const uint4 s = there ? *reinterpret_cast<const uint4*>(at<half>(a.rough) + row * Words + first) : make_uint4(0, 0, 0, 0);
      float4 m[2] = {};
      if (there) m[0] = __ldg(reinterpret_cast<const float4*>(at<float>(a.miss) + first)), m[1] = __ldg(reinterpret_cast<const float4*>(at<float>(a.miss) + first) + 1);
#pragma unroll
      for (int i = 0; i < Each; ++i)
        score[i] = __half2float(reinterpret_cast<const half*>(&s)[i]), miss[i] = reinterpret_cast<const float*>(m)[i], noise[i] = draw.noise(first_id + first + i);
    }
    Best best{-INFINITY, Nobody};
    if (there)
#pragma unroll
      for (int i = 0; i < Each; ++i) best = better(best, {draw.value(score[i], noise[i]), first_id + first + i});
    float square = 0.f;
    if (t < Slice / 8) {
      const int input = chunk * Slice + 8 * t;
      const uint4 x = *reinterpret_cast<const uint4*>(at<half>(a.input) + few::woven(row, input));
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const half v = reinterpret_cast<const half*>(&x)[i];
        room.ordered[row][few::chained(input + i)] = v;
        square += __half2float(v) * __half2float(v);
      }
    }
    best = warp_best(best);
#pragma unroll
    for (int d = 16; d; d /= 2) square += __shfl_xor_sync(~0u, square, d);
    if (!lane) part[warp] = best, squares[warp] = square;
    __syncthreads();
    if (!t) {
#pragma unroll
      for (int i = 1; i < Warps; ++i) best = better(best, part[i]), square += squares[i];
      *reinterpret_cast<float4*>(&room.found[row][chunk]) = make_float4(best.value, __int_as_float(best.id), square, 0.f);
    }
    __syncthreads();
    if (!t) last = count_up(&counts.looked) == unsigned(lookers) - 1;
    __syncthreads();
    if (last) {
      agree_many(a, room, part, squares);
      if (!t) add_after(&counts.told);
    } else if (!t)
      until(&counts.told, 1, a.status, Fault);
    __syncthreads();

    const float4 sure = __ldcg(reinterpret_cast<const float4*>(&room.sure[row]));
    unsigned mine = 0;
    if (there)
#pragma unroll
      for (int i = 0; i < Each; ++i) {
        const float most = score[i] + (sure.z * miss[i] + fabsf(score[i]) * (1.f / 1024) + 1e-6f);
        mine |= unsigned(draw.value(most, noise[i]) >= sure.x) << i;
      }
    int before[Each], total = 0;
#pragma unroll
    for (int i = 0; i < Each; ++i) {
      const unsigned who = __ballot_sync(~0u, mine >> i & 1);
      before[i] = total + __popc(who & ((1u << lane) - 1)), total += __popc(who);
    }
    if (total) {
      const unsigned from = __shfl_sync(~0u, lane ? 0u : atomicAdd(&counts.open, unsigned(total)), 0);
#pragma unroll
      for (int i = 0; i < Each; ++i)
        if (mine >> i & 1) room.open[from + before[i]] = unsigned(row) << 16 | unsigned(first + i);
    }
    __syncthreads();
    if (!t) add_after(&counts.listed);
  }

  if (!t) until(&counts.listed, lookers, a.status, Fault);
  __syncthreads();
  const int open = __ldcg(&counts.open);
#pragma unroll 1
  for (int i = blockIdx.x + Crew * warp; i < open; i += Crew * Warps) {
    const unsigned entry = __ldcg(&room.open[i]);
    const int row = entry >> 16, word = entry & 0xffff;
    const float score = full(room.ordered[row], at<half>(a.words) + size_t(word) * Inputs);
    if (!lane) {
      const DrawMany draw(a, row);
      const float value = draw.value(score, draw.noise(first_id + word));
      if (value == value) atomicMax(&room.best[row], as_key({value, first_id + word}));
    }
  }
  __syncthreads();
  if (!t) last = count_up(&counts.done) == Crew - 1;
  __syncthreads();
  if (!last) return;

  if (t < a.rows) part[t] = of_key(__ldcg(&room.best[t]));
  __syncthreads();
  tell(a, 1, part);
  __syncthreads();

  // Confirm + context-stamp each chat sequentially in this single last block.
  if (t < 3) at<int>(a.ctx_arrived)[t] = 0;
  int off = 0;
#pragma unroll 1
  for (int c = 0; c < a.chats; ++c) {
    const int rc = c == 0 ? a.rows0 : c == 1 ? a.rows1 : c == 2 ? a.rows2 : a.rows3;
    int64_t* const toks = at<int64_t>(c == 0 ? a.tokens0 : c == 1 ? a.tokens1 : c == 2 ? a.tokens2 : a.tokens3);
    int* const kp = at<int>(c == 0 ? a.kept0 : c == 1 ? a.kept1 : c == 2 ? a.kept2 : a.kept3);
    const int* const m = at<int>(c == 0 ? a.meta0 : c == 1 ? a.meta1 : c == 2 ? a.meta2 : a.meta3);
    int* const rep = at<int>(c == 0 ? a.report0 : c == 1 ? a.report1 : c == 2 ? a.report2 : a.report3);
    int* const fol = at<int>(c == 0 ? a.following0 : c == 1 ? a.following1 : c == 2 ? a.following2 : a.following3);
    int* const nse = at<int>(c == 0 ? a.noise0 : c == 1 ? a.noise1 : c == 2 ? a.noise2 : a.noise3);
    int* const ckp = at<int>(c == 0 ? a.ctx_kept0 : c == 1 ? a.ctx_kept1 : c == 2 ? a.ctx_kept2 : a.ctx_kept3);
    uint64_t* const cpos = at<uint64_t>(c == 0 ? a.ctx_positions0 : c == 1 ? a.ctx_positions1 : c == 2 ? a.ctx_positions2 : a.ctx_positions3);
    float* const cang = at<float>(c == 0 ? a.ctx_angles0 : c == 1 ? a.ctx_angles1 : c == 2 ? a.ctx_angles2 : a.ctx_angles3);
    if (!t) {
      int kept = 0;
      bool same = true;
#pragma unroll 1
      for (int r = 0; r < rc; ++r) {
        toks[r] = same ? part[off + r].id : -1;
        if (r + 1 < rc) same = same && at<int>(a.drafts)[off + r + 1] == part[off + r].id, kept += same;
      }
      kept_n = kept + 1;
      *kp = kept + 1;
      *ckp = m[7] - rc + kept_n;
    }
    __syncthreads();
    const int n = kept_n;
    const uint64_t* const ids = reinterpret_cast<const uint64_t*>(toks);
    if (t < 14) rep[t] = t < 2 ? m[t + 4] : t == 2 ? n : t < 3 + n ? int(ids[t - 3]) : -1;
    if (t < 8) fol[t] = t == 1 ? m[1] + m[7] - rc + n : t == 7 ? 5 : m[t];
    if (t < 5) nse[t] = t ? 128799 : int(ids[n - 1]);
    const int first = m[1];
    const int r = t / 32, k = t % 32;
    if (r < rc) {
      if (!k) cpos[r] = uint64_t(first + r);
      const double theta = double(first + r) * exp2(-0.4152410118609203 * double(k));
      constexpr double quarter = 1.57079632679489661923;
      const double q = nearbyint(theta / quarter);
      const double z = theta - q * quarter, z2 = z * z;
      double x = 1., y = 1.;
#pragma unroll
      for (int i = 12; i >= 2; i -= 2) {
        x = 1. - z2 * x / (i * (i + 1));
        y = 1. - z2 * y / (i * (i - 1));
      }
      x *= z;
      double s = (int(q) & 1) ? y : x, cv = (int(q) & 1) ? -x : y;
      if (int(q) & 2) { s = -s; cv = -cv; }
      cang[64 * r + k] = float(cv);
      cang[64 * r + 32 + k] = float(s);
    }
    __syncthreads();
    off += rc;
  }
  if (t < 5) (at<unsigned>(a.control0) + 11)[t] = 0u;
}

Kernels brought(sift_kernel<false, draft_spark_sift_t>, sift_kernel<true, draft_spark_sift_confirm_t>, sift_confirm_many_kernel);
}  // namespace

int32_t draft_spark_sift(const draft_spark_sift_t* d, void* queue) {
  return honeypot::launch_together(__func__, sift_kernel<false, draft_spark_sift_t>, Crew, Threads, *d, queue);
}

int32_t draft_spark_sift_confirm(const draft_spark_sift_confirm_t* d, void* queue) {
  const bool stamp = bool(d->ctx_kept);
  if (stamp != bool(d->ctx_positions) || stamp != bool(d->ctx_angles) || stamp != bool(d->ctx_arrived))
    return honeypot::refuse(__func__, "supply all four context-stamp outputs or none");
  return honeypot::launch_together(__func__, sift_kernel<true, draft_spark_sift_confirm_t>, Crew, Threads, *d, queue);
}

int32_t draft_spark_sift_confirm_many(const draft_spark_sift_confirm_many_t* d, void* queue) {
  if (d->chats < 2 || d->chats > 4 || d->rows < d->chats || d->rows > RowsMany)
    return honeypot::refuse(__func__, "invalid chats or total rows");
  const int rs[4] = {d->rows0, d->rows1, d->rows2, d->rows3};
  const void* cs[4] = {d->control0, d->control1, d->control2, d->control3};
  const void* ps[4] = {d->positions0, d->positions1, d->positions2, d->positions3};
  void* ts[4] = {d->tokens0, d->tokens1, d->tokens2, d->tokens3};
  void* ks[4] = {d->kept0, d->kept1, d->kept2, d->kept3};
  const void* ms[4] = {d->meta0, d->meta1, d->meta2, d->meta3};
  void* rps[4] = {d->report0, d->report1, d->report2, d->report3};
  void* fls[4] = {d->following0, d->following1, d->following2, d->following3};
  void* nss[4] = {d->noise0, d->noise1, d->noise2, d->noise3};
  void* cks[4] = {d->ctx_kept0, d->ctx_kept1, d->ctx_kept2, d->ctx_kept3};
  void* cps[4] = {d->ctx_positions0, d->ctx_positions1, d->ctx_positions2, d->ctx_positions3};
  void* cas[4] = {d->ctx_angles0, d->ctx_angles1, d->ctx_angles2, d->ctx_angles3};
  int sum = 0;
  for (int c = 0; c < 4; ++c) {
    if (c < d->chats) {
      if (rs[c] < 1 || rs[c] > 6 || !cs[c] || !ps[c] || !ts[c] || !ks[c] || !ms[c] || !rps[c] || !fls[c] || !nss[c] || !cks[c] || !cps[c] || !cas[c])
        return honeypot::refuse(__func__, "missing active chat operand");
      sum += rs[c];
    } else if (rs[c] != 0 || cs[c] || ps[c] || ts[c] || ks[c] || ms[c] || rps[c] || fls[c] || nss[c] || cks[c] || cps[c] || cas[c]) {
      return honeypot::refuse(__func__, "extra inactive chat operand");
    }
  }
  if (sum != d->rows) return honeypot::refuse(__func__, "chat rows do not sum to total rows");
  return honeypot::launch_together(__func__, sift_confirm_many_kernel, Crew, Threads, *d, queue);
}
