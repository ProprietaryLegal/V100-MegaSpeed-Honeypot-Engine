// SPDX-License-Identifier: Apache-2.0
// A card played by the processor, so that a kernel's own source runs under the compiler's address checker before it goes near a real one. Every table has just the bytes that its door
// promises, with walls on both sides: a load or a store outside ends the run. What it computes is right too, so a run can show that it did the work.
//
// The threads of a block take turns, each on a stack of its own, from one meeting to the next: barriers, shuffles, tensor steps. Blocks run beside each other on the processor's threads, in a
// shuffled order. on_processor.py puts these words in the place of the card's; what it does not know does not compile.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <sanitizer/asan_interface.h>
#include <sanitizer/common_interface_defs.h>
#include <sys/mman.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

#undef __global__
#undef __device__
#undef __host__
#undef __constant__
#undef __forceinline__
#undef __launch_bounds__
#define __global__
#define __device__
#define __host__
#define __constant__
#define __forceinline__ inline
#define __launch_bounds__(...)

static_assert(std::endian::native == std::endian::little);

// What plays the card is not itself looked at by the address checker: that is for the programs, and it costs twice the time.
#define UNWATCHED __attribute__((no_sanitize("address", "alignment", "bounds-strict")))

namespace card {

inline std::string doing;  // the case that runs, for whoever reads why it ended

template <class... What>
[[noreturn]] void wrong(const char* format, What... what) {
  std::fprintf(stderr, "WRONG in %s: ", doing.c_str());
  std::fprintf(stderr, format, what...);
  std::fputs("\n", stderr);
  std::_Exit(3);
}

constexpr size_t Page = 4096;
constexpr size_t up(size_t bytes, size_t to) { return (bytes + to - 1) / to * to; }

// Memory of so many numbers and not a byte more. It ends at a wall of 64 GB, and another one stands before it; what lies between that one and the first number is forbidden by the address checker.
template <class T>
class Table {
  static constexpr size_t Wall = size_t(1) << 36;
  char* all;
  size_t inside;

 public:
  T* const at;
  const size_t count;

  explicit Table(size_t count) : all(nullptr), inside(up(count * sizeof(T), Page)), at(made(count)), count(count) {}
  ~Table() {
    __asan_unpoison_memory_region(all + Wall, inside);
    munmap(all, inside + 2 * Wall);
  }
  Table(const Table&) = delete;
  Table& operator=(const Table&) = delete;

  // From here on nobody may read it either.
  void shut() { mprotect(all + Wall, inside, PROT_NONE); }
  void open() { mprotect(all + Wall, inside, PROT_READ | PROT_WRITE); }

  T& operator[](size_t i) { return at[i]; }
  T* begin() { return at; }
  T* end() { return at + count; }

 private:
  T* made(size_t count) {
    void* got = mmap(nullptr, inside + 2 * Wall, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (got == MAP_FAILED) wrong("no room for a table of %zu bytes", inside);
    all = static_cast<char*>(got);
    open();
    const size_t before = inside - count * sizeof(T);
    __asan_poison_memory_region(all + Wall, before);
    return reinterpret_cast<T*>(all + Wall + before);
  }
};

// Keeps what a call has to keep and goes on where `to` stopped.
extern "C" void card_switch(void** from, void* to);
#if !defined(__x86_64__)
#error "card_switch is written for x86-64 only"
#endif
asm(R"(
.pushsection .text
.weak card_switch
.type card_switch, @function
card_switch:
  pushq %rbp
  pushq %rbx
  pushq %r12
  pushq %r13
  pushq %r14
  pushq %r15
  movq %rsp, (%rdi)
  movq %rsi, %rsp
  popq %r15
  popq %r14
  popq %r13
  popq %r12
  popq %rbx
  popq %rbp
  ret
.size card_switch, .-card_switch
.popsection
)");

enum Kind { Barrier, Beside, Shuffle, Tensor };  // what threads meet for

class Block;
inline thread_local Block* block = nullptr;  // the one that this thread of the processor plays

class Block {
  static constexpr size_t Stack = 256 << 10;

  struct Meeting {
    int here = 0;
    unsigned round = 0;
    Kind kind = Barrier;
  };
  struct Warp {
    Meeting meeting;
    int gone = 0;
    uint64_t words[2][32];     // what the lanes hand each other: one is read while the other one is written
    float halves[2][32][8];    // the four values of a row and the four of a column that a lane brings to a tensor step
  };

  const int threads;
  std::vector<void*> stopped;  // where each thread stopped
  std::vector<char> over;
  std::vector<Warp> warps;
  Meeting all;
  int live = 0, now = 0;
  unsigned went_on = 0;  // counts whatever lets somebody go on
  void* home = nullptr;
  char* stacks;
  const std::function<void()>* program = nullptr;

  // A thread's stack ends at a page that nobody may touch.
  char* stack(int thread) const { return stacks + size_t(thread) * (Stack + Page) + Page; }

  static void begin() {
    Block& b = *block;
    (*b.program)();
    b.leave();
  }

  void leave() {
    Warp& w = warps[now >> 5];
    if (w.meeting.here && w.meeting.kind != Beside) wrong("block %d: thread %d has ended, and its warp waits for it", number, now);
    over[now] = 1, ++w.gone, --live, ++went_on;
    if (w.meeting.here && w.meeting.here == 32 - w.gone) w.meeting.here = 0, ++w.meeting.round;
    if (all.here && all.here == live) all.here = 0, ++all.round;
    void* ignored;
    if (!live) card_switch(&ignored, home);
    turn();
    std::abort();
  }

  // The next thread's turn.
  UNWATCHED void turn() {
    const int was = now;
    do now = now + 1 == threads ? 0 : now + 1;
    while (over[now]);
    if (now != was) card_switch(&stopped[was], stopped[now]);
  }

 public:
  int number = 0;          // of the block
  int many = 1;            // blocks of the launch
  char* shared = nullptr;  // its shared memory
  int shared_bytes = 0;

  Block(int threads, int shared_at_launch) : threads(threads), stopped(threads), over(threads), warps((threads + 31) / 32) {
    if (threads % 32) wrong("%d threads are no whole warps", threads);
    void* got = mmap(nullptr, size_t(threads) * (Stack + Page), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (got == MAP_FAILED) wrong("no room for %d stacks", threads);
    stacks = static_cast<char*>(got);
    for (int t = 0; t < threads; ++t) mprotect(stack(t) - Page, Page, PROT_NONE);
    if (shared_at_launch) share(shared_at_launch);
  }
  ~Block() {
    std::free(shared);
    munmap(stacks, size_t(threads) * (Stack + Page));
  }

  // Shared memory of just so many bytes: from the launch, or when a program first asks for what it has declared.
  void share(int bytes) {
    if (shared && bytes != shared_bytes) wrong("a program wants %d bytes of shared memory and has %d", bytes, shared_bytes);
    if (shared) return;
    if (posix_memalign(reinterpret_cast<void**>(&shared), 16, bytes)) wrong("no room for %d bytes of shared memory", bytes);
    shared_bytes = bytes;
    forget();
  }
  void forget() { std::memset(shared, 0x5a, shared_bytes); }  // nothing that a program may count on

  void run(int which, const std::function<void()>& thread) {
    number = which, program = &thread, live = threads, all = {};
    if (shared) forget();
    std::fill(over.begin(), over.end(), 0);
    std::fill(warps.begin(), warps.end(), Warp{});
    for (int t = 0; t < threads; ++t) {
      __asan_unpoison_memory_region(stack(t), Stack);
      void** top = reinterpret_cast<void**>(stack(t) + Stack) - 1;  // a function begins eight bytes off a multiple of sixteen
      *top = nullptr;
      *--top = reinterpret_cast<void*>(&begin);
      for (int kept = 0; kept < 6; ++kept) *--top = nullptr;
      stopped[t] = top;
    }
    block = this, now = 0;
    card_switch(&home, stopped[0]);
    block = nullptr;
  }

  int thread() const { return now; }
  int size() const { return threads; }

  UNWATCHED void meet(Meeting& m, int size, Kind kind) {
    if (m.here && m.kind != kind) wrong("block %d: thread %d comes to a meeting where others wait for something else", number, now);
    m.kind = kind;
    const unsigned round = m.round;
    if (++m.here == size) {
      m.here = 0, ++m.round, ++went_on;
      return;
    }
    unsigned seen = went_on;
    for (int idle = 0; m.round == round;) {
      turn();
      if (went_on != seen) seen = went_on, idle = 0;
      else if (++idle > 2) wrong("block %d: its threads wait for each other in different places; thread %d is one", number, now);
    }
  }
  void barrier() { meet(all, live, Barrier); }
  void beside() {
    Warp& w = warps[now >> 5];
    meet(w.meeting, 32 - w.gone, Beside);
  }
  // Hands `mine` to the warp and calls take(what all lanes brought).
  template <class T, class Take>
  auto among(T mine, Kind kind, const Take& take) {
    static_assert(sizeof(T) <= 8);
    Warp& w = warps[now >> 5];
    if (w.gone) wrong("block %d: thread %d asks its warp for something, and %d of its lanes have ended", number, now, w.gone);
    auto& words = w.words[w.meeting.round & 1];
    std::memcpy(&words[now & 31], &mine, sizeof mine);
    meet(w.meeting, 32, kind);
    return take([&](int lane) {
      T got;
      std::memcpy(&got, &words[lane], sizeof got);
      return got;
    });
  }
  // The tensor step of the V100, mma.sync.m8n8k4.row.col: common/tensor.cuh, `Seat`, says who brings and who gets what.
  UNWATCHED void row_column(float* const (&sum)[8], uint2 row, uint2 column) {
    Warp& w = warps[now >> 5];
    if (w.gone) wrong("block %d: thread %d wants a tensor step, and %d lanes of its warp have ended", number, now, w.gone);
    auto& halves = w.halves[w.meeting.round & 1];
    const int lane = now & 31, group = lane >> 2 & 3;
    const uint32_t brought[4] = {row.x, row.y, column.x, column.y};
    for (int k = 0; k < 8; ++k) halves[lane][k] = float(std::bit_cast<_Float16>(uint16_t(brought[k / 2] >> 16 * (k % 2))));
    meet(w.meeting, 32, Tensor);
    const int first = (lane >> 4) * 4 + (lane & 1), left = lane & 2;
    for (int i = 0; i < 8; ++i) {
      const int up = first + (i & 2), across = left + (i & 1) + (i & 4);  // lines: of the row, and of the column
      const float *a = halves[(up & 3) + group * 4 + (up >> 2) * 16], *b = halves[(across & 3) + group * 4 + (across >> 2) * 16] + 4;
      *sum[i] += a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    }
  }
};

struct Spot {
  int x, y = 0, z = 0;
};
inline Spot thread_index() { return {block->thread()}; }
inline Spot block_index() { return {block->number}; }
inline Spot block_size() { return {block->size()}; }
inline Spot grid_size() { return {block->many}; }

template <class T>
T load(const T* from) {
  if (reinterpret_cast<uintptr_t>(from) % sizeof(T)) wrong("block %d, thread %d: a load of %zu bytes that is not aligned", block->number, block->thread(), sizeof(T));
  return *from;
}
// Nobody uses what this reads, and it has to be there all the same.
inline void ahead(const void* at) { (void)*static_cast<const volatile char*>(at); }
// An index into something that is only known by its first number.
template <class T>
const T& within(const T* first, int i, int count) {
  if (i < 0 || i >= count) wrong("block %d, thread %d: number %d of %d", block->number, block->thread(), i, count);
  return first[i];
}

template <class T>
T& shared() {
  block->share(sizeof(T));
  return *reinterpret_cast<T*>(block->shared);
}
inline char* shared_from_launch() { return block->shared; }
inline unsigned in_shared(const void* at) { return unsigned(static_cast<const char*>(at) - block->shared); }
template <class T>
T& of_shared(unsigned at) {
  if (at % sizeof(T) || at > unsigned(block->shared_bytes) || block->shared_bytes - at < sizeof(T))
    wrong("block %d, thread %d: %zu bytes at %u of its shared memory, which has %d", block->number, block->thread(), sizeof(T), at, block->shared_bytes);
  return *reinterpret_cast<T*>(block->shared + at);
}

inline int hands() { return std::max(1u, std::thread::hardware_concurrency()); }

// Calls f(0) to f(count - 1), several at a time.
inline void all_of(int count, const std::function<void(int)>& f) {
  std::atomic<int> next = 0;
  std::vector<std::jthread> threads;
  for (int h = 0; h < std::min(count, hands()); ++h)
    threads.emplace_back([&] {
      for (int i; (i = next++) < count;) f(i);
    });
}

inline std::set<const void*> launched;  // the programs that somebody has launched
inline std::string name_of(const void* program) {
  char name[512];
  __sanitizer_symbolize_pc(static_cast<char*>(const_cast<void*>(program)) + 1, "%f", name, sizeof name);  // it takes this for where a call comes back to
  return name;
}

inline void launch(const void* program, int blocks, int threads, int shared, const std::function<void()>& thread) {
  launched.insert(program);
  std::vector<int> order(blocks);
  std::iota(order.begin(), order.end(), 0);
  std::shuffle(order.begin(), order.end(), std::mt19937(blocks));
  std::atomic<int> next = 0;
  std::vector<std::jthread> players;
  for (int h = 0; h < std::min(blocks, hands()); ++h)
    players.emplace_back([&] {
      Block b(threads, shared);
      b.many = blocks;
      for (int i; (i = next++) < blocks;) b.run(order[i], thread);
    });
}

}  // namespace card

#define threadIdx card::thread_index()
#define blockIdx card::block_index()
#define blockDim card::block_size()
#define gridDim card::grid_size()

// What a program says to the card, for the thread whose turn it is.
template <class T> T __ldg(const T* from) { return card::load(from); }
template <class T> T __ldcs(const T* from) { return card::load(from); }
template <class T> T __ldcv(const T* from) { return card::load(from); }
inline void __syncthreads() { card::block->barrier(); }
inline void __syncwarp() { card::block->beside(); }
template <class T> T __shfl_sync(uint32_t who, T mine, int lane) {
  if (who != ~0u) card::wrong("a shuffle among a part of a warp");
  return card::block->among(mine, card::Shuffle, [&](const auto& of) { return of(lane & 31); });
}
template <class T> T __shfl_xor_sync(uint32_t who, T mine, int turn) { return __shfl_sync(who, mine, (threadIdx.x & 31) ^ turn); }
template <class T> T __shfl_up_sync(uint32_t who, T mine, int by) { return __shfl_sync(who, mine, (threadIdx.x & 31) < by ? threadIdx.x & 31 : (threadIdx.x & 31) - by); }
template <class T, class U> T atomicAdd(T* at, U more) { return __atomic_fetch_add(at, T(more), __ATOMIC_ACQ_REL); }
template <class T, class U> T atomicExch(T* at, U other) { return __atomic_exchange_n(at, T(other), __ATOMIC_ACQ_REL); }
inline uint32_t __float_as_uint(float x) { return std::bit_cast<uint32_t>(x); }
inline float __uint_as_float(uint32_t x) { return std::bit_cast<float>(x); }
inline uint32_t __byte_perm(uint32_t low, uint32_t high, uint32_t which) {
  const uint64_t bytes = uint64_t(high) << 32 | low;
  uint32_t out = 0;
  for (int i = 0; i < 4; ++i) out |= uint32_t(bytes >> 8 * (which >> 4 * i & 7) & 255) << 8 * i;
  return out;
}
inline int min(int a, int b) { return a < b ? a : b; }
inline int max(int a, int b) { return a > b ? a : b; }
