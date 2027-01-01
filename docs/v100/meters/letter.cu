// SPDX-License-Identifier: Apache-2.0
// What a letter of a round costs the card: N pieces of B bytes from the host's memory, by one program or by the driver's copies, from the launch to a word behind it in the host's memory.
//   nvcc -O3 -std=c++20 -arch=sm_70 -o letter letter.cu && ./letter
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <vector>
#define GOOD(x) do { const auto said_ = (x); if (said_) { fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString((cudaError_t)said_)); exit(1); } } while (0)
using Clock = std::chrono::steady_clock;
struct Piece { unsigned* to; const unsigned* from; unsigned words, block; };
template <int Most> struct Pieces { Piece piece[Most]; int count; };
template <int Most> __global__ void letter(Pieces<Most> a) {
  int low = 0, high = a.count - 1;
  while (low < high) { const int middle = (low + high + 1) / 2; if (a.piece[middle].block <= blockIdx.x) low = middle; else high = middle - 1; }
  const unsigned word = (blockIdx.x - a.piece[low].block) * 256 + threadIdx.x;
  if (word < a.piece[low].words) a.piece[low].to[word] = a.piece[low].from[word];
}
__global__ void say(volatile unsigned* host, unsigned n) { *host = n; }
template <int Most> void send(const std::vector<Piece>& p, cudaStream_t s) {
  Pieces<Most> a{}; unsigned blocks = 0;
  for (size_t i = 0; i < p.size(); ++i) a.piece[i] = p[i], a.piece[i].block = blocks, blocks += (p[i].words + 255) / 256;
  a.count = p.size(); letter<Most><<<blocks, 256, 0, s>>>(a);
}
int main() {
  unsigned* host; GOOD(cudaHostAlloc(&host, 4 << 20, cudaHostAllocMapped)); volatile unsigned* flag = host; unsigned* from = host + 4096;
  unsigned* card; GOOD(cudaMalloc(&card, 4 << 20)); cudaStream_t s; GOOD(cudaStreamCreate(&s));
  unsigned n = 0;
  auto us = [](Clock::time_point x, Clock::time_point y) { return std::chrono::duration<double, std::micro>(y - x).count(); };
  auto lap = [&](auto begin) {
    std::vector<double> t, r;
    for (int k = 0; k < 80; ++k) {
      GOOD(cudaStreamSynchronize(s)); const auto rest = Clock::now(); while (us(rest, Clock::now()) < 100) ;
      const auto t0 = Clock::now(); begin(); const auto t2 = Clock::now(); say<<<1, 1, 0, s>>>((unsigned*)flag, ++n); while (*flag != n) ; const auto t1 = Clock::now();
      t.push_back(us(t0, t1)), r.push_back(us(t0, t2));
    }
    std::sort(t.begin(), t.end()), std::sort(r.begin(), r.end()); return std::pair{t[40], r[40]};
  };
  const double none = lap([] {}).first; printf("nothing: %.1f us\n", none);
  struct Case { const char* name; std::vector<std::pair<int, int>> parts; };  // pieces of so many bytes
  std::vector<Case> cases = {
    {"directory whole, head, ids, tables of 2 rows", {{61440, 1}, {48, 2}, {12672, 2}}}, {"directory whole, head, ids, tables of 3 rows", {{61440, 1}, {48, 2}, {19008, 2}}},
    {"20 changes, head, ids, tables of 1 row", {{4, 20}, {48, 2}, {6336, 2}}}, {"20 changes, head, ids, tables of 2 rows", {{4, 20}, {48, 2}, {12672, 2}}},
    {"20 changes, head, ids, tables of 3 rows", {{4, 20}, {48, 2}, {19008, 2}}}, {"60 changes, head, ids, tables of 3 rows", {{4, 60}, {48, 2}, {19008, 2}}},
    {"20 changes, head, ids, tables of 6 rows", {{4, 20}, {48, 2}, {38016, 2}}}, {"head, ids, tables of 3 rows", {{48, 2}, {19008, 2}}}, {"head and ids", {{48, 2}}}, {"tables of 3 rows", {{19008, 2}}}, {"tables of 6 rows", {{38016, 2}}}, {"one of 64 KB", {{65536, 1}}}};
  for (auto& c : cases) for (int apart : {16, 32}) {
    std::vector<Piece> p; unsigned at = 0; unsigned to = 0;
    for (auto [bytes, count] : c.parts) for (int i = 0; i < count; ++i) { p.push_back({card + to, from + at, unsigned(bytes / 4), 0}); at += (bytes + apart - 1) / apart * apart / 4; to += bytes / 4 + 64; }
    const auto a = lap([&] { if (p.size() <= 16) send<16>(p, s); else if (p.size() <= 48) send<48>(p, s); else send<160>(p, s); });
    const auto b = lap([&] { for (auto& x : p) GOOD(cudaMemcpyAsync(x.to, x.from, x.words * 4, cudaMemcpyHostToDevice, s)); });
    printf("%-46s %2d bytes apart: a program %5.1f us (its call %4.1f), copies %5.1f us (calls %5.1f)\n", c.name, apart, a.first - none, a.second, b.first - none, b.second);
  }
}
