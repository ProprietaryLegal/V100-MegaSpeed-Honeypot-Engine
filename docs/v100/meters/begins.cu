// SPDX-License-Identifier: Apache-2.0
// How long after cudaGraphLaunch the first program of a recorded round begins, by the number of programs in it; with a copy of the letter before it, and with other ways to begin.
//   nvcc -O3 -std=c++20 -arch=sm_70 -o begins begins.cu && ./begins
#include <cuda_runtime.h>
#include <cuda.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <vector>
#include <cstring>
#include <atomic>
#include <thread>
#define GOOD(x) do { const auto said_ = (x); if (said_) { fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString((cudaError_t)said_)); exit(1); } } while (0)
using Clock = std::chrono::steady_clock;
struct Big { int data[64]; };  // a door's struct has about 200 bytes
__global__ void say(volatile unsigned* host, unsigned* count, Big b) { *host = ++*count; }
__global__ void work(float* a, Big b) {  // some microseconds
  float x = a[blockIdx.x * 256 + threadIdx.x];
  for (int i = 0; i < 400; ++i) x = x * 0.999f + b.data[i & 63];
  a[blockIdx.x * 256 + threadIdx.x] = x;
}
// Takes a letter from the host's memory and puts it where it belongs.
__global__ void spread(const unsigned* host, unsigned* to, int words) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < words; i += gridDim.x * blockDim.x) to[i] = host[i];
}
int main() {
  unsigned* host; GOOD(cudaHostAlloc(&host, 1 << 20, cudaHostAllocMapped));
  volatile unsigned* flag = host; unsigned* letter = host + 4096;
  unsigned* count; GOOD(cudaMalloc(&count, 1 << 20)); GOOD(cudaMemset(count, 0, 1 << 20));
  float* a; GOOD(cudaMalloc(&a, 160 * 256 * 4)); GOOD(cudaMemset(a, 0, 160 * 256 * 4));
  cudaStream_t s; GOOD(cudaStreamCreate(&s));
  Big b{};
  auto us = [](Clock::time_point x, Clock::time_point y) { return std::chrono::duration<double, std::micro>(y - x).count(); };
  auto record = [&](int nodes, bool first, int words) {
    GOOD(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed));
    if (words) spread<<<4, 256, 0, s>>>(letter, count + 1024, words);
    if (first) say<<<1, 1, 0, s>>>(flag, count, b);
    for (int i = 0; i < nodes; ++i) work<<<160, 256, 0, s>>>(a, b);
    cudaGraph_t g; GOOD(cudaStreamEndCapture(s, &g));
    cudaGraphExec_t e; GOOD(cudaGraphInstantiateWithFlags(&e, g, 0));
    return e;
  };
  static unsigned last = 0; static std::atomic<bool> seen{false}, end{false}; static Clock::time_point when;
  std::thread looks([&] { while (!end) { if (!seen.load(std::memory_order_acquire) && *flag != last) when = Clock::now(), seen.store(true, std::memory_order_release); } });
  auto lap = [&](const char* name, auto begin) {
    std::vector<double> t, r;
    for (int k = 0; k < 60; ++k) {
      GOOD(cudaStreamSynchronize(s));
      const auto from = Clock::now(); while (us(from, Clock::now()) < 300) ;
      const auto t0 = Clock::now();
      begin();
      const auto t2 = Clock::now();  // see below
      while (!seen.load(std::memory_order_acquire)) ;
      const auto t1 = when;
      last = *flag, seen = false;
      t.push_back(us(t0, t1)), r.push_back(us(t0, t2));
    }
    std::sort(t.begin(), t.end()), std::sort(r.begin(), r.end());
    printf("%-64s the first program is seen after %6.1f / %6.1f / %6.1f us, the calls return after %6.1f\n", name, t[6], t[30], t[54], r[30]);
  };
  // `flag` is read behind the calls: a call that outlasts the first program hides it. So a second thread looks.
  for (int nodes : {0, 10, 20, 40, 80, 160, 350, 500}) {
    auto e = record(nodes, true, 0);
    char name[80]; snprintf(name, 80, "graph of %d programs", nodes + 1);
    lap(name, [&] { GOOD(cudaGraphLaunch(e, s)); });
  }
  auto all = record(350, true, 0), head = record(20, true, 0), rest = record(330, false, 0), spreads = record(20, true, 2048), one = record(350, true, 2048);
  lap("copy of 8 KB, then a graph of 351", [&] { GOOD(cudaMemcpyAsync(count + 1024, letter, 8192, cudaMemcpyHostToDevice, s)); GOOD(cudaGraphLaunch(all, s)); });
  lap("copy of 8 KB, then graphs of 21 and 330", [&] { GOOD(cudaMemcpyAsync(count + 1024, letter, 8192, cudaMemcpyHostToDevice, s)); GOOD(cudaGraphLaunch(head, s)); GOOD(cudaGraphLaunch(rest, s)); });
  lap("graphs of 21 and 330", [&] { GOOD(cudaGraphLaunch(head, s)); GOOD(cudaGraphLaunch(rest, s)); });
  lap("a program spreads 8 KB, in a graph of 352", [&] { GOOD(cudaGraphLaunch(one, s)); });
  lap("a program spreads 8 KB, in a graph of 22, then 330", [&] { GOOD(cudaGraphLaunch(spreads, s)); GOOD(cudaGraphLaunch(rest, s)); });
  lap("a program spreads 8 KB, launched, then 21 and 330", [&] { spread<<<4, 256, 0, s>>>(letter, count + 1024, 2048); GOOD(cudaGraphLaunch(head, s)); GOOD(cudaGraphLaunch(rest, s)); });
  lap("the first program launched, then a graph of 350", [&] { say<<<1, 1, 0, s>>>(flag, count, b); GOOD(cudaGraphLaunch(rest, s)); });
  end = true; looks.join();
}
