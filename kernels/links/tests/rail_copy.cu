// SPDX-License-Identifier: Apache-2.0
// Two visible cards under one switch. CUDA 12.8, -std=c++17 -O3 -arch=sm_70.
// Each worker owns one direction. Events time its queue, including contention.
// No peer copies across root ports. Compare every byte with the source offset.
#include "../rail_crc.cuh"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <pthread.h>
#include <thread>
#include <vector>

namespace {
using U = unsigned;
constexpr U Wide = 4092 * 20484, Answer = 1023 * 10240, Question = 1023 * 3584;
enum Path { Out, In, Peer, Work };
const char* names[] = {"out", "in", "peer", "crc"};
void check(cudaError_t status) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(status));
    std::_Exit(1);
  }
}

__global__ void move(const uint4* src, uint4* dst, U n) {
  U i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __ldcg(src + i);
}

// The 4 KiB partial sums of a reply, on unrelated memory in the compute queue.
__global__ void crc(const uint4* src, U* sums) {
  using namespace honeypot::rails;
  U i = blockIdx.x * blockDim.x + threadIdx.x;
  uint4 v = 16 * i < Answer ? src[i] : uint4{};
  U c = word(i ? 0 : ~0u, v.x);
  c = combine(word(word(word(c, v.y), v.z), v.w), 4);
  if (!threadIdx.x) sums[blockIdx.x] = c;
}

struct Card {
  U *src, *dst, *host, *read, *other, *scratch;
  cudaStream_t queue[4];
  cudaEvent_t begin[4], end[4];
} cards[2];
bool spoil;

U pattern(int device, U i) { return (device ? ~i : i) ^ (i << 16); }
void open(int id) {
  check(cudaSetDevice(id));
  auto& c = cards[id];
  check(cudaDeviceEnablePeerAccess(id ^ 1, 0));
  for (int j = 0; j < 4; ++j) {
    check(cudaStreamCreateWithFlags(c.queue + j, cudaStreamNonBlocking));
    check(cudaEventCreate(c.begin + j));
    check(cudaEventCreate(c.end + j));
  }
  for (auto p : {&c.src, &c.dst, &c.other, &c.scratch}) check(cudaMalloc(p, Wide));
  for (auto p : {&c.host, &c.read})
    check(cudaHostAlloc(p, Wide, cudaHostAllocMapped | cudaHostAllocPortable));
  for (U i = 0; i < Wide / 4; ++i) c.read[i] = pattern(id, i);
  check(cudaMemcpy(c.src, c.read, Wide, cudaMemcpyHostToDevice));
  check(cudaMemcpy(c.other, c.read, Answer, cudaMemcpyHostToDevice));
  move<<<1,256>>>(reinterpret_cast<uint4*>(c.src), reinterpret_cast<uint4*>(c.dst), 256);
  crc<<<(Answer+4095)/4096,256>>>(reinterpret_cast<uint4*>(c.other), c.scratch);
  check(cudaDeviceSynchronize());
}

struct Job {
  int id;
  Path path;
  float ms = 0;
  U* dst() const { return path == Out ? cards[id].host : cards[id ^ (path == Peer)].dst; }
  void time(bool dma, U n, U repeat, pthread_barrier_t& gate) {
    check(cudaSetDevice(id));
    Card& c = cards[id];
    U* src = path == In ? c.read : c.src;
    auto stream = c.queue[path];
    int rc = pthread_barrier_wait(&gate);
    if (rc && rc != PTHREAD_BARRIER_SERIAL_THREAD) std::abort();
    check(cudaEventRecord(c.begin[path], stream));
    for (U i = 0; i < repeat; ++i) {
      if (path == Work) {
        crc<<<(Answer+4095)/4096,256,0,stream>>>(reinterpret_cast<uint4*>(c.other), c.scratch);
      } else if (dma) {
        for (U at = 0; at < n; at += 65536)
          check(cudaMemcpyAsync(dst() + at/4, src + at/4, std::min(65536u,n-at), cudaMemcpyDefault, stream));
      } else {
        move<<<(n+4095)/4096,256,0,stream>>>(reinterpret_cast<uint4*>(src),
                                            reinterpret_cast<uint4*>(dst()), n/16);
      }
    }
    check(cudaGetLastError());
    check(cudaEventRecord(c.end[path], stream));
    check(cudaEventSynchronize(c.end[path]));
    check(cudaEventElapsedTime(&ms, c.begin[path], c.end[path]));
  }
  void verify(U n) const {
    if (path == Work) return;
    check(cudaSetDevice(id ^ (path == Peer)));
    std::vector<U> copy(n/4);
    check(cudaMemcpy(copy.data(), dst(), n, cudaMemcpyDefault));
    if (spoil) copy.back() ^= 1;
    for (U i = 0; i < copy.size(); ++i)
      if (copy[i] != pattern(id,i)) {
        std::fprintf(stderr,"wrong byte at device %d %s word %u\n",id,names[path],i);
        std::exit(2);
      }
  }
};

void run(const char* name, bool dma, U n, std::vector<Job> jobs) {
  const U repeat = (2*Wide+n-1)/n;
  for (const auto& j : jobs) {
    if (j.path == Out) std::memset(j.dst(),0,n);
    if (j.path == Peer || j.path == In) {
      check(cudaSetDevice(j.id ^ (j.path == Peer)));
      check(cudaMemset(j.dst(),0,n));
      check(cudaDeviceSynchronize());
    }
  }
  for (int lap=1; lap<=3; ++lap) {
    pthread_barrier_t gate;
    if (pthread_barrier_init(&gate,nullptr,jobs.size())) std::abort();
    std::vector<std::thread> workers;
    for (auto& j : jobs)
      workers.emplace_back(&Job::time,&j,dma,n,j.path == Work ? 320u : repeat,std::ref(gate));
    for (auto& t : workers) t.join();
    if (pthread_barrier_destroy(&gate)) std::abort();
    for (const auto& j : jobs) {
      std::printf("%-8s %s %8u %d %d %-4s %.3f %s\n",name,dma?"dma":"kernel",
                  n,lap,j.id,names[j.path],j.path==Work ? 1000*j.ms/320 : double(n)*repeat/(1e6*j.ms),
                  j.path==Work ? "us" : "GB/s");
    }
    std::fflush(stdout);
  }
  for (const auto& j : jobs) j.verify(n);
}
} // namespace

int main(int argc,char** argv) {
  spoil = argc==2 && !std::strcmp(argv[1],"--spoil");
  if (argc!=1 && !spoil) return 3;
  int n;
  check(cudaGetDeviceCount(&n));
  if (n!=2) return 4;
  for (int d : {0,1}) open(d);
  for (U bytes : {Question,Answer,Wide}) {
    for (bool dma : {false,true}) {
      for (Path way : {Out,In,Peer}) {
        for (int d : {0,1}) run("single",dma,bytes,{{d,way}});
        run("both",dma,bytes,{{0,way},{1,way}});
      }
      run("duplex",dma,bytes,{{0,Out},{0,In}});
      run("pair",dma,bytes,{{0,Out},{0,In},{1,Out},{1,In}});
      run("through",dma,bytes,{{0,Out},{1,In}});
    }
  }
  run("alone",true,Answer,{{0,Work}});
  for (Path way : {Out,In,Peer})
    run("beside",true,Answer,{{0,Work},{0,way}});
  run("beside",true,Answer,{{0,Work},{0,Out},{0,In}});
  std::puts("All transferred bytes matched");
}
