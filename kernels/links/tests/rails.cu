// SPDX-License-Identifier: Apache-2.0
// Device trial. 12 means separate X,Y,P boards. 2 means four X streams
// on the first device, four Y and four P streams on the second. All three
// keep separate letters, boxes, kernels, arrays and transfer lifetimes.
// The missing partners need libraries built with a short wait: MORE=-DPATIENCE=100000000ull kernels/build.sh OUT
#include "../../include/links_doors.h"
#include <cuda_runtime.h>
#include <nmmintrin.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
using U = unsigned;
using B = unsigned char;
constexpr U Max = 4092, First = 7, Frame = 22621 * Max + 64;
constexpr U Poison = 0xfedcba98;
enum class Kind { Input, Full, Mirror };
int cards, boards, stride;
int physical(int rank) { return cards == 2 ? int(rank >= 4) : rank; }

[[noreturn]] void die(const char* message) {
  std::fprintf(stderr, "FAIL %s\n", message);
  std::_Exit(1);
}
void check(cudaError_t rc) { if (rc != cudaSuccess) die(cudaGetErrorString(rc)); }
void door(int rc) { if (rc) die(links_why()); }
void here(int rank) { check(cudaSetDevice(physical(rank))); }
template<class T> T* allocate(size_t size, bool host = false) {
  T* p;
  if (host) {
    check(cudaHostAlloc(&p, size * sizeof(T), cudaHostAllocMapped | cudaHostAllocPortable));
    std::memset(p, 0, size * sizeof(T));
  } else {
    check(cudaMalloc(&p, size * sizeof(T)));
    check(cudaMemset(p, 0, size * sizeof(T)));
  }
  return p;
}

struct Rank {
  cudaStream_t q;
  U *box, *meta, *checklist, *data, *report, *wrong;
  B *rail, *mail;
  cudaEvent_t start, stop;
} r[12];

void setup() {
  for (int i = 0; i < cards; ++i) {
    check(cudaSetDevice(i));
    for (int j = 0; j < cards; ++j) {
      // Within boards and on matched X-Y pairs only. No P peer access.
      if (i != j && (cards == 2 || i / 4 == j / 4 || (cards == 12 && i < 8 && j == (i ^ 4))))
        check(cudaDeviceEnablePeerAccess(j, 0));
    }
    door(links_open(nullptr));
  }
  if (links_doors() != LINKS_DOORS) die("wrong ABI");
  for (int i = 0; i < boards * 4; ++i) {
    here(i);
    Rank& a = r[i];
    check(cudaStreamCreateWithFlags(&a.q, cudaStreamNonBlocking));
    check(cudaEventCreate(&a.start));
    check(cudaEventCreate(&a.stop));
    a.box = allocate<U>((256 + 6 * stride) / 4);
    a.meta = allocate<U>(8);
    a.checklist = allocate<U>((Max * 22621 + 4095) / 4096 + 256);
    a.data = allocate<U>(22621 * Max + 89 * (First + 1));
    a.report = allocate<U>(14);
    a.wrong = allocate<U>(2);
    a.mail = allocate<B>(64, true);
    if (i >= 4) a.rail = allocate<B>(Frame, i / 4 == boards - 1);
  }
  for (int i = 0; i < cards; ++i) {
    check(cudaSetDevice(i));
    check(cudaDeviceSynchronize());
  }
}

// CPU and GPU indices are over the full tensors, in words. Wire offsets
// are bytes, so a quarter may straddle a word even for an odd-size pass.
__host__ __device__ U pattern(U serial, U i) {
  return ((i + 1) * 0x9e3779b1u) ^ ((serial + 1) * 0x5bd1e995u);
}
__device__ U letter(U serial, U i) {
  constexpr U proposal[] = {734, 270, 4087, 16, 1, 10257};
  return i == 0 ? serial : i == 1 ? 23 : i == 2 ? 1 : i == 3 ? proposal[0] : i < 9 ? ~0u : proposal[i - 8];
}

__global__ void advance(Rank a, int rows, bool bad) {
  const U serial = ++a.meta[4];
  a.meta[0] = 1;
  a.meta[1] = First;
  a.meta[2] = serial + bad;
  a.meta[3] = 0x5012;
  a.meta[5] = 23;
  a.meta[6] = 2;
  a.meta[7] = rows;
  for (U i = 0; i < 14; ++i) a.report[i] = letter(serial, i);
}

__global__ void delay(unsigned long long ns) {
  unsigned long long start, end;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
  do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(end)); } while (end - start < ns);
}

__global__ void fill_or_check(Rank a, U n, Kind k, bool sending, bool compare) {
  const U i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n * 22621 + (First + 1) * 89) return;
  // 20484 words per row before the blocks, 22532 before the mirror.
  const bool use = i < n * 20484 ? k != Kind::Mirror :
                   i < n * 22532 ? k == Kind::Full :
                   i >= n * 22532 + 89 * First && i < n * 22621 + 89 * First && k != Kind::Input;
  const U expected = use ? pattern(a.meta[4], i) : Poison;
  if (!compare) a.data[i] = sending ? expected : Poison;
  else if (a.data[i] != expected) atomicCAS(a.wrong, 0u, i + 1);
}

__global__ void answer(Rank a, bool prepare) {
  const U i = threadIdx.x;
  if (prepare) a.report[i] = Poison;
  else if (a.report[i] != letter(a.meta[4], i)) atomicCAS(a.wrong + 1, 0u, i + 1);
}

links_stage_t frame(int who, int edge, U n, Kind kind, bool turn) {
  Rank& a = r[who];
  const bool sending = who / 4 == edge;
  const int start = who & ~3;
  const bool body = kind != Kind::Mirror;
  return {who % 4, who + (sending ? 4 : -4), stride,
          r[start].box, r[start + 1].box, r[start + 2].box, r[start + 3].box,
          int(n), sending, turn, int(n + First + 1), a.meta, r[4 * (edge + 1) + who % 4].rail, a.checklist,
          body ? a.data : nullptr, body ? a.data + n * 20480 : nullptr,
          kind != Kind::Input ? a.data + n * 22532 : nullptr, kind == Kind::Full ? a.data + n * 20484 : nullptr};
}

void send_report(int who, int edge) {
  auto& a = r[who];
  int first = 4 * edge + who % 4, last = 4 * (boards - 1) + who % 4;
  const bool sending = who == last;
  if (!sending) answer<<<1, 14, 0, a.q>>>(a, true);
  const links_receipt_t call{sending, sending ? first : last, a.meta, r[first].mail, a.report, a.box};
  door(links_receipt(&call, a.q));
  if (!sending) answer<<<1, 14, 0, a.q>>>(a, false);
}

void verify(int i, U fault = 0) {
  here(i);
  Rank& a = r[i];
  check(cudaStreamSynchronize(a.q));
  U status[4], wrong[2];
  check(cudaMemcpy(status, a.box, sizeof(status), cudaMemcpyDefault));
  check(cudaMemcpy(wrong, a.wrong, sizeof(wrong), cudaMemcpyDefault));
  if (status[0] != fault || wrong[0] || wrong[1]) {
    std::fprintf(stderr, "rank %d status %u expected %u, peer %u generation %u bad word+1 %u reply+1 %u\n",
                 i, status[0], fault, status[1], status[2], wrong[0], wrong[1]);
    die("rank check");
  }
}

U checksum(const B* bytes, size_t n) {
  U crc = ~0u;
  while (n--) crc = _mm_crc32_u8(crc, *bytes++);
  return ~crc;
}

// Compare the complete wire layout against an independent host slice of
// each tensor. In particular the mirror is a quarter of a span, not rows.
void inspect(int edge, U n, Kind k) {
  const U bytes = (k == Kind::Input ? 20484 : k == Kind::Full ? 22621 : 89) * n;
  std::vector<B> wire(bytes + 64);
  for (U j = 0; j < 4; ++j) {
    const int src = 4 * edge + j, dst = src + 4;
    here(dst);
    check(cudaMemcpy(wire.data(), r[dst].rail, wire.size(), cudaMemcpyDefault));
    U h[11];
    std::memcpy(h, wire.data(), sizeof(h));
    if (h[0] != 0 || h[2] != 0x5012 || h[3] != 2 || h[4] != First || h[5] != n || h[8] != j ||
        h[6] != checksum(wire.data() + 64, bytes)) die("wire header or CPU CRC32C");
    U at = 64;
    auto field = [&](U first, U quarter) {
      for (U i = 0; i < quarter; ++i) {
        const U pos = first + j * quarter + i;
        const B want = pattern(h[1], pos / 4) >> (8 * (pos & 3));
        if (wire[at++] != want) die("wrong byte on the wire");
      }
    };
    if (k != Kind::Mirror) {
      field(0, n * 20480);
      field(n * 81920, n * 4);
    }
    if (k != Kind::Input) field(n * 90128 + First * 356, n * 89);
    if (k == Kind::Full) field(n * 81936, n * 2048);
    if (at != bytes + 64) die("wrong extent");
  }
}

void reset() {
  for (int i = 0; i < boards * 4; ++i) {
    here(i);
    check(cudaMemset(r[i].box, 0, 256));
    check(cudaMemset(r[i].meta, 0, 32));
    if (i >= 4) check(cudaMemset(r[i].rail, 0, 64));
    std::memset(r[i].mail, 0, 64);
    check(cudaDeviceSynchronize());
  }
}

void faults() {
  auto& a = r[0];
  auto& b = r[4];
  auto send = frame(0, 0, 6, Kind::Input, false);
  const auto take = frame(4, 0, 6, Kind::Input, false);
  here(0);
  send.blocks = a.data;
  if (!links_stage(&send, a.q)) die("illegal field combination accepted");
  send.blocks = nullptr;
  for (int defect : {1, 2, 3, 4}) {
    const bool bad_chunk = defect == 1, wrong_stride = defect == 3, late_lane = defect == 4;
    reset();
    for (int i = 0; i < 8; ++i) {
      here(i);
      Rank& t = r[i];
      advance<<<1, 1, 0, t.q>>>(t, 6, bad_chunk && i >= 4);
      if (i < 4) {
        const auto d = frame(i, 0, 6, Kind::Input, false);
        door(links_stage(&d, t.q));
        verify(i);
      }
    }
    if (defect == 2) {
      here(4);
      B byte;
      B* at = b.rail + 64 + 65536;
      check(cudaMemcpy(&byte, at, 1, cudaMemcpyDefault));
      byte ^= 8;
      check(cudaMemcpy(at, &byte, 1, cudaMemcpyDefault));
    }
    for (int i = 4; i < 8; ++i) {
      here(i);
      auto d = frame(i, 0, 6, Kind::Input, false);
      if (wrong_stride && i == 4) d.stride -= 4096;
      // All four sends finished. Model a late copy followed by a host
      // stall on its receiver. Each alone fits, their sum misses 99 ms.
      if (late_lane && i == 7) {
        delay<<<1, 1, 0, r[i].q>>>(73000000ull);
        delay<<<1, 1, 0, r[i].q>>>(31000000ull);
      }
      door(links_stage(&d, r[i].q));
    }
    if (late_lane) {
      for (int i = 4; i < 8; ++i) verify(i, i == 7 ? 0 : 4 + 3);
      std::puts("all headers ready, three ranks timed out at the strip meeting waiting for lane 3");
    } else {
      for (int i = 4; i < 8; ++i) verify(i, wrong_stride ? (i == 4 ? 9 : 8) : bad_chunk ? 257 : i == 4 ? 258 : 0);
    }
  }
  reset();
  here(0);
  advance<<<1, 1, 0, a.q>>>(a, 6, false);
  auto* box = reinterpret_cast<U*>(a.mail);
  box[0] = 1;
  box[2] = 1;
  box[3] = 24; // same low piece, wrong high word, valid checksum
  box[1] = checksum(a.mail + 8, 56);
  const links_receipt_t reply{0, (boards - 1) * 4, a.meta, a.mail, a.report, a.box};
  door(links_receipt(&reply, a.q));
  verify(0, 259);
  reset();
  here(0);
  advance<<<1, 1, 0, a.q>>>(a, 6, false);
  box[0] = 1;
  box[2] = 1;
  box[3] = 23;
  box[1] = checksum(a.mail + 8, 56);
  box[15] ^= 1; // piece correct, last proposal changed
  door(links_receipt(&reply, a.q));
  verify(0, 258);
  for (int which : {0, 1, 2}) {
    reset();
    const int rank = which == 0 ? 4 : 0;
    here(rank);
    Rank& d = r[rank];
    advance<<<1, 1, 0, d.q>>>(d, 6, false);
    check(cudaEventRecord(d.start, d.q));
    if (which == 0) door(links_stage(&take, d.q));
    // The first packet lies there and its sender is through. The next one for the same place waits until it is taken.
    if (which == 1) {
      send.turn = 1;
      door(links_stage(&send, d.q));
      check(cudaEventRecord(d.stop, d.q));
      verify(rank);
      float alone;
      check(cudaEventElapsedTime(&alone, d.start, d.stop));
      std::printf("a packet that nobody has taken yet: its sender is through after %.3f ms\n", alone);
      if (alone > 5) die("the sender of a round waits for its receiver");
      check(cudaEventRecord(d.start, d.q));
      door(links_stage(&send, d.q));
    }
    if (which == 2) door(links_receipt(&reply, d.q));
    // A subsequent call must see sticky failure instead of waiting again.
    const links_receipt_t queued{0, (boards - 1) * 4, d.meta, d.mail, d.report, d.box};
    door(links_receipt(&queued, d.q));
    check(cudaEventRecord(d.stop, d.q));
    verify(rank, 256);
    float ms;
    check(cudaEventElapsedTime(&ms, d.start, d.stop));
    std::printf("missing %s %.3f ms including launches, sticky fault\n",
                which == 0 ? "producer" : which == 1 ? "consumer" : "report", ms);
    if (ms < 95 || ms > 100) die("wrong deadline or repeated wait");
  }
  reset();
  here(4);
  advance<<<1, 1, 0, b.q>>>(b, 6, false);
  door(links_stage(&take, b.q));
  here(0);
  advance<<<1, 1, 0, a.q>>>(a, 6, false);
  delay<<<1, 1, 0, a.q>>>(110000000ull);
  send.turn = 0;
  door(links_stage(&send, a.q));
  verify(4, 256);
  verify(0);
  reset();
  std::puts("wrong chunk or stride, damaged window or proposal, stale high piece, missing and 110 ms late partners rejected");
}

int threads(U rows) { return (rows * 22621 + (First + 1) * 89 + 255) / 256; }

// A recorded chain on all boards. Both edges are checked before the
// middle board can reuse its inputs for another chunk.
void chain(U rows, Kind last, int loops, bool skew, bool spoil = false) {
  cudaGraphExec_t runs[12];
  for (int i = 0; i < boards * 4; ++i) {
    here(i);
    Rank& a = r[i];
    const int board = i / 4;
    check(cudaStreamBeginCapture(a.q, cudaStreamCaptureModeThreadLocal));
    advance<<<1, 1, 0, a.q>>>(a, rows, false);
    if (skew && i == 0) delay<<<1, 1, 0, a.q>>>(5000000ull);
    for (int edge = 0; edge < boards - 1; ++edge) {
      if (board != edge && board != edge + 1) continue;
      const Kind k = edge == boards - 2 ? last : Kind::Input;
      auto d = frame(i, edge, rows, k, rows <= 6);
      fill_or_check<<<threads(rows), 256, 0, a.q>>>(a, rows, k, d.send, false);
      door(links_stage(&d, a.q));
      if (!d.send) {
        if (spoil && i == 4) check(cudaMemsetAsync(a.data + 123, 0, 4, a.q));
        fill_or_check<<<threads(rows), 256, 0, a.q>>>(a, rows, k, false, true);
      }
    }
    if (rows <= 6) {
      if (board == boards - 1) {
        for (int edge = 0; edge < board; ++edge) send_report(i, edge);
      } else send_report(i, board);
    }
    cudaGraph_t graph;
    check(cudaStreamEndCapture(a.q, &graph));
    check(cudaGraphInstantiate(&runs[i], graph, 0));
    check(cudaGraphDestroy(graph));
  }
  for (int lap = 0; lap < loops; ++lap)
    for (int i = 0; i < boards * 4; ++i) {
      here(i);
      check(cudaGraphLaunch(runs[i], r[i].q));
      // Prompt chunks arrive in different Part orders. In particular P
      // is not scheduled while Y is still computing the previous chunk.
      if (rows > 6 && i % 4 == 3)
        for (int k = i - 3; k <= i; ++k) verify(k);
    }
  for (int i = 0; i < boards * 4; ++i) {
    verify(i);
    check(cudaGraphExecDestroy(runs[i]));
  }
  for (int edge = 0; edge < boards - 1; ++edge) inspect(edge, rows, edge == boards - 2 ? last : Kind::Input);
  std::printf("%d boards %u rows x %d, %s, %s, every byte and CPU CRC32C passed\n",
              boards, rows, loops, last == Kind::Mirror ? "mirror" : last == Kind::Full ? "full" : "input", skew ? "5 ms skew" : "ordered");
}

// CUDA events stay on their own card. Measure the slowest sender of a
// four-pair round trip. A parked pass has two separate service times,
// since the desk can leave the bank untouched for an arbitrary period.
float longest(int base) {
  float ms = 0;
  for (int i = base; i < base + 4; ++i) {
    here(i);
    float local;
    check(cudaEventSynchronize(r[i].stop));
    check(cudaEventElapsedTime(&local, r[i].start, r[i].stop));
    ms = std::max(ms, local);
  }
  return ms;
}

void timed(int edge, Kind kind, bool turn) {
  reset();
  const bool direct = boards == 3 && edge == 0;
  const int base = edge * 4;
  const U n = turn ? 6 : Max;
  const U wire = (kind == Kind::Input ? 20484 : kind == Kind::Full ? 22621 : 89) * n + 64;
  cudaGraphExec_t runs[8];
  B* back[4]{};
  for (int j = 0; j < 8; ++j) {
    here(base + j);
    auto& a = r[base + j];
    if (j < 4 && turn) back[j] = allocate<B>(wire, !direct);
    advance<<<1, 1, 0, a.q>>>(a, n, false);
    fill_or_check<<<threads(n), 256, 0, a.q>>>(a, n, kind, j < 4, false);
    verify(base + j);
    auto d = frame(base + j, edge, n, kind, turn);
    check(cudaStreamBeginCapture(a.q, cudaStreamCaptureModeThreadLocal));
    door(links_stage(&d, a.q));
    if (turn) {
      d.send = !d.send;
      d.rail = back[j % 4];
      door(links_stage(&d, a.q));
    }
    cudaGraph_t graph;
    check(cudaStreamEndCapture(a.q, &graph));
    check(cudaGraphInstantiate(&runs[j], graph, 0));
    check(cudaGraphDestroy(graph));
  }
  std::vector<float> elapsed;
  const int count = turn ? 151 : 5;
  for (int lap = -1; lap < count; ++lap) {
    float total = 0;
    for (int j = 0; j < 8; ++j) {
      here(base + j);
      auto& a = r[base + j];
      check(cudaEventRecord(a.start, a.q));
      check(cudaGraphLaunch(runs[j], a.q));
      check(cudaEventRecord(a.stop, a.q));
      if (!turn && j == 3) total = longest(base);
    }
    total += longest(turn ? base : base + 4);
    if (turn) longest(base + 4);
    if (lap >= 0) elapsed.push_back(total);
  }
  for (int j = 0; j < 8; ++j) {
    here(base + j);
    auto& a = r[base + j];
    fill_or_check<<<threads(n), 256, 0, a.q>>>(a, n, kind, false, true);
    verify(base + j);
    check(cudaGraphExecDestroy(runs[j]));
  }
  if (turn) for (int j = 0; j < 4; ++j) {
    here(base + j);
    check(direct ? cudaFree(back[j]) : cudaFreeHost(back[j]));
  }
  inspect(edge, n, kind);
  std::sort(elapsed.begin(), elapsed.end());
  const float median = elapsed[elapsed.size() / 2];
  std::printf("%s %s %u B/pair, median of %d, ", cards == 2 ? "REHEARSAL" : "MEASURED",
              direct ? "X-Y direct" : "Y-P host", wire, count);
  if (turn)
    std::printf("round trip %.1f us. MEASURED before: our six-row hand-off / NCCL %s us, 185 W (different payload)\n",
                median * 1000, direct ? "119 / 255" : "243 / 355");
  else
    std::printf("send + receive %.3f ms. ESTIMATE %.3f ms at UPSTREAM %.1f GB/s\n",
                median, wire / (direct ? 5.3e6 : 2.1e6), direct ? 5.3 : 2.1);
}

// Count the return path separately. Upstream quotes P to X only,
// while the twelve-card graph sends X and Y and checks both acks.
void return_time() {
  reset();
  const int last = boards - 1;
  cudaGraphExec_t runs[12];
  for (int i = 0; i < 4 * boards; ++i) {
    here(i);
    auto& a = r[i];
    advance<<<1, 1, 0, a.q>>>(a, 6, false);
    verify(i);
    check(cudaStreamBeginCapture(a.q, cudaStreamCaptureModeThreadLocal));
    if (i / 4 == last) {
      for (int e = 0; e < last; ++e) send_report(i, e);
    } else send_report(i, i / 4);
    cudaGraph_t graph;
    check(cudaStreamEndCapture(a.q, &graph));
    check(cudaGraphInstantiate(&runs[i], graph, 0));
    check(cudaGraphDestroy(graph));
  }
  std::vector<float> elapsed;
  for (int lap = -1; lap < 151; ++lap) {
    for (int i = 0; i < 4 * boards; ++i) {
      here(i);
      auto& a = r[i];
      check(cudaEventRecord(a.start, a.q));
      check(cudaGraphLaunch(runs[i], a.q));
      check(cudaEventRecord(a.stop, a.q));
    }
    float ms = longest(4 * last);
    if (lap >= 0) elapsed.push_back(ms);
    for (int e = 0; e < last; ++e) longest(4 * e);
  }
  for (int i = 0; i < 4 * boards; ++i) {
    verify(i);
    check(cudaGraphExecDestroy(runs[i]));
  }
  std::sort(elapsed.begin(), elapsed.end());
  std::printf("%s P to %s with ack, 64 B/pair, median of 151, %.1f us. UPSTREAM P to X alone ~70 us at 185 W, 128 B\n",
              cards == 2 ? "REHEARSAL" : "MEASURED", last == 2 ? "X and Y" : "Y", elapsed[75] * 1000);
}

void timings() {
  return_time();
  for (int edge = 0; edge < boards - 1; ++edge) {
    auto k = edge == 1 ? Kind::Full : Kind::Input;
    timed(edge, k, true);
    timed(edge, k, false);
    if (edge == 1) timed(edge, Kind::Mirror, false);
  }
}

} // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  check(cudaGetDeviceCount(&cards));
  if (cards != 2 && cards != 8 && cards != 12) die("need the pair or two or three full boards");
  boards = cards == 8 ? 2 : 3;
  stride = cards == 2 ? 8 << 20 : Max * 10240;
  setup();
  const Kind last = boards == 2 ? Kind::Input : Kind::Full;
  if (argc == 2 && !std::strcmp(argv[1], "spoil")) {
    chain(6, last, 1, false, true);
    die("spoiled output escaped the checker");
  }
  if (argc == 2 && !std::strcmp(argv[1], "time")) { timings(); return 0; }
  if (argc != 1) die("expected no argument, spoil or time");
  faults();
  for (U n : {1, 2, 3, 4, 5, 6}) chain(n, last, 1, true);
  for (U n : {7, 45, 46, 47, 51, 52, 3072, 4091, 4092}) chain(n, last, 1, false);
  if (boards == 3) {
    chain(4092, Kind::Mirror, 1, false);
    chain(4092, Kind::Input, 1, false);
  }
  chain(6, last, 10000, false);
  timings();
}
