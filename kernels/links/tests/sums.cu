// SPDX-License-Identifier: Apache-2.0
// Compare every element to a host FP64 sum and the reference Muse collective.
// The comparison runs on each card so the full sweep need not cross PCIe.
#include "../../include/links_doors.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <dlfcn.h>

#include <algorithm>
#include <barrier>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {
using namespace std::chrono;
constexpr int Width = 6656, MaxRows = 4096, Cells = MaxRows * Width, Stride = Cells * 2;
using OlderSession = void*;
using OlderComm = void*;
using OlderStream = void*;
constexpr int OlderOk = 0;
// FP16 in the older build's data-type enum.
constexpr int OlderDtypeFp16 = 0;

int count;
OlderSession session[4];
OlderComm comm[4];
void* box[4];

[[noreturn]] void fail(const char* what) {
  std::fprintf(stderr, "FAIL %s\n", what);
  // Several card threads can detect the same error together. Never run
  // global CUDA shutdown handlers while another thread still uses CUDA.
  std::fflush(stderr);
  std::_Exit(1);
}

struct Older {
  void* lib = nullptr;
  std::string prefix;
  const char* (*last_error)() = nullptr;
  int (*session_create)(int, OlderSession*) = nullptr;
  int (*session_bind_thread)(OlderSession) = nullptr;
  OlderStream (*session_comm_stream)(OlderSession) = nullptr;
  int (*comm_create_local_p2p)(const OlderSession*, int, OlderComm*) = nullptr;
  bool (*comm_has_nvlink_p2p)(OlderComm) = nullptr;
  int (*comm_all_reduce)(OlderComm, const void*, void*, size_t, int, OlderStream) = nullptr;
  int (*stream_sync)(OlderStream) = nullptr;

  template <class F> F get(const char* name) const {
    const std::string full = prefix + name;
    void* f = dlsym(lib, full.c_str());
    if (!f) {
      const char* err = dlerror();
      fail(err ? err : full.c_str());
    }
    return reinterpret_cast<F>(f);
  }

  void open(const char* dir_arg, const char* prefix_arg) {
    namespace fs = std::filesystem;
    const char* env_prefix = prefix_arg && *prefix_arg ? prefix_arg : std::getenv("HONEYPOT_OLDER_PREFIX");
    if (!env_prefix || !*env_prefix) fail("HONEYPOT_OLDER_PREFIX is not set");
    prefix = env_prefix;
    const char* dir = dir_arg && *dir_arg ? dir_arg : std::getenv("HONEYPOT_OLDER_DIR");
    if (!dir || !*dir) fail("set HONEYPOT_OLDER_DIR or pass OLDER_DIR");
    const fs::path folder(dir);
    std::error_code ec;
    if (!fs::is_directory(folder, ec)) {
      std::fprintf(stderr, "FAIL %s: not a folder\n", dir);
      std::fflush(stderr);
      std::_Exit(1);
    }
    std::vector<fs::path> found;
    for (const auto& entry : fs::directory_iterator(folder, ec)) {
      if (ec) fail("cannot list older library folder");
      const std::string name = entry.path().filename().string();
      std::error_code file_ec;
      if (name.starts_with("lib") && name.ends_with("_sm70.so") && fs::is_regular_file(entry.path(), file_ec)) {
        found.push_back(entry.path());
      }
    }
    std::sort(found.begin(), found.end());
    if (found.size() != 1) {
      std::string names;
      for (const auto& p : found) {
        if (!names.empty()) names += ", ";
        names += p.filename().string();
      }
      if (names.empty()) names = "none";
      std::fprintf(stderr, "FAIL %s: expected one lib*_sm70.so, found %zu (%s)\n", dir, found.size(), names.c_str());
      std::fflush(stderr);
      std::_Exit(1);
    }
    for (const char* dep : {"libcublasLt.so.12", "libcublas.so.12"}) {
      const fs::path dep_path = folder / dep;
      std::error_code dep_ec;
      if (fs::is_regular_file(dep_path, dep_ec)) {
        if (!dlopen(dep_path.c_str(), RTLD_NOW | RTLD_GLOBAL)) fail(dlerror());
      }
    }
    lib = dlopen(found[0].c_str(), RTLD_NOW);
    if (!lib) fail(dlerror());
    last_error = get<decltype(last_error)>("last_error");
    session_create = get<decltype(session_create)>("session_create");
    session_bind_thread = get<decltype(session_bind_thread)>("session_bind_thread");
    session_comm_stream = get<decltype(session_comm_stream)>("session_comm_stream");
    comm_create_local_p2p = get<decltype(comm_create_local_p2p)>("comm_create_local_p2p");
    comm_has_nvlink_p2p = get<decltype(comm_has_nvlink_p2p)>("comm_has_nvlink_p2p");
    comm_all_reduce = get<decltype(comm_all_reduce)>("comm_all_reduce");
    stream_sync = get<decltype(stream_sync)>("stream_sync");
  }
};

Older older;

void ok(cudaError_t code) { if (code != cudaSuccess) fail(cudaGetErrorString(code)); }
void old(int code) { if (code != OlderOk) fail(older.last_error()); }

template <typename T> T* device(size_t n) {
  T* p;
  ok(cudaMalloc(&p, n * sizeof(T)));
  return p;
}

template <typename T> T* upload(const std::vector<T>& words) {
  T* p = device<T>(words.size());
  ok(cudaMemcpy(p, words.data(), words.size() * sizeof(T), cudaMemcpyHostToDevice));
  return p;
}

struct Check {
  int wrong, bits, expected;
};

__global__ void compare(const unsigned short* got, const unsigned short* want, int n, Check* result) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
    if (got[i] != want[i] && atomicCAS(&result->wrong, 0, i + 1) == 0) {
      result->bits = got[i];
      result->expected = want[i];
    }
  }
}

Check read(Check* p, int rank, int rows) {
  Check c;
  ok(cudaMemcpy(&c, p, sizeof(c), cudaMemcpyDeviceToHost));
  if (c.wrong) {
    std::fprintf(stderr, "rank %d rows %d at %d: %04x expected %04x\n", rank, rows, c.wrong - 1, c.bits, c.expected);
    fail("different bits");
  }
  return c;
}

// Binary fractions within 10 significant bits. No rank order changes their
// exact sum. The three different inputs alternate even on successive replays.
struct Reference {
  unsigned short *input, *answer;
  explicit Reference(int rank) {
    std::vector<unsigned short> local(3 * Cells), wanted(3 * Cells);
    for (int i = 0; i < 3 * Cells; ++i) {
      double sum = 0;
      for (int r = 0; r < count; ++r) {
        const int a = int((unsigned(i) * (73u + 2 * r) + i / 251 + 17 * r) % 127) + 1;
        const double x = (i / Cells == 1 ? -a : a) / 128.0;
        if (r == rank) local[i] = __half_as_ushort(__double2half(x));
        sum += x;
      }
      wanted[i] = __half_as_ushort(__double2half(sum));
    }
    input = upload(local);
    answer = upload(wanted);
  }
};

struct Doors {
  void* lib;
  decltype(&links_sum) sum;
  decltype(&links_why) why;
  template <class F> F get(const char* name) {
    void* f = dlsym(lib, name);
    if (!f) fail(dlerror());
    return reinterpret_cast<F>(f);
  }
  explicit Doors(const char* path, cudaStream_t stream) : lib(dlopen(path, RTLD_NOW)) {
    if (!lib) fail(dlerror());
    if (get<decltype(&links_doors)>("links_doors")() != LINKS_DOORS) fail("wrong links build");
    sum = get<decltype(&links_sum)>("links_sum");
    why = get<decltype(&links_why)>("links_why");
    if (get<decltype(&links_open)>("links_open")(stream)) fail(why());
  }
};

struct Header {
  unsigned fault, reserved;
  unsigned long long generation;
};

Header status(int rank) {
  Header h;
  ok(cudaMemcpy(&h, box[rank], sizeof h, cudaMemcpyDeviceToHost));
  return h;
}

void expect(int rank, unsigned long long generation) {
  const Header h = status(rank);
  if (h.fault || h.generation != generation) {
    std::fprintf(stderr, "rank %d fault %u generation %llu wanted %llu\n", rank, h.fault, h.generation, generation);
    fail("bad exchange header");
  }
}

void run(int rank, std::barrier<>& together, const char* path, std::string_view mode) {
  ok(cudaSetDevice(rank));
  old(older.session_bind_thread(session[rank]));
  const auto present = older.session_comm_stream(session[rank]);
  cudaStream_t stream;
  ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  Reference ref(rank);
  auto* data = device<unsigned short>(Cells + 8);
  auto* other = device<unsigned short>(Cells);
  auto* errors = device<Check>(1);
  ok(cudaMemset(errors, 0, sizeof(Check)));

  // A changed last bit must be visible even in the last cell.
  ok(cudaMemcpy(data, ref.answer, Stride, cudaMemcpyDeviceToDevice));
  ok(cudaMemset(data + Cells - 1, 0, 2));
  compare<<<256, 256>>>(data, ref.answer, Cells, errors);
  Check bad;
  ok(cudaMemcpy(&bad, errors, sizeof(bad), cudaMemcpyDeviceToHost));
  if (bad.wrong != Cells) fail("missed spoiled last word");
  ok(cudaMemset(errors, 0, sizeof(Check)));
  together.arrive_and_wait();
  auto witness = [&](int rows, int phase) {
    old(older.comm_all_reduce(comm[rank], ref.input + phase * Cells, other, size_t(rows) * Width, OlderDtypeFp16, present));
    old(older.stream_sync(present));
    compare<<<512, 256, 0, stream>>>(other, ref.answer + phase * Cells, rows * Width, errors);
    ok(cudaStreamSynchronize(stream));
    read(errors, rank, rows);
  };
  witness(1, 0);
  if (!rank) std::puts("reference and FP64 agree on the first row, spoiled last word caught");
  Doors doors(path, stream);
  links_sum_t d{rank, count, Stride, box[0], box[1], box[2], box[3], 1, Width, data};
  auto enqueue = [&](int rows, int phase, const unsigned short* wanted) {
    d.rows = rows;
    const int n = rows * Width;
    ok(cudaMemcpyAsync(data, ref.input + phase * Cells, 2 * n, cudaMemcpyDeviceToDevice, stream));
    ok(cudaMemsetAsync(data + n, 0xa5, 16, stream));
    if (doors.sum(&d, stream)) fail(doors.why());
    compare<<<std::min(512, (n+255)/256), 256, 0, stream>>>(data, wanted, n, errors);
  };
  together.arrive_and_wait();
  unsigned long long calls = 0;
  if (mode == "all" || mode == "quick") {
    unsigned long long compared = 0;
    for (int rows = 1; rows <= MaxRows; ++rows) {
      if (mode == "quick" && rows > 9 && rows != 33 && rows != 64 && rows != 65 && rows != MaxRows) continue;
      const int phase = rows % 3;
      witness(rows, phase);
      together.arrive_and_wait();
      if (rows <= 6 && rank == rows % count) std::this_thread::sleep_for(milliseconds(rows-1));
      enqueue(rows, phase, other);
      ok(cudaStreamSynchronize(stream));
      expect(rank, ++calls);
      read(errors, rank, rows);
      unsigned guard[4];
      ok(cudaMemcpy(guard, data + rows * Width, sizeof guard, cudaMemcpyDeviceToHost));
      for (auto word : guard) if (word != 0xa5a5a5a5u) fail("wrote beyond last row");
      compared += rows * Width;
    }
    std::printf("rank %d reference + FP64: %llu sizes, %llu halves, 0..5 ms delays\n", rank, calls, compared);
  } else if (mode == "stress") {
    cudaGraph_t graph;
    cudaGraphExec_t executable;
    ok(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
    for (int i = 0; i < 100; ++i) enqueue(i % 8 + 1, i % 3, ref.answer + (i % 3) * Cells);
    ok(cudaStreamEndCapture(stream, &graph));
    ok(cudaGraphInstantiate(&executable, graph, 0));
    together.arrive_and_wait();
    if (rank == 1) std::this_thread::sleep_for(milliseconds(5));
    for (int i = 0; i < 1000; ++i) ok(cudaGraphLaunch(executable, stream));
    ok(cudaStreamSynchronize(stream));
    expect(rank, 100000);
    read(errors, rank, -1);
    std::printf("rank %d 100000 changing recorded exchanges, every half checked\n", rank);
  } else if (mode == "missing" || mode == "mismatch") {
    const bool late = mode == "missing";
    if (late && rank == count - 1) return;
    d.rows = !late && rank == count - 1 ? 2 : 1;
    const auto start = steady_clock::now();
    // Same backlog as a layer stack. One fault must suppress all later waits.
    for (int i = 0; i < 104; ++i) if (doors.sum(&d, stream)) fail(doors.why());
    ok(cudaStreamSynchronize(stream));
    const auto h = status(rank);
    const auto us = duration_cast<microseconds>(steady_clock::now() - start).count();
    const unsigned peer = rank == count - 1 ? 0 : count - 1;
    if (h.fault != (late ? 4u : 8u) + peer || h.generation != 0 || us >= 1000000) fail("missing or late fault");
    std::printf("rank %d fault %u after %lld us including 104 queued doors\n", rank, h.fault, (long long)us);
  } else fail("unknown trial");
}
} // namespace

int main(int argc, char** argv) {
  if (argc < 3 || argc > 5) fail("sums LIBRARY all|quick|stress|missing|mismatch [OLDER_DIR [PREFIX]]");
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  older.open(argc >= 4 ? argv[3] : nullptr, argc >= 5 ? argv[4] : nullptr);
  ok(cudaGetDeviceCount(&count));
  if (count != 2 && count != 4) fail("need an NVLink pair or quartet");
  for (int r = 0; r < count; ++r) {
    old(older.session_create(r, session+r));
    ok(cudaSetDevice(r));
    const size_t bytes = 256 + 2 * (count - 1) * Stride;
    box[r] = device<unsigned char>(bytes);
    ok(cudaMemset(box[r], 0, bytes));
    ok(cudaDeviceSynchronize());
  }
  old(older.comm_create_local_p2p(session, count, comm));
  std::barrier together(count);
  std::vector<std::thread> jobs;
  for (int r = 0; r < count; ++r) {
    if (!older.comm_has_nvlink_p2p(comm[r])) fail("reference finds no NVLink mesh");
    jobs.emplace_back(run, r, std::ref(together), argv[1], argv[2]);
  }
  for (auto& job : jobs) job.join();
}
