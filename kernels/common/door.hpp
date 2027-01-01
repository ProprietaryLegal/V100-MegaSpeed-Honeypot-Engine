// SPDX-License-Identifier: Apache-2.0
// The host's half of every door: put a kernel into the queue, bring kernels to the card, say why something was refused.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <type_traits>

namespace honeypot {

// Why this thread's last call was not good; <kind>_why() reads it.
inline thread_local char why[256] = "";

inline int32_t refuse(const char* door, const char* reason) {
  std::snprintf(why, sizeof why, "%s: %s", door, reason);
  return 1;
}

inline bool bad_ptr(const void* p, size_t align = 16) {
  return !p || (reinterpret_cast<uintptr_t>(p) & (align - 1)) != 0;
}

inline bool bad_opt(const void* p, size_t align = 16) {
  return p && (reinterpret_cast<uintptr_t>(p) & (align - 1)) != 0;
}

template <size_t Align = 16, class... P>
inline bool bad_ptrs(const P*... ps) {
  return (bad_ptr(ps, Align) || ...);
}

template <size_t Align = 16, class... P>
inline bool bad_opts(const P*... ps) {
  return (bad_opt(ps, Align) || ...);
}

inline int32_t answer(const char* door, cudaError_t said) {
  return said == cudaSuccess ? 0 : refuse(door, cudaGetErrorString(said));
}

// The kernels of this library. The first launch of a kernel lets the card run dry, which beside a queue that waits
// never ends. So every file lists its kernels, <kind>_open() brings them to the card, and launch() refuses one that
// nobody listed.
class Kernels {
 public:
  template <class... Kernel>
  explicit Kernels(Kernel*... kernels) {
    (add(reinterpret_cast<const void*>(kernels), 0), ...);
  }
  // Kernels that get their block's shared memory at the launch, so many bytes: the way to more than 48 KiB of it.
  template <class... Kernel>
  explicit Kernels(int shared, Kernel*... kernels) {
    (add(reinterpret_cast<const void*>(kernels), shared), ...);
  }

  // The bytes of shared memory a launch of this kernel asks for; -1 if nobody listed it.
  static int shared_of(const void* kernel) {
    for (int i = 0; i < count && i < kRoom; ++i)
      if (list[i].kernel == kernel) return list[i].shared;
    return -1;
  }

  static int32_t bring(const char* kind) {
    if (count > kRoom) return refuse(kind, "more kernels than the library's list has room for");
    for (int i = 0; i < count; ++i) {
      cudaFunction_t there;
      cudaError_t said = cudaGetFuncBySymbol(&there, list[i].kernel);
      if (said == cudaSuccess && list[i].shared)
        said = cudaFuncSetAttribute(list[i].kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, list[i].shared);
      if (said != cudaSuccess) return answer(kind, said);
    }
    return 0;
  }

 private:
  struct Entry {
    const void* kernel;
    int shared;
  };
  // 259 kernels once stood in a list for 256: the three wrote over what lay behind it, and the program fell at its end.
  static constexpr int kRoom = 1024;
  static void add(const void* kernel, int shared) {
    if (count < kRoom) list[count] = {kernel, shared};
    ++count;
  }
  inline static Entry list[kRoom] = {};
  inline static int count = 0;
};

// A kernel takes one struct, and the compiler checks that it is the right one.
template <class Takes>
int32_t launch(const char* door, void (*kernel)(Takes), dim3 blocks, int threads, const std::type_identity_t<Takes>& what,
               void* queue) {
  const int shared = Kernels::shared_of(reinterpret_cast<const void*>(kernel));
  if (shared < 0) return refuse(door, "its kernel is not in the library's list");
  void* args[] = {const_cast<Takes*>(&what)};
  return answer(door, cudaLaunchKernel(kernel, blocks, dim3(threads), args, shared, static_cast<cudaStream_t>(queue)));
}

// The same for a kernel whose blocks wait for each other: all of them are on the card at once, or nothing starts.
template <class Takes>
int32_t launch_together(const char* door, void (*kernel)(Takes), dim3 blocks, int threads,
                        const std::type_identity_t<Takes>& what, void* queue) {
  const int shared = Kernels::shared_of(reinterpret_cast<const void*>(kernel));
  if (shared < 0) return refuse(door, "its kernel is not in the library's list");
  void* args[] = {const_cast<Takes*>(&what)};
  return answer(door, cudaLaunchCooperativeKernel(kernel, blocks, dim3(threads), args, shared, static_cast<cudaStream_t>(queue)));
}

}  // namespace honeypot
