// SPDX-License-Identifier: Apache-2.0
// Test only. Compile against the untouched Apache source tree, not the engine.
#include "nvfp4_repack_dequant.cu"
#include <fstream>
#include <iostream>
#include <vector>

void check(cudaError_t status) {
  if (status != cudaSuccess) {
    std::cerr << cudaGetErrorString(status) << '\n';
    std::exit(1);
  }
}

int main(int argc, char **argv) {
  if (argc != 6) return 2;
  std::ifstream pack(argv[1], std::ios::binary);
  pack.exceptions(std::ios::badbit | std::ios::failbit);
  std::cin.exceptions(std::ios::badbit | std::ios::failbit);
  const auto codes = std::stoull(argv[2]), scales = std::stoull(argv[3]);
  const int n = std::stoi(argv[4]), k = std::stoi(argv[5]);
  if (n <= 0 || n % 32 || k <= 0 || k % 16) return 2;
  // Rows are independent in sets of 32. Limit the allocation on a shared card.
  const int batch = std::min(4096, n);
  const size_t cap = size_t(batch) * (k / 16) * 9;
  std::vector<uint8_t> actual(cap), expected(cap);
  uint8_t *input, *output;
  check(cudaMalloc(&input, cap));
  check(cudaMalloc(&output, cap));
  for (int row = 0; row < n; row += batch) {
    const int rows = std::min(batch, n - row);
    const size_t groups = size_t(rows) * (k / 16);
    std::cin.read(reinterpret_cast<char *>(actual.data()), groups * 9);
    check(cudaMemcpy(input, actual.data(), groups * 9, cudaMemcpyHostToDevice));
    nvfp4_repack_to_qpn2_kernel<<<(groups + 255) / 256, 256>>>(
        input, input + groups * 8, reinterpret_cast<uint2 *>(output),
        output + groups * 8, rows, k);
    check(cudaGetLastError());
    check(cudaMemcpy(expected.data(), output, groups * 9, cudaMemcpyDeviceToHost));
    pack.seekg(codes + size_t(row) * (k / 2));
    pack.read(reinterpret_cast<char *>(actual.data()), groups * 8);
    pack.seekg(scales + size_t(row) * (k / 16));
    pack.read(reinterpret_cast<char *>(actual.data() + groups * 8), groups);
    auto diff = std::mismatch(actual.begin(), actual.begin() + groups * 9, expected.begin());
    if (diff.first != actual.begin() + groups * 9) {
      std::cerr << "CUDA mismatch at row batch " << row << " byte "
                << diff.first - actual.begin() << '\n';
      return 1;
    }
  }
  check(cudaFree(input));
  check(cudaFree(output));
  std::cout << "CUDA matched " << n << " x " << k << '\n';
}
