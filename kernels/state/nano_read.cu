// SPDX-License-Identifier: Apache-2.0
#include "nano_read_gdp.cuh"

namespace honeypot::nano_gdp {
template<bool Pairs>
__global__ __launch_bounds__(128) void recurrent(state_nano_read_t d) {
  __shared__ alignas(16) uint32_t scratch[sizeof(GdpRecurrentSmem) / 4];
  span<Pairs>(d, *reinterpret_cast<GdpRecurrentSmem*>(scratch));
}

static Kernels brought(convolve, prepare, recurrent<false>, recurrent<true>, finish);
}  // namespace honeypot::nano_gdp

int32_t state_nano_read(const state_nano_read_t* d, void* queue) {
  using namespace honeypot::nano_gdp;
  constexpr char name[] = "state_nano_read";
  if (d->rows < 65 || d->rows > 4096) return honeypot::refuse(name, "requires 65 to 4096 rows");
  const int tiles = (d->rows + 15) / 16;
  if (int rc = honeypot::launch(name, convolve, dim3(33, tiles), 128, *d, queue)) return rc;
  if (int rc = honeypot::launch(name, prepare, dim3(tiles, 6), 128, *d, queue)) return rc;
  const auto recur = d->rows == 4096 || d->rows == 1024 ? recurrent<true> : recurrent<false>;
  if (int rc = honeypot::launch(name, recur, 48, 128, *d, queue)) return rc;
  return honeypot::launch(name, finish, dim3(d->rows, 6), 32, *d, queue);
}
