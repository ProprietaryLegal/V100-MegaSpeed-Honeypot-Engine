// SPDX-License-Identifier: Apache-2.0
namespace {
honeypot::Kernels placed_round(moe<experts_placed_six_t>);
honeypot::Kernels host_round(moe<experts_host_six_t>);
}

int32_t experts_placed_six(const experts_placed_six_t* d, void* queue) {
  return honeypot::launch_together(__func__, moe<experts_placed_six_t>, Crew, Threads, *d, queue);
}

// The processor's sums come with links.host_settle.
int32_t experts_host_six(const experts_host_six_t* d, void* queue) {
  return honeypot::launch_together(__func__, moe<experts_host_six_t>, Crew, Threads, *d, queue);
}
