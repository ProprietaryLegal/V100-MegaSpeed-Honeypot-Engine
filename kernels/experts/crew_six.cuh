// SPDX-License-Identifier: Apache-2.0
namespace {
honeypot::Kernels crew_round(moe<experts_crew_six_t>);
}

int32_t experts_crew_six(const experts_crew_six_t* d, void* queue) {
  return honeypot::launch_together(__func__, moe<experts_crew_six_t>, Crew, Threads, *d, queue);
}
