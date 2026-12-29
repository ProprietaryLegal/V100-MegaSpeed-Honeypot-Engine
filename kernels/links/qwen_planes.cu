// SPDX-License-Identifier: Apache-2.0
#include "../common/door.hpp"
#include "../include/links_doors.h"
#include "qwen_planes.cuh"

namespace honeypot::qwen::planes {
namespace {
template <int Cards, bool Indexed, class D>
__global__ void input(D d) {
  __shared__ Sums room;
  take_input<Cards, Indexed>(room, blockIdx.x, 8 * blockIdx.y, d);
}
struct Post {
  links_qwen_packed_out_t d;
  Mail mail;
};
template <int Cards>
__global__ void output(Post a) {
  __shared__ Sums room;
  send<Cards>(room, blockIdx.x, 8 * blockIdx.y, a.d, a.mail);
}
const Kernels registered(
    input<2, false, links_qwen_delta_t>, input<4, false, links_qwen_delta_t>,
    input<2, true, links_qwen_indexed_t>, input<4, true, links_qwen_indexed_t>, output<2>, output<4>);

template <bool Indexed, class D>
int project_rows(const char* name, const D* d, void* queue) {
  if ((d->cards != 2 && d->cards != 4) || d->rank < 0 || d->rank >= d->cards) return refuse(name, "invalid Qwen4 rank");
  const auto k = d->cards == 2 ? input<2, Indexed, D> : input<4, Indexed, D>;
  const int blocks = d->cards == 2 ? panels<2, Indexed> : panels<4, Indexed>;
  return launch(name, k, dim3(blocks, (d->rows + 7) / 8), 256, *d, queue);
}
}  // namespace
}  // namespace honeypot::qwen::planes

int32_t links_qwen_delta(const links_qwen_delta_t* d, void* queue) {
  return honeypot::qwen::planes::project_rows<false>("links_qwen_delta", d, queue);
}

int32_t links_qwen_indexed(const links_qwen_indexed_t* d, void* queue) {
  return honeypot::qwen::planes::project_rows<true>("links_qwen_indexed", d, queue);
}

int32_t links_qwen_packed_out(const links_qwen_packed_out_t* d, void* queue) {
  using namespace honeypot;
  if (const char* error = qwen::wrong(*d)) return refuse("links_qwen_packed_out", error);
  const auto k = d->cards == 2 ? qwen::planes::output<2> : qwen::planes::output<4>;
  return launch("links_qwen_packed_out", k, dim3(64, (d->rows + 7) / 8), 256,
                qwen::planes::Post{*d, links::mail_of(*d)}, queue);
}
