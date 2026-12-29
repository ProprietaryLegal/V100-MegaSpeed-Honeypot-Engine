// SPDX-License-Identifier: Apache-2.0
#include "qwen.cuh"

namespace {
using namespace honeypot;
template <int Cards>
int send(const experts_qwen_send_t& d, void* queue) {
  const qwen::SharedDown<Cards> down{d.rows, links::mail_of(d), static_cast<const half*>(d.middle),
                                    static_cast<const half*>(d.down), static_cast<const float*>(d.gain),
                                    static_cast<const float*>(d.routed)};
  return qwen::post_rows<4>("experts_qwen_send", down, queue);
}
Kernels down(dense::few<qwen::SharedDown<2>, 4>, dense::many<qwen::SharedDown<2>, 4>,
             dense::few<qwen::SharedDown<4>, 4>, dense::many<qwen::SharedDown<4>, 4>);
}

int32_t experts_qwen_send(const experts_qwen_send_t* d, void* queue) {
  if (const char* error = honeypot::qwen::wrong(*d)) return honeypot::refuse("experts_qwen_send", error);
  return d->cards == 2 ? send<2>(*d, queue) : send<4>(*d, queue);
}
