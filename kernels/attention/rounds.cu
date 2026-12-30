// SPDX-License-Identifier: Apache-2.0
// Rounds of several chats, 1 to 8 rows of each, in three programs: norm and RoPE, K and V to their slots; what each
// tile of keys gives; what they give together. A chat's rows get the same bits as in a round of their own (round.cu).
#include "grouped.cuh"

namespace honeypot {
namespace {

using grouped::store;
using grouped::watch;
using grouped::watch_four;
using grouped::finish;

const Kernels ready(store<Form<true, 1>>, store<Form<true, 2>>, store<Form<true, 4>>,
                    store<Form<false, 1>>, store<Form<false, 2>>, store<Form<false, 4>>);
const Kernels looks(watch<Form<true, 1>>, watch<Form<true, 2>>, watch<Form<true, 4>>,
                    watch<Form<false, 1>>, watch<Form<false, 2>>, watch<Form<false, 4>>);
const Kernels short_looks(watch_four<Form<true, 1>>, watch_four<Form<true, 2>>, watch_four<Form<true, 4>>,
                          watch_four<Form<false, 1>>, watch_four<Form<false, 2>>, watch_four<Form<false, 4>>);
const Kernels sums(finish<Form<true, 1>>, finish<Form<true, 2>>, finish<Form<true, 4>>,
                   finish<Form<false, 1>>, finish<Form<false, 2>>, finish<Form<false, 4>>);

template <bool Window, class Door>
int32_t go(const char* door, const Door& d, const Round& all, void* queue) {
  return with_form<Window>(door, d.heads, d.kv_heads, [&]<class Form>(Form) {
    return grouped::run<Form>(door, d, all, queue);
  });
}

}  // namespace
}  // namespace honeypot

using namespace honeypot;

int32_t attention_rounds_window(const attention_rounds_window_t* d, void* queue) {
  return go<true>("attention_rounds_window", *d, round_in_window(*d), queue);
}

int32_t attention_rounds_all(const attention_rounds_all_t* d, void* queue) {
  return go<false>("attention_rounds_all", *d, round_of(*d), queue);
}

int32_t attention_rounds_eight(const attention_rounds_eight_t* d, void* queue) {
  return go<false>("attention_rounds_eight", *d, round_of(*d, true), queue);
}
