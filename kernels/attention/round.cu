// SPDX-License-Identifier: Apache-2.0
// A round of one chat, 1 to 8 rows, in one program: QK norm, RoPE, K and V to their slots, attention, gate. Its 160
// blocks are on the card at once and wait for each other twice.
#include "round.cuh"

#include <cooperative_groups.h>

namespace honeypot {
namespace {

template <class Form>
__global__ __launch_bounds__(Threads, 2) void round_kernel(Round a) {
  __shared__ __align__(16) float room[RoomFloats];
  const int group = Form::Groups == 1 ? 0 : int(blockIdx.y), block = blockIdx.x;
  look<Form>([&] { return a; }, [&] { return Stand{group, block}; }, room, [&] {
    if (block < a.rows) ready_queries<Form>(a, group, block);
    if (block == 8 && group % (Form::Groups / Form::KvHeads) == 0) keep_rows<Form>(a, group / (Form::Groups / Form::KvHeads));
    cooperative_groups::this_grid().sync();
  });
  cooperative_groups::this_grid().sync();
  add_up<Form>(a, group, block, room);
}

const Kernels kernels(round_kernel<Form<true, 1>>, round_kernel<Form<true, 2>>, round_kernel<Form<true, 4>>,
                      round_kernel<Form<false, 1>>, round_kernel<Form<false, 2>>, round_kernel<Form<false, 4>>);

template <bool Window>
int32_t go(const char* door, int heads, int kv_heads, const Round& a, void* queue) {
  return with_form<Window>(door, heads, kv_heads, [&]<class Form>(Form) {
    return launch_together(door, round_kernel<Form>, dim3(Form::Tiles, Form::Groups), Threads, a, queue);
  });
}

}  // namespace
}  // namespace honeypot

using namespace honeypot;

int32_t attention_round_window(const attention_round_window_t* d, void* queue) {
  return go<true>("attention_round_window", d->heads, d->kv_heads, round_in_window(*d), queue);
}

int32_t attention_round_all(const attention_round_all_t* d, void* queue) {
  return go<false>("attention_round_all", d->heads, d->kv_heads, round_of(*d), queue);
}

int32_t attention_round_eight(const attention_round_eight_t* d, void* queue) {
  return go<false>("attention_round_eight", d->heads, d->kv_heads, round_of(*d, true), queue);
}
