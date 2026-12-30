// SPDX-License-Identifier: Apache-2.0
// Use the existing attention arithmetic. Its intermediate vectors are
// quantized once per tile, so the grouping of keys matters even when
// only a quarter of the query heads lie on this card.
#include "../attention/grouped.cuh"
#include "soon.cuh"
#include <cooperative_groups.h>

namespace honeypot::links {
namespace {

static_assert(Slice<true, 1>::Tiles == 40 && Slice<false, 2>::Tiles == 40 && Found::Floats == 67);  // as the door says

struct Alone {
  Round round;
  Soon soon;  // O
};

template <class F>
__global__ __launch_bounds__(Threads, 2) void alone(Alone all) {
  __shared__ __align__(16) float room[RoomFloats];
  const Round& a = all.round;
  const int group = blockIdx.y, block = blockIdx.x;
  all.soon.ask(group * F::Tiles + block, F::Groups * F::Tiles);
  look<F>([&] { return a; }, [&] { return Stand{group, block}; }, room, [&] {
    if (block < a.rows) ready_queries<F>(a, group, block);
    if (block == 8 && group == 0) keep_rows<F>(a, 0);
    cooperative_groups::this_grid().sync();
  });
  cooperative_groups::this_grid().sync();
  add_up<F>(a, group, block, room);
}

template <class F, class D>
int32_t slice(const D& d, void* queue, bool eight) {
  constexpr char Door[] = "links_attend";
  const Round a = F::Window ? round_in_window(d) : round_of(d, eight);
  if (!d.starts)
    return launch_together(Door, alone<F>, dim3(F::Tiles, F::Groups), Threads, Alone{a, soon_of(d)}, queue);
  return grouped::run<F>(Door, d, a, queue);
}

using W1 = Slice<true, 1>;
using W2 = Slice<true, 2>;
using A1 = Slice<false, 1>;
using A2 = Slice<false, 2>;
using grouped::store;
using grouped::watch;
using grouped::watch_four;
using grouped::finish;
const Kernels kernels(alone<W1>, alone<W2>, alone<A1>, alone<A2>,
                      store<W1>, store<W2>, store<A1>, store<A2>,
                      watch<W1>, watch<W2>, watch<A1>, watch<A2>,
                      watch_four<W1>, watch_four<W2>, watch_four<A1>, watch_four<A2>,
                      finish<W1>, finish<W2>, finish<A1>, finish<A2>);

} // namespace
} // namespace honeypot::links

using namespace honeypot;
using namespace honeypot::links;

template <class D>
static int32_t attend_muse(const D* d, void* queue, bool eight) {
  if (eight && d->angles) return refuse("links_attend_eight", "a Muse window keeps FP16 keys and values");
  if ((d->heads != 8 && d->heads != 16) || bool(d->starts) != bool(d->whose) ||
      (!d->starts && (d->chats != 1 || d->tables != 1 || d->rows > 8)) ||
      bool(d->angles) != bool(d->positions) || bool(d->reach) != bool(d->angles))
    return refuse("links_attend", "bad Muse slice, chat offsets or window");
  if (const char* error = wrong_soon(*d)) return refuse("links_attend", error);
  if (d->angles) return d->heads == 8 ? slice<W1>(*d, queue, eight) : slice<W2>(*d, queue, eight);
  return d->heads == 8 ? slice<A1>(*d, queue, eight) : slice<A2>(*d, queue, eight);
}

int32_t links_attend(const links_attend_t* d, void* queue) {
  return attend_muse(d, queue, false);
}

int32_t links_attend_eight(const links_attend_eight_t* d, void* queue) {
  return attend_muse(d, queue, true);
}
