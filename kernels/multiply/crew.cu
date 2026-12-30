// SPDX-License-Identifier: Apache-2.0
// A matrix in NVFP4 panels times the rows of a round, in one program: crew.cuh, or gather.cuh for 17 to 64 rows whose parts have room in a block, if there are blocks enough then.
#include "crew.cuh"
#include "gather.cuh"

#include <algorithm>
#include <array>
#include <cmath>

namespace honeypot {
namespace {

struct Program {
  crew::Task task;
  Parts to;  // for gate and up only q: its scale is the gate's
  float up;
};

template <class Form, bool Silu>
__global__ __launch_bounds__(Form::Threads, Form::Blocks) void multiply_rows(Program a) {
  __shared__ __align__(16) crew::Stage<Form, Silu> stage;
  crew::Found<Form::Eights> found;
  if (!crew::multiply<Form, Silu>(a.task, blockIdx.x, stage, found)) return;
  Part to[crew::Pair];
  int from[crew::Pair];
#pragma unroll
  for (int p = 0; p < crew::Pair; ++p) {
    from[p] = found.panel[Silu ? 0 : p] * Panel;
    to[p] = Silu ? a.to.q : part_of(a.to, from[p]);
  }
  const auto write = [&](int p, int row, int column, float x0, float x1) {
    *reinterpret_cast<half2*>(to[p].output + size_t(row) * to[p].columns + from[p] + column) = __floats2half2_rn(x0, x1);
  };
  found.each_two(Seat(threadIdx.x & 31), a.task.rows, [&](int row, int column, float2 x, float2 y) {
    if constexpr (Silu) {
      write(0, row, column, silu(x.x * to[0].scale) * (y.x * a.up), silu(x.y * to[0].scale) * (y.y * a.up));
    } else {
      if (found.has[0]) write(0, row, column, x.x * to[0].scale, x.y * to[0].scale);
      if (found.has[1]) write(1, row, column, y.x * to[1].scale, y.y * to[1].scale);
    }
  });
}

template <bool Silu, class Forms>
struct List;
template <bool Silu, class... Form>
struct List<Silu, std::tuple<Form...>> {
  static constexpr void (*Programs[])(Program) = {multiply_rows<Form, Silu>...};
  static Kernels kernels() { return Kernels(multiply_rows<Form, Silu>...); }
};
const Kernels plain_ones = List<false, crew::Forms>::kernels(), silu_ones = List<true, crew::Forms>::kernels();
const Kernels plain_bases = List<false, crew::FormsWithBases>::kernels(), silu_bases = List<true, crew::FormsWithBases>::kernels();

struct Gathering {
  gather::Task task;
  Parts to;  // as in Program
  float up;
};
extern __shared__ __align__(16) char hall[];

template <class F, bool Silu>
__global__ __launch_bounds__(F::Threads, 1) void gather_rows(Gathering a) {
  const auto write = [](const Part& to, int row, int column, float x0, float x1) {
    *reinterpret_cast<half2*>(to.output + size_t(row) * to.columns + column) = __floats2half2_rn(x0, x1);
  };
  const auto put = [&](int, int row, int panel, int column, const auto& x) {
    if constexpr (Silu) {
      const float gate = a.to.q.scale;
      write(a.to.q, row, panel * Panel + column, silu(x[0].x * gate) * (x[1].x * a.up), silu(x[0].y * gate) * (x[1].y * a.up));
    } else {
      int from = panel * Panel;
      const Part to = part_of(a.to, from);
      write(to, row, from + column, x[0].x * to.scale, x[0].y * to.scale);
    }
  };
  gather::multiply<F, Silu ? 2 : 1>(a.task, blockIdx.x, *reinterpret_cast<gather::Hall<F>*>(hall), nullptr, put);
}

template <bool Silu, class... F>
struct Gatherers {
  static constexpr int Together = Silu ? 2 : 1;
  Kernels kernels[sizeof...(F)] = {Kernels(int(sizeof(gather::Hall<F>)), gather_rows<F, Silu>)...};

  // The form that costs least; false if none can cut the matrix like that.
  bool launch(const char* door, Gathering& a, void* queue, int32_t& said) const {
    using Launcher = int32_t (*)(const char*, Gathering&, void*);
    const std::array<float, sizeof...(F)> costs = {(gather::fits<F>(a.task) ? gather::cost<F>(a.task, Together) : INFINITY)...};
    constexpr Launcher launchers[] = {one<F>...};
    const int best = std::min_element(costs.begin(), costs.end()) - costs.begin();
    if (costs[best] == INFINITY) return false;
    said = launchers[best](door, a, queue);
    return true;
  }

 private:
  template <class Form>
  static int32_t one(const char* door, Gathering& a, void* queue) {
    gather::share_out<Form>(a.task, Together);
    return honeypot::launch(door, gather_rows<Form, Silu>, a.task.units * a.task.strips, Form::Threads, a, queue);
  }
};
template <int... Numbers>
using G = gather::Form<Numbers...>;
const Gatherers<false, G<2, 2, 1, 8, 4>, G<2, 3, 1, 8, 2>, G<2, 4, 1, 8, 2>, G<3, 3, 1, 8, 1>, G<3, 4, 1, 8, 1>, G<4, 3, 1, 8, 1>, G<4, 4, 1, 8, 1>,
                G<4, 3, 2, 4, 1>, G<4, 4, 2, 4, 1>> plain_gatherers;
const Gatherers<true, G<4, 3, 1, 8, 1>, G<4, 4, 1, 8, 1>, G<2, 5, 2, 4, 1>, G<2, 6, 2, 4, 1>, G<2, 7, 2, 4, 1>, G<2, 8, 2, 4, 1>, G<4, 3, 2, 4, 1>,
                G<4, 4, 2, 4, 1>> silu_gatherers;

// With four parts a block of gather.cuh does eight panels: Q, gate, K and V of Muse on one card are 34 blocks, for 80 processors. There the crew takes 39 % less time at 24 rows, 30 at 32
// and 13 at 40, and 2 to 4 % more from 48 on. Where gather has more blocks, on two and four cards, the crew takes 9 to 98 % more at 24 to 64 rows. MEASURED on a V100, 2026-12-30.
constexpr bool too_few_to_gather(int rows, int panels, int parts) { return rows <= 40 && parts == 4 && panels / 8 <= crew::Units / 2; }

template <bool Silu, class Door>
int32_t go(const char* door, const Door& d, int columns, const Parts& to, float up, void* queue) {
  Program a{{matrix(d.codes, d.scales, d.width, d.bases), static_cast<const half*>(d.input), static_cast<uint4*>(d.sums), static_cast<uint32_t*>(d.met), d.rows,
             columns / Panel, d.parts},
            to, up};
  if (d.rows > 16 && d.rows <= 64 && d.parts <= d.width / 64 && (Silu || !too_few_to_gather(d.rows, a.task.panels, d.parts))) {
    Gathering b{{a.task.matrix, a.task.input, d.rows, a.task.panels, d.parts}, to, up};
    int32_t said;
    if constexpr (Silu) {
      if (silu_gatherers.launch(door, b, queue, said)) return said;
    } else {
      if (plain_gatherers.launch(door, b, queue, said)) return said;
    }
  }
  const crew::Shape shape = shape_of(a.task, Silu);
  if (shape.wrong) return refuse(door, shape.wrong);
  if (d.bases && shape.form < int(std::tuple_size_v<crew::FormsWithBases>))
    return launch(door, List<Silu, crew::FormsWithBases>::Programs[shape.form], shape.blocks, shape.threads, a, queue);
  return launch(door, List<Silu, crew::Forms>::Programs[shape.form], shape.blocks, shape.threads, a, queue);
}

}  // namespace
}  // namespace honeypot

using namespace honeypot;

int32_t multiply_plain(const multiply_plain_t* d, void* queue) {
  constexpr char Door[] = "multiply_plain";
  if (const char* what = wrong(d->width, d->columns)) return refuse(Door, what);
  Parts to{};
  to.q = {static_cast<half*>(d->output), d->columns, d->scale * Undone};
  return go<false>(Door, *d, d->columns, to, 0.f, queue);
}

int32_t multiply_split(const multiply_split_t* d, void* queue) {
  constexpr char Door[] = "multiply_split";
  if (const char* what = wrong(d->width, d->columns, d->kv_columns)) return refuse(Door, what);
  return go<false>(Door, *d, 2 * (d->columns + d->kv_columns), parts_of(*d), 0.f, queue);
}

int32_t multiply_silu(const multiply_silu_t* d, void* queue) {
  constexpr char Door[] = "multiply_silu";
  if (const char* what = wrong(d->width, d->columns)) return refuse(Door, what);
  Parts to{};
  to.q = {static_cast<half*>(d->output), d->columns, d->scale[0] * Undone};
  return go<true>(Door, *d, 2 * d->columns, to, d->scale[1] * Undone, queue);
}
