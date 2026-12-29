// SPDX-License-Identifier: Apache-2.0
#include "tall.cuh"
#include "tall_taps.cuh"

namespace honeypot {
namespace {

const Kernels kernels(tall_kernel<false, Tall>, tall_kernel<true, Tall>, quarter_kernel<true>, quarter_kernel<false>);

template <bool Silu>
int32_t go(const char* door, Tall a, void* queue) {
  a.down = (a.rows + Rows - 1) / Rows;
  a.across = (a.panels + Panels - 1) / Panels;
  if constexpr (!Silu) {
    if (a.down * a.across <= 40) return quarter<false>(door, a, queue);
  }
  return launch(door, tall_kernel<Silu, Tall>, dim3(a.across * a.down), Threads, a, queue);
}

template <bool Taps>
int32_t tall_plain(const char* door, const multiply_tall_plain_t& d, void* queue) {
  if (const char* what = wrong(d.width, d.columns)) return refuse(door, what);
  const Part all{static_cast<half*>(d.output), d.columns, d.scale * Undone};
  const Tall a{matrix(d.codes, d.scales, d.width), static_cast<const uint4*>(d.input), {all, {}, {}, {}}, d.rows, d.columns / Panel, 0, 0};
  if constexpr (Taps) return quarter<true>(door, a, queue);
  return go<false>(door, a, queue);
}

}  // namespace
}  // namespace honeypot

using namespace honeypot;

int32_t multiply_tall_plain(const multiply_tall_plain_t* d, void* queue) {
  return tall_plain<false>("multiply_tall_plain", *d, queue);
}

int32_t multiply_tall_taps(const multiply_tall_taps_t* d, void* queue) {
  const multiply_tall_plain_t plain{d->rows, 33280, 6656, d->scale, d->codes, d->scales, d->taps, d->output};
  return tall_plain<true>("multiply_tall_taps", plain, queue);
}

int32_t multiply_tall_split(const multiply_tall_split_t* d, void* queue) {
  constexpr char Door[] = "multiply_tall_split";
  if (const char* what = wrong(d->width, d->columns, d->kv_columns)) return refuse(Door, what);
  const Tall a{matrix(d->codes, d->scales, d->width), static_cast<const uint4*>(d->input), parts_of(*d), d->rows,
               2 * (d->columns + d->kv_columns) / Panel, 0, 0};
  return go<false>(Door, a, queue);
}

int32_t multiply_tall_silu(const multiply_tall_silu_t* d, void* queue) {
  constexpr char Door[] = "multiply_tall_silu";
  if (const char* what = wrong(d->width, d->columns)) return refuse(Door, what);
  const Part out{static_cast<half*>(d->output), d->columns, d->scale[0] * Undone};
  const Tall a{matrix(d->codes, d->scales, d->width), static_cast<const uint4*>(d->input), {out, {nullptr, 0, d->scale[1] * Undone}, {}, {}},
               d->rows, 2 * d->columns / Panel, 0, 0};
  return go<true>(Door, a, queue);
}
