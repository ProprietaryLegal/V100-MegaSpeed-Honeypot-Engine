// SPDX-License-Identifier: Apache-2.0
#include "qwen_out.cuh"
#include <math_constants.h>
#include "../include/links_doors.h"

namespace honeypot::links {
namespace {
// A generation alongside each payload leaves all 32 bits available. A mail
// row carries 256 of these pairs. The same row can change jobs every turn.
enum class Job4 { Sum, Best, Scores, Pick };
struct Part {
  Mail m;
  int count;
  const unsigned* input;
  unsigned* output;
  const int* local;
  int first, width;
  const char *gate, *up;
};

template <Job4 Job, int Cards>
__global__ void exchange(Part p) {
  const Mail& m = p.m;
  if (m.box->fault) return;
  const int t = threadIdx.x;
  for (int row = blockIdx.x; row * 256 < p.count; row += gridDim.x) {
    const int i = row * 256 + t;
    unsigned& counter = m.head(row).turn[0];
    const unsigned turn = counter;
    if (i < p.count) {
      unsigned value;
      if constexpr (Job == Job4::Pick) {
        value = (i & 1) ? unsigned(p.local[i / 2]) : p.input[i / 2];
      } else if constexpr (Job == Job4::Best) {
        const int id = p.local[i / 2], col = id - p.first;
        value = (i & 1) ? unsigned(id) : (col < 0 || col >= p.width ? 0 : p.input[i / 2 * p.width + col]);
      } else {
        value = p.input[i];
      }
      const Epoch mine = (Epoch(turn + 1) << 32) | value;
#pragma unroll
      for (int k = 0; k < Cards; ++k) {
        if (k == m.rank) continue;
        auto dest = m.row(k, m.rank, row, turn) + 2 * t;
        asm volatile("st.relaxed.sys.global.u64 [%0], %1;" :: "l"(dest), "l"(mine) : "memory");
      }
      if constexpr (Job == Job4::Sum) {
        // The next operation on every rank is the shared SwiGLU. Request
        // both matrices after posting this stripe and before polling it.
        if (i < 16384) {
          asm volatile("prefetch.global.L2 [%0];" :: "l"(p.gate + i * 128) : "memory");
          asm volatile("prefetch.global.L2 [%0];" :: "l"(p.up + i * 128) : "memory");
        }
      }
      Epoch got[Cards];
      wait_for_all<Cards>(m, [&](int k) {
        if (k == m.rank) got[k] = mine;
        else {
          auto src = m.row(m.rank, k, row, turn) + 2 * t;
          asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(got[k]) : "l"(src) : "memory");
        }
      }, [&](int k) { return unsigned(got[k] >> 32) == turn + 1; });

      if constexpr (Job == Job4::Sum) {
        float sum = __uint_as_float(unsigned(got[0]));
#pragma unroll
        for (int k = 1; k < Cards; ++k) sum += __uint_as_float(unsigned(got[k]));
        p.output[i] = __float_as_uint(sum);
      } else if constexpr (Job == Job4::Scores) {
#pragma unroll
        for (int k = 0; k < Cards; ++k) p.output[k * p.count + i] = unsigned(got[k]);
      } else {
        // Even lanes carry scores, odd lanes the corresponding global IDs.
        int best = -1;
        float high = -CUDART_INF_F;
        bool valid = true;
#pragma unroll
        for (int k = 0; k < Cards; ++k) {
          const unsigned bits = unsigned(got[k]);
          const float score = __uint_as_float(__shfl_xor_sync((1u << p.count) - 1, bits, 1));
          valid &= int(bits) >= 0 && isfinite(score);
          if (score > high) { high = score; best = int(bits); }
        }
        if (i & 1) p.output[i / 2] = valid ? best : -1;
      }
    }
    __syncthreads();
    if (!t) counter = turn + 1;
  }
}

// Keep the whole grid resident on either board, including long reads.
template <Job4 Job, class Door>
int run(const char* name, const Door& d, int n, const void* input, void* output, void* queue,
        const int* local = nullptr, int first = 0, int width = 0) {
  const int rows = (n + 255) / 256;
  if (const char* error = wrong_mail(d, rows)) return refuse(name, error);
  if (d.columns != 1024) return refuse(name, "expected 256 stamped words per row");
  Part p{mail_of(d), n, static_cast<const unsigned*>(input), static_cast<unsigned*>(output), local, first, width, nullptr, nullptr};
  if constexpr (Job == Job4::Sum) {
    p.gate = static_cast<const char*>(d.gate);
    p.up = static_cast<const char*>(d.up);
  }
  const int grid = rows < 64 ? rows : 64;
  return d.cards == 2 ? launch(name, exchange<Job, 2>, grid, 256, p, queue)
                      : launch(name, exchange<Job, 4>, grid, 256, p, queue);
}

const Kernels kernels(exchange<Job4::Pick, 2>, exchange<Job4::Pick, 4>, exchange<Job4::Sum, 2>, exchange<Job4::Sum, 4>, exchange<Job4::Best, 2>,
                      exchange<Job4::Best, 4>, exchange<Job4::Scores, 2>, exchange<Job4::Scores, 4>);
}
}

using namespace honeypot;
using namespace honeypot::links;

int32_t links_qwen_sum(const links_qwen_sum_t* d, void* queue) {
  return run<Job4::Sum>("links_qwen_sum", *d, d->rows * 2048, d->routed, d->routed, queue);
}

int32_t links_qwen_scores(const links_qwen_scores_t* d, void* queue) {
  if (d->cards * d->width != 248320) return refuse("links_qwen_scores", "wrong shard width");
  return run<Job4::Scores>("links_qwen_scores", *d, d->rows * d->width / 2, d->input, d->output, queue);
}

int32_t links_qwen_best(const links_qwen_best_t* d, void* queue) {
  if (d->first * d->cards != d->rank * 248320 || d->width * d->cards > 248320)
    return refuse("links_qwen_best", "wrong shard");
  return run<Job4::Best>("links_qwen_best", *d, d->rows * 2, d->scores, d->best, queue,
                         static_cast<const int*>(d->local), d->first, d->width);
}

namespace {
template <int Cards>
int send_out(const links_qwen_out_t& d, void* queue) {
  const qwen::Out<Cards> out{d.rows, mail_of(d), static_cast<const half*>(d.input), static_cast<const half*>(d.matrix)};
  return qwen::post_rows<16 / Cards>("links_qwen_out", out, queue);
}
Kernels projections(dense::few<qwen::Out<2>, 8>, dense::many<qwen::Out<2>, 8>,
                    dense::few<qwen::Out<4>, 4>, dense::many<qwen::Out<4>, 4>);
}

int32_t links_qwen_out(const links_qwen_out_t* d, void* queue) {
  if (const char* error = qwen::wrong(*d)) return refuse("links_qwen_out", error);
  return d->cards == 2 ? send_out<2>(*d, queue) : send_out<4>(*d, queue);
}

int32_t links_qwen_pick(const links_qwen_pick_t* d, void* queue) {
  return run<Job4::Pick>("links_qwen_pick", *d, d->rows * 2, d->scores, d->best, queue, static_cast<const int*>(d->local));
}
