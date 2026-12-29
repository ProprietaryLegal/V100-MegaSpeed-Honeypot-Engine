// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace local_mix {
using namespace honeypot::mix;
using honeypot::rows::lane;

struct ReadRows { Mail mail; state_mix_t mix; float* wide; };

// One block can keep all four streams of a row. Each lane receives
// eight sums, rounding them to half at the same point as reduce.
template <int Cards>
__global__ void receive(ReadRows a) {
  if (a.mail.box->fault) return;
  const int r = blockIdx.x, t = threadIdx.x;
  float result[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) result[i] = float(received<Cards>(a.mail, r * 8 + i, t));
  __syncthreads();
  if (t < 8) ++a.mail.head(r * 8 + t).turn[0];
  float* work = row(a.mix, r);
#pragma unroll 1
  for (int s = 0; s < streams; ++s) {
    const float gain = f(a.mix.gains)[r * streams + s];
    float values[8], norm = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float& dst = a.wide[(r * streams + s) * channels + t + 256 * i];
      values[i] = dst + gain * result[i];
      dst = values[i];
      norm += values[i] * values[i];
    }
    const float inv = rsqrtf(rows::sum(norm) / channels + 1e-6f);
    if (!t) work[8192 + rank / 2 + s] = inv;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int j = s * channels + t + 256 * i;
      h(work)[j] = __float2half_rn(values[i] * inv * (1.f + float(h(a.mix.norm)[j])));
    }
  }
}

// Launch the gain columns alongside the two full tiles. The final read
// has no gain matrix and needs only the first two tiles.
struct Product : state_mix_t {
  static constexpr int width = channels, columns = mix::columns;
  __device__ uint4 left(int r, int k) const {
    return dense::eight(h(row(*this, r)) + blockIdx.z * width + k);
  }
  __device__ uint4 right(int c, int k) const {
    const int j = blockIdx.z * width + k;
    if (c < rank) return dense::eight(h(down) + c * 8192 + j);
    if (c < rank + streams) return dense::eight(h(block) + (c - rank) * 8192 + j);
    return {};
  }
  __device__ void store(int r, int c, float x, float y) const {
    float* out = row(*this, r) + 4096 + mix::columns * blockIdx.z + c;
    out[0] = x;
    out[1] = y;
  }
};

__global__ void complete(state_mix_t a) { mix::finish(a, blockIdx.x); }

// One output lane keeps two neighbouring channels through all four
// streams. The two eight-column groups at offsets 0 and 32 provide the
// four pairs in stream order. No shuffles or mask workspace are needed.
struct Stage {
  uint4 x[64][4], w[128][4];
};

__global__ __launch_bounds__(256, 2) void blend(UpPanel a) {
  __shared__ Stage stage[2];
  const int t = threadIdx.x, warp = t / 32;
  const Seat seat(t % 32);
  const int first = blockIdx.y * 64, channel = blockIdx.x * 32;
  const int y = (warp / 2) * 16, x = (warp % 2) * 64;
  const int line = t / 4, vector = t % 4;
  uint4 left, right[2];
  const auto fetch = [&](int step) {
    const int k = step * 32 + vector * 8;
    left = first + line < a.rows ? a.left(first + line, k) : uint4{};
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int s = line / 4 % 2 + 2 * (line / 32);
      const int c = channel + j * 16 + (line / 8 % 4) * 4 + line % 4;
      right[j] = a.right(s * channels + c, k);
    }
  };
  const auto put = [&](Stage& tile) {
    const int k = dense::Stage::slot(line, vector);
    tile.x[line][k] = left;
    tile.w[line][k] = right[0];
    tile.w[line + 64][k] = right[1];
  };
  fetch(0);
  put(stage[0]);
  Tile total[2][2]{}, part[2][2]{};
  __syncthreads();
  // Match the four 64-term pieces of the normal mixer exactly.
#pragma unroll 1
  for (int step = 0; step < 8; ++step) {
    if (step < 7) fetch(step + 1);
    const Stage& now = stage[step & 1];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int c = x + seat.group * 8 + seat.line;
      const int at = dense::Stage::slot(c, k);
      const uint4 b[2] = {now.w[c][at], now.w[c + 32][at]};
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int r = y + i * 8 + seat.line;
        const uint4 v = now.x[r][dense::Stage::slot(r, k)];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          part[i][j].add_row_column(make_uint2(v.x, v.y), make_uint2(b[j].x, b[j].y));
          part[i][j].add_row_column(make_uint2(v.z, v.w), make_uint2(b[j].z, b[j].w));
        }
      }
    }
    if (step & 1) {
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          total[i][j].add(part[i][j]);
          part[i][j].clear();
        }
    }
    if (step < 7) put(stage[(step + 1) & 1]);
    __syncthreads();
  }
  const int c = channel + (warp % 2) * 16 + seat.group * 4 + (t & 2);
  const auto write = [&](int r, float2 g0, float2 g1, float2 g2, float2 g3) {
    if (r >= a.rows) return;
    const float2 mask[] = {g0, g1, g2, g3};
    float u = 0, v = 0;
#pragma unroll
    for (int s = 0; s < streams; ++s) {
      const float l = a.normalized(r, s, c), m = a.normalized(r, s, c + 1);
      const float p = sigmoid(mask[s].x), q = sigmoid(mask[s].y);
      u = s ? fmaf(l, p, u) : l * p;
      v = s ? fmaf(m, q, v) : m * q;
    }
    h(a.hidden)[r * channels + c] = __float2half_rn(.25f * u);
    h(a.hidden)[r * channels + c + 1] = __float2half_rn(.25f * v);
  };
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int r = first + y + i * 8 + seat.row;
    const Tile& l = total[i][0];
    const Tile& m = total[i][1];
    write(r, make_float2(l.v0, l.v1), make_float2(l.v4, l.v5), make_float2(m.v0, m.v1), make_float2(m.v4, m.v5));
    write(r + 2, make_float2(l.v2, l.v3), make_float2(l.v6, l.v7), make_float2(m.v2, m.v3), make_float2(m.v6, m.v7));
  }
}

Kernels programs(receive<2>, receive<4>, dense::many<Product, 8>, complete, blend);
int run(const links_qwen_long_mix_t& d, Mail m, void* queue) {
  constexpr auto name = "links_qwen_long_mix";
  const state_mix_t a{d.owned, d.wide, d.norm, d.down, d.up, d.block, d.hidden, d.gains, d.scratch};
  const ReadRows input{m, a, static_cast<float*>(d.wide)};
  if (int e = launch(name, d.cards == 2 ? receive<2> : receive<4>, d.owned, 256, input, queue)) return e;
  const int bands = (d.owned + 127) / 128;
  const dim3 tiles(d.block ? 3 : 2, bands, streams);
  if (int e = launch(name, dense::many<Product, 8>, tiles, 256, Product{a}, queue)) return e;
  if (int e = launch(name, complete, d.owned, 256, a, queue)) return e;
  return launch(name, blend, dim3(64, (d.owned + 63) / 64), 256, UpPanel{a}, queue);
}
}  // namespace local_mix
