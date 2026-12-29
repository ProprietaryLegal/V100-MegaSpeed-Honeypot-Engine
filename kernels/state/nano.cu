// SPDX-License-Identifier: Apache-2.0
#include "nano_rows.cuh"

namespace {
using namespace honeypot::rows;
using honeypot::warp_sum;
using namespace honeypot::nano::state;
using honeypot::nano::Banks;

__global__ void triple(state_triple_t a) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  h(a.wide)[i] = h(a.input)[i / (3 * D) * D + i % D];
}

__global__ void read_three(state_read_three_t a) { read_row(a, blockIdx.x); }

__global__ void write_three(state_write_three_t a) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  float y = float(h(a.update)[i]);
  if (a.routed) y += float(h(a.routed)[i]);
  for (int s = 0; s < 3; ++s) {
    float keep = 1.f - .1f * sigmoid(-float(h(a.retention)[s]));
    half& x = h(a.wide)[(i / D * 3 + s) * D + i % D];
    x = keep * float(x) + 2.f * sigmoid(float(h(a.write)[s])) * y;
  }
}

__global__ void convolve(state_gdp_t a) {
  const int c = blockIdx.x * 256 + threadIdx.x;
  const int* span = ints(a.banked) + 4 * blockIdx.y;
  if (c < 704 * a.heads && span[2] >= 0) channel(a, span, c, nullptr);
}

__global__ void correct(state_gdp_t a) { correct_column(a, blockIdx.y, warp()); }

__global__ void finish(state_gdp_t a) {
  if (warp() < a.rows * a.heads) normalize(a, warp());
}

// One block owns all history, state and RMS outputs of a short head.
// Each warp updates adjacent columns in the external [128][64] matrix.
// The 32 warps also supply all four normalizers of up to eight rows.
__global__ void __launch_bounds__(1024) single(state_gdp_t a) {
  const int* span = ints(a.banked) + 4 * blockIdx.y;
  const int head = blockIdx.x, H = a.heads, t = threadIdx.x, w = t / 32;
  if (span[2] < 0) {
    if (t < span[1] * 64) {
      int off = ((span[0] + t / 64) * H + head) * 64 + t % 64;
      f(a.gated)[off] = 0;
      h(a.output)[off] = 0.f;
    }
    return;
  }
  __shared__ half filtered[8 * 704];
  __shared__ float gains[8][4], gates[8][4];
  if (t < 704) {
    int c = t < 128 ? head * 128 + t : t < 512 ? 128 * H + head * 384 + t - 128
                                               : 512 * H + head * 192 + t - 512;
    channel(a, span, c, filtered + t);
  }
  __syncthreads();
  if (w / 4 < span[1]) {
    const int j = w / 4, part = w % 4;
    float squares = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float value = float(filtered[j * 704 + part * 128 + k * 32 + lane()]);
      squares += value * value;
    }
    float gain = rsqrtf(warp_sum(squares) + 1.e-6f);
    if (!lane()) {
      gains[j][part] = gain;
      const half* raw = h(a.projected) + (span[0] + j) * H * 772;
      gates[j][part] = part ? sigmoid(float(raw[769 * H + head * 3 + part - 1])) : fade(a, head, raw);
    }
  }
  const int stride = H * 128 * 32;
  // Keep the external state row-major. Rotate column pairs through a
  // padded tile so every global load and store touches consecutive words.
  const Banks banks(span[3]);
  const auto bank = [&](int i) { return static_cast<float2*>(a.state) + (span[2] * Banks::Each + i) * stride + head * 128 * 32; };
  __shared__ float2 tile[128][33];
#pragma unroll
  for (int k = 0; k < 4; ++k) tile[k * 32 + w][lane()] = bank(banks.from)[k * 1024 + t];
  __syncthreads();
  float2 s[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) s[k] = tile[k * 32 + lane()][w];
  for (int j = 0; j < span[1]; ++j) {
    const int row = span[0] + j;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      s[k].x *= gates[j][0];
      s[k].y *= gates[j][0];
    }
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
      const int plane = (pass + 1) % 4;
      float2 dot = {};
      float part[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        part[k] = float(filtered[j * 704 + plane * 128 + k * 32 + lane()]);
        dot.x += s[k].x * part[k];
        dot.y += s[k].y * part[k];
      }
      const float gain = gains[j][plane];
      float x = __fmul_rn(warp_sum(dot.x), gain);
      float y = __fmul_rn(warp_sum(dot.y), gain);
      if (plane) {
        const half* v = &filtered[j * 704 + 512 + pass * 64 + 2 * w];
        x = (float(v[0]) - x) * gates[j][plane] * gain;
        y = (float(v[1]) - y) * gates[j][plane] * gain;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          s[k].x += x * part[k];
          s[k].y += y * part[k];
        }
      } else if (!lane()) {
        const int col = head * 64 + 2 * w;
        const half* z = h(a.projected) + row * H * 772 + 704 * H + col;
        float* out = f(a.gated) + row * H * 64 + col;
        out[0] = x * rsqrtf(128.f) * silu(float(z[0]));
        out[1] = y * rsqrtf(128.f) * silu(float(z[1]));
      }
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 4; ++k) tile[k * 32 + lane()][w] = s[k];
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float2 next = tile[k * 32 + w][lane()];
      bank(banks.behind(j, span[1]))[k * 1024 + t] = next;
      if (j + 1 == span[1] && banks.keeps) bank(Banks::Prompt)[k * 1024 + t] = next;
    }
  }
  __syncthreads();
  if (w < span[1]) normalize(a, (span[0] + w) * H + head);
}
honeypot::Kernels brought(triple, read_three, write_three, convolve, correct, finish, single);
}  // namespace

int32_t state_triple(const state_triple_t* d, void* queue) {
  return honeypot::launch("state_triple", triple, d->rows * 36, 256, *d, queue);
}
int32_t state_read_three(const state_read_three_t* d, void* queue) {
  return honeypot::launch("state_read_three", read_three, d->rows, 256, *d, queue);
}
int32_t state_write_three(const state_write_three_t* d, void* queue) {
  return honeypot::launch("state_write_three", write_three, d->rows * 12, 256, *d, queue);
}
int32_t state_gdp(const state_gdp_t* d, void* queue) {
  if (d->rows <= 8)
    return honeypot::launch("state_gdp", single, dim3(d->heads, d->groups), 1024, *d, queue);
  dim3 channels((d->heads * 704 + 255) / 256, d->groups);
  int code = honeypot::launch("state_gdp", convolve, channels, 256, *d, queue);
  if (code) return code;
  code = honeypot::launch("state_gdp", correct, dim3(d->heads * 8, d->groups), 256, *d, queue);
  if (code) return code;
  return honeypot::launch("state_gdp", finish, (d->rows * d->heads + 7) / 8, 256, *d, queue);
}
