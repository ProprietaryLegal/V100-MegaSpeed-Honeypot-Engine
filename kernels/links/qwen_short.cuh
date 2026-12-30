// SPDX-License-Identifier: Apache-2.0
// PLI Labs. The mixer of 64 to 511 rows: 14 to 128 a card. inlet() of qwen_stripes.cuh would find work for no more than sixteen blocks; here a row is a block, and so are sixteen
// rows by 32 columns. The finished rows go out by the same outlet().
#pragma once

namespace stripes::few {
// Four numbers a thread to their four sums over the block; thread t gets sum t % 4.
__device__ __forceinline__ float four_sums(float4 v, float (&room)[32]) {
  const int l = threadIdx.x % 32, w = threadIdx.x / 32;
  const auto fold = [](bool second, float x, float y, int far) {
    const float mine = second ? y : x, other = second ? x : y;
    return mine + __shfl_xor_sync(~0u, other, far);
  };
  const auto down = [](float s) {
    s += __shfl_xor_sync(~0u, s, 4);
    s += __shfl_xor_sync(~0u, s, 8);
    return s + __shfl_xor_sync(~0u, s, 16);
  };
  const float s = down(fold(l & 2, fold(l & 1, v.x, v.y, 1), fold(l & 1, v.z, v.w, 1), 2));
  __syncthreads();
  if (l < 4) room[4 * w + l] = s;
  __syncthreads();
  return down(room[l]);
}

// A block a row, eight channels of all four streams a thread: the shares into the streams, their norms, the votes. What multiply() reads stays behind in the row's scratch: the
// streams as halves with their norms in them.
__global__ __launch_bounds__(256, 3) void add(Inlet in) {
  if (in.box->fault) return;
  const state_mix_t& a = in.mix;
  const int r = blockIdx.x, t = threadIdx.x;
  float* const wide = in.wide ? in.wide + size_t(r) * streams * Width + 8 * t : nullptr;
  half* const slim = in.slim + size_t(r) * streams * Width + 8 * t;
  const float4 gain = reinterpret_cast<const float4*>(f(a.gains))[r];
  uint4 part[Cards], scale[streams];
  Eight x[streams];
#pragma unroll
  for (int k = 0; k < Cards; ++k) part[k] = eight(in.shares[k] + size_t(r) * Width + 8 * t);
#pragma unroll
  for (int s = 0; s < streams; ++s) {
    x[s] = wide ? take(wide + s * Width) : open(eight(slim + s * Width));
    scale[s] = __ldg(reinterpret_cast<const uint4*>(h(a.norm) + s * Width + 8 * t));
  }
  Eight sum{};
#pragma unroll
  for (int k = 0; k < Cards; ++k) {
    const Eight v = open(part[k]);
#pragma unroll
    for (int i = 0; i < 8; ++i) sum[i] += v[i];
  }
  const auto update = [&](int s, float g) {
    float square = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      x[s][i] = fmaf(wide ? g : g * Low, sum[i], x[s][i]);
    }
    if (wide) put(wide + s * Width, x[s]);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (wide) x[s][i] *= Low;
      square = fmaf(x[s][i], x[s][i], square);
    }
    *reinterpret_cast<uint4*>(slim + s * Width) = close(x[s]);
    return square;
  };
  const float4 square{update(0, gain.x), update(1, gain.y), update(2, gain.z), update(3, gain.w)};
  __shared__ float room[32];
  // Every fourth thread has the norm of one stream; the others get it from their neighbours.
  const float mine = rsqrtf(four_sums(square, room) / Width + 1e-6f * Low * Low), next = __shfl_xor_sync(~0u, mine, 1);
  const float2 own = t & 1 ? make_float2(next, mine) : make_float2(mine, next);
  const float2 other = make_float2(__shfl_xor_sync(~0u, own.x, 2), __shfl_xor_sync(~0u, own.y, 2));
  const float2 low = t & 2 ? other : own, high = t & 2 ? own : other;
  half* const out = h(row(a, r)) + 8 * t;
  float4 votes{};
  const auto normalize = [&](int s, float inverse) {
    const Eight u = open(scale[s]);
    Eight v;
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = x[s][i] * inverse * (1.f + u[i]);
    *reinterpret_cast<uint4*>(out + s * Width) = close(v);
    if (!a.block) return;
    const auto vote = [&](int c, float sum) {
      const Eight w = open(__ldg(reinterpret_cast<const uint4*>(h(a.block) + (c * streams + s) * Width + 8 * t)));
#pragma unroll
      for (int i = 0; i < 8; ++i) sum = fmaf(w[i], v[i], sum);
      return sum;
    };
    votes = make_float4(vote(0, votes.x), vote(1, votes.y), vote(2, votes.z), vote(3, votes.w));
  };
  normalize(0, low.x);
  normalize(1, low.y);
  normalize(2, high.x);
  normalize(3, high.y);
  const float vote = four_sums(votes, room);
  if (t >= streams) return;
  f(a.gains)[r * streams + t] = a.block ? 2 * sigmoid(.25f * vote) : 0;
  row(a, r)[Few + t] = t < 2 ? (t ? low.y : low.x) : (t == 3 ? high.y : high.x);
}

// A warp takes sixteen rows by 32 columns of one stream. It keeps two tensor tiles and brings each column into registers once for both.
__global__ void multiply(state_mix_t a) {
  const int first = blockIdx.y * 16, stream = blockIdx.x % streams, start = blockIdx.x / streams * 32;
  const Seat seat(threadIdx.x);
  const auto of = [&](int r) { return h(row(a, min(r, a.rows - 1))) + stream * Width; };
  const half *x = of(first + seat.line), *y = of(first + 8 + seat.line);
  const half* column = h(a.down) + size_t(start + seat.group * 8 + seat.line) * (streams * Width) + stream * Width;
  Tile top{}, bottom{};
#pragma unroll 8
  for (int k = 0; k < Width; k += 8) {
    const uint4 b = eight(column + k);
    const auto add = [&](Tile& out, uint4 v) {
      out.add_row_column(make_uint2(v.x, v.y), make_uint2(b.x, b.y));
      out.add_row_column(make_uint2(v.z, v.w), make_uint2(b.z, b.w));
    };
    add(top, eight(x + k));
    add(bottom, eight(y + k));
  }
  const auto store = [&](int r, const Tile& v) {
    const auto two = [&](int r, float p, float q, float s, float t) {
      if (r >= a.rows) return;
      float* const to = row(a, r) + 4096 + rank * stream + start + seat.column;
      *reinterpret_cast<float2*>(to) = make_float2(p, q);
      *reinterpret_cast<float2*>(to + 4) = make_float2(s, t);
    };
    two(r, v.v0, v.v1, v.v4, v.v5);
    two(r + 2, v.v2, v.v3, v.v6, v.v7);
  };
  store(first + seat.row, top);
  store(first + 8 + seat.row, bottom);
}

// A row a block.
__global__ void middle(state_mix_t a) {
  const float* const y = row(a, blockIdx.x) + 4096 + threadIdx.x;
  h(row(a, blockIdx.x) + 8192)[threadIdx.x] = __float2half_rn(silu(.25f * ((y[0] + y[rank]) + (y[2 * rank] + y[3 * rank]))));
}

Kernels programs(add, multiply, middle);

int read(const Inlet& in, void* queue, const char* name) {
  const state_mix_t& a = in.mix;
  if (int e = launch(name, add, a.rows, 256, in, queue)) return e;
  if (int e = launch(name, multiply, dim3(rank / 32 * streams, (a.rows + 15) / 16), 32, a, queue)) return e;
  return launch(name, middle, a.rows, 256, a, queue);
}
}  // namespace stripes::few
