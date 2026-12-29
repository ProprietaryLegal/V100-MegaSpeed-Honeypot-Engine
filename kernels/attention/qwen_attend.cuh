// SPDX-License-Identifier: Apache-2.0
// Four keys per warp. Each eight-lane group owns four consecutive
// columns per lane. Finish the same 16,8,4,2,1 tree as attend_row.
__global__ void attend_round(A a) {
  const int r = blockIdx.y, head = blockIdx.x, t = threadIdx.x;
  half* out = h(a.output) + r * 4096 + head * 256;
  if (ints(a.places)[r] == -2) {
    out[t] = __float2half(0.f);
    return;
  }

  __shared__ int offsets[2051];
  __shared__ float peak[32];
  alignas(16) __shared__ float data[2052];
  const int end = *ints(a.first) + r + 1, groups = end / 4;
  const int length = min(groups, 512) * 4 + end % 4;
  for (int i = t; i < length; i += 256) {
    const int at = groups <= 512 ? i : i < 2048 ? 4 * ints(a.chosen)[r * 512 + i / 4] + i % 4 : groups * 4 + i - 2048;
    offsets[i] = (ints(a.table)[at / 16] * 16 + at % 16) * 512 + head / 8 * 256;
  }
  const int l = t % 8, group = t / 8;
  const unsigned mask = 0xffu << (group % 4 * 8);
  const auto* q = reinterpret_cast<const float4*>(f(a.sums) + stride * r + head * 256);
  float4 query[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) query[k] = q[k * 8 + l];
  __syncthreads();
  float high = -CUDART_INF_F;
  for (int i = group; i < length; i += 32) {
    const auto* key = reinterpret_cast<const uint2*>(h(a.keys) + offsets[i]);
    float d[4]{};
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const uint2 pair = __ldg(key + k * 8 + l);
      const float2 x = honeypot::as_floats(pair.x), y = honeypot::as_floats(pair.y);
      d[0] = fmaf(query[k].x, x.x, d[0]);
      d[1] = fmaf(query[k].y, x.y, d[1]);
      d[2] = fmaf(query[k].z, y.x, d[2]);
      d[3] = fmaf(query[k].w, y.y, d[3]);
    }
#pragma unroll
    for (int shift = 4; shift; shift >>= 1)
#pragma unroll
      for (int k = 0; k < 4; ++k) d[k] += __shfl_xor_sync(mask, d[k], shift, 8);
    if (!l) {
      const float x = ((d[0] + d[2]) + (d[1] + d[3])) / 16;
      data[i] = x;
      high = fmaxf(high, x);
    }
  }
  if (!l) peak[group] = high;
  __syncthreads();
  const float top = honeypot::warp_max(peak[lane()]);
  float mass = 0;
  for (int i = t; i < length; i += 256) {
    const float x = expf(data[i] - top);
    data[i] = x;
    mass += x;
  }
  const float inv = 1.f / sum(mass);

  // Interleave the independent loads while preserving the order in
  // which each warp contributes to the final vector.
  float acc[8]{};
#pragma unroll 4
  for (int i = t / 32; i < length; i += 8) {
    const uint4 v = __ldg(reinterpret_cast<const uint4*>(h(a.values) + offsets[i]) + lane());
    const float2 vals[] = {honeypot::as_floats(v.x), honeypot::as_floats(v.y),
                           honeypot::as_floats(v.z), honeypot::as_floats(v.w)};
    const float weight = data[i];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      acc[2 * j] += weight * vals[j].x;
      acc[2 * j + 1] += weight * vals[j].y;
    }
  }
  __syncthreads();
  auto* dest = reinterpret_cast<float4*>(data + 8 * t);
  dest[0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
  dest[1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
  __syncthreads();
  float v = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) v += data[i * 256 + t];
  const float gate = float(h(a.projected)[r * 9856 + head * 512 + 256 + t]);
  out[t] = gated_value(v, inv, gate);
}
