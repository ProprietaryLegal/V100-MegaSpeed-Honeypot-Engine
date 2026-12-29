// SPDX-License-Identifier: Apache-2.0
// Included by delta.cu. The same four quarters reduce in the same order as
// verification, but the prompt carries just the final state across the door.
#pragma once

// Four warps work on 32 value columns. They share each query and key
// across those columns. A pad moves the four quarters to different banks.
struct Step {
  float4 key[4][9], query[4][9];
  float2 gates;
  float value[32];
};

template <int Cards>
__global__ void read_delta(Delta<Cards> a) {
  const int v = warp() * 8 + lane() % 8, head = v / 128;
  const int base = head * 16384 + (lane() / 8) * 4096 + v % 128;
  float4 state[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float* src = f(a.before) + base + i * 512;
    state[i] = make_float4(src[0], src[128], src[256], src[384]);
  }
  constexpr int Rows = 8;
  __shared__ Step steps[Rows];
  const int t = threadIdx.x, quarter = lane() / 8;
  const int col = blockIdx.x * 32;
  for (int first = 0; first < a.rows; first += Rows) {
    const int count = min(Rows, a.rows - first);
    __syncthreads();
#pragma unroll
    for (int j = 0; j < Rows; ++j) {
      if (j < count) {
        const float* q = f(a.scratch) + (first + j) * (8192 / Cards) + head / 2 * 128;
        reinterpret_cast<float*>(steps[j].query[t / 32])[lane()] = q[t];
        reinterpret_cast<float*>(steps[j].key[t / 32])[lane()] = q[t + (2048 / Cards)];
      }
    }
    if (t < count) steps[t].gates = static_cast<const float2*>(a.output)[(first + t) * (1024 / Cards) + head];
#pragma unroll
    for (int j = t / 32; j < Rows; j += 4) {
      if (j < count) steps[j].value[lane()] = f(a.scratch)[(first + j) * (8192 / Cards) + (4096 / Cards) + col + lane()];
    }
    __syncthreads();
#pragma unroll 1
    for (int j = 0; j < count; ++j) {
      const Step& now = steps[j];
      float dot = 0;
#pragma unroll
      for (int i = 0; i < 8; ++i) dot = product(dot, state[i], now.key[quarter][i]);
      const float decay = now.gates.x;
      const float update = (now.value[v % 32] - decay * reduce(dot)) * now.gates.y;
      float y = 0;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        gdn_upd_f4_1step(state[i], decay, update, now.key[quarter][i]);
        y = product(y, state[i], now.query[quarter][i]);
      }
      y = reduce(y) * rsqrtf(128.f);
      if (lane() < 8) f(a.scratch)[(first + j) * (8192 / Cards) + (4096 / Cards) + v] = y;
    }
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float* dst = f(a.matrices) + base + i * 512;
    dst[0] = state[i].x;
    dst[128] = state[i].y;
    dst[256] = state[i].z;
    dst[384] = state[i].w;
  }
}
