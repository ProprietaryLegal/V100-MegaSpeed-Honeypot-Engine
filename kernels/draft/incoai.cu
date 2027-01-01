// SPDX-License-Identifier: Apache-2.0
// The IncoAI block has two KV heads, eight queries per head and a causal mask.
#include "window.cuh"
#include "silu.cuh"

namespace honeypot::drafting {
namespace {
constexpr int Width = 2048, Window = 2048, Slots = Window + 8, MaskId = 248077;

template<class D>
__global__ void normalized(D d) {
  const int row = blockIdx.x, lane = threadIdx.x;
  float* past = write<float>(d.past) + row * Width;
  float sq = 0;
  for (int c = lane; c < Width; c += 256) {
    float v;
    if constexpr (requires { d.table; }) {
      const int id = row ? MaskId : index_of(d.anchor, 0);
      v = unsigned(id) <= MaskId ? number(d.table, id * Width + c) : 0;
    } else {
      v = bf(fmaf(number(d.input, row * Width + c), d.scale, past[c]));
    }
    past[c] = v;
    sq = fmaf(v, v, sq);
  }
  __shared__ float sums[8];
  sq = warp_sum(sq);
  if (!(lane % 32)) sums[lane / 32] = sq;
  __syncthreads();
  const int i = lane % 32;
  const float inverse = rsqrtf(warp_sum(i < 8 ? sums[i] : 0.f) / Width + 1.e-6f);
  for (int c = lane; c < Width; c += 256)
    write<half>(d.output)[row * Width + c] = __float2half_rn(bf(past[c] * inverse * number(d.weight, c)));
}

template <int Kv, class D>
__global__ void keep(D d) {
  constexpr int W = Kv * Head;
  const int row = blockIdx.x;
  if (d.path && index_of(d.path, row) != row) return;
  const int slot = (index_of(d.first, 0) + row) % Slots;
  const int head = threadIdx.x / 32;
  turn(read<half>(d.k) + row * W + head * Head, d.weight, read<float>(d.angles) + row * Head,
       write<half>(d.keys) + slot * W + head * Head, 1.e-6f);
  for (int c = threadIdx.x; c < W; c += Kv * 32) write<half>(d.values)[slot * W + c] = read<half>(d.v)[row * W + c];
}

// Adjacent pairs of query heads use the same K,V head. Each warp loads
// its piece once, keeping the original order of operations for both heads.
__device__ __forceinline__ void causal_piece(const draft_causal_t& d) {
  const int lane = threadIdx.x % 32, item = blockIdx.x * 4 + threadIdx.x / 32;
  const int query = 2 * (item / 32), piece = item % 32, row = query / 16, kv = query % 16 / 8;
  const int root = index_of(d.first, 0) + (d.extra ? index_of(d.extra, 0) : 0);
  const int end = root + row + 1;
  float q[2][4], acc[2][4]{}, peak[2]{-FLT_MAX, -FLT_MAX}, sum[2]{};
#pragma unroll
  for (int h = 0; h < 2; ++h) {
#pragma unroll
    for (int i = 0; i < 4; ++i) q[h][i] = number(d.q, Head * (query + h) + i * 32 + lane);
  }
  for (int p = max(0, end - Window) + piece; p < end; p += 32) {
    const int at = (p < root ? p % Slots : p - root) * 256 + kv * Head + lane;
    const void* k = p < root ? d.keys : d.k;
    const void* v = p < root ? d.values : d.v;
    float key[4], value[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      key[i] = number(k, at + i * 32);
      value[i] = number(v, at + i * 32);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float dot = 0;
#pragma unroll
      for (int i = 0; i < 4; ++i) dot = fmaf(q[h][i], key[i], dot);
      const float score = warp_sum(dot) * (Log2OfE * rsqrtf(float(Head)));
      const float next = fmaxf(score, peak[h]), old = exp2_fast(peak[h] - next), weight = exp2_fast(score - next);
      sum[h] = fmaf(sum[h], old, weight);
      peak[h] = next;
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[h][i] = fmaf(weight, value[i], acc[h][i] * old);
    }
  }
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    float* out = write<float>(d.sums) + ((query + h) * 32 + piece) * Stride;
#pragma unroll
    for (int i = 0; i < 4; ++i) out[lane + 32 * i] = acc[h][i];
    if (!lane) { out[Head] = peak[h]; out[Head + 1] = sum[h]; }
  }
}

// The host supplies the view for each writer in the launch arguments.
// Only the grid changes. No chat reads another chat's ring or partial sums.
constexpr int MaxRings = 4;
struct Turns { draft_sized_turn_t chat[MaxRings]; };
struct Rings { draft_causal_t chat[MaxRings]; };

__global__ void causal(draft_causal_t d) { causal_piece(d); }
__global__ void causal_rings(Rings d) { causal_piece(d.chat[blockIdx.y]); }
__global__ void turn_rings(Turns d) {
  rotate<2>(d.chat[blockIdx.z], blockIdx.y, blockIdx.x * 8 + threadIdx.x / 32);
}

// One warp per possible successor. The previous word is known after each
// vote, so only sixteen edges are needed here, even for the last mask.
__global__ void chain(draft_chain_t d) {
  __shared__ float candidates[16];
  __shared__ int prev;
  int* answer = write<int>(d.answer);
  const int t = threadIdx.x, lane = t % 32, col = t / 32;
  if (!t) {
    answer[0] = 0;
    answer[1] = index_of(d.anchor, 0);
    prev = 0;
  }
  __syncthreads();
  for (int r = 0; r < d.steps; ++r) {
    const int a = r ? index_of(d.ids, (r - 1) * 16 + prev) : index_of(d.anchor, 0);
    const int b = index_of(d.ids, r * 16 + col);
    const int left = d.roots ? (r ? (r - 1) * 16 + prev : 0) : a;
    const int right = d.roots ? r * 16 + col : b;
    float dot = 0;
    if (unsigned(a) < MaskId && unsigned(b) < MaskId) {
      const void* book = !r && d.roots ? d.roots : d.before;
#pragma unroll
      for (int i = lane; i < 256; i += 32)
        dot = fmaf(number(book, left * 256 + i) * number(d.projected, r * 256 + i), number(d.after, right * 256 + i), dot);
    } else {
      dot = NAN;
    }
    dot = warp_sum(dot);
    if (!lane) candidates[col] = dot + read<float>(d.scores)[r * 16 + col];
    __syncthreads();
    if (!t) {
      int best = 0;
      bool valid = true;
      for (int i = 0; i < 16; ++i) {
        valid &= isfinite(candidates[i]);
        if (candidates[i] > candidates[best]) best = i;
      }
      if (valid) ++answer[0];
      answer[2 + r] = index_of(d.ids, r * 16 + best);
      answer[2 + d.steps + r] = r;
      prev = best;
    }
    __syncthreads();
  }
}

const Kernels kernels(normalized<draft_dense_seed_t>, normalized<draft_dense_join_t>, keep<2, draft_dense_keep_t>, keep<4, draft_dense_keep_four_t>, causal, combine<2, draft_causal_t>,
                      chain, turn_rings, causal_rings, combine<2, draft_qwen_rings_t>);
}
}
using namespace honeypot;
using namespace honeypot::drafting;
int32_t draft_dense_seed(const draft_dense_seed_t* d, void* queue) {
  if (d->rows < 2 || d->rows > 8) return refuse("draft_dense_seed", "expected 2 to 8 rows");
  return launch("draft_dense_seed", normalized<draft_dense_seed_t>, d->rows, 256, *d, queue);
}
int32_t draft_dense_join(const draft_dense_join_t* d, void* queue) {
  if (d->rows < 2 || d->rows > 8 || !isfinite(d->scale)) return refuse("draft_dense_join", "bad block or scale");
  return launch("draft_dense_join", normalized<draft_dense_join_t>, d->rows, 256, *d, queue);
}
int32_t draft_dense_keep(const draft_dense_keep_t* d, void* queue) {
  if (d->rows < 1 || d->rows > Window) return refuse("draft_dense_keep", "at most one window");
  return launch("draft_dense_keep", keep<2, draft_dense_keep_t>, d->rows, 64, *d, queue);
}
int32_t draft_dense_keep_four(const draft_dense_keep_four_t* d, void* queue) {
  if (d->rows < 1 || d->rows > Window) return refuse("draft_dense_keep_four", "at most one window");
  if (bad_ptr(d->first, 4) || bad_opt(d->path, 4) || bad_ptrs(d->angles, d->weight, d->k, d->v, d->keys, d->values))
    return refuse("draft_dense_keep_four", "null or misaligned pointer");
  return launch("draft_dense_keep_four", keep<4, draft_dense_keep_four_t>, d->rows, 128, *d, queue);
}
int32_t draft_causal(const draft_causal_t* d, void* queue) {
  if (d->rows < 2 || d->rows > 8) return refuse("draft_causal", "expected 2 to 8 rows");
  if (int code = launch("draft_causal", causal, d->rows * 8 * 8, 128, *d, queue)) return code;
  return launch("draft_causal", combine<2, draft_causal_t>, d->rows * 16, 128, *d, queue);
}
int32_t draft_qwen_rings(const draft_qwen_rings_t* d, void* queue) {
  constexpr char Door[] = "draft_qwen_rings";
  if (d->rows < 2 || d->rows > 8 || d->chats < 2 || d->chats > MaxRings)
    return refuse(Door, "expected two to four writers with two to eight rows each");
  const void* first[] = {d->first0, d->first1, d->first2, d->first3};
  const void* extra[] = {d->extra0, d->extra1, d->extra2, d->extra3};
  const void* angles[] = {d->angles0, d->angles1, d->angles2, d->angles3};
  const void* ring[] = {d->ring0, d->ring1, d->ring2, d->ring3};
  Turns turns{};
  Rings rings{};
  for (int i = 0; i < MaxRings; ++i) {
    if (i >= d->chats) {
      if (first[i] || angles[i] || ring[i] || extra[i]) return refuse(Door, "unexpected writer");
      continue;
    }
    if (!first[i] || !angles[i] || !ring[i]) return refuse(Door, "missing writer position, angles or ring");
    const int row = i * d->rows;
    auto* q = static_cast<half*>(d->q) + row * Width;
    auto* k = static_cast<half*>(d->k) + row * 256;
    const auto* v = static_cast<const half*>(d->v) + row * 256;
    turns.chat[i] = {16, 2, 1.e-6f, 1, d->rows, extra[i], angles[i], d->q_norm, d->k_norm, q, k};
    const auto* values = static_cast<const half*>(ring[i]) + Slots * 256;
    auto* sums = static_cast<float*>(d->sums) + row * 16 * Pieces<2> * Stride;
    rings.chat[i] = {d->rows, first[i], extra[i], ring[i], values, q, k, v, sums, static_cast<half*>(d->output) + row * Width};
  }
  if (int code = launch(Door, turn_rings, dim3(3, d->rows, d->chats), 256, turns, queue)) return code;
  if (int code = launch(Door, causal_rings, dim3(d->rows * 8 * 8, d->chats), 128, rings, queue)) return code;
  return launch(Door, combine<2, draft_qwen_rings_t>, d->chats * d->rows * 16, 128, *d, queue);
}
int32_t draft_chain(const draft_chain_t* d, void* queue) {
  if (d->steps < 1 || d->steps > 7 || d->entries != (d->roots ? d->steps * 16 : 248320))
    return refuse("draft_chain", "expected local books or selected rows");
  return launch("draft_chain", chain, 1, 512, *d, queue);
}
