// SPDX-License-Identifier: Apache-2.0
// A long history has too many index keys for one block per row. Keep
// up to 128 consecutive regions resident until their last tie is resolved. The temporary histogram fits in
// picked. Scores holds the threshold, remaining rank and regional counts.
// The otherwise idle output stores two half words per region until emit.
namespace regions {
using Query = attention_sparse_mqa_t;
constexpr int Parts = 128, Block = 256;
constexpr int Capacity = Threads * Run;
constexpr int Buckets = K / Block;
static_assert(Parts * Capacity == 1048576 && K == 2048);

__device__ int length(Query a, int r) {
  const int* p = ints(a.where_at) + 2 * r;
  return p[0] < 0 ? 0 : p[1] + 1;
}

__device__ unsigned* state(Query a, int r) {
  return static_cast<unsigned*>(a.scores) + r * K;
}

__device__ unsigned short* offsets(Query a, int r) {
  return static_cast<unsigned short*>(a.output) + r * a.heads * 256;
}

__device__ __forceinline__ void refine(Query a, int r, int shift) {
  const int first = Buckets * threadIdx.x;
  int* hist = ints(a.picked) + r * K + first;
  unsigned* s = state(a, r);
  unsigned want = s[1], prefix = s[0], sum = 0, bucket[Buckets];
#pragma unroll
  for (int i = 0; i < Buckets; ++i) {
    bucket[i] = hist[i];
    sum += bucket[i];
    hist[i] = 0;
  }
  unsigned prior = before<Block>(sum);
#pragma unroll
  for (int i = 0; i < Buckets; ++i) {
    if (prior < want && want <= prior + bucket[i]) {
      s[0] = prefix | (unsigned(first + i) << shift);
      s[1] = want - prior;
    }
    prior += bucket[i];
  }
}

// Reserve all better keys. Earlier regions take any available places at
// a tie first. Both the output offset and tie allowance fit in 16 bits.
__device__ __forceinline__ void place(Query a, int r, int parts) {
  const int t = threadIdx.x;
  unsigned* s = state(a, r);
  unsigned short* out = offsets(a, r);
  const unsigned pair = t < parts ? s[t + 2] : 0;
  const unsigned ahead = before<Block>(pair & 65535), equal = before<Block>(pair >> 16);
  if (t < parts) {
    const unsigned accepted = min(equal, s[1]);
    out[2 * t] = ahead + accepted;
    out[2 * t + 1] = s[1] - accepted;
  }
  if (!t) {
    out[2 * Parts] = s[0] & 65535;
    out[2 * Parts + 1] = s[0] >> 16;
  }
}

// One block keeps every bit of up to 8,192 scores. Only histograms and
// the counts of strictly better and equal keys cross block boundaries.
// Four groups of 32 blocks cover four 262,144-position queries together.
template <bool Compact>
__global__ __launch_bounds__(Block, 2) void held(Query a) {
  __shared__ Pool pool;
  const auto grid = cooperative_groups::this_grid();
  const int parts = gridDim.x, groups = gridDim.y;
  const int region = blockIdx.x, t = threadIdx.x;
  for (int first = 0; first < a.rows; first += groups) {
    const int row = first + blockIdx.y;
    const int n = row < a.rows ? length(a, row) : 0;
    const bool search = n > K;
    // No out-of-range pointer even for an idle block in the last batch.
    const int r = row < a.rows ? row : 0;
    int* selected = ints(a.picked) + r * K;
    unsigned* s = state(a, r);
    if (!region && row < a.rows) {
      for (int j = t; j < K; j += Block)
        selected[j] = search ? 0 : j < n ? j : -1;
      if (!t && search) {
        s[0] = 0;
        s[1] = K;
      }
    }
    // All blocks take this exit together, including when slots are mixed.
    bool any = false;
    for (int i = first; i < min(first + groups, a.rows); ++i) any |= length(a, i) > K;
    if (!any) continue;
    const int size = (n + parts - 1) / parts, start = region * size;
    const int count = search ? max(0, min(size, n - start)) : 0;
    if (count) {
      const Index index(a, r);
      const int slot = ints(a.where_at)[2 * r];
      for (int j = t / 32; j < count; j += Block / 32) {
        const unsigned key = index.key<Compact>(lookup<Compact>(a, slot, start + j) + 512);
        if (!lane()) pool.at(j) = key;
      }
    }
    grid.sync();
    // Reuse the old positions array as bins. No prior position is
    // needed in keep() because every key is still here, in time order.
    for (int shift = 21; shift >= 0; shift = shift == 21 ? 10 : shift - 10) {
      if (count) {
        const unsigned prefix = s[0];
        const unsigned mask = shift == 21 ? 0u : shift == 10 ? ~0u << 21 : ~0u << 10;
        const int bins = shift ? K : K / 2;
        for (int j = t; j < bins; j += Block) pool.prior[j] = 0;
        __syncthreads();
        for (int j = t; j < count; j += Block) {
          const unsigned key = pool.at(j);
          if ((key & mask) == prefix) atomicAdd(pool.prior + ((key >> shift) & (bins - 1)), 1);
        }
        __syncthreads();
        for (int j = t; j < bins; j += Block)
          if (pool.prior[j]) atomicAdd(selected + j, pool.prior[j]);
      }
      grid.sync();
      if (!region && search) refine(a, r, shift);
      grid.sync();
    }
    if (search) {
      const unsigned prefix = s[0];
      unsigned matched = 0;
      for (int j = t; j < count; j += Block) {
        const unsigned key = pool.at(j);
        matched += (key < prefix) + (unsigned(key == prefix) << 16);
      }
      const unsigned prior = before<Block>(matched);
      if (t == Block - 1) s[2 + region] = prior + matched;
    }
    grid.sync();
    if (!region && search) place(a, r, parts);
    grid.sync();
    if (count) {
      const unsigned short* out = offsets(a, r);
      const int at = r * K + out[2 * region];
      if (!t) {
        pool.bound = unsigned(out[2 * Parts]) | (unsigned(out[2 * Parts + 1]) << 16);
        pool.left = out[2 * region + 1];
      }
      __syncthreads();
      pool.keep<Block>(count, 0, start, ints(a.picked) + at, f(a.scores) + at);
    }
  }
}

template <bool Compact>
int select(Query a, void* queue) {
  const int per = (a.pages * 16 + Capacity - 1) / (Capacity);
  const int groups = std::min({a.rows, 8, Parts / per});
  const char* name = Compact ? "draft_nano_search" : "attention_sparse_mqa";
  return honeypot::launch_together(name, held<Compact>, dim3(Parts / groups, groups), Block, a, queue);
}
}  // namespace regions
