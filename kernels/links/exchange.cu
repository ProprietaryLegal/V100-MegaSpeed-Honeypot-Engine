// SPDX-License-Identifier: Apache-2.0
#include "exchange.cuh"

namespace honeypot::links {
namespace {

struct Push {
  Group group;
  const uint4* input;
  int vectors;
};

__global__ void push(Push a) {
  const Group g = a.group;
  if (g.here()->fault) return;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < a.vectors)
    g.slot(g.peer(blockIdx.y), g.rank, g.here()->generation + 1)[i] = a.input[i];
}

// Neighbouring blocks use different links. Each destination receives
// only its contiguous rows at the front of the sender's usual slot.
__global__ void push_rows(Push a) {
  const Group g = a.group;
  if (g.here()->fault) return;
  const int to = g.peer(blockIdx.x);
  const int i = blockIdx.y * blockDim.x + threadIdx.x;
  if (i < a.vectors)
    g.slot(to, g.rank, g.here()->generation + 1)[i] = a.input[to * a.vectors + i];
}

struct Notice {
  Group group;
  uint4 shape;
  const unsigned* meta;
};

__global__ void announce(Notice a) {
  // A prompt can be received many orders after it left the previous board.
  // Match the chunk, first row and slot across all four gathered quarters.
  uint4 wanted = a.shape;
  if (a.meta && !a.group.here()->fault) {
    // The high nibble holds the field set and high stride bits.
    wanted.w = (wanted.z << 28) | (a.meta[1] << 8) | a.meta[6];
    wanted.y = a.meta[2];
    wanted.z = a.meta[3];
  }
  meet(a.group, wanted, 0, 1, a.meta ? Patience - 1000000 : Patience);
}

struct Sum {
  Group group;
  uint4* hidden;
  int vectors;
};

__global__ void reduce_rows(Sum a) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < a.vectors && !a.group.here()->fault) a.hidden[i] = total(a.group, a.hidden, i);
}

const Kernels kernels(push, push_rows, announce, reduce_rows);

} // namespace

int send(const Group& g, const void* input, int vectors, void* queue) {
  return launch("links_send", push, dim3((vectors + 255) / 256, g.cards - 1), 256,
                Push{g, static_cast<const uint4*>(input), vectors}, queue);
}

int publish(const Group& g, Shape s, void* queue, const void* meta) {
  return launch("links_publish", announce, 1, 1, Notice{g, described(g, s), static_cast<const unsigned*>(meta)}, queue);
}

} // namespace honeypot::links

using namespace honeypot;
using namespace honeypot::links;

uint64_t links_doors(void) { return LINKS_DOORS; }
int32_t links_open(void*) { return Kernels::bring("links_open"); }
const char* links_why(void) { return why; }

int32_t links_sum(const links_sum_t* d, void* queue) {
  if (const char* error = invalid(*d, size_t(d->rows) * d->width * 2)) return refuse("links_sum", error);
  if (d->width < 8 || d->width > 32768 || d->width % 8) return refuse("links_sum", "invalid width");
  const Group g = group(*d);
  const int n = d->rows * (d->width / 8);
  if (int code = send(g, d->hidden, n, queue)) return code;
  if (int code = publish(g, {Job::Sum, d->rows, d->width, 0, 0}, queue)) return code;
  return launch("links_sum", reduce_rows, (n + 255) / 256, 256, Sum{g, static_cast<uint4*>(d->hidden), n}, queue);
}

int32_t links_sum_rows(const links_sum_rows_t* d, void* queue) {
  if (const char* error = invalid(*d, 0)) return refuse(__func__, error);
  if (d->rows % d->cards) return refuse(__func__, "need equal row counts");
  if (d->width < 8 || d->width > 32768 || d->width % 8) return refuse(__func__, "invalid width");
  const Group g = group(*d);
  const int n = (d->rows / g.cards) * (d->width / 8);
  if (size_t(n) * sizeof(uint4) > size_t(g.stride)) return refuse(__func__, "slot too short for the rows");
  auto* hidden = static_cast<uint4*>(d->hidden);
  const dim3 grid(g.cards - 1, (n + 255) / 256);
  if (int code = launch(__func__, push_rows, grid, 256, Push{g, hidden, n}, queue)) return code;
  // The last field distinguishes a stripe from an all-reduce in the same epoch.
  if (int code = publish(g, {Job::Sum, d->rows, d->width, 0, 1}, queue)) return code;
  return launch(__func__, reduce_rows, (n + 255) / 256, 256, Sum{g, hidden + g.rank * n, n}, queue);
}

int32_t links_sum_posted(const links_sum_posted_t* d, void* queue) {
  if (const char* error = invalid_post(*d)) return refuse(__func__, error);
  const Group g = group(*d);
  const int n = owned(d->rows, g.rank) * (5120 / 8);
  if (int code = publish(g, {Job::Sum, d->rows, 5120, 0, 2}, queue)) return code;
  if (!n) return 0;
  return launch(__func__, reduce_rows, (n + 255) / 256, 256,
                Sum{g, static_cast<uint4*>(d->hidden), n}, queue);
}
