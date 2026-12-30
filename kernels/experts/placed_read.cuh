// SPDX-License-Identifier: Apache-2.0
namespace {
using ReadWithPlaces = experts_placed_read_t;
honeypot::Kernels placed_prompt(native_plan<32, ReadWithPlaces>, native_plan<40, ReadWithPlaces>,
                                native_strips<false, false, ReadWithPlaces>, native_strips<false, true, ReadWithPlaces>,
                                native_strips<true, false, ReadWithPlaces>, native_strips<true, true, ReadWithPlaces>);
}

int32_t experts_placed_read(const experts_placed_read_t* a, void* queue) {
  return (a->rows < ChunkFrom ? run<false, ReadWithPlaces> : run<true, ReadWithPlaces>)(__func__, *a, queue);
}

namespace {
// The first output rows held the gate lists until the last gate ran.
// Clear skipped routes here so the ordinary weighted join sees zero.
__global__ void omitted(Prefetch a) {
  const int pick = blockIdx.x;
  const int id = static_cast<const int*>(a.ids)[pick];
  if (unsigned(id) >= E || !static_cast<const unsigned*>(a.selected)[id]) return;
  auto* out = static_cast<uint2*>(a.output) + pick * (H / 4);
  for (int i = threadIdx.x; i < H / 4; i += blockDim.x) out[i] = make_uint2(0, 0);
}

honeypot::Kernels alongside(native_plan<32, Prefetch>, native_plan<40, Prefetch>,
                            native_strips<false, false, Prefetch>, native_strips<true, false, Prefetch>, omitted);

template <bool Chunk>
int32_t prefetch(const char* name, Prefetch a, void* queue) {
  constexpr int Blocks = Units * OnUnit, Threads = Shape<Chunk>::Threads;
  static_assert(CopyThreads % Threads == 0);
  const auto moves = admission(a);
  if (int e = keeper::withdraw(name, moves, queue, a.selected)) return e;
  if (int e = honeypot::launch(name, native_plan<Shape<Chunk>::Tall, Prefetch>, 1, 1024, a, queue)) return e;
  auto* stage = static_cast<Pending*>(a.output);
  auto* all = a.plan;
  a.plan = &stage->resident;
  if (int e = honeypot::launch(name, native_strips<Chunk, false, Prefetch>,
                               Blocks + CopyThreads / Threads, Threads, a, queue)) return e;
  if (int e = keeper::finish(name, moves, queue)) return e;
  ReadWithPlaces part{a.status, a.rows, a.hidden, a.ids, a.gate, a.gate_scale, a.down, a.down_scale,
                      &stage->rest, a.order, a.mid, a.output, a.slots, a.places, a.cache};
  if (int e = honeypot::launch(name, native_strips<Chunk, false, ReadWithPlaces>, Blocks, Threads, part, queue)) return e;
  part.plan = all;
  if (int e = honeypot::launch(name, native_strips<Chunk, true, ReadWithPlaces>, Blocks, Threads, part, queue)) return e;
  return a.selected ? honeypot::launch(name, omitted, a.rows * TOP, 128, a, queue) : 0;
}
}  // namespace

int32_t experts_prefetch_read(const experts_prefetch_read_t* a, void* queue) {
  return (a->rows < ChunkFrom ? prefetch<false> : prefetch<true>)(__func__, *a, queue);
}

namespace {
honeypot::Kernels two_banks(ahead::begin, ahead::complete, ahead::promote,
                           native_strips<false, false, ahead::Read>, native_strips<false, true, ahead::Read>,
                           native_strips<true, false, ahead::Read>, native_strips<true, true, ahead::Read>);

template<bool Chunk>
int32_t advance(const char* name, const ahead::Group& a, void* queue) {
  constexpr int Threads = Shape<Chunk>::Threads;
  constexpr int Blocks = Units * OnUnit + ahead::CopyThreads / Threads;
  const auto now = ahead::bank(a, a.layer);
  const auto next = ahead::bank(a, a.layer + 1);
  if (!a.index) {
    if (int e = honeypot::launch(name, ahead::begin, 1, E, a, queue)) return e;
    if (int e = honeypot::launch(name, ahead::complete, dim3(16, E), 128, a, queue)) return e;
  }
  auto r = ahead::planes(a, now.data, a.width);
  auto load = ahead::planes(a, a.future ? a.future : a.source, E);
  load.slots = a.width;
  load.cache = next.data;
  const ReadWithPlaces base{a.status, a.rows, a.hidden, a.ids, r.up, r.up_scale, r.down, r.down_scale,
                            a.plan, a.order, a.mid, a.output, a.slots, a.places, a.cache};
  const ahead::Read active{base, now.table, a.future ? next.table : nullptr, load, a.index, a.pieces};
  if (int e = honeypot::launch(name, native_plan<Shape<Chunk>::Tall, ReadWithPlaces>, 1, 1024, base, queue)) return e;
  if (int e = honeypot::launch(name, native_strips<Chunk, false, ahead::Read>, Blocks, Threads, active, queue)) return e;
  if (int e = honeypot::launch(name, native_strips<Chunk, true, ahead::Read>, Blocks, Threads, active, queue)) return e;
  if (a.index + 1 != a.pieces) return 0;
  if (int e = keeper::withdraw(name, r, queue)) return e;
  if (int e = honeypot::launch(name, ahead::promote, 160, 128, a, queue)) return e;
  return keeper::finish(name, r, queue);
}
}  // namespace

int32_t experts_ahead_read(const experts_ahead_read_t* a, void* queue) {
  if (a->index >= a->pieces || a->rows > a->group_rows || a->width + a->slots < E)
    return honeypot::refuse(__func__, "piece or bank outside the group");
  if ((a->future != nullptr) != (a->future_places != nullptr))
    return honeypot::refuse(__func__, "next layer needs both weights and directory");
  return (a->rows < ChunkFrom ? advance<false> : advance<true>)(__func__, *a, queue);
}
