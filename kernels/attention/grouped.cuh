// SPDX-License-Identifier: Apache-2.0
// Several chats share one flat list of rows. Only the middle pass needs a grid per chat.
#pragma once

#include "chats.cuh"
#include "four_rows.cuh"

#include <type_traits>

namespace honeypot::grouped {

// The destination of each K and V is already in places, even for a split prompt.
template <class Form>
__global__ void store(Round a) {
  const int block = blockIdx.x, part = block - a.rows * Form::Groups;
  if (part < 0) {
    ready_queries<Form>(a, block % Form::Groups, block / Form::Groups);
    return;
  }
  keep_part<Form>(a, part);
}

template <class Form>
__global__ __launch_bounds__(Threads, 2) void watch(Rounds a) {
  __shared__ __align__(16) float room[RoomFloats];
  const int i = blockIdx.z;
  if (a.chat<Form>(i).rows) look<Form>([&] { return a.chat<Form>(i); }, [] { return Stand{int(blockIdx.y), int(blockIdx.x)}; }, room, [] {});
}

template <class Form>
__global__ __launch_bounds__(FourThreads, 4) void watch_four(Rounds a) {
  __shared__ __align__(16) half room[3 * 32 * Head];
  constexpr int Rows = RowsPerStrip<Form>;
  // One strip per chat plus one for each multiple of Rows it crosses. At most one is unused.
  const int strip = blockIdx.z, chat = a.owner<Rows>(strip);
  const int first = __ldg(a.starts + chat);
  const int base = (strip - chat - first / Rows) * Rows;
  const Round mine = a.chat<Form>(chat, first, __ldg(a.starts + chat + 1));
  if (base < mine.rows) four<Form>([&] { return mine; }, [&] { return Place{int(blockIdx.y), int(blockIdx.x), base}; }, room, [] {}, 0);
}

template <class Form>
__global__ void finish(Rounds a) {
  __shared__ __align__(16) float room[Form::Teams * 1024 + 8 * Head];
  constexpr int BlocksPerRow = 8 / Form::Teams;
  const int block = blockIdx.x, i = a.owner(block / BlocksPerRow);
  const int first = __ldg(a.starts + i);
  const Round mine = a.chat<Form>(i, first, __ldg(a.starts + i + 1));
  add_up<Form>(mine, blockIdx.y, block - first * BlocksPerRow, room);
}

template <class Form, class Door>
int32_t run(const char* door, const Door& d, const Round& all, void* queue) {
  const Rounds a{all, static_cast<const int*>(d.starts), static_cast<const int*>(d.whose), d.pages, d.chats};
  const int blocks = d.rows * Form::Groups + (d.rows + 7) / 8 * Form::KvHeads;
  if (int code = launch(door, store<Form>, blocks, Threads, all, queue)) return code;
  // Four warps double the blocks that fit at once. With one group and no window a long
  // history can leave the last wave half empty. MEASURED on V100, 2026-12-29, at 9 to 12 chats.
  const int wide_waves = (d.chats * Form::Tiles + Blocks - 1) / Blocks;
  const bool thin = std::is_same_v<Form, Slice<false, 1>> && wide_waves % 2 == 1;
  if (d.rows <= 2 * d.chats && !thin) {
    const dim3 grid(Form::Tiles, Form::KvHeads, d.chats + (d.rows - 1) / RowsPerStrip<Form>);
    if (int code = launch(door, watch_four<Form>, grid, FourThreads, a, queue)) return code;
  } else {
    const dim3 grid(Form::Tiles, Form::Groups, d.chats);
    if (int code = launch(door, watch<Form>, grid, Threads, a, queue)) return code;
  }
  return launch(door, finish<Form>, dim3(d.rows * 8 / Form::Teams, Form::Groups), Threads, a, queue);
}

}  // namespace honeypot::grouped
