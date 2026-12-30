// SPDX-License-Identifier: Apache-2.0
// Exercise the actual host entry point of the joined program. No launch or card.
#include "../../round/list.h"
#include "../../include/links_doors.h"
#include "../../include/multiply_doors.h"
#include <cassert>
#include <initializer_list>
#include <cstdio>

int main() {
  alignas(16) unsigned char list[16 * ROUND_STEP_BYTES];
  alignas(16) unsigned char boxes[4][256];
  for (int cards : {2, 4}) for (int rows = 1; rows <= 16; ++rows) {
    multiply_twelve_split_t split{};
    split.width = 6656;
    split.columns = 4096 / cards;
    split.kv_columns = 128;
    split.parts = 16;
    split.rows = rows;
    links_twelve_t send{};
    send.rows = rows;
    send.width = 4096 / cards;
    send.parts = 16;
    send.columns = 6656;
    send.cards = cards;
    send.most = 80;
    send.post_eps = send.next_eps = 1e-6f;
    send.factor = .125f;
    send.mail0 = boxes[0];
    send.mail1 = boxes[1];
    if (cards == 4) {
      send.mail2 = boxes[2];
      send.mail3 = boxes[3];
    }
    multiply_twelve_rows_t head{};
    head.rows = rows;
    head.columns = 202240 / cards;
    head.width = 6656;
    head.parts = 16;
    multiply_silu_t gate{};
    gate.rows = rows;
    gate.columns = 19968 / cards;
    gate.width = 6656;
    gate.parts = cards;
    auto down = send;
    down.width = 19968 / cards;
    down.parts = 12;
    const round_launch_t calls[] = {{ROUND_TWELVE_SPLIT, &split}, {ROUND_TWELVE_SHARED, &send},
                                    {ROUND_SILU, &gate}, {ROUND_TWELVE_SHARED, &down}, {ROUND_TWELVE_ROWS, &head}};
    auto made = round_list(calls, 5, list, 16);
    assert(made.launches == 5 && made.steps == 8 && made.cards == cards && made.rows == (rows > 8 ? 16 : 8));
    down.parts = 16;  // no whole unit of 32 at that width
    assert(round_list(calls, 5, list, 16).launches == 3);
    down.parts = 12;
    multiply_twelve_silu_t pair{};
    pair.rows = rows;
    pair.columns = 19968 / cards;
    pair.width = 6656;
    pair.parts = 16;
    const round_launch_t all[] = {{ROUND_TWELVE_SPLIT, &split}, {ROUND_TWELVE_SHARED, &send},
                                  {ROUND_TWELVE_SILU, &pair}, {ROUND_TWELVE_SHARED, &down}, {ROUND_TWELVE_ROWS, &head}};
    made = round_list(all, 5, list, 16);
    assert(made.launches == 5 && made.steps == 8 && made.cards == cards);
    pair.columns -= 1;
    assert(round_list(all, 5, list, 16).launches == 2);
  }
  std::puts("32 mixed and 32 exact lists held and all 64 spoiled lists were refused");
}
