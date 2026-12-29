/* made by doors-make from kernels/draw/doors.def. Do not change it here. */
#pragma once
#include <stddef.h>
#include <stdint.h>

/* The library gives this number back from draw_doors(): the engine refuses one that was built for other doors. */
#define DRAW_DOORS 0x500311d454699820ull

#ifdef __cplusplus
extern "C" {
#define DOORS_CHECK static_assert
#else
#define DOORS_CHECK _Static_assert
#endif

uint64_t draw_doors(void);
/* What must be ready once a card, before anything waits. 0 is good. */
int32_t draw_open(void* queue);
/* Why the last call of this thread was not good. */
const char* draw_why(void);

/* Best 64 of each 4096 local columns, with global word numbers. One card before gathering */
typedef struct draw_tiles_t {
  int32_t rows; /* 1..=160 */
  int32_t columns; /* 1..=524288 */
  int32_t words; /* 1..=524288 */
  int32_t first; /* 0..=524287 */
  const void* scores; /* read: half [rows][columns], at a multiple of 16 */
  void* best; /* written: u64 [rows][up(columns, 4096) / 4096][64], at a multiple of 8. ordered half key above inverted word number, 0 empty, all ones fault */
} draw_tiles_t;
DOORS_CHECK(sizeof(draw_tiles_t) == 32, "layout");
DOORS_CHECK(offsetof(draw_tiles_t, best) == 24, "layout");
int32_t draw_tiles(const draw_tiles_t* d, void* queue);

/* Greedy or top_k 1 to 64. Draw from all cards' tiles together */
typedef struct draw_choose_t {
  int32_t rows; /* 1..=160 */
  int32_t columns; /* 1..=524288 */
  int32_t words; /* 1..=524288 */
  int32_t parts; /* 1..=4 */
  const void* best; /* read: u64 [parts][rows][up(columns, 4096) / 4096][64], at a multiple of 8 */
  const void* dice; /* read: u32 [rows][8], at a multiple of 4 */
  void* drawn; /* written: i32 [rows], at a multiple of 4. global word or -1 on fault */
} draw_choose_t;
DOORS_CHECK(sizeof(draw_choose_t) == 40, "layout");
DOORS_CHECK(offsetof(draw_choose_t, drawn) == 32, "layout");
int32_t draw_choose(const draw_choose_t* d, void* queue);

/* Every setting, including unlimited top_k. Draw from gathered scores, each row by a team of blocks */
typedef struct draw_pick_t {
  int32_t rows; /* 1..=160 */
  int32_t columns; /* 1..=524288 */
  int32_t words; /* 1..=524288 */
  int32_t parts; /* 1..=4 */
  const void* scores; /* read: half [parts][rows][columns], at a multiple of 16 */
  const void* dice; /* read: u32 [rows][8], at a multiple of 4 */
  void* board; /* work space: u64 [(768 * rows) + 480], at a multiple of 8. what the blocks tell each other */
  void* drawn; /* written: i32 [rows], at a multiple of 4. global word or -1 on fault */
} draw_pick_t;
DOORS_CHECK(sizeof(draw_pick_t) == 48, "layout");
DOORS_CHECK(offsetof(draw_pick_t, drawn) == 40, "layout");
int32_t draw_pick(const draw_pick_t* d, void* queue);

/* One sparse change per row and word, before the mask. Add bias, apply repetition, subtract frequency and presence */
typedef struct draw_adjust_t {
  int32_t rows; /* 1..=160 */
  int32_t columns; /* 1..=524288 */
  int32_t words; /* 1..=524288 */
  int32_t first; /* 0..=524287 */
  int32_t count; /* 1..=83886080 */
  const void* changes; /* read: u32 [count][5], at a multiple of 4. sorted unique (row, global word), then bias, repetition, total debit as f32 bits */
  void* scores; /* read and written: half [rows][columns], at a multiple of 16 */
} draw_adjust_t;
DOORS_CHECK(sizeof(draw_adjust_t) == 40, "layout");
DOORS_CHECK(offsetof(draw_adjust_t, scores) == 32, "layout");
int32_t draw_adjust(const draw_adjust_t* d, void* queue);

/* Forbid unmarked words on the listed rows. A zero bit sets the score to minus infinity without hiding faults */
typedef struct draw_mask_t {
  int32_t rows; /* 1..=160 */
  int32_t columns; /* 1..=524288 */
  int32_t words; /* 1..=524288 */
  int32_t first; /* 0..=524287 */
  int32_t count; /* 1..=160 */
  const void* which; /* read: u32 [count], at a multiple of 4. strictly increasing row numbers */
  const void* allowed; /* read: u64 [count][up(words, 64) / 64], at a multiple of 8. bit 0 is the first word */
  void* scores; /* read and written: half [rows][columns], at a multiple of 16 */
} draw_mask_t;
DOORS_CHECK(sizeof(draw_mask_t) == 48, "layout");
DOORS_CHECK(offsetof(draw_mask_t, scores) == 40, "layout");
int32_t draw_mask(const draw_mask_t* d, void* queue);

/* Drawn word then the best requested alternatives, in decreasing score order, for listed rows only */
typedef struct draw_logprobs_t {
  int32_t rows; /* 1..=160 */
  int32_t columns; /* 1..=524288 */
  int32_t words; /* 1..=524288 */
  int32_t parts; /* 1..=4 */
  int32_t count; /* 1..=160 */
  const void* requests; /* read: u32 [count][3], at a multiple of 4. row, n in 0..=20, basis (0 drawn distribution, 1 full eligible distribution) */
  const void* scores; /* read: half [parts][rows][columns], at a multiple of 16 */
  const void* dice; /* read: u32 [rows][8], at a multiple of 4 */
  const void* drawn; /* read: i32 [rows], at a multiple of 4 */
  void* logs; /* written: u32 [count][21][2], at a multiple of 4. i32 global word, f32 natural log. Unused (-1,-inf), fault in slot zero (-1,-inf) */
} draw_logprobs_t;
DOORS_CHECK(sizeof(draw_logprobs_t) == 64, "layout");
DOORS_CHECK(offsetof(draw_logprobs_t, logs) == 56, "layout");
int32_t draw_logprobs(const draw_logprobs_t* d, void* queue);

#undef DOORS_CHECK
#ifdef __cplusplus
}
#endif
