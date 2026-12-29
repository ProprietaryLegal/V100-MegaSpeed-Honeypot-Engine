/* made by doors-make from kernels/round/doors.def. Do not change it here. */
#pragma once
#include <stddef.h>
#include <stdint.h>

/* The library gives this number back from round_doors(): the engine refuses one that was built for other doors. */
#define ROUND_DOORS 0x22113287212f10feull

#ifdef __cplusplus
extern "C" {
#define DOORS_CHECK static_assert
#else
#define DOORS_CHECK _Static_assert
#endif

uint64_t round_doors(void);
/* What must be ready once a card, before anything waits. 0 is good. */
int32_t round_open(void* queue);
/* Why the last call of this thread was not good. */
const char* round_why(void);

/* The launches that round_list() joined, 1 to 8 rows of one chat, or 1 to 16 of several or of the drafter, in one program. All its blocks are on the card at once */
typedef struct round_walk_t {
  int32_t steps; /* 1..=16384 */
  int32_t heads; /* 0..=32. of Q on this card, as round_list() says: 0, 8, 16 or 32 */
  int32_t cards; /* 1..=4. that share the model, as it says too: 1, 2 or 4. What they send each other goes to the mails that the launches named */
  int32_t several; /* 0..=2. as it says too: 0 rows of one chat, 1 of several, 2 of the drafter, on two or four cards */
  int32_t rows; /* 8..=16. and for how many rows the program is: 8, or 16 on two or four cards */
  const void* list; /* read: u8 [steps][192], at a multiple of 16. what round_list() wrote */
  void* counts; /* read and written: u32 [256], at a multiple of 16. zero before the first walk; every walk leaves them zero */
} round_walk_t;
DOORS_CHECK(sizeof(round_walk_t) == 40, "layout");
DOORS_CHECK(offsetof(round_walk_t, counts) == 32, "layout");
int32_t round_walk(const round_walk_t* d, void* queue);

/* One-card Qwen round for up to eight rows, made by round_qwen_list */
typedef struct round_qwen_t {
  int32_t steps; /* 1..=16384 */
  const void* list; /* read: u8 [steps][192], at a multiple of 16 */
  void* counts; /* read and written: u32 [256], at a multiple of 16 */
} round_qwen_t;
DOORS_CHECK(sizeof(round_qwen_t) == 24, "layout");
DOORS_CHECK(offsetof(round_qwen_t, counts) == 16, "layout");
int32_t round_qwen(const round_qwen_t* d, void* queue);

/* One Qwen round across two or four ranks, made by round_qwen_list */
typedef struct round_qwen_cards_t {
  int32_t steps; /* 1..=16384 */
  int32_t cards; /* 2..=4 */
  const void* list; /* read: u8 [steps][192], at a multiple of 16 */
  void* counts; /* read and written: u32 [256], at a multiple of 16 */
} round_qwen_cards_t;
DOORS_CHECK(sizeof(round_qwen_cards_t) == 24, "layout");
DOORS_CHECK(offsetof(round_qwen_cards_t, counts) == 16, "layout");
int32_t round_qwen_cards(const round_qwen_cards_t* d, void* queue);

/* Nano writes for one through thirty-two rows, joined by round_nano_list */
typedef struct round_nano_t {
  int32_t steps; /* 1..=16384 */
  int32_t rows; /* 8..=32. which program: as round_nano_list says it, 8 or 32 */
  const void* list; /* read: u8 [steps][192], at a multiple of 16 */
  void* counts; /* read and written: u32 [256], at a multiple of 16 */
} round_nano_t;
DOORS_CHECK(sizeof(round_nano_t) == 24, "layout");
DOORS_CHECK(offsetof(round_nano_t, counts) == 16, "layout");
int32_t round_nano(const round_nano_t* d, void* queue);

/* The drafter's launches of a Nano round: the keys of its rows and up to three guesses for each chat, joined by round_nano_list */
typedef struct round_nano_draft_t {
  int32_t steps; /* 1..=16384 */
  int32_t rows; /* 8..=32. which program, as for nano */
  const void* list; /* read: u8 [steps][192], at a multiple of 16 */
  void* counts; /* read and written: u32 [256], at a multiple of 16 */
} round_nano_draft_t;
DOORS_CHECK(sizeof(round_nano_draft_t) == 24, "layout");
DOORS_CHECK(offsetof(round_nano_draft_t, counts) == 16, "layout");
int32_t round_nano_draft(const round_nano_draft_t* d, void* queue);

#undef DOORS_CHECK
#ifdef __cplusplus
}
#endif
