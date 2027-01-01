/* made by doors-make from kernels/head/doors.def. Do not change it here. */
#pragma once
#include <stddef.h>
#include <stdint.h>

/* The library gives this number back from head_doors(): the engine refuses one that was built for other doors. */
#define HEAD_DOORS 0x5221ea81cd920d9full

#ifdef __cplusplus
extern "C" {
#define DOORS_CHECK static_assert
#else
#define DOORS_CHECK _Static_assert
#endif

uint64_t head_doors(void);
/* What must be ready once a card, before anything waits. 0 is good. */
int32_t head_open(void* queue);
/* Why the last call of this thread was not good. */
const char* head_why(void);

/* Scores as the model means them, cap * tanh(score / cap), and the best word of each row; of equal scores the lower number wins. One program */
typedef struct head_capped_t {
  int32_t rows; /* 1..=160 */
  int32_t columns; /* 32..=524288. a multiple of 8 */
  int32_t words; /* 1..=524288. columns that stand for a word; what lies behind them only fills the last panel and gets -inf */
  float cap;
  void* scores; /* read and written: half [rows][columns], at a multiple of 16 */
  void* found; /* work space: u64 [160], at a multiple of 8 */
  void* best; /* written: i32 [rows], at a multiple of 4. -1: a score of this row is no number; then something before has gone wrong */
} head_capped_t;
DOORS_CHECK(sizeof(head_capped_t) == 40, "layout");
DOORS_CHECK(offsetof(head_capped_t, best) == 32, "layout");
int32_t head_capped(const head_capped_t* d, void* queue);

/* Uncapped FP32 logits, greatest wins, lower word on tie, -1 on nonfinite */
typedef struct head_greedy_half_t {
  int32_t rows; /* 1..=8 */
  int32_t columns; /* 1..=248320 */
  int32_t first; /* 0..=248319. zero on one rank, rank*62080 on four */
  const void* input; /* read: half [rows][2048], at a multiple of 16 */
  const void* matrix; /* read: half [columns][2048], at a multiple of 16 */
  void* scores; /* written: f32 [rows][columns], at a multiple of 4 */
  void* best; /* written: i32 [rows], at a multiple of 4. global IDs, compare winning scores across ranks on TP4 */
} head_greedy_half_t;
DOORS_CHECK(sizeof(head_greedy_half_t) == 48, "layout");
DOORS_CHECK(offsetof(head_greedy_half_t, best) == 40, "layout");
int32_t head_greedy_half(const head_greedy_half_t* d, void* queue);

/* Uncapped FP32 projection and best per group of 64 vocabulary rows */
typedef struct head_shortlist_t {
  int32_t rows; /* 1..=160 */
  int32_t count; /* 1..=4096 */
  int32_t columns; /* 65536..=131072 */
  int32_t first; /* 0..=196608 */
  const void* ask; /* read: i32 [rows], at a multiple of 4 */
  const void* input; /* read: half [count][3072], at a multiple of 16 */
  const void* matrix; /* read: half [columns][3072], at a multiple of 16 */
  void* offers; /* written: u64 [rows][columns / 4096][64], at a multiple of 8 */
} head_shortlist_t;
DOORS_CHECK(sizeof(head_shortlist_t) == 48, "layout");
DOORS_CHECK(offsetof(head_shortlist_t, offers) == 40, "layout");
int32_t head_shortlist(const head_shortlist_t* d, void* queue);

/* TP4 Nano proposals: four-bit codes in the reduced basis, and in full the two words that look best in each of 160 parts */
typedef struct head_guess_t {
  int32_t rows; /* 1..=160 */
  int32_t first; /* 0..=196608 */
  const void* input; /* read: half [rows][3072], at a multiple of 16 */
  const void* projected; /* read: half [rows][768], at a multiple of 16 */
  const void* codes; /* read: u8 [65536][384], at a multiple of 16 */
  const void* scales; /* read: f32 [65536][2], at a multiple of 4 */
  const void* matrix; /* read: half [65536][3072], at a multiple of 16 */
  void* offers; /* written: u64 [rows][128], at a multiple of 8 */
} head_guess_t;
DOORS_CHECK(sizeof(head_guess_t) == 56, "layout");
DOORS_CHECK(offsetof(head_guess_t, offers) == 48, "layout");
int32_t head_guess(const head_guess_t* d, void* queue);

/* Choose the greatest FP32 score over the gathered vocabulary shards */
typedef struct head_winner_t {
  int32_t rows; /* 1..=160 */
  int32_t cards; /* 2..=4 */
  int32_t columns; /* 4096..=131072 */
  const void* offers; /* read: u64 [cards][rows][columns / 4096][64], at a multiple of 8 */
  void* best; /* written: i32 [rows], at a multiple of 4. smallest ID on ties, -1 on any invalid group */
} head_winner_t;
DOORS_CHECK(sizeof(head_winner_t) == 32, "layout");
DOORS_CHECK(offsetof(head_winner_t, best) == 24, "layout");
int32_t head_winner(const head_winner_t* d, void* queue);

/* Scan signed QPN4, then score up to 64 candidates per row from FP16 */
typedef struct head_scan_t {
  int32_t rows; /* 1..=8 */
  int32_t columns; /* 62080..=248320 */
  int32_t live; /* 1..=248320 */
  int32_t first; /* 0..=186240 */
  int32_t take; /* 1..=16 */
  const void* input; /* read: half [rows][2048], at a multiple of 16 */
  const void* panel; /* read: u8 [columns][1088], at a multiple of 16 */
  const void* matrix; /* read: half [columns][2048], at a multiple of 16 */
  void* partial; /* work space: u32 [8][320][8], at a multiple of 4 */
  void* scores; /* written: f32 [rows][take], at a multiple of 4 */
  void* ids; /* written: i32 [rows][take], at a multiple of 4 */
} head_scan_t;
DOORS_CHECK(sizeof(head_scan_t) == 72, "layout");
DOORS_CHECK(offsetof(head_scan_t, ids) == 64, "layout");
int32_t head_scan(const head_scan_t* d, void* queue);

/* Nano's next word of up to sixteen rows over four cards in one launch: the greatest FP32 score, that of shortlist, links.tiles and winner to the last bit. Six-bit codes say which words cannot win, the others are multiplied in full, and the cards tell each other what they have */
typedef struct head_nano_sift_t {
  int32_t rank; /* 0..=3 */
  int32_t rows; /* 1..=16 */
  int32_t count; /* 1..=4096 */
  void* state; /* read and written: u8 [256], at a multiple of 16 */
  void* post0; /* read and written: u8 [123136], at a multiple of 16 */
  void* post1; /* read and written: u8 [123136], at a multiple of 16 */
  void* post2; /* read and written: u8 [123136], at a multiple of 16 */
  void* post3; /* read and written: u8 [123136], at a multiple of 16 */
  const void* ask; /* read: i32 [rows], at a multiple of 4 */
  const void* input; /* read: half [count][3072], at a multiple of 16 */
  const void* codes; /* read: u8 [65536][2304], at a multiple of 16. place p has the card's word 40503 p mod 65536, so that words beside each other are far apart; strips of eight, crates/layers/src/codes.rs */
  const void* scales; /* read: f32 [65536][2], at a multiple of 16. in the same order: of a word's codes, and the length of what they get wrong */
  const void* matrix; /* read: half [65536][3072], at a multiple of 16. in the words' own order */
  void* best; /* written: i32 [rows], at a multiple of 4. -1 if a score of the row is no number */
} head_nano_sift_t;
DOORS_CHECK(sizeof(head_nano_sift_t) == 104, "layout");
DOORS_CHECK(offsetof(head_nano_sift_t, best) == 96, "layout");
int32_t head_nano_sift(const head_nano_sift_t* d, void* queue);

/* The next word of up to sixteen rows over four cards in one launch: the greatest FP32 score, that of greedy_half and links.qwen_best to the last bit. Six-bit codes say which words cannot win, the others are multiplied in full, and the cards tell each other what they have */
typedef struct head_qwen_sift_t {
  int32_t rank; /* 0..=3 */
  int32_t rows; /* 1..=16 */
  int32_t columns; /* 80..=62080. of this card's that are words; the last card has some that are none */
  void* state; /* read and written: u8 [256], at a multiple of 16 */
  void* post0; /* read and written: u8 [123136], at a multiple of 16 */
  void* post1; /* read and written: u8 [123136], at a multiple of 16 */
  void* post2; /* read and written: u8 [123136], at a multiple of 16 */
  void* post3; /* read and written: u8 [123136], at a multiple of 16 */
  const void* input; /* read: half [rows][2048], at a multiple of 16 */
  const void* codes; /* read: u8 [62080][1536], at a multiple of 16. of the card's words number 0, 80, 160 ... 62000, 1, 81 ...; strips of eight, crates/layers/src/codes.rs */
  const void* scales; /* read: f32 [62080][2], at a multiple of 16. in the same order: of a word's codes, and the length of what they get wrong */
  const void* matrix; /* read: half [62080][2048], at a multiple of 16. in the words' own order */
  void* best; /* written: i32 [rows], at a multiple of 4. -1 if a score of the row is no number */
} head_qwen_sift_t;
DOORS_CHECK(sizeof(head_qwen_sift_t) == 96, "layout");
DOORS_CHECK(offsetof(head_qwen_sift_t, best) == 88, "layout");
int32_t head_qwen_sift(const head_qwen_sift_t* d, void* queue);

/* The next word of up to sixteen rows on one card in one launch: the greatest FP32 score, that of greedy_half to the last bit. Six-bit codes say which words cannot win, the others are multiplied in full */
typedef struct head_qwen_sift_one_t {
  int32_t rows; /* 1..=16 */
  int32_t columns; /* 80..=248320. live words; what lies behind them never wins */
  void* state; /* read and written: u8 [256], at a multiple of 16 */
  void* post; /* read and written: u8 [61696], at a multiple of 16 */
  const void* input; /* read: half [rows][2048], at a multiple of 16 */
  const void* codes; /* read: u8 [248320][1536], at a multiple of 16. [block 0..80][quarter 0..4][own 0..776]: word = block + (own * 4 + quarter) * 80; strips of eight */
  const void* scales; /* read: f32 [248320][2], at a multiple of 16. in the same order: of a word's codes, and the length of what they get wrong */
  const void* matrix; /* read: half [248320][2048], at a multiple of 16. in the words' own order */
  void* best; /* written: i32 [rows], at a multiple of 4. -1 if a score of the row is no number */
} head_qwen_sift_one_t;
DOORS_CHECK(sizeof(head_qwen_sift_one_t) == 64, "layout");
DOORS_CHECK(offsetof(head_qwen_sift_one_t, best) == 56, "layout");
int32_t head_qwen_sift_one(const head_qwen_sift_one_t* d, void* queue);

/* The next word of up to 64 rows on one card, reading six-bit codes once: exact FP32 score of greedy_half to the last bit */
typedef struct head_qwen_sift_wide_one_t {
  int32_t rows; /* 1..=64 */
  int32_t columns; /* 80..=248320. live words; what lies behind them never wins */
  void* state; /* read and written: u8 [256], at a multiple of 16 */
  void* work; /* work space: u8 [8077312], at a multiple of 16. PageWide (128 KB) + looks[80][64][776] (7.58 MiB, only used for rows > 32) */
  const void* input; /* read: half [rows][2048], at a multiple of 16 */
  const void* codes; /* read: u8 [248320][1536], at a multiple of 16. [block 0..80][quarter 0..4][own 0..776]: word = block + (own * 4 + quarter) * 80; strips of eight */
  const void* scales; /* read: f32 [248320][2], at a multiple of 16. in the same order: of a word's codes, and the length of what they get wrong */
  const void* matrix; /* read: half [248320][2048], at a multiple of 16. in the words' own order */
  void* best; /* written: i32 [rows], at a multiple of 4. -1 if a score of the row is no number */
} head_qwen_sift_wide_one_t;
DOORS_CHECK(sizeof(head_qwen_sift_wide_one_t) == 64, "layout");
DOORS_CHECK(offsetof(head_qwen_sift_wide_one_t, best) == 56, "layout");
int32_t head_qwen_sift_wide_one(const head_qwen_sift_wide_one_t* d, void* queue);

#undef DOORS_CHECK
#ifdef __cplusplus
}
#endif
