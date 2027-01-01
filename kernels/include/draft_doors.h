/* made by doors-make from kernels/draft/doors.def. Do not change it here. */
#pragma once
#include <stddef.h>
#include <stdint.h>

/* The library gives this number back from draft_doors(): the engine refuses one that was built for other doors. */
#define DRAFT_DOORS 0xc981a33fa3bf18ecull

#ifdef __cplusplus
extern "C" {
#define DOORS_CHECK static_assert
#else
#define DOORS_CHECK _Static_assert
#endif

uint64_t draft_doors(void);
/* What must be ready once a card, before anything waits. 0 is good. */
int32_t draft_open(void* queue);
/* Why the last call of this thread was not good. */
const char* draft_why(void);

/* Put one target residual in its columns of the fc input */
typedef struct draft_tap_t {
  int32_t rows; /* 1..=8192 */
  int32_t tap; /* 0..=4 */
  const void* input; /* read: half [rows][6656], at a multiple of 16 */
  void* taps; /* written: half [rows][5][6656], at a multiple of 16. writes only [row][tap], all five calls precede fc */
} draft_tap_t;
DOORS_CHECK(sizeof(draft_tap_t) == 24, "layout");
DOORS_CHECK(offsetof(draft_tap_t, taps) == 16, "layout");
int32_t draft_tap(const draft_tap_t* d, void* queue);

/* Follow the target draws in each tree, gathering physical sources before any page moves */
typedef struct draft_follow_t {
  int32_t rows; /* 1..=64 */
  int32_t chats; /* 1..=64 */
  int32_t picks; /* 1..=64 */
  const void* requests; /* read: i32 [chats][5], at a multiple of 4. first row, rows to check (0 for a prompt), first draw, first possible anchor position, table line */
  const void* word; /* read: i32 [rows], at a multiple of 4 */
  const void* family; /* read: i32 [rows], at a multiple of 4 */
  const void* best; /* read: i32 [picks], at a multiple of 4 */
  const void* common; /* read: i32 [rows], at a multiple of 4 */
  const void* window; /* read: i32 [rows], at a multiple of 4 */
  void* path; /* written: i32 [rows], at a multiple of 4. source for every destination row, -1 to skip */
  void* from_common; /* written: i32 [rows], at a multiple of 4. destination is common, unused pairs are identity moves */
  void* from_window; /* written: i32 [rows], at a multiple of 4 */
  void* anchor; /* written: i32 [chats], at a multiple of 4 */
  void* extra; /* written: i32 [chats], at a multiple of 4. accepted words behind the root */
} draft_follow_t;
DOORS_CHECK(sizeof(draft_follow_t) == 104, "layout");
DOORS_CHECK(offsetof(draft_follow_t, extra) == 96, "layout");
int32_t draft_follow(const draft_follow_t* d, void* queue);

/* Gather accepted target rows before overwriting overlapping destinations, across one whole pool */
typedef struct draft_shift_t {
  int32_t rows; /* 1..=64 */
  int32_t layers; /* 1..=52 */
  int32_t slots; /* 16..=134217728 */
  const void* source; /* read: i32 [rows], at a multiple of 4 */
  const void* to; /* read: i32 [rows], at a multiple of 4 */
  void* pool; /* read and written: half [2][layers][slots][2][128], at a multiple of 16 */
} draft_shift_t;
DOORS_CHECK(sizeof(draft_shift_t) == 40, "layout");
DOORS_CHECK(offsetof(draft_shift_t, pool) == 32, "layout");
int32_t draft_shift(const draft_shift_t* d, void* queue);

/* Multiply the five adjacent target taps by the 33,280-wide fc matrix */
typedef struct draft_features_t {
  int32_t rows; /* 1..=8192 */
  float scale;
  const void* taps; /* read: half [rows][5][6656], at a multiple of 16 */
  const void* codes; /* read: u4 [6656][33280], at a multiple of 16 */
  const void* scales; /* read: u8 [6656][2080], at a multiple of 16 */
  void* output; /* written: half [rows][6656], at a multiple of 16 */
} draft_features_t;
DOORS_CHECK(sizeof(draft_features_t) == 40, "layout");
DOORS_CHECK(offsetof(draft_features_t, output) == 32, "layout");
int32_t draft_features(const draft_features_t* d, void* queue);

/* Normalize and rotate confirmed context keys. An absent path means every row in order */
typedef struct draft_remember_t {
  int32_t rows; /* 1..=8192 */
  int32_t slots; /* 16..=134217728 */
  const void* path; /* read: i32 [rows], at a multiple of 4; may be missing */
  const void* places; /* read: i32 [rows], at a multiple of 4. -1 is read only */
  const void* angles; /* read: f32 [rows][128], at a multiple of 16. indexed by source row, including tree siblings */
  const void* weight; /* read: half [128], at a multiple of 16 */
  const void* k; /* read: half [rows][8][128], at a multiple of 16 */
  const void* v; /* read: half [rows][8][128], at a multiple of 16 */
  void* keys; /* read and written: half [slots][8][128], at a multiple of 16 */
  void* values; /* read and written: half [slots][8][128], at a multiple of 16 */
} draft_remember_t;
DOORS_CHECK(sizeof(draft_remember_t) == 72, "layout");
DOORS_CHECK(offsetof(draft_remember_t, values) == 64, "layout");
int32_t draft_remember(const draft_remember_t* d, void* queue);

/* Raw NVFP4 embedding of anchors and masks, float residual and first RMS */
typedef struct draft_begin_t {
  int32_t chats; /* 1..=16 */
  int32_t block; /* 2..=16 */
  float scale;
  const void* anchor; /* read: i32 [chats], at a multiple of 4 */
  const void* codes; /* read: u4 [202240][6656], at a multiple of 16 */
  const void* scales; /* read: u8 [202240][416], at a multiple of 16 */
  const void* weight; /* read: half [6656], at a multiple of 16 */
  void* past; /* written: f32 [chats * block][6656], at a multiple of 4 */
  void* hidden; /* written: half [chats * block][6656], at a multiple of 16 */
} draft_begin_t;
DOORS_CHECK(sizeof(draft_begin_t) == 64, "layout");
DOORS_CHECK(offsetof(draft_begin_t, hidden) == 56, "layout");
int32_t draft_begin(const draft_begin_t* d, void* queue);

/* Gather accepted Muse target rows before any overlapping write, including all four scales of each Ink head */
typedef struct draft_shift_eight_t {
  int32_t rows; /* 1..=64 */
  int32_t layers; /* 1..=52 */
  int32_t slots; /* 16..=67108848 */
  int32_t kv_heads; /* 1..=2 */
  const void* source; /* read: i32 [rows], at a multiple of 4 */
  const void* to; /* read: i32 [rows], at a multiple of 4 */
  void* pool; /* read and written: u8 [2][layers][slots][kv_heads][144], at a multiple of 16 */
} draft_shift_eight_t;
DOORS_CHECK(sizeof(draft_shift_eight_t) == 40, "layout");
DOORS_CHECK(offsetof(draft_shift_eight_t, pool) == 32, "layout");
int32_t draft_shift_eight(const draft_shift_eight_t* d, void* queue);

/* Half matrix for the dynamic filter (1664) or selector (256) */
typedef struct draft_project_t {
  int32_t rows; /* 1..=256 */
  int32_t columns; /* 256..=1664 */
  const void* input; /* read: half [rows][6656], at a multiple of 16 */
  const void* weight; /* read: half [columns][6656], at a multiple of 16 */
  void* output; /* written: half [rows][columns], at a multiple of 16 */
} draft_project_t;
DOORS_CHECK(sizeof(draft_project_t) == 32, "layout");
DOORS_CHECK(offsetof(draft_project_t, output) == 24, "layout");
int32_t draft_project(const draft_project_t* d, void* queue);

/* One side of a two-tap causal convolution per chat, groups of sixteen */
typedef struct draft_filter_t {
  int32_t chats; /* 1..=16 */
  int32_t block; /* 2..=16 */
  int32_t side; /* 0..=1 */
  float scale;
  const void* input; /* read: half [chats * block][6656], at a multiple of 16 */
  const void* delta; /* read: half [chats * block][2][2][416], at a multiple of 16 */
  const void* base; /* read: half [2][2][6656], at a multiple of 16 */
  const void* restore; /* read: f32 [chats * block], at a multiple of 4; may be missing */
  void* output; /* written: half [chats * block][6656], at a multiple of 16 */
} draft_filter_t;
DOORS_CHECK(sizeof(draft_filter_t) == 56, "layout");
DOORS_CHECK(offsetof(draft_filter_t, output) == 48, "layout");
int32_t draft_filter(const draft_filter_t* d, void* queue);

/* Add filtered update times 256 to the residual, round to BF16 and normalize for the next part */
typedef struct draft_join_t {
  int32_t rows; /* 2..=256 */
  const void* input; /* read: half [rows][6656], at a multiple of 16 */
  const void* weight; /* read: half [6656], at a multiple of 16 */
  void* past; /* read and written: f32 [rows][6656], at a multiple of 4 */
  void* hidden; /* written: half [rows][6656], at a multiple of 16 */
} draft_join_t;
DOORS_CHECK(sizeof(draft_join_t) == 40, "layout");
DOORS_CHECK(offsetof(draft_join_t, hidden) == 32, "layout");
int32_t draft_join(const draft_join_t* d, void* queue);

/* Restore gate and up times 32. SiLU times up, scaled into the range of a half */
typedef struct draft_product_t {
  int32_t rows; /* 2..=256 */
  int32_t columns; /* 4992..=19968. 19,968, or a card's half or quarter of them */
  const void* gate; /* read: half [rows][columns], at a multiple of 16 */
  const void* up; /* read: half [rows][columns], at a multiple of 16 */
  void* output; /* written: half [rows][columns], at a multiple of 16 */
  void* restore; /* written: f32 [rows], at a multiple of 4; may be missing */
} draft_product_t;
DOORS_CHECK(sizeof(draft_product_t) == 40, "layout");
DOORS_CHECK(offsetof(draft_product_t, restore) == 32, "layout");
int32_t draft_product(const draft_product_t* d, void* queue);

/* Normalize queries and temporary keys and apply the absolute position in each block */
typedef struct draft_turn_t {
  int32_t chats; /* 1..=16 */
  int32_t block; /* 2..=16 */
  const void* extra; /* read: i32 [chats], at a multiple of 4; may be missing */
  const void* angles; /* read: f32 [chats][block + 7][128], at a multiple of 16 */
  const void* q_norm; /* read: half [128], at a multiple of 16 */
  const void* k_norm; /* read: half [128], at a multiple of 16 */
  void* q; /* read and written: half [chats * block][32][128], at a multiple of 16 */
  void* k; /* read and written: half [chats * block][8][128], at a multiple of 16 */
} draft_turn_t;
DOORS_CHECK(sizeof(draft_turn_t) == 56, "layout");
DOORS_CHECK(offsetof(draft_turn_t, k) == 48, "layout");
int32_t draft_turn(const draft_turn_t* d, void* queue);

/* Partial softmax over confirmed context and the separate noncausal block of each chat */
typedef struct draft_look_t {
  int32_t chats; /* 1..=16 */
  int32_t block; /* 2..=16 */
  int32_t slots; /* 16..=134217728 */
  int32_t pages; /* 1..=8388608 */
  int32_t tables; /* 1..=65 */
  const void* requests; /* read: i32 [chats][5], at a multiple of 4 */
  const void* extra; /* read: i32 [chats], at a multiple of 4; may be missing */
  const void* table; /* read: i32 [tables][pages], at a multiple of 4 */
  const void* keys; /* read: half [slots][8][128], at a multiple of 16 */
  const void* values; /* read: half [slots][8][128], at a multiple of 16 */
  const void* q; /* read: half [chats * block][32][128], at a multiple of 16 */
  const void* k; /* read: half [chats * block][8][128], at a multiple of 16 */
  const void* v; /* read: half [chats * block][8][128], at a multiple of 16 */
  void* sums; /* written: f32 [chats * block][32][20][130], at a multiple of 16 */
} draft_look_t;
DOORS_CHECK(sizeof(draft_look_t) == 96, "layout");
DOORS_CHECK(offsetof(draft_look_t, sums) == 88, "layout");
int32_t draft_look(const draft_look_t* d, void* queue);

/* Combine the 32 attention sums of each query */
typedef struct draft_collect_t {
  int32_t rows; /* 2..=256 */
  const void* sums; /* read: f32 [rows][32][20][130], at a multiple of 16 */
  void* output; /* written: half [rows][32][128], at a multiple of 16 */
} draft_collect_t;
DOORS_CHECK(sizeof(draft_collect_t) == 24, "layout");
DOORS_CHECK(offsetof(draft_collect_t, output) == 16, "layout");
int32_t draft_collect(const draft_collect_t* d, void* queue);

/* Drop the first hidden row of each block before the shared head and selector */
typedef struct draft_masks_t {
  int32_t chats; /* 1..=16 */
  int32_t block; /* 2..=16 */
  const void* hidden; /* read: half [chats * block][6656], at a multiple of 16 */
  void* output; /* written: half [chats * (block - 1)][6656], at a multiple of 16 */
} draft_masks_t;
DOORS_CHECK(sizeof(draft_masks_t) == 24, "layout");
DOORS_CHECK(offsetof(draft_masks_t, output) == 16, "layout");
int32_t draft_masks(const draft_masks_t* d, void* queue);

/* Keep the sixteen largest raw logits in each region of a mask */
typedef struct draft_lists_t {
  int32_t steps; /* 1..=240 */
  const void* logits; /* read: half [steps][202240], at a multiple of 16 */
  void* partial; /* written: u64 [steps][256][16], at a multiple of 8 */
} draft_lists_t;
DOORS_CHECK(sizeof(draft_lists_t) == 24, "layout");
DOORS_CHECK(offsetof(draft_lists_t, partial) == 16, "layout");
int32_t draft_lists(const draft_lists_t* d, void* queue);

/* Merge candidate lists per mask. Lower word wins ties */
typedef struct draft_rank_t {
  int32_t steps; /* 1..=240 */
  const void* logits; /* read: half [steps][202240], at a multiple of 16 */
  const void* partial; /* read: u64 [steps][256][16], at a multiple of 8 */
  void* ids; /* written: i32 [steps][16], at a multiple of 4 */
  void* scores; /* written: f32 [steps][16], at a multiple of 4 */
} draft_rank_t;
DOORS_CHECK(sizeof(draft_rank_t) == 40, "layout");
DOORS_CHECK(offsetof(draft_rank_t, scores) == 32, "layout");
int32_t draft_rank(const draft_rank_t* d, void* queue);

/* Add the rank-256 selector score to each possible transition */
typedef struct draft_edges_t {
  int32_t chats; /* 1..=16 */
  int32_t steps; /* 1..=15 */
  const void* anchor; /* read: i32 [chats], at a multiple of 4 */
  const void* ids; /* read: i32 [chats * steps][16], at a multiple of 4 */
  const void* scores; /* read: f32 [chats * steps][16], at a multiple of 4 */
  const void* projected; /* read: half [chats * steps][256], at a multiple of 16 */
  const void* before; /* read: half [202240][256], at a multiple of 16 */
  const void* after; /* read: half [202240][256], at a multiple of 16 */
  void* edges; /* written: f32 [chats * steps][16][16], at a multiple of 4 */
} draft_edges_t;
DOORS_CHECK(sizeof(draft_edges_t) == 64, "layout");
DOORS_CHECK(offsetof(draft_edges_t, edges) == 56, "layout");
int32_t draft_edges(const draft_edges_t* d, void* queue);

/* One chain or tree of guesses per chat, the surest first, each with its chance. The noise of the target's next draws is known and counts */
typedef struct draft_propose_t {
  int32_t chats; /* 1..=16 */
  int32_t steps; /* 1..=15 */
  int32_t tree;
  float sharp; /* 0..=100. what a score counts in the chance of a guess, in logs */
  float luck; /* 0..=100. what the noise of the target's draw counts, times the temperature */
  float tail; /* 0..=100. the chance of none of the sixteen hangs so much on the last of them, and 1 - tail on all together */
  float miss; /* -100..=100. its size, in logs */
  float warm; /* -100..=100. what each degree of temperature adds to it */
  float deeper; /* -100..=100. and each step */
  int32_t picks; /* 1..=64 */
  const void* requests; /* read: i32 [chats][5], at a multiple of 4 */
  const void* extra; /* read: i32 [chats], at a multiple of 4; may be missing. accepted words behind the root */
  const void* dice; /* read: u32 [picks][8], at a multiple of 4. how the target's rows of this round were drawn, as in draw's doors */
  const void* anchor; /* read: i32 [chats], at a multiple of 4 */
  const void* ids; /* read: i32 [chats * steps][16], at a multiple of 4 */
  const void* edges; /* read: f32 [chats * steps][16][16], at a multiple of 4 */
  void* answer; /* written: i32 [chats][2 + (3 * steps)], at a multiple of 4. count, anchor, words, parents, and of each guess the chance that it is taken, a float. Count -1: a score is no number */
} draft_propose_t;
DOORS_CHECK(sizeof(draft_propose_t) == 96, "layout");
DOORS_CHECK(offsetof(draft_propose_t, answer) == 88, "layout");
int32_t draft_propose(const draft_propose_t* d, void* queue);

/* Put one target residual in its columns of the fc input */
typedef struct draft_sized_tap_t {
  int32_t hidden; /* 2048..=6656 */
  int32_t rows; /* 1..=4096 */
  int32_t tap; /* 0..=4 */
  const void* input; /* read: half [rows][hidden], at a multiple of 16 */
  void* taps; /* written: half [rows][5][hidden], at a multiple of 16. writes only [row][tap], all five calls precede fc */
} draft_sized_tap_t;
DOORS_CHECK(sizeof(draft_sized_tap_t) == 32, "layout");
DOORS_CHECK(offsetof(draft_sized_tap_t, taps) == 24, "layout");
int32_t draft_sized_tap(const draft_sized_tap_t* d, void* queue);

/* Put one target residual in its columns of the ten-tap fc input */
typedef struct draft_sized_tap_ten_t {
  int32_t hidden; /* 2048..=6656 */
  int32_t rows; /* 1..=4096 */
  int32_t tap; /* 0..=9 */
  const void* input; /* read: half [rows][hidden], at a multiple of 16 */
  void* taps; /* written: half [rows][10][hidden], at a multiple of 16. writes only [row][tap], all ten calls precede fc */
} draft_sized_tap_ten_t;
DOORS_CHECK(sizeof(draft_sized_tap_ten_t) == 32, "layout");
DOORS_CHECK(offsetof(draft_sized_tap_ten_t, taps) == 24, "layout");
int32_t draft_sized_tap_ten(const draft_sized_tap_ten_t* d, void* queue);

/* Project five adjacent target taps with a dense fc matrix */
typedef struct draft_half_features_t {
  int32_t hidden; /* 2048..=6656 */
  int32_t rows; /* 1..=4096 */
  const void* taps; /* read: half [rows][5][hidden], at a multiple of 16 */
  const void* weight; /* read: half [hidden][5 * hidden], at a multiple of 16 */
  void* output; /* written: half [rows][hidden], at a multiple of 16 */
} draft_half_features_t;
DOORS_CHECK(sizeof(draft_half_features_t) == 32, "layout");
DOORS_CHECK(offsetof(draft_half_features_t, output) == 24, "layout");
int32_t draft_half_features(const draft_half_features_t* d, void* queue);

/* Project ten adjacent target taps with a dense fc matrix */
typedef struct draft_half_features_ten_t {
  int32_t hidden; /* 2048..=2048 */
  int32_t rows; /* 1..=4096 */
  const void* taps; /* read: half [rows][10][hidden], at a multiple of 16 */
  const void* weight; /* read: half [hidden][10 * hidden], at a multiple of 16 */
  void* output; /* written: half [rows][hidden], at a multiple of 16 */
} draft_half_features_ten_t;
DOORS_CHECK(sizeof(draft_half_features_ten_t) == 32, "layout");
DOORS_CHECK(offsetof(draft_half_features_ten_t, output) == 24, "layout");
int32_t draft_half_features_ten(const draft_half_features_ten_t* d, void* queue);

/* One side of a two-tap causal convolution per chat, groups of sixteen */
typedef struct draft_sized_filter_t {
  int32_t hidden; /* 2048..=6656 */
  int32_t chats; /* 1..=16 */
  int32_t block; /* 2..=16 */
  int32_t side; /* 0..=1 */
  float scale;
  const void* input; /* read: half [chats * block][hidden], at a multiple of 16 */
  const void* delta; /* read: half [chats * block][2][2][hidden / 16], at a multiple of 16 */
  const void* base; /* read: half [2][2][hidden], at a multiple of 16 */
  const void* restore; /* read: f32 [chats * block], at a multiple of 4; may be missing */
  void* output; /* written: half [chats * block][hidden], at a multiple of 16 */
} draft_sized_filter_t;
DOORS_CHECK(sizeof(draft_sized_filter_t) == 64, "layout");
DOORS_CHECK(offsetof(draft_sized_filter_t, output) == 56, "layout");
int32_t draft_sized_filter(const draft_sized_filter_t* d, void* queue);

/* Normalize queries and temporary keys and apply the absolute position in each block */
typedef struct draft_sized_turn_t {
  int32_t queries; /* 16..=32 */
  int32_t keys; /* 2..=8 */
  float epsilon;
  int32_t chats; /* 1..=16 */
  int32_t block; /* 2..=16 */
  const void* extra; /* read: i32 [chats], at a multiple of 4; may be missing */
  const void* angles; /* read: f32 [chats][block + 7][128], at a multiple of 16 */
  const void* q_norm; /* read: half [128], at a multiple of 16 */
  const void* k_norm; /* read: half [128], at a multiple of 16 */
  void* q; /* read and written: half [chats * block][queries][128], at a multiple of 16 */
  void* k; /* read and written: half [chats * block][keys][128], at a multiple of 16 */
} draft_sized_turn_t;
DOORS_CHECK(sizeof(draft_sized_turn_t) == 72, "layout");
DOORS_CHECK(offsetof(draft_sized_turn_t, k) == 64, "layout");
int32_t draft_sized_turn(const draft_sized_turn_t* d, void* queue);

/* Keep the sixteen largest raw logits in each region of a mask */
typedef struct draft_sized_lists_t {
  int32_t vocab; /* 202240..=262144 */
  int32_t words; /* 1..=262144 */
  int32_t steps; /* 1..=240 */
  const void* logits; /* read: half [steps][vocab], at a multiple of 16 */
  void* partial; /* written: u64 [steps][256][16], at a multiple of 8 */
} draft_sized_lists_t;
DOORS_CHECK(sizeof(draft_sized_lists_t) == 32, "layout");
DOORS_CHECK(offsetof(draft_sized_lists_t, partial) == 24, "layout");
int32_t draft_sized_lists(const draft_sized_lists_t* d, void* queue);

/* Merge candidate lists per mask. Lower word wins ties */
typedef struct draft_sized_rank_t {
  int32_t vocab; /* 202240..=262144 */
  int32_t words; /* 1..=262144 */
  int32_t steps; /* 1..=240 */
  const void* logits; /* read: half [steps][vocab], at a multiple of 16 */
  const void* partial; /* read: u64 [steps][256][16], at a multiple of 8 */
  void* ids; /* written: i32 [steps][16], at a multiple of 4 */
  void* scores; /* written: f32 [steps][16], at a multiple of 4 */
} draft_sized_rank_t;
DOORS_CHECK(sizeof(draft_sized_rank_t) == 48, "layout");
DOORS_CHECK(offsetof(draft_sized_rank_t, scores) == 40, "layout");
int32_t draft_sized_rank(const draft_sized_rank_t* d, void* queue);

/* Add the rank-256 selector score to each possible transition */
typedef struct draft_sized_edges_t {
  int32_t vocab; /* 202240..=262144 */
  int32_t words; /* 1..=262144 */
  int32_t chats; /* 1..=16 */
  int32_t steps; /* 1..=15 */
  const void* anchor; /* read: i32 [chats], at a multiple of 4 */
  const void* ids; /* read: i32 [chats * steps][16], at a multiple of 4 */
  const void* scores; /* read: f32 [chats * steps][16], at a multiple of 4 */
  const void* projected; /* read: half [chats * steps][256], at a multiple of 16 */
  const void* before; /* read: half [vocab][256], at a multiple of 16 */
  const void* after; /* read: half [vocab][256], at a multiple of 16 */
  void* edges; /* written: f32 [chats * steps][16][16], at a multiple of 4 */
} draft_sized_edges_t;
DOORS_CHECK(sizeof(draft_sized_edges_t) == 72, "layout");
DOORS_CHECK(offsetof(draft_sized_edges_t, edges) == 64, "layout");
int32_t draft_sized_edges(const draft_sized_edges_t* d, void* queue);

/* Join shifted embedding and previous hidden for the next MTP step */
typedef struct draft_pair_t {
  int32_t rows; /* 1..=4096 */
  const void* embedding; /* read: half [rows][3072], at a multiple of 16 */
  const void* hidden; /* read: half [rows][3072], at a multiple of 16 */
  void* joined; /* written: half [rows][6144], at a multiple of 16 */
} draft_pair_t;
DOORS_CHECK(sizeof(draft_pair_t) == 32, "layout");
DOORS_CHECK(offsetof(draft_pair_t, joined) == 24, "layout");
int32_t draft_pair(const draft_pair_t* d, void* queue);

/* Shift post-norm target hidden by one within each user span */
typedef struct draft_prior_t {
  int32_t rows; /* 1..=4096 */
  int32_t groups; /* 1..=24 */
  int32_t chats; /* 1..=24 */
  int32_t pitch; /* 16..=1048576 */
  const void* banked; /* read: i32 [groups][4], at a multiple of 4. as for the mixers: first row, length, slot, bank to begin in * 16 + save prompt */
  const void* where_at; /* read: i32 [rows][2], at a multiple of 4 */
  const void* target; /* read: half [rows][3072], at a multiple of 16 */
  void* history; /* read and written: half [chats][10][3072], at a multiple of 16 */
  void* previous; /* written: half [rows][3072], at a multiple of 16 */
  void* places; /* written: i32 [rows], at a multiple of 4 */
} draft_prior_t;
DOORS_CHECK(sizeof(draft_prior_t) == 64, "layout");
DOORS_CHECK(offsetof(draft_prior_t, places) == 56, "layout");
int32_t draft_prior(const draft_prior_t* d, void* queue);

/* Select the accepted end of each chain and advance a private MTP row */
typedef struct draft_branch_t {
  int32_t rows; /* 1..=4096 */
  int32_t groups; /* 1..=24 */
  int32_t asks; /* 1..=192 */
  int32_t level; /* 0..=2 */
  int32_t pitch; /* 16..=1048576 */
  const void* ranges; /* read: i32 [groups][2], at a multiple of 4. first ask, ask count (0 none, 1 final prompt row) */
  const void* ask; /* read: i32 [asks], at a multiple of 4 */
  const void* best; /* read: i32 [asks], at a multiple of 4 */
  const void* tokens; /* read: i32 [rows], at a multiple of 4 */
  const void* where_at; /* read: i32 [rows][2], at a multiple of 4 */
  const void* target; /* read: half [rows][3072], at a multiple of 16 */
  const void* last; /* read: i32 [groups], at a multiple of 4; may be missing */
  const void* hidden; /* read: half [groups][3072], at a multiple of 16; may be missing */
  void* word; /* written: i32 [groups], at a multiple of 4 */
  void* previous; /* written: half [groups][3072], at a multiple of 16 */
  void* positions; /* written: i32 [groups][2], at a multiple of 4 */
  void* places; /* written: i32 [groups], at a multiple of 4 */
  void* order; /* written: i32 [groups], at a multiple of 4 */
} draft_branch_t;
DOORS_CHECK(sizeof(draft_branch_t) == 128, "layout");
DOORS_CHECK(offsetof(draft_branch_t, order) == 120, "layout");
int32_t draft_branch(const draft_branch_t* d, void* queue);

/* One MTP residual addition with optional routed output */
typedef struct draft_residual_t {
  int32_t rows; /* 1..=24 */
  void* x; /* read and written: half [rows][3072], at a multiple of 16 */
  const void* update; /* read: half [rows][3072], at a multiple of 16 */
  const void* routed; /* read: half [rows][3072], at a multiple of 16; may be missing */
} draft_residual_t;
DOORS_CHECK(sizeof(draft_residual_t) == 32, "layout");
DOORS_CHECK(offsetof(draft_residual_t, routed) == 24, "layout");
int32_t draft_residual(const draft_residual_t* d, void* queue);

/* ACCEPT_TEMP, full vocabulary, longest matching prefix with one target draw */
typedef struct draft_spark_verify_t {
  int32_t rows; /* 1..=16 */
  int32_t dead; /* -1 disables the reserved draft token */
  const void* logits; /* read: half [rows][129280], at a multiple of 16 */
  const void* temperature; /* read: f32 [1], at a multiple of 4. zero greedy, positive sampled */
  const void* key; /* read: u64 [1], at a multiple of 8 */
  const void* positions; /* read: u64 [rows], at a multiple of 8 */
  const void* drafts; /* read: i32 [rows], at a multiple of 4 */
  void* scratch; /* work space: i32 [rows][64][2], at a multiple of 4 */
  void* arrived; /* read and written: i32 [1], at a multiple of 4. zero before and after */
  void* tokens; /* written: u64 [rows], at a multiple of 8. all bits set after kept */
  void* kept; /* written: i32 [1], at a multiple of 4 */
} draft_spark_verify_t;
DOORS_CHECK(sizeof(draft_spark_verify_t) == 80, "layout");
DOORS_CHECK(offsetof(draft_spark_verify_t, kept) == 72, "layout");
int32_t draft_spark_verify(const draft_spark_verify_t* d, void* queue);

/* ACCEPT_TEMP, four ranks, longest matching prefix with one target draw */
typedef struct draft_spark_verify_four_t {
  int32_t rows; /* 1..=16 */
  int32_t dead; /* -1 disables the reserved draft token */
  int32_t rank; /* 0..=3 */
  void* box0; /* read and written: u8 [1040], at a multiple of 16 */
  void* box1; /* read and written: u8 [1040], at a multiple of 16 */
  void* box2; /* read and written: u8 [1040], at a multiple of 16 */
  void* box3; /* read and written: u8 [1040], at a multiple of 16 */
  const void* logits; /* read: half [rows][32320], at a multiple of 16 */
  const void* temperature; /* read: f32 [1], at a multiple of 4. zero greedy, positive sampled */
  const void* key; /* read: u64 [1], at a multiple of 8 */
  const void* positions; /* read: u64 [rows], at a multiple of 8 */
  const void* drafts; /* read: i32 [rows], at a multiple of 4 */
  void* scratch; /* work space: i32 [rows][16][2], at a multiple of 4 */
  void* arrived; /* read and written: i32 [1], at a multiple of 4. zero before and after */
  void* tokens; /* written: u64 [rows], at a multiple of 8. all bits set after kept */
  void* kept; /* written: i32 [1], at a multiple of 4 */
} draft_spark_verify_four_t;
DOORS_CHECK(sizeof(draft_spark_verify_four_t) == 120, "layout");
DOORS_CHECK(offsetof(draft_spark_verify_four_t, kept) == 112, "layout");
int32_t draft_spark_verify_four(const draft_spark_verify_four_t* d, void* queue);

/* Five draft rows, all latent projections, attention and both output products */
typedef struct draft_spark_attend_t {
  int32_t block; /* 1..=1048576 */
  int32_t pages; /* 1..=1048576 */
  const void* qa; /* read: u8 [40][320][32][16], at a multiple of 16 */
  const void* qa_scale; /* read: u8 [40][160], at a multiple of 16 */
  const void* kv; /* read: u8 [16][320][32][16], at a multiple of 16 */
  const void* kv_scale; /* read: u8 [16][160], at a multiple of 16 */
  const void* qb; /* read: u8 [256][80][32][16], at a multiple of 16 */
  const void* qb_scale; /* read: u8 [256][40], at a multiple of 16 */
  const void* oa0; /* read: u8 [32][256][32][16], at a multiple of 16 */
  const void* oa0_scale; /* read: u8 [32][128], at a multiple of 16 */
  const void* oa1; /* read: u8 [32][256][32][16], at a multiple of 16 */
  const void* oa1_scale; /* read: u8 [32][128], at a multiple of 16 */
  const void* ob; /* read: u8 [160][128][32][16], at a multiple of 16 */
  const void* ob_scale; /* read: u8 [160][64], at a multiple of 16 */
  const void* input; /* read: half [5][5120], at a multiple of 16 */
  const void* qnorm; /* read: f32 [1280], at a multiple of 4 */
  const void* knorm; /* read: f32 [512], at a multiple of 4 */
  const void* positions; /* read: u64 [5], at a multiple of 8. consecutive */
  const void* slots; /* read: u64 [5], at a multiple of 8 */
  const void* angles; /* read: f32 [5][64], at a multiple of 4. 32 cosines, then 32 sines per absolute position */
  void* cache; /* read and written: half [pages][block][512], at a multiple of 16. reads the 128 places before the rows, leaves the rows' own keys at theirs: of those only the drafter's next guesses take anything */
  const void* table; /* read: i32 [up(1048576, block) / block], at a multiple of 4. indexed by absolute block, entries -1 or <pages */
  const void* sink; /* read: f32 [16], at a multiple of 4 */
  void* low; /* work space: half [5][1280], at a multiple of 16 */
  void* raw; /* work space: half [5][512], at a multiple of 16 */
  void* keys; /* work space: half [5][512], at a multiple of 16 */
  void* query; /* work space: half [5][8192], at a multiple of 16 */
  void* seen; /* work space: half [5][8192], at a multiple of 16 */
  void* mid; /* work space: half [5][2048], at a multiple of 16 */
  void* turn; /* work space: f32 [5][64], at a multiple of 4 */
  void* scores; /* work space: f32 [5][16][4][160], at a multiple of 4 */
  void* arrived; /* read and written: u32 [1], at a multiple of 4. initially zero, increments by 320 */
  void* output; /* written: half [5][5120], at a multiple of 16 */
  int32_t late; /* 0..=5 */
  const void* sums; /* read: f32 [5][80][32], at a multiple of 16; may be missing */
  const void* half; /* read: u8 [1976832], at a multiple of 256; may be missing */
  void* pre; /* written: f32 [late][4], at a multiple of 16; may be missing */
  void* mix; /* written: f32 [late][20], at a multiple of 16; may be missing */
} draft_spark_attend_t;
DOORS_CHECK(sizeof(draft_spark_attend_t) == 296, "layout");
DOORS_CHECK(offsetof(draft_spark_attend_t, mix) == 288, "layout");
int32_t draft_spark_attend(const draft_spark_attend_t* d, void* queue);

/* Two to four chats (10, 15, or 20 draft rows) in one cooperative launch, reading the five attention matrices once */
typedef struct draft_spark_attend_many_t {
  int32_t chats; /* 2..=4 */
  int32_t block; /* 1..=1048576 */
  int32_t pages; /* 1..=1048576 */
  const void* qa; /* read: u8 [40][320][32][16], at a multiple of 16 */
  const void* qa_scale; /* read: u8 [40][160], at a multiple of 16 */
  const void* kv; /* read: u8 [16][320][32][16], at a multiple of 16 */
  const void* kv_scale; /* read: u8 [16][160], at a multiple of 16 */
  const void* qb; /* read: u8 [256][80][32][16], at a multiple of 16 */
  const void* qb_scale; /* read: u8 [256][40], at a multiple of 16 */
  const void* oa0; /* read: u8 [32][256][32][16], at a multiple of 16 */
  const void* oa0_scale; /* read: u8 [32][128], at a multiple of 16 */
  const void* oa1; /* read: u8 [32][256][32][16], at a multiple of 16 */
  const void* oa1_scale; /* read: u8 [32][128], at a multiple of 16 */
  const void* ob; /* read: u8 [160][128][32][16], at a multiple of 16 */
  const void* ob_scale; /* read: u8 [160][64], at a multiple of 16 */
  const void* input; /* read: half [chats * 5][5120], at a multiple of 16 */
  const void* qnorm; /* read: f32 [1280], at a multiple of 4 */
  const void* knorm; /* read: f32 [512], at a multiple of 4 */
  const void* positions0; /* read: u64 [5], at a multiple of 8 */
  const void* positions1; /* read: u64 [5], at a multiple of 8 */
  const void* positions2; /* read: u64 [5], at a multiple of 8; may be missing */
  const void* positions3; /* read: u64 [5], at a multiple of 8; may be missing */
  const void* slots0; /* read: u64 [5], at a multiple of 8 */
  const void* slots1; /* read: u64 [5], at a multiple of 8 */
  const void* slots2; /* read: u64 [5], at a multiple of 8; may be missing */
  const void* slots3; /* read: u64 [5], at a multiple of 8; may be missing */
  const void* angles0; /* read: f32 [5][64], at a multiple of 4 */
  const void* angles1; /* read: f32 [5][64], at a multiple of 4 */
  const void* angles2; /* read: f32 [5][64], at a multiple of 4; may be missing */
  const void* angles3; /* read: f32 [5][64], at a multiple of 4; may be missing */
  void* cache0; /* read and written: half [pages][block][512], at a multiple of 16 */
  void* cache1; /* read and written: half [pages][block][512], at a multiple of 16 */
  void* cache2; /* read and written: half [pages][block][512], at a multiple of 16; may be missing */
  void* cache3; /* read and written: half [pages][block][512], at a multiple of 16; may be missing */
  const void* table0; /* read: i32 [up(1048576, block) / block], at a multiple of 4 */
  const void* table1; /* read: i32 [up(1048576, block) / block], at a multiple of 4 */
  const void* table2; /* read: i32 [up(1048576, block) / block], at a multiple of 4; may be missing */
  const void* table3; /* read: i32 [up(1048576, block) / block], at a multiple of 4; may be missing */
  const void* sink; /* read: f32 [16], at a multiple of 4 */
  void* low; /* work space: half [chats * 5][1280], at a multiple of 16 */
  void* raw; /* work space: half [chats * 5][512], at a multiple of 16 */
  void* keys; /* work space: half [chats * 5][512], at a multiple of 16 */
  void* query; /* work space: half [chats * 5][8192], at a multiple of 16 */
  void* seen; /* work space: half [chats * 5][8192], at a multiple of 16 */
  void* mid; /* work space: half [chats * 5][2048], at a multiple of 16 */
  void* turn; /* work space: f32 [chats * 5][64], at a multiple of 4 */
  void* scores; /* work space: f32 [chats * 5][16][4][160], at a multiple of 4 */
  void* arrived; /* read and written: u32 [1], at a multiple of 4 */
  void* output; /* written: half [chats * 5][5120], at a multiple of 16 */
  int32_t late; /* 0..=20 */
  const void* sums; /* read: f32 [chats * 5][80][32], at a multiple of 16; may be missing */
  const void* half; /* read: u8 [1976832], at a multiple of 256; may be missing */
  void* pre; /* written: f32 [late][4], at a multiple of 16; may be missing */
  void* mix; /* written: f32 [late][20], at a multiple of 16; may be missing */
} draft_spark_attend_many_t;
DOORS_CHECK(sizeof(draft_spark_attend_many_t) == 424, "layout");
DOORS_CHECK(offsetof(draft_spark_attend_many_t, mix) == 416, "layout");
int32_t draft_spark_attend_many(const draft_spark_attend_many_t* d, void* queue);

/* Three context caches, contiguous prefix of a prompt or round */
typedef struct draft_spark_context_t {
  int32_t rows; /* 1..=4092 */
  const void* tap0; /* read: half [rows][5120], at a multiple of 16 */
  const void* tap1; /* read: half [rows][5120], at a multiple of 16 */
  const void* tap2; /* read: half [rows][5120], at a multiple of 16 */
  const void* kept; /* read: i32 [1], at a multiple of 4. committed input count in 0..rows */
  const void* positions; /* read: u64 [rows], at a multiple of 8 */
  const void* matrix; /* read: half [3][3][16][640][32][8], at a multiple of 16 */
  const void* norm; /* read: f32 [3][512], at a multiple of 4 */
  const void* angles; /* read: f32 [rows][64], at a multiple of 4 */
  void* ring; /* read and written: half [3][256][512], at a multiple of 16 */
  void* sums; /* work space: f32 [22][3][3][6][512], at a multiple of 4 */
  void* arrived; /* read and written: i32 [22][3], at a multiple of 4. zero before and after */
} draft_spark_context_t;
DOORS_CHECK(sizeof(draft_spark_context_t) == 96, "layout");
DOORS_CHECK(offsetof(draft_spark_context_t, arrived) == 88, "layout");
int32_t draft_spark_context(const draft_spark_context_t* d, void* queue);

/* Multi-chat three context caches (2..=4 chats, total rows <= 8) reading the 47.2 MB context matrix once */
typedef struct draft_spark_context_many_t {
  int32_t chats; /* 2..=4 */
  int32_t rows; /* 2..=8 */
  int32_t rows0; /* 1..=6 */
  int32_t rows1; /* 1..=6 */
  int32_t rows2; /* 0..=6 */
  int32_t rows3; /* 0..=6 */
  const void* tap0; /* read: half [rows][5120], at a multiple of 16 */
  const void* tap1; /* read: half [rows][5120], at a multiple of 16 */
  const void* tap2; /* read: half [rows][5120], at a multiple of 16 */
  const void* kept0; /* read: i32 [1], at a multiple of 4 */
  const void* kept1; /* read: i32 [1], at a multiple of 4 */
  const void* kept2; /* read: i32 [1], at a multiple of 4; may be missing */
  const void* kept3; /* read: i32 [1], at a multiple of 4; may be missing */
  const void* positions0; /* read: u64 [rows0], at a multiple of 8 */
  const void* positions1; /* read: u64 [rows1], at a multiple of 8 */
  const void* positions2; /* read: u64 [rows2], at a multiple of 8; may be missing */
  const void* positions3; /* read: u64 [rows3], at a multiple of 8; may be missing */
  const void* matrix; /* read: half [3][3][16][640][32][8], at a multiple of 16 */
  const void* norm; /* read: f32 [3][512], at a multiple of 4 */
  const void* angles0; /* read: f32 [rows0][64], at a multiple of 4 */
  const void* angles1; /* read: f32 [rows1][64], at a multiple of 4 */
  const void* angles2; /* read: f32 [rows2][64], at a multiple of 4; may be missing */
  const void* angles3; /* read: f32 [rows3][64], at a multiple of 4; may be missing */
  void* ring0; /* read and written: half [3][256][512], at a multiple of 16 */
  void* ring1; /* read and written: half [3][256][512], at a multiple of 16 */
  void* ring2; /* read and written: half [3][256][512], at a multiple of 16; may be missing */
  void* ring3; /* read and written: half [3][256][512], at a multiple of 16; may be missing */
  void* sums; /* work space: f32 [3][3][8][512], at a multiple of 4 */
  void* arrived; /* read and written: i32 [3], at a multiple of 4. zero before and after */
} draft_spark_context_many_t;
DOORS_CHECK(sizeof(draft_spark_context_many_t) == 208, "layout");
DOORS_CHECK(offsetof(draft_spark_context_many_t, arrived) == 200, "layout");
int32_t draft_spark_context_many(const draft_spark_context_many_t* d, void* queue);

/* Final RMS and optional hidden part of confidence */
typedef struct draft_spark_head_t {
  int32_t rows; /* 1..=16 */
  const void* input; /* read: f32 [rows][5120], at a multiple of 4 */
  const void* norm; /* read: f32 [5120], at a multiple of 4 */
  const void* projection; /* read: f32 [5120], at a multiple of 4; may be missing */
  void* output; /* written: half [rows][5120], at a multiple of 16; may be missing */
  void* woven; /* written: half [640][8][8], at a multiple of 16; may be missing. in place of output, for spark_scan and spark_sift: eight inputs of every row in turn */
  void* trust; /* written: f32 [rows], at a multiple of 4; may be missing */
} draft_spark_head_t;
DOORS_CHECK(sizeof(draft_spark_head_t) == 56, "layout");
DOORS_CHECK(offsetof(draft_spark_head_t, trust) == 48, "layout");
int32_t draft_spark_head(const draft_spark_head_t* d, void* queue);

/* DRAFT_TOKENS, full vocabulary, greedy or keyed */
typedef struct draft_spark_chain_t {
  int32_t dead;
  const void* logits; /* read: half [5][129280], at a multiple of 16 */
  const void* code; /* read: u8 [129280][128], at a multiple of 16 */
  const void* bounds; /* read: f32 [129280][4], at a multiple of 4 */
  const void* markov; /* read: u16 [129280][256], at a multiple of 16 */
  const void* embed; /* read: half [129280][256], at a multiple of 16 */
  const void* token; /* read: f32 [129280][4], at a multiple of 4 */
  const void* error; /* read: f32 [129280], at a multiple of 4 */
  const void* anchor; /* read: u64 [1], at a multiple of 8 */
  const void* temperature; /* read: f32 [1], at a multiple of 4 */
  const void* key; /* read: u64 [1], at a multiple of 8 */
  const void* positions; /* read: u64 [5], at a multiple of 8 */
  void* floor; /* read and written: i32 [5], at a multiple of 4. INT_MIN between launches */
  void* best; /* work space: i32 [43][2], at a multiple of 4 */
  void* arrived; /* read and written: i32 [1], at a multiple of 4. zero between launches */
  void* flag; /* read and written: i32 [2], at a multiple of 4. initially zero */
  void* tokens; /* written: u64 [5], at a multiple of 8 */
  void* trust; /* read and written: f32 [10], at a multiple of 4; may be missing. first half from spark_head */
  const void* trust_embed; /* read: f32 [256], at a multiple of 4; may be missing */
  const void* row_cost; /* read: f32 [1], at a multiple of 4; may be missing */
} draft_spark_chain_t;
DOORS_CHECK(sizeof(draft_spark_chain_t) == 160, "layout");
DOORS_CHECK(offsetof(draft_spark_chain_t, row_cost) == 152, "layout");
int32_t draft_spark_chain(const draft_spark_chain_t* d, void* queue);

/* DRAFT_TOKENS, four quarters, separate boxes as spark_verify_four, greedy or keyed */
typedef struct draft_spark_chain_four_t {
  int32_t rank; /* 0..=3 */
  void* box0; /* read and written: u8 [1040], at a multiple of 16 */
  void* box1; /* read and written: u8 [1040], at a multiple of 16 */
  void* box2; /* read and written: u8 [1040], at a multiple of 16 */
  void* box3; /* read and written: u8 [1040], at a multiple of 16 */
  int32_t dead;
  const void* logits; /* read: half [5][32320], at a multiple of 16 */
  const void* code; /* read: u8 [32320][128], at a multiple of 16 */
  const void* bounds; /* read: f32 [32320][4], at a multiple of 4 */
  const void* markov; /* read: u16 [32320][256], at a multiple of 16 */
  const void* embed; /* read: half [129280][256], at a multiple of 16 */
  const void* token; /* read: f32 [129280][4], at a multiple of 4 */
  const void* error; /* read: f32 [129280], at a multiple of 4 */
  const void* anchor; /* read: u64 [1], at a multiple of 8 */
  const void* temperature; /* read: f32 [1], at a multiple of 4 */
  const void* key; /* read: u64 [1], at a multiple of 8 */
  const void* positions; /* read: u64 [5], at a multiple of 8 */
  void* floor; /* read and written: i32 [5], at a multiple of 4. INT_MIN between launches */
  void* best; /* work space: i32 [43][2], at a multiple of 4 */
  void* arrived; /* read and written: i32 [1], at a multiple of 4. zero between launches */
  void* flag; /* read and written: i32 [2], at a multiple of 4. initially zero */
  void* tokens; /* written: u64 [5], at a multiple of 8 */
  void* trust; /* read and written: f32 [10], at a multiple of 4; may be missing. first half from spark_head */
  const void* trust_embed; /* read: f32 [256], at a multiple of 4; may be missing */
  const void* row_cost; /* read: f32 [1], at a multiple of 4; may be missing */
} draft_spark_chain_four_t;
DOORS_CHECK(sizeof(draft_spark_chain_four_t) == 200, "layout");
DOORS_CHECK(offsetof(draft_spark_chain_four_t, row_cost) == 192, "layout");
int32_t draft_spark_chain_four(const draft_spark_chain_four_t* d, void* queue);

/* Multi-chat DRAFT_TOKENS (2..=4 chats) with optional fused spark_note in one TP4 launch, reading the Q4 table once per step and exchanging all chats together */
typedef struct draft_spark_chain_four_many_t {
  int32_t chats; /* 2..=4 */
  int32_t rank; /* 0..=3 */
  void* box0; /* read and written: u8 [1040], at a multiple of 16 */
  void* box1; /* read and written: u8 [1040], at a multiple of 16 */
  void* box2; /* read and written: u8 [1040], at a multiple of 16 */
  void* box3; /* read and written: u8 [1040], at a multiple of 16 */
  int32_t dead;
  const void* logits; /* read: half [chats * 5][32320], at a multiple of 16 */
  const void* code; /* read: u8 [32320][128], at a multiple of 16 */
  const void* bounds; /* read: f32 [32320][4], at a multiple of 4 */
  const void* markov; /* read: u16 [32320][256], at a multiple of 16 */
  const void* embed; /* read: half [129280][256], at a multiple of 16 */
  const void* token; /* read: f32 [129280][4], at a multiple of 4 */
  const void* error; /* read: f32 [129280], at a multiple of 4 */
  void* control0; /* read and written: i32 [16], at a multiple of 16. anchor64, key64, temp, row_cost, floor[5], arrived, flag[2], pad */
  void* control1; /* read and written: i32 [16], at a multiple of 16 */
  void* control2; /* read and written: i32 [16], at a multiple of 16; may be missing */
  void* control3; /* read and written: i32 [16], at a multiple of 16; may be missing */
  const void* positions0; /* read: u64 [5], at a multiple of 8 */
  const void* positions1; /* read: u64 [5], at a multiple of 8 */
  const void* positions2; /* read: u64 [5], at a multiple of 8; may be missing */
  const void* positions3; /* read: u64 [5], at a multiple of 8; may be missing */
  void* best; /* work space: i32 [43][2], at a multiple of 4 */
  void* tokens0; /* written: u64 [5], at a multiple of 8 */
  void* tokens1; /* written: u64 [5], at a multiple of 8 */
  void* tokens2; /* written: u64 [5], at a multiple of 8; may be missing */
  void* tokens3; /* written: u64 [5], at a multiple of 8; may be missing */
  void* trust0; /* read and written: f32 [10], at a multiple of 16 */
  void* trust1; /* read and written: f32 [10], at a multiple of 16 */
  void* trust2; /* read and written: f32 [10], at a multiple of 16; may be missing */
  void* trust3; /* read and written: f32 [10], at a multiple of 16; may be missing */
  const void* trust_embed; /* read: f32 [256], at a multiple of 4 */
  void* report0; /* read and written: i32 [14], at a multiple of 4; may be missing */
  void* report1; /* read and written: i32 [14], at a multiple of 4; may be missing */
  void* report2; /* read and written: i32 [14], at a multiple of 4; may be missing */
  void* report3; /* read and written: i32 [14], at a multiple of 4; may be missing */
  void* confidence; /* written: f32 [5], at a multiple of 4; may be missing */
} draft_spark_chain_four_many_t;
DOORS_CHECK(sizeof(draft_spark_chain_four_many_t) == 288, "layout");
DOORS_CHECK(offsetof(draft_spark_chain_four_many_t, confidence) == 280, "layout");
int32_t draft_spark_chain_four_many(const draft_spark_chain_four_many_t* d, void* queue);

/* Five Q4 proposals and the exact scores used to draw them, full vocabulary */
typedef struct draft_spark_draw_t {
  int32_t dead;
  const void* logits; /* read: half [5][129280], at a multiple of 16 */
  const void* temperature; /* read: f32 [1], at a multiple of 4. positive */
  const void* key; /* read: u64 [1], at a multiple of 8 */
  const void* positions; /* read: u64 [5], at a multiple of 8. predicted places */
  void* scores; /* written: f32 [5][129280], at a multiple of 4 */
  void* drawn; /* written: u64 [5][2], at a multiple of 8. token id, predicted place */
  void* arrived; /* read and written: i32 [1], at a multiple of 4. zero between calls */
  const void* code; /* read: u8 [129280][128], at a multiple of 16 */
  const void* bounds; /* read: f32 [129280][4], at a multiple of 4 */
  const void* embed; /* read: half [129280][256], at a multiple of 16 */
  const void* token; /* read: f32 [129280][4], at a multiple of 4 */
  const void* anchor; /* read: u64 [1], at a multiple of 8 */
  void* best; /* work space: i32 [43][2], at a multiple of 4 */
  void* flag; /* read and written: i32 [2], at a multiple of 4. initially zero */
  void* tokens; /* written: u64 [5], at a multiple of 8 */
} draft_spark_draw_t;
DOORS_CHECK(sizeof(draft_spark_draw_t) == 128, "layout");
DOORS_CHECK(offsetof(draft_spark_draw_t, tokens) == 120, "layout");
int32_t draft_spark_draw(const draft_spark_draw_t* d, void* queue);

/* Compare the recorded proposals to the target laws, full vocabulary */
typedef struct draft_spark_weigh_t {
  int32_t rows; /* 1..=6 */
  int32_t dead;
  const void* logits; /* read: half [rows][129280], at a multiple of 16 */
  const void* temperature; /* read: f32 [1], at a multiple of 4. positive */
  const void* key; /* read: u64 [1], at a multiple of 8 */
  const void* positions; /* read: u64 [rows], at a multiple of 8. input places */
  const void* scores; /* read: f32 [5][129280], at a multiple of 4 */
  void* drawn; /* read and written: u64 [5][2], at a multiple of 8. token id, predicted place */
  void* arrived; /* read and written: i32 [1], at a multiple of 4. zero between calls */
  const void* drafts; /* read: i32 [rows], at a multiple of 4 */
  void* state; /* read and written: i32 [4], at a multiple of 4. prefix, law, count of foreign guesses, reserved */
  void* norm; /* read and written: f32 [2], at a multiple of 4 */
  void* part; /* work space: f32 [(2 * rows) - 1][64][2], at a multiple of 4 */
} draft_spark_weigh_t;
DOORS_CHECK(sizeof(draft_spark_weigh_t) == 96, "layout");
DOORS_CHECK(offsetof(draft_spark_weigh_t, part) == 88, "layout");
int32_t draft_spark_weigh(const draft_spark_weigh_t* d, void* queue);

/* Draw the residual or bonus and consume recorded places, full vocabulary */
typedef struct draft_spark_last_t {
  int32_t rows; /* 1..=6 */
  int32_t dead;
  const void* logits; /* read: half [rows][129280], at a multiple of 16 */
  const void* temperature; /* read: f32 [1], at a multiple of 4. positive */
  const void* key; /* read: u64 [1], at a multiple of 8 */
  const void* positions; /* read: u64 [rows], at a multiple of 8. input places */
  const void* scores; /* read: f32 [5][129280], at a multiple of 4 */
  void* drawn; /* read and written: u64 [5][2], at a multiple of 8. token id, predicted place */
  void* arrived; /* read and written: i32 [1], at a multiple of 4. zero between calls */
  const void* drafts; /* read: i32 [rows], at a multiple of 4 */
  void* state; /* read and written: i32 [4], at a multiple of 4. prefix, law, count of foreign guesses, reserved */
  void* norm; /* read and written: f32 [2], at a multiple of 4 */
  void* best; /* work space: i32 [64][4], at a multiple of 4 */
  void* tokens; /* written: u64 [rows], at a multiple of 8 */
  void* kept; /* written: i32 [1], at a multiple of 4 */
} draft_spark_last_t;
DOORS_CHECK(sizeof(draft_spark_last_t) == 112, "layout");
DOORS_CHECK(offsetof(draft_spark_last_t, kept) == 104, "layout");
int32_t draft_spark_last(const draft_spark_last_t* d, void* queue);

/* Five Q4 proposals and the exact scores used to draw them, TP4 */
typedef struct draft_spark_draw_four_t {
  int32_t rank; /* 0..=3 */
  void* box0; /* read and written: u8 [1424], at a multiple of 16 */
  void* box1; /* read and written: u8 [1424], at a multiple of 16 */
  void* box2; /* read and written: u8 [1424], at a multiple of 16 */
  void* box3; /* read and written: u8 [1424], at a multiple of 16 */
  int32_t dead;
  const void* logits; /* read: half [5][32320], at a multiple of 16 */
  const void* temperature; /* read: f32 [1], at a multiple of 4. positive */
  const void* key; /* read: u64 [1], at a multiple of 8 */
  const void* positions; /* read: u64 [5], at a multiple of 8. predicted places */
  void* scores; /* written: f32 [5][32320], at a multiple of 4 */
  void* drawn; /* written: u64 [5][2], at a multiple of 8. token id, predicted place */
  void* arrived; /* read and written: i32 [1], at a multiple of 4. zero between calls */
  const void* code; /* read: u8 [32320][128], at a multiple of 16 */
  const void* bounds; /* read: f32 [32320][4], at a multiple of 4 */
  const void* embed; /* read: half [129280][256], at a multiple of 16 */
  const void* token; /* read: f32 [129280][4], at a multiple of 4 */
  const void* anchor; /* read: u64 [1], at a multiple of 8 */
  void* best; /* work space: i32 [43][2], at a multiple of 4 */
  void* flag; /* read and written: i32 [2], at a multiple of 4. initially zero */
  void* tokens; /* written: u64 [5], at a multiple of 8 */
} draft_spark_draw_four_t;
DOORS_CHECK(sizeof(draft_spark_draw_four_t) == 168, "layout");
DOORS_CHECK(offsetof(draft_spark_draw_four_t, tokens) == 160, "layout");
int32_t draft_spark_draw_four(const draft_spark_draw_four_t* d, void* queue);

/* Compare the recorded proposals to the target laws, TP4 */
typedef struct draft_spark_weigh_four_t {
  int32_t rank; /* 0..=3 */
  void* box0; /* read and written: u8 [1424], at a multiple of 16 */
  void* box1; /* read and written: u8 [1424], at a multiple of 16 */
  void* box2; /* read and written: u8 [1424], at a multiple of 16 */
  void* box3; /* read and written: u8 [1424], at a multiple of 16 */
  int32_t rows; /* 1..=6 */
  int32_t dead;
  const void* logits; /* read: half [rows][32320], at a multiple of 16 */
  const void* temperature; /* read: f32 [1], at a multiple of 4. positive */
  const void* key; /* read: u64 [1], at a multiple of 8 */
  const void* positions; /* read: u64 [rows], at a multiple of 8. input places */
  const void* scores; /* read: f32 [5][32320], at a multiple of 4 */
  void* drawn; /* read and written: u64 [5][2], at a multiple of 8. token id, predicted place */
  void* arrived; /* read and written: i32 [1], at a multiple of 4. zero between calls */
  const void* drafts; /* read: i32 [rows], at a multiple of 4 */
  void* state; /* read and written: i32 [4], at a multiple of 4. prefix, law, count of foreign guesses, reserved */
  void* norm; /* read and written: f32 [2], at a multiple of 4 */
  void* part; /* work space: f32 [(2 * rows) - 1][16][2], at a multiple of 4 */
} draft_spark_weigh_four_t;
DOORS_CHECK(sizeof(draft_spark_weigh_four_t) == 136, "layout");
DOORS_CHECK(offsetof(draft_spark_weigh_four_t, part) == 128, "layout");
int32_t draft_spark_weigh_four(const draft_spark_weigh_four_t* d, void* queue);

/* Draw the residual or bonus and consume recorded places, TP4 */
typedef struct draft_spark_last_four_t {
  int32_t rank; /* 0..=3 */
  void* box0; /* read and written: u8 [1424], at a multiple of 16 */
  void* box1; /* read and written: u8 [1424], at a multiple of 16 */
  void* box2; /* read and written: u8 [1424], at a multiple of 16 */
  void* box3; /* read and written: u8 [1424], at a multiple of 16 */
  int32_t rows; /* 1..=6 */
  int32_t dead;
  const void* logits; /* read: half [rows][32320], at a multiple of 16 */
  const void* temperature; /* read: f32 [1], at a multiple of 4. positive */
  const void* key; /* read: u64 [1], at a multiple of 8 */
  const void* positions; /* read: u64 [rows], at a multiple of 8. input places */
  const void* scores; /* read: f32 [5][32320], at a multiple of 4 */
  void* drawn; /* read and written: u64 [5][2], at a multiple of 8. token id, predicted place */
  void* arrived; /* read and written: i32 [1], at a multiple of 4. zero between calls */
  const void* drafts; /* read: i32 [rows], at a multiple of 4 */
  void* state; /* read and written: i32 [4], at a multiple of 4. prefix, law, count of foreign guesses, reserved */
  void* norm; /* read and written: f32 [2], at a multiple of 4 */
  void* best; /* work space: i32 [16][4], at a multiple of 4 */
  void* tokens; /* written: u64 [rows], at a multiple of 8 */
  void* kept; /* written: i32 [1], at a multiple of 4 */
} draft_spark_last_four_t;
DOORS_CHECK(sizeof(draft_spark_last_four_t) == 152, "layout");
DOORS_CHECK(offsetof(draft_spark_last_four_t, kept) == 144, "layout");
int32_t draft_spark_last_four(const draft_spark_last_four_t* d, void* queue);

/* Route five guesses and project shared gate and up together */
typedef struct draft_spark_open_t {
  const void* gate; /* read: u8 [18][320][32][16], at a multiple of 16 */
  const void* gate_scale; /* read: u8 [18][160], at a multiple of 16 */
  const void* up; /* read: u8 [18][320][32][16], at a multiple of 16 */
  const void* up_scale; /* read: u8 [18][160], at a multiple of 16 */
  const void* input; /* read: half [5][5120], at a multiple of 16 */
  const void* router; /* read: f32 [128][5120], at a multiple of 4 */
  const void* bias; /* read: f32 [128], at a multiple of 4 */
  void* both; /* written: half [5][1152], at a multiple of 16 */
  void* logits; /* written: f32 [5][128], at a multiple of 4 */
  void* probs; /* written: f32 [5][3], at a multiple of 4 */
  void* perm; /* written: i32 [15], at a multiple of 4 */
  void* ids; /* written: i32 [15], at a multiple of 4 */
  void* off; /* written: i32 [16], at a multiple of 4 */
  void* count; /* read and written: i32 [1], at a multiple of 4. zero between launches */
  int32_t late; /* 0..=5 */
  const void* sums; /* read: f32 [5][80][32], at a multiple of 16; may be missing */
  const void* half; /* read: u8 [1976832], at a multiple of 256; may be missing */
  void* pre; /* written: f32 [late][4], at a multiple of 16; may be missing */
  void* mix; /* written: f32 [late][20], at a multiple of 16; may be missing */
} draft_spark_open_t;
DOORS_CHECK(sizeof(draft_spark_open_t) == 152, "layout");
DOORS_CHECK(offsetof(draft_spark_open_t, mix) == 144, "layout");
int32_t draft_spark_open(const draft_spark_open_t* d, void* queue);

/* Route 10, 15, or 20 multi-chat guesses and project shared gate/up in one launch, grouping shared experts across chats */
typedef struct draft_spark_open_many_t {
  int32_t rows; /* 10..=20 */
  const void* gate; /* read: u8 [18][320][32][16], at a multiple of 16 */
  const void* gate_scale; /* read: u8 [18][160], at a multiple of 16 */
  const void* up; /* read: u8 [18][320][32][16], at a multiple of 16 */
  const void* up_scale; /* read: u8 [18][160], at a multiple of 16 */
  const void* input; /* read: half [rows][5120], at a multiple of 16 */
  const void* router; /* read: f32 [128][5120], at a multiple of 4 */
  const void* bias; /* read: f32 [128], at a multiple of 4 */
  void* both; /* written: half [rows][1152], at a multiple of 16 */
  void* logits; /* written: f32 [rows][128], at a multiple of 4 */
  void* probs; /* written: f32 [rows][3], at a multiple of 4 */
  void* perm; /* written: i32 [rows * 3], at a multiple of 4 */
  void* ids; /* written: i32 [rows * 3], at a multiple of 4 */
  void* off; /* written: i32 [(rows * 3) + 1], at a multiple of 4 */
  void* count; /* read and written: i32 [1], at a multiple of 4 */
  int32_t late; /* 0..=20 */
  const void* sums; /* read: f32 [rows][80][32], at a multiple of 16; may be missing */
  const void* half; /* read: u8 [1976832], at a multiple of 256; may be missing */
  void* pre; /* written: f32 [late][4], at a multiple of 16; may be missing */
  void* mix; /* written: f32 [late][20], at a multiple of 16; may be missing */
} draft_spark_open_many_t;
DOORS_CHECK(sizeof(draft_spark_open_many_t) == 160, "layout");
DOORS_CHECK(offsetof(draft_spark_open_many_t, mix) == 152, "layout");
int32_t draft_spark_open_many(const draft_spark_open_many_t* d, void* queue);

/* Gate and up of the routed experts, a block 32 outputs of one expert for the routes that chose it */
typedef struct draft_spark_up_t {
  int32_t experts; /* 1..=128 */
  const void* input; /* read: half [5][5120], at a multiple of 16 */
  const void* codes; /* read: u8 [experts][1152][2560], at a multiple of 8 */
  const void* scales; /* read: u8 [experts][1152][160], at a multiple of 16 */
  const void* perm; /* read: i32 [15], at a multiple of 4 */
  const void* ids; /* read: i32 [15], at a multiple of 4 */
  const void* off; /* read: i32 [16], at a multiple of 4 */
  void* output; /* written: half [15][1152], at a multiple of 4 */
} draft_spark_up_t;
DOORS_CHECK(sizeof(draft_spark_up_t) == 64, "layout");
DOORS_CHECK(offsetof(draft_spark_up_t, output) == 56, "layout");
int32_t draft_spark_up(const draft_spark_up_t* d, void* queue);

/* Gate and up of routed experts for 10, 15, or 20 multi-chat guesses, reading each chosen expert once */
typedef struct draft_spark_up_many_t {
  int32_t rows; /* 10..=20 */
  int32_t experts; /* 1..=128 */
  const void* input; /* read: half [rows][5120], at a multiple of 16 */
  const void* codes; /* read: u8 [experts][1152][2560], at a multiple of 8 */
  const void* scales; /* read: u8 [experts][1152][160], at a multiple of 16 */
  const void* perm; /* read: i32 [rows * 3], at a multiple of 4 */
  const void* ids; /* read: i32 [rows * 3], at a multiple of 4 */
  const void* off; /* read: i32 [(rows * 3) + 1], at a multiple of 4 */
  void* output; /* written: half [rows * 3][1152], at a multiple of 4 */
} draft_spark_up_many_t;
DOORS_CHECK(sizeof(draft_spark_up_many_t) == 64, "layout");
DOORS_CHECK(offsetof(draft_spark_up_many_t, output) == 56, "layout");
int32_t draft_spark_up_many(const draft_spark_up_many_t* d, void* queue);

/* The gated products of twenty rows, then the second matrices of the routed and of the shared expert */
typedef struct draft_spark_down_t {
  int32_t experts; /* 1..=128 */
  const void* both; /* read: half [20][1152], at a multiple of 4. spark_up's fifteen rows, then the five of spark_open */
  const void* probs; /* read: f32 [5][3], at a multiple of 4. inside the product; the shared expert has 1 */
  const void* perm; /* read: i32 [15], at a multiple of 4 */
  const void* ids; /* read: i32 [15], at a multiple of 4 */
  const void* off; /* read: i32 [16], at a multiple of 4 */
  const void* codes; /* read: u8 [experts][5120][288], at a multiple of 8 */
  const void* scales; /* read: u8 [experts][5120][18], at a multiple of 16 */
  const void* shared; /* read: u8 [160][36][32][16], at a multiple of 16 */
  const void* shared_scale; /* read: u8 [160][18], at a multiple of 16 */
  void* output; /* written: half [20][5120], at a multiple of 4 */
} draft_spark_down_t;
DOORS_CHECK(sizeof(draft_spark_down_t) == 88, "layout");
DOORS_CHECK(offsetof(draft_spark_down_t, output) == 80, "layout");
int32_t draft_spark_down(const draft_spark_down_t* d, void* queue);

/* Multi-chat routed + shared down projection for 10, 15, or 20 guesses, reading each chosen expert once into per-chat [chat][20][5120] output */
typedef struct draft_spark_down_many_t {
  int32_t rows; /* 10..=20 */
  int32_t experts; /* 1..=128 */
  const void* both; /* read: half [rows * 4][1152], at a multiple of 4. spark_up_many's 3*rows rows, then spark_open_many's rows rows */
  const void* probs; /* read: f32 [rows][3], at a multiple of 4 */
  const void* perm; /* read: i32 [rows * 3], at a multiple of 4 */
  const void* ids; /* read: i32 [rows * 3], at a multiple of 4 */
  const void* off; /* read: i32 [(rows * 3) + 1], at a multiple of 4 */
  const void* codes; /* read: u8 [experts][5120][288], at a multiple of 8 */
  const void* scales; /* read: u8 [experts][5120][18], at a multiple of 16 */
  const void* shared; /* read: u8 [160][36][32][16], at a multiple of 16 */
  const void* shared_scale; /* read: u8 [160][18], at a multiple of 16 */
  void* output; /* written: half [rows * 4][5120], at a multiple of 4 */
} draft_spark_down_many_t;
DOORS_CHECK(sizeof(draft_spark_down_many_t) == 88, "layout");
DOORS_CHECK(offsetof(draft_spark_down_many_t, output) == 80, "layout");
int32_t draft_spark_down_many(const draft_spark_down_many_t* d, void* queue);

/* The sum over four cards, the streams, the next half's normalized input and what its coefficients come from; or the end of the guesses */
typedef struct draft_spark_settle_t {
  int32_t rank; /* 0..=3 */
  void* status; /* read and written: u8 [256], at a multiple of 16. the head of this card's box, for a fault */
  void* box0; /* read and written: u8 [819200], at a multiple of 16. all bytes 0x7f once */
  void* box1; /* read and written: u8 [819200], at a multiple of 16 */
  void* box2; /* read and written: u8 [819200], at a multiple of 16 */
  void* box3; /* read and written: u8 [819200], at a multiple of 16 */
  const void* part; /* read: half [5][5120], at a multiple of 4; may be missing. the attention's, or */
  const void* routes; /* read: half [20][5120], at a multiple of 4; may be missing. what spark_down leaves */
  const void* next; /* read: u8 [1976832], at a multiple of 256; may be missing. the next half's fn, scales, bases and norm; without it the guesses end here */
  void* wide; /* read and written: f32 [5][4][5120], at a multiple of 8. the last step leaves it as it was */
  const void* mix; /* read: f32 [5][20], at a multiple of 16. of the half that ends: four gains, then the transport */
  const void* pre; /* read: f32 [5][4], at a multiple of 16. how the next half reads the streams */
  void* hidden; /* written: half [5][5120], at a multiple of 4; may be missing */
  void* flat; /* written: f32 [5][5120], at a multiple of 8; may be missing. with no next half: the rows collapsed */
  void* sums; /* written: f32 [5][80][32], at a multiple of 16; may be missing. for the coefficients that come after this half's: spark_attend or spark_open */
  void* told; /* read and written: u32 [50][64], at a multiple of 32. zero once: the rows' squares, eight in every 256 bytes; their sign says in which launch they were written */
} draft_spark_settle_t;
DOORS_CHECK(sizeof(draft_spark_settle_t) == 128, "layout");
DOORS_CHECK(offsetof(draft_spark_settle_t, told) == 120, "layout");
int32_t draft_spark_settle(const draft_spark_settle_t* d, void* queue);

/* Multi-chat drafter settle (10, 15, or 20 rows across 2..=4 chats) in one four-card exchange */
typedef struct draft_spark_settle_many_t {
  int32_t rank; /* 0..=3 */
  int32_t rows; /* 10..=20. 5 * chats (10, 15, or 20) */
  void* status; /* read and written: u8 [256], at a multiple of 16 */
  void* box0; /* read and written: u8 [3276800], at a multiple of 16. all bytes 0x7f once: 2 banks * 4 cards * 20 * 5120 * 4 */
  void* box1; /* read and written: u8 [3276800], at a multiple of 16 */
  void* box2; /* read and written: u8 [3276800], at a multiple of 16 */
  void* box3; /* read and written: u8 [3276800], at a multiple of 16 */
  const void* part; /* read: half [rows][5120], at a multiple of 4; may be missing */
  const void* routes; /* read: half [rows * 4][5120], at a multiple of 4; may be missing. per chat: 15 routed rows then 5 shared rows */
  const void* next; /* read: u8 [1976832], at a multiple of 256; may be missing */
  void* wide; /* read and written: f32 [rows][4][5120], at a multiple of 8 */
  const void* mix; /* read: f32 [rows][20], at a multiple of 16 */
  const void* pre; /* read: f32 [rows][4], at a multiple of 16 */
  void* hidden; /* written: half [rows][5120], at a multiple of 4; may be missing */
  void* flat; /* written: f32 [rows][5120], at a multiple of 8; may be missing */
  void* sums; /* written: f32 [rows][80][32], at a multiple of 16; may be missing */
  void* told; /* read and written: u32 [200][64], at a multiple of 32. zero once: 20 rows * 80 strips spaced by apart() */
} draft_spark_settle_many_t;
DOORS_CHECK(sizeof(draft_spark_settle_many_t) == 128, "layout");
DOORS_CHECK(offsetof(draft_spark_settle_many_t, told) == 120, "layout");
int32_t draft_spark_settle_many(const draft_spark_settle_many_t* d, void* queue);

/* Target verification, greedy or keyed sampling, longest matching prefix and bonus */
typedef struct draft_verify_t {
  int32_t rows; /* 1..=6 */
  const void* meta; /* read: i32 [8], at a multiple of 4 */
  const void* dice; /* read: i32 [4], at a multiple of 4. key lo/hi, temperature f32 (0 greedy), row_cost f32 */
  const void* wide; /* read: f32 [rows][4][5120], at a multiple of 4. only final row for read */
  const void* pre; /* read: f32 [rows][4], at a multiple of 4 */
  const void* words; /* read: i32 [rows], at a multiple of 4 */
  const void* norm; /* read: u8 [5120][2], at a multiple of 16 */
  const void* head; /* read: u8 [129280][5120][2], at a multiple of 16 */
  void* logits; /* work space: f32 [rows][129280], at a multiple of 4 */
  void* report; /* written: i32 [14], at a multiple of 4. piece lo/hi, count, target[6], next[5] */
  void* next; /* written: i32 [8], at a multiple of 4. copy meta, first += input-count - rows + accepted, count=5 */
  void* noise; /* written: i32 [5], at a multiple of 4. last accepted target, four times 128799 */
} draft_verify_t;
DOORS_CHECK(sizeof(draft_verify_t) == 96, "layout");
DOORS_CHECK(offsetof(draft_verify_t, noise) == 88, "layout");
int32_t draft_verify(const draft_verify_t* d, void* queue);

/* Append projected means of committed target inputs to a draft ring */
typedef struct draft_context_t {
  int32_t rows; /* 1..=4092 */
  int32_t span; /* 1..=90000000 */
  const void* meta; /* read: i32 [8], at a multiple of 4 */
  const void* next; /* read: i32 [8], at a multiple of 4; may be missing. exclude p >= next[1] when present */
  const void* matrix; /* read: u8 [span], at a multiple of 16. F main_proj[5120,15360], B main_norm[5120] */
  int32_t bytes_kv; /* 1..=3000000 */
  const void* projection; /* read: u8 [bytes_kv], at a multiple of 16. last two arrays of draft latent span */
  const void* a; /* read: half [rows][5120], at a multiple of 16 */
  const void* b; /* read: half [rows][5120], at a multiple of 16 */
  const void* c; /* read: half [rows][5120], at a multiple of 16 */
  void* temp; /* work space: half [rows][5120], at a multiple of 16 */
  void* ring; /* read and written: half [256][512], at a multiple of 16 */
} draft_context_t;
DOORS_CHECK(sizeof(draft_context_t) == 88, "layout");
DOORS_CHECK(offsetof(draft_context_t, ring) == 80, "layout");
int32_t draft_context(const draft_context_t* d, void* queue);

/* Five chained Markov draws after three draft blocks, greedy or keyed sampling */
typedef struct draft_markov_t {
  const void* meta; /* read: i32 [8], at a multiple of 4 */
  const void* dice; /* read: i32 [4], at a multiple of 4 */
  const void* wide; /* read: f32 [5][4][5120], at a multiple of 4 */
  const void* pre; /* read: f32 [5][4], at a multiple of 4 */
  const void* noise; /* read: i32 [5], at a multiple of 4 */
  const void* head; /* read: u8 [129280][5120][2], at a multiple of 16 */
  int32_t span; /* 1..=140000000 */
  const void* matrix; /* read: u8 [span], at a multiple of 16. B norm[5120], embed[129280,256], markov[129280,256], confidence[1,5376] */
  void* logits; /* work space: f32 [5][129280], at a multiple of 4 */
  void* report; /* read and written: i32 [14], at a multiple of 4 */
  void* confidence; /* written: f32 [5], at a multiple of 4 */
} draft_markov_t;
DOORS_CHECK(sizeof(draft_markov_t) == 88, "layout");
DOORS_CHECK(offsetof(draft_markov_t, confidence) == 80, "layout");
int32_t draft_markov(const draft_markov_t* d, void* queue);

/* Two groups of up to eight masks sharing a Qwen4 head shard */
typedef struct draft_qwen_head_t {
  int32_t rows; /* 9..=16 */
  int32_t columns; /* 62080..=248320 */
  const void* input; /* read: half [rows][2048], at a multiple of 16 */
  const void* matrix; /* read: half [columns][2048], at a multiple of 16 */
  void* output; /* written: half [rows][columns], at a multiple of 16 */
} draft_qwen_head_t;
DOORS_CHECK(sizeof(draft_qwen_head_t) == 32, "layout");
DOORS_CHECK(offsetof(draft_qwen_head_t, output) == 24, "layout");
int32_t draft_qwen_head(const draft_qwen_head_t* d, void* queue);

/* All five K,V projections of the confirmed rows */
typedef struct draft_qwen_history_t {
  int32_t rows; /* 1..=16 */
  const void* input; /* read: half [rows][2048], at a multiple of 16 */
  const void* layer0; /* read: half [2][256][2048], at a multiple of 16 */
  const void* layer1; /* read: half [2][256][2048], at a multiple of 16 */
  const void* layer2; /* read: half [2][256][2048], at a multiple of 16 */
  const void* layer3; /* read: half [2][256][2048], at a multiple of 16 */
  const void* layer4; /* read: half [2][256][2048], at a multiple of 16 */
  void* output; /* written: half [5][2][rows][256], at a multiple of 16 */
} draft_qwen_history_t;
DOORS_CHECK(sizeof(draft_qwen_history_t) == 64, "layout");
DOORS_CHECK(offsetof(draft_qwen_history_t, output) == 56, "layout");
int32_t draft_qwen_history(const draft_qwen_history_t* d, void* queue);

/* Raw Qwen4 anchor and mask embeddings, float residual and RMS */
typedef struct draft_dense_seed_t {
  int32_t rows; /* 2..=8 */
  const void* anchor; /* read: i32 [1], at a multiple of 4 */
  const void* table; /* read: half [248320][2048], at a multiple of 16 */
  const void* weight; /* read: half [2048], at a multiple of 16 */
  void* past; /* written: f32 [rows][2048], at a multiple of 4 */
  void* output; /* written: half [rows][2048], at a multiple of 16 */
} draft_dense_seed_t;
DOORS_CHECK(sizeof(draft_dense_seed_t) == 48, "layout");
DOORS_CHECK(offsetof(draft_dense_seed_t, output) == 40, "layout");
int32_t draft_dense_seed(const draft_dense_seed_t* d, void* queue);

/* Add filtered update, round to BF16 and normalize */
typedef struct draft_dense_join_t {
  int32_t rows; /* 2..=8 */
  float scale;
  const void* input; /* read: half [rows][2048], at a multiple of 16 */
  const void* weight; /* read: half [2048], at a multiple of 16 */
  void* past; /* read and written: f32 [rows][2048], at a multiple of 4 */
  void* output; /* written: half [rows][2048], at a multiple of 16 */
} draft_dense_join_t;
DOORS_CHECK(sizeof(draft_dense_join_t) == 40, "layout");
DOORS_CHECK(offsetof(draft_dense_join_t, output) == 32, "layout");
int32_t draft_dense_join(const draft_dense_join_t* d, void* queue);

/* Store accepted K and V by absolute position modulo 2056 */
typedef struct draft_dense_keep_t {
  int32_t rows; /* 1..=2048 */
  const void* first; /* read: i32 [1], at a multiple of 4 */
  const void* path; /* read: i32 [rows], at a multiple of 4; may be missing */
  const void* angles; /* read: f32 [rows][128], at a multiple of 4 */
  const void* weight; /* read: half [128], at a multiple of 16 */
  const void* k; /* read: half [rows][256], at a multiple of 16 */
  const void* v; /* read: half [rows][256], at a multiple of 16 */
  void* keys; /* read and written: half [2056][256], at a multiple of 16 */
  void* values; /* read and written: half [2056][256], at a multiple of 16 */
} draft_dense_keep_t;
DOORS_CHECK(sizeof(draft_dense_keep_t) == 72, "layout");
DOORS_CHECK(offsetof(draft_dense_keep_t, values) == 64, "layout");
int32_t draft_dense_keep(const draft_dense_keep_t* d, void* queue);

/* Store accepted K and V (four KV heads) by absolute position modulo 2056 */
typedef struct draft_dense_keep_four_t {
  int32_t rows; /* 1..=2048 */
  const void* first; /* read: i32 [1], at a multiple of 4 */
  const void* path; /* read: i32 [rows], at a multiple of 4; may be missing */
  const void* angles; /* read: f32 [rows][128], at a multiple of 4 */
  const void* weight; /* read: half [128], at a multiple of 16 */
  const void* k; /* read: half [rows][512], at a multiple of 16 */
  const void* v; /* read: half [rows][512], at a multiple of 16 */
  void* keys; /* read and written: half [2056][512], at a multiple of 16 */
  void* values; /* read and written: half [2056][512], at a multiple of 16 */
} draft_dense_keep_four_t;
DOORS_CHECK(sizeof(draft_dense_keep_four_t) == 72, "layout");
DOORS_CHECK(offsetof(draft_dense_keep_four_t, values) == 64, "layout");
int32_t draft_dense_keep_four(const draft_dense_keep_four_t* d, void* queue);

/* Causal IncoAI attention including the current noise key, GQA 16 to 2 */
typedef struct draft_causal_t {
  int32_t rows; /* 2..=8 */
  const void* first; /* read: i32 [1], at a multiple of 4 */
  const void* extra; /* read: i32 [1], at a multiple of 4; may be missing */
  const void* keys; /* read: half [2056][256], at a multiple of 16 */
  const void* values; /* read: half [2056][256], at a multiple of 16 */
  const void* q; /* read: half [rows][2048], at a multiple of 16 */
  const void* k; /* read: half [rows][256], at a multiple of 16 */
  const void* v; /* read: half [rows][256], at a multiple of 16 */
  void* sums; /* work space: f32 [rows][16][32][130], at a multiple of 4 */
  void* output; /* written: half [rows][2048], at a multiple of 16 */
} draft_causal_t;
DOORS_CHECK(sizeof(draft_causal_t) == 80, "layout");
DOORS_CHECK(offsetof(draft_causal_t, output) == 72, "layout");
int32_t draft_causal(const draft_causal_t* d, void* queue);

/* What Qwen4's drafter keeps of up to sixteen rows, in one launch on each of four cards: for each of its five layers the key and the value of every row that this card's queries look at */
typedef struct draft_qwen_past_t {
  int32_t rank; /* 0..=3 */
  int32_t rows; /* 1..=16 */
  int32_t slots; /* 1..=64. chats that the card has room for */
  int32_t which[16]; /* 0..=63. the slot of each row's chat */
  int32_t nth[16]; /* 0..=15. which of its chat's rows it is */
  int32_t stride; /* 16..=1073741824. bytes from a slot's sheet to the next one's */
  int32_t first; /* 0..=1073741820. where in a sheet stands the place of the chat's first row, i32 */
  int32_t angles; /* 0..=1073741820. the cosines and sines of its rows, f32 [rows][2][64] */
  int32_t ring; /* 0..=1073741820. keys and values, as qwen_block reads them */
  void* state; /* read and written: u8 [256], at a multiple of 16 */
  void* post0; /* read and written: u8 [196608], at a multiple of 16 */
  void* post1; /* read and written: u8 [196608], at a multiple of 16 */
  void* post2; /* read and written: u8 [196608], at a multiple of 16 */
  void* post3; /* read and written: u8 [196608], at a multiple of 16 */
  void* work; /* read and written: u8 [20736], at a multiple of 16 */
  const void* taps; /* read: half [rows][5][2048], at a multiple of 16 */
  const void* matrix; /* read: half [512][10240], at a multiple of 16. this card's quarter of the rows of fc */
  const void* norm; /* read: half [2048], at a multiple of 16 */
  const void* layers; /* read: u8 [147012096], at a multiple of 16. as for qwen_block */
  void* sheets; /* read and written: u8 [slots][stride], at a multiple of 16 */
} draft_qwen_past_t;
DOORS_CHECK(sizeof(draft_qwen_past_t) == 248, "layout");
DOORS_CHECK(offsetof(draft_qwen_past_t, sheets) == 240, "layout");
int32_t draft_qwen_past(const draft_qwen_past_t* d, void* queue);

/* What Qwen4's drafter keeps of up to sixteen rows, in one launch on one card: for each of its five layers both heads of keys and values */
typedef struct draft_qwen_past_one_t {
  int32_t rows; /* 1..=16 */
  int32_t slots; /* 1..=64. chats that the card has room for */
  int32_t which[16]; /* 0..=63. the slot of each row's chat */
  int32_t nth[16]; /* 0..=15. which of its chat's rows it is */
  int32_t stride; /* 16..=1073741824. bytes from a slot's sheet to the next one's */
  int32_t first; /* 0..=1073741820. where in a sheet stands the place of the chat's first row, i32 */
  int32_t angles; /* 0..=1073741820. the cosines and sines of its rows, f32 [rows][2][64] */
  int32_t ring; /* 0..=1073741820. keys and values, as qwen_block_one reads them */
  void* state; /* read and written: u8 [256], at a multiple of 16 */
  void* post; /* read and written: u8 [196608], at a multiple of 16 */
  void* work; /* read and written: u8 [41216], at a multiple of 16 */
  const void* taps; /* read: half [rows][5][2048], at a multiple of 16 */
  const void* matrix; /* read: half [2048][10240], at a multiple of 16. whole fc */
  const void* norm; /* read: half [2048], at a multiple of 16 */
  const void* layers; /* read: u8 [493042176], at a multiple of 16. five whole one-card layers and final norm */
  void* sheets; /* read and written: u8 [slots][stride], at a multiple of 16 */
} draft_qwen_past_one_t;
DOORS_CHECK(sizeof(draft_qwen_past_one_t) == 216, "layout");
DOORS_CHECK(offsetof(draft_qwen_past_one_t, sheets) == 208, "layout");
int32_t draft_qwen_past_one(const draft_qwen_past_one_t* d, void* queue);

/* What a ten-tap, four-KV-head Qwen4 drafter keeps of up to sixteen rows on each of four cards */
typedef struct draft_qwen_past_ten_t {
  int32_t rank; /* 0..=3 */
  int32_t rows; /* 1..=16 */
  int32_t slots; /* 1..=64 */
  int32_t which[16]; /* 0..=63 */
  int32_t nth[16]; /* 0..=15 */
  int32_t stride; /* 16..=1073741824 */
  int32_t first; /* 0..=1073741820 */
  int32_t angles; /* 0..=1073741820 */
  int32_t ring; /* 0..=1073741820 */
  void* state; /* read and written: u8 [256], at a multiple of 16 */
  void* post0; /* read and written: u8 [196608], at a multiple of 16 */
  void* post1; /* read and written: u8 [196608], at a multiple of 16 */
  void* post2; /* read and written: u8 [196608], at a multiple of 16 */
  void* post3; /* read and written: u8 [196608], at a multiple of 16 */
  void* work; /* read and written: u8 [20736], at a multiple of 16 */
  const void* taps; /* read: half [rows][10][2048], at a multiple of 16 */
  const void* matrix; /* read: half [512][20480], at a multiple of 16 */
  const void* norm; /* read: half [2048], at a multiple of 16 */
  const void* layers; /* read: u8 [157497856], at a multiple of 16 */
  void* sheets; /* read and written: u8 [slots][stride], at a multiple of 16 */
} draft_qwen_past_ten_t;
DOORS_CHECK(sizeof(draft_qwen_past_ten_t) == 248, "layout");
DOORS_CHECK(offsetof(draft_qwen_past_ten_t, sheets) == 240, "layout");
int32_t draft_qwen_past_ten(const draft_qwen_past_ten_t* d, void* queue);

/* What a ten-tap, four-KV-head Qwen4 drafter keeps of up to sixteen rows on one card */
typedef struct draft_qwen_past_ten_one_t {
  int32_t rows; /* 1..=16 */
  int32_t slots; /* 1..=64 */
  int32_t which[16]; /* 0..=63 */
  int32_t nth[16]; /* 0..=15 */
  int32_t stride; /* 16..=1073741824 */
  int32_t first; /* 0..=1073741820 */
  int32_t angles; /* 0..=1073741820 */
  int32_t ring; /* 0..=1073741820 */
  void* state; /* read and written: u8 [256], at a multiple of 16 */
  void* post; /* read and written: u8 [196608], at a multiple of 16 */
  void* work; /* read and written: u8 [82176], at a multiple of 16 */
  const void* taps; /* read: half [rows][10][2048], at a multiple of 16 */
  const void* matrix; /* read: half [2048][20480], at a multiple of 16 */
  const void* norm; /* read: half [2048], at a multiple of 16 */
  const void* layers; /* read: u8 [503527936], at a multiple of 16 */
  void* sheets; /* read and written: u8 [slots][stride], at a multiple of 16 */
} draft_qwen_past_ten_one_t;
DOORS_CHECK(sizeof(draft_qwen_past_ten_one_t) == 216, "layout");
DOORS_CHECK(offsetof(draft_qwen_past_ten_one_t, sheets) == 208, "layout");
int32_t draft_qwen_past_ten_one(const draft_qwen_past_ten_one_t* d, void* queue);

/* All five layers of Qwen4's drafter in one launch on each of four cards, for up to sixteen rows: of every chat its last word and a mask for each guess. What the cards tell each other, and what the blocks of a card do, is in it */
typedef struct draft_qwen_block_t {
  int32_t rank; /* 0..=3 */
  int32_t rows; /* 2..=16. chats times block */
  int32_t block; /* 2..=8. rows of a chat */
  int32_t slots; /* 1..=64. chats that the card has room for */
  int32_t which[8]; /* 0..=63. each chat's slot */
  int32_t guessed[8]; /* 0..=1. whether its last round had guesses: then its word and how many of them were right stand in its sheet, else its word begins its answer */
  int32_t answered; /* 16..=1048576. bytes from a slot's answer to the next one's, a multiple of 4 */
  int32_t stride; /* 16..=1073741824. bytes from a slot's sheet to the next one's; this and the next five are multiples of 4 */
  int32_t root; /* 0..=1073741820. where in a sheet stands how many words lay before the last round's guesses, i32 */
  int32_t extra; /* 0..=1073741820. how many of those were right, i32 */
  int32_t anchor; /* 0..=1073741820. and the word behind them, i32 */
  int32_t turns; /* 0..=1073741820. cosines and sines of the fifteen places from `root` on, f32 [15][2][64] */
  int32_t ring; /* 0..=1073741820. keys and values of the last 2,048 words, a word at its place modulo 2,056, half [5][2][2056][2][128] */
  void* state; /* read and written: u8 [256], at a multiple of 16 */
  void* post0; /* read and written: u8 [2621440], at a multiple of 16 */
  void* post1; /* read and written: u8 [2621440], at a multiple of 16 */
  void* post2; /* read and written: u8 [2621440], at a multiple of 16 */
  void* post3; /* read and written: u8 [2621440], at a multiple of 16 */
  void* work; /* read and written: u8 [6103808], at a multiple of 16 */
  const void* embed; /* read: half [248320][2048], at a multiple of 16 */
  const void* layers; /* read: u8 [147012096], at a multiple of 16. as the pack has them, but the output and the down matrix have all rows and this card's columns (crates/qwen4/src/draft_block.rs) */
  const void* sheets; /* read: u8 [slots][stride], at a multiple of 16 */
  const void* answers; /* read: u8 [slots][answered], at a multiple of 4 */
  void* output; /* written: half [rows][2048], at a multiple of 16 */
} draft_qwen_block_t;
DOORS_CHECK(sizeof(draft_qwen_block_t) == 200, "layout");
DOORS_CHECK(offsetof(draft_qwen_block_t, output) == 192, "layout");
int32_t draft_qwen_block(const draft_qwen_block_t* d, void* queue);

/* All five layers of Qwen4's drafter in one launch on one card, for up to sixteen rows: of every chat its last word and a mask for each guess */
typedef struct draft_qwen_block_one_t {
  int32_t rows; /* 2..=16. chats times block */
  int32_t block; /* 2..=8. rows of a chat */
  int32_t slots; /* 1..=64. chats that the card has room for */
  int32_t which[8]; /* 0..=63. each chat's slot */
  int32_t guessed[8]; /* 0..=1. whether its last round had guesses */
  int32_t answered; /* 16..=1048576. bytes from a slot's answer to the next one's, a multiple of 4 */
  int32_t stride; /* 16..=1073741824. bytes from a slot's sheet to the next one's; this and the next five are multiples of 4 */
  int32_t root; /* 0..=1073741820. where in a sheet stands how many words lay before the last round's guesses, i32 */
  int32_t extra; /* 0..=1073741820. how many of those were right, i32 */
  int32_t anchor; /* 0..=1073741820. and the word behind them, i32 */
  int32_t turns; /* 0..=1073741820. cosines and sines of the fifteen places from `root` on, f32 [15][2][64] */
  int32_t ring; /* 0..=1073741820. keys and values of the last 2,048 words, half [5][2][2056][2][128] */
  void* state; /* read and written: u8 [256], at a multiple of 16 */
  void* work; /* read and written: u8 [15132928], at a multiple of 16 */
  const void* embed; /* read: half [248320][2048], at a multiple of 16 */
  const void* layers; /* read: u8 [493042176], at a multiple of 16. five whole one-card layers with L4_16 overlays in gate/up and final norm */
  const void* sheets; /* read: u8 [slots][stride], at a multiple of 16 */
  const void* answers; /* read: u8 [slots][answered], at a multiple of 4 */
  void* output; /* written: half [rows][2048], at a multiple of 16 */
} draft_qwen_block_one_t;
DOORS_CHECK(sizeof(draft_qwen_block_one_t) == 160, "layout");
DOORS_CHECK(offsetof(draft_qwen_block_one_t, output) == 152, "layout");
int32_t draft_qwen_block_one(const draft_qwen_block_one_t* d, void* queue);

/* All five layers of a four-KV-head Qwen4 drafter in one launch on each of four cards */
typedef struct draft_qwen_block_four_t {
  int32_t rank; /* 0..=3 */
  int32_t rows; /* 2..=16 */
  int32_t block; /* 2..=8 */
  int32_t slots; /* 1..=64 */
  int32_t which[8]; /* 0..=63 */
  int32_t guessed[8]; /* 0..=1 */
  int32_t answered; /* 16..=1048576 */
  int32_t stride; /* 16..=1073741824 */
  int32_t root; /* 0..=1073741820 */
  int32_t extra; /* 0..=1073741820 */
  int32_t anchor; /* 0..=1073741820 */
  int32_t turns; /* 0..=1073741820 */
  int32_t ring; /* 0..=1073741820 */
  void* state; /* read and written: u8 [256], at a multiple of 16 */
  void* post0; /* read and written: u8 [2621440], at a multiple of 16 */
  void* post1; /* read and written: u8 [2621440], at a multiple of 16 */
  void* post2; /* read and written: u8 [2621440], at a multiple of 16 */
  void* post3; /* read and written: u8 [2621440], at a multiple of 16 */
  void* work; /* read and written: u8 [6103808], at a multiple of 16 */
  const void* embed; /* read: half [248320][2048], at a multiple of 16 */
  const void* layers; /* read: u8 [157497856], at a multiple of 16 */
  const void* sheets; /* read: u8 [slots][stride], at a multiple of 16 */
  const void* answers; /* read: u8 [slots][answered], at a multiple of 4 */
  void* output; /* written: half [rows][2048], at a multiple of 16 */
} draft_qwen_block_four_t;
DOORS_CHECK(sizeof(draft_qwen_block_four_t) == 200, "layout");
DOORS_CHECK(offsetof(draft_qwen_block_four_t, output) == 192, "layout");
int32_t draft_qwen_block_four(const draft_qwen_block_four_t* d, void* queue);

/* All five layers of a four-KV-head Qwen4 drafter in one launch on one card */
typedef struct draft_qwen_block_four_one_t {
  int32_t rows; /* 2..=16 */
  int32_t block; /* 2..=8 */
  int32_t slots; /* 1..=64 */
  int32_t which[8]; /* 0..=63 */
  int32_t guessed[8]; /* 0..=1 */
  int32_t answered; /* 16..=1048576 */
  int32_t stride; /* 16..=1073741824 */
  int32_t root; /* 0..=1073741820 */
  int32_t extra; /* 0..=1073741820 */
  int32_t anchor; /* 0..=1073741820 */
  int32_t turns; /* 0..=1073741820 */
  int32_t ring; /* 0..=1073741820 */
  void* state; /* read and written: u8 [256], at a multiple of 16 */
  void* work; /* read and written: u8 [15296768], at a multiple of 16 */
  const void* embed; /* read: half [248320][2048], at a multiple of 16 */
  const void* layers; /* read: u8 [503527936], at a multiple of 16 */
  const void* sheets; /* read: u8 [slots][stride], at a multiple of 16 */
  const void* answers; /* read: u8 [slots][answered], at a multiple of 4 */
  void* output; /* written: half [rows][2048], at a multiple of 16 */
} draft_qwen_block_four_one_t;
DOORS_CHECK(sizeof(draft_qwen_block_four_one_t) == 160, "layout");
DOORS_CHECK(offsetof(draft_qwen_block_four_one_t, output) == 152, "layout");
int32_t draft_qwen_block_four_one(const draft_qwen_block_four_one_t* d, void* queue);

/* Qwen4 turns and causal attention over independent K,V rings */
typedef struct draft_qwen_rings_t {
  int32_t chats; /* 2..=4 */
  int32_t rows; /* 2..=8 */
  const void* first0; /* read: i32 [1], at a multiple of 4 */
  const void* extra0; /* read: i32 [1], at a multiple of 4; may be missing */
  const void* angles0; /* read: f32 [rows + 7][128], at a multiple of 16 */
  const void* ring0; /* read: half [2][2056][256], at a multiple of 16 */
  const void* first1; /* read: i32 [1], at a multiple of 4 */
  const void* extra1; /* read: i32 [1], at a multiple of 4; may be missing */
  const void* angles1; /* read: f32 [rows + 7][128], at a multiple of 16 */
  const void* ring1; /* read: half [2][2056][256], at a multiple of 16 */
  const void* first2; /* read: i32 [1], at a multiple of 4; may be missing */
  const void* extra2; /* read: i32 [1], at a multiple of 4; may be missing */
  const void* angles2; /* read: f32 [rows + 7][128], at a multiple of 16; may be missing */
  const void* ring2; /* read: half [2][2056][256], at a multiple of 16; may be missing */
  const void* first3; /* read: i32 [1], at a multiple of 4; may be missing */
  const void* extra3; /* read: i32 [1], at a multiple of 4; may be missing */
  const void* angles3; /* read: f32 [rows + 7][128], at a multiple of 16; may be missing */
  const void* ring3; /* read: half [2][2056][256], at a multiple of 16; may be missing */
  const void* q_norm; /* read: half [128], at a multiple of 16 */
  const void* k_norm; /* read: half [128], at a multiple of 16 */
  void* q; /* read and written: half [chats * rows][2048], at a multiple of 16 */
  void* k; /* read and written: half [chats * rows][256], at a multiple of 16 */
  const void* v; /* read: half [chats * rows][256], at a multiple of 16 */
  void* sums; /* work space: f32 [chats * rows][16][32][130], at a multiple of 4 */
  void* output; /* written: half [chats * rows][2048], at a multiple of 16 */
} draft_qwen_rings_t;
DOORS_CHECK(sizeof(draft_qwen_rings_t) == 192, "layout");
DOORS_CHECK(offsetof(draft_qwen_rings_t, output) == 184, "layout");
int32_t draft_qwen_rings(const draft_qwen_rings_t* d, void* queue);

/* Take one highest-scoring successor at each position, with the selected codebook rows */
typedef struct draft_chain_t {
  int32_t steps; /* 1..=7 */
  const void* anchor; /* read: i32 [1], at a multiple of 4 */
  const void* ids; /* read: i32 [steps][16], at a multiple of 4 */
  const void* scores; /* read: f32 [steps][16], at a multiple of 4 */
  const void* projected; /* read: half [steps][256], at a multiple of 16 */
  int32_t entries; /* 16..=248320 */
  const void* roots; /* read: half [256], at a multiple of 16; may be missing */
  const void* before; /* read: half [entries][256], at a multiple of 16 */
  const void* after; /* read: half [entries][256], at a multiple of 16 */
  void* answer; /* written: i32 [2 + (2 * steps)], at a multiple of 4 */
} draft_chain_t;
DOORS_CHECK(sizeof(draft_chain_t) == 80, "layout");
DOORS_CHECK(offsetof(draft_chain_t, answer) == 72, "layout");
int32_t draft_chain(const draft_chain_t* d, void* queue);

/* Positions, unscaled turns and cleared ring table or the counters of spark_context */
typedef struct draft_spark_stamp_t {
  int32_t rows; /* 1..=4092 */
  const void* meta; /* read: i32 [8], at a multiple of 4 */
  const void* following; /* read: i32 [8], at a multiple of 4; may be missing */
  void* kept; /* written: i32 [1], at a multiple of 4 */
  void* positions; /* written: u64 [rows], at a multiple of 8 */
  void* angles; /* written: f32 [rows][64], at a multiple of 4 */
  void* clear; /* written: i32 [4162], at a multiple of 4 */
} draft_spark_stamp_t;
DOORS_CHECK(sizeof(draft_spark_stamp_t) == 56, "layout");
DOORS_CHECK(offsetof(draft_spark_stamp_t, clear) == 48, "layout");
int32_t draft_spark_stamp(const draft_spark_stamp_t* d, void* queue);

/* Publish the longest verified prefix and seed the next draft */
typedef struct draft_spark_confirm_t {
  int32_t rows; /* 1..=6 */
  const void* meta; /* read: i32 [8], at a multiple of 4 */
  const void* kept; /* read: i32 [1], at a multiple of 4 */
  const void* tokens; /* read: u64 [rows], at a multiple of 8 */
  void* report; /* written: i32 [14], at a multiple of 4 */
  void* following; /* written: i32 [8], at a multiple of 4 */
  void* noise; /* written: i32 [5], at a multiple of 4 */
} draft_spark_confirm_t;
DOORS_CHECK(sizeof(draft_spark_confirm_t) == 56, "layout");
DOORS_CHECK(offsetof(draft_spark_confirm_t, noise) == 48, "layout");
int32_t draft_spark_confirm(const draft_spark_confirm_t* d, void* queue);

/* Join two verified causal slices (6 + tail) into one prefix, two 56-byte receipts, and one next draft anchor */
typedef struct draft_spark_confirm_wide_t {
  int32_t rows; /* 7..=8 */
  const void* meta; /* read: i32 [8], at a multiple of 4 */
  const void* drafts; /* read: i32 [rows], at a multiple of 4 */
  const void* kept0; /* read: i32 [1], at a multiple of 4 */
  const void* tokens0; /* read: u64 [6], at a multiple of 8 */
  const void* kept1; /* read: i32 [1], at a multiple of 4 */
  const void* tokens1; /* read: u64 [rows - 6], at a multiple of 8 */
  void* report; /* written: i32 [2][14], at a multiple of 4 */
  void* following; /* written: i32 [8], at a multiple of 4 */
  void* noise; /* written: i32 [5], at a multiple of 4 */
} draft_spark_confirm_wide_t;
DOORS_CHECK(sizeof(draft_spark_confirm_wide_t) == 80, "layout");
DOORS_CHECK(offsetof(draft_spark_confirm_wide_t, noise) == 72, "layout");
int32_t draft_spark_confirm_wide(const draft_spark_confirm_wide_t* d, void* queue);

/* Collapse four residual streams, unless spark_settle has, and lay out what the draw needs */
typedef struct draft_spark_flat_t {
  int32_t rows; /* 1..=6 */
  const void* wide; /* read: f32 [rows][4][5120], at a multiple of 4; may be missing */
  const void* pre; /* read: f32 [rows][4], at a multiple of 4; may be missing */
  const void* meta; /* read: i32 [8], at a multiple of 4 */
  const void* dice; /* read: i32 [4], at a multiple of 4. the chat's key as two halves, the bits of the temperature (zero greedy) and of a row's part of a full round (below zero: keep all guesses) */
  const void* anchor; /* read: i32 [5], at a multiple of 4; may be missing */
  void* hidden; /* written: f32 [rows][5120], at a multiple of 4; may be missing. with wide and pre or without both */
  void* positions; /* written: u64 [rows], at a multiple of 8 */
  void* trust; /* written: f32 [10], at a multiple of 4. initialize both halves before the proposal head */
  void* control; /* written: i32 [16], at a multiple of 4. anchor64,key64,temp,cost,floor[5],arrived,flag[2],padding */
} draft_spark_flat_t;
DOORS_CHECK(sizeof(draft_spark_flat_t) == 80, "layout");
DOORS_CHECK(offsetof(draft_spark_flat_t, control) == 72, "layout");
int32_t draft_spark_flat(const draft_spark_flat_t* d, void* queue);

/* Finish the desk receipt with the proposals that are worth a row and confidence. Behind them -1, or -2 where the confidence is no number */
typedef struct draft_spark_note_t {
  const void* tokens; /* read: u64 [5], at a multiple of 8 */
  const void* trust; /* read: f32 [10], at a multiple of 4 */
  void* report; /* read and written: i32 [14], at a multiple of 4 */
  void* confidence; /* written: f32 [5], at a multiple of 4 */
} draft_spark_note_t;
DOORS_CHECK(sizeof(draft_spark_note_t) == 32, "layout");
DOORS_CHECK(offsetof(draft_spark_note_t, confidence) == 24, "layout");
int32_t draft_spark_note(const draft_spark_note_t* d, void* queue);

/* Input-major half vocabulary, full or a rank quarter, one through six rows */
typedef struct draft_spark_logits_t {
  int32_t rows; /* 1..=6 */
  int32_t columns; /* 32320..=129280 */
  const void* input; /* read: half [rows][5120], at a multiple of 16 */
  const void* matrix; /* read: half [5120][columns], at a multiple of 16 */
  void* output; /* written: half [rows][columns], at a multiple of 16 */
} draft_spark_logits_t;
DOORS_CHECK(sizeof(draft_spark_logits_t) == 32, "layout");
DOORS_CHECK(offsetof(draft_spark_logits_t, output) == 24, "layout");
int32_t draft_spark_logits(const draft_spark_logits_t* d, void* queue);

/* A quarter of the head made ready for spark_scan and spark_sift: the panel, how far it can miss, and the full numbers word by word */
typedef struct draft_spark_panel_t {
  void* matrix; /* read and written: half [5120][32320], at a multiple of 16. before: input by input. After: word by word, [32320][5120], each as few.cuh's `chained` says */
  void* room; /* read and written: half [32320][5120], at a multiple of 16. zero after */
  void* panel; /* written: u8 [1010][80][1344], at a multiple of 16 */
  void* miss; /* written: f32 [32320], at a multiple of 16. times the length of a row: the most by which spark_scan's score differs from the full head's */
} draft_spark_panel_t;
DOORS_CHECK(sizeof(draft_spark_panel_t) == 32, "layout");
DOORS_CHECK(offsetof(draft_spark_panel_t, miss) == 24, "layout");
int32_t draft_spark_panel(const draft_spark_panel_t* d, void* queue);

/* The scores of a quarter's words in five bits */
typedef struct draft_spark_scan_t {
  int32_t rows; /* 1..=8 */
  int32_t barred; /* -1..=32319. a word that neither the target nor its drafter may say: less than every score. -1: none */
  const void* input; /* read: half [640][8][8], at a multiple of 16. woven, from spark_head */
  const void* panel; /* read: u8 [1010][80][1344], at a multiple of 16 */
  void* output; /* written: half [rows][32320], at a multiple of 16 */
} draft_spark_scan_t;
DOORS_CHECK(sizeof(draft_spark_scan_t) == 32, "layout");
DOORS_CHECK(offsetof(draft_spark_scan_t, output) == 24, "layout");
int32_t draft_spark_scan(const draft_spark_scan_t* d, void* queue);

/* The words of a round's rows over four cards, from few-bit scores and the full scores of those words that can still win */
typedef struct draft_spark_sift_t {
  void* status; /* read and written: u32 [1], at a multiple of 4. first fault in this rank's exchange header */
  int32_t rank; /* 0..=3 */
  int32_t rows; /* 1..=6 */
  void* mail0; /* read and written: u8 [2320], at a multiple of 16 */
  void* mail1; /* read and written: u8 [2320], at a multiple of 16 */
  void* mail2; /* read and written: u8 [2320], at a multiple of 16 */
  void* mail3; /* read and written: u8 [2320], at a multiple of 16 */
  const void* input; /* read: half [640][8][8], at a multiple of 16 */
  const void* rough; /* read: half [rows][32320], at a multiple of 16 */
  const void* words; /* read: half [32320][5120], at a multiple of 16. as spark_panel leaves them */
  const void* miss; /* read: f32 [32320], at a multiple of 16 */
  const void* temperature; /* read: f32 [1], at a multiple of 4. zero greedy, positive sampled */
  const void* key; /* read: u64 [1], at a multiple of 8 */
  const void* positions; /* read: u64 [rows], at a multiple of 8 */
  const void* drafts; /* read: i32 [rows], at a multiple of 4 */
  void* counts; /* read and written: u32 [5], at a multiple of 4. zero before */
  void* room; /* work space: u8 [838800], at a multiple of 16 */
  void* tokens; /* written: u64 [rows], at a multiple of 8. all bits set after kept */
  void* kept; /* written: i32 [1], at a multiple of 4 */
} draft_spark_sift_t;
DOORS_CHECK(sizeof(draft_spark_sift_t) == 144, "layout");
DOORS_CHECK(offsetof(draft_spark_sift_t, kept) == 136, "layout");
int32_t draft_spark_sift(const draft_spark_sift_t* d, void* queue);

/* Collapse residual streams if given, prepare draw control/positions, and run final RMS + optional confidence */
typedef struct draft_spark_flat_head_t {
  int32_t rows; /* 1..=6 */
  const void* wide; /* read: f32 [rows][4][5120], at a multiple of 4; may be missing */
  const void* pre; /* read: f32 [rows][4], at a multiple of 4; may be missing */
  const void* input; /* read: f32 [rows][5120], at a multiple of 4; may be missing */
  const void* meta; /* read: i32 [8], at a multiple of 4 */
  const void* dice; /* read: i32 [4], at a multiple of 4 */
  const void* anchor; /* read: i32 [5], at a multiple of 4; may be missing */
  const void* norm; /* read: f32 [5120], at a multiple of 4 */
  const void* projection; /* read: f32 [5120], at a multiple of 4; may be missing */
  void* output; /* written: half [rows][5120], at a multiple of 16; may be missing */
  void* woven; /* written: half [640][8][8], at a multiple of 16; may be missing */
  void* positions; /* written: u64 [rows], at a multiple of 8 */
  void* trust; /* written: f32 [10], at a multiple of 4 */
  void* control; /* written: i32 [16], at a multiple of 4 */
} draft_spark_flat_head_t;
DOORS_CHECK(sizeof(draft_spark_flat_head_t) == 112, "layout");
DOORS_CHECK(offsetof(draft_spark_flat_head_t, control) == 104, "layout");
int32_t draft_spark_flat_head(const draft_spark_flat_head_t* d, void* queue);

/* Multi-chat spark_flat (2..=4 chats) fused with shared 8-row spark_head into woven */
typedef struct draft_spark_flat_head_multi_t {
  int32_t rows; /* 2..=8 */
  int32_t chats; /* 2..=4 */
  int32_t rows0; /* 1..=6 */
  int32_t rows1; /* 1..=6 */
  int32_t rows2; /* 0..=6 */
  int32_t rows3; /* 0..=6 */
  const void* wide; /* read: f32 [rows][4][5120], at a multiple of 16 */
  const void* pre; /* read: f32 [rows][4], at a multiple of 16 */
  const void* norm; /* read: f32 [5120], at a multiple of 16 */
  const void* meta0; /* read: i32 [8], at a multiple of 4 */
  const void* meta1; /* read: i32 [8], at a multiple of 4 */
  const void* meta2; /* read: i32 [8], at a multiple of 4; may be missing */
  const void* meta3; /* read: i32 [8], at a multiple of 4; may be missing */
  const void* dice0; /* read: i32 [4], at a multiple of 4 */
  const void* dice1; /* read: i32 [4], at a multiple of 4 */
  const void* dice2; /* read: i32 [4], at a multiple of 4; may be missing */
  const void* dice3; /* read: i32 [4], at a multiple of 4; may be missing */
  void* woven; /* written: half [640][8][8], at a multiple of 16 */
  void* positions0; /* written: u64 [rows0], at a multiple of 8 */
  void* positions1; /* written: u64 [rows1], at a multiple of 8 */
  void* positions2; /* written: u64 [rows2], at a multiple of 8; may be missing */
  void* positions3; /* written: u64 [rows3], at a multiple of 8; may be missing */
  void* trust0; /* written: f32 [10], at a multiple of 16 */
  void* trust1; /* written: f32 [10], at a multiple of 16 */
  void* trust2; /* written: f32 [10], at a multiple of 16; may be missing */
  void* trust3; /* written: f32 [10], at a multiple of 16; may be missing */
  void* control0; /* written: i32 [16], at a multiple of 16 */
  void* control1; /* written: i32 [16], at a multiple of 16 */
  void* control2; /* written: i32 [16], at a multiple of 16; may be missing */
  void* control3; /* written: i32 [16], at a multiple of 16; may be missing */
} draft_spark_flat_head_multi_t;
DOORS_CHECK(sizeof(draft_spark_flat_head_multi_t) == 216, "layout");
DOORS_CHECK(offsetof(draft_spark_flat_head_multi_t, control3) == 208, "layout");
int32_t draft_spark_flat_head_multi(const draft_spark_flat_head_multi_t* d, void* queue);

/* Five-bit vocabulary scan for 1 to 24 woven rows (multi-chat draft rows in one panel pass) */
typedef struct draft_spark_scan_many_t {
  int32_t rows; /* 1..=24 */
  int32_t barred; /* -1..=32319 */
  const void* input; /* read: half [up(rows, 8) / 8][640][8][8], at a multiple of 16 */
  const void* panel; /* read: u8 [1010][80][1344], at a multiple of 16 */
  void* output; /* written: half [rows][32320], at a multiple of 16 */
} draft_spark_scan_many_t;
DOORS_CHECK(sizeof(draft_spark_scan_many_t) == 32, "layout");
DOORS_CHECK(offsetof(draft_spark_scan_many_t, output) == 24, "layout");
int32_t draft_spark_scan_many(const draft_spark_scan_many_t* d, void* queue);

/* Multi-chat draft chain flat+head for 2..=4 chats (5*chats rows) into banded woven */
typedef struct draft_spark_chain_head_multi_t {
  int32_t chats; /* 2..=4 */
  const void* input; /* read: f32 [chats * 5][5120], at a multiple of 16 */
  const void* norm; /* read: f32 [5120], at a multiple of 16 */
  const void* projection; /* read: f32 [5120], at a multiple of 16 */
  const void* meta0; /* read: i32 [8], at a multiple of 4 */
  const void* meta1; /* read: i32 [8], at a multiple of 4 */
  const void* meta2; /* read: i32 [8], at a multiple of 4; may be missing */
  const void* meta3; /* read: i32 [8], at a multiple of 4; may be missing */
  const void* dice0; /* read: i32 [4], at a multiple of 4 */
  const void* dice1; /* read: i32 [4], at a multiple of 4 */
  const void* dice2; /* read: i32 [4], at a multiple of 4; may be missing */
  const void* dice3; /* read: i32 [4], at a multiple of 4; may be missing */
  const void* anchor0; /* read: i32 [5], at a multiple of 4 */
  const void* anchor1; /* read: i32 [5], at a multiple of 4 */
  const void* anchor2; /* read: i32 [5], at a multiple of 4; may be missing */
  const void* anchor3; /* read: i32 [5], at a multiple of 4; may be missing */
  void* woven; /* written: half [up((chats * 5), 8) / 8][640][8][8], at a multiple of 16 */
  void* positions0; /* written: u64 [5], at a multiple of 8 */
  void* positions1; /* written: u64 [5], at a multiple of 8 */
  void* positions2; /* written: u64 [5], at a multiple of 8; may be missing */
  void* positions3; /* written: u64 [5], at a multiple of 8; may be missing */
  void* trust0; /* written: f32 [10], at a multiple of 16 */
  void* trust1; /* written: f32 [10], at a multiple of 16 */
  void* trust2; /* written: f32 [10], at a multiple of 16; may be missing */
  void* trust3; /* written: f32 [10], at a multiple of 16; may be missing */
  void* control0; /* written: i32 [16], at a multiple of 16 */
  void* control1; /* written: i32 [16], at a multiple of 16 */
  void* control2; /* written: i32 [16], at a multiple of 16; may be missing */
  void* control3; /* written: i32 [16], at a multiple of 16; may be missing */
} draft_spark_chain_head_multi_t;
DOORS_CHECK(sizeof(draft_spark_chain_head_multi_t) == 232, "layout");
DOORS_CHECK(offsetof(draft_spark_chain_head_multi_t, control3) == 224, "layout");
int32_t draft_spark_chain_head_multi(const draft_spark_chain_head_multi_t* d, void* queue);

/* spark_sift fused with spark_confirm and optional spark_context stamp */
typedef struct draft_spark_sift_confirm_t {
  void* status; /* read and written: u32 [1], at a multiple of 4 */
  int32_t rank; /* 0..=3 */
  int32_t rows; /* 1..=6 */
  void* mail0; /* read and written: u8 [2320], at a multiple of 16 */
  void* mail1; /* read and written: u8 [2320], at a multiple of 16 */
  void* mail2; /* read and written: u8 [2320], at a multiple of 16 */
  void* mail3; /* read and written: u8 [2320], at a multiple of 16 */
  const void* input; /* read: half [640][8][8], at a multiple of 16 */
  const void* rough; /* read: half [rows][32320], at a multiple of 16 */
  const void* words; /* read: half [32320][5120], at a multiple of 16 */
  const void* miss; /* read: f32 [32320], at a multiple of 16 */
  const void* temperature; /* read: f32 [1], at a multiple of 4 */
  const void* key; /* read: u64 [1], at a multiple of 8 */
  const void* positions; /* read: u64 [rows], at a multiple of 8 */
  const void* drafts; /* read: i32 [rows], at a multiple of 4 */
  void* counts; /* read and written: u32 [5], at a multiple of 4 */
  void* room; /* work space: u8 [838800], at a multiple of 16 */
  void* tokens; /* written: u64 [rows], at a multiple of 8 */
  void* kept; /* written: i32 [1], at a multiple of 4 */
  const void* meta; /* read: i32 [8], at a multiple of 4 */
  void* report; /* written: i32 [14], at a multiple of 4 */
  void* following; /* written: i32 [8], at a multiple of 4 */
  void* noise; /* written: i32 [5], at a multiple of 4 */
  void* ctx_kept; /* written: i32 [1], at a multiple of 4; may be missing */
  void* ctx_positions; /* written: u64 [rows], at a multiple of 8; may be missing */
  void* ctx_angles; /* written: f32 [rows][64], at a multiple of 4; may be missing */
  void* ctx_arrived; /* written: i32 [22][3], at a multiple of 4; may be missing */
} draft_spark_sift_confirm_t;
DOORS_CHECK(sizeof(draft_spark_sift_confirm_t) == 208, "layout");
DOORS_CHECK(offsetof(draft_spark_sift_confirm_t, ctx_arrived) == 200, "layout");
int32_t draft_spark_sift_confirm(const draft_spark_sift_confirm_t* d, void* queue);

/* Multi-chat spark_sift + spark_confirm + context stamp for 2..=4 chats (total rows <= 8) in one cooperative TP4 launch */
typedef struct draft_spark_sift_confirm_many_t {
  void* status; /* read and written: u32 [1], at a multiple of 4 */
  int32_t rank; /* 0..=3 */
  int32_t chats; /* 2..=4 */
  int32_t rows; /* 2..=8 */
  int32_t rows0; /* 1..=6 */
  int32_t rows1; /* 1..=6 */
  int32_t rows2; /* 0..=6 */
  int32_t rows3; /* 0..=6 */
  void* mail0; /* read and written: u8 [2320], at a multiple of 16 */
  void* mail1; /* read and written: u8 [2320], at a multiple of 16 */
  void* mail2; /* read and written: u8 [2320], at a multiple of 16 */
  void* mail3; /* read and written: u8 [2320], at a multiple of 16 */
  const void* input; /* read: half [640][8][8], at a multiple of 16 */
  const void* rough; /* read: half [rows][32320], at a multiple of 16 */
  const void* words; /* read: half [32320][5120], at a multiple of 16 */
  const void* miss; /* read: f32 [32320], at a multiple of 16 */
  void* control0; /* read and written: i32 [16], at a multiple of 16 */
  const void* control1; /* read: i32 [16], at a multiple of 16 */
  const void* control2; /* read: i32 [16], at a multiple of 16; may be missing */
  const void* control3; /* read: i32 [16], at a multiple of 16; may be missing */
  const void* positions0; /* read: u64 [rows0], at a multiple of 8 */
  const void* positions1; /* read: u64 [rows1], at a multiple of 8 */
  const void* positions2; /* read: u64 [rows2], at a multiple of 8; may be missing */
  const void* positions3; /* read: u64 [rows3], at a multiple of 8; may be missing */
  const void* drafts; /* read: i32 [rows], at a multiple of 4 */
  void* room; /* work space: u8 [1118400], at a multiple of 16 */
  void* tokens0; /* written: u64 [rows0], at a multiple of 8 */
  void* tokens1; /* written: u64 [rows1], at a multiple of 8 */
  void* tokens2; /* written: u64 [rows2], at a multiple of 8; may be missing */
  void* tokens3; /* written: u64 [rows3], at a multiple of 8; may be missing */
  void* kept0; /* written: i32 [1], at a multiple of 4 */
  void* kept1; /* written: i32 [1], at a multiple of 4 */
  void* kept2; /* written: i32 [1], at a multiple of 4; may be missing */
  void* kept3; /* written: i32 [1], at a multiple of 4; may be missing */
  const void* meta0; /* read: i32 [8], at a multiple of 4 */
  const void* meta1; /* read: i32 [8], at a multiple of 4 */
  const void* meta2; /* read: i32 [8], at a multiple of 4; may be missing */
  const void* meta3; /* read: i32 [8], at a multiple of 4; may be missing */
  void* report0; /* written: i32 [14], at a multiple of 4 */
  void* report1; /* written: i32 [14], at a multiple of 4 */
  void* report2; /* written: i32 [14], at a multiple of 4; may be missing */
  void* report3; /* written: i32 [14], at a multiple of 4; may be missing */
  void* following0; /* written: i32 [8], at a multiple of 4 */
  void* following1; /* written: i32 [8], at a multiple of 4 */
  void* following2; /* written: i32 [8], at a multiple of 4; may be missing */
  void* following3; /* written: i32 [8], at a multiple of 4; may be missing */
  void* noise0; /* written: i32 [5], at a multiple of 4 */
  void* noise1; /* written: i32 [5], at a multiple of 4 */
  void* noise2; /* written: i32 [5], at a multiple of 4; may be missing */
  void* noise3; /* written: i32 [5], at a multiple of 4; may be missing */
  void* ctx_kept0; /* written: i32 [1], at a multiple of 4 */
  void* ctx_kept1; /* written: i32 [1], at a multiple of 4 */
  void* ctx_kept2; /* written: i32 [1], at a multiple of 4; may be missing */
  void* ctx_kept3; /* written: i32 [1], at a multiple of 4; may be missing */
  void* ctx_positions0; /* written: u64 [rows0], at a multiple of 8 */
  void* ctx_positions1; /* written: u64 [rows1], at a multiple of 8 */
  void* ctx_positions2; /* written: u64 [rows2], at a multiple of 8; may be missing */
  void* ctx_positions3; /* written: u64 [rows3], at a multiple of 8; may be missing */
  void* ctx_angles0; /* written: f32 [rows0][64], at a multiple of 4 */
  void* ctx_angles1; /* written: f32 [rows1][64], at a multiple of 4 */
  void* ctx_angles2; /* written: f32 [rows2][64], at a multiple of 4; may be missing */
  void* ctx_angles3; /* written: f32 [rows3][64], at a multiple of 4; may be missing */
  void* ctx_arrived; /* written: i32 [3], at a multiple of 4 */
} draft_spark_sift_confirm_many_t;
DOORS_CHECK(sizeof(draft_spark_sift_confirm_many_t) == 480, "layout");
DOORS_CHECK(offsetof(draft_spark_sift_confirm_many_t, ctx_arrived) == 472, "layout");
int32_t draft_spark_sift_confirm_many(const draft_spark_sift_confirm_many_t* d, void* queue);

/* Nano draft K,V and two groups of 64 signed index codes */
typedef struct draft_nano_keys_t {
  int32_t rows; /* 1..=4096 */
  int32_t slots; /* 16..=1048576 */
  const void* places; /* read: i32 [rows], at a multiple of 4. physical destination, -1 read only, -2 warmup */
  const void* input; /* read: half [rows][3072], at a multiple of 16 */
  const void* kv; /* read: half [rows][512], at a multiple of 16. K256 V256 */
  const void* raw; /* read: half [rows][132], at a multiple of 16. index K128 and four signed projections */
  const void* qw; /* read: half [3072], at a multiple of 16 */
  const void* qb; /* read: half [3072], at a multiple of 16 */
  const void* kw; /* read: half [128], at a multiple of 16 */
  const void* kb; /* read: half [128], at a multiple of 16 */
  void* normalized; /* written: half [rows][3072], at a multiple of 16 */
  void* cache; /* read and written: u32 [slots][290], at a multiple of 4. FP16 K,V, INT8 index and two FP32 scales */
} draft_nano_keys_t;
DOORS_CHECK(sizeof(draft_nano_keys_t) == 88, "layout");
DOORS_CHECK(offsetof(draft_nano_keys_t, cache) == 80, "layout");
int32_t draft_nano_keys(const draft_nano_keys_t* d, void* queue);

/* Nano proposal attention on private INT8-indexed pages */
typedef struct draft_nano_search_t {
  int32_t rows; /* 1..=24 */
  int32_t heads; /* 4..=8 */
  int32_t pages; /* 1..=65536 */
  int32_t slots; /* 16..=1048576 */
  int32_t chats; /* 1..=24 */
  const void* where_at; /* read: i32 [rows][2], at a multiple of 4. slot, absolute position p. slot -1 zero output */
  const void* table; /* read: i32 [chats][pages], at a multiple of 4. physical page for each logical page */
  const void* q; /* read: half [rows][heads][256], at a multiple of 16 */
  const void* iq; /* read: half [rows][4][128], at a multiple of 16 */
  const void* raw; /* read: half [rows][132], at a multiple of 16 */
  const void* cache; /* read: u32 [slots][290], at a multiple of 4 */
  void* picked; /* work space: i32 [rows][2048], at a multiple of 4 */
  void* scores; /* work space: f32 [rows][2048], at a multiple of 4 */
  void* output; /* written: half [rows][heads][256], at a multiple of 16 */
} draft_nano_search_t;
DOORS_CHECK(sizeof(draft_nano_search_t) == 96, "layout");
DOORS_CHECK(offsetof(draft_nano_search_t, output) == 88, "layout");
int32_t draft_nano_search(const draft_nano_search_t* d, void* queue);

/* Qwen4's draft masks by four-bit codes, then 640 full scores per mask and shard */
typedef struct draft_qwen_screen_t {
  int32_t rank; /* 0..=3 */
  int32_t rows; /* 1..=64 */
  const void* input; /* read: half [rows][2048], at a multiple of 16 */
  const void* matrix; /* read: half [62080][2048], at a multiple of 16 */
  const void* codes; /* read: u8 [80][97][16][512], at a multiple of 16 */
  const void* scales; /* read: f32 [62080], at a multiple of 16 */
  void* selected; /* written: i32 [rows][160][4], at a multiple of 16 */
  void* output; /* written: half [rows][62080], at a multiple of 16 */
} draft_qwen_screen_t;
DOORS_CHECK(sizeof(draft_qwen_screen_t) == 56, "layout");
DOORS_CHECK(offsetof(draft_qwen_screen_t, output) == 48, "layout");
int32_t draft_qwen_screen(const draft_qwen_screen_t* d, void* queue);

/* Qwen4 second filter, BF16 residual and normalization across whole chat blocks */
typedef struct draft_qwen_join_t {
  int32_t rows; /* 2..=32 */
  int32_t block; /* 2..=8 */
  const void* input; /* read: half [rows][2048], at a multiple of 16 */
  const void* delta; /* read: half [rows][2][2][128], at a multiple of 16 */
  const void* base; /* read: half [2][2][2048], at a multiple of 16 */
  const void* restore; /* read: f32 [rows], at a multiple of 4; may be missing */
  const void* weight; /* read: half [2048], at a multiple of 16 */
  void* past; /* read and written: f32 [rows][2048], at a multiple of 16 */
  void* output; /* written: half [rows][2048], at a multiple of 16 */
} draft_qwen_join_t;
DOORS_CHECK(sizeof(draft_qwen_join_t) == 64, "layout");
DOORS_CHECK(offsetof(draft_qwen_join_t, output) == 56, "layout");
int32_t draft_qwen_join(const draft_qwen_join_t* d, void* queue);

/* Qwen4 drafts a chain for each writer from up to sixteen masks on four cards */
typedef struct draft_qwen_pick_t {
  int32_t rank; /* 0..=3 */
  int32_t chats; /* 1..=16 */
  int32_t steps; /* 1..=7 */
  int32_t slots; /* 1..=64 */
  int32_t which[16]; /* 0..=63 */
  int32_t guessed[16]; /* 0..=1 */
  int32_t stride; /* 4..=1073741824 */
  int32_t anchor; /* 0..=1073741820 */
  int32_t extra; /* 0..=1073741820 */
  int32_t pitch; /* 32..=1073741824 */
  int32_t dice; /* 0..=1073741792 */
  int32_t answered; /* 144..=1048576 */
  float sharp;
  float luck;
  float tail;
  float miss;
  float warm;
  float deeper;
  void* state; /* read and written: u8 [256], at a multiple of 16 */
  void* post0; /* read and written: u8 [1087488], at a multiple of 16 */
  void* post1; /* read and written: u8 [1087488], at a multiple of 16 */
  void* post2; /* read and written: u8 [1087488], at a multiple of 16 */
  void* post3; /* read and written: u8 [1087488], at a multiple of 16 */
  void* work; /* read and written: u8 [4352], at a multiple of 16 */
  const void* input; /* read: half [chats][steps + 1][2048], at a multiple of 16 */
  const void* matrix; /* read: half [62080][2048], at a multiple of 16 */
  const void* signs; /* read: u8 [62080][128], at a multiple of 16 */
  const void* means; /* read: f32 [62080], at a multiple of 16 */
  const void* codes; /* read: u8 [62080][1024], at a multiple of 16 */
  const void* scales; /* read: f32 [62080], at a multiple of 16 */
  const void* projection; /* read: half [64][2048], at a multiple of 16 */
  const void* before; /* read: half [62080][256], at a multiple of 16 */
  const void* after; /* read: half [62080][256], at a multiple of 16 */
  const void* sheets; /* read: u8 [slots][stride], at a multiple of 4 */
  const void* letters; /* read: u8 [slots][pitch], at a multiple of 4 */
  void* answers; /* read and written: u8 [slots][answered], at a multiple of 4 */
} draft_qwen_pick_t;
DOORS_CHECK(sizeof(draft_qwen_pick_t) == 336, "layout");
DOORS_CHECK(offsetof(draft_qwen_pick_t, answers) == 328, "layout");
int32_t draft_qwen_pick(const draft_qwen_pick_t* d, void* queue);

/* Qwen4 drafts a chain for each writer from up to sixteen masks on one card */
typedef struct draft_qwen_pick_one_t {
  int32_t chats; /* 1..=16 */
  int32_t steps; /* 1..=7 */
  int32_t slots; /* 1..=64 */
  int32_t which[16]; /* 0..=63 */
  int32_t guessed[16]; /* 0..=1 */
  int32_t stride; /* 4..=1073741824 */
  int32_t anchor; /* 0..=1073741820 */
  int32_t extra; /* 0..=1073741820 */
  int32_t pitch; /* 32..=1073741824 */
  int32_t dice; /* 0..=1073741792 */
  int32_t answered; /* 144..=1048576 */
  float sharp;
  float luck;
  float tail;
  float miss;
  float warm;
  float deeper;
  void* state; /* read and written: u8 [256], at a multiple of 16 */
  void* post; /* read and written: u8 [1087488], at a multiple of 16 */
  void* work; /* read and written: u8 [4352], at a multiple of 16 */
  const void* input; /* read: half [chats][steps + 1][2048], at a multiple of 16 */
  const void* matrix; /* read: half [248320][2048], at a multiple of 16 */
  const void* signs; /* read: u8 [248320][128], at a multiple of 16 */
  const void* means; /* read: f32 [248320], at a multiple of 16 */
  const void* codes; /* read: u8 [248320][1024], at a multiple of 16 */
  const void* scales; /* read: f32 [248320], at a multiple of 16 */
  const void* projection; /* read: half [256][2048], at a multiple of 16 */
  const void* before; /* read: half [248320][256], at a multiple of 16 */
  const void* after; /* read: half [248320][256], at a multiple of 16 */
  const void* sheets; /* read: u8 [slots][stride], at a multiple of 4 */
  const void* letters; /* read: u8 [slots][pitch], at a multiple of 4 */
  void* answers; /* read and written: u8 [slots][answered], at a multiple of 4 */
} draft_qwen_pick_one_t;
DOORS_CHECK(sizeof(draft_qwen_pick_one_t) == 312, "layout");
DOORS_CHECK(offsetof(draft_qwen_pick_one_t, answers) == 304, "layout");
int32_t draft_qwen_pick_one(const draft_qwen_pick_one_t* d, void* queue);

/* DFlash anchors and masks from the same FP16 word table as the target */
typedef struct draft_begin_half_t {
  int32_t chats; /* 1..=16 */
  int32_t block; /* 2..=16 */
  const void* anchor; /* read: i32 [chats], at a multiple of 4 */
  const void* table; /* read: half [202240][6656], at a multiple of 16 */
  const void* weight; /* read: half [6656], at a multiple of 16 */
  void* past; /* written: f32 [chats * block][6656], at a multiple of 4 */
  void* hidden; /* written: half [chats * block][6656], at a multiple of 16 */
} draft_begin_half_t;
DOORS_CHECK(sizeof(draft_begin_half_t) == 48, "layout");
DOORS_CHECK(offsetof(draft_begin_half_t, hidden) == 40, "layout");
int32_t draft_begin_half(const draft_begin_half_t* d, void* queue);

#undef DOORS_CHECK
#ifdef __cplusplus
}
#endif
