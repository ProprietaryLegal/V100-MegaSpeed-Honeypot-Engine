/* made by doors-make from kernels/links/doors.def. Do not change it here. */
#pragma once
#include <stddef.h>
#include <stdint.h>

/* The library gives this number back from links_doors(): the engine refuses one that was built for other doors. */
#define LINKS_DOORS 0x07c6982dcda8f169ull

#ifdef __cplusplus
extern "C" {
#define DOORS_CHECK static_assert
#else
#define DOORS_CHECK _Static_assert
#endif

uint64_t links_doors(void);
/* What must be ready once a card, before anything waits. 0 is good. */
int32_t links_open(void* queue);
/* Why the last call of this thread was not good. */
const char* links_why(void);

/* The local slice of the full round, with the same reduction order */
typedef struct links_attend_t {
  int32_t rows; /* 1..=64 */
  int32_t chats; /* 1..=64 */
  int32_t tables; /* 1..=256 */
  int32_t heads; /* 8..=16 */
  int32_t slots; /* 16..=67108848 */
  int32_t pages; /* 1..=8388608 */
  int32_t reach; /* 0..=134217728 */
  float eps;
  float scale;
  const void* starts; /* read: i32 [chats + 1], at a multiple of 4; may be missing */
  const void* length; /* read: i32 [chats], at a multiple of 4 */
  const void* whose; /* read: i32 [chats], at a multiple of 4; may be missing */
  const void* positions; /* read: i32 [rows], at a multiple of 4; may be missing */
  const void* places; /* read: i32 [rows], at a multiple of 4 */
  const void* table; /* read: i32 [tables][pages], at a multiple of 4 */
  const void* family; /* read: i32 [rows], at a multiple of 4 */
  const void* angles; /* read: f32 [reach][128], at a multiple of 16; may be missing */
  const void* gate; /* read: half [rows][heads][128], at a multiple of 16 */
  const void* k; /* read: half [rows][128], at a multiple of 16 */
  const void* v; /* read: half [rows][128], at a multiple of 16 */
  void* q; /* read and written: half [rows][heads][128], at a multiple of 16 */
  void* keys; /* read and written: half [slots][128], at a multiple of 16 */
  void* values; /* read and written: half [slots][128], at a multiple of 16 */
  void* sums; /* work space: f32 [rows][heads][40][67], at a multiple of 16 */
  void* output; /* written: half [rows][heads][128], at a multiple of 16 */
  int32_t soon_width; /* 0..=32768 */
  const void* soon_codes; /* read: u4 [6656][soon_width], at a multiple of 16; may be missing */
  const void* soon_scales; /* read: u8 [6656][soon_width / 16], at a multiple of 16; may be missing */
} links_attend_t;
DOORS_CHECK(sizeof(links_attend_t) == 192, "layout");
DOORS_CHECK(offsetof(links_attend_t, soon_scales) == 184, "layout");
int32_t links_attend(const links_attend_t* d, void* queue);

/* Sum in rank order in float, round to half once */
typedef struct links_sum_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 2..=4 */
  int32_t stride; /* 16..=1073741824 */
  void* box0; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box1; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box2; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing */
  void* box3; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing */
  int32_t rows; /* 1..=4096 */
  int32_t width; /* 8..=32768. multiple of 8 */
  void* hidden; /* read and written: half [rows][width], at a multiple of 16 */
} links_sum_t;
DOORS_CHECK(sizeof(links_sum_t) == 64, "layout");
DOORS_CHECK(offsetof(links_sum_t, hidden) == 56, "layout");
int32_t links_sum(const links_sum_t* d, void* queue);

/* Sum only the rows of this rank in rank order, rounding to half once */
typedef struct links_sum_rows_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 2..=4 */
  int32_t stride; /* 16..=1073741824 */
  void* box0; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box1; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box2; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing */
  void* box3; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing */
  int32_t rows; /* 2..=4096. multiple of cards */
  int32_t width; /* 8..=32768. multiple of 8 */
  void* hidden; /* read and written: half [rows][width], at a multiple of 16 */
} links_sum_rows_t;
DOORS_CHECK(sizeof(links_sum_rows_t) == 64, "layout");
DOORS_CHECK(offsetof(links_sum_rows_t, hidden) == 56, "layout");
int32_t links_sum_rows(const links_sum_rows_t* d, void* queue);

/* Publish the posted quarters and add this rank's rows in rank order */
typedef struct links_sum_posted_t {
  int32_t rows; /* 8..=4092. true count, last quarter can be short or empty */
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 4..=4 */
  int32_t stride; /* 16..=1073741824 */
  void* box0; /* read and written: u8 [256 + (6 * stride)], at a multiple of 16 */
  void* box1; /* read and written: u8 [256 + (6 * stride)], at a multiple of 16 */
  void* box2; /* read and written: u8 [256 + (6 * stride)], at a multiple of 16 */
  void* box3; /* read and written: u8 [256 + (6 * stride)], at a multiple of 16 */
  void* hidden; /* read and written: half [up(rows, 4) / 4][5120], at a multiple of 16 */
} links_sum_posted_t;
DOORS_CHECK(sizeof(links_sum_posted_t) == 56, "layout");
DOORS_CHECK(offsetof(links_sum_posted_t, hidden) == 48, "layout");
int32_t links_sum_posted(const links_sum_posted_t* d, void* queue);

/* O or down over all cards; post norm, add to past, next norm */
typedef struct links_sandwich_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 2..=4 */
  int32_t most; /* 1..=4096. rows a mail has room for */
  void* state; /* read and written: u8 [256], at a multiple of 16. the head of this card's box, for a fault */
  void* mail0; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16 */
  void* mail1; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16 */
  void* mail2; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing */
  void* mail3; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing */
  int32_t rows; /* 1..=512. not more than most */
  int32_t width; /* 512..=32768. of this card's share, a multiple of 128 */
  int32_t columns; /* 6656..=6656 */
  float factor;
  const void* codes; /* read: u4 [columns][width], at a multiple of 16 */
  const void* scales; /* read: u8 [columns][width / 16], at a multiple of 16 */
  const void* bases; /* read: u8 [columns], at a multiple of 16; may be missing. as in multiply's plain */
  const void* input; /* read: half [rows][width], at a multiple of 16 */
  float post_eps;
  float next_eps;
  int32_t next_gemma;
  void* hidden; /* written: half [rows][columns], at a multiple of 16 */
  void* past; /* read and written: half [rows][columns], at a multiple of 16 */
  const void* post; /* read: half [columns], at a multiple of 16 */
  const void* next; /* read: half [columns], at a multiple of 16 */
  int32_t what; /* 0..=2 */
  int32_t next_columns; /* 0..=79872. of the whole matrix behind */
  int32_t more_columns; /* 0..=39936. of Q and of the gate, or of what gate and up give */
  int32_t kv_columns; /* 0..=1024 */
  int32_t parts; /* 0..=8 */
  float next_scale[4];
  const void* next_codes; /* read: u4 [next_columns][columns], at a multiple of 16; may be missing */
  const void* next_scales; /* read: u8 [next_columns][columns / 16], at a multiple of 16; may be missing */
  const void* next_bases; /* read: u8 [next_columns], at a multiple of 16; may be missing */
  void* q; /* written: half [rows][more_columns], at a multiple of 16; may be missing */
  void* gate; /* written: half [rows][more_columns], at a multiple of 16; may be missing */
  void* k; /* written: half [rows][kv_columns], at a multiple of 16; may be missing */
  void* v; /* written: half [rows][kv_columns], at a multiple of 16; may be missing */
  int32_t soon_width; /* 0..=32768 */
  const void* soon_codes; /* read: u4 [6656][soon_width], at a multiple of 16; may be missing */
  const void* soon_scales; /* read: u8 [6656][soon_width / 16], at a multiple of 16; may be missing */
} links_sandwich_t;
DOORS_CHECK(sizeof(links_sandwich_t) == 272, "layout");
DOORS_CHECK(offsetof(links_sandwich_t, soon_scales) == 264, "layout");
int32_t links_sandwich(const links_sandwich_t* d, void* queue);

/* A matrix over all cards, by its width, and an RMS norm if there is a weight for it */
typedef struct links_finish_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 2..=4 */
  int32_t most; /* 1..=4096. rows a mail has room for */
  void* state; /* read and written: u8 [256], at a multiple of 16. the head of this card's box, for a fault */
  void* mail0; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16 */
  void* mail1; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16 */
  void* mail2; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing */
  void* mail3; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing */
  int32_t rows; /* 1..=512. not more than most */
  int32_t width; /* 512..=32768. of this card's share, a multiple of 128 */
  int32_t columns; /* 6656..=6656 */
  int32_t shares; /* 1..=4. so many shares of the width lie here: this card's alone, or those of all cards */
  float factor;
  const void* codes; /* read: u4 [columns][shares * width], at a multiple of 16 */
  const void* scales; /* read: u8 [columns][(shares * width) / 16], at a multiple of 16 */
  const void* input; /* read: half [rows][shares * width], at a multiple of 16 */
  void* output; /* written: half [rows][columns], at a multiple of 16 */
  float eps;
  const void* weight; /* read: half [columns], at a multiple of 16; may be missing */
} links_finish_t;
DOORS_CHECK(sizeof(links_finish_t) == 128, "layout");
DOORS_CHECK(offsetof(links_finish_t, weight) == 120, "layout");
int32_t links_finish(const links_finish_t* d, void* queue);

/* What the drafter keeps of up to 16 rows: the five taps' matrix over all cards, a norm, then K and V of its five layers into their slots */
typedef struct links_keep_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 2..=4 */
  int32_t most; /* 1..=4096. rows a mail has room for */
  void* state; /* read and written: u8 [256], at a multiple of 16. the head of this card's box, for a fault */
  void* mail0; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16 */
  void* mail1; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16 */
  void* mail2; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing */
  void* mail3; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing */
  int32_t rows; /* 1..=16 */
  int32_t width; /* 512..=32768. of this card's share of the taps' matrix, which lies whole on every card */
  int32_t columns; /* 6656..=6656 */
  float factor;
  const void* codes; /* read: u4 [columns][cards * width], at a multiple of 16 */
  const void* scales; /* read: u8 [columns][(cards * width) / 16], at a multiple of 16 */
  const void* input; /* read: half [rows][cards * width], at a multiple of 16 */
  float eps;
  const void* weight; /* read: half [columns], at a multiple of 16 */
  void* normed; /* written: half [rows][columns], at a multiple of 16 */
  int32_t parts; /* 1..=8 */
  float factors[10]; /* of K and V of the first layer, and so on */
  const void* codes0; /* read: u4 [2048 / cards][columns], at a multiple of 16 */
  const void* codes1; /* read: u4 [2048 / cards][columns], at a multiple of 16 */
  const void* codes2; /* read: u4 [2048 / cards][columns], at a multiple of 16 */
  const void* codes3; /* read: u4 [2048 / cards][columns], at a multiple of 16 */
  const void* codes4; /* read: u4 [2048 / cards][columns], at a multiple of 16 */
  const void* scales0; /* read: u8 [2048 / cards][columns / 16], at a multiple of 16 */
  const void* scales1; /* read: u8 [2048 / cards][columns / 16], at a multiple of 16 */
  const void* scales2; /* read: u8 [2048 / cards][columns / 16], at a multiple of 16 */
  const void* scales3; /* read: u8 [2048 / cards][columns / 16], at a multiple of 16 */
  const void* scales4; /* read: u8 [2048 / cards][columns / 16], at a multiple of 16 */
  void* kv; /* written: half [10][rows][1024 / cards], at a multiple of 16 */
  int32_t slots; /* 16..=134217728 */
  const void* path; /* read: i32 [rows], at a multiple of 4; may be missing */
  const void* places; /* read: i32 [rows], at a multiple of 4. -1 is read only */
  const void* angles; /* read: f32 [rows][128], at a multiple of 16 */
  const void* norm0; /* read: half [128], at a multiple of 16 */
  const void* norm1; /* read: half [128], at a multiple of 16 */
  const void* norm2; /* read: half [128], at a multiple of 16 */
  const void* norm3; /* read: half [128], at a multiple of 16 */
  const void* norm4; /* read: half [128], at a multiple of 16 */
  void* keys; /* read and written: half [5][slots][8 / cards][128], at a multiple of 16 */
  void* values; /* read and written: half [5][slots][8 / cards][128], at a multiple of 16 */
} links_keep_t;
DOORS_CHECK(sizeof(links_keep_t) == 344, "layout");
DOORS_CHECK(offsetof(links_keep_t, values) == 336, "layout");
int32_t links_keep(const links_keep_t* d, void* queue);

/* The filter's matrix over all cards, its first side, then the matrix that gets that */
typedef struct links_inlet_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 2..=4 */
  int32_t most; /* 1..=4096. rows a mail has room for */
  void* state; /* read and written: u8 [256], at a multiple of 16. the head of this card's box, for a fault */
  void* mail0; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16 */
  void* mail1; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16 */
  void* mail2; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing */
  void* mail3; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing */
  int32_t chats; /* 1..=16 */
  int32_t block; /* 2..=16. rows of a chat; all rows together not more than most */
  int32_t columns; /* 1664..=1664 */
  float scale;
  const void* input; /* read: half [chats * block][6656], at a multiple of 16 */
  const void* weight; /* read: half [columns][6656], at a multiple of 16 */
  const void* base; /* read: half [2][2][6656], at a multiple of 16 */
  void* delta; /* written: half [chats * block][columns], at a multiple of 16 */
  void* output; /* written: half [chats * block][6656], at a multiple of 16 */
  int32_t what; /* 0..=3 */
  int32_t next_columns; /* 0..=79872. of the whole matrix behind */
  int32_t more_columns; /* 0..=39936. of Q and of the gate, or of what gate and up give */
  int32_t kv_columns; /* 0..=1024 */
  int32_t parts; /* 0..=8 */
  float next_scale[4];
  const void* next_codes; /* read: u4 [next_columns][6656], at a multiple of 16; may be missing */
  const void* next_scales; /* read: u8 [next_columns][6656 / 16], at a multiple of 16; may be missing */
  const void* next_bases; /* read: u8 [next_columns], at a multiple of 16; may be missing */
  void* q; /* written: half [chats * block][more_columns], at a multiple of 16; may be missing */
  void* gate; /* written: half [chats * block][more_columns], at a multiple of 16; may be missing */
  void* k; /* written: half [chats * block][kv_columns], at a multiple of 16; may be missing */
  void* v; /* written: half [chats * block][kv_columns], at a multiple of 16; may be missing */
  int32_t soon_width; /* 0..=32768 */
  const void* soon_codes; /* read: u4 [6656][soon_width], at a multiple of 16; may be missing */
  const void* soon_scales; /* read: u8 [6656][soon_width / 16], at a multiple of 16; may be missing */
} links_inlet_t;
DOORS_CHECK(sizeof(links_inlet_t) == 232, "layout");
DOORS_CHECK(offsetof(links_inlet_t, soon_scales) == 224, "layout");
int32_t links_inlet(const links_inlet_t* d, void* queue);

/* O or down of the drafter over all cards, the filter's second side, the residual and a norm */
typedef struct links_outlet_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 2..=4 */
  int32_t most; /* 1..=4096. rows a mail has room for */
  void* state; /* read and written: u8 [256], at a multiple of 16. the head of this card's box, for a fault */
  void* mail0; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16 */
  void* mail1; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16 */
  void* mail2; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing */
  void* mail3; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing */
  int32_t chats; /* 1..=16 */
  int32_t block; /* 2..=16. rows of a chat; all rows together not more than most */
  int32_t width; /* 512..=32768. of this card's share, a multiple of 128 */
  int32_t columns; /* 6656..=6656 */
  float factor;
  const void* codes; /* read: u4 [columns][width], at a multiple of 16 */
  const void* scales; /* read: u8 [columns][width / 16], at a multiple of 16 */
  const void* bases; /* read: u8 [columns], at a multiple of 16; may be missing */
  const void* input; /* read: half [chats * block][width], at a multiple of 16 */
  const void* delta; /* read: half [chats * block][1664], at a multiple of 16 */
  const void* base; /* read: half [2][2][6656], at a multiple of 16 */
  void* past; /* read and written: f32 [chats * block][6656], at a multiple of 4 */
  const void* weight; /* read: half [6656], at a multiple of 16 */
  void* hidden; /* written: half [chats * block][6656], at a multiple of 16 */
} links_outlet_t;
DOORS_CHECK(sizeof(links_outlet_t) == 152, "layout");
DOORS_CHECK(offsetof(links_outlet_t, hidden) == 144, "layout");
int32_t links_outlet(const links_outlet_t* d, void* queue);

/* Exchange one score and global word number per row. Smallest ID wins ties. Invalid local choices give -1 everywhere */
typedef struct links_best_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 2..=4 */
  int32_t stride; /* 16..=1073741824 */
  void* box0; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box1; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box2; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing */
  void* box3; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing */
  int32_t rows; /* 1..=160 */
  int32_t columns; /* 8..=524288. padded shard width, multiple of 8 */
  int32_t words; /* 1..=524288. global, before padding */
  const void* scores; /* read: half [rows][columns], at a multiple of 16. capped */
  const void* local; /* read: i32 [rows], at a multiple of 4. local column from head_capped */
  void* best; /* written: i32 [rows], at a multiple of 4 */
} links_best_t;
DOORS_CHECK(sizeof(links_best_t) == 88, "layout");
DOORS_CHECK(offsetof(links_best_t, best) == 80, "layout");
int32_t links_best(const links_best_t* d, void* queue);

/* Join draw_tiles candidates by rank for draw_choose */
typedef struct links_tiles_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 2..=4 */
  int32_t stride; /* 16..=1073741824 */
  void* box0; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box1; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box2; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing */
  void* box3; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing */
  int32_t rows; /* 1..=160 */
  int32_t columns; /* 1..=524288 */
  const void* input; /* read: u64 [rows][up(columns, 4096) / 4096][64], at a multiple of 8 */
  void* output; /* written: u64 [cards][rows][up(columns, 4096) / 4096][64], at a multiple of 8 */
} links_tiles_t;
DOORS_CHECK(sizeof(links_tiles_t) == 72, "layout");
DOORS_CHECK(offsetof(links_tiles_t, output) == 64, "layout");
int32_t links_tiles(const links_tiles_t* d, void* queue);

/* Join the capped score shards by rank for draw_pick and draw_logprobs */
typedef struct links_scores_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 2..=4 */
  int32_t stride; /* 16..=1073741824 */
  void* box0; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box1; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box2; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing */
  void* box3; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing */
  int32_t rows; /* 1..=160 */
  int32_t columns; /* 8..=524288. padded shard width, multiple of 8 */
  const void* input; /* read: half [rows][columns], at a multiple of 16 */
  void* output; /* written: half [cards][rows][columns], at a multiple of 16 */
} links_scores_t;
DOORS_CHECK(sizeof(links_scores_t) == 72, "layout");
DOORS_CHECK(offsetof(links_scores_t, output) == 64, "layout");
int32_t links_scores(const links_scores_t* d, void* queue);

/* Look up global IDs in a table of consecutive shards. Missing or padded IDs give zero */
typedef struct links_table_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 2..=4 */
  int32_t stride; /* 16..=1073741824 */
  void* box0; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box1; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box2; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing */
  void* box3; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing */
  int32_t rows; /* 1..=4096 */
  int32_t width; /* 8..=32768. multiple of 8 */
  int32_t entries; /* 1..=16777216. padded rows on each card */
  int32_t words; /* 1..=16777216. global, before padding */
  const void* word; /* read: i32 [rows], at a multiple of 4. same on every card */
  const void* shard; /* read: half [entries][width], at a multiple of 16 */
  void* output; /* written: half [rows][width], at a multiple of 16 */
} links_table_t;
DOORS_CHECK(sizeof(links_table_t) == 88, "layout");
DOORS_CHECK(offsetof(links_table_t, output) == 80, "layout");
int32_t links_table(const links_table_t* d, void* queue);

/* Move accepted target keys and values, one local K and V head */
typedef struct links_shift_t {
  int32_t rows; /* 1..=64 */
  int32_t layers; /* 1..=52 */
  int32_t slots; /* 16..=134217728 */
  const void* source; /* read: i32 [rows], at a multiple of 4 */
  const void* to; /* read: i32 [rows], at a multiple of 4 */
  void* pool; /* read and written: half [2][layers][slots][128], at a multiple of 16 */
} links_shift_t;
DOORS_CHECK(sizeof(links_shift_t) == 40, "layout");
DOORS_CHECK(offsetof(links_shift_t, pool) == 32, "layout");
int32_t links_shift(const links_shift_t* d, void* queue);

/* Keep a shard of draft context on the same window page numbers */
typedef struct links_remember_t {
  int32_t cards; /* 2..=4 */
  int32_t rows; /* 1..=8192 */
  int32_t slots; /* 16..=134217728 */
  const void* path; /* read: i32 [rows], at a multiple of 4; may be missing */
  const void* places; /* read: i32 [rows], at a multiple of 4. -1 is read only */
  const void* angles; /* read: f32 [rows][128], at a multiple of 16. indexed by source row, including tree siblings */
  const void* weight; /* read: half [128], at a multiple of 16 */
  const void* k; /* read: half [rows][8 / cards][128], at a multiple of 16 */
  const void* v; /* read: half [rows][8 / cards][128], at a multiple of 16 */
  void* keys; /* read and written: half [slots][8 / cards][128], at a multiple of 16 */
  void* values; /* read and written: half [slots][8 / cards][128], at a multiple of 16 */
} links_remember_t;
DOORS_CHECK(sizeof(links_remember_t) == 80, "layout");
DOORS_CHECK(offsetof(links_remember_t, values) == 72, "layout");
int32_t links_remember(const links_remember_t* d, void* queue);

/* Attention over this rank's draft query heads and context */
typedef struct links_look_t {
  int32_t cards; /* 2..=4 */
  int32_t chats; /* 1..=16 */
  int32_t block; /* 2..=16 */
  int32_t slots; /* 16..=134217728 */
  int32_t pages; /* 1..=8388608 */
  int32_t tables; /* 1..=65 */
  const void* requests; /* read: i32 [chats][5], at a multiple of 4 */
  const void* extra; /* read: i32 [chats], at a multiple of 4; may be missing */
  const void* angles; /* read: f32 [chats][block + 7][128], at a multiple of 16 */
  const void* table; /* read: i32 [tables][pages], at a multiple of 4 */
  const void* keys; /* read: half [slots][8 / cards][128], at a multiple of 16 */
  const void* values; /* read: half [slots][8 / cards][128], at a multiple of 16 */
  const void* q_norm; /* read: half [128], at a multiple of 16 */
  const void* k_norm; /* read: half [128], at a multiple of 16 */
  void* q; /* read and written: half [chats * block][32 / cards][128], at a multiple of 16 */
  void* k; /* read and written: half [chats * block][8 / cards][128], at a multiple of 16 */
  const void* v; /* read: half [chats * block][8 / cards][128], at a multiple of 16 */
  void* sums; /* work space: f32 [chats * block][32 / cards][32][130], at a multiple of 16 */
  void* output; /* written: half [chats * block][32 / cards][128], at a multiple of 16 */
  int32_t soon_width; /* 0..=32768 */
  const void* soon_codes; /* read: u4 [6656][soon_width], at a multiple of 16; may be missing */
  const void* soon_scales; /* read: u8 [6656][soon_width / 16], at a multiple of 16; may be missing */
} links_look_t;
DOORS_CHECK(sizeof(links_look_t) == 152, "layout");
DOORS_CHECK(offsetof(links_look_t, soon_scales) == 144, "layout");
int32_t links_look(const links_look_t* d, void* queue);

/* Exchange the leading local keys and choose sixteen global candidates per mask */
typedef struct links_rank_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 2..=4 */
  int32_t stride; /* 16..=1073741824 */
  void* box0; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box1; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box2; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing */
  void* box3; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing */
  int32_t rows; /* 1..=64 */
  const void* logits; /* read: half [rows][202240 / cards], at a multiple of 16 */
  void* partial; /* work space: u64 [rows][256][16], at a multiple of 8 */
  void* ids; /* written: i32 [rows][16], at a multiple of 4 */
  void* scores; /* written: f32 [rows][16], at a multiple of 4 */
} links_rank_t;
DOORS_CHECK(sizeof(links_rank_t) == 88, "layout");
DOORS_CHECK(offsetof(links_rank_t, scores) == 80, "layout");
int32_t links_rank(const links_rank_t* d, void* queue);

/* draft's propose with just the selected rows from the two codebooks */
typedef struct links_propose_t {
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
  const void* scores; /* read: f32 [chats * steps][16], at a multiple of 4 */
  const void* projected; /* read: half [chats * steps][256], at a multiple of 16 */
  const void* roots; /* read: half [chats][256], at a multiple of 16 */
  const void* before; /* read: half [chats * steps][16][256], at a multiple of 16 */
  const void* after; /* read: half [chats * steps][16][256], at a multiple of 16 */
  void* edges; /* work space: f32 [chats * steps][16][16], at a multiple of 4 */
  void* answer; /* written: i32 [chats][2 + (3 * steps)], at a multiple of 4. count, anchor, words, parents, and of each guess the chance that it is taken, a float. Count -1: a score is no number */
} links_propose_t;
DOORS_CHECK(sizeof(links_propose_t) == 136, "layout");
DOORS_CHECK(offsetof(links_propose_t, answer) == 128, "layout");
int32_t links_propose(const links_propose_t* d, void* queue);

/* One quarter of each field to the next board, or receive and gather four quarters */
typedef struct links_stage_t {
  int32_t rank; /* 0..=3 */
  int32_t peer; /* 0..=11. absolute partner, same lane */
  int32_t stride; /* 4096..=1073741824. multiple of 4096 */
  void* box0; /* read and written: u8 [256 + (6 * stride)], at a multiple of 16 */
  void* box1; /* read and written: u8 [256 + (6 * stride)], at a multiple of 16 */
  void* box2; /* read and written: u8 [256 + (6 * stride)], at a multiple of 16 */
  void* box3; /* read and written: u8 [256 + (6 * stride)], at a multiple of 16 */
  int32_t rows; /* 1..=4092 */
  int32_t send; /* 0..=1 */
  int32_t turn; /* a round of writing: at most eight rows, and the packet names the same piece */
  int32_t groups; /* 1..=1048576 */
  const void* meta; /* read: i32 [8], at a multiple of 4. valid, first, chunk x2, piece x2, slot, rows */
  void* rail; /* read and written: u8 [64 + (rows * 23133)], at a multiple of 16. 64-byte header then consecutive quarters */
  void* checks; /* work space: u32 [(up((rows * 23133), 4096) / 4096) + 256], at a multiple of 4 */
  void* wide; /* read and written: f32 [rows][4][5120], at a multiple of 4; may be missing */
  void* pre; /* read and written: f32 [rows][4], at a multiple of 4; may be missing */
  void* mirror; /* read and written: u8 [groups][356], at a multiple of 16; may be missing */
  void* blocks; /* read and written: i32 [rows][2048], at a multiple of 4; may be missing */
  void* chosen; /* read and written: i32 [rows][512], at a multiple of 4; may be missing */
} links_stage_t;
DOORS_CHECK(sizeof(links_stage_t) == 128, "layout");
DOORS_CHECK(offsetof(links_stage_t, chosen) == 120, "layout");
int32_t links_stage(const links_stage_t* d, void* queue);

/* Last board returns a checked piece and its chosen words to an earlier rank */
typedef struct links_receipt_t {
  int32_t send; /* 0..=1 */
  int32_t peer; /* 0..=11 */
  const void* meta; /* read: i32 [8], at a multiple of 4 */
  void* rail; /* read and written: u8 [64], at a multiple of 16. ready, CRC32C and report */
  void* report; /* read and written: i32 [14], at a multiple of 4. piece x2, accepted, target x6, proposal x5 */
  void* status; /* read and written: u8 [16], at a multiple of 16. first words of the local box or a detached copy */
} links_receipt_t;
DOORS_CHECK(sizeof(links_receipt_t) == 40, "layout");
DOORS_CHECK(offsetof(links_receipt_t, status) == 32, "layout");
int32_t links_receipt(const links_receipt_t* d, void* queue);

/* Transfer a multi-chat writing round (up to 4 chats, 8 rows) between boards */
typedef struct links_stage_eight_t {
  int32_t rank; /* 0..=3 */
  int32_t peer; /* 0..=11 */
  int32_t stride; /* 4096..=1073741824 */
  void* box0; /* read and written: u8 [256 + (6 * stride)], at a multiple of 16 */
  void* box1; /* read and written: u8 [256 + (6 * stride)], at a multiple of 16 */
  void* box2; /* read and written: u8 [256 + (6 * stride)], at a multiple of 16 */
  void* box3; /* read and written: u8 [256 + (6 * stride)], at a multiple of 16 */
  int32_t rows; /* 1..=8 */
  int32_t chats; /* 1..=4 */
  int32_t send; /* 0..=1 */
  int32_t groups; /* 1..=1048576 */
  int32_t rows0; /* 1..=6 */
  int32_t rows1; /* 0..=6 */
  int32_t rows2; /* 0..=6 */
  int32_t rows3; /* 0..=6 */
  const void* meta0; /* read: i32 [8], at a multiple of 4 */
  const void* meta1; /* read: i32 [8], at a multiple of 4; may be missing */
  const void* meta2; /* read: i32 [8], at a multiple of 4; may be missing */
  const void* meta3; /* read: i32 [8], at a multiple of 4; may be missing */
  void* rail; /* read and written: u8 [64 + (rows * 23133)], at a multiple of 16 */
  void* checks; /* work space: u32 [(up((rows * 23133), 4096) / 4096) + 256], at a multiple of 4 */
  void* wide; /* read and written: f32 [rows][4][5120], at a multiple of 4 */
  void* pre; /* read and written: f32 [rows][4], at a multiple of 4 */
  void* mirror0; /* read and written: u8 [groups][356], at a multiple of 16; may be missing */
  void* mirror1; /* read and written: u8 [groups][356], at a multiple of 16; may be missing */
  void* mirror2; /* read and written: u8 [groups][356], at a multiple of 16; may be missing */
  void* mirror3; /* read and written: u8 [groups][356], at a multiple of 16; may be missing */
  void* blocks; /* read and written: i32 [rows][2048], at a multiple of 4; may be missing */
  void* chosen; /* read and written: i32 [rows][512], at a multiple of 4; may be missing */
} links_stage_eight_t;
DOORS_CHECK(sizeof(links_stage_eight_t) == 192, "layout");
DOORS_CHECK(offsetof(links_stage_eight_t, chosen) == 184, "layout");
int32_t links_stage_eight(const links_stage_eight_t* d, void* queue);

/* Last board returns a checked multi-chat piece (2..=4 chats, 56 bytes each) */
typedef struct links_receipt_multi_t {
  int32_t send; /* 0..=1 */
  int32_t peer; /* 0..=11 */
  int32_t chats; /* 2..=4 */
  const void* meta0; /* read: i32 [8], at a multiple of 4 */
  const void* meta1; /* read: i32 [8], at a multiple of 4 */
  const void* meta2; /* read: i32 [8], at a multiple of 4; may be missing */
  const void* meta3; /* read: i32 [8], at a multiple of 4; may be missing */
  void* rail; /* read and written: u8 [256], at a multiple of 16 */
  void* report; /* read and written: i32 [chats][14], at a multiple of 4 */
  void* status; /* read and written: u8 [16], at a multiple of 16 */
} links_receipt_multi_t;
DOORS_CHECK(sizeof(links_receipt_multi_t) == 72, "layout");
DOORS_CHECK(offsetof(links_receipt_multi_t, status) == 64, "layout");
int32_t links_receipt_multi(const links_receipt_multi_t* d, void* queue);

/* Multiply a prompt shard and put its FP32 sums on each row owner */
typedef struct links_deal_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 2..=4 */
  int32_t stride; /* 16..=1073741824 */
  void* box0; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box1; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box2; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing */
  void* box3; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing */
  int32_t rows; /* 81..=8192 */
  int32_t width; /* 1024..=9984 */
  const void* codes; /* read: u4 [6656][width], at a multiple of 16 */
  const void* scales; /* read: u8 [6656][width / 16], at a multiple of 16 */
  const void* input; /* read: half [rows][width], at a multiple of 16 */
} links_deal_t;
DOORS_CHECK(sizeof(links_deal_t) == 80, "layout");
DOORS_CHECK(offsetof(links_deal_t, input) == 72, "layout");
int32_t links_deal(const links_deal_t* d, void* queue);

/* Sum and normalize owned tiles, then distribute the normalized rows */
typedef struct links_own_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 2..=4 */
  int32_t stride; /* 16..=1073741824 */
  void* box0; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box1; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box2; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing */
  void* box3; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing */
  int32_t rows; /* 81..=8192 */
  float factor;
  float post_eps;
  float next_eps;
  int32_t next_gemma;
  void* past; /* read and written: half [rows][6656], at a multiple of 16 */
  const void* post; /* read: half [6656], at a multiple of 16 */
  const void* next; /* read: half [6656], at a multiple of 16 */
  void* hidden; /* written: half [rows][6656], at a multiple of 16 */
  void* peer0; /* written: half [rows][6656], at a multiple of 16 */
  void* peer1; /* written: half [rows][6656], at a multiple of 16; may be missing */
  void* peer2; /* written: half [rows][6656], at a multiple of 16; may be missing */
  int32_t columns; /* 0..=9984 */
  int32_t kv_columns; /* 0..=128 */
  float scale[4];
  const void* codes; /* read: u4 [(2 * columns) + (2 * kv_columns)][6656], at a multiple of 16; may be missing */
  const void* scales; /* read: u8 [(2 * columns) + (2 * kv_columns)][416], at a multiple of 16; may be missing */
  void* q; /* written: half [rows][columns], at a multiple of 16; may be missing */
  void* gate; /* written: half [rows][columns], at a multiple of 16; may be missing */
  void* k; /* written: half [rows][kv_columns], at a multiple of 16; may be missing */
  void* v; /* written: half [rows][kv_columns], at a multiple of 16; may be missing */
} links_own_t;
DOORS_CHECK(sizeof(links_own_t) == 200, "layout");
DOORS_CHECK(offsetof(links_own_t, v) == 192, "layout");
int32_t links_own(const links_own_t* d, void* queue);

/* Share the projected draft features or the residual of a final selected row */
typedef struct links_spread_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 2..=4 */
  int32_t stride; /* 16..=1073741824 */
  void* box0; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box1; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box2; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing */
  void* box3; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing */
  int32_t rows; /* 1..=8192 */
  int32_t first; /* 0..=8191. row offset before slicing */
  void* local; /* read and written: half [rows][6656], at a multiple of 16 */
  void* peer0; /* written: half [rows][6656], at a multiple of 16 */
  void* peer1; /* written: half [rows][6656], at a multiple of 16; may be missing */
  void* peer2; /* written: half [rows][6656], at a multiple of 16; may be missing */
} links_spread_t;
DOORS_CHECK(sizeof(links_spread_t) == 88, "layout");
DOORS_CHECK(offsetof(links_spread_t, peer2) == 80, "layout");
int32_t links_spread(const links_spread_t* d, void* queue);

/* Keep one of five residuals on the row owner */
typedef struct links_tap_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 2..=4 */
  int32_t rows; /* 81..=8192 */
  int32_t tap; /* 0..=4 */
  const void* input; /* read: half [rows][6656], at a multiple of 16 */
  void* taps; /* written: half [rows][5][6656], at a multiple of 16 */
} links_tap_t;
DOORS_CHECK(sizeof(links_tap_t) == 32, "layout");
DOORS_CHECK(offsetof(links_tap_t, taps) == 24, "layout");
int32_t links_tap(const links_tap_t* d, void* queue);

/* Project the five taps of the owned rows in the retained window */
typedef struct links_features_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 2..=4 */
  int32_t rows; /* 1..=8192 */
  int32_t first; /* 0..=8191 */
  float scale;
  const void* taps; /* read: half [rows][5][6656], at a multiple of 16 */
  const void* codes; /* read: u4 [6656][33280], at a multiple of 16 */
  const void* scales; /* read: u8 [6656][2080], at a multiple of 16 */
  void* output; /* written: half [rows][6656], at a multiple of 16 */
} links_features_t;
DOORS_CHECK(sizeof(links_features_t) == 56, "layout");
DOORS_CHECK(offsetof(links_features_t, output) == 48, "layout");
int32_t links_features(const links_features_t* d, void* queue);

/* FP32 routed sum in rank order before the shared branch */
typedef struct links_qwen_sum_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 2..=4 */
  int32_t most; /* 1..=32768 */
  int32_t columns; /* 1024..=1024 */
  void* state; /* read and written: u8 [256], at a multiple of 16 */
  void* mail0; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16 */
  void* mail1; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16 */
  void* mail2; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing */
  void* mail3; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing */
  int32_t rows; /* 1..=4096 */
  void* routed; /* read and written: f32 [rows][2048], at a multiple of 4 */
  const void* gate; /* read: half [512][2048], at a multiple of 16 */
  const void* up; /* read: half [512][2048], at a multiple of 16 */
} links_qwen_sum_t;
DOORS_CHECK(sizeof(links_qwen_sum_t) == 88, "layout");
DOORS_CHECK(offsetof(links_qwen_sum_t, up) == 80, "layout");
int32_t links_qwen_sum(const links_qwen_sum_t* d, void* queue);

/* Compare FP32 winners with global word numbers */
typedef struct links_qwen_best_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 2..=4 */
  int32_t most; /* 1..=32768 */
  int32_t columns; /* 1024..=1024 */
  void* state; /* read and written: u8 [256], at a multiple of 16 */
  void* mail0; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16 */
  void* mail1; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16 */
  void* mail2; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing */
  void* mail3; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing */
  int32_t rows; /* 1..=8 */
  int32_t first; /* 0..=248319 */
  int32_t width; /* 1..=124160 */
  const void* scores; /* read: f32 [rows][width], at a multiple of 4 */
  const void* local; /* read: i32 [rows], at a multiple of 4 */
  void* best; /* written: i32 [rows], at a multiple of 4 */
} links_qwen_best_t;
DOORS_CHECK(sizeof(links_qwen_best_t) == 96, "layout");
DOORS_CHECK(offsetof(links_qwen_best_t, best) == 88, "layout");
int32_t links_qwen_best(const links_qwen_best_t* d, void* queue);

/* Gather unrounded pairs of half scores in rank order */
typedef struct links_qwen_scores_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 2..=4 */
  int32_t most; /* 1..=32768 */
  int32_t columns; /* 1024..=1024 */
  void* state; /* read and written: u8 [256], at a multiple of 16 */
  void* mail0; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16 */
  void* mail1; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16 */
  void* mail2; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing */
  void* mail3; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing */
  int32_t rows; /* 1..=8 */
  int32_t width; /* 62080..=124160 */
  const void* input; /* read: half [rows][width], at a multiple of 16 */
  void* output; /* written: half [cards][rows][width], at a multiple of 16 */
} links_qwen_scores_t;
DOORS_CHECK(sizeof(links_qwen_scores_t) == 80, "layout");
DOORS_CHECK(offsetof(links_qwen_scores_t, output) == 72, "layout");
int32_t links_qwen_scores(const links_qwen_scores_t* d, void* queue);

/* Project directly into the mails, write a triple or MTP residual and read the next input */
typedef struct links_nano_wide_t {
  int32_t columns; /* 3072..=3072 */
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 2..=4 */
  int32_t most; /* 1..=4096 */
  int32_t rows; /* 1..=4096 */
  void* state; /* read and written: u8 [256], at a multiple of 16 */
  void* mail0; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16 */
  void* mail1; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16 */
  void* mail2; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing */
  void* mail3; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing */
  int32_t width; /* 384..=6144 */
  int32_t streams; /* 1..=3 */
  const void* input; /* read: half [rows][width], at a multiple of 16 */
  const void* matrix; /* read: half [3072][width], at a multiple of 16 */
  void* wide; /* read and written: half [rows][streams][3072], at a multiple of 16 */
  const void* write; /* read: half [3], at a multiple of 16; may be missing */
  const void* retention; /* read: half [3], at a multiple of 16; may be missing */
  const void* routed; /* read: half [rows][3072], at a multiple of 16; may be missing */
  const void* read; /* read: half [3], at a multiple of 16; may be missing */
  const void* norm; /* read: half [3072], at a multiple of 16; may be missing */
  void* output; /* written: half [rows][3072], at a multiple of 16; may be missing */
} links_nano_wide_t;
DOORS_CHECK(sizeof(links_nano_wide_t) == 144, "layout");
DOORS_CHECK(offsetof(links_nano_wide_t, output) == 136, "layout");
int32_t links_nano_wide(const links_nano_wide_t* d, void* queue);

/* Send the expert sums, add in rank order, RMS and project back from 768 */
typedef struct links_nano_latent_t {
  int32_t columns; /* 768..=768 */
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 2..=4 */
  int32_t most; /* 1..=4096 */
  int32_t rows; /* 1..=4096 */
  void* state; /* read and written: u8 [256], at a multiple of 16 */
  void* mail0; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16 */
  void* mail1; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16 */
  void* mail2; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing */
  void* mail3; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing */
  const void* input; /* read: half [rows][768], at a multiple of 16 */
  const void* norm; /* read: half [768], at a multiple of 16 */
  const void* matrix; /* read: half [3072][768], at a multiple of 16 */
  void* mid; /* work space: half [rows][768], at a multiple of 16 */
  void* output; /* written: half [rows][3072], at a multiple of 16 */
} links_nano_latent_t;
DOORS_CHECK(sizeof(links_nano_latent_t) == 104, "layout");
DOORS_CHECK(offsetof(links_nano_latent_t, output) == 96, "layout");
int32_t links_nano_latent(const links_nano_latent_t* d, void* queue);

/* Exchange rank outputs and update four residual streams while fetching the next HC weights */
typedef struct links_carry_t {
  int32_t rows; /* 1..=6 */
  int32_t rank; /* 0..=3 */
  void* status; /* read and written: u8 [256], at a multiple of 16 */
  void* mail0; /* read and written: u8 [496128], at a multiple of 16 */
  void* mail1; /* read and written: u8 [496128], at a multiple of 16 */
  void* mail2; /* read and written: u8 [496128], at a multiple of 16 */
  void* mail3; /* read and written: u8 [496128], at a multiple of 16 */
  const void* partial; /* read: half [rows][5120], at a multiple of 16 */
  const void* mix; /* read: f32 [rows][20], at a multiple of 4 */
  void* wide; /* read and written: f32 [rows][4][5120], at a multiple of 4 */
  const void* ahead; /* read: u8 [1966080], at a multiple of 16; may be missing. 24 by 20480 FP32, first in the next HC span */
} links_carry_t;
DOORS_CHECK(sizeof(links_carry_t) == 80, "layout");
DOORS_CHECK(offsetof(links_carry_t, ahead) == 72, "layout");
int32_t links_carry(const links_carry_t* d, void* queue);

/* Sum of the parts over four cards, the four streams, and the next half's normalized input */
typedef struct links_six_settle_t {
  int32_t rows; /* 1..=6 */
  int32_t rank; /* 0..=3 */
  void* status; /* read and written: u8 [256], at a multiple of 16. the head of this card's box, for a fault */
  void* mail0; /* read and written: u8 [491520], at a multiple of 16 */
  void* mail1; /* read and written: u8 [491520], at a multiple of 16 */
  void* mail2; /* read and written: u8 [491520], at a multiple of 16 */
  void* mail3; /* read and written: u8 [491520], at a multiple of 16 */
  const void* part; /* read: half [rows][5120], at a multiple of 16. the attention's or the shared expert's */
  const void* routes; /* read: half [rows * 6][5120], at a multiple of 4; may be missing */
  const void* weights; /* read: f32 [rows][6], at a multiple of 4; may be missing */
  const void* mix; /* read: f32 [rows][20], at a multiple of 16. this half's four gains, then its transport */
  const void* pre; /* read: f32 [rows][4], at a multiple of 16. how the next half reads the streams */
  const void* next; /* read: u8 [1976832], at a multiple of 256. the next half's fn, scales, bases and norm */
  void* wide; /* read and written: f32 [rows][4][5120], at a multiple of 4 */
  void* hidden; /* written: half [rows][5120], at a multiple of 16 */
  void* sums; /* written: f32 [6][80][32], at a multiple of 16. for the coefficients that come after this half's: experts.six_moe or attention.latent_attend */
  void* told; /* read and written: u32 [60][64], at a multiple of 32. the rows' squares strip by strip, FP32, eight in every 256 bytes; their sign says in which launch they were written */
} links_six_settle_t;
DOORS_CHECK(sizeof(links_six_settle_t) == 128, "layout");
DOORS_CHECK(offsetof(links_six_settle_t, told) == 120, "layout");
int32_t links_six_settle(const links_six_settle_t* d, void* queue);

/* The same behind an expert layer whose missing experts the processor computes: each card adds its quarter of the processor's sums */
typedef struct links_host_settle_t {
  int32_t rows; /* 1..=6 */
  int32_t rank; /* 0..=3 */
  void* status; /* read and written: u8 [256], at a multiple of 16 */
  void* mail0; /* read and written: u8 [491520], at a multiple of 16. as six_settle's, and the same ones */
  void* mail1; /* read and written: u8 [491520], at a multiple of 16 */
  void* mail2; /* read and written: u8 [491520], at a multiple of 16 */
  void* mail3; /* read and written: u8 [491520], at a multiple of 16 */
  const void* part; /* read: half [rows][5120], at a multiple of 16. the shared expert's */
  const void* routes; /* read: half [rows * 6][5120], at a multiple of 4 */
  const void* weights; /* read: f32 [rows][6], at a multiple of 4 */
  const void* mix; /* read: f32 [rows][20], at a multiple of 16 */
  const void* pre; /* read: f32 [rows][4], at a multiple of 16 */
  const void* next; /* read: u8 [1976832], at a multiple of 256 */
  void* wide; /* read and written: f32 [rows][4][5120], at a multiple of 4 */
  void* hidden; /* written: half [rows][5120], at a multiple of 16 */
  void* sums; /* written: f32 [6][80][32], at a multiple of 16 */
  void* told; /* read and written: u32 [60][64], at a multiple of 32 */
  const void* asked; /* read: u32 [4], at a multiple of 16. from experts.host_six */
  const void* reply; /* read: u32 [22020096], at a multiple of 16 */
  const void* turn; /* read: u32 [1], at a multiple of 4. the round's own number */
  int32_t layer; /* 0..=39 */
} links_host_settle_t;
DOORS_CHECK(sizeof(links_host_settle_t) == 160, "layout");
DOORS_CHECK(offsetof(links_host_settle_t, layer) == 152, "layout");
int32_t links_host_settle(const links_host_settle_t* d, void* queue);

/* Four cards' quarters of the Engram's five vectors side by side */
typedef struct links_six_gather_t {
  int32_t rows; /* 1..=6 */
  int32_t rank; /* 0..=3 */
  void* status; /* read and written: u8 [256], at a multiple of 16. the head of this card's box, for a fault */
  void* mail0; /* read and written: u8 [614656], at a multiple of 16. words 0 to 63 begin as zero, all others as 0x7f7f7f7f */
  void* mail1; /* read and written: u8 [614656], at a multiple of 16 */
  void* mail2; /* read and written: u8 [614656], at a multiple of 16 */
  void* mail3; /* read and written: u8 [614656], at a multiple of 16 */
  const void* part; /* read: half [rows][6400], at a multiple of 16 */
  void* output; /* written: half [rows][25600], at a multiple of 16 */
} links_six_gather_t;
DOORS_CHECK(sizeof(links_six_gather_t) == 64, "layout");
DOORS_CHECK(offsetof(links_six_gather_t, output) == 56, "layout");
int32_t links_six_gather(const links_six_gather_t* d, void* queue);

/* links_six_settle fused with state_tap of the updated streams */
typedef struct links_six_settle_tap_t {
  int32_t rows; /* 1..=6 */
  int32_t rank; /* 0..=3 */
  void* status; /* read and written: u8 [256], at a multiple of 16 */
  void* mail0; /* read and written: u8 [491520], at a multiple of 16 */
  void* mail1; /* read and written: u8 [491520], at a multiple of 16 */
  void* mail2; /* read and written: u8 [491520], at a multiple of 16 */
  void* mail3; /* read and written: u8 [491520], at a multiple of 16 */
  const void* part; /* read: half [rows][5120], at a multiple of 16 */
  const void* routes; /* read: half [rows * 6][5120], at a multiple of 4; may be missing */
  const void* weights; /* read: f32 [rows][6], at a multiple of 4; may be missing */
  const void* mix; /* read: f32 [rows][20], at a multiple of 16 */
  const void* pre; /* read: f32 [rows][4], at a multiple of 16 */
  const void* next; /* read: u8 [1976832], at a multiple of 256 */
  void* wide; /* read and written: f32 [rows][4][5120], at a multiple of 4 */
  void* hidden; /* written: half [rows][5120], at a multiple of 16 */
  void* sums; /* written: f32 [6][80][32], at a multiple of 16 */
  void* told; /* read and written: u32 [60][64], at a multiple of 32 */
  void* tap; /* written: half [rows][5120], at a multiple of 16 */
} links_six_settle_tap_t;
DOORS_CHECK(sizeof(links_six_settle_tap_t) == 136, "layout");
DOORS_CHECK(offsetof(links_six_settle_tap_t, tap) == 128, "layout");
int32_t links_six_settle_tap(const links_six_settle_tap_t* d, void* queue);

/* links_host_settle fused with state_tap of the updated streams */
typedef struct links_host_settle_tap_t {
  int32_t rows; /* 1..=6 */
  int32_t rank; /* 0..=3 */
  void* status; /* read and written: u8 [256], at a multiple of 16 */
  void* mail0; /* read and written: u8 [491520], at a multiple of 16 */
  void* mail1; /* read and written: u8 [491520], at a multiple of 16 */
  void* mail2; /* read and written: u8 [491520], at a multiple of 16 */
  void* mail3; /* read and written: u8 [491520], at a multiple of 16 */
  const void* part; /* read: half [rows][5120], at a multiple of 16 */
  const void* routes; /* read: half [rows * 6][5120], at a multiple of 4 */
  const void* weights; /* read: f32 [rows][6], at a multiple of 4 */
  const void* mix; /* read: f32 [rows][20], at a multiple of 16 */
  const void* pre; /* read: f32 [rows][4], at a multiple of 16 */
  const void* next; /* read: u8 [1976832], at a multiple of 256 */
  void* wide; /* read and written: f32 [rows][4][5120], at a multiple of 4 */
  void* hidden; /* written: half [rows][5120], at a multiple of 16 */
  void* sums; /* written: f32 [6][80][32], at a multiple of 16 */
  void* told; /* read and written: u32 [60][64], at a multiple of 32 */
  const void* asked; /* read: u32 [4], at a multiple of 16 */
  const void* reply; /* read: u32 [22020096], at a multiple of 16 */
  const void* turn; /* read: u32 [1], at a multiple of 4 */
  int32_t layer; /* 0..=39 */
  void* tap; /* written: half [rows][5120], at a multiple of 16 */
} links_host_settle_tap_t;
DOORS_CHECK(sizeof(links_host_settle_tap_t) == 168, "layout");
DOORS_CHECK(offsetof(links_host_settle_tap_t, tap) == 160, "layout");
int32_t links_host_settle_tap(const links_host_settle_tap_t* d, void* queue);

/* Sum of the parts over four cards, the four streams, and the next half's normalized input, up to eight rows */
typedef struct links_eight_settle_t {
  int32_t rows; /* 1..=8 */
  int32_t rank; /* 0..=3 */
  void* status; /* read and written: u8 [256], at a multiple of 16 */
  void* mail0; /* read and written: u8 [655360], at a multiple of 16 */
  void* mail1; /* read and written: u8 [655360], at a multiple of 16 */
  void* mail2; /* read and written: u8 [655360], at a multiple of 16 */
  void* mail3; /* read and written: u8 [655360], at a multiple of 16 */
  const void* part; /* read: half [rows][5120], at a multiple of 16 */
  const void* routes; /* read: half [rows * 6][5120], at a multiple of 4; may be missing */
  const void* weights; /* read: f32 [rows][6], at a multiple of 4; may be missing */
  const void* mix; /* read: f32 [rows][20], at a multiple of 16 */
  const void* pre; /* read: f32 [rows][4], at a multiple of 16 */
  const void* next; /* read: u8 [1976832], at a multiple of 256 */
  void* wide; /* read and written: f32 [rows][4][5120], at a multiple of 4 */
  void* hidden; /* written: half [rows][5120], at a multiple of 16 */
  void* sums; /* written: f32 [8][80][32], at a multiple of 16 */
  void* told; /* read and written: u32 [80][64], at a multiple of 32 */
} links_eight_settle_t;
DOORS_CHECK(sizeof(links_eight_settle_t) == 128, "layout");
DOORS_CHECK(offsetof(links_eight_settle_t, told) == 120, "layout");
int32_t links_eight_settle(const links_eight_settle_t* d, void* queue);

/* links_eight_settle fused with state_tap of the updated streams, up to eight rows */
typedef struct links_eight_settle_tap_t {
  int32_t rows; /* 1..=8 */
  int32_t rank; /* 0..=3 */
  void* status; /* read and written: u8 [256], at a multiple of 16 */
  void* mail0; /* read and written: u8 [655360], at a multiple of 16 */
  void* mail1; /* read and written: u8 [655360], at a multiple of 16 */
  void* mail2; /* read and written: u8 [655360], at a multiple of 16 */
  void* mail3; /* read and written: u8 [655360], at a multiple of 16 */
  const void* part; /* read: half [rows][5120], at a multiple of 16 */
  const void* routes; /* read: half [rows * 6][5120], at a multiple of 4; may be missing */
  const void* weights; /* read: f32 [rows][6], at a multiple of 4; may be missing */
  const void* mix; /* read: f32 [rows][20], at a multiple of 16 */
  const void* pre; /* read: f32 [rows][4], at a multiple of 16 */
  const void* next; /* read: u8 [1976832], at a multiple of 256 */
  void* wide; /* read and written: f32 [rows][4][5120], at a multiple of 4 */
  void* hidden; /* written: half [rows][5120], at a multiple of 16 */
  void* sums; /* written: f32 [8][80][32], at a multiple of 16 */
  void* told; /* read and written: u32 [80][64], at a multiple of 32 */
  void* tap; /* written: half [rows][5120], at a multiple of 16 */
} links_eight_settle_tap_t;
DOORS_CHECK(sizeof(links_eight_settle_tap_t) == 136, "layout");
DOORS_CHECK(offsetof(links_eight_settle_tap_t, tap) == 128, "layout");
int32_t links_eight_settle_tap(const links_eight_settle_tap_t* d, void* queue);

/* Four cards' quarters of the Engram's five vectors side by side, up to eight rows */
typedef struct links_eight_gather_t {
  int32_t rows; /* 1..=8 */
  int32_t rank; /* 0..=3 */
  void* status; /* read and written: u8 [256], at a multiple of 16 */
  void* mail0; /* read and written: u8 [819456], at a multiple of 16 */
  void* mail1; /* read and written: u8 [819456], at a multiple of 16 */
  void* mail2; /* read and written: u8 [819456], at a multiple of 16 */
  void* mail3; /* read and written: u8 [819456], at a multiple of 16 */
  const void* part; /* read: half [rows][6400], at a multiple of 16 */
  void* output; /* written: half [rows][25600], at a multiple of 16 */
} links_eight_gather_t;
DOORS_CHECK(sizeof(links_eight_gather_t) == 64, "layout");
DOORS_CHECK(offsetof(links_eight_gather_t, output) == 56, "layout");
int32_t links_eight_gather(const links_eight_gather_t* d, void* queue);

/* Project the local head columns and post FP32 contributions without rounding */
typedef struct links_qwen_out_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 2..=4 */
  int32_t most; /* 1..=32768 */
  int32_t columns; /* 1024..=1024 */
  void* state; /* read and written: u8 [256], at a multiple of 16 */
  void* mail0; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16 */
  void* mail1; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16 */
  void* mail2; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing */
  void* mail3; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing */
  int32_t rows; /* 1..=4096 */
  const void* input; /* read: half [rows][4096 / cards], at a multiple of 16 */
  const void* matrix; /* read: half [2048][4096], at a multiple of 16 */
} links_qwen_out_t;
DOORS_CHECK(sizeof(links_qwen_out_t) == 80, "layout");
DOORS_CHECK(offsetof(links_qwen_out_t, matrix) == 72, "layout");
int32_t links_qwen_out(const links_qwen_out_t* d, void* queue);

/* Read a checked X/P question or answer through a mapped host slot */
typedef struct links_shuttle_t {
  int32_t send;
  int32_t rank; /* 0..=11 */
  int32_t peer; /* 0..=11 */
  int32_t tag; /* 1..=1024 */
  int32_t length; /* 4..=10475520 */
  const void* meta; /* read: i32 [8], at a multiple of 4 */
  void* status; /* read and written: u8 [16], at a multiple of 16 */
  void* rail; /* read and written: u8 [64 + length], at a multiple of 16 */
  void* checks; /* work space: u32 [(up(length, 4096) / 4096) + 256], at a multiple of 4 */
  const void* input; /* read: u8 [length], at a multiple of 16; may be missing */
  void* output; /* written: u8 [length], at a multiple of 16; may be missing */
} links_shuttle_t;
DOORS_CHECK(sizeof(links_shuttle_t) == 72, "layout");
DOORS_CHECK(offsetof(links_shuttle_t, output) == 64, "layout");
int32_t links_shuttle(const links_shuttle_t* d, void* queue);

/* Post each attention contribution to the card mixing its row */
typedef struct links_qwen_long_out_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 2..=2 */
  int32_t most; /* 1..=32768 */
  int32_t columns; /* 1024..=1024 */
  void* state; /* read and written: u8 [256], at a multiple of 16 */
  void* mail0; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16 */
  void* mail1; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16 */
  void* mail2; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing */
  void* mail3; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing */
  int32_t rows; /* 1024..=4096 */
  const void* input; /* read: half [rows][4096 / cards], at a multiple of 16 */
  const void* matrix; /* read: half [2048][4096], at a multiple of 16 */
} links_qwen_long_out_t;
DOORS_CHECK(sizeof(links_qwen_long_out_t) == 80, "layout");
DOORS_CHECK(offsetof(links_qwen_long_out_t, matrix) == 72, "layout");
int32_t links_qwen_long_out(const links_qwen_long_out_t* d, void* queue);

/* Post each combined expert contribution to the card mixing its row */
typedef struct links_qwen_long_send_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 2..=2 */
  int32_t most; /* 1..=32768 */
  int32_t columns; /* 1024..=1024 */
  void* state; /* read and written: u8 [256], at a multiple of 16 */
  void* mail0; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16 */
  void* mail1; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16 */
  void* mail2; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing */
  void* mail3; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing */
  int32_t rows; /* 1024..=4096 */
  const void* routed; /* read: f32 [rows][2048], at a multiple of 4 */
  const void* middle; /* read: half [rows][512 / cards], at a multiple of 16 */
  const void* gain; /* read: f32 [rows], at a multiple of 4 */
  const void* down; /* read: half [2048][512], at a multiple of 16 */
} links_qwen_long_send_t;
DOORS_CHECK(sizeof(links_qwen_long_send_t) == 96, "layout");
DOORS_CHECK(offsetof(links_qwen_long_send_t, down) == 88, "layout");
int32_t links_qwen_long_send(const links_qwen_long_send_t* d, void* queue);

/* Share the mixed FP16 rows with all other ranks in rank order */
typedef struct links_qwen_long_gather_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 2..=2 */
  int32_t most; /* 1..=32768 */
  int32_t columns; /* 1024..=1024 */
  void* state; /* read and written: u8 [256], at a multiple of 16 */
  void* mail0; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16 */
  void* mail1; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16 */
  void* mail2; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing */
  void* mail3; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing */
  int32_t rows; /* 1024..=4096 */
  void* hidden; /* read and written: half [rows][2048], at a multiple of 16 */
  void* peer0; /* written: half [rows][2048], at a multiple of 16 */
  void* peer1; /* written: half [rows][2048], at a multiple of 16; may be missing */
  void* peer2; /* written: half [rows][2048], at a multiple of 16; may be missing */
} links_qwen_long_gather_t;
DOORS_CHECK(sizeof(links_qwen_long_gather_t) == 96, "layout");
DOORS_CHECK(offsetof(links_qwen_long_gather_t, peer2) == 88, "layout");
int32_t links_qwen_long_gather(const links_qwen_long_gather_t* d, void* queue);

/* Sum each owned stripe in rank order after all senders finish */
typedef struct links_qwen_long_reduce_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 2..=2 */
  int32_t most; /* 1..=32768 */
  int32_t columns; /* 1024..=1024 */
  void* state; /* read and written: u8 [256], at a multiple of 16 */
  void* mail0; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16 */
  void* mail1; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16 */
  void* mail2; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing */
  void* mail3; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing */
  int32_t rows; /* 1024..=4096 */
  int32_t owned; /* 254..=2048 */
  void* result; /* written: half [owned][2048], at a multiple of 16 */
} links_qwen_long_reduce_t;
DOORS_CHECK(sizeof(links_qwen_long_reduce_t) == 72, "layout");
DOORS_CHECK(offsetof(links_qwen_long_reduce_t, result) == 64, "layout");
int32_t links_qwen_long_reduce(const links_qwen_long_reduce_t* d, void* queue);

/* Hand every row's card this card's share of an output projection, as halves */
typedef struct links_qwen_share_heads_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 4..=4 */
  int32_t rows; /* 64..=4096 */
  int32_t stripe; /* 16..=1024 */
  void* state; /* read and written: u8 [256], at a multiple of 16 */
  void* share0; /* read and written: half [cards][stripe][2048], at a multiple of 16 */
  void* share1; /* read and written: half [cards][stripe][2048], at a multiple of 16 */
  void* share2; /* read and written: half [cards][stripe][2048], at a multiple of 16 */
  void* share3; /* read and written: half [cards][stripe][2048], at a multiple of 16 */
  const void* input; /* read: half [rows][4096 / cards], at a multiple of 16 */
  const void* matrix; /* read: half [2048][4096], at a multiple of 16 */
} links_qwen_share_heads_t;
DOORS_CHECK(sizeof(links_qwen_share_heads_t) == 72, "layout");
DOORS_CHECK(offsetof(links_qwen_share_heads_t, matrix) == 64, "layout");
int32_t links_qwen_share_heads(const links_qwen_share_heads_t* d, void* queue);

/* Multiply this card's rows of what four cards' heads made, all of it, with the whole output projection */
typedef struct links_qwen_own_heads_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 4..=4 */
  int32_t rows; /* 2048..=4096 */
  int32_t stripe; /* 512..=1024 */
  int32_t owned; /* 509..=1024 */
  void* state; /* read and written: u8 [256], at a multiple of 16 */
  void* mail0; /* read and written: u8 [768], at a multiple of 16 */
  void* mail1; /* read and written: u8 [768], at a multiple of 16 */
  void* mail2; /* read and written: u8 [768], at a multiple of 16 */
  void* mail3; /* read and written: u8 [768], at a multiple of 16 */
  const void* inner; /* read: half [stripe][4096], at a multiple of 16 */
  const void* matrix; /* read: half [2048][4096], at a multiple of 16 */
  void* share; /* written: half [owned][2048], at a multiple of 16 */
} links_qwen_own_heads_t;
DOORS_CHECK(sizeof(links_qwen_own_heads_t) == 88, "layout");
DOORS_CHECK(offsetof(links_qwen_own_heads_t, share) == 80, "layout");
int32_t links_qwen_own_heads(const links_qwen_own_heads_t* d, void* queue);

/* Hand every row's card this card's share of the experts, the shared one with it, as halves */
typedef struct links_qwen_share_experts_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 4..=4 */
  int32_t rows; /* 64..=4096 */
  int32_t stripe; /* 16..=1024 */
  void* state; /* read and written: u8 [256], at a multiple of 16 */
  void* share0; /* read and written: half [cards][stripe][2048], at a multiple of 16 */
  void* share1; /* read and written: half [cards][stripe][2048], at a multiple of 16 */
  void* share2; /* read and written: half [cards][stripe][2048], at a multiple of 16 */
  void* share3; /* read and written: half [cards][stripe][2048], at a multiple of 16 */
  const void* parts; /* read: half [rows][8][2048], at a multiple of 16. of experts qwen_rows */
  const void* middle; /* read: half [rows][512 / cards], at a multiple of 16 */
  const void* gain; /* read: f32 [rows], at a multiple of 4 */
  const void* down; /* read: half [2048][512], at a multiple of 16 */
} links_qwen_share_experts_t;
DOORS_CHECK(sizeof(links_qwen_share_experts_t) == 88, "layout");
DOORS_CHECK(offsetof(links_qwen_share_experts_t, down) == 80, "layout");
int32_t links_qwen_share_experts(const links_qwen_share_experts_t* d, void* queue);

/* Add the four cards' shares, or the one that is the whole, to a card's own rows, read their four streams and hand the finished rows to all cards */
typedef struct links_qwen_long_mix_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 4..=4 */
  int32_t given; /* 1..=4 */
  int32_t rows; /* 64..=4096 */
  int32_t stripe; /* 16..=1024 */
  int32_t owned; /* 14..=1024 */
  void* state; /* read and written: u8 [256], at a multiple of 16 */
  void* mail0; /* read and written: u8 [768], at a multiple of 16 */
  void* mail1; /* read and written: u8 [768], at a multiple of 16 */
  void* mail2; /* read and written: u8 [768], at a multiple of 16 */
  void* mail3; /* read and written: u8 [768], at a multiple of 16 */
  const void* share; /* read: half [given][stripe][2048], at a multiple of 16 */
  void* slim; /* read and written: half [owned][4][2048], at a multiple of 16. a sixteenth of the streams */
  const void* norm; /* read: half [4][2048], at a multiple of 16 */
  const void* down; /* read: half [256][8192], at a multiple of 16 */
  const void* up; /* read: half [8192][256], at a multiple of 16 */
  const void* block; /* read: half [4][8192], at a multiple of 16; may be missing */
  void* gains; /* read and written: f32 [owned][4], at a multiple of 4 */
  void* scratch; /* work space: f32 [owned][8192 + 256], at a multiple of 16 */
  void* hidden; /* written: half [owned][2048], at a multiple of 16 */
  void* peer0; /* written: half [owned][2048], at a multiple of 16 */
  void* peer1; /* written: half [owned][2048], at a multiple of 16 */
  void* peer2; /* written: half [owned][2048], at a multiple of 16 */
} links_qwen_long_mix_t;
DOORS_CHECK(sizeof(links_qwen_long_mix_t) == 160, "layout");
DOORS_CHECK(offsetof(links_qwen_long_mix_t, peer2) == 152, "layout");
int32_t links_qwen_long_mix(const links_qwen_long_mix_t* d, void* queue);

/* The same beside the first layer, whose programs work on the streams in FP32 */
typedef struct links_qwen_first_mix_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 4..=4 */
  int32_t given; /* 1..=4 */
  int32_t rows; /* 64..=4096 */
  int32_t stripe; /* 16..=1024 */
  int32_t owned; /* 14..=1024 */
  void* state; /* read and written: u8 [256], at a multiple of 16 */
  void* mail0; /* read and written: u8 [768], at a multiple of 16 */
  void* mail1; /* read and written: u8 [768], at a multiple of 16 */
  void* mail2; /* read and written: u8 [768], at a multiple of 16 */
  void* mail3; /* read and written: u8 [768], at a multiple of 16 */
  const void* share; /* read: half [given][stripe][2048], at a multiple of 16 */
  void* wide; /* read and written: f32 [owned][4][2048], at a multiple of 16 */
  void* slim; /* written: half [owned][4][2048], at a multiple of 16. a sixteenth of the streams, for qwen_long_mix */
  const void* norm; /* read: half [4][2048], at a multiple of 16 */
  const void* down; /* read: half [256][8192], at a multiple of 16 */
  const void* up; /* read: half [8192][256], at a multiple of 16 */
  const void* block; /* read: half [4][8192], at a multiple of 16 */
  void* gains; /* read and written: f32 [owned][4], at a multiple of 4 */
  void* scratch; /* work space: f32 [owned][8192 + 256], at a multiple of 16 */
  void* hidden; /* written: half [owned][2048], at a multiple of 16 */
  void* peer0; /* written: half [owned][2048], at a multiple of 16 */
  void* peer1; /* written: half [owned][2048], at a multiple of 16 */
  void* peer2; /* written: half [owned][2048], at a multiple of 16 */
} links_qwen_first_mix_t;
DOORS_CHECK(sizeof(links_qwen_first_mix_t) == 168, "layout");
DOORS_CHECK(offsetof(links_qwen_first_mix_t, peer2) == 160, "layout");
int32_t links_qwen_first_mix(const links_qwen_first_mix_t* d, void* queue);

/* QPN8 on local recurrent heads with the two FP16 gates */
typedef struct links_qwen_delta_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 2..=4 */
  int32_t rows; /* 1..=4096 */
  const void* hidden; /* read: half [rows][2048], at a multiple of 16 */
  const void* matrix; /* read: u8 [12288][2080], at a multiple of 16 */
  const void* ba; /* read: half [64][2048], at a multiple of 16 */
  void* projected; /* written: half [rows][12352 / cards], at a multiple of 16 */
} links_qwen_delta_t;
DOORS_CHECK(sizeof(links_qwen_delta_t) == 48, "layout");
DOORS_CHECK(offsetof(links_qwen_delta_t, projected) == 40, "layout");
int32_t links_qwen_delta(const links_qwen_delta_t* d, void* queue);

/* QPN8 to local indexed heads, one KV pair and the replicated index */
typedef struct links_qwen_indexed_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 2..=4 */
  int32_t rows; /* 1..=4096 */
  const void* hidden; /* read: half [rows][2048], at a multiple of 16 */
  const void* matrix; /* read: u8 [9856][2080], at a multiple of 16 */
  void* projected; /* written: half [rows][(8192 / cards) + 1152], at a multiple of 16 */
} links_qwen_indexed_t;
DOORS_CHECK(sizeof(links_qwen_indexed_t) == 40, "layout");
DOORS_CHECK(offsetof(links_qwen_indexed_t, projected) == 32, "layout");
int32_t links_qwen_indexed(const links_qwen_indexed_t* d, void* queue);

/* Project the local head columns and post FP32 contributions without rounding */
typedef struct links_qwen_packed_out_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 2..=4 */
  int32_t most; /* 1..=32768 */
  int32_t columns; /* 1024..=1024 */
  void* state; /* read and written: u8 [256], at a multiple of 16 */
  void* mail0; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16 */
  void* mail1; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16 */
  void* mail2; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing */
  void* mail3; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing */
  int32_t rows; /* 1..=4096 */
  const void* input; /* read: half [rows][4096 / cards], at a multiple of 16 */
  const void* matrix; /* read: u8 [2048][4160], at a multiple of 16 */
} links_qwen_packed_out_t;
DOORS_CHECK(sizeof(links_qwen_packed_out_t) == 80, "layout");
DOORS_CHECK(offsetof(links_qwen_packed_out_t, matrix) == 72, "layout");
int32_t links_qwen_packed_out(const links_qwen_packed_out_t* d, void* queue);

/* Compare the exact rescored shortlist winner of each rank */
typedef struct links_qwen_pick_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 2..=4 */
  int32_t most; /* 1..=32768 */
  int32_t columns; /* 1024..=1024 */
  void* state; /* read and written: u8 [256], at a multiple of 16 */
  void* mail0; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16 */
  void* mail1; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16 */
  void* mail2; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing */
  void* mail3; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing */
  int32_t rows; /* 1..=8 */
  const void* scores; /* read: f32 [rows], at a multiple of 4 */
  const void* local; /* read: i32 [rows], at a multiple of 4 */
  void* best; /* written: i32 [rows], at a multiple of 4 */
} links_qwen_pick_t;
DOORS_CHECK(sizeof(links_qwen_pick_t) == 88, "layout");
DOORS_CHECK(offsetof(links_qwen_pick_t, best) == 80, "layout");
int32_t links_qwen_pick(const links_qwen_pick_t* d, void* queue);

/* Share hidden rows after all ranks have consumed the full lexical input */
typedef struct links_qwen_lexical_gather_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 2..=4 */
  int32_t most; /* 1..=32768 */
  int32_t columns; /* 1024..=1024 */
  void* state; /* read and written: u8 [256], at a multiple of 16 */
  void* mail0; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16 */
  void* mail1; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16 */
  void* mail2; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing */
  void* mail3; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing */
  int32_t rows; /* 512..=4096 */
  void* hidden; /* read and written: half [rows][2048], at a multiple of 16 */
  void* peer0; /* written: half [rows][2048], at a multiple of 16 */
  void* peer1; /* written: half [rows][2048], at a multiple of 16; may be missing */
  void* peer2; /* written: half [rows][2048], at a multiple of 16; may be missing */
} links_qwen_lexical_gather_t;
DOORS_CHECK(sizeof(links_qwen_lexical_gather_t) == 96, "layout");
DOORS_CHECK(offsetof(links_qwen_lexical_gather_t, peer2) == 88, "layout");
int32_t links_qwen_lexical_gather(const links_qwen_lexical_gather_t* d, void* queue);

/* Exchange Qwen4's sixteen best per vocabulary slice, lower ID wins ties */
typedef struct links_qwen_rank_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 2..=4 */
  int32_t stride; /* 16..=1073741824 */
  void* box0; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box1; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box2; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing */
  void* box3; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing */
  int32_t rows; /* 1..=112 */
  const void* logits; /* read: half [rows][248320 / cards], at a multiple of 16 */
  void* partial; /* work space: u64 [rows][8][16], at a multiple of 8 */
  void* ids; /* written: i32 [rows][16], at a multiple of 4 */
  void* scores; /* written: f32 [rows][16], at a multiple of 4 */
} links_qwen_rank_t;
DOORS_CHECK(sizeof(links_qwen_rank_t) == 88, "layout");
DOORS_CHECK(offsetof(links_qwen_rank_t, scores) == 80, "layout");
int32_t links_qwen_rank(const links_qwen_rank_t* d, void* queue);

/* Project Qwen4 draft rows directly into the peer banks and gather ordered stripes */
typedef struct links_qwen_project_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 2..=4 */
  int32_t stride; /* 16..=1073741824 */
  void* box0; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box1; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box2; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing */
  void* box3; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing */
  int32_t rows; /* 2..=16 */
  int32_t width; /* 2048..=6144 */
  int32_t columns; /* 512..=6144 */
  int32_t pieces; /* 4..=160 */
  int32_t stripe; /* 256..=3072 */
  const void* order; /* read: i32 [pieces], at a multiple of 4 */
  const void* input; /* read: half [rows][width], at a multiple of 16 */
  const void* matrix; /* read: half [columns][width], at a multiple of 16 */
  void* local; /* work space: half [rows][columns], at a multiple of 16 */
  void* output; /* written: half [pieces][stripe], at a multiple of 16 */
} links_qwen_project_t;
DOORS_CHECK(sizeof(links_qwen_project_t) == 112, "layout");
DOORS_CHECK(offsetof(links_qwen_project_t, output) == 104, "layout");
int32_t links_qwen_project(const links_qwen_project_t* d, void* queue);

/* Fold lag factors, queries and normalizations for a residual mix */
typedef struct links_ink_mix_t {
  int32_t asks; /* 1..=3 */
  const void* taps; /* read: f32 [4][4608], at a multiple of 4 */
  const void* query; /* read: f32 [asks][4608], at a multiple of 4 */
  const void* gain; /* read: f32 [asks][4608], at a multiple of 4 */
  void* table; /* written: u8 [36864 * (2 + asks)], at a multiple of 16 */
} links_ink_mix_t;
DOORS_CHECK(sizeof(links_ink_mix_t) == 40, "layout");
DOORS_CHECK(offsetof(links_ink_mix_t, table) == 32, "layout");
int32_t links_ink_mix(const links_ink_mix_t* d, void* queue);

/* Settle the four expert contributions at layer 16 and mix the next three inputs */
typedef struct links_ink_exit_16_t {
  int32_t card; /* 0..=3 */
  int32_t slots; /* 1..=8 */
  uint64_t slot_bytes; /* 0..=34359738368 */
  uint64_t limit; /* 1..=5500000000 */
  void* head; /* read and written: i32 [16], at a multiple of 16 */
  void* mail; /* read and written: half [4][8][4608], at a multiple of 16 */
  void* part; /* read and written: half [8][4608], at a multiple of 16 */
  const void* table; /* read: u8 [184320], at a multiple of 16 */
  const void* before; /* read: half [3][4608], at a multiple of 16 */
  void* history; /* read and written: u8 [((slots - 1) * slot_bytes) + 294912], at a multiple of 16 */
  void* partial; /* read and written: f32 [8][4608], at a multiple of 16 */
  const void* blocks; /* read: half [8][8][4608], at a multiple of 16 */
  const void* scores; /* read: f32 [3][8][8], at a multiple of 4 */
  void* x; /* written: half [3][8][4608], at a multiple of 16 */
  void* tap; /* written: half [8][4608], at a multiple of 16 */
  const void* next_table; /* read: u8 [110592], at a multiple of 16 */
  void* next_scores; /* written: f32 [8][8], at a multiple of 4 */
  void* meet; /* read and written: u8 [166272], at a multiple of 16 */
  void* status; /* read and written: u32 [1], at a multiple of 4 */
} links_ink_exit_16_t;
DOORS_CHECK(sizeof(links_ink_exit_16_t) == 144, "layout");
DOORS_CHECK(offsetof(links_ink_exit_16_t, status) == 136, "layout");
int32_t links_ink_exit_16(const links_ink_exit_16_t* d, void* queue);

/* Settle the four expert contributions at layer 32 and mix the next local input */
typedef struct links_ink_exit_32_t {
  int32_t card; /* 0..=3 */
  int32_t slots; /* 1..=8 */
  uint64_t slot_bytes; /* 0..=34359738368 */
  uint64_t limit; /* 1..=5500000000 */
  void* head; /* read and written: i32 [16], at a multiple of 16 */
  void* mail; /* read and written: half [4][8][4608], at a multiple of 16 */
  void* part; /* read and written: half [8][4608], at a multiple of 16 */
  const void* table; /* read: u8 [110592], at a multiple of 16 */
  const void* before; /* read: half [3][4608], at a multiple of 16 */
  void* history; /* read and written: u8 [((slots - 1) * slot_bytes) + 294912], at a multiple of 16 */
  void* partial; /* read and written: f32 [8][4608], at a multiple of 16 */
  const void* blocks; /* read: half [8][8][4608], at a multiple of 16 */
  const void* scores; /* read: f32 [1][8][8], at a multiple of 4 */
  void* x; /* written: half [1][8][4608], at a multiple of 16 */
  const void* next_table; /* read: u8 [110592], at a multiple of 16 */
  void* next_scores; /* written: f32 [8][8], at a multiple of 4 */
  void* meet; /* read and written: u8 [166272], at a multiple of 16 */
  void* status; /* read and written: u32 [1], at a multiple of 4 */
} links_ink_exit_32_t;
DOORS_CHECK(sizeof(links_ink_exit_32_t) == 136, "layout");
DOORS_CHECK(offsetof(links_ink_exit_32_t, status) == 128, "layout");
int32_t links_ink_exit_32(const links_ink_exit_32_t* d, void* queue);

/* Settle the four expert contributions at layer 47 and mix the next head input */
typedef struct links_ink_exit_47_t {
  int32_t card; /* 0..=3 */
  int32_t slots; /* 1..=8 */
  uint64_t slot_bytes; /* 0..=34359738368 */
  uint64_t limit; /* 1..=5500000000 */
  void* head; /* read and written: i32 [16], at a multiple of 16 */
  void* mail; /* read and written: half [4][8][4608], at a multiple of 16 */
  void* part; /* read and written: half [8][4608], at a multiple of 16 */
  const void* table; /* read: u8 [110592], at a multiple of 16 */
  const void* before; /* read: half [3][4608], at a multiple of 16 */
  void* history; /* read and written: u8 [((slots - 1) * slot_bytes) + 294912], at a multiple of 16 */
  void* partial; /* read and written: f32 [8][4608], at a multiple of 16 */
  const void* blocks; /* read: half [8][8][4608], at a multiple of 16 */
  const void* scores; /* read: f32 [1][8][8], at a multiple of 4 */
  void* x; /* written: half [1][8][4608], at a multiple of 16 */
  void* meet; /* read and written: u8 [166272], at a multiple of 16 */
  void* status; /* read and written: u32 [1], at a multiple of 4 */
} links_ink_exit_47_t;
DOORS_CHECK(sizeof(links_ink_exit_47_t) == 120, "layout");
DOORS_CHECK(offsetof(links_ink_exit_47_t, status) == 112, "layout");
int32_t links_ink_exit_47(const links_ink_exit_47_t* d, void* queue);

/* Send fp12 O or down and take the same mail and norms as sandwich */
typedef struct links_twelve_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 2..=4 */
  int32_t most; /* 1..=4096 */
  void* state; /* read and written: u8 [256], at a multiple of 16 */
  void* mail0; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16 */
  void* mail1; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16 */
  void* mail2; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing */
  void* mail3; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing */
  int32_t rows; /* 1..=80 */
  int32_t width; /* 1024..=9984 */
  int32_t columns; /* 6656..=6656 */
  int32_t parts; /* 4..=16 */
  float factor;
  int32_t eight; /* 0..=1 */
  const void* codes; /* read: u8 [columns][(width * (96 - (31 * eight))) / 64], at a multiple of 16 */
  const void* input; /* read: half [rows][width], at a multiple of 16 */
  float post_eps;
  float next_eps;
  int32_t next_gemma;
  void* hidden; /* written: half [rows][columns], at a multiple of 16 */
  void* past; /* read and written: half [rows][columns], at a multiple of 16 */
  const void* post; /* read: half [columns], at a multiple of 16 */
  const void* next; /* read: half [columns], at a multiple of 16 */
} links_twelve_t;
DOORS_CHECK(sizeof(links_twelve_t) == 144, "layout");
DOORS_CHECK(offsetof(links_twelve_t, next) == 136, "layout");
int32_t links_twelve(const links_twelve_t* d, void* queue);

/* Muse attend with full attention in Ink slabs of eight places */
typedef struct links_attend_eight_t {
  int32_t rows; /* 1..=64 */
  int32_t chats; /* 1..=64 */
  int32_t tables; /* 1..=256 */
  int32_t heads; /* 8..=16 */
  int32_t slots; /* 16..=67108848 */
  int32_t pages; /* 1..=8388608 */
  int32_t reach; /* 0..=134217728 */
  float eps;
  float scale;
  const void* starts; /* read: i32 [chats + 1], at a multiple of 4; may be missing */
  const void* length; /* read: i32 [chats], at a multiple of 4 */
  const void* whose; /* read: i32 [chats], at a multiple of 4; may be missing */
  const void* positions; /* read: i32 [rows], at a multiple of 4; may be missing */
  const void* places; /* read: i32 [rows], at a multiple of 4 */
  const void* table; /* read: i32 [tables][pages], at a multiple of 4 */
  const void* family; /* read: i32 [rows], at a multiple of 4 */
  const void* angles; /* read: f32 [reach][128], at a multiple of 16; may be missing */
  const void* gate; /* read: half [rows][heads][128], at a multiple of 16 */
  const void* k; /* read: half [rows][128], at a multiple of 16 */
  const void* v; /* read: half [rows][128], at a multiple of 16 */
  void* q; /* read and written: half [rows][heads][128], at a multiple of 16 */
  void* keys; /* read and written: u8 [slots][144], at a multiple of 16 */
  void* values; /* read and written: u8 [slots][144], at a multiple of 16 */
  void* sums; /* work space: f32 [rows][heads][40][67], at a multiple of 16 */
  void* output; /* written: half [rows][heads][128], at a multiple of 16 */
  int32_t soon_width; /* 0..=32768 */
  const void* soon_codes; /* read: u4 [6656][soon_width], at a multiple of 16; may be missing */
  const void* soon_scales; /* read: u8 [6656][soon_width / 16], at a multiple of 16; may be missing */
} links_attend_eight_t;
DOORS_CHECK(sizeof(links_attend_eight_t) == 192, "layout");
DOORS_CHECK(offsetof(links_attend_eight_t, soon_scales) == 184, "layout");
int32_t links_attend_eight(const links_attend_eight_t* d, void* queue);

#undef DOORS_CHECK
#ifdef __cplusplus
}
#endif
