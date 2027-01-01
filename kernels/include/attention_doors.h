/* made by doors-make from kernels/attention/doors.def. Do not change it here. */
#pragma once
#include <stddef.h>
#include <stdint.h>

/* The library gives this number back from attention_doors(): the engine refuses one that was built for other doors. */
#define ATTENTION_DOORS 0xdc707fa1f3fd6206ull

#ifdef __cplusplus
extern "C" {
#define DOORS_CHECK static_assert
#else
#define DOORS_CHECK _Static_assert
#endif

uint64_t attention_doors(void);
/* What must be ready once a card, before anything waits. 0 is good. */
int32_t attention_open(void* queue);
/* Why the last call of this thread was not good. */
const char* attention_why(void);

/* One chat, 1 to 8 rows: norm and RoPE of Q and K, K and V to their slots, attention over the last 2,048 rows, gate. One program */
typedef struct attention_round_window_t {
  int32_t rows; /* 1..=8 */
  int32_t heads; /* 8..=32. of Q: 8 or 16 over one head of K and V, 32 over two */
  int32_t kv_heads; /* 1..=2 */
  int32_t slots; /* 16..=67108848. rows that keys and values have room for */
  int32_t pages; /* 1..=8388608. entries of the page table */
  int32_t reach; /* 1..=134217728. positions that angles has */
  float eps;
  float scale; /* of the scores, before the softmax */
  const void* length; /* read: i32 [1], at a multiple of 4. rows of the chat, those of this round among them */
  const void* positions; /* read: i32 [rows], at a multiple of 4 */
  const void* places; /* read: i32 [rows], at a multiple of 4. the slot for K and V of each row; -1: they are not kept */
  const void* table; /* read: i32 [pages], at a multiple of 4. page of the chat -> page of keys and values */
  const void* family; /* read: i32 [rows], at a multiple of 4. bits 0 to 7: the rows of this round that a row sees, itself among them; from bit 8 on: how many of the round stand before it. A chain: (2 << r) - 1 + (r << 8) */
  const void* angles; /* read: f32 [reach][128], at a multiple of 16. 64 cosines, 64 sines */
  const void* gate; /* read: half [rows][heads][128], at a multiple of 16 */
  const void* k; /* read: half [rows][kv_heads][128], at a multiple of 16 */
  const void* v; /* read: half [rows][kv_heads][128], at a multiple of 16 */
  void* q; /* read and written: half [rows][heads][128], at a multiple of 16. normed and turned where it lies */
  void* keys; /* read and written: half [slots][kv_heads][128], at a multiple of 16 */
  void* values; /* read and written: half [slots][kv_heads][128], at a multiple of 16 */
  void* sums; /* work space: f32 [rows][85760], at a multiple of 16 */
  void* output; /* written: half [rows][heads][128], at a multiple of 16 */
} attention_round_window_t;
DOORS_CHECK(sizeof(attention_round_window_t) == 144, "layout");
DOORS_CHECK(offsetof(attention_round_window_t, output) == 136, "layout");
int32_t attention_round_window(const attention_round_window_t* d, void* queue);

/* One chat, 1 to 8 rows: norm of Q and K, K and V to their slots, attention over the whole chat, gate. One program */
typedef struct attention_round_all_t {
  int32_t rows; /* 1..=8 */
  int32_t heads; /* 8..=32. of Q: 8 or 16 over one head of K and V, 32 over two */
  int32_t kv_heads; /* 1..=2 */
  int32_t slots; /* 16..=67108848. rows that keys and values have room for */
  int32_t pages; /* 1..=8388608. entries of the page table */
  float eps;
  float scale; /* of the scores, before the softmax */
  const void* length; /* read: i32 [1], at a multiple of 4. rows of the chat, those of this round among them */
  const void* places; /* read: i32 [rows], at a multiple of 4. the slot for K and V of each row; -1: they are not kept */
  const void* table; /* read: i32 [pages], at a multiple of 4. page of the chat -> page of keys and values */
  const void* family; /* read: i32 [rows], at a multiple of 4. as in round_window */
  const void* gate; /* read: half [rows][heads][128], at a multiple of 16 */
  const void* k; /* read: half [rows][kv_heads][128], at a multiple of 16 */
  const void* v; /* read: half [rows][kv_heads][128], at a multiple of 16 */
  void* q; /* read and written: half [rows][heads][128], at a multiple of 16. normed where it lies */
  void* keys; /* read and written: half [slots][kv_heads][128], at a multiple of 16 */
  void* values; /* read and written: half [slots][kv_heads][128], at a multiple of 16 */
  void* sums; /* work space: f32 [rows][85760], at a multiple of 16 */
  void* output; /* written: half [rows][heads][128], at a multiple of 16 */
} attention_round_all_t;
DOORS_CHECK(sizeof(attention_round_all_t) == 128, "layout");
DOORS_CHECK(offsetof(attention_round_all_t, output) == 120, "layout");
int32_t attention_round_all(const attention_round_all_t* d, void* queue);

/* Rounds of several chats, 1 to 8 rows of each: what round_window does for one, with the same bits for every row. Three programs */
typedef struct attention_rounds_window_t {
  int32_t rows; /* 1..=64. of all chats together */
  int32_t chats; /* 1..=64. entries: a chat with 1 to 8 of its rows, or with none */
  int32_t tables; /* 1..=256. lines of the page tables */
  int32_t heads; /* 8..=32. of Q: 8 or 16 over one head of K and V, 32 over two */
  int32_t kv_heads; /* 1..=2 */
  int32_t slots; /* 16..=67108848 */
  int32_t pages; /* 1..=8388608. entries of each chat's page table */
  int32_t reach; /* 1..=134217728. positions that angles has */
  float eps;
  float scale;
  const void* starts; /* read: i32 [chats + 1], at a multiple of 4. a chat's first row in this round, no more than 8 before the next chat's; the last number is `rows` */
  const void* length; /* read: i32 [chats], at a multiple of 4. rows of each entry's chat up to its last row here */
  const void* whose; /* read: i32 [chats], at a multiple of 4. each entry's line in `table` */
  const void* positions; /* read: i32 [rows], at a multiple of 4 */
  const void* places; /* read: i32 [rows], at a multiple of 4. the slot for K and V of each row; -1: they are not kept */
  const void* table; /* read: i32 [tables][pages], at a multiple of 4. page of the chat -> page of keys and values */
  const void* family; /* read: i32 [rows], at a multiple of 4. as in round_window; bit 0 is the chat's first row */
  const void* angles; /* read: f32 [reach][128], at a multiple of 16 */
  const void* gate; /* read: half [rows][heads][128], at a multiple of 16 */
  const void* k; /* read: half [rows][kv_heads][128], at a multiple of 16 */
  const void* v; /* read: half [rows][kv_heads][128], at a multiple of 16 */
  void* q; /* read and written: half [rows][heads][128], at a multiple of 16 */
  void* keys; /* read and written: half [slots][kv_heads][128], at a multiple of 16 */
  void* values; /* read and written: half [slots][kv_heads][128], at a multiple of 16 */
  void* sums; /* work space: f32 [rows][85760], at a multiple of 16 */
  void* output; /* written: half [rows][heads][128], at a multiple of 16 */
} attention_rounds_window_t;
DOORS_CHECK(sizeof(attention_rounds_window_t) == 168, "layout");
DOORS_CHECK(offsetof(attention_rounds_window_t, output) == 160, "layout");
int32_t attention_rounds_window(const attention_rounds_window_t* d, void* queue);

/* Rounds of several chats, 1 to 8 rows of each: what round_all does for one, with the same bits for every row. Three programs */
typedef struct attention_rounds_all_t {
  int32_t rows; /* 1..=64. of all chats together */
  int32_t chats; /* 1..=64. entries: a chat with 1 to 8 of its rows, or with none */
  int32_t tables; /* 1..=256. lines of the page tables */
  int32_t heads; /* 8..=32. of Q: 8 or 16 over one head of K and V, 32 over two */
  int32_t kv_heads; /* 1..=2 */
  int32_t slots; /* 16..=67108848 */
  int32_t pages; /* 1..=8388608. entries of each chat's page table */
  float eps;
  float scale;
  const void* starts; /* read: i32 [chats + 1], at a multiple of 4. a chat's first row in this round, no more than 8 before the next chat's; the last number is `rows` */
  const void* length; /* read: i32 [chats], at a multiple of 4. rows of each entry's chat up to its last row here */
  const void* whose; /* read: i32 [chats], at a multiple of 4. each entry's line in `table` */
  const void* places; /* read: i32 [rows], at a multiple of 4. the slot for K and V of each row; -1: they are not kept */
  const void* table; /* read: i32 [tables][pages], at a multiple of 4. page of the chat -> page of keys and values */
  const void* family; /* read: i32 [rows], at a multiple of 4. as in round_window; bit 0 is the chat's first row */
  const void* gate; /* read: half [rows][heads][128], at a multiple of 16 */
  const void* k; /* read: half [rows][kv_heads][128], at a multiple of 16 */
  const void* v; /* read: half [rows][kv_heads][128], at a multiple of 16 */
  void* q; /* read and written: half [rows][heads][128], at a multiple of 16 */
  void* keys; /* read and written: half [slots][kv_heads][128], at a multiple of 16 */
  void* values; /* read and written: half [slots][kv_heads][128], at a multiple of 16 */
  void* sums; /* work space: f32 [rows][85760], at a multiple of 16 */
  void* output; /* written: half [rows][heads][128], at a multiple of 16 */
} attention_rounds_all_t;
DOORS_CHECK(sizeof(attention_rounds_all_t) == 152, "layout");
DOORS_CHECK(offsetof(attention_rounds_all_t, output) == 144, "layout");
int32_t attention_rounds_all(const attention_rounds_all_t* d, void* queue);

/* K and V of many rows to their slots, K normed and turned */
typedef struct attention_keep_window_t {
  int32_t rows; /* 1..=16384 */
  int32_t kv_heads; /* 1..=2 */
  int32_t slots; /* 16..=67108848 */
  int32_t reach; /* 1..=134217728. positions that angles has */
  float eps;
  const void* positions; /* read: i32 [rows], at a multiple of 4 */
  const void* places; /* read: i32 [rows], at a multiple of 4. the slot of each row; -1: it is not kept */
  const void* angles; /* read: f32 [reach][128], at a multiple of 16. 64 cosines, 64 sines */
  const void* k; /* read: half [rows][kv_heads][128], at a multiple of 16 */
  const void* v; /* read: half [rows][kv_heads][128], at a multiple of 16 */
  void* keys; /* read and written: half [slots][kv_heads][128], at a multiple of 16 */
  void* values; /* read and written: half [slots][kv_heads][128], at a multiple of 16 */
} attention_keep_window_t;
DOORS_CHECK(sizeof(attention_keep_window_t) == 80, "layout");
DOORS_CHECK(offsetof(attention_keep_window_t, values) == 72, "layout");
int32_t attention_keep_window(const attention_keep_window_t* d, void* queue);

/* K and V of many rows to their slots, K normed */
typedef struct attention_keep_all_t {
  int32_t rows; /* 1..=16384 */
  int32_t kv_heads; /* 1..=2 */
  int32_t slots; /* 16..=67108848 */
  float eps;
  const void* places; /* read: i32 [rows], at a multiple of 4. the slot of each row; -1: it is not kept */
  const void* k; /* read: half [rows][kv_heads][128], at a multiple of 16 */
  const void* v; /* read: half [rows][kv_heads][128], at a multiple of 16 */
  void* keys; /* read and written: half [slots][kv_heads][128], at a multiple of 16 */
  void* values; /* read and written: half [slots][kv_heads][128], at a multiple of 16 */
} attention_keep_all_t;
DOORS_CHECK(sizeof(attention_keep_all_t) == 56, "layout");
DOORS_CHECK(offsetof(attention_keep_all_t, values) == 48, "layout");
int32_t attention_keep_all(const attention_keep_all_t* d, void* queue);

/* The last rows of one chat: norm and RoPE of Q, attention over the 2,048 rows up to each, gate */
typedef struct attention_prompt_window_t {
  int32_t rows; /* 1..=16384 */
  int32_t heads; /* 8..=32. of Q: 8 or 16 for each head of K and V */
  int32_t kv_heads; /* 1..=2 */
  int32_t slots; /* 16..=67108848 */
  int32_t pages; /* 1..=8388608. entries of the page table */
  int32_t reach; /* 1..=134217728. positions that angles has */
  int32_t expected; /* 1..=134217728. rows that the chat has, as far as is known: only the time hangs on it */
  float eps;
  float scale; /* of the scores, before the softmax */
  const void* length; /* read: i32 [1], at a multiple of 4. rows of the chat, those of this pass among them */
  const void* positions; /* read: i32 [rows], at a multiple of 4 */
  const void* table; /* read: i32 [pages], at a multiple of 4. page of the chat -> page of keys and values */
  const void* angles; /* read: f32 [reach][128], at a multiple of 16 */
  const void* q; /* read: half [rows][heads][128], at a multiple of 16 */
  const void* gate; /* read: half [rows][heads][128], at a multiple of 16 */
  const void* keys; /* read: half [slots][kv_heads][128], at a multiple of 16 */
  const void* values; /* read: half [slots][kv_heads][128], at a multiple of 16 */
  void* sums; /* work space: f32 [320][16640], at a multiple of 16. 21 MB, however many rows */
  void* output; /* written: half [rows][heads][128], at a multiple of 16 */
} attention_prompt_window_t;
DOORS_CHECK(sizeof(attention_prompt_window_t) == 120, "layout");
DOORS_CHECK(offsetof(attention_prompt_window_t, output) == 112, "layout");
int32_t attention_prompt_window(const attention_prompt_window_t* d, void* queue);

/* The last rows of one chat: norm of Q, attention over all rows up to each, gate */
typedef struct attention_prompt_all_t {
  int32_t rows; /* 1..=16384 */
  int32_t heads; /* 8..=32. of Q: 8 or 16 for each head of K and V */
  int32_t kv_heads; /* 1..=2 */
  int32_t slots; /* 16..=67108848 */
  int32_t pages; /* 1..=8388608 */
  int32_t expected; /* 1..=134217728. rows that the chat has, as far as is known: only the time hangs on it */
  float eps;
  float scale;
  const void* length; /* read: i32 [1], at a multiple of 4. rows of the chat, those of this pass among them */
  const void* table; /* read: i32 [pages], at a multiple of 4. page of the chat -> page of keys and values */
  const void* q; /* read: half [rows][heads][128], at a multiple of 16 */
  const void* gate; /* read: half [rows][heads][128], at a multiple of 16 */
  const void* keys; /* read: half [slots][kv_heads][128], at a multiple of 16 */
  const void* values; /* read: half [slots][kv_heads][128], at a multiple of 16 */
  void* sums; /* work space: f32 [320][16640], at a multiple of 16. 21 MB, however many rows */
  void* output; /* written: half [rows][heads][128], at a multiple of 16 */
} attention_prompt_all_t;
DOORS_CHECK(sizeof(attention_prompt_all_t) == 96, "layout");
DOORS_CHECK(offsetof(attention_prompt_all_t, output) == 88, "layout");
int32_t attention_prompt_all(const attention_prompt_all_t* d, void* queue);

/* Causal QSA on 16-row physical pages and four-row logical groups */
typedef struct attention_indexed_t {
  int32_t rows; /* 1..=4096 */
  int32_t keep; /* 1..=8. rows at up to 8, one final boundary for longer reads */
  int32_t pages; /* 1..=65536. entries in logical page table */
  int32_t slots; /* 16..=1048576. physical rows, multiple of 16 */
  const void* first; /* read: i32 [1], at a multiple of 4. absolute position of row 0 */
  const void* places; /* read: i32 [rows], at a multiple of 4. physical row, -1 read only, -2 warmup (zero outputs, no cache access) */
  const void* table; /* read: i32 [pages], at a multiple of 4. position p -> table[p/16]*16+p%16 */
  const void* projected; /* read: half [rows][9856], at a multiple of 16. 16*(Q256,gate256), K512, V512, index Q512, index K128 */
  const void* qnorm; /* read: half [256], at a multiple of 16 */
  const void* knorm; /* read: half [256], at a multiple of 16 */
  const void* iqnorm; /* read: half [128], at a multiple of 16 */
  const void* iknorm; /* read: half [128], at a multiple of 16 */
  const void* angles; /* read: f32 [rows][2][64], at a multiple of 4. row then group start, each cos[32],sin[32] */
  const void* past; /* read: half [3][128], at a multiple of 16. first (first % 4) raw index keys, zero rest */
  void* history; /* written: half [keep][3][128], at a multiple of 16. update per row, reset on complete group */
  void* keys; /* read and written: half [slots][2][256], at a multiple of 16 */
  void* values; /* read and written: half [slots][2][256], at a multiple of 16 */
  void* index; /* read and written: half [slots / 4][128], at a multiple of 16. write only on completion, physical row / 4 */
  void* scores; /* work space: f32 [rows][slots / 4], at a multiple of 4 */
  void* chosen; /* work space: i32 [rows][512], at a multiple of 4 */
  void* sums; /* work space: f32 [rows][4608], at a multiple of 4. normalized Q and index queries */
  void* output; /* written: half [rows][16][256], at a multiple of 16 */
} attention_indexed_t;
DOORS_CHECK(sizeof(attention_indexed_t) == 160, "layout");
DOORS_CHECK(offsetof(attention_indexed_t, output) == 152, "layout");
int32_t attention_indexed(const attention_indexed_t* d, void* queue);

/* Write paged MQA and index keys and prepare the index queries */
typedef struct attention_index_keys_t {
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
  void* cache; /* read and written: half [slots][640], at a multiple of 16. K256 V256 normalized index K128 */
} attention_index_keys_t;
DOORS_CHECK(sizeof(attention_index_keys_t) == 88, "layout");
DOORS_CHECK(offsetof(attention_index_keys_t, cache) == 80, "layout");
int32_t attention_index_keys(const attention_index_keys_t* d, void* queue);

/* Nano TP4 prompt index and paired attention on replicated FP16 pages */
typedef struct attention_nano_read_t {
  int32_t rows; /* 65..=4096 */
  int32_t pages; /* 1..=65536 */
  int32_t slots; /* 16..=1048576 */
  int32_t chats; /* 1..=24 */
  const void* where_at; /* read: i32 [rows][2], at a multiple of 4 */
  const void* table; /* read: i32 [chats][pages], at a multiple of 4 */
  const void* q; /* read: half [rows][4][256], at a multiple of 16 */
  const void* iq; /* read: half [rows][4][128], at a multiple of 16 */
  const void* raw; /* read: half [rows][132], at a multiple of 16 */
  const void* cache; /* read: half [slots][640], at a multiple of 16 */
  void* picked; /* work space: i32 [rows][2048], at a multiple of 4 */
  void* scores; /* work space: f32 [rows][2048], at a multiple of 4 */
  void* scratch; /* work space: i32 [rows][5120], at a multiple of 4. score workspace then packed physical positions and row masks */
  void* output; /* written: half [rows][4][256], at a multiple of 16 */
} attention_nano_read_t;
DOORS_CHECK(sizeof(attention_nano_read_t) == 96, "layout");
DOORS_CHECK(offsetof(attention_nano_read_t, output) == 88, "layout");
int32_t attention_nano_read(const attention_nano_read_t* d, void* queue);

/* TP4 prompt index keys and weights, projected by row and gathered */
typedef struct attention_nano_read_raw_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 4..=4 */
  int32_t stride; /* 16..=1073741824 */
  void* box0; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box1; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box2; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box3; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  int32_t rows; /* 65..=4096 */
  const void* input; /* read: half [rows][3072], at a multiple of 16 */
  const void* matrix; /* read: half [132][3072], at a multiple of 16 */
  void* output; /* written: half [rows][132], at a multiple of 16 */
} attention_nano_read_raw_t;
DOORS_CHECK(sizeof(attention_nano_read_raw_t) == 80, "layout");
DOORS_CHECK(offsetof(attention_nano_read_raw_t, output) == 72, "layout");
int32_t attention_nano_read_raw(const attention_nano_read_raw_t* d, void* queue);

/* Share exact prompt index positions among the four attention ranks */
typedef struct attention_nano_read_tp_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 4..=4 */
  int32_t stride; /* 16..=1073741824 */
  void* box0; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box1; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box2; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box3; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  int32_t rows; /* 65..=4096 */
  int32_t pages; /* 1..=65536 */
  int32_t slots; /* 16..=1048576 */
  int32_t chats; /* 1..=24 */
  const void* where_at; /* read: i32 [rows][2], at a multiple of 4 */
  const void* table; /* read: i32 [chats][pages], at a multiple of 4 */
  const void* q; /* read: half [rows][4][256], at a multiple of 16 */
  const void* iq; /* read: half [rows][4][128], at a multiple of 16 */
  const void* raw; /* read: half [rows][132], at a multiple of 16 */
  const void* cache; /* read: half [slots][640], at a multiple of 16 */
  void* picked; /* work space: i32 [rows][2048], at a multiple of 4 */
  void* scores; /* work space: f32 [rows][2048], at a multiple of 4 */
  void* scratch; /* work space: i32 [rows][5120], at a multiple of 4. score workspace then packed physical positions and row masks */
  void* output; /* written: half [rows][4][256], at a multiple of 16 */
} attention_nano_read_tp_t;
DOORS_CHECK(sizeof(attention_nano_read_tp_t) == 144, "layout");
DOORS_CHECK(offsetof(attention_nano_read_tp_t, output) == 136, "layout");
int32_t attention_nano_read_tp(const attention_nano_read_tp_t* d, void* queue);

/* Exact picks for rows rank, rank + 4, ... in a Nano pass */
typedef struct attention_nano_read_rank_t {
  int32_t rank; /* 0..=3 */
  int32_t rows; /* 512..=4096 */
  int32_t pages; /* 1..=65536 */
  int32_t slots; /* 16..=1048576 */
  int32_t chats; /* 1..=24 */
  const void* where_at; /* read: i32 [rows][2], at a multiple of 4 */
  const void* table; /* read: i32 [chats][pages], at a multiple of 4 */
  const void* iq; /* read: half [rows][4][128], at a multiple of 16 */
  const void* raw; /* read: half [rows][132], at a multiple of 16 */
  const void* cache; /* read: half [slots][640], at a multiple of 16 */
  void* picked; /* written: i32 [up(rows, 4) / 4][2048], at a multiple of 16 */
  void* scores; /* work space: f32 [up(rows, 4) / 4][2048], at a multiple of 4 */
  void* scratch; /* work space: i32 [up(rows, 4) / 4][8192], at a multiple of 4 */
  void* sheet; /* work space: u16 [up(rows, 4) / 4][pages][16], at a multiple of 16 */
} attention_nano_read_rank_t;
DOORS_CHECK(sizeof(attention_nano_read_rank_t) == 96, "layout");
DOORS_CHECK(offsetof(attention_nano_read_rank_t, sheet) == 88, "layout");
int32_t attention_nano_read_rank(const attention_nano_read_rank_t* d, void* queue);

/* Screen and send a quarter of Nano picks, gather and attend on local heads */
typedef struct attention_nano_read_long_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 4..=4 */
  int32_t stride; /* 16..=1073741824 */
  void* box0; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box1; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box2; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box3; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  int32_t rows; /* 512..=4096 */
  int32_t pages; /* 1..=65536 */
  int32_t slots; /* 16..=1048576 */
  int32_t chats; /* 1..=24 */
  const void* where_at; /* read: i32 [rows][2], at a multiple of 4 */
  const void* table; /* read: i32 [chats][pages], at a multiple of 4 */
  const void* q; /* read: half [rows][4][256], at a multiple of 16 */
  const void* cache; /* read: half [slots][640], at a multiple of 16 */
  const void* iq; /* read: half [rows][4][128], at a multiple of 16 */
  const void* raw; /* read: half [rows][132], at a multiple of 16 */
  void* picked; /* work space: i32 [rows][2048], at a multiple of 16 */
  void* scores; /* work space: f32 [rows][2048], at a multiple of 4 */
  void* scratch; /* work space: i32 [rows][5120], at a multiple of 4 */
  void* sheet; /* work space: u16 [up(rows, 4) / 4][pages][16], at a multiple of 16 */
  void* output; /* written: half [rows][4][256], at a multiple of 16 */
} attention_nano_read_long_t;
DOORS_CHECK(sizeof(attention_nano_read_long_t) == 152, "layout");
DOORS_CHECK(offsetof(attention_nano_read_long_t, output) == 144, "layout");
int32_t attention_nano_read_long(const attention_nano_read_long_t* d, void* queue);

/* Nano's long attention by rows: a card makes all queries of the rows it keeps and gives their keys and values to every card */
typedef struct attention_nano_pass_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 1..=4. one: a test on one card, without boxes */
  int32_t stride; /* 16..=1073741824 */
  void* box0; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing */
  void* box1; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing */
  void* box2; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing */
  void* box3; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing */
  int32_t rows; /* 1..=4096. of one chat, side by side */
  int32_t first; /* 0..=4095. this card keeps rows first .. first + own */
  int32_t own; /* 1..=1024 */
  int32_t pages; /* 1..=65536 */
  int32_t slots; /* 16..=1048576 */
  int32_t chats; /* 1..=24 */
  const void* where_at; /* read: i32 [rows][2], at a multiple of 4 */
  const void* places; /* read: i32 [rows], at a multiple of 4 */
  const void* table; /* read: i32 [chats][pages], at a multiple of 4 */
  const void* input; /* read: half [own][3072], at a multiple of 16. before their norm */
  const void* sizes; /* read: f32 [own][32], at a multiple of 16. the squares of 128 numbers each, 24 of them */
  const void* queries; /* read: half [4096][3072], at a multiple of 16. the whole wq */
  const void* keys; /* read: half [512][3072], at a multiple of 16. wk, wv */
  const void* index; /* read: half [132][3072], at a multiple of 16. the index's wk and the weights of its queries */
  const void* asks; /* read: half [512][3072], at a multiple of 16. the index's wq times the weight of the norm in front of it */
  const void* turns; /* read: f32 [2][512], at a multiple of 16. a column's sum of `asks`, and the index's wq by the norm's bias */
  const void* kw; /* read: half [128], at a multiple of 16 */
  const void* kb; /* read: half [128], at a multiple of 16 */
  void* cache0; /* read and written: half [slots][640], at a multiple of 16; may be missing. K256 V256 index K128, on card 0 */
  void* cache1; /* read and written: half [slots][640], at a multiple of 16; may be missing */
  void* cache2; /* read and written: half [slots][640], at a multiple of 16; may be missing */
  void* cache3; /* read and written: half [slots][640], at a multiple of 16; may be missing */
  void* q; /* work space: half [own][4096], at a multiple of 16 */
  void* iq; /* work space: half [own][512], at a multiple of 16 */
  void* known; /* work space: f32 [own][8], at a multiple of 16 */
  void* picked; /* work space: i32 [own][2048], at a multiple of 16 */
  void* lists; /* work space: i32 [160][16384], at a multiple of 4 */
  void* sheet; /* work space: half [own][pages][16], at a multiple of 16 */
  void* output; /* written: half [own][4096], at a multiple of 16 */
} attention_nano_pass_t;
DOORS_CHECK(sizeof(attention_nano_pass_t) == 256, "layout");
DOORS_CHECK(offsetof(attention_nano_pass_t, output) == 248, "layout");
int32_t attention_nano_pass(const attention_nano_pass_t* d, void* queue);

/* The index's queries and the norm in front of them as one matrix, for nano_pass: once, when the weights are there */
typedef struct attention_nano_pass_asks_t {
  const void* matrix; /* read: half [512][3072], at a multiple of 16 */
  const void* weight; /* read: half [3072], at a multiple of 16 */
  const void* bias; /* read: half [3072], at a multiple of 16 */
  void* asks; /* written: half [512][3072], at a multiple of 16 */
  void* turns; /* written: f32 [2][512], at a multiple of 4 */
} attention_nano_pass_asks_t;
DOORS_CHECK(sizeof(attention_nano_pass_asks_t) == 40, "layout");
DOORS_CHECK(offsetof(attention_nano_pass_asks_t, turns) == 32, "layout");
int32_t attention_nano_pass_asks(const attention_nano_pass_asks_t* d, void* queue);

/* Choose individual causal positions by four weighted rectified dots */
typedef struct attention_sparse_mqa_t {
  int32_t rows; /* 1..=4096 */
  int32_t heads; /* 4..=8 */
  int32_t pages; /* 1..=65536 */
  int32_t slots; /* 16..=1048576 */
  int32_t chats; /* 1..=24 */
  const void* where_at; /* read: i32 [rows][2], at a multiple of 4. slot, absolute position p. slot -1 zero output */
  const void* table; /* read: i32 [chats][pages], at a multiple of 4. physical page for each logical page */
  const void* q; /* read: half [rows][heads][256], at a multiple of 16 */
  const void* iq; /* read: half [rows][4][128], at a multiple of 16 */
  const void* raw; /* read: half [rows][132], at a multiple of 16 */
  const void* cache; /* read: half [slots][640], at a multiple of 16 */
  void* picked; /* work space: i32 [rows][2048], at a multiple of 4 */
  void* scores; /* work space: f32 [rows][2048], at a multiple of 4 */
  void* output; /* written: half [rows][heads][256], at a multiple of 16 */
} attention_sparse_mqa_t;
DOORS_CHECK(sizeof(attention_sparse_mqa_t) == 96, "layout");
DOORS_CHECK(offsetof(attention_sparse_mqa_t, output) == 88, "layout");
int32_t attention_sparse_mqa(const attention_sparse_mqa_t* d, void* queue);

/* Eight local index heads and their weights in one launch */
typedef struct attention_latent_ask_t {
  int32_t rows; /* 1..=4092 */
  const void* low; /* read: half [rows][1280], at a multiple of 16 */
  const void* matrix; /* read: half [1024][1280], at a multiple of 16 */
  const void* angles; /* read: f32 [rows][64], at a multiple of 4. 32 cosines then 32 sines at the absolute position */
  const void* hidden; /* read: half [rows][5120], at a multiple of 16 */
  const void* project; /* read: half [8][5120], at a multiple of 16 */
  void* query; /* written: half [rows][8][128], at a multiple of 16. MX4 rounded, expanded to half */
  void* weights; /* written: half [rows][8], at a multiple of 16. includes the factor 1/64 */
} attention_latent_ask_t;
DOORS_CHECK(sizeof(attention_latent_ask_t) == 64, "layout");
DOORS_CHECK(offsetof(attention_latent_ask_t, weights) == 56, "layout");
int32_t attention_latent_ask(const attention_latent_ask_t* d, void* queue);

/* Index clock, eight local index heads and their weights in one launch (six rows) */
typedef struct attention_latent_round_ask_t {
  int32_t rows; /* 1..=6 */
  int32_t narrow;
  const void* meta; /* read: i32 [8], at a multiple of 4 */
  const void* low; /* read: half [rows][1280], at a multiple of 16 */
  const void* matrix; /* read: half [1024][1280], at a multiple of 16 */
  const void* hidden; /* read: half [rows][5120], at a multiple of 16 */
  const void* project; /* read: half [8][5120], at a multiple of 16 */
  void* positions; /* written: u64 [6], at a multiple of 8 */
  void* valid; /* written: u8 [6], at a multiple of 16 */
  void* stats; /* written: u64 [4], at a multiple of 8 */
  void* query; /* written: half [6][8][128], at a multiple of 16 */
  void* weights; /* written: half [6][8], at a multiple of 16 */
} attention_latent_round_ask_t;
DOORS_CHECK(sizeof(attention_latent_round_ask_t) == 88, "layout");
DOORS_CHECK(offsetof(attention_latent_round_ask_t, weights) == 80, "layout");
int32_t attention_latent_round_ask(const attention_latent_round_ask_t* d, void* queue);

/* Four 320-column query products, turn and MX4, forty weight splits */
typedef struct attention_latent_prompt_ask_t {
  int32_t rows; /* 7..=4092 */
  const void* low; /* read: half [rows][1280], at a multiple of 16 */
  const void* matrix; /* read: half [1024][1280], at a multiple of 16 */
  const void* angles; /* read: f32 [rows][64], at a multiple of 4. 32 cosines then 32 sines at the absolute position */
  const void* hidden; /* read: half [rows][5120], at a multiple of 16 */
  const void* project; /* read: half [8][5120], at a multiple of 16 */
  void* query; /* written: half [rows][8][128], at a multiple of 16. MX4 rounded, expanded to half */
  void* weights; /* written: half [rows][8], at a multiple of 16. includes the factor 1/64 */
} attention_latent_prompt_ask_t;
DOORS_CHECK(sizeof(attention_latent_prompt_ask_t) == 64, "layout");
DOORS_CHECK(offsetof(attention_latent_prompt_ask_t, weights) == 56, "layout");
int32_t attention_latent_prompt_ask(const attention_latent_prompt_ask_t* d, void* queue);

/* Q8 projection and query RMS on six rows */
typedef struct attention_latent_split_t {
  void* status; /* read and written: u32 [1], at a multiple of 4. first fault in this rank's exchange header */
  int32_t rows; /* 1..=6 */
  int32_t rank; /* 0..=3 */
  const void* hidden; /* read: half [rows][5120], at a multiple of 16 */
  const void* qa; /* read: u8 [1280][5120], at a multiple of 16 */
  const void* qa_scale; /* read: half [1280][160][2], at a multiple of 16 */
  const void* kv; /* read: u8 [512][5120], at a multiple of 16 */
  const void* kv_scale; /* read: half [512][160][2], at a multiple of 16 */
  const void* norm; /* read: f32 [1280], at a multiple of 4 */
  void* box0; /* read and written: u16 [6][1792], at a multiple of 16 */
  void* box1; /* read and written: u16 [6][1792], at a multiple of 16 */
  void* box2; /* read and written: u16 [6][1792], at a multiple of 16 */
  void* box3; /* read and written: u16 [6][1792], at a multiple of 16 */
  void* low; /* written: half [6][1280], at a multiple of 16 */
  void* raw; /* written: half [6][512], at a multiple of 16 */
} attention_latent_split_t;
DOORS_CHECK(sizeof(attention_latent_split_t) == 112, "layout");
DOORS_CHECK(offsetof(attention_latent_split_t, raw) == 104, "layout");
int32_t attention_latent_split(const attention_latent_split_t* d, void* queue);

/* Six rows to 16 local heads */
typedef struct attention_latent_query_t {
  const void* hidden; /* read: half [6][1280], at a multiple of 16 */
  const void* codes0; /* read: u8 [8192][640], at a multiple of 16 */
  const void* high0; /* read: u32 [8192][40], at a multiple of 4 */
  const void* scale0; /* read: half [8192][40][2], at a multiple of 16 */
  void* output; /* written: half [6][8192], at a multiple of 16 */
} attention_latent_query_t;
DOORS_CHECK(sizeof(attention_latent_query_t) == 40, "layout");
DOORS_CHECK(offsetof(attention_latent_query_t, output) == 32, "layout");
int32_t attention_latent_query(const attention_latent_query_t* d, void* queue);

/* latent_split and latent_query in one launch: the second projection's weights come while the first one's parts are on the wires */
typedef struct attention_latent_queries_t {
  void* status; /* read and written: u32 [1], at a multiple of 4. first fault in this rank's exchange header */
  int32_t rows; /* 1..=6 */
  int32_t rank; /* 0..=3 */
  const void* hidden; /* read: half [rows][5120], at a multiple of 16 */
  const void* qa; /* read: u8 [1280][5120], at a multiple of 16 */
  const void* qa_scale; /* read: half [1280][160][2], at a multiple of 16 */
  const void* kv; /* read: u8 [512][5120], at a multiple of 16 */
  const void* kv_scale; /* read: half [512][160][2], at a multiple of 16 */
  const void* norm; /* read: f32 [1280], at a multiple of 16 */
  const void* codes0; /* read: u8 [8192][640], at a multiple of 16 */
  const void* high0; /* read: u32 [8192][40], at a multiple of 16 */
  const void* scale0; /* read: half [8192][40][2], at a multiple of 16 */
  void* box0; /* read and written: u16 [6][1792], at a multiple of 16 */
  void* box1; /* read and written: u16 [6][1792], at a multiple of 16 */
  void* box2; /* read and written: u16 [6][1792], at a multiple of 16 */
  void* box3; /* read and written: u16 [6][1792], at a multiple of 16 */
  void* work; /* read and written: u32 [4], at a multiple of 4. zero before and after */
  void* low; /* written: half [6][1280], at a multiple of 16 */
  void* raw; /* written: half [6][512], at a multiple of 16 */
  void* output; /* written: half [6][8192], at a multiple of 16 */
} attention_latent_queries_t;
DOORS_CHECK(sizeof(attention_latent_queries_t) == 152, "layout");
DOORS_CHECK(offsetof(attention_latent_queries_t, output) == 144, "layout");
int32_t attention_latent_queries(const attention_latent_queries_t* d, void* queue);

/* Two groups of eight heads in one launch */
typedef struct attention_latent_groups_t {
  const void* hidden; /* read: half [6][8192], at a multiple of 16 */
  const void* codes0; /* read: u8 [1024][2048], at a multiple of 16 */
  const void* high0; /* read: u32 [1024][128], at a multiple of 4 */
  const void* scale0; /* read: half [1024][128][2], at a multiple of 16 */
  const void* codes1; /* read: u8 [1024][2048], at a multiple of 16 */
  const void* high1; /* read: u32 [1024][128], at a multiple of 4 */
  const void* scale1; /* read: half [1024][128][2], at a multiple of 16 */
  void* output; /* written: half [6][2048], at a multiple of 16 */
} attention_latent_groups_t;
DOORS_CHECK(sizeof(attention_latent_groups_t) == 64, "layout");
DOORS_CHECK(offsetof(attention_latent_groups_t, output) == 56, "layout");
int32_t attention_latent_groups(const attention_latent_groups_t* d, void* queue);

/* Six partial rows before the board sum */
typedef struct attention_latent_back_t {
  const void* hidden; /* read: half [6][2048], at a multiple of 16 */
  const void* codes0; /* read: u8 [5120][1024], at a multiple of 16 */
  const void* high0; /* read: u32 [5120][64], at a multiple of 4 */
  const void* scale0; /* read: half [5120][64][2], at a multiple of 16 */
  void* output; /* written: half [6][5120], at a multiple of 16 */
} attention_latent_back_t;
DOORS_CHECK(sizeof(attention_latent_back_t) == 40, "layout");
DOORS_CHECK(offsetof(attention_latent_back_t, output) == 32, "layout");
int32_t attention_latent_back(const attention_latent_back_t* d, void* queue);

/* This card's quarter of the four keys and the value of six rows' Engram */
typedef struct attention_latent_engram_t {
  const void* hidden; /* read: half [6][6144], at a multiple of 16 */
  const void* codes0; /* read: u8 [6400][3072], at a multiple of 16 */
  const void* high0; /* read: u32 [6400][192], at a multiple of 4 */
  const void* scale0; /* read: half [6400][192][2], at a multiple of 16 */
  void* output; /* written: half [6][6400], at a multiple of 16 */
} attention_latent_engram_t;
DOORS_CHECK(sizeof(attention_latent_engram_t) == 40, "layout");
DOORS_CHECK(offsetof(attention_latent_engram_t, output) == 32, "layout");
int32_t attention_latent_engram(const attention_latent_engram_t* d, void* queue);

/* Quarter Q8 split projection and norm for up to eight rows */
typedef struct attention_eight_split_t {
  void* status; /* read and written: u32 [1], at a multiple of 4 */
  int32_t rows; /* 1..=8 */
  int32_t rank; /* 0..=3 */
  const void* hidden; /* read: half [rows][5120], at a multiple of 16 */
  const void* qa; /* read: u8 [1280][5120], at a multiple of 16 */
  const void* qa_scale; /* read: half [1280][160][2], at a multiple of 16 */
  const void* kv; /* read: u8 [512][5120], at a multiple of 16 */
  const void* kv_scale; /* read: half [512][160][2], at a multiple of 16 */
  const void* norm; /* read: f32 [1280], at a multiple of 4 */
  void* box0; /* read and written: u16 [8][1792], at a multiple of 16 */
  void* box1; /* read and written: u16 [8][1792], at a multiple of 16 */
  void* box2; /* read and written: u16 [8][1792], at a multiple of 16 */
  void* box3; /* read and written: u16 [8][1792], at a multiple of 16 */
  void* low; /* written: half [8][1280], at a multiple of 16 */
  void* raw; /* written: half [8][512], at a multiple of 16 */
} attention_eight_split_t;
DOORS_CHECK(sizeof(attention_eight_split_t) == 112, "layout");
DOORS_CHECK(offsetof(attention_eight_split_t, raw) == 104, "layout");
int32_t attention_eight_split(const attention_eight_split_t* d, void* queue);

/* All Q8 split tiles on one rank for up to eight rows, using a local box */
typedef struct attention_eight_solo_t {
  void* status; /* read and written: u32 [1], at a multiple of 4 */
  int32_t rows; /* 1..=8 */
  const void* hidden; /* read: half [rows][5120], at a multiple of 16 */
  const void* qa; /* read: u8 [1280][5120], at a multiple of 16 */
  const void* qa_scale; /* read: half [1280][160][2], at a multiple of 16 */
  const void* kv; /* read: u8 [512][5120], at a multiple of 16 */
  const void* kv_scale; /* read: half [512][160][2], at a multiple of 16 */
  const void* norm; /* read: f32 [1280], at a multiple of 4 */
  void* work; /* work space: u16 [8][1792], at a multiple of 16 */
  void* low; /* written: half [8][1280], at a multiple of 16 */
  void* raw; /* written: half [8][512], at a multiple of 16 */
} attention_eight_solo_t;
DOORS_CHECK(sizeof(attention_eight_solo_t) == 88, "layout");
DOORS_CHECK(offsetof(attention_eight_solo_t, raw) == 80, "layout");
int32_t attention_eight_solo(const attention_eight_solo_t* d, void* queue);

/* Eight rows to 16 local heads */
typedef struct attention_eight_query_t {
  const void* hidden; /* read: half [8][1280], at a multiple of 16 */
  const void* codes0; /* read: u8 [8192][640], at a multiple of 16 */
  const void* high0; /* read: u32 [8192][40], at a multiple of 4 */
  const void* scale0; /* read: half [8192][40][2], at a multiple of 16 */
  void* output; /* written: half [8][8192], at a multiple of 16 */
} attention_eight_query_t;
DOORS_CHECK(sizeof(attention_eight_query_t) == 40, "layout");
DOORS_CHECK(offsetof(attention_eight_query_t, output) == 32, "layout");
int32_t attention_eight_query(const attention_eight_query_t* d, void* queue);

/* Two groups of eight heads in one launch, up to eight rows, with optional late hyper-connection coefficients on block 64 */
typedef struct attention_eight_groups_t {
  int32_t rows; /* 1..=8 */
  const void* hidden; /* read: half [rows][8192], at a multiple of 16 */
  const void* codes0; /* read: u8 [1024][2048], at a multiple of 16 */
  const void* high0; /* read: u32 [1024][128], at a multiple of 4 */
  const void* scale0; /* read: half [1024][128][2], at a multiple of 16 */
  const void* codes1; /* read: u8 [1024][2048], at a multiple of 16 */
  const void* high1; /* read: u32 [1024][128], at a multiple of 4 */
  const void* scale1; /* read: half [1024][128][2], at a multiple of 16 */
  void* output; /* written: half [8][2048], at a multiple of 16 */
  int32_t late; /* 0..=8 */
  const void* sums; /* read: f32 [8][80][32], at a multiple of 16; may be missing */
  const void* half; /* read: u8 [1976832], at a multiple of 256; may be missing */
  void* pre; /* written: f32 [late][4], at a multiple of 16; may be missing */
  void* mix; /* written: f32 [late][20], at a multiple of 16; may be missing */
} attention_eight_groups_t;
DOORS_CHECK(sizeof(attention_eight_groups_t) == 112, "layout");
DOORS_CHECK(offsetof(attention_eight_groups_t, mix) == 104, "layout");
int32_t attention_eight_groups(const attention_eight_groups_t* d, void* queue);

/* Eight partial rows before the board sum */
typedef struct attention_eight_back_t {
  const void* hidden; /* read: half [8][2048], at a multiple of 16 */
  const void* codes0; /* read: u8 [5120][1024], at a multiple of 16 */
  const void* high0; /* read: u32 [5120][64], at a multiple of 4 */
  const void* scale0; /* read: half [5120][64][2], at a multiple of 16 */
  void* output; /* written: half [8][5120], at a multiple of 16 */
} attention_eight_back_t;
DOORS_CHECK(sizeof(attention_eight_back_t) == 40, "layout");
DOORS_CHECK(offsetof(attention_eight_back_t, output) == 32, "layout");
int32_t attention_eight_back(const attention_eight_back_t* d, void* queue);

/* This card's quarter of the four keys and the value of eight rows' Engram */
typedef struct attention_eight_engram_t {
  const void* hidden; /* read: half [8][6144], at a multiple of 16 */
  const void* codes0; /* read: u8 [6400][3072], at a multiple of 16 */
  const void* high0; /* read: u32 [6400][192], at a multiple of 4 */
  const void* scale0; /* read: half [6400][192][2], at a multiple of 16 */
  void* output; /* written: half [8][6400], at a multiple of 16 */
} attention_eight_engram_t;
DOORS_CHECK(sizeof(attention_eight_engram_t) == 40, "layout");
DOORS_CHECK(offsetof(attention_eight_engram_t, output) == 32, "layout");
int32_t attention_eight_engram(const attention_eight_engram_t* d, void* queue);

/* Paired compressor of keys, six-row tiles */
typedef struct attention_latent_pair_t {
  int32_t rows; /* 1..=4092 */
  const void* hidden; /* read: half [rows][5120], at a multiple of 16 */
  const void* matrix; /* read: u16 [64][2][8][2][320][8], at a multiple of 16 */
  void* state; /* read and written: u8 [up(rows, 6) / 6][26144], at a multiple of 16 */
} attention_latent_pair_t;
DOORS_CHECK(sizeof(attention_latent_pair_t) == 32, "layout");
DOORS_CHECK(offsetof(attention_latent_pair_t, state) == 24, "layout");
int32_t attention_latent_pair(const attention_latent_pair_t* d, void* queue);

/* Single compressor of keys, six-row tiles */
typedef struct attention_latent_single_t {
  int32_t rows; /* 1..=4092 */
  const void* hidden; /* read: half [rows][5120], at a multiple of 16 */
  const void* matrix; /* read: half [512][5120], at a multiple of 16 */
  void* state; /* read and written: u8 [up(rows, 6) / 6][26144], at a multiple of 16 */
} attention_latent_single_t;
DOORS_CHECK(sizeof(attention_latent_single_t) == 32, "layout");
DOORS_CHECK(offsetof(attention_latent_single_t, state) == 24, "layout");
int32_t attention_latent_single(const attention_latent_single_t* d, void* queue);

/* Paired compressor of keys, sixteen-row tiles */
typedef struct attention_latent_prompt_pair_t {
  int32_t rows; /* 7..=4092 */
  const void* hidden; /* read: half [rows][5120], at a multiple of 16 */
  const void* matrix; /* read: u16 [64][2][8][2][320][8], at a multiple of 16 */
  void* state; /* read and written: u8 [up(rows, 6) / 6][26144], at a multiple of 16 */
} attention_latent_prompt_pair_t;
DOORS_CHECK(sizeof(attention_latent_prompt_pair_t) == 32, "layout");
DOORS_CHECK(offsetof(attention_latent_prompt_pair_t, state) == 24, "layout");
int32_t attention_latent_prompt_pair(const attention_latent_prompt_pair_t* d, void* queue);

/* Single compressor of keys, 128-row tiles */
typedef struct attention_latent_prompt_single_t {
  int32_t rows; /* 7..=4092 */
  const void* hidden; /* read: half [rows][5120], at a multiple of 16 */
  const void* matrix; /* read: half [512][5120], at a multiple of 16 */
  void* state; /* read and written: u8 [up(rows, 6) / 6][26144], at a multiple of 16 */
} attention_latent_prompt_single_t;
DOORS_CHECK(sizeof(attention_latent_prompt_single_t) == 32, "layout");
DOORS_CHECK(offsetof(attention_latent_prompt_single_t, state) == 24, "layout");
int32_t attention_latent_prompt_single(const attention_latent_prompt_single_t* d, void* queue);

/* RMS, group-start rotation and NV4/MX4 store of the compressed keys, six-row tiles */
typedef struct attention_latent_store_t {
  void* status; /* read and written: u32 [1], at a multiple of 4. first fault in this rank's exchange header */
  int32_t rows; /* 1..=4092 */
  int32_t ratio; /* 1..=2 */
  int32_t groups; /* 1..=1048576 */
  void* state; /* read and written: u8 [up(rows, 6) / 6][26144], at a multiple of 16 */
  const void* positions; /* read: u64 [rows], at a multiple of 8 */
  const void* valid; /* read: u8 [rows], at a multiple of 16 */
  const void* angles; /* read: f32 [rows + 1][64], at a multiple of 4. previous position last */
  const void* norm; /* read: f32 [512], at a multiple of 4 */
  const void* key_norm; /* read: f32 [128], at a multiple of 4 */
  const void* wk; /* read: f32 [8][4][16][32][4], at a multiple of 4 */
  const void* partial; /* read: f32 [2][512], at a multiple of 4; may be missing */
  void* candidates; /* written: f32 [rows + 1][2][512], at a multiple of 4; may be missing */
  void* metadata; /* read and written: u64 [3], at a multiple of 8; may be missing */
  const void* start; /* read: u64 [1], at a multiple of 8; may be missing */
  void* index; /* read and written: u8 [groups][68], at a multiple of 16 */
  void* cache; /* read and written: u8 [groups][288], at a multiple of 16 */
  void* compact; /* written: half [rows][512], at a multiple of 16 */
  void* turned; /* written: half [rows][128], at a multiple of 16 */
} attention_latent_store_t;
DOORS_CHECK(sizeof(attention_latent_store_t) == 144, "layout");
DOORS_CHECK(offsetof(attention_latent_store_t, turned) == 136, "layout");
int32_t attention_latent_store(const attention_latent_store_t* d, void* queue);

/* Window only, six rows through inverse rotation and FP8 */
typedef struct attention_latent_near_t {
  void* status; /* read and written: u32 [1], at a multiple of 4. first fault in this rank's exchange header */
  const void* query; /* read: half [6][16][512], at a multiple of 16 */
  const void* raw; /* read: half [6][512], at a multiple of 16 */
  const void* norm; /* read: f32 [512], at a multiple of 4 */
  void* ring; /* read and written: half [256][512], at a multiple of 16 */
  const void* positions; /* read: u64 [6], at a multiple of 8 */
  const void* valid; /* read: u8 [6], at a multiple of 16 */
  const void* sink; /* read: f32 [16], at a multiple of 4 */
  const void* angles; /* read: f32 [6][64], at a multiple of 4 */
  void* output; /* written: half [6][16][512], at a multiple of 16 */
  int32_t late; /* 0..=6 */
  const void* sums; /* read: f32 [6][80][32], at a multiple of 16; may be missing */
  const void* half; /* read: u8 [1976832], at a multiple of 256; may be missing */
  void* pre; /* written: f32 [late][4], at a multiple of 16; may be missing */
  void* mix; /* written: f32 [late][20], at a multiple of 16; may be missing */
} attention_latent_near_t;
DOORS_CHECK(sizeof(attention_latent_near_t) == 120, "layout");
DOORS_CHECK(offsetof(attention_latent_near_t, mix) == 112, "layout");
int32_t attention_latent_near(const attention_latent_near_t* d, void* queue);

/* Window and compressed keys, six rows through inverse rotation and FP8 */
typedef struct attention_latent_read_t {
  void* status; /* read and written: u32 [1], at a multiple of 4. first fault in this rank's exchange header */
  const void* query; /* read: half [6][16][512], at a multiple of 16 */
  const void* raw; /* read: half [6][512], at a multiple of 16 */
  const void* norm; /* read: f32 [512], at a multiple of 4 */
  void* ring; /* read and written: half [256][512], at a multiple of 16 */
  const void* positions; /* read: u64 [6], at a multiple of 8 */
  const void* valid; /* read: u8 [6], at a multiple of 16 */
  const void* sink; /* read: f32 [16], at a multiple of 4 */
  const void* angles; /* read: f32 [6][64], at a multiple of 4 */
  int32_t groups; /* 1..=1048576 */
  int32_t ratio; /* 1..=2 */
  const void* chosen; /* read: i32 [6][512], at a multiple of 4. absolute ids in cache, -1 for unused */
  const void* cache; /* read: u8 [groups][288], at a multiple of 16 */
  void* scores; /* read and written: u32 [6][16][640], at a multiple of 4. all bits set before and after */
  void* taken; /* read and written: u32 [6][2][4], at a multiple of 4. zero before and after */
  void* made; /* read and written: half [7][512], at a multiple of 16. last row always zero */
  void* output; /* written: half [6][16][512], at a multiple of 16 */
} attention_latent_read_t;
DOORS_CHECK(sizeof(attention_latent_read_t) == 128, "layout");
DOORS_CHECK(offsetof(attention_latent_read_t, output) == 120, "layout");
int32_t attention_latent_read(const attention_latent_read_t* d, void* queue);

/* Score eight heads and post striped partials, six rows */
typedef struct attention_latent_seek_t {
  int32_t rank; /* 0..=3 */
  int32_t groups; /* 1..=1048576 */
  int32_t ratio; /* 1..=2 */
  const void* positions; /* read: u64 [6], at a multiple of 8 */
  const void* valid; /* read: u8 [6], at a multiple of 16 */
  const void* query; /* read: half [6][8][128], at a multiple of 16 */
  const void* weights; /* read: half [6][8], at a multiple of 16 */
  const void* index; /* read: u8 [groups][68], at a multiple of 16 */
  void* box0; /* read and written: u16 [6][up(groups, 512)], at a multiple of 16 */
  void* box1; /* read and written: u16 [6][up(groups, 512)], at a multiple of 16 */
  void* box2; /* read and written: u16 [6][up(groups, 512)], at a multiple of 16 */
  void* box3; /* read and written: u16 [6][up(groups, 512)], at a multiple of 16 */
  void* stats; /* read and written: u64 [4], at a multiple of 8 */
  void* counts; /* written: i32 [12294], at a multiple of 4 */
} attention_latent_seek_t;
DOORS_CHECK(sizeof(attention_latent_seek_t) == 104, "layout");
DOORS_CHECK(offsetof(attention_latent_seek_t, counts) == 96, "layout");
int32_t attention_latent_seek(const attention_latent_seek_t* d, void* queue);

/* Sum the four ranks and histogram the local quarter, six rows */
typedef struct attention_latent_own_t {
  void* status; /* read and written: u32 [1], at a multiple of 4. first fault in this rank's exchange header */
  int32_t rank; /* 0..=3 */
  int32_t groups; /* 1..=1048576 */
  int32_t ratio; /* 1..=2 */
  const void* positions; /* read: u64 [6], at a multiple of 8 */
  const void* valid; /* read: u8 [6], at a multiple of 16 */
  void* inbox; /* read and written: u16 [6][up(groups, 512)], at a multiple of 16 */
  void* counts; /* read and written: i32 [12294], at a multiple of 4 */
  void* sums; /* written: u16 [6][up(groups, 512) / 4], at a multiple of 16 */
} attention_latent_own_t;
DOORS_CHECK(sizeof(attention_latent_own_t) == 64, "layout");
DOORS_CHECK(offsetof(attention_latent_own_t, sums) == 56, "layout");
int32_t attention_latent_own(const attention_latent_own_t* d, void* queue);

/* Send at most 1024 local contenders per row, six rows */
typedef struct attention_latent_send_t {
  int32_t rank; /* 0..=3 */
  int32_t groups; /* 1..=1048576 */
  int32_t ratio; /* 1..=2 */
  int32_t told; /* behind latent_share: its tables must have come before the counts have */
  const void* positions; /* read: u64 [6], at a multiple of 8 */
  const void* valid; /* read: u8 [6], at a multiple of 16 */
  const void* sums; /* read: u16 [6][up(groups, 512) / 4], at a multiple of 16 */
  void* counts; /* read and written: i32 [12294], at a multiple of 4 */
  void* mail0; /* read and written: u8 [196704], at a multiple of 16 */
  void* mail1; /* read and written: u8 [196704], at a multiple of 16 */
  void* mail2; /* read and written: u8 [196704], at a multiple of 16 */
  void* mail3; /* read and written: u8 [196704], at a multiple of 16 */
} attention_latent_send_t;
DOORS_CHECK(sizeof(attention_latent_send_t) == 80, "layout");
DOORS_CHECK(offsetof(attention_latent_send_t, mail3) == 72, "layout");
int32_t attention_latent_send(const attention_latent_send_t* d, void* queue);

/* Sum the four ranks, optionally share tables, and send at most 1024 local contenders per row, six rows, in one launch */
typedef struct attention_latent_contend_t {
  void* status; /* read and written: u32 [1], at a multiple of 4 */
  int32_t rank; /* 0..=3 */
  int32_t groups; /* 1..=1048576 */
  int32_t ratio; /* 1..=2 */
  const void* positions; /* read: u64 [6], at a multiple of 8 */
  const void* valid; /* read: u8 [6], at a multiple of 16 */
  void* inbox; /* read and written: u16 [6][up(groups, 512)], at a multiple of 16 */
  void* counts; /* read and written: i32 [12294], at a multiple of 4 */
  void* sums; /* work space: u16 [6][up(groups, 512) / 4], at a multiple of 16 */
  void* mail0; /* read and written: u8 [196704], at a multiple of 16 */
  void* mail1; /* read and written: u8 [196704], at a multiple of 16 */
  void* mail2; /* read and written: u8 [196704], at a multiple of 16 */
  void* mail3; /* read and written: u8 [196704], at a multiple of 16 */
  void* table0; /* written: u16 [6][up(groups, 512) / 4], at a multiple of 16; may be missing */
  void* table1; /* written: u16 [6][up(groups, 512) / 4], at a multiple of 16; may be missing */
  void* table2; /* written: u16 [6][up(groups, 512) / 4], at a multiple of 16; may be missing */
  void* table3; /* written: u16 [6][up(groups, 512) / 4], at a multiple of 16; may be missing */
} attention_latent_contend_t;
DOORS_CHECK(sizeof(attention_latent_contend_t) == 128, "layout");
DOORS_CHECK(offsetof(attention_latent_contend_t, table3) == 120, "layout");
int32_t attention_latent_contend(const attention_latent_contend_t* d, void* queue);

/* Select 512 by score then lower id and return in position order */
typedef struct attention_latent_best_t {
  void* status; /* read and written: u32 [1], at a multiple of 4. first fault in this rank's exchange header */
  int32_t groups; /* 1..=524800 */
  int32_t ratio; /* 1..=2 */
  const void* positions; /* read: u64 [6], at a multiple of 8 */
  const void* valid; /* read: u8 [6], at a multiple of 16 */
  void* mail; /* read and written: u8 [196704], at a multiple of 16 */
  void* chosen; /* written: i32 [6][512], at a multiple of 4 */
} attention_latent_best_t;
DOORS_CHECK(sizeof(attention_latent_best_t) == 48, "layout");
DOORS_CHECK(offsetof(attention_latent_best_t, chosen) == 40, "layout");
int32_t attention_latent_best(const attention_latent_best_t* d, void* queue);

/* Select 512 by score then lower id, return in position order, and remap through layer 20 blocks */
typedef struct attention_latent_best_remap_t {
  void* status; /* read and written: u32 [1], at a multiple of 4 */
  int32_t rows; /* 1..=6 */
  int32_t groups; /* 1..=16384 */
  int32_t ratio; /* 1..=2 */
  const void* positions; /* read: u64 [6], at a multiple of 8 */
  const void* valid; /* read: u8 [6], at a multiple of 16 */
  void* mail; /* read and written: u8 [196704], at a multiple of 16 */
  const void* blocks; /* read: i32 [rows][2048], at a multiple of 4 */
  void* chosen; /* written: i32 [6][512], at a multiple of 4 */
} attention_latent_best_remap_t;
DOORS_CHECK(sizeof(attention_latent_best_remap_t) == 64, "layout");
DOORS_CHECK(offsetof(attention_latent_best_remap_t, chosen) == 56, "layout");
int32_t attention_latent_best_remap(const attention_latent_best_remap_t* d, void* queue);

/* Six rows beyond the bitmap of latent_best, four radix digits then sort 512 */
typedef struct attention_latent_wide_t {
  void* status; /* read and written: u32 [1], at a multiple of 4. first fault in this rank's exchange header */
  int32_t groups; /* 524801..=1048576 */
  int32_t ratio; /* 1..=2 */
  const void* positions; /* read: u64 [6], at a multiple of 8 */
  const void* valid; /* read: u8 [6], at a multiple of 16 */
  void* mail; /* read and written: u8 [196704], at a multiple of 16 */
  void* chosen; /* written: i32 [6][512], at a multiple of 4 */
} attention_latent_wide_t;
DOORS_CHECK(sizeof(attention_latent_wide_t) == 48, "layout");
DOORS_CHECK(offsetof(attention_latent_wide_t, chosen) == 40, "layout");
int32_t attention_latent_wide(const attention_latent_wide_t* d, void* queue);

/* RMS normalization of 128 columns with four ordered sums per lane */
typedef struct attention_latent_norm128_t {
  int32_t rows; /* 1..=4092 */
  const void* input; /* read: half [rows][128], at a multiple of 16 */
  const void* weight; /* read: f32 [128], at a multiple of 4 */
  void* output; /* written: half [rows][128], at a multiple of 16 */
} attention_latent_norm128_t;
DOORS_CHECK(sizeof(attention_latent_norm128_t) == 32, "layout");
DOORS_CHECK(offsetof(attention_latent_norm128_t, output) == 24, "layout");
int32_t attention_latent_norm128(const attention_latent_norm128_t* d, void* queue);

/* RMS normalization of 512 columns with four ordered sums per lane */
typedef struct attention_latent_norm512_t {
  int32_t rows; /* 1..=4092 */
  const void* input; /* read: half [rows][512], at a multiple of 16 */
  const void* weight; /* read: f32 [512], at a multiple of 4 */
  void* output; /* written: half [rows][512], at a multiple of 16 */
} attention_latent_norm512_t;
DOORS_CHECK(sizeof(attention_latent_norm512_t) == 32, "layout");
DOORS_CHECK(offsetof(attention_latent_norm512_t, output) == 24, "layout");
int32_t attention_latent_norm512(const attention_latent_norm512_t* d, void* queue);

/* RMS normalization of 1280 columns with four ordered sums per lane */
typedef struct attention_latent_norm1280_t {
  int32_t rows; /* 1..=4092 */
  const void* input; /* read: half [rows][1280], at a multiple of 16 */
  const void* weight; /* read: f32 [1280], at a multiple of 4 */
  void* output; /* written: half [rows][1280], at a multiple of 16 */
} attention_latent_norm1280_t;
DOORS_CHECK(sizeof(attention_latent_norm1280_t) == 32, "layout");
DOORS_CHECK(offsetof(attention_latent_norm1280_t, output) == 24, "layout");
int32_t attention_latent_norm1280(const attention_latent_norm1280_t* d, void* queue);

/* Normalize, rotate last 64, round in groups of 128 to E4M3 */
typedef struct attention_latent_window_t {
  int32_t rows; /* 1..=4092 */
  const void* input; /* read: half [rows][512], at a multiple of 16 */
  const void* weight; /* read: f32 [512], at a multiple of 4 */
  const void* angles; /* read: f32 [rows][64], at a multiple of 4 */
  void* output; /* written: half [rows][512], at a multiple of 16 */
} attention_latent_window_t;
DOORS_CHECK(sizeof(attention_latent_window_t) == 40, "layout");
DOORS_CHECK(offsetof(attention_latent_window_t, output) == 32, "layout");
int32_t attention_latent_window(const attention_latent_window_t* d, void* queue);

/* FEW_ROWS, one or two dense projections, input-major weights */
typedef struct attention_latent_few_t {
  int32_t rows; /* 1..=4092 */
  int32_t inner; /* 64..=15360. multiple of 64 */
  int32_t columns; /* 8..=129280. multiple of 8, includes a quarter or the full shared vocabulary */
  int32_t groups; /* 1..=2 */
  int32_t tile; /* 0..=2 */
  const void* input; /* read: half [rows][groups][inner], at a multiple of 16 */
  const void* matrix; /* read: half [inner][groups][columns], at a multiple of 16 */
  void* output; /* written: half [rows][groups][columns], at a multiple of 16 */
} attention_latent_few_t;
DOORS_CHECK(sizeof(attention_latent_few_t) == 48, "layout");
DOORS_CHECK(offsetof(attention_latent_few_t, output) == 40, "layout");
int32_t attention_latent_few(const attention_latent_few_t* d, void* queue);

/* Turn the queries and dot with the window and the chosen groups */
typedef struct attention_latent_scores_t {
  int32_t rows; /* 1..=4092 */
  int32_t groups; /* 1..=1048576 */
  int32_t ratio; /* 1..=2 */
  const void* positions; /* read: u64 [rows], at a multiple of 8 */
  const void* valid; /* read: u8 [rows], at a multiple of 16 */
  const void* angles; /* read: f32 [rows][64], at a multiple of 4 */
  const void* ring; /* read: half [256][512], at a multiple of 16 */
  const void* window; /* read: half [rows][512], at a multiple of 16 */
  const void* chosen; /* read: i32 [rows][512], at a multiple of 4 */
  const void* cache; /* read: u8 [groups][288], at a multiple of 16 */
  const void* query; /* read: half [rows][16][512], at a multiple of 16 */
  void* scores; /* written: f32 [rows][16][640], at a multiple of 4 */
} attention_latent_scores_t;
DOORS_CHECK(sizeof(attention_latent_scores_t) == 88, "layout");
DOORS_CHECK(offsetof(attention_latent_scores_t, scores) == 80, "layout");
int32_t attention_latent_scores(const attention_latent_scores_t* d, void* queue);

/* Sink softmax, multiply by the same keys, inverse turn and FP8 rounding */
typedef struct attention_latent_values_t {
  int32_t rows; /* 1..=4092 */
  int32_t groups; /* 1..=1048576 */
  int32_t ratio; /* 1..=2 */
  const void* positions; /* read: u64 [rows], at a multiple of 8 */
  const void* valid; /* read: u8 [rows], at a multiple of 16 */
  const void* angles; /* read: f32 [rows][64], at a multiple of 4 */
  const void* ring; /* read: half [256][512], at a multiple of 16 */
  const void* window; /* read: half [rows][512], at a multiple of 16 */
  const void* chosen; /* read: i32 [rows][512], at a multiple of 4 */
  const void* cache; /* read: u8 [groups][288], at a multiple of 16 */
  const void* sink; /* read: f32 [16], at a multiple of 4 */
  const void* scores; /* read: f32 [rows][16][640], at a multiple of 4 */
  void* output; /* written: half [rows][16][512], at a multiple of 16 */
} attention_latent_values_t;
DOORS_CHECK(sizeof(attention_latent_values_t) == 96, "layout");
DOORS_CHECK(offsetof(attention_latent_values_t, output) == 88, "layout");
int32_t attention_latent_values(const attention_latent_values_t* d, void* queue);

/* Commit the tail of one consecutive prefix after reading the old window */
typedef struct attention_latent_publish_t {
  int32_t rows; /* 1..=4092 */
  const void* positions; /* read: u64 [rows], at a multiple of 8 */
  const void* window; /* read: half [rows][512], at a multiple of 16 */
  void* ring; /* read and written: half [256][512], at a multiple of 16 */
} attention_latent_publish_t;
DOORS_CHECK(sizeof(attention_latent_publish_t) == 32, "layout");
DOORS_CHECK(offsetof(attention_latent_publish_t, ring) == 24, "layout");
int32_t attention_latent_publish(const attention_latent_publish_t* d, void* queue);

/* Initialize prompt histograms and missing choices */
typedef struct attention_latent_clear_t {
  int32_t rows; /* 1..=4092 */
  int32_t groups; /* 1..=1048576 */
  void* state; /* written: i32 [rows][516 + (132 * (up(groups, 16384) / 16384))], at a multiple of 4 */
  void* chosen; /* written: i32 [rows][512], at a multiple of 4 */
} attention_latent_clear_t;
DOORS_CHECK(sizeof(attention_latent_clear_t) == 24, "layout");
DOORS_CHECK(offsetof(attention_latent_clear_t, chosen) == 16, "layout");
int32_t attention_latent_clear(const attention_latent_clear_t* d, void* queue);

/* High byte histogram and direct output up to 512 visible groups */
typedef struct attention_latent_high_t {
  int32_t rows; /* 1..=4092 */
  int32_t groups; /* 1..=1048576 */
  int32_t stride; /* 1..=1048576 */
  int32_t ratio; /* 1..=2 */
  const void* positions; /* read: u64 [rows], at a multiple of 8 */
  const void* valid; /* read: u8 [rows], at a multiple of 16 */
  const void* scores; /* read: half [rows][stride], at a multiple of 16 */
  void* state; /* read and written: i32 [rows][516 + (132 * (up(groups, 16384) / 16384))], at a multiple of 4 */
  void* chosen; /* read and written: i32 [rows][512], at a multiple of 4 */
} attention_latent_high_t;
DOORS_CHECK(sizeof(attention_latent_high_t) == 56, "layout");
DOORS_CHECK(offsetof(attention_latent_high_t, chosen) == 48, "layout");
int32_t attention_latent_high(const attention_latent_high_t* d, void* queue);

/* Threshold bin and low byte histograms */
typedef struct attention_latent_low_t {
  int32_t rows; /* 1..=4092 */
  int32_t groups; /* 1..=1048576 */
  int32_t stride; /* 1..=1048576 */
  int32_t ratio; /* 1..=2 */
  const void* positions; /* read: u64 [rows], at a multiple of 8 */
  const void* valid; /* read: u8 [rows], at a multiple of 16 */
  const void* scores; /* read: half [rows][stride], at a multiple of 16 */
  void* state; /* read and written: i32 [rows][516 + (132 * (up(groups, 16384) / 16384))], at a multiple of 4 */
  void* chosen; /* read and written: i32 [rows][512], at a multiple of 4 */
} attention_latent_low_t;
DOORS_CHECK(sizeof(attention_latent_low_t) == 56, "layout");
DOORS_CHECK(offsetof(attention_latent_low_t, chosen) == 48, "layout");
int32_t attention_latent_low(const attention_latent_low_t* d, void* queue);

/* Count greater and equal scores by segment */
typedef struct attention_latent_counts_t {
  int32_t rows; /* 1..=4092 */
  int32_t groups; /* 1..=1048576 */
  int32_t stride; /* 1..=1048576 */
  int32_t ratio; /* 1..=2 */
  const void* positions; /* read: u64 [rows], at a multiple of 8 */
  const void* valid; /* read: u8 [rows], at a multiple of 16 */
  const void* scores; /* read: half [rows][stride], at a multiple of 16 */
  void* state; /* read and written: i32 [rows][516 + (132 * (up(groups, 16384) / 16384))], at a multiple of 4 */
  void* chosen; /* read and written: i32 [rows][512], at a multiple of 4 */
} attention_latent_counts_t;
DOORS_CHECK(sizeof(attention_latent_counts_t) == 56, "layout");
DOORS_CHECK(offsetof(attention_latent_counts_t, chosen) == 48, "layout");
int32_t attention_latent_counts(const attention_latent_counts_t* d, void* queue);

/* Stable ascending positions of the greatest 512, lower group first on a tie */
typedef struct attention_latent_pick_t {
  int32_t rows; /* 1..=4092 */
  int32_t groups; /* 1..=1048576 */
  int32_t stride; /* 1..=1048576 */
  int32_t ratio; /* 1..=2 */
  const void* positions; /* read: u64 [rows], at a multiple of 8 */
  const void* valid; /* read: u8 [rows], at a multiple of 16 */
  const void* scores; /* read: half [rows][stride], at a multiple of 16 */
  void* state; /* read and written: i32 [rows][516 + (132 * (up(groups, 16384) / 16384))], at a multiple of 4 */
  void* chosen; /* read and written: i32 [rows][512], at a multiple of 4 */
} attention_latent_pick_t;
DOORS_CHECK(sizeof(attention_latent_pick_t) == 56, "layout");
DOORS_CHECK(offsetof(attention_latent_pick_t, chosen) == 48, "layout");
int32_t attention_latent_pick(const attention_latent_pick_t* d, void* queue);

/* INDEX_PLACE, gather these 560-byte questions in rank order */
typedef struct attention_latent_pack_t {
  int32_t rows; /* 1..=4092 */
  const void* query; /* read: half [rows][8][128], at a multiple of 16. E2M1 rounded per 32 */
  const void* weights; /* read: half [rows][8], at a multiple of 16 */
  void* packed; /* written: u8 [rows][560], at a multiple of 16 */
  void* status; /* read and written: u32 [1], at a multiple of 4. zero at start, nonzero means invalid input, stop */
} attention_latent_pack_t;
DOORS_CHECK(sizeof(attention_latent_pack_t) == 40, "layout");
DOORS_CHECK(offsetof(attention_latent_pack_t, status) == 32, "layout");
int32_t attention_latent_pack(const attention_latent_pack_t* d, void* queue);

/* Score one quarter of the places for four owners */
typedef struct attention_latent_place_t {
  int32_t rows; /* 1..=4092 */
  int32_t groups; /* 193..=1048576 */
  int32_t live; /* 0..=1048576 */
  int32_t rank; /* 0..=3 */
  int32_t first; /* 0..=4091. multiple of eight */
  int32_t count; /* 1..=4092 */
  int32_t part; /* 8..=1024. owner rows, multiple of eight, 4*part >= count */
  int32_t tile; /* 32..=4096. multiple of 32, tile*groups <= 2^25 */
  uint32_t orders[12];
  const void* asked; /* read: u8 [4][rows][560], at a multiple of 16 */
  const void* index; /* read: u8 [groups][68], at a multiple of 16 */
  void* table0; /* read and written: half [part][up(groups, 64)], at a multiple of 16 */
  void* table1; /* read and written: half [part][up(groups, 64)], at a multiple of 16 */
  void* table2; /* read and written: half [part][up(groups, 64)], at a multiple of 16 */
  void* table3; /* read and written: half [part][up(groups, 64)], at a multiple of 16 */
} attention_latent_place_t;
DOORS_CHECK(sizeof(attention_latent_place_t) == 128, "layout");
DOORS_CHECK(offsetof(attention_latent_place_t, table3) == 120, "layout");
int32_t attention_latent_place(const attention_latent_place_t* d, void* queue);

/* Send each rank's eight-head partials to the owners of these rows */
typedef struct attention_latent_push_t {
  int32_t rows; /* 32..=1024 */
  int32_t groups; /* 64..=524288 */
  int32_t live; /* 0..=524288 */
  int32_t rank; /* 0..=3 */
  uint32_t call; /* 1..=4294967295 */
  const void* query; /* read: half [rows][8][128], at a multiple of 16 */
  const void* weights; /* read: half [rows][8], at a multiple of 16 */
  const void* keys; /* read: half [groups][128], at a multiple of 16 */
  void* box0; /* read and written: u8 [71565312], at a multiple of 256 */
  void* box1; /* read and written: u8 [71565312], at a multiple of 256 */
  void* box2; /* read and written: u8 [71565312], at a multiple of 256 */
  void* box3; /* read and written: u8 [71565312], at a multiple of 256 */
} attention_latent_push_t;
DOORS_CHECK(sizeof(attention_latent_push_t) == 80, "layout");
DOORS_CHECK(offsetof(attention_latent_push_t, box3) == 72, "layout");
int32_t attention_latent_push(const attention_latent_push_t* d, void* queue);

/* INDEX_PUSH, add partials in FP32, even widths only */
typedef struct attention_latent_take_t {
  int32_t rows; /* 32..=1024 */
  int32_t groups; /* 64..=131071 */
  int32_t rank; /* 0..=3 */
  uint32_t call; /* 1..=4294967295 */
  int32_t tile; /* 4..=4096. multiple of four */
  uint64_t limit; /* 1..=4294967295. device cycles */
  const void* inbox; /* read: u8 [71565312], at a multiple of 256 */
  void* scores; /* written: half [rows / 4][groups], at a multiple of 16 */
  void* status; /* read and written: u32 [1], at a multiple of 4. nonzero call number on missing peer, stop */
} attention_latent_take_t;
DOORS_CHECK(sizeof(attention_latent_take_t) == 56, "layout");
DOORS_CHECK(offsetof(attention_latent_take_t, status) == 48, "layout");
int32_t attention_latent_take(const attention_latent_take_t* d, void* queue);

/* INDEX_LONG, same piece orders as latent_place, padded even score stride */
typedef struct attention_latent_long_t {
  int32_t rows; /* 32..=1024 */
  int32_t groups; /* 131072..=524288 */
  int32_t rank; /* 0..=3 */
  uint32_t call; /* 1..=4294967295 */
  int32_t tile; /* 4..=4096. multiple of four */
  uint64_t limit; /* 1..=4294967295. device cycles */
  uint32_t orders[12];
  const void* inbox; /* read: u8 [71565312], at a multiple of 256 */
  void* scores; /* written: half [rows / 4][up(groups, 2)], at a multiple of 16 */
  void* status; /* read and written: u32 [1], at a multiple of 4. nonzero call number on missing peer, stop */
} attention_latent_long_t;
DOORS_CHECK(sizeof(attention_latent_long_t) == 104, "layout");
DOORS_CHECK(offsetof(attention_latent_long_t, status) == 96, "layout");
int32_t attention_latent_long(const attention_latent_long_t* d, void* queue);

/* Grouped FP16 prompt product with ordered FP32 sums */
typedef struct attention_latent_cut_t {
  int32_t rows; /* 1..=4092 */
  int32_t inner; /* 8..=15360. multiple of eight */
  int32_t columns; /* 8..=8192. multiple of eight */
  int32_t groups; /* 1..=2 */
  int32_t tile; /* 0..=3 */
  const void* input; /* read: half [rows][groups][inner], at a multiple of 16 */
  const void* matrix; /* read: half [inner][groups][columns], at a multiple of 16 */
  void* output; /* written: half [rows][groups][columns], at a multiple of 16 */
} attention_latent_cut_t;
DOORS_CHECK(sizeof(attention_latent_cut_t) == 48, "layout");
DOORS_CHECK(offsetof(attention_latent_cut_t, output) == 40, "layout");
int32_t attention_latent_cut(const attention_latent_cut_t* d, void* queue);

/* Layer 20, best 2048 blocks of eight including the newest */
typedef struct attention_latent_blocks_t {
  int32_t rows; /* 1..=4092 */
  int32_t groups; /* 1..=1048576 */
  int32_t stride; /* 1..=1048576 */
  const void* positions; /* read: u64 [rows], at a multiple of 8 */
  const void* valid; /* read: u8 [rows], at a multiple of 16 */
  const void* scores; /* read: half [rows][stride], at a multiple of 16 */
  void* blocks; /* written: i32 [rows][2048], at a multiple of 4 */
  void* peaks; /* work space: u16 [rows][up(groups, 8) / 8], at a multiple of 16 */
} attention_latent_blocks_t;
DOORS_CHECK(sizeof(attention_latent_blocks_t) == 56, "layout");
DOORS_CHECK(offsetof(attention_latent_blocks_t, peaks) == 48, "layout");
int32_t attention_latent_blocks(const attention_latent_blocks_t* d, void* queue);

/* Best 512 groups within the layer 20 blocks */
typedef struct attention_latent_refine_t {
  int32_t rows; /* 1..=4092 */
  int32_t groups; /* 1..=1048576 */
  int32_t stride; /* 1..=1048576 */
  const void* positions; /* read: u64 [rows], at a multiple of 8 */
  const void* valid; /* read: u8 [rows], at a multiple of 16 */
  const void* scores; /* read: half [rows][stride], at a multiple of 16 */
  const void* blocks; /* read: i32 [rows][2048], at a multiple of 4 */
  void* chosen; /* written: i32 [rows][512], at a multiple of 4 */
  void* status; /* read and written: u32 [1], at a multiple of 4. set first fault on an invalid shortlist index */
} attention_latent_refine_t;
DOORS_CHECK(sizeof(attention_latent_refine_t) == 64, "layout");
DOORS_CHECK(offsetof(attention_latent_refine_t, status) == 56, "layout");
int32_t attention_latent_refine(const attention_latent_refine_t* d, void* queue);

/* Round a dense input through E4M3 with one scale per 32 */
typedef struct attention_latent_fp8_t {
  int32_t rows; /* 1..=4092 */
  int32_t columns; /* 32..=15360. multiple of 32 */
  const void* input; /* read: half [rows][columns], at a multiple of 16 */
  void* output; /* written: half [rows][columns], at a multiple of 16 */
} attention_latent_fp8_t;
DOORS_CHECK(sizeof(attention_latent_fp8_t) == 24, "layout");
DOORS_CHECK(offsetof(attention_latent_fp8_t, output) == 16, "layout");
int32_t attention_latent_fp8(const attention_latent_fp8_t* d, void* queue);

/* Normalize, rotate last 64, round in groups of 32 to E4M3 */
typedef struct attention_latent_window32_t {
  int32_t rows; /* 1..=4092 */
  const void* input; /* read: half [rows][512], at a multiple of 16 */
  const void* weight; /* read: f32 [512], at a multiple of 4 */
  const void* angles; /* read: f32 [rows][64], at a multiple of 4 */
  void* output; /* written: half [rows][512], at a multiple of 16 */
} attention_latent_window32_t;
DOORS_CHECK(sizeof(attention_latent_window32_t) == 40, "layout");
DOORS_CHECK(offsetof(attention_latent_window32_t, output) == 32, "layout");
int32_t attention_latent_window32(const attention_latent_window32_t* d, void* queue);

/* Sink softmax, multiply by the same keys, inverse turn and FP8 rounding by 32 */
typedef struct attention_latent_values32_t {
  int32_t rows; /* 1..=4092 */
  int32_t groups; /* 1..=1048576 */
  int32_t ratio; /* 1..=2 */
  const void* positions; /* read: u64 [rows], at a multiple of 8 */
  const void* valid; /* read: u8 [rows], at a multiple of 16 */
  const void* angles; /* read: f32 [rows][64], at a multiple of 4 */
  const void* ring; /* read: half [256][512], at a multiple of 16 */
  const void* window; /* read: half [rows][512], at a multiple of 16 */
  const void* chosen; /* read: i32 [rows][512], at a multiple of 4 */
  const void* cache; /* read: u8 [groups][288], at a multiple of 16 */
  const void* sink; /* read: f32 [16], at a multiple of 4 */
  const void* scores; /* read: f32 [rows][16][640], at a multiple of 4 */
  void* output; /* written: half [rows][16][512], at a multiple of 16 */
} attention_latent_values32_t;
DOORS_CHECK(sizeof(attention_latent_values32_t) == 96, "layout");
DOORS_CHECK(offsetof(attention_latent_values32_t, output) == 88, "layout");
int32_t attention_latent_values32(const attention_latent_values32_t* d, void* queue);

/* Rotated queries and FP8-rounded window keys, TP4 */
typedef struct attention_latent_t {
  int32_t rows; /* 1..=4092 */
  int32_t span; /* 1..=30000000 */
  int32_t indexed; /* 0..=1 */
  const void* meta; /* read: i32 [8], at a multiple of 4 */
  const void* matrix; /* read: u8 [span], at a multiple of 16. F qa[1280,5120], B qnorm[1280], F qb[8192,1280], F kv[512,5120], B knorm[512] */
  const void* hidden; /* read: half [rows][5120], at a multiple of 16 */
  void* low; /* written: half [rows][1280], at a multiple of 16. RMS(Wqa*x), also for index queries */
  void* query; /* written: half [rows][16][512], at a multiple of 16. rotate Wqb*low */
  void* window; /* written: half [rows][512], at a multiple of 16. rotate RMS(Wkv*x), then FP8 */
} attention_latent_t;
DOORS_CHECK(sizeof(attention_latent_t) == 64, "layout");
DOORS_CHECK(offsetof(attention_latent_t, window) == 56, "layout");
int32_t attention_latent(const attention_latent_t* d, void* queue);

/* Append complete groups only, with rollback by absolute position */
typedef struct attention_compress_t {
  int32_t rows; /* 1..=4092 */
  int32_t span; /* 1..=12000000 */
  int32_t ratio; /* 1..=2 */
  int32_t groups; /* 1..=1048576 */
  const void* meta; /* read: i32 [8], at a multiple of 4 */
  const void* matrix; /* read: u8 [span], at a multiple of 16. B kv[512,5120], if pairs B gate[512,5120], B norm[512], B wk[128,512], B k_norm[128] */
  const void* hidden; /* read: half [rows][5120], at a multiple of 16 */
  void* temp; /* work space: f32 [rows][1024], at a multiple of 4 */
  void* tails; /* read and written: f32 [256][2][512], at a multiple of 4; may be missing. raw kv,gate at even position p%256 for pairs */
  void* cache; /* read and written: u8 [groups][356], at a multiple of 16 */
} attention_compress_t;
DOORS_CHECK(sizeof(attention_compress_t) == 64, "layout");
DOORS_CHECK(offsetof(attention_compress_t, cache) == 56, "layout");
int32_t attention_compress(const attention_compress_t* d, void* queue);

/* Score complete groups and keep best 512 in position order */
typedef struct attention_select_t {
  int32_t rows; /* 1..=4092 */
  int32_t span; /* 1..=6000000 */
  int32_t ratio; /* 1..=2 */
  int32_t groups; /* 1..=1048576 */
  int32_t level; /* 0..=2. 0 pair, 1 make candidates, 2 filter by them */
  const void* meta; /* read: i32 [8], at a multiple of 4 */
  const void* matrix; /* read: u8 [span], at a multiple of 16. F qb[4096,1280], B weights[32,5120] */
  const void* hidden; /* read: half [rows][5120], at a multiple of 16 */
  const void* low; /* read: half [rows][1280], at a multiple of 16 */
  const void* cache; /* read: u8 [groups][356], at a multiple of 16 */
  void* blocks; /* read and written: i32 [rows][2048], at a multiple of 4; may be missing */
  void* chosen; /* written: i32 [rows][512], at a multiple of 4 */
  void* temp; /* work space: f32 [rows][8192], at a multiple of 4 */
} attention_select_t;
DOORS_CHECK(sizeof(attention_select_t) == 88, "layout");
DOORS_CHECK(offsetof(attention_select_t, temp) == 80, "layout");
int32_t attention_select(const attention_select_t* d, void* queue);

/* Sparse sink attention, inverse rotation and grouped output */
typedef struct attention_attend_t {
  int32_t rows; /* 1..=4092 */
  int32_t span; /* 1..=30000000 */
  int32_t groups; /* 1..=1048576 */
  int32_t draft; /* 0..=1 */
  const void* meta; /* read: i32 [8], at a multiple of 4 */
  const void* matrix; /* read: u8 [span], at a multiple of 16. f32 sink[16], F oa[2048,4096], F ob[5120,2048] */
  const void* query; /* read: half [rows][16][512], at a multiple of 16 */
  const void* window; /* read: half [rows][512], at a multiple of 16 */
  void* ring; /* read and written: half [256][512], at a multiple of 16 */
  const void* cache; /* read: u8 [groups][356], at a multiple of 16; may be missing */
  const void* chosen; /* read: i32 [rows][512], at a multiple of 4; may be missing */
  void* temp; /* work space: f32 [rows][8192 + 2048], at a multiple of 4 */
  void* partial; /* written: half [rows][5120], at a multiple of 16 */
} attention_attend_t;
DOORS_CHECK(sizeof(attention_attend_t) == 88, "layout");
DOORS_CHECK(offsetof(attention_attend_t, partial) == 80, "layout");
int32_t attention_attend(const attention_attend_t* d, void* queue);

/* Native index projection into the four partitions of latent_ask */
typedef struct attention_latent_frame_t {
  int32_t rows; /* 1..=6 */
  int32_t first; /* 0..=4091 */
  int32_t span; /* 1..=6000000 */
  int32_t narrow;
  const void* meta; /* read: i32 [8], at a multiple of 4 */
  const void* matrix; /* read: u8 [span], at a multiple of 16 */
  const void* hidden; /* read: half [rows][5120], at a multiple of 16 */
  const void* low; /* read: half [rows][1280], at a multiple of 16 */
  void* positions; /* written: u64 [6], at a multiple of 8 */
  void* valid; /* written: u8 [6], at a multiple of 16 */
  void* query; /* written: half [4][6][8][128], at a multiple of 16 */
  void* weights; /* written: half [4][6][8], at a multiple of 16 */
  void* temp; /* work space: f32 [6][8192], at a multiple of 4 */
  void* stats; /* written: u64 [4], at a multiple of 8 */
} attention_latent_frame_t;
DOORS_CHECK(sizeof(attention_latent_frame_t) == 96, "layout");
DOORS_CHECK(offsetof(attention_latent_frame_t, stats) == 88, "layout");
int32_t attention_latent_frame(const attention_latent_frame_t* d, void* queue);

/* Score four local head partitions over interleaved keys */
typedef struct attention_latent_scan_t {
  int32_t groups; /* 1..=1048576 */
  int32_t ratio; /* 1..=2 */
  int32_t capacity; /* 1..=1048576 */
  const void* positions; /* read: u64 [6], at a multiple of 8 */
  const void* valid; /* read: u8 [6], at a multiple of 16 */
  const void* query; /* read: half [4][6][8][128], at a multiple of 16 */
  const void* weights; /* read: half [4][6][8], at a multiple of 16 */
  const void* cache; /* read: u8 [capacity][356], at a multiple of 16 */
  const void* blocks; /* read: i32 [6][2048], at a multiple of 4; may be missing */
  void* parts; /* written: u16 [4][6][up(groups, 512)], at a multiple of 16 */
  void* counts; /* written: i32 [4][12294], at a multiple of 4 */
  void* stats; /* read and written: u64 [4], at a multiple of 8 */
  void* mail; /* written: u8 [196704], at a multiple of 16 */
  void* status; /* read and written: u32 [1], at a multiple of 4. set first fault on an invalid shortlist index */
} attention_latent_scan_t;
DOORS_CHECK(sizeof(attention_latent_scan_t) == 104, "layout");
DOORS_CHECK(offsetof(attention_latent_scan_t, status) == 96, "layout");
int32_t attention_latent_scan(const attention_latent_scan_t* d, void* queue);

/* OWN6 rank-ordered half scores and per-quarter histograms */
typedef struct attention_latent_sum_t {
  int32_t groups; /* 1..=1048576 */
  int32_t ratio; /* 1..=2 */
  const void* positions; /* read: u64 [6], at a multiple of 8 */
  const void* valid; /* read: u8 [6], at a multiple of 16 */
  const void* parts; /* read: u16 [4][6][up(groups, 512)], at a multiple of 16 */
  void* counts; /* read and written: i32 [4][12294], at a multiple of 4 */
  void* sums; /* written: u16 [4][6][up(groups, 512) / 4], at a multiple of 16 */
  void* scores; /* written: half [6][up(groups, 512)], at a multiple of 16; may be missing */
} attention_latent_sum_t;
DOORS_CHECK(sizeof(attention_latent_sum_t) == 56, "layout");
DOORS_CHECK(offsetof(attention_latent_sum_t, scores) == 48, "layout");
int32_t attention_latent_sum(const attention_latent_sum_t* d, void* queue);

/* Post scores into the inbox of latent_best on this card */
typedef struct attention_latent_post_t {
  int32_t groups; /* 1..=1048576 */
  int32_t ratio; /* 1..=2 */
  const void* positions; /* read: u64 [6], at a multiple of 8 */
  const void* valid; /* read: u8 [6], at a multiple of 16 */
  const void* sums; /* read: u16 [4][6][up(groups, 512) / 4], at a multiple of 16 */
  void* counts; /* read and written: i32 [4][12294], at a multiple of 4 */
  void* mail; /* read and written: u8 [196704], at a multiple of 16 */
} attention_latent_post_t;
DOORS_CHECK(sizeof(attention_latent_post_t) == 48, "layout");
DOORS_CHECK(offsetof(attention_latent_post_t, mail) == 40, "layout");
int32_t attention_latent_post(const attention_latent_post_t* d, void* queue);

/* Restore absolute group ids from layer 20 blocks */
typedef struct attention_latent_remap_t {
  int32_t rows; /* 1..=6 */
  const void* blocks; /* read: i32 [rows][2048], at a multiple of 4 */
  void* chosen; /* read and written: i32 [rows][512], at a multiple of 4 */
} attention_latent_remap_t;
DOORS_CHECK(sizeof(attention_latent_remap_t) == 24, "layout");
DOORS_CHECK(offsetof(attention_latent_remap_t, chosen) == 16, "layout");
int32_t attention_latent_remap(const attention_latent_remap_t* d, void* queue);

/* Interleaved index, window and compressed keys, six rows through inverse rotation and FP8 */
typedef struct attention_latent_mixed_t {
  void* status; /* read and written: u32 [1], at a multiple of 4. first fault in this rank's exchange header */
  const void* query; /* read: half [6][16][512], at a multiple of 16 */
  const void* raw; /* read: half [6][512], at a multiple of 16 */
  const void* norm; /* read: f32 [512], at a multiple of 4 */
  void* ring; /* read and written: half [256][512], at a multiple of 16 */
  const void* positions; /* read: u64 [6], at a multiple of 8 */
  const void* valid; /* read: u8 [6], at a multiple of 16 */
  const void* sink; /* read: f32 [16], at a multiple of 4 */
  const void* angles; /* read: f32 [6][64], at a multiple of 4 */
  int32_t groups; /* 1..=1048576 */
  int32_t ratio; /* 1..=2 */
  const void* chosen; /* read: i32 [6][512], at a multiple of 4. absolute ids in cache, -1 for unused */
  const void* cache; /* read: u8 [groups][356], at a multiple of 16 */
  void* scores; /* read and written: u32 [6][16][640], at a multiple of 4. all bits set before and after */
  void* taken; /* read and written: u32 [6][2][4], at a multiple of 4. zero before and after */
  void* made; /* read and written: half [7][512], at a multiple of 16. last row always zero */
  void* output; /* written: half [6][16][512], at a multiple of 16 */
  int32_t late; /* 0..=6 */
  const void* sums; /* read: f32 [6][80][32], at a multiple of 16; may be missing */
  const void* half; /* read: u8 [1976832], at a multiple of 256; may be missing */
  void* pre; /* written: f32 [late][4], at a multiple of 16; may be missing */
  void* mix; /* written: f32 [late][20], at a multiple of 16; may be missing */
} attention_latent_mixed_t;
DOORS_CHECK(sizeof(attention_latent_mixed_t) == 168, "layout");
DOORS_CHECK(offsetof(attention_latent_mixed_t, mix) == 160, "layout");
int32_t attention_latent_mixed(const attention_latent_mixed_t* d, void* queue);

/* Interleaved index, window and compressed keys, up to eight rows of up to four chats in one launch */
typedef struct attention_eight_mixed_t {
  void* status; /* read and written: u32 [1], at a multiple of 4 */
  int32_t rows; /* 1..=8 */
  int32_t counts[4]; /* 0..=6 */
  int32_t groups; /* 1..=1048576 */
  int32_t ratio; /* 1..=2 */
  const void* query; /* read: half [rows][16][512], at a multiple of 16 */
  const void* raw; /* read: half [rows][512], at a multiple of 16 */
  const void* norm; /* read: f32 [512], at a multiple of 16 */
  const void* sink; /* read: f32 [16], at a multiple of 4 */
  const void* chosen; /* read: i32 [rows][512], at a multiple of 4 */
  void* ring0; /* read and written: half [256][512], at a multiple of 16 */
  void* ring1; /* read and written: half [256][512], at a multiple of 16; may be missing */
  void* ring2; /* read and written: half [256][512], at a multiple of 16; may be missing */
  void* ring3; /* read and written: half [256][512], at a multiple of 16; may be missing */
  const void* positions0; /* read: u64 [6], at a multiple of 8 */
  const void* positions1; /* read: u64 [6], at a multiple of 8; may be missing */
  const void* positions2; /* read: u64 [6], at a multiple of 8; may be missing */
  const void* positions3; /* read: u64 [6], at a multiple of 8; may be missing */
  const void* valid0; /* read: u8 [6], at a multiple of 16 */
  const void* valid1; /* read: u8 [6], at a multiple of 16; may be missing */
  const void* valid2; /* read: u8 [6], at a multiple of 16; may be missing */
  const void* valid3; /* read: u8 [6], at a multiple of 16; may be missing */
  const void* angles0; /* read: f32 [6][64], at a multiple of 16 */
  const void* angles1; /* read: f32 [6][64], at a multiple of 16; may be missing */
  const void* angles2; /* read: f32 [6][64], at a multiple of 16; may be missing */
  const void* angles3; /* read: f32 [6][64], at a multiple of 16; may be missing */
  const void* cache0; /* read: u8 [groups][356], at a multiple of 4 */
  const void* cache1; /* read: u8 [groups][356], at a multiple of 4; may be missing */
  const void* cache2; /* read: u8 [groups][356], at a multiple of 4; may be missing */
  const void* cache3; /* read: u8 [groups][356], at a multiple of 4; may be missing */
  void* scores; /* read and written: u32 [8][16][640], at a multiple of 16 */
  void* taken; /* read and written: u32 [8][2][4], at a multiple of 4 */
  const void* zero; /* read: half [512], at a multiple of 16 */
  void* output; /* written: half [8][16][512], at a multiple of 16 */
} attention_eight_mixed_t;
DOORS_CHECK(sizeof(attention_eight_mixed_t) == 272, "layout");
DOORS_CHECK(offsetof(attention_eight_mixed_t, output) == 264, "layout");
int32_t attention_eight_mixed(const attention_eight_mixed_t* d, void* queue);

/* Window keys of layers 0 and 1, up to eight rows of up to four chats in one launch */
typedef struct attention_eight_near_t {
  void* status; /* read and written: u32 [1], at a multiple of 4 */
  int32_t rows; /* 1..=8 */
  int32_t counts[4]; /* 0..=6 */
  const void* query; /* read: half [rows][16][512], at a multiple of 16 */
  const void* raw; /* read: half [rows][512], at a multiple of 16 */
  const void* norm; /* read: f32 [512], at a multiple of 16 */
  const void* sink; /* read: f32 [16], at a multiple of 4 */
  void* ring0; /* read and written: half [256][512], at a multiple of 16 */
  void* ring1; /* read and written: half [256][512], at a multiple of 16; may be missing */
  void* ring2; /* read and written: half [256][512], at a multiple of 16; may be missing */
  void* ring3; /* read and written: half [256][512], at a multiple of 16; may be missing */
  const void* positions0; /* read: u64 [6], at a multiple of 8 */
  const void* positions1; /* read: u64 [6], at a multiple of 8; may be missing */
  const void* positions2; /* read: u64 [6], at a multiple of 8; may be missing */
  const void* positions3; /* read: u64 [6], at a multiple of 8; may be missing */
  const void* valid0; /* read: u8 [6], at a multiple of 16 */
  const void* valid1; /* read: u8 [6], at a multiple of 16; may be missing */
  const void* valid2; /* read: u8 [6], at a multiple of 16; may be missing */
  const void* valid3; /* read: u8 [6], at a multiple of 16; may be missing */
  const void* angles0; /* read: f32 [6][64], at a multiple of 16 */
  const void* angles1; /* read: f32 [6][64], at a multiple of 16; may be missing */
  const void* angles2; /* read: f32 [6][64], at a multiple of 16; may be missing */
  const void* angles3; /* read: f32 [6][64], at a multiple of 16; may be missing */
  void* output; /* written: half [8][16][512], at a multiple of 16 */
} attention_eight_near_t;
DOORS_CHECK(sizeof(attention_eight_near_t) == 200, "layout");
DOORS_CHECK(offsetof(attention_eight_near_t, output) == 192, "layout");
int32_t attention_eight_near(const attention_eight_near_t* d, void* queue);

/* In one launch latent_mixed and both output products behind it, whose weights come while it reads */
typedef struct attention_latent_attend_t {
  void* status; /* read and written: u32 [1], at a multiple of 4. first fault in this rank's exchange header */
  const void* query; /* read: half [6][16][512], at a multiple of 16 */
  const void* raw; /* read: half [6][512], at a multiple of 16 */
  const void* norm; /* read: f32 [512], at a multiple of 16 */
  void* ring; /* read and written: half [256][512], at a multiple of 16 */
  const void* positions; /* read: u64 [6], at a multiple of 8 */
  const void* valid; /* read: u8 [6], at a multiple of 16 */
  const void* sink; /* read: f32 [16], at a multiple of 4 */
  const void* angles; /* read: f32 [6][64], at a multiple of 16 */
  int32_t groups; /* 1..=1048576 */
  int32_t ratio; /* 1..=2 */
  const void* chosen; /* read: i32 [6][512], at a multiple of 4. absolute ids in cache, -1 for unused */
  const void* cache; /* read: u8 [groups][356], at a multiple of 4 */
  void* scores; /* read and written: u32 [6][16][640], at a multiple of 16. all bits set before and after */
  void* taken; /* read and written: u32 [6][2][4], at a multiple of 4. zero before and after */
  void* made; /* read and written: half [7][512], at a multiple of 16. last row always zero */
  const void* codes0; /* read: u8 [1024][2048], at a multiple of 16 */
  const void* high0; /* read: u32 [1024][128], at a multiple of 16 */
  const void* scale0; /* read: half [1024][128][2], at a multiple of 16 */
  const void* codes1; /* read: u8 [1024][2048], at a multiple of 16 */
  const void* high1; /* read: u32 [1024][128], at a multiple of 16 */
  const void* scale1; /* read: half [1024][128][2], at a multiple of 16 */
  const void* codes2; /* read: u8 [5120][1024], at a multiple of 16 */
  const void* high2; /* read: u32 [5120][64], at a multiple of 16 */
  const void* scale2; /* read: half [5120][64][2], at a multiple of 16 */
  void* seen; /* read and written: u16 [6][8192], at a multiple of 16. the outputs of the reading and of the first product: all bits set before and after */
  void* mid; /* read and written: u16 [6][2048], at a multiple of 16 */
  void* laid; /* read and written: u32 [1], at a multiple of 4. zero before and after */
  void* output; /* written: half [6][5120], at a multiple of 16 */
  int32_t late; /* 0..=6 */
  const void* sums; /* read: f32 [6][80][32], at a multiple of 16; may be missing */
  const void* half; /* read: u8 [1976832], at a multiple of 256; may be missing */
  void* pre; /* written: f32 [late][4], at a multiple of 16; may be missing */
  void* mix; /* written: f32 [late][20], at a multiple of 16; may be missing */
} attention_latent_attend_t;
DOORS_CHECK(sizeof(attention_latent_attend_t) == 264, "layout");
DOORS_CHECK(offsetof(attention_latent_attend_t, mix) == 256, "layout");
int32_t attention_latent_attend(const attention_latent_attend_t* d, void* queue);

/* Six-row native projection before latent_near or latent_read */
typedef struct attention_latent_raw_t {
  int32_t rows; /* 1..=6 */
  int32_t span; /* 1..=30000000 */
  const void* matrix; /* read: u8 [span], at a multiple of 16 */
  const void* hidden; /* read: half [rows][5120], at a multiple of 16 */
  void* low; /* written: half [rows][1280], at a multiple of 16 */
  void* query; /* written: half [6][8192], at a multiple of 16 */
  void* raw; /* written: half [6][512], at a multiple of 16 */
  void* norm; /* written: f32 [512], at a multiple of 4 */
} attention_latent_raw_t;
DOORS_CHECK(sizeof(attention_latent_raw_t) == 56, "layout");
DOORS_CHECK(offsetof(attention_latent_raw_t, norm) == 48, "layout");
int32_t attention_latent_raw(const attention_latent_raw_t* d, void* queue);

/* Absolute row positions and turns, slower ones when indexed */
typedef struct attention_latent_clock_t {
  int32_t rows; /* 1..=6 */
  int32_t first; /* 0..=4091 */
  int32_t indexed;
  const void* meta; /* read: i32 [8], at a multiple of 4 */
  void* positions; /* written: u64 [6], at a multiple of 8 */
  void* valid; /* written: u8 [6], at a multiple of 16 */
  void* angles; /* written: f32 [6][64], at a multiple of 4 */
  void* scores; /* written: u32 [6][16][640], at a multiple of 4; may be missing */
  void* taken; /* written: u32 [6][2][4], at a multiple of 4; may be missing */
  void* made; /* written: half [7][512], at a multiple of 16; may be missing */
} attention_latent_clock_t;
DOORS_CHECK(sizeof(attention_latent_clock_t) == 72, "layout");
DOORS_CHECK(offsetof(attention_latent_clock_t, made) == 64, "layout");
int32_t attention_latent_clock(const attention_latent_clock_t* d, void* queue);

/* Absolute row positions and turns for up to four chats in one launch (indexed, and optionally non-indexed) */
typedef struct attention_eight_clock_t {
  int32_t counts[4]; /* 0..=6 */
  int32_t both;
  const void* meta0; /* read: i32 [8], at a multiple of 4 */
  const void* meta1; /* read: i32 [8], at a multiple of 4; may be missing */
  const void* meta2; /* read: i32 [8], at a multiple of 4; may be missing */
  const void* meta3; /* read: i32 [8], at a multiple of 4; may be missing */
  void* positions0; /* written: u64 [6], at a multiple of 8 */
  void* positions1; /* written: u64 [6], at a multiple of 8; may be missing */
  void* positions2; /* written: u64 [6], at a multiple of 8; may be missing */
  void* positions3; /* written: u64 [6], at a multiple of 8; may be missing */
  void* valid0; /* written: u8 [6], at a multiple of 16 */
  void* valid1; /* written: u8 [6], at a multiple of 16; may be missing */
  void* valid2; /* written: u8 [6], at a multiple of 16; may be missing */
  void* valid3; /* written: u8 [6], at a multiple of 16; may be missing */
  void* angles0; /* written: f32 [6][64], at a multiple of 16 */
  void* angles1; /* written: f32 [6][64], at a multiple of 16; may be missing */
  void* angles2; /* written: f32 [6][64], at a multiple of 16; may be missing */
  void* angles3; /* written: f32 [6][64], at a multiple of 16; may be missing */
  void* near_positions0; /* written: u64 [6], at a multiple of 8; may be missing */
  void* near_positions1; /* written: u64 [6], at a multiple of 8; may be missing */
  void* near_positions2; /* written: u64 [6], at a multiple of 8; may be missing */
  void* near_positions3; /* written: u64 [6], at a multiple of 8; may be missing */
  void* near_valid0; /* written: u8 [6], at a multiple of 16; may be missing */
  void* near_valid1; /* written: u8 [6], at a multiple of 16; may be missing */
  void* near_valid2; /* written: u8 [6], at a multiple of 16; may be missing */
  void* near_valid3; /* written: u8 [6], at a multiple of 16; may be missing */
  void* near_angles0; /* written: f32 [6][64], at a multiple of 16; may be missing */
  void* near_angles1; /* written: f32 [6][64], at a multiple of 16; may be missing */
  void* near_angles2; /* written: f32 [6][64], at a multiple of 16; may be missing */
  void* near_angles3; /* written: f32 [6][64], at a multiple of 16; may be missing */
} attention_eight_clock_t;
DOORS_CHECK(sizeof(attention_eight_clock_t) == 248, "layout");
DOORS_CHECK(offsetof(attention_eight_clock_t, near_angles3) == 240, "layout");
int32_t attention_eight_clock(const attention_eight_clock_t* d, void* queue);

/* Native grouped and back projections of the six-row read */
typedef struct attention_latent_finish_t {
  int32_t rows; /* 1..=6 */
  int32_t span; /* 1..=30000000 */
  const void* matrix; /* read: u8 [span], at a multiple of 16 */
  const void* seen; /* read: half [6][8192], at a multiple of 16 */
  void* temp; /* work space: f32 [rows][10240], at a multiple of 4 */
  void* partial; /* written: half [rows][5120], at a multiple of 16 */
} attention_latent_finish_t;
DOORS_CHECK(sizeof(attention_latent_finish_t) == 40, "layout");
DOORS_CHECK(offsetof(attention_latent_finish_t, partial) == 32, "layout");
int32_t attention_latent_finish(const attention_latent_finish_t* d, void* queue);

/* All Q8 split tiles on one rank, using a local box */
typedef struct attention_latent_solo_t {
  void* status; /* read and written: u32 [1], at a multiple of 4. first fault in this rank's exchange header */
  int32_t rows; /* 1..=6 */
  const void* hidden; /* read: half [rows][5120], at a multiple of 16 */
  const void* qa; /* read: u8 [1280][5120], at a multiple of 16 */
  const void* qa_scale; /* read: half [1280][160][2], at a multiple of 16 */
  const void* kv; /* read: u8 [512][5120], at a multiple of 16 */
  const void* kv_scale; /* read: half [512][160][2], at a multiple of 16 */
  const void* norm; /* read: f32 [1280], at a multiple of 4 */
  void* work; /* work space: u16 [6][1792], at a multiple of 16 */
  void* low; /* written: half [6][1280], at a multiple of 16 */
  void* raw; /* written: half [6][512], at a multiple of 16 */
} attention_latent_solo_t;
DOORS_CHECK(sizeof(attention_latent_solo_t) == 88, "layout");
DOORS_CHECK(offsetof(attention_latent_solo_t, raw) == 80, "layout");
int32_t attention_latent_solo(const attention_latent_solo_t* d, void* queue);

/* Set group angles, snapshot a partial pair and reset tile counters */
typedef struct attention_latent_reset_t {
  void* status; /* read and written: u32 [1], at a multiple of 4. first fault in this rank's exchange header */
  int32_t rows; /* 1..=4092 */
  const void* meta; /* read: i32 [8], at a multiple of 4 */
  void* state; /* written: u8 [up(rows, 6) / 6][26144], at a multiple of 16 */
  void* positions; /* written: u64 [rows], at a multiple of 8 */
  void* valid; /* written: u8 [rows], at a multiple of 16 */
  void* angles; /* written: f32 [rows + 1][64], at a multiple of 4 */
  void* partial; /* written: f32 [2][512], at a multiple of 4; may be missing */
  const void* tails; /* read: f32 [256][2][512], at a multiple of 4; may be missing */
} attention_latent_reset_t;
DOORS_CHECK(sizeof(attention_latent_reset_t) == 72, "layout");
DOORS_CHECK(offsetof(attention_latent_reset_t, tails) == 64, "layout");
int32_t attention_latent_reset(const attention_latent_reset_t* d, void* queue);

/* Append complete groups of compressed keys at absolute positions */
typedef struct attention_latent_append_t {
  void* status; /* read and written: u32 [1], at a multiple of 4. first fault in this rank's exchange header */
  int32_t rows; /* 1..=4092 */
  int32_t ratio; /* 1..=2 */
  int32_t groups; /* 1..=1048576 */
  void* state; /* read and written: u8 [up(rows, 6) / 6][26144], at a multiple of 16 */
  const void* positions; /* read: u64 [rows], at a multiple of 8 */
  const void* valid; /* read: u8 [rows], at a multiple of 16 */
  const void* angles; /* read: f32 [rows + 1][64], at a multiple of 4 */
  const void* norm; /* read: f32 [512], at a multiple of 4 */
  const void* key_norm; /* read: f32 [128], at a multiple of 4 */
  const void* wk; /* read: f32 [8][4][16][32][4], at a multiple of 4 */
  const void* partial; /* read: f32 [2][512], at a multiple of 4; may be missing */
  void* tails; /* read and written: f32 [256][2][512], at a multiple of 4; may be missing */
  void* cache; /* read and written: u8 [groups][356], at a multiple of 16 */
  void* compact; /* written: half [rows][512], at a multiple of 16 */
  void* turned; /* written: half [rows][128], at a multiple of 16 */
} attention_latent_append_t;
DOORS_CHECK(sizeof(attention_latent_append_t) == 120, "layout");
DOORS_CHECK(offsetof(attention_latent_append_t, turned) == 112, "layout");
int32_t attention_latent_append(const attention_latent_append_t* d, void* queue);

/* Score eight heads and post striped partials, six rows */
typedef struct attention_latent_seek_mixed_t {
  int32_t rank; /* 0..=3 */
  int32_t groups; /* 1..=1048576 */
  int32_t ratio; /* 1..=2 */
  const void* positions; /* read: u64 [6], at a multiple of 8 */
  const void* valid; /* read: u8 [6], at a multiple of 16 */
  const void* query; /* read: half [6][8][128], at a multiple of 16 */
  const void* weights; /* read: half [6][8], at a multiple of 16 */
  int32_t capacity; /* 1..=1048576 */
  const void* cache; /* read: u8 [capacity][356], at a multiple of 16 */
  const void* blocks; /* read: i32 [6][2048], at a multiple of 4; may be missing */
  void* box0; /* read and written: u16 [6][up(groups, 512)], at a multiple of 16 */
  void* box1; /* read and written: u16 [6][up(groups, 512)], at a multiple of 16 */
  void* box2; /* read and written: u16 [6][up(groups, 512)], at a multiple of 16 */
  void* box3; /* read and written: u16 [6][up(groups, 512)], at a multiple of 16 */
  void* stats; /* read and written: u64 [4], at a multiple of 8 */
  void* counts; /* written: i32 [12294], at a multiple of 4 */
  void* status; /* read and written: u32 [1], at a multiple of 4. set first fault on an invalid shortlist index */
} attention_latent_seek_mixed_t;
DOORS_CHECK(sizeof(attention_latent_seek_mixed_t) == 128, "layout");
DOORS_CHECK(offsetof(attention_latent_seek_mixed_t, status) == 120, "layout");
int32_t attention_latent_seek_mixed(const attention_latent_seek_mixed_t* d, void* queue);

/* Angles of the index questions and visible positions in a full or restricted index */
typedef struct attention_latent_index_clock_t {
  int32_t rows; /* 1..=6 */
  int32_t narrow;
  const void* meta; /* read: i32 [8], at a multiple of 4 */
  void* positions; /* written: u64 [6], at a multiple of 8 */
  void* valid; /* written: u8 [6], at a multiple of 16 */
  void* angles; /* written: f32 [6][64], at a multiple of 4 */
  void* stats; /* written: u64 [4], at a multiple of 8 */
  void* query; /* written: half [6][8][128], at a multiple of 16. clear padded rows before ASK */
  void* weights; /* written: half [6][8], at a multiple of 16 */
} attention_latent_index_clock_t;
DOORS_CHECK(sizeof(attention_latent_index_clock_t) == 64, "layout");
DOORS_CHECK(offsetof(attention_latent_index_clock_t, weights) == 56, "layout");
int32_t attention_latent_index_clock(const attention_latent_index_clock_t* d, void* queue);

/* Index clock, queries, and head weights for up to eight rows of up to four chats in one launch */
typedef struct attention_eight_index_ask_t {
  int32_t rows; /* 1..=8 */
  int32_t counts[4]; /* 0..=6 */
  int32_t narrow;
  const void* meta0; /* read: i32 [8], at a multiple of 4 */
  const void* meta1; /* read: i32 [8], at a multiple of 4; may be missing */
  const void* meta2; /* read: i32 [8], at a multiple of 4; may be missing */
  const void* meta3; /* read: i32 [8], at a multiple of 4; may be missing */
  const void* low; /* read: half [rows][1280], at a multiple of 16 */
  const void* matrix; /* read: half [1024][1280], at a multiple of 16 */
  const void* hidden; /* read: half [rows][5120], at a multiple of 16 */
  const void* project; /* read: half [8][5120], at a multiple of 16 */
  void* positions; /* written: u64 [8], at a multiple of 8 */
  void* valid; /* written: u8 [8], at a multiple of 16 */
  void* stats; /* written: u64 [4], at a multiple of 8 */
  void* query; /* written: half [8][8][128], at a multiple of 16 */
  void* weights; /* written: half [8][8], at a multiple of 16 */
} attention_eight_index_ask_t;
DOORS_CHECK(sizeof(attention_eight_index_ask_t) == 128, "layout");
DOORS_CHECK(offsetof(attention_eight_index_ask_t, weights) == 120, "layout");
int32_t attention_eight_index_ask(const attention_eight_index_ask_t* d, void* queue);

/* Layer 20 OWN6 tells all four cards the largest of each four neighbouring sums, as the block search orders them */
typedef struct attention_latent_share_t {
  void* status; /* read and written: u32 [1], at a multiple of 4. first fault in this rank's exchange header */
  int32_t rank; /* 0..=3 */
  int32_t groups; /* 1..=1048576 */
  int32_t ratio; /* 1..=2 */
  const void* positions; /* read: u64 [6], at a multiple of 8 */
  const void* valid; /* read: u8 [6], at a multiple of 16 */
  void* inbox; /* read and written: u16 [6][up(groups, 512)], at a multiple of 16 */
  void* counts; /* read and written: i32 [12294], at a multiple of 4 */
  void* sums; /* written: u16 [6][up(groups, 512) / 4], at a multiple of 16 */
  void* table0; /* read and written: u16 [6][up(groups, 512) / 4], at a multiple of 16 */
  void* table1; /* read and written: u16 [6][up(groups, 512) / 4], at a multiple of 16 */
  void* table2; /* read and written: u16 [6][up(groups, 512) / 4], at a multiple of 16 */
  void* table3; /* read and written: u16 [6][up(groups, 512) / 4], at a multiple of 16 */
} attention_latent_share_t;
DOORS_CHECK(sizeof(attention_latent_share_t) == 96, "layout");
DOORS_CHECK(offsetof(attention_latent_share_t, table3) == 88, "layout");
int32_t attention_latent_share(const attention_latent_share_t* d, void* queue);

/* Layer 20, latent_blocks for a round, from the tables of latent_share */
typedef struct attention_latent_short_t {
  int32_t rows; /* 1..=6 */
  int32_t groups; /* 1..=1048576 */
  const void* positions; /* read: u64 [rows], at a multiple of 8 */
  const void* valid; /* read: u8 [rows], at a multiple of 16 */
  const void* fours; /* read: u16 [rows][up(groups, 512) / 4], at a multiple of 4 */
  void* blocks; /* written: i32 [rows][2048], at a multiple of 4 */
} attention_latent_short_t;
DOORS_CHECK(sizeof(attention_latent_short_t) == 40, "layout");
DOORS_CHECK(offsetof(attention_latent_short_t, blocks) == 32, "layout");
int32_t attention_latent_short(const attention_latent_short_t* d, void* queue);

/* Score eight heads and post striped partials for up to four chats and eight rows, proportional to each chat's length */
typedef struct attention_eight_seek_mixed_t {
  void* status; /* read and written: u32 [1], at a multiple of 4 */
  int32_t rank; /* 0..=3 */
  int32_t rows; /* 1..=8 */
  int32_t counts_chat[4]; /* 0..=6 */
  int32_t groups; /* 1..=1048576 */
  int32_t ratio; /* 1..=2 */
  const void* positions; /* read: u64 [8], at a multiple of 8 */
  const void* valid; /* read: u8 [8], at a multiple of 16 */
  const void* query; /* read: half [8][8][128], at a multiple of 16 */
  const void* weights; /* read: half [8][8], at a multiple of 16 */
  int32_t capacity; /* 1..=1048576 */
  const void* cache0; /* read: u8 [capacity][356], at a multiple of 16 */
  const void* cache1; /* read: u8 [capacity][356], at a multiple of 16; may be missing */
  const void* cache2; /* read: u8 [capacity][356], at a multiple of 16; may be missing */
  const void* cache3; /* read: u8 [capacity][356], at a multiple of 16; may be missing */
  const void* blocks; /* read: i32 [rows][2048], at a multiple of 4; may be missing */
  void* box0; /* read and written: u16 [8][up(groups, 512)], at a multiple of 16 */
  void* box1; /* read and written: u16 [8][up(groups, 512)], at a multiple of 16 */
  void* box2; /* read and written: u16 [8][up(groups, 512)], at a multiple of 16 */
  void* box3; /* read and written: u16 [8][up(groups, 512)], at a multiple of 16 */
  void* stats; /* read and written: u64 [4], at a multiple of 8 */
  void* counts; /* written: i32 [16392], at a multiple of 4 */
} attention_eight_seek_mixed_t;
DOORS_CHECK(sizeof(attention_eight_seek_mixed_t) == 168, "layout");
DOORS_CHECK(offsetof(attention_eight_seek_mixed_t, counts) == 160, "layout");
int32_t attention_eight_seek_mixed(const attention_eight_seek_mixed_t* d, void* queue);

/* Sum four cards' striped partials for this rank's quarter, up to eight rows of up to four chats */
typedef struct attention_eight_own_t {
  void* status; /* read and written: u32 [1], at a multiple of 4 */
  int32_t rank; /* 0..=3 */
  int32_t rows; /* 1..=8 */
  int32_t counts_chat[4]; /* 0..=6 */
  int32_t groups; /* 1..=1048576 */
  int32_t ratio; /* 1..=2 */
  const void* positions; /* read: u64 [8], at a multiple of 8 */
  const void* valid; /* read: u8 [8], at a multiple of 16 */
  void* inbox; /* read and written: u16 [8][up(groups, 512)], at a multiple of 16 */
  void* counts; /* read and written: i32 [16392], at a multiple of 4 */
  void* sums; /* written: u16 [8][up(groups, 512) / 4], at a multiple of 16 */
} attention_eight_own_t;
DOORS_CHECK(sizeof(attention_eight_own_t) == 80, "layout");
DOORS_CHECK(offsetof(attention_eight_own_t, sums) == 72, "layout");
int32_t attention_eight_own(const attention_eight_own_t* d, void* queue);

/* Layer 20 eight_own plus four-neighbour score maxima to all four cards, up to eight rows */
typedef struct attention_eight_share_t {
  void* status; /* read and written: u32 [1], at a multiple of 4 */
  int32_t rank; /* 0..=3 */
  int32_t rows; /* 1..=8 */
  int32_t counts_chat[4]; /* 0..=6 */
  int32_t groups; /* 1..=1048576 */
  int32_t ratio; /* 1..=2 */
  const void* positions; /* read: u64 [8], at a multiple of 8 */
  const void* valid; /* read: u8 [8], at a multiple of 16 */
  void* inbox; /* read and written: u16 [8][up(groups, 512)], at a multiple of 16 */
  void* counts; /* read and written: i32 [16392], at a multiple of 4 */
  void* sums; /* written: u16 [8][up(groups, 512) / 4], at a multiple of 16 */
  void* table0; /* read and written: u16 [8][up(groups, 512) / 4], at a multiple of 16 */
  void* table1; /* read and written: u16 [8][up(groups, 512) / 4], at a multiple of 16 */
  void* table2; /* read and written: u16 [8][up(groups, 512) / 4], at a multiple of 16 */
  void* table3; /* read and written: u16 [8][up(groups, 512) / 4], at a multiple of 16 */
} attention_eight_share_t;
DOORS_CHECK(sizeof(attention_eight_share_t) == 112, "layout");
DOORS_CHECK(offsetof(attention_eight_share_t, table3) == 104, "layout");
int32_t attention_eight_share(const attention_eight_share_t* d, void* queue);

/* Post this rank's top-512 candidates into all four cards' 8-row mailboxes */
typedef struct attention_eight_send_t {
  int32_t rank; /* 0..=3 */
  int32_t rows; /* 1..=8 */
  int32_t groups; /* 1..=1048576 */
  int32_t ratio; /* 1..=2 */
  int32_t told;
  const void* positions; /* read: u64 [8], at a multiple of 8 */
  const void* valid; /* read: u8 [8], at a multiple of 16 */
  const void* sums; /* read: u16 [8][up(groups, 512) / 4], at a multiple of 16 */
  void* counts; /* read and written: i32 [16392], at a multiple of 4 */
  void* mail0; /* read and written: u8 [262272], at a multiple of 16 */
  void* mail1; /* read and written: u8 [262272], at a multiple of 16 */
  void* mail2; /* read and written: u8 [262272], at a multiple of 16 */
  void* mail3; /* read and written: u8 [262272], at a multiple of 16 */
} attention_eight_send_t;
DOORS_CHECK(sizeof(attention_eight_send_t) == 88, "layout");
DOORS_CHECK(offsetof(attention_eight_send_t, mail3) == 80, "layout");
int32_t attention_eight_send(const attention_eight_send_t* d, void* queue);

/* Fused eight_own/share + eight_send in one 80-block cooperative launch, up to eight rows of up to four chats */
typedef struct attention_eight_contend_t {
  void* status; /* read and written: u32 [1], at a multiple of 4 */
  int32_t rank; /* 0..=3 */
  int32_t rows; /* 1..=8 */
  int32_t counts_chat[4]; /* 0..=6 */
  int32_t groups; /* 1..=1048576 */
  int32_t ratio; /* 1..=2 */
  const void* positions; /* read: u64 [8], at a multiple of 8 */
  const void* valid; /* read: u8 [8], at a multiple of 16 */
  void* inbox; /* read and written: u16 [8][up(groups, 512)], at a multiple of 16 */
  void* counts; /* read and written: i32 [16392], at a multiple of 4 */
  void* sums; /* work space: u16 [8][up(groups, 512) / 4], at a multiple of 16 */
  void* table0; /* read and written: u16 [8][up(groups, 512) / 4], at a multiple of 16; may be missing */
  void* table1; /* read and written: u16 [8][up(groups, 512) / 4], at a multiple of 16; may be missing */
  void* table2; /* read and written: u16 [8][up(groups, 512) / 4], at a multiple of 16; may be missing */
  void* table3; /* read and written: u16 [8][up(groups, 512) / 4], at a multiple of 16; may be missing */
  void* mail0; /* read and written: u8 [262272], at a multiple of 16 */
  void* mail1; /* read and written: u8 [262272], at a multiple of 16 */
  void* mail2; /* read and written: u8 [262272], at a multiple of 16 */
  void* mail3; /* read and written: u8 [262272], at a multiple of 16 */
} attention_eight_contend_t;
DOORS_CHECK(sizeof(attention_eight_contend_t) == 144, "layout");
DOORS_CHECK(offsetof(attention_eight_contend_t, mail3) == 136, "layout");
int32_t attention_eight_contend(const attention_eight_contend_t* d, void* queue);

/* Select ascending top-512 places from 8-row mailbox (<= 524800 groups), with optional block remap */
typedef struct attention_eight_best_t {
  void* status; /* read and written: u32 [1], at a multiple of 4 */
  int32_t rows; /* 1..=8 */
  int32_t groups; /* 1..=524800 */
  int32_t ratio; /* 1..=2 */
  const void* positions; /* read: u64 [8], at a multiple of 8 */
  const void* valid; /* read: u8 [8], at a multiple of 16 */
  const void* blocks; /* read: i32 [rows][2048], at a multiple of 4; may be missing */
  void* mail; /* read and written: u8 [262272], at a multiple of 16 */
  void* chosen; /* written: i32 [rows][512], at a multiple of 4 */
} attention_eight_best_t;
DOORS_CHECK(sizeof(attention_eight_best_t) == 64, "layout");
DOORS_CHECK(offsetof(attention_eight_best_t, chosen) == 56, "layout");
int32_t attention_eight_best(const attention_eight_best_t* d, void* queue);

/* Select ascending top-512 places from 8-row mailbox (> 524800 groups), with optional block remap */
typedef struct attention_eight_wide_t {
  void* status; /* read and written: u32 [1], at a multiple of 4 */
  int32_t rows; /* 1..=8 */
  int32_t groups; /* 524801..=1048576 */
  int32_t ratio; /* 1..=2 */
  const void* positions; /* read: u64 [8], at a multiple of 8 */
  const void* valid; /* read: u8 [8], at a multiple of 16 */
  const void* blocks; /* read: i32 [rows][2048], at a multiple of 4; may be missing */
  void* mail; /* read and written: u8 [262272], at a multiple of 16 */
  void* chosen; /* written: i32 [rows][512], at a multiple of 4 */
} attention_eight_wide_t;
DOORS_CHECK(sizeof(attention_eight_wide_t) == 64, "layout");
DOORS_CHECK(offsetof(attention_eight_wide_t, chosen) == 56, "layout");
int32_t attention_eight_wide(const attention_eight_wide_t* d, void* queue);

/* Layer 20 top-2048 block shortlist from eight_share tables, up to eight rows */
typedef struct attention_eight_short_t {
  int32_t rows; /* 1..=8 */
  int32_t groups; /* 1..=1048576 */
  const void* positions; /* read: u64 [8], at a multiple of 8 */
  const void* valid; /* read: u8 [8], at a multiple of 16 */
  const void* fours; /* read: u16 [8][up(groups, 512) / 4], at a multiple of 4 */
  void* blocks; /* written: i32 [rows][2048], at a multiple of 4 */
} attention_eight_short_t;
DOORS_CHECK(sizeof(attention_eight_short_t) == 40, "layout");
DOORS_CHECK(offsetof(attention_eight_short_t, blocks) == 32, "layout");
int32_t attention_eight_short(const attention_eight_short_t* d, void* queue);

/* Both near (indexed=false) and indexed (indexed=true) clocks in one launch */
typedef struct attention_latent_clock_both_t {
  int32_t rows; /* 1..=6 */
  int32_t first; /* 0..=4091 */
  const void* meta; /* read: i32 [8], at a multiple of 4 */
  void* positions0; /* written: u64 [6], at a multiple of 8 */
  void* valid0; /* written: u8 [6], at a multiple of 16 */
  void* angles0; /* written: f32 [6][64], at a multiple of 4 */
  void* positions1; /* written: u64 [6], at a multiple of 8 */
  void* valid1; /* written: u8 [6], at a multiple of 16 */
  void* angles1; /* written: f32 [6][64], at a multiple of 4 */
} attention_latent_clock_both_t;
DOORS_CHECK(sizeof(attention_latent_clock_both_t) == 64, "layout");
DOORS_CHECK(offsetof(attention_latent_clock_both_t, angles1) == 56, "layout");
int32_t attention_latent_clock_both(const attention_latent_clock_both_t* d, void* queue);

/* Paired round key compressor: latent_reset + latent_pair + latent_append in one launch */
typedef struct attention_latent_compress_pair_t {
  void* status; /* read and written: u32 [1], at a multiple of 4 */
  int32_t rows; /* 1..=8 */
  int32_t groups; /* 1..=1048576 */
  const void* meta; /* read: i32 [8], at a multiple of 4 */
  const void* hidden; /* read: half [rows][5120], at a multiple of 16 */
  const void* matrix; /* read: u16 [64][2][8][2][320][8], at a multiple of 16 */
  const void* norm; /* read: f32 [512], at a multiple of 16 */
  const void* key_norm; /* read: f32 [128], at a multiple of 16 */
  const void* wk; /* read: f32 [8][4][16][32][4], at a multiple of 16 */
  void* tails; /* read and written: f32 [256][2][512], at a multiple of 16 */
  void* cache; /* read and written: u8 [groups][356], at a multiple of 16 */
  void* state; /* work space: u8 [up(rows, 6) / 6][26144], at a multiple of 16 */
  void* positions; /* work space: u64 [rows], at a multiple of 8 */
  void* valid; /* work space: u8 [rows], at a multiple of 16 */
  void* angles; /* work space: f32 [rows + 1][64], at a multiple of 4 */
  void* partial; /* work space: f32 [2][512], at a multiple of 16 */
  void* compact; /* written: half [rows][512], at a multiple of 16 */
  void* turned; /* written: half [rows][128], at a multiple of 16 */
} attention_latent_compress_pair_t;
DOORS_CHECK(sizeof(attention_latent_compress_pair_t) == 136, "layout");
DOORS_CHECK(offsetof(attention_latent_compress_pair_t, turned) == 128, "layout");
int32_t attention_latent_compress_pair(const attention_latent_compress_pair_t* d, void* queue);

/* Single round key compressor: latent_reset + latent_single + latent_append in one launch */
typedef struct attention_latent_compress_single_t {
  void* status; /* read and written: u32 [1], at a multiple of 4 */
  int32_t rows; /* 1..=8 */
  int32_t groups; /* 1..=1048576 */
  const void* meta; /* read: i32 [8], at a multiple of 4 */
  const void* hidden; /* read: half [rows][5120], at a multiple of 16 */
  const void* matrix; /* read: half [512][5120], at a multiple of 16 */
  const void* norm; /* read: f32 [512], at a multiple of 16 */
  const void* key_norm; /* read: f32 [128], at a multiple of 16 */
  const void* wk; /* read: f32 [8][4][16][32][4], at a multiple of 16 */
  void* cache; /* read and written: u8 [groups][356], at a multiple of 16 */
  void* state; /* work space: u8 [up(rows, 6) / 6][26144], at a multiple of 16 */
  void* positions; /* work space: u64 [rows], at a multiple of 8 */
  void* valid; /* work space: u8 [rows], at a multiple of 16 */
  void* angles; /* work space: f32 [rows + 1][64], at a multiple of 4 */
  void* compact; /* written: half [rows][512], at a multiple of 16 */
  void* turned; /* written: half [rows][128], at a multiple of 16 */
} attention_latent_compress_single_t;
DOORS_CHECK(sizeof(attention_latent_compress_single_t) == 120, "layout");
DOORS_CHECK(offsetof(attention_latent_compress_single_t, turned) == 112, "layout");
int32_t attention_latent_compress_single(const attention_latent_compress_single_t* d, void* queue);

/* Multi-chat paired round key compressor (1..=4 chats, 1..=8 rows) in one launch */
typedef struct attention_eight_compress_pair_t {
  void* status; /* read and written: u32 [1], at a multiple of 4 */
  int32_t rows; /* 1..=8 */
  int32_t counts[4]; /* 0..=8 */
  int32_t groups; /* 1..=1048576 */
  const void* meta0; /* read: i32 [8], at a multiple of 4 */
  const void* meta1; /* read: i32 [8], at a multiple of 4; may be missing */
  const void* meta2; /* read: i32 [8], at a multiple of 4; may be missing */
  const void* meta3; /* read: i32 [8], at a multiple of 4; may be missing */
  const void* hidden; /* read: half [rows][5120], at a multiple of 16 */
  const void* matrix; /* read: u16 [64][2][8][2][320][8], at a multiple of 16 */
  const void* norm; /* read: f32 [512], at a multiple of 16 */
  const void* key_norm; /* read: f32 [128], at a multiple of 16 */
  const void* wk; /* read: f32 [8][4][16][32][4], at a multiple of 16 */
  void* tails0; /* read and written: f32 [256][2][512], at a multiple of 16 */
  void* tails1; /* read and written: f32 [256][2][512], at a multiple of 16; may be missing */
  void* tails2; /* read and written: f32 [256][2][512], at a multiple of 16; may be missing */
  void* tails3; /* read and written: f32 [256][2][512], at a multiple of 16; may be missing */
  void* cache0; /* read and written: u8 [groups][356], at a multiple of 16 */
  void* cache1; /* read and written: u8 [groups][356], at a multiple of 16; may be missing */
  void* cache2; /* read and written: u8 [groups][356], at a multiple of 16; may be missing */
  void* cache3; /* read and written: u8 [groups][356], at a multiple of 16; may be missing */
  void* state; /* work space: u8 [up(rows, 6) / 6][26144], at a multiple of 16 */
  void* positions; /* work space: u64 [rows], at a multiple of 8 */
  void* valid; /* work space: u8 [rows], at a multiple of 16 */
  void* angles; /* work space: f32 [4][9][64], at a multiple of 4 */
  void* partial; /* work space: f32 [4][2][512], at a multiple of 16 */
  void* compact; /* written: half [rows][512], at a multiple of 16 */
  void* turned; /* written: half [rows][128], at a multiple of 16 */
} attention_eight_compress_pair_t;
DOORS_CHECK(sizeof(attention_eight_compress_pair_t) == 224, "layout");
DOORS_CHECK(offsetof(attention_eight_compress_pair_t, turned) == 216, "layout");
int32_t attention_eight_compress_pair(const attention_eight_compress_pair_t* d, void* queue);

/* Multi-chat single round key compressor (1..=4 chats, 1..=8 rows) in one launch */
typedef struct attention_eight_compress_single_t {
  void* status; /* read and written: u32 [1], at a multiple of 4 */
  int32_t rows; /* 1..=8 */
  int32_t counts[4]; /* 0..=8 */
  int32_t groups; /* 1..=1048576 */
  const void* meta0; /* read: i32 [8], at a multiple of 4 */
  const void* meta1; /* read: i32 [8], at a multiple of 4; may be missing */
  const void* meta2; /* read: i32 [8], at a multiple of 4; may be missing */
  const void* meta3; /* read: i32 [8], at a multiple of 4; may be missing */
  const void* hidden; /* read: half [rows][5120], at a multiple of 16 */
  const void* matrix; /* read: half [512][5120], at a multiple of 16 */
  const void* norm; /* read: f32 [512], at a multiple of 16 */
  const void* key_norm; /* read: f32 [128], at a multiple of 16 */
  const void* wk; /* read: f32 [8][4][16][32][4], at a multiple of 16 */
  void* cache0; /* read and written: u8 [groups][356], at a multiple of 16 */
  void* cache1; /* read and written: u8 [groups][356], at a multiple of 16; may be missing */
  void* cache2; /* read and written: u8 [groups][356], at a multiple of 16; may be missing */
  void* cache3; /* read and written: u8 [groups][356], at a multiple of 16; may be missing */
  void* state; /* work space: u8 [up(rows, 6) / 6][26144], at a multiple of 16 */
  void* positions; /* work space: u64 [rows], at a multiple of 8 */
  void* valid; /* work space: u8 [rows], at a multiple of 16 */
  void* angles; /* work space: f32 [4][9][64], at a multiple of 4 */
  void* compact; /* written: half [rows][512], at a multiple of 16 */
  void* turned; /* written: half [rows][128], at a multiple of 16 */
} attention_eight_compress_single_t;
DOORS_CHECK(sizeof(attention_eight_compress_single_t) == 184, "layout");
DOORS_CHECK(offsetof(attention_eight_compress_single_t, turned) == 176, "layout");
int32_t attention_eight_compress_single(const attention_eight_compress_single_t* d, void* queue);

/* Eight-bit codes to halves for the joined query and window projection */
typedef struct attention_latent_prompt8_t {
  const void* codes0; /* read: u8 [1280][5120], at a multiple of 16 */
  const void* scale0; /* read: half [1280][160][2], at a multiple of 16 */
  const void* codes1; /* read: u8 [512][5120], at a multiple of 16 */
  const void* scale1; /* read: half [512][160][2], at a multiple of 16 */
  void* output; /* written: half [5120][1792], at a multiple of 4 */
} attention_latent_prompt8_t;
DOORS_CHECK(sizeof(attention_latent_prompt8_t) == 40, "layout");
DOORS_CHECK(offsetof(attention_latent_prompt8_t, output) == 32, "layout");
int32_t attention_latent_prompt8(const attention_latent_prompt8_t* d, void* queue);

/* Five-bit codes to halves for one matrix or two adjacent ones */
typedef struct attention_latent_prompt5_t {
  int32_t width; /* 128..=6144. multiple of 128 */
  int32_t columns; /* 32..=8192. multiple of 32 */
  int32_t parts; /* 1..=2 */
  const void* codes0; /* read: u8 [columns][width / 2], at a multiple of 16 */
  const void* high0; /* read: u8 [columns][width / 8], at a multiple of 16 */
  const void* scale0; /* read: u8 [columns][width / 8], at a multiple of 16 */
  const void* codes1; /* read: u8 [columns][width / 2], at a multiple of 16; may be missing */
  const void* high1; /* read: u8 [columns][width / 8], at a multiple of 16; may be missing */
  const void* scale1; /* read: u8 [columns][width / 8], at a multiple of 16; may be missing */
  void* output; /* written: half [width][parts][columns], at a multiple of 4 */
} attention_latent_prompt5_t;
DOORS_CHECK(sizeof(attention_latent_prompt5_t) == 72, "layout");
DOORS_CHECK(offsetof(attention_latent_prompt5_t, output) == 64, "layout");
int32_t attention_latent_prompt5(const attention_latent_prompt5_t* d, void* queue);

/* Local query and gate heads, one KV pair and the four complete index queries and key */
typedef struct attention_indexed_project_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 2..=4 */
  int32_t rows; /* 1..=4096 */
  const void* hidden; /* read: half [rows][2048], at a multiple of 16 */
  const void* matrix; /* read: half [9856][2048], at a multiple of 16 */
  void* projected; /* written: half [rows][(8192 / cards) + 1152], at a multiple of 16 */
} attention_indexed_project_t;
DOORS_CHECK(sizeof(attention_indexed_project_t) == 40, "layout");
DOORS_CHECK(offsetof(attention_indexed_project_t, projected) == 32, "layout");
int32_t attention_indexed_project(const attention_indexed_project_t* d, void* queue);

/* Causal QSA over local heads and one KV head */
typedef struct attention_indexed_part_t {
  int32_t cards; /* 2..=4 */
  int32_t rows; /* 1..=4096 */
  int32_t keep; /* 1..=8 */
  int32_t pages; /* 1..=65536 */
  int32_t slots; /* 16..=1048576 */
  const void* first; /* read: i32 [1], at a multiple of 4 */
  const void* places; /* read: i32 [rows], at a multiple of 4 */
  const void* table; /* read: i32 [pages], at a multiple of 4 */
  const void* projected; /* read: half [rows][(8192 / cards) + 1152], at a multiple of 16 */
  const void* qnorm; /* read: half [256], at a multiple of 16 */
  const void* knorm; /* read: half [256], at a multiple of 16 */
  const void* iqnorm; /* read: half [128], at a multiple of 16 */
  const void* iknorm; /* read: half [128], at a multiple of 16 */
  const void* angles; /* read: f32 [rows][2][64], at a multiple of 4 */
  const void* past; /* read: half [3][128], at a multiple of 16 */
  void* history; /* written: half [keep][3][128], at a multiple of 16 */
  void* keys; /* read and written: half [slots][256], at a multiple of 16 */
  void* values; /* read and written: half [slots][256], at a multiple of 16 */
  void* index; /* read and written: half [slots / 4][128], at a multiple of 16 */
  void* scores; /* work space: f32 [rows][slots / 4], at a multiple of 4 */
  void* chosen; /* work space: i32 [rows][512], at a multiple of 4 */
  void* sums; /* work space: f32 [rows][4608], at a multiple of 4 */
  void* output; /* written: half [rows][16 / cards][256], at a multiple of 16 */
} attention_indexed_part_t;
DOORS_CHECK(sizeof(attention_indexed_part_t) == 168, "layout");
DOORS_CHECK(offsetof(attention_indexed_part_t, output) == 160, "layout");
int32_t attention_indexed_part(const attention_indexed_part_t* d, void* queue);

/* All of a layer of heads that comes before its experts, for up to sixteen rows of up to eight chats on one of four cards, with the mixer behind it */
typedef struct attention_qwen_heads_t {
  int32_t rank; /* 0..=3 */
  int32_t rows; /* 1..=16. one chat's stand together */
  int32_t slots; /* 1..=64. chats that the card has room for */
  int32_t which[8]; /* 0..=63. each chat's slot */
  int32_t counts[8]; /* 0..=8. each chat's rows; 0 behind the last one */
  int32_t room; /* 16..=1048576. words that the cache has room for, a multiple of 16 */
  int32_t stride; /* 16..=67108864. bytes from a slot's letters to those of the next one; this and the next four are multiples of 16 */
  int32_t first; /* 0..=67108848. where in a slot's letters its first row's place in the chat stands, i32 */
  int32_t places; /* 0..=67108848. each row's place in the cache, i32; -1 if what is there stays, -2 in a round that only warms up */
  int32_t angles; /* 0..=67108848. each row's 32 cosines and 32 sines, then those of its group's first word, f32 */
  int32_t table; /* 0..=67108848. page of the chat -> page of the cache, i32 */
  void* state; /* read and written: u8 [256], at a multiple of 16 */
  void* post0; /* read and written: u8 [1010944], at a multiple of 16 */
  void* post1; /* read and written: u8 [1010944], at a multiple of 16 */
  void* post2; /* read and written: u8 [1010944], at a multiple of 16 */
  void* post3; /* read and written: u8 [1010944], at a multiple of 16 */
  void* far0; /* read and written: u8 [4915712], at a multiple of 16. what the cards tell each other of the groups that a row far in its chat reads */
  void* far1; /* read and written: u8 [4915712], at a multiple of 16 */
  void* far2; /* read and written: u8 [4915712], at a multiple of 16 */
  void* far3; /* read and written: u8 [4915712], at a multiple of 16 */
  void* hidden; /* read and written: half [rows][2048], at a multiple of 16. taken by the projection, then given by the mixer */
  const void* matrix; /* read: half [9856][2048], at a multiple of 16 */
  const void* qnorm; /* read: half [256], at a multiple of 16 */
  const void* knorm; /* read: half [256], at a multiple of 16 */
  const void* iqnorm; /* read: half [128], at a multiple of 16 */
  const void* iknorm; /* read: half [128], at a multiple of 16 */
  const void* letters; /* read: u8 [slots][stride], at a multiple of 16 */
  const void* past; /* read: half [slots][3][128], at a multiple of 16. raw index keys of the words behind a chat's last whole group */
  void* history; /* read and written: half [slots][8][3][128], at a multiple of 16. the same behind each row of this round */
  void* keys; /* read and written: half [room][256], at a multiple of 16 */
  void* values; /* read and written: half [room][256], at a multiple of 16 */
  void* index; /* read and written: half [room / 4][128], at a multiple of 16 */
  const void* last; /* read: half [2048][4096], at a multiple of 16 */
  void* wide; /* read and written: f32 [rows][4][2048], at a multiple of 16 */
  const void* mix_norm; /* read: half [4][2048], at a multiple of 16 */
  const void* mix_down; /* read: half [256][8192], at a multiple of 16 */
  const void* mix_up; /* read: half [8192][256], at a multiple of 16 */
  const void* mix_block; /* read: half [4][8192], at a multiple of 16; may be missing */
  void* mixed; /* written: half [rows][2048], at a multiple of 16; may be missing. if named, the mixer gives its rows here */
  void* gains; /* read and written: f32 [rows][4], at a multiple of 4 */
  void* mix_work; /* read and written: f32 [147664], at a multiple of 16 */
  void* work; /* read and written: u32 [2228416], at a multiple of 16 */
} attention_qwen_heads_t;
DOORS_CHECK(sizeof(attention_qwen_heads_t) == 352, "layout");
DOORS_CHECK(offsetof(attention_qwen_heads_t, work) == 344, "layout");
int32_t attention_qwen_heads(const attention_qwen_heads_t* d, void* queue);

/* All of a layer of heads that comes before its experts, for up to sixteen rows of up to eight chats on one card, with the mixer behind it */
typedef struct attention_qwen_heads_one_t {
  int32_t rows; /* 1..=16. one chat's stand together */
  int32_t slots; /* 1..=64. chats that the card has room for */
  int32_t which[8]; /* 0..=63. each chat's slot */
  int32_t counts[8]; /* 0..=8. each chat's rows; 0 behind the last one */
  int32_t room; /* 16..=524288. words that the cache has room for, a multiple of 16 */
  int32_t stride; /* 16..=67108864. bytes from a slot's letters to those of the next one; this and the next four are multiples of 16 */
  int32_t first; /* 0..=67108848. where in a slot's letters its first row's place in the chat stands, i32 */
  int32_t places; /* 0..=67108848. each row's place in the cache, i32; -1 if what is there stays, -2 in a round that only warms up */
  int32_t angles; /* 0..=67108848. each row's 32 cosines and 32 sines, then those of its group's first word, f32 */
  int32_t table; /* 0..=67108848. page of the chat -> page of the cache, i32 */
  void* state; /* read and written: u8 [256], at a multiple of 16 */
  void* post; /* read and written: u8 [419584], at a multiple of 16 */
  void* far; /* read and written: u8 [4375040], at a multiple of 16. ballot and double-buffered page choice for rows far in their chat */
  void* hidden; /* read and written: half [rows][2048], at a multiple of 16. taken by the projection, then given by the mixer */
  const void* matrix; /* read: half [9856][2048], at a multiple of 16 */
  const void* qnorm; /* read: half [256], at a multiple of 16 */
  const void* knorm; /* read: half [256], at a multiple of 16 */
  const void* iqnorm; /* read: half [128], at a multiple of 16 */
  const void* iknorm; /* read: half [128], at a multiple of 16 */
  const void* letters; /* read: u8 [slots][stride], at a multiple of 16 */
  const void* past; /* read: half [slots][3][128], at a multiple of 16. raw index keys of the words behind a chat's last whole group */
  void* history; /* read and written: half [slots][8][3][128], at a multiple of 16. the same behind each row of this round */
  void* keys; /* read and written: half [room][2][256], at a multiple of 16 */
  void* values; /* read and written: half [room][2][256], at a multiple of 16 */
  void* index; /* read and written: half [room / 4][128], at a multiple of 16 */
  const void* last; /* read: half [2048][4096], at a multiple of 16 */
  void* wide; /* read and written: f32 [rows][4][2048], at a multiple of 16 */
  const void* mix_norm; /* read: half [4][2048], at a multiple of 16 */
  const void* mix_down; /* read: half [256][8192], at a multiple of 16 */
  const void* mix_up; /* read: half [8192][256], at a multiple of 16 */
  const void* mix_block; /* read: half [4][8192], at a multiple of 16; may be missing */
  void* mixed; /* written: half [rows][2048], at a multiple of 16; may be missing. if named, the mixer gives its rows here */
  void* gains; /* read and written: f32 [rows][4], at a multiple of 4 */
  void* mix_work; /* read and written: f32 [590032], at a multiple of 16 */
  void* work; /* read and written: u32 [6709440], at a multiple of 16 */
} attention_qwen_heads_one_t;
DOORS_CHECK(sizeof(attention_qwen_heads_one_t) == 296, "layout");
DOORS_CHECK(offsetof(attention_qwen_heads_one_t, work) == 288, "layout");
int32_t attention_qwen_heads_one(const attention_qwen_heads_one_t* d, void* queue);

/* All of a layer of heads that comes before its experts, with twelve-bit projection, output and mixer weights, for up to sixteen rows of up to eight chats on one card */
typedef struct attention_qwen_heads_twelve_one_t {
  int32_t rows; /* 1..=16 */
  int32_t slots; /* 1..=64 */
  int32_t which[8]; /* 0..=63 */
  int32_t counts[8]; /* 0..=8 */
  int32_t room; /* 16..=524288 */
  int32_t stride; /* 16..=67108864 */
  int32_t first; /* 0..=67108848 */
  int32_t places; /* 0..=67108848 */
  int32_t angles; /* 0..=67108848 */
  int32_t table; /* 0..=67108848 */
  float scale[4]; /* 2^(by - 3) for matrix, last, mix_down, mix_up */
  void* state; /* read and written: u8 [256], at a multiple of 16 */
  void* post; /* read and written: u8 [419584], at a multiple of 16 */
  void* far; /* read and written: u8 [4375040], at a multiple of 16 */
  void* hidden; /* read and written: half [rows][2048], at a multiple of 16 */
  const void* matrix; /* read: u8 [30277632], at a multiple of 16. 9856 x 2048 in twelve-bit units */
  const void* qnorm; /* read: half [256], at a multiple of 16 */
  const void* knorm; /* read: half [256], at a multiple of 16 */
  const void* iqnorm; /* read: half [128], at a multiple of 16 */
  const void* iknorm; /* read: half [128], at a multiple of 16 */
  const void* letters; /* read: u8 [slots][stride], at a multiple of 16 */
  const void* past; /* read: half [slots][3][128], at a multiple of 16 */
  void* history; /* read and written: half [slots][8][3][128], at a multiple of 16 */
  void* keys; /* read and written: half [room][2][256], at a multiple of 16 */
  void* values; /* read and written: half [room][2][256], at a multiple of 16 */
  void* index; /* read and written: half [room / 4][128], at a multiple of 16 */
  const void* last; /* read: u8 [12582912], at a multiple of 16. 2048 x 4096 in twelve-bit units */
  void* wide; /* read and written: f32 [rows][4][2048], at a multiple of 16 */
  const void* mix_norm; /* read: half [4][2048], at a multiple of 16 */
  const void* mix_down; /* read: u8 [3145728], at a multiple of 16. 256 x 8192 in twelve-bit units */
  const void* mix_up; /* read: u8 [3145728], at a multiple of 16. 8192 x 256 in twelve-bit units */
  const void* mix_block; /* read: half [4][8192], at a multiple of 16; may be missing */
  void* mixed; /* written: half [rows][2048], at a multiple of 16; may be missing */
  void* gains; /* read and written: f32 [rows][4], at a multiple of 4 */
  void* mix_work; /* read and written: f32 [590032], at a multiple of 16 */
  void* work; /* read and written: u32 [6709440], at a multiple of 16 */
} attention_qwen_heads_twelve_one_t;
DOORS_CHECK(sizeof(attention_qwen_heads_twelve_one_t) == 312, "layout");
DOORS_CHECK(offsetof(attention_qwen_heads_twelve_one_t, work) == 304, "layout");
int32_t attention_qwen_heads_twelve_one(const attention_qwen_heads_twelve_one_t* d, void* queue);

/* Wide one-card indexed attention and mixer for 1 to 64 rows (1..=8 chats), reading matrix, last and mixer once */
typedef struct attention_qwen_heads_wide_one_t {
  int32_t rows; /* 1..=64 */
  int32_t slots; /* 1..=64 */
  int32_t which[8]; /* 0..=63 */
  int32_t counts[8]; /* 0..=8 */
  int32_t room; /* 16..=524288 */
  int32_t stride; /* 16..=67108864 */
  int32_t first; /* 0..=67108848 */
  int32_t places; /* 0..=67108848 */
  int32_t angles; /* 0..=67108848 */
  int32_t table; /* 0..=67108848 */
  void* hidden; /* read and written: half [rows][2048], at a multiple of 16 */
  const void* matrix; /* read: half [9856][2048], at a multiple of 16 */
  const void* qnorm; /* read: half [256], at a multiple of 16 */
  const void* knorm; /* read: half [256], at a multiple of 16 */
  const void* iqnorm; /* read: half [128], at a multiple of 16 */
  const void* iknorm; /* read: half [128], at a multiple of 16 */
  const void* letters; /* read: u8 [slots][stride], at a multiple of 16 */
  const void* past; /* read: half [slots][3][128], at a multiple of 16 */
  void* history; /* read and written: half [slots][8][3][128], at a multiple of 16 */
  void* keys; /* read and written: half [room][2][256], at a multiple of 16 */
  void* values; /* read and written: half [room][2][256], at a multiple of 16 */
  void* index; /* read and written: half [room / 4][128], at a multiple of 16 */
  const void* last; /* read: half [2048][4096], at a multiple of 16 */
  void* wide; /* read and written: f32 [rows][4][2048], at a multiple of 16 */
  const void* mix_norm; /* read: half [4][2048], at a multiple of 16 */
  const void* mix_down; /* read: half [256][8192], at a multiple of 16 */
  const void* mix_up; /* read: half [8192][256], at a multiple of 16 */
  const void* mix_block; /* read: half [4][8192], at a multiple of 16; may be missing */
  void* mixed; /* written: half [rows][2048], at a multiple of 16; may be missing */
  void* gains; /* read and written: f32 [rows][4], at a multiple of 4 */
  void* work; /* work space: u8 [38896384], at a multiple of 256 */
  void* mix_work; /* work space: u8 [5015552], at a multiple of 256 */
} attention_qwen_heads_wide_one_t;
DOORS_CHECK(sizeof(attention_qwen_heads_wide_one_t) == 272, "layout");
DOORS_CHECK(offsetof(attention_qwen_heads_wide_one_t, mix_work) == 264, "layout");
int32_t attention_qwen_heads_wide_one(const attention_qwen_heads_wide_one_t* d, void* queue);

/* Wide one-card indexed attention and mixer for 1 to 64 rows (1..=8 chats) with twelve-bit projection, output and mixer weights */
typedef struct attention_qwen_heads_wide_twelve_one_t {
  int32_t rows; /* 1..=64 */
  int32_t slots; /* 1..=64 */
  int32_t which[8]; /* 0..=63 */
  int32_t counts[8]; /* 0..=8 */
  int32_t room; /* 16..=524288 */
  int32_t stride; /* 16..=67108864 */
  int32_t first; /* 0..=67108848 */
  int32_t places; /* 0..=67108848 */
  int32_t angles; /* 0..=67108848 */
  int32_t table; /* 0..=67108848 */
  float scale[4]; /* 2^(by - 3) for matrix, last, mix_down, mix_up */
  void* hidden; /* read and written: half [rows][2048], at a multiple of 16 */
  const void* matrix; /* read: u8 [30277632], at a multiple of 16. 9856 x 2048 in twelve-bit units */
  const void* qnorm; /* read: half [256], at a multiple of 16 */
  const void* knorm; /* read: half [256], at a multiple of 16 */
  const void* iqnorm; /* read: half [128], at a multiple of 16 */
  const void* iknorm; /* read: half [128], at a multiple of 16 */
  const void* letters; /* read: u8 [slots][stride], at a multiple of 16 */
  const void* past; /* read: half [slots][3][128], at a multiple of 16 */
  void* history; /* read and written: half [slots][8][3][128], at a multiple of 16 */
  void* keys; /* read and written: half [room][2][256], at a multiple of 16 */
  void* values; /* read and written: half [room][2][256], at a multiple of 16 */
  void* index; /* read and written: half [room / 4][128], at a multiple of 16 */
  const void* last; /* read: u8 [12582912], at a multiple of 16. 2048 x 4096 in twelve-bit units */
  void* wide; /* read and written: f32 [rows][4][2048], at a multiple of 16 */
  const void* mix_norm; /* read: half [4][2048], at a multiple of 16 */
  const void* mix_down; /* read: u8 [3145728], at a multiple of 16. 256 x 8192 in twelve-bit units */
  const void* mix_up; /* read: u8 [3145728], at a multiple of 16. 8192 x 256 in twelve-bit units */
  const void* mix_block; /* read: half [4][8192], at a multiple of 16; may be missing */
  void* mixed; /* written: half [rows][2048], at a multiple of 16; may be missing */
  void* gains; /* read and written: f32 [rows][4], at a multiple of 4 */
  void* work; /* work space: u8 [38896384], at a multiple of 256 */
  void* mix_work; /* work space: u8 [5015552], at a multiple of 256 */
} attention_qwen_heads_wide_twelve_one_t;
DOORS_CHECK(sizeof(attention_qwen_heads_wide_twelve_one_t) == 288, "layout");
DOORS_CHECK(offsetof(attention_qwen_heads_wide_twelve_one_t, mix_work) == 280, "layout");
int32_t attention_qwen_heads_wide_twelve_one(const attention_qwen_heads_wide_twelve_one_t* d, void* queue);

/* Split joined Q8 output, stamp positions and turns before normalization */
typedef struct attention_latent_prompt_split_t {
  int32_t rows; /* 7..=4092 */
  int32_t first; /* 0..=4091. offset of the first projected row in this chunk */
  int32_t indexed;
  const void* meta; /* read: i32 [8], at a multiple of 4 */
  const void* joined; /* read: half [rows][1792], at a multiple of 16 */
  void* query; /* written: half [rows][1280], at a multiple of 16 */
  void* keys; /* written: half [rows][512], at a multiple of 16 */
  void* positions; /* written: u64 [rows], at a multiple of 8 */
  void* valid; /* written: u8 [rows], at a multiple of 16 */
  void* angles; /* written: f32 [rows][64], at a multiple of 16 */
} attention_latent_prompt_split_t;
DOORS_CHECK(sizeof(attention_latent_prompt_split_t) == 72, "layout");
DOORS_CHECK(offsetof(attention_latent_prompt_split_t, angles) == 64, "layout");
int32_t attention_latent_prompt_split(const attention_latent_prompt_split_t* d, void* queue);

/* Turn queries, score, sink softmax, inverse turn and round by 128 */
typedef struct attention_latent_prompt_read_t {
  int32_t rows; /* 7..=4092 */
  int32_t keep; /* 1..=4092. compact suffix, scored against the complete window */
  int32_t groups; /* 1..=1048576 */
  int32_t ratio; /* 1..=2 */
  const void* positions; /* read: u64 [rows], at a multiple of 8 */
  const void* valid; /* read: u8 [rows], at a multiple of 16 */
  const void* angles; /* read: f32 [rows][64], at a multiple of 16 */
  const void* ring; /* read: half [256][512], at a multiple of 16; may be missing. absent: no row sees one before the chunk */
  const void* window; /* read: half [rows][512], at a multiple of 16 */
  const void* chosen; /* read: i32 [rows][512], at a multiple of 4; may be missing */
  const void* cache; /* read: u8 [groups][356], at a multiple of 4; may be missing */
  const void* query; /* read: half [keep][16][512], at a multiple of 16 */
  const void* sink; /* read: f32 [16], at a multiple of 4 */
  void* scores; /* written: f32 [keep][16][640], at a multiple of 16 */
  void* output; /* written: half [keep][16][512], at a multiple of 16 */
} attention_latent_prompt_read_t;
DOORS_CHECK(sizeof(attention_latent_prompt_read_t) == 104, "layout");
DOORS_CHECK(offsetof(attention_latent_prompt_read_t, output) == 96, "layout");
int32_t attention_latent_prompt_read(const attention_latent_prompt_read_t* d, void* queue);

/* Gather visible attention keys for the two matrix products */
typedef struct attention_latent_prompt_hot_t {
  int32_t rows; /* 7..=4092 */
  int32_t groups; /* 1..=1048576 */
  int32_t ratio; /* 1..=2 */
  const void* meta; /* read: i32 [8], at a multiple of 4 */
  const void* cache; /* read: u8 [groups][356], at a multiple of 4 */
  void* output; /* written: u8 [groups][288], at a multiple of 16 */
} attention_latent_prompt_hot_t;
DOORS_CHECK(sizeof(attention_latent_prompt_hot_t) == 40, "layout");
DOORS_CHECK(offsetof(attention_latent_prompt_hot_t, output) == 32, "layout");
int32_t attention_latent_prompt_hot(const attention_latent_prompt_hot_t* d, void* queue);

/* Stage the live prefix of the 68-byte index in dense rows */
typedef struct attention_latent_prompt_keys_t {
  int32_t rows; /* 7..=4092 */
  int32_t groups; /* 1..=1048576 */
  int32_t ratio; /* 1..=2 */
  const void* meta; /* read: i32 [8], at a multiple of 4 */
  const void* cache; /* read: u8 [groups][356], at a multiple of 4 */
  void* output; /* written: u8 [groups][68], at a multiple of 4 */
} attention_latent_prompt_keys_t;
DOORS_CHECK(sizeof(attention_latent_prompt_keys_t) == 40, "layout");
DOORS_CHECK(offsetof(attention_latent_prompt_keys_t, output) == 32, "layout");
int32_t attention_latent_prompt_keys(const attention_latent_prompt_keys_t* d, void* queue);

/* Score the live compact cache into four owners' score rows */
typedef struct attention_latent_prompt_place_t {
  int32_t rows; /* 7..=4092 */
  int32_t groups; /* 1..=1048576 */
  int32_t rank; /* 0..=3 */
  int32_t ratio; /* 1..=2 */
  int32_t first; /* 0..=4091 */
  int32_t count; /* 1..=4092 */
  int32_t part; /* 8..=1024 */
  uint32_t orders[12];
  const void* meta; /* read: i32 [8], at a multiple of 4 */
  const void* asked; /* read: u8 [4][rows][560], at a multiple of 16 */
  const void* keys; /* read: u8 [groups][68], at a multiple of 4 */
  void* table0; /* read and written: half [part][up(groups, 64)], at a multiple of 16 */
  void* table1; /* read and written: half [part][up(groups, 64)], at a multiple of 16 */
  void* table2; /* read and written: half [part][up(groups, 64)], at a multiple of 16 */
  void* table3; /* read and written: half [part][up(groups, 64)], at a multiple of 16 */
} attention_latent_prompt_place_t;
DOORS_CHECK(sizeof(attention_latent_prompt_place_t) == 136, "layout");
DOORS_CHECK(offsetof(attention_latent_prompt_place_t, table3) == 128, "layout");
int32_t attention_latent_prompt_place(const attention_latent_prompt_place_t* d, void* queue);

/* Broadcast a disjoint range of questions, choices, blocks or Engram quarters to all ranks */
typedef struct attention_latent_prompt_spread_t {
  int32_t length; /* 16..=52377600 */
  const void* input; /* read: u8 [length], at a multiple of 16 */
  void* dst0; /* read and written: u8 [length], at a multiple of 16 */
  void* dst1; /* read and written: u8 [length], at a multiple of 16 */
  void* dst2; /* read and written: u8 [length], at a multiple of 16 */
  void* dst3; /* read and written: u8 [length], at a multiple of 16 */
} attention_latent_prompt_spread_t;
DOORS_CHECK(sizeof(attention_latent_prompt_spread_t) == 48, "layout");
DOORS_CHECK(offsetof(attention_latent_prompt_spread_t, dst3) == 40, "layout");
int32_t attention_latent_prompt_spread(const attention_latent_prompt_spread_t* d, void* queue);

/* Send each quarter of an Engram projection only to the rank applying its gate */
typedef struct attention_latent_prompt_scatter_t {
  int32_t rows; /* 8..=4092 */
  const void* input; /* read: half [rows][6400], at a multiple of 16 */
  void* dst0; /* read and written: half [up(rows, 4) / 4][6400], at a multiple of 16 */
  void* dst1; /* read and written: half [up(rows, 4) / 4][6400], at a multiple of 16 */
  void* dst2; /* read and written: half [up(rows, 4) / 4][6400], at a multiple of 16 */
  void* dst3; /* read and written: half [up(rows, 4) / 4][6400], at a multiple of 16 */
} attention_latent_prompt_scatter_t;
DOORS_CHECK(sizeof(attention_latent_prompt_scatter_t) == 48, "layout");
DOORS_CHECK(offsetof(attention_latent_prompt_scatter_t, dst3) == 40, "layout");
int32_t attention_latent_prompt_scatter(const attention_latent_prompt_scatter_t* d, void* queue);

/* Advance the links epoch before using a peer's data or releasing a score slice */
typedef struct attention_latent_prompt_meet_t {
  int32_t rank; /* 0..=3 */
  int32_t rows; /* 7..=4092 */
  int32_t layer; /* 0..=39 */
  int32_t phase; /* 0..=65535 */
  const void* meta; /* read: i32 [8], at a multiple of 4 */
  void* box0; /* read and written: u8 [256], at a multiple of 16 */
  void* box1; /* read and written: u8 [256], at a multiple of 16 */
  void* box2; /* read and written: u8 [256], at a multiple of 16 */
  void* box3; /* read and written: u8 [256], at a multiple of 16 */
} attention_latent_prompt_meet_t;
DOORS_CHECK(sizeof(attention_latent_prompt_meet_t) == 56, "layout");
DOORS_CHECK(offsetof(attention_latent_prompt_meet_t, box3) == 48, "layout");
int32_t attention_latent_prompt_meet(const attention_latent_prompt_meet_t* d, void* queue);

/* Prompt activations times contiguous restored planes, one ordered FP32 sum */
typedef struct attention_latent_prompt_product_t {
  int32_t rows; /* 7..=4092 */
  int32_t inner; /* 32..=6144. multiple of 32 */
  int32_t columns; /* 32..=8192. multiple of 32 */
  int32_t groups; /* 1..=2 */
  const void* input; /* read: half [rows][groups][inner], at a multiple of 16 */
  const void* matrix; /* read: half [inner][groups][columns], at a multiple of 16 */
  void* output; /* written: half [rows][groups][columns], at a multiple of 4 */
} attention_latent_prompt_product_t;
DOORS_CHECK(sizeof(attention_latent_prompt_product_t) == 40, "layout");
DOORS_CHECK(offsetof(attention_latent_prompt_product_t, output) == 32, "layout");
int32_t attention_latent_prompt_product(const attention_latent_prompt_product_t* d, void* queue);

/* Project OB straight into the receivers' slots and keep the local quarter */
typedef struct attention_latent_prompt_output_t {
  int32_t rows; /* 8..=4092. true count, last quarter can be short or empty */
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 4..=4 */
  int32_t stride; /* 16..=1073741824 */
  void* box0; /* read and written: u8 [256 + (6 * stride)], at a multiple of 16 */
  void* box1; /* read and written: u8 [256 + (6 * stride)], at a multiple of 16 */
  void* box2; /* read and written: u8 [256 + (6 * stride)], at a multiple of 16 */
  void* box3; /* read and written: u8 [256 + (6 * stride)], at a multiple of 16 */
  const void* input; /* read: half [rows][2048], at a multiple of 16 */
  const void* matrix; /* read: half [2048][5120], at a multiple of 16 */
  void* output; /* written: half [up(rows, 4) / 4][5120], at a multiple of 16 */
} attention_latent_prompt_output_t;
DOORS_CHECK(sizeof(attention_latent_prompt_output_t) == 72, "layout");
DOORS_CHECK(offsetof(attention_latent_prompt_output_t, output) == 64, "layout");
int32_t attention_latent_prompt_output(const attention_latent_prompt_output_t* d, void* queue);

/* Shared expert output in 576-wide rows with one FP32 sum */
typedef struct attention_latent_prompt_down_t {
  int32_t rows; /* 7..=4092 */
  const void* input; /* read: half [rows][576], at a multiple of 16 */
  const void* matrix; /* read: half [5120][576], at a multiple of 16 */
  void* output; /* written: half [rows][5120], at a multiple of 4 */
} attention_latent_prompt_down_t;
DOORS_CHECK(sizeof(attention_latent_prompt_down_t) == 32, "layout");
DOORS_CHECK(offsetof(attention_latent_prompt_down_t, output) == 24, "layout");
int32_t attention_latent_prompt_down(const attention_latent_prompt_down_t* d, void* queue);

/* Expand the live MX4 keys once for eight-head partials */
typedef struct attention_latent_prompt_expand_t {
  int32_t rows; /* 7..=4092 */
  int32_t groups; /* 1..=524288 */
  int32_t ratio; /* 1..=2 */
  const void* meta; /* read: i32 [8], at a multiple of 4 */
  const void* cache; /* read: u8 [groups][356], at a multiple of 4 */
  void* output; /* written: half [groups][128], at a multiple of 16 */
} attention_latent_prompt_expand_t;
DOORS_CHECK(sizeof(attention_latent_prompt_expand_t) == 40, "layout");
DOORS_CHECK(offsetof(attention_latent_prompt_expand_t, output) == 32, "layout");
int32_t attention_latent_prompt_expand(const attention_latent_prompt_expand_t* d, void* queue);

/* Post all live index partials of a query slice to their owners */
typedef struct attention_latent_prompt_push_t {
  int32_t rows; /* 7..=4092 */
  int32_t groups; /* 1..=524288 */
  int32_t rank; /* 0..=3 */
  int32_t ratio; /* 1..=2 */
  int32_t first; /* 0..=4091 */
  int32_t count; /* 1..=1024 */
  int32_t part; /* 16..=256 */
  const void* meta; /* read: i32 [8], at a multiple of 4 */
  const void* query; /* read: half [rows][8][128], at a multiple of 16 */
  const void* weights; /* read: half [rows][8], at a multiple of 16 */
  const void* keys; /* read: half [groups][128], at a multiple of 16 */
  void* box0; /* read and written: half [4][part][up(groups, 64)], at a multiple of 256 */
  void* box1; /* read and written: half [4][part][up(groups, 64)], at a multiple of 256 */
  void* box2; /* read and written: half [4][part][up(groups, 64)], at a multiple of 256 */
  void* box3; /* read and written: half [4][part][up(groups, 64)], at a multiple of 256 */
} attention_latent_prompt_push_t;
DOORS_CHECK(sizeof(attention_latent_prompt_push_t) == 96, "layout");
DOORS_CHECK(offsetof(attention_latent_prompt_push_t, box3) == 88, "layout");
int32_t attention_latent_prompt_push(const attention_latent_prompt_push_t* d, void* queue);

/* Reduce this rank's posted scores in the short or long order of each 32-row tile */
typedef struct attention_latent_prompt_take_t {
  int32_t rows; /* 7..=4092 */
  int32_t groups; /* 1..=524288 */
  int32_t rank; /* 0..=3 */
  int32_t ratio; /* 1..=2 */
  int32_t count; /* 1..=1024 */
  int32_t part; /* 16..=256 */
  uint32_t orders[12];
  const void* meta; /* read: i32 [8], at a multiple of 4 */
  const void* inbox; /* read: half [4][part][up(groups, 64)], at a multiple of 256 */
  void* scores; /* written: half [part][up(groups, 64)], at a multiple of 16 */
} attention_latent_prompt_take_t;
DOORS_CHECK(sizeof(attention_latent_prompt_take_t) == 96, "layout");
DOORS_CHECK(offsetof(attention_latent_prompt_take_t, scores) == 88, "layout");
int32_t attention_latent_prompt_take(const attention_latent_prompt_take_t* d, void* queue);

/* P multiplies the normalized rows and turns the query heads */
typedef struct attention_latent_prompt_queries_t {
  int32_t rows; /* 7..=4092 */
  const void* low; /* read: half [rows][1280], at a multiple of 16 */
  const void* matrix; /* read: half [1024][1280], at a multiple of 16 */
  const void* angles; /* read: f32 [rows][64], at a multiple of 4 */
  void* query; /* written: half [rows][8][128], at a multiple of 16 */
} attention_latent_prompt_queries_t;
DOORS_CHECK(sizeof(attention_latent_prompt_queries_t) == 40, "layout");
DOORS_CHECK(offsetof(attention_latent_prompt_queries_t, query) == 32, "layout");
int32_t attention_latent_prompt_queries(const attention_latent_prompt_queries_t* d, void* queue);

/* X retains the forty chains of the head scale projection */
typedef struct attention_latent_prompt_weights_t {
  int32_t rows; /* 7..=4092 */
  const void* hidden; /* read: half [rows][5120], at a multiple of 16 */
  const void* project; /* read: half [8][5120], at a multiple of 16 */
  void* weights; /* written: half [rows][8], at a multiple of 16 */
} attention_latent_prompt_weights_t;
DOORS_CHECK(sizeof(attention_latent_prompt_weights_t) == 32, "layout");
DOORS_CHECK(offsetof(attention_latent_prompt_weights_t, weights) == 24, "layout");
int32_t attention_latent_prompt_weights(const attention_latent_prompt_weights_t* d, void* queue);

/* Same absolute positions and turns as the local prompt split */
typedef struct attention_latent_prompt_clock_t {
  int32_t rows; /* 7..=4092 */
  int32_t indexed;
  const void* meta; /* read: i32 [8], at a multiple of 4 */
  void* positions; /* written: u64 [rows], at a multiple of 8 */
  void* valid; /* written: u8 [rows], at a multiple of 16 */
  void* angles; /* written: f32 [rows][64], at a multiple of 16 */
} attention_latent_prompt_clock_t;
DOORS_CHECK(sizeof(attention_latent_prompt_clock_t) == 40, "layout");
DOORS_CHECK(offsetof(attention_latent_prompt_clock_t, angles) == 32, "layout");
int32_t attention_latent_prompt_clock(const attention_latent_prompt_clock_t* d, void* queue);

/* Score disjoint query rows and share just their chosen key groups */
typedef struct attention_qwen_long_index_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 2..=4 */
  void* state; /* read and written: u8 [256], at a multiple of 16 */
  void* mail0; /* read and written: u8 [768], at a multiple of 16 */
  void* mail1; /* read and written: u8 [768], at a multiple of 16 */
  void* mail2; /* read and written: u8 [768], at a multiple of 16; may be missing */
  void* mail3; /* read and written: u8 [768], at a multiple of 16; may be missing */
  int32_t rows; /* 512..=4096 */
  int32_t stripe; /* 128..=2048 */
  int32_t keep; /* 1..=1 */
  int32_t pages; /* 1..=65536 */
  int32_t slots; /* 16..=1048576 */
  const void* first; /* read: i32 [1], at a multiple of 4 */
  const void* places; /* read: i32 [rows], at a multiple of 4 */
  const void* table; /* read: i32 [pages], at a multiple of 4 */
  const void* projected; /* read: half [rows][(8192 / cards) + 1152], at a multiple of 16 */
  const void* qnorm; /* read: half [256], at a multiple of 16 */
  const void* knorm; /* read: half [256], at a multiple of 16 */
  const void* iqnorm; /* read: half [128], at a multiple of 16 */
  const void* iknorm; /* read: half [128], at a multiple of 16 */
  const void* angles; /* read: f32 [rows][2][64], at a multiple of 4 */
  const void* past; /* read: half [3][128], at a multiple of 16 */
  void* history; /* written: half [keep][3][128], at a multiple of 16 */
  void* keys; /* read and written: half [slots][256], at a multiple of 16 */
  void* values; /* read and written: half [slots][256], at a multiple of 16 */
  void* index; /* read and written: half [slots / 4][128], at a multiple of 16 */
  void* scores; /* work space: f32 [stripe][slots / 4], at a multiple of 4 */
  void* chosen; /* work space: i32 [rows][512], at a multiple of 16 */
  void* peer0; /* work space: i32 [rows][512], at a multiple of 16 */
  void* peer1; /* work space: i32 [rows][512], at a multiple of 16; may be missing */
  void* peer2; /* work space: i32 [rows][512], at a multiple of 16; may be missing */
  void* sums; /* work space: f32 [rows][4608], at a multiple of 4 */
  void* output; /* written: half [rows][16 / cards][256], at a multiple of 16 */
} attention_qwen_long_index_t;
DOORS_CHECK(sizeof(attention_qwen_long_index_t) == 240, "layout");
DOORS_CHECK(offsetof(attention_qwen_long_index_t, output) == 232, "layout");
int32_t attention_qwen_long_index(const attention_qwen_long_index_t* d, void* queue);

/* The same on four cards, but what the heads make of a row goes to the card that keeps the row's streams, beside what the three others put there */
typedef struct attention_qwen_long_inner_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 4..=4 */
  void* state; /* read and written: u8 [256], at a multiple of 16 */
  void* mail0; /* read and written: u8 [768], at a multiple of 16 */
  void* mail1; /* read and written: u8 [768], at a multiple of 16 */
  void* mail2; /* read and written: u8 [768], at a multiple of 16 */
  void* mail3; /* read and written: u8 [768], at a multiple of 16 */
  int32_t rows; /* 2048..=4096 */
  int32_t stripe; /* 512..=1024 */
  int32_t keep; /* 1..=1 */
  int32_t pages; /* 1..=65536 */
  int32_t slots; /* 16..=1048576 */
  const void* first; /* read: i32 [1], at a multiple of 4 */
  const void* places; /* read: i32 [rows], at a multiple of 4 */
  const void* table; /* read: i32 [pages], at a multiple of 4 */
  const void* projected; /* read: half [rows][(8192 / cards) + 1152], at a multiple of 16 */
  const void* qnorm; /* read: half [256], at a multiple of 16 */
  const void* knorm; /* read: half [256], at a multiple of 16 */
  const void* iqnorm; /* read: half [128], at a multiple of 16 */
  const void* iknorm; /* read: half [128], at a multiple of 16 */
  const void* angles; /* read: f32 [rows][2][64], at a multiple of 4 */
  const void* past; /* read: half [3][128], at a multiple of 16 */
  void* history; /* written: half [keep][3][128], at a multiple of 16 */
  void* keys; /* read and written: half [slots][256], at a multiple of 16 */
  void* values; /* read and written: half [slots][256], at a multiple of 16 */
  void* index; /* read and written: half [slots / 4][128], at a multiple of 16 */
  void* scores; /* work space: f32 [stripe][slots / 4], at a multiple of 4 */
  void* chosen; /* work space: i32 [rows][512], at a multiple of 16 */
  void* peer0; /* work space: i32 [rows][512], at a multiple of 16 */
  void* peer1; /* work space: i32 [rows][512], at a multiple of 16 */
  void* peer2; /* work space: i32 [rows][512], at a multiple of 16 */
  void* sums; /* work space: f32 [rows][4608], at a multiple of 4 */
  void* inner0; /* read and written: half [stripe][4096], at a multiple of 16 */
  void* inner1; /* read and written: half [stripe][4096], at a multiple of 16 */
  void* inner2; /* read and written: half [stripe][4096], at a multiple of 16 */
  void* inner3; /* read and written: half [stripe][4096], at a multiple of 16 */
} attention_qwen_long_inner_t;
DOORS_CHECK(sizeof(attention_qwen_long_inner_t) == 264, "layout");
DOORS_CHECK(offsetof(attention_qwen_long_inner_t, inner3) == 256, "layout");
int32_t attention_qwen_long_inner(const attention_qwen_long_inner_t* d, void* queue);

/* Score query rows on one card, share KV across eight rows and eight query heads per KV head */
typedef struct attention_qwen_long_index_one_t {
  int32_t rows; /* 9..=4096 */
  int32_t keep; /* 1..=1 */
  int32_t pages; /* 1..=65536 */
  int32_t slots; /* 16..=1048576 */
  const void* first; /* read: i32 [1], at a multiple of 4 */
  const void* places; /* read: i32 [rows], at a multiple of 4 */
  const void* table; /* read: i32 [pages], at a multiple of 4 */
  const void* projected; /* read: half [rows][9856], at a multiple of 16 */
  const void* qnorm; /* read: half [256], at a multiple of 16 */
  const void* knorm; /* read: half [256], at a multiple of 16 */
  const void* iqnorm; /* read: half [128], at a multiple of 16 */
  const void* iknorm; /* read: half [128], at a multiple of 16 */
  const void* angles; /* read: f32 [rows][2][64], at a multiple of 4 */
  const void* past; /* read: half [3][128], at a multiple of 16 */
  void* history; /* written: half [keep][3][128], at a multiple of 16 */
  void* keys; /* read and written: half [slots][2][256], at a multiple of 16 */
  void* values; /* read and written: half [slots][2][256], at a multiple of 16 */
  void* index; /* read and written: half [slots / 4][128], at a multiple of 16 */
  void* scores; /* work space: f32 [rows][slots / 4], at a multiple of 16 */
  void* chosen; /* work space: i32 [rows][512], at a multiple of 16 */
  void* sums; /* work space: f32 [(rows * 12864) + ((up(rows, 8) / 8) * 8224)], at a multiple of 16 */
  void* output; /* written: half [rows][16][256], at a multiple of 16; may be missing */
} attention_qwen_long_index_one_t;
DOORS_CHECK(sizeof(attention_qwen_long_index_one_t) == 160, "layout");
DOORS_CHECK(offsetof(attention_qwen_long_index_one_t, output) == 152, "layout");
int32_t attention_qwen_long_index_one(const attention_qwen_long_index_one_t* d, void* queue);

/* Transpose the relative bank, extend the current tap and retain the Q and R factors */
typedef struct attention_ink_table_t {
  const void* q_scale; /* read: f32 [12][128], at a multiple of 4 */
  const void* r_scale; /* read: f32 [12][16], at a multiple of 4 */
  const void* rel_proj; /* read: f32 [16][1024], at a multiple of 4 */
  const void* k_taps; /* read: f32 [4][256], at a multiple of 4 */
  const void* v_taps; /* read: f32 [4][256], at a multiple of 4 */
  void* table; /* written: u8 [47872], at a multiple of 128 */
} attention_ink_table_t;
DOORS_CHECK(sizeof(attention_ink_table_t) == 48, "layout");
DOORS_CHECK(offsetof(attention_ink_table_t, table) == 40, "layout");
int32_t attention_ink_table(const attention_ink_table_t* d, void* queue);

/* Inkling round attention with a 1088-place ring of half keys and values */
typedef struct attention_ink_local_t {
  int32_t slots; /* 1..=8 */
  uint64_t kv_step; /* 0..=34359738368 */
  uint64_t history_step; /* 0..=34359738368 */
  uint64_t limit; /* 1..=5500000000 */
  void* head; /* read and written: i32 [16], at a multiple of 16 */
  const void* wide; /* read: half [8][3872], at a multiple of 16 */
  void* kv; /* read and written: u8 [((slots - 1) * kv_step) + 1114112], at a multiple of 16 */
  void* history; /* read and written: u8 [((slots - 1) * history_step) + 32768], at a multiple of 16 */
  const void* table; /* read: u8 [47872], at a multiple of 128 */
  void* gated; /* written: half [8][1536], at a multiple of 16 */
  void* room; /* read and written: u8 [1228800], at a multiple of 128 */
  void* status; /* read and written: u32 [1], at a multiple of 4 */
} attention_ink_local_t;
DOORS_CHECK(sizeof(attention_ink_local_t) == 96, "layout");
DOORS_CHECK(offsetof(attention_ink_local_t, status) == 88, "layout");
int32_t attention_ink_local(const attention_ink_local_t* d, void* queue);

/* Inkling round attention with a full prefix of eight-bit keys and values */
typedef struct attention_ink_global_t {
  int32_t slots; /* 1..=8 */
  int32_t pages; /* 1..=342 */
  uint64_t kv_step; /* 0..=34359738368 */
  uint64_t history_step; /* 0..=34359738368 */
  uint64_t limit; /* 1..=5500000000 */
  void* head; /* read and written: i32 [16], at a multiple of 16 */
  const void* wide; /* read: half [8][3872], at a multiple of 16 */
  void* kv; /* read and written: u8 [((slots - 1) * kv_step) + (pages * 2359296)], at a multiple of 16 */
  void* history; /* read and written: u8 [((slots - 1) * history_step) + 32768], at a multiple of 16 */
  const void* table; /* read: u8 [47872], at a multiple of 128 */
  void* gated; /* written: half [8][1536], at a multiple of 16 */
  void* room; /* read and written: u8 [1228800], at a multiple of 128 */
  void* status; /* read and written: u32 [1], at a multiple of 4 */
} attention_ink_global_t;
DOORS_CHECK(sizeof(attention_ink_global_t) == 96, "layout");
DOORS_CHECK(offsetof(attention_ink_global_t, status) == 88, "layout");
int32_t attention_ink_global(const attention_ink_global_t* d, void* queue);

/* Muse round_all with full attention in Ink slabs of eight places */
typedef struct attention_round_eight_t {
  int32_t rows; /* 1..=8 */
  int32_t heads; /* 8..=32. of Q: 8 or 16 over one head of K and V, 32 over two */
  int32_t kv_heads; /* 1..=2 */
  int32_t slots; /* 16..=67108848. rows that keys and values have room for */
  int32_t pages; /* 1..=8388608. entries of the page table */
  float eps;
  float scale; /* of the scores, before the softmax */
  const void* length; /* read: i32 [1], at a multiple of 4. rows of the chat, those of this round among them */
  const void* places; /* read: i32 [rows], at a multiple of 4. the slot for K and V of each row; -1: they are not kept */
  const void* table; /* read: i32 [pages], at a multiple of 4. page of the chat -> page of keys and values */
  const void* family; /* read: i32 [rows], at a multiple of 4. as in round_window */
  const void* gate; /* read: half [rows][heads][128], at a multiple of 16 */
  const void* k; /* read: half [rows][kv_heads][128], at a multiple of 16 */
  const void* v; /* read: half [rows][kv_heads][128], at a multiple of 16 */
  void* q; /* read and written: half [rows][heads][128], at a multiple of 16. normed where it lies */
  void* keys; /* read and written: u8 [slots][kv_heads][144], at a multiple of 16 */
  void* values; /* read and written: u8 [slots][kv_heads][144], at a multiple of 16 */
  void* sums; /* work space: f32 [rows][85760], at a multiple of 16 */
  void* output; /* written: half [rows][heads][128], at a multiple of 16 */
} attention_round_eight_t;
DOORS_CHECK(sizeof(attention_round_eight_t) == 128, "layout");
DOORS_CHECK(offsetof(attention_round_eight_t, output) == 120, "layout");
int32_t attention_round_eight(const attention_round_eight_t* d, void* queue);

/* Muse rounds_all with full attention in Ink slabs of eight places */
typedef struct attention_rounds_eight_t {
  int32_t rows; /* 1..=64. of all chats together */
  int32_t chats; /* 1..=64. entries: a chat with 1 to 8 of its rows, or with none */
  int32_t tables; /* 1..=256. lines of the page tables */
  int32_t heads; /* 8..=32. of Q: 8 or 16 over one head of K and V, 32 over two */
  int32_t kv_heads; /* 1..=2 */
  int32_t slots; /* 16..=67108848 */
  int32_t pages; /* 1..=8388608. entries of each chat's page table */
  float eps;
  float scale;
  const void* starts; /* read: i32 [chats + 1], at a multiple of 4. a chat's first row in this round, no more than 8 before the next chat's; the last number is `rows` */
  const void* length; /* read: i32 [chats], at a multiple of 4. rows of each entry's chat up to its last row here */
  const void* whose; /* read: i32 [chats], at a multiple of 4. each entry's line in `table` */
  const void* places; /* read: i32 [rows], at a multiple of 4. the slot for K and V of each row; -1: they are not kept */
  const void* table; /* read: i32 [tables][pages], at a multiple of 4. page of the chat -> page of keys and values */
  const void* family; /* read: i32 [rows], at a multiple of 4. as in round_window; bit 0 is the chat's first row */
  const void* gate; /* read: half [rows][heads][128], at a multiple of 16 */
  const void* k; /* read: half [rows][kv_heads][128], at a multiple of 16 */
  const void* v; /* read: half [rows][kv_heads][128], at a multiple of 16 */
  void* q; /* read and written: half [rows][heads][128], at a multiple of 16 */
  void* keys; /* read and written: u8 [slots][kv_heads][144], at a multiple of 16 */
  void* values; /* read and written: u8 [slots][kv_heads][144], at a multiple of 16 */
  void* sums; /* work space: f32 [rows][85760], at a multiple of 16 */
  void* output; /* written: half [rows][heads][128], at a multiple of 16 */
} attention_rounds_eight_t;
DOORS_CHECK(sizeof(attention_rounds_eight_t) == 152, "layout");
DOORS_CHECK(offsetof(attention_rounds_eight_t, output) == 144, "layout");
int32_t attention_rounds_eight(const attention_rounds_eight_t* d, void* queue);

/* Muse keep_all with full attention in Ink slabs of eight places */
typedef struct attention_keep_eight_t {
  int32_t rows; /* 1..=16384 */
  int32_t kv_heads; /* 1..=2 */
  int32_t slots; /* 16..=67108848 */
  float eps;
  const void* places; /* read: i32 [rows], at a multiple of 4. the slot of each row; -1: it is not kept */
  const void* k; /* read: half [rows][kv_heads][128], at a multiple of 16 */
  const void* v; /* read: half [rows][kv_heads][128], at a multiple of 16 */
  void* keys; /* read and written: u8 [slots][kv_heads][144], at a multiple of 16 */
  void* values; /* read and written: u8 [slots][kv_heads][144], at a multiple of 16 */
} attention_keep_eight_t;
DOORS_CHECK(sizeof(attention_keep_eight_t) == 56, "layout");
DOORS_CHECK(offsetof(attention_keep_eight_t, values) == 48, "layout");
int32_t attention_keep_eight(const attention_keep_eight_t* d, void* queue);

/* Muse prompt_all with full attention in Ink slabs of eight places */
typedef struct attention_prompt_eight_t {
  int32_t rows; /* 1..=16384 */
  int32_t heads; /* 8..=32. of Q: 8 or 16 for each head of K and V */
  int32_t kv_heads; /* 1..=2 */
  int32_t slots; /* 16..=67108848 */
  int32_t pages; /* 1..=8388608 */
  int32_t expected; /* 1..=134217728. rows that the chat has, as far as is known: only the time hangs on it */
  float eps;
  float scale;
  const void* length; /* read: i32 [1], at a multiple of 4. rows of the chat, those of this pass among them */
  const void* table; /* read: i32 [pages], at a multiple of 4. page of the chat -> page of keys and values */
  const void* q; /* read: half [rows][heads][128], at a multiple of 16 */
  const void* gate; /* read: half [rows][heads][128], at a multiple of 16 */
  const void* keys; /* read: u8 [slots][kv_heads][144], at a multiple of 16 */
  const void* values; /* read: u8 [slots][kv_heads][144], at a multiple of 16 */
  void* sums; /* work space: f32 [320][16640], at a multiple of 16. 21 MB, however many rows */
  void* output; /* written: half [rows][heads][128], at a multiple of 16 */
} attention_prompt_eight_t;
DOORS_CHECK(sizeof(attention_prompt_eight_t) == 96, "layout");
DOORS_CHECK(offsetof(attention_prompt_eight_t, output) == 88, "layout");
int32_t attention_prompt_eight(const attention_prompt_eight_t* d, void* queue);

#undef DOORS_CHECK
#ifdef __cplusplus
}
#endif
