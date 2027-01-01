/* made by doors-make from kernels/state/doors.def. Do not change it here. */
#pragma once
#include <stddef.h>
#include <stdint.h>

/* The library gives this number back from state_doors(): the engine refuses one that was built for other doors. */
#define STATE_DOORS 0xea1f4a22b0fcb532ull

#ifdef __cplusplus
extern "C" {
#define DOORS_CHECK static_assert
#else
#define DOORS_CHECK _Static_assert
#endif

uint64_t state_doors(void);
/* What must be ready once a card, before anything waits. 0 is good. */
int32_t state_open(void* queue);
/* Why the last call of this thread was not good. */
const char* state_why(void);

/* Copy each embedding to each of four residual streams */
typedef struct state_expand_t {
  int32_t rows; /* 1..=4096 */
  const void* words; /* read: i32 [rows], at a multiple of 4. -1 means a zero embedding for warmup */
  const void* table; /* read: half [248320][2048], at a multiple of 16 */
  void* wide; /* written: f32 [rows][4][2048], at a multiple of 4 */
} state_expand_t;
DOORS_CHECK(sizeof(state_expand_t) == 32, "layout");
DOORS_CHECK(offsetof(state_expand_t, wide) == 24, "layout");
int32_t state_expand(const state_expand_t* d, void* queue);

/* Read a four-stream residual and compute the four write gains */
typedef struct state_mix_t {
  int32_t rows; /* 1..=4096 */
  const void* wide; /* read: f32 [rows][4][2048], at a multiple of 4 */
  const void* norm; /* read: half [4][2048], at a multiple of 16. x = flatten(RMS per stream) */
  const void* down; /* read: half [256][8192], at a multiple of 16. z = SiLU(down*x / 4) */
  const void* up; /* read: half [8192][256], at a multiple of 16. m = sigmoid(up*z) */
  const void* block; /* read: half [4][8192], at a multiple of 16; may be missing. absent only at final read */
  void* hidden; /* written: half [rows][2048], at a multiple of 16. mean over streams of x*m */
  void* gains; /* written: f32 [rows][4], at a multiple of 4. 2*sigmoid(block*x / 4), zero if absent */
  void* scratch; /* work space: f32 [rows][8192 + 256], at a multiple of 4 */
} state_mix_t;
DOORS_CHECK(sizeof(state_mix_t) == 72, "layout");
DOORS_CHECK(offsetof(state_mix_t, scratch) == 64, "layout");
int32_t state_mix(const state_mix_t* d, void* queue);

/* Add gains[s] times result into wide[s] for all four streams */
typedef struct state_inject_t {
  int32_t rows; /* 1..=4096 */
  const void* gains; /* read: f32 [rows][4], at a multiple of 4 */
  const void* result; /* read: half [rows][2048], at a multiple of 16 */
  void* wide; /* read and written: f32 [rows][4][2048], at a multiple of 4 */
} state_inject_t;
DOORS_CHECK(sizeof(state_inject_t) == 32, "layout");
DOORS_CHECK(offsetof(state_inject_t, wide) == 24, "layout");
int32_t state_inject(const state_inject_t* d, void* queue);

/* Add gated n-gram values and their dilated convolution to the streams */
typedef struct state_lexical_t {
  int32_t rows; /* 1..=4096 */
  int32_t keep; /* 1..=8. rows at up to 8, one final boundary for longer reads */
  float scale; /* 0.005126953125 */
  const void* features; /* read: u8 [rows][16][128], at a multiple of 16. E4M3FN times scale, host lookup, bigrams then trigrams */
  const void* key; /* read: half [8192][2048], at a multiple of 16 */
  const void* value; /* read: half [2048][2048], at a multiple of 16. one projection shared across streams */
  const void* nk; /* read: half [4][2048], at a multiple of 16. d = dot(RMS(key*features,nk),RMS(wide,nq))/sqrt(2048) per stream */
  const void* nq; /* read: half [4][2048], at a multiple of 16 */
  const void* nc; /* read: half [4][2048], at a multiple of 16. g = sigmoid(sign(d)*sqrt(max(abs(d),1e-6))) * value projection */
  const void* conv; /* read: half [8192][4], at a multiple of 16. taps -9,-6,-3,0 on RMS(g,nc) */
  const void* past; /* read: half [9][8192], at a multiple of 16. oldest first, normalized values */
  void* history; /* written: half [keep][9][8192], at a multiple of 16 */
  void* wide; /* read and written: f32 [rows][4][2048], at a multiple of 4. add g + SiLU(depthwise conv) */
  void* scratch; /* work space: f32 [rows][(8192 * 3) + 2048], at a multiple of 4 */
} state_lexical_t;
DOORS_CHECK(sizeof(state_lexical_t) == 104, "layout");
DOORS_CHECK(offsetof(state_lexical_t, scratch) == 96, "layout");
int32_t state_lexical(const state_lexical_t* d, void* queue);

/* Gated DeltaNet, one FP32 matrix per value head, in causal order */
typedef struct state_delta_t {
  int32_t rows; /* 1..=4096 */
  int32_t keep; /* 1..=8. rows at up to 8, or 1: the last one's only. One final boundary for longer reads */
  const void* projected; /* read: half [rows][12352], at a multiple of 16. Q 2048, K 2048, V 4096, z 4096, b 32, a 32 */
  const void* conv; /* read: half [8192][4], at a multiple of 16. -3,-2,-1,0 on raw QKV then SiLU */
  const void* decay; /* read: half [32], at a multiple of 16. A_log */
  const void* bias; /* read: half [32], at a multiple of 16. dt_bias */
  const void* norm; /* read: half [128], at a multiple of 16. plain w here, no +1 */
  const void* past; /* read: half [3][8192], at a multiple of 16. oldest first, raw QKV */
  const void* before; /* read: f32 [32][128][128], at a multiple of 4. [value head][key][value] */
  void* history; /* written: half [keep][3][8192], at a multiple of 16 */
  void* matrices; /* written: f32 [keep][32][128][128], at a multiple of 4 */
  void* output; /* written: half [rows][32][128], at a multiple of 16 */
  void* scratch; /* work space: f32 [rows][8192], at a multiple of 4 */
} state_delta_t;
DOORS_CHECK(sizeof(state_delta_t) == 96, "layout");
DOORS_CHECK(offsetof(state_delta_t, scratch) == 88, "layout");
int32_t state_delta(const state_delta_t* d, void* queue);

/* Inject the previous result during the next RMS read */
typedef struct state_add_mix_t {
  int32_t rows; /* 1..=4096 */
  const void* result; /* read: half [rows][2048], at a multiple of 16 */
  void* wide; /* read and written: f32 [rows][4][2048], at a multiple of 4 */
  const void* norm; /* read: half [4][2048], at a multiple of 16 */
  const void* down; /* read: half [256][8192], at a multiple of 16 */
  const void* up; /* read: half [8192][256], at a multiple of 16 */
  const void* block; /* read: half [4][8192], at a multiple of 16; may be missing */
  void* hidden; /* written: half [rows][2048], at a multiple of 16 */
  void* gains; /* read and written: f32 [rows][4], at a multiple of 4 */
  void* scratch; /* work space: f32 [rows][8192 + 256], at a multiple of 4 */
} state_add_mix_t;
DOORS_CHECK(sizeof(state_add_mix_t) == 80, "layout");
DOORS_CHECK(offsetof(state_add_mix_t, scratch) == 72, "layout");
int32_t state_add_mix(const state_add_mix_t* d, void* queue);

/* Repeat each embedding along three streams */
typedef struct state_triple_t {
  int32_t rows; /* 1..=4096 */
  const void* input; /* read: half [rows][3072], at a multiple of 16 */
  void* wide; /* written: half [rows][3][3072], at a multiple of 16 */
} state_triple_t;
DOORS_CHECK(sizeof(state_triple_t) == 24, "layout");
DOORS_CHECK(offsetof(state_triple_t, wide) == 16, "layout");
int32_t state_triple(const state_triple_t* d, void* queue);

/* RMS of the sigmoid-weighted sum of three residual streams */
typedef struct state_read_three_t {
  int32_t rows; /* 1..=4096 */
  const void* wide; /* read: half [rows][3][3072], at a multiple of 16 */
  const void* read; /* read: half [3], at a multiple of 16 */
  const void* norm; /* read: half [3072], at a multiple of 16 */
  void* output; /* written: half [rows][3072], at a multiple of 16 */
} state_read_three_t;
DOORS_CHECK(sizeof(state_read_three_t) == 40, "layout");
DOORS_CHECK(offsetof(state_read_three_t, output) == 32, "layout");
int32_t state_read_three(const state_read_three_t* d, void* queue);

/* Retain old streams and add one update or shared plus routed */
typedef struct state_write_three_t {
  int32_t rows; /* 1..=4096 */
  void* wide; /* read and written: half [rows][3][3072], at a multiple of 16 */
  const void* write; /* read: half [3], at a multiple of 16 */
  const void* retention; /* read: half [3], at a multiple of 16 */
  const void* update; /* read: half [rows][3072], at a multiple of 16 */
  const void* routed; /* read: half [rows][3072], at a multiple of 16; may be missing */
} state_write_three_t;
DOORS_CHECK(sizeof(state_write_three_t) == 48, "layout");
DOORS_CHECK(offsetof(state_write_three_t, routed) == 40, "layout");
int32_t state_write_three(const state_write_three_t* d, void* queue);

/* TP4 prompt ordered expert sum, local norm and up projection by quarters */
typedef struct state_nano_read_latent_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 4..=4 */
  int32_t stride; /* 16..=1073741824 */
  void* box0; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box1; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box2; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box3; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  int32_t rows; /* 512..=4096 */
  const void* input; /* read: half [rows][768], at a multiple of 16 */
  const void* norm; /* read: half [768], at a multiple of 16 */
  const void* matrix; /* read: half [3072][768], at a multiple of 16 */
  void* mid; /* work space: half [rows][768], at a multiple of 16 */
  void* output; /* written: half [rows][3072], at a multiple of 16 */
} state_nano_read_latent_t;
DOORS_CHECK(sizeof(state_nano_read_latent_t) == 96, "layout");
DOORS_CHECK(offsetof(state_nano_read_latent_t, output) == 88, "layout");
int32_t state_nano_read_latent(const state_nano_read_latent_t* d, void* queue);

/* TP4 whole projection and three-stream update on the rank's quarter only */
typedef struct state_nano_read_own_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 4..=4 */
  int32_t stride; /* 16..=1073741824 */
  void* box0; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box1; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box2; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box3; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  int32_t rows; /* 512..=4096 */
  int32_t width; /* 384..=3072 */
  const void* input; /* read: half [rows][width], at a multiple of 16. mixer columns or full FFN rows of this rank */
  const void* matrix; /* read: half [3072][4 * width], at a multiple of 16 */
  void* heads; /* work space: half [rows][width], at a multiple of 16; may be missing */
  void* partial; /* work space: half [rows / 4][3072], at a multiple of 16 */
  void* wide; /* read and written: half [rows / 4][3][3072], at a multiple of 16 */
  const void* write; /* read: half [3], at a multiple of 16 */
  const void* retention; /* read: half [3], at a multiple of 16 */
  const void* routed; /* read: half [rows / 4][3072], at a multiple of 16; may be missing */
  const void* read; /* read: half [3], at a multiple of 16; may be missing */
  const void* norm; /* read: half [3072], at a multiple of 16; may be missing */
  void* output; /* written: half [rows / 4][3072], at a multiple of 16; may be missing */
} state_nano_read_own_t;
DOORS_CHECK(sizeof(state_nano_read_own_t) == 144, "layout");
DOORS_CHECK(offsetof(state_nano_read_own_t, output) == 136, "layout");
int32_t state_nano_read_own(const state_nano_read_own_t* d, void* queue);

/* From one mixer of a long pass to the next, on the card that keeps a row: output product, streams, feed-forward, router and the next recurrence's product in one launch */
typedef struct state_nano_between_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 1..=4. one: a test on one card, where what the others send lies there already */
  int32_t stride; /* 16..=1073741824 */
  void* box0; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing */
  void* box1; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing */
  void* box2; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing */
  void* box3; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing */
  int32_t rows; /* 65..=4096. of one chat, side by side, cut in four; the first cards have one more */
  int32_t first; /* 0..=4095 */
  int32_t own; /* 1..=1024 */
  int32_t blocks; /* 1..=320. so many take tiles from the line */
  int32_t heads; /* 64..=4096. what the mixer made of a row: 1536 numbers of a recurrence, 4096 of an attention, or the 3072 of a word */
  int32_t inner; /* 0..=12288. columns of w1; 0: no feed-forward product */
  const void* mixed; /* read: half [own][heads], at a multiple of 16 */
  const void* out; /* read: half [3072][heads], at a multiple of 16; may be missing. none: `mixed` are the words' numbers, with which the streams begin */
  const void* write; /* read: half [3], at a multiple of 16; may be missing */
  const void* keep; /* read: half [3], at a multiple of 16; may be missing */
  void* streams; /* read and written: half [own][3][3072], at a multiple of 16; may be missing */
  void* begun; /* written: half [own][3][3072], at a multiple of 16; may be missing. in place of `streams` where they begin */
  const void* feed_read; /* read: half [3], at a multiple of 16; may be missing */
  const void* feed_norm; /* read: half [3072], at a multiple of 16; may be missing */
  const void* w1; /* read: half [inner][3072], at a multiple of 16; may be missing */
  const void* w2; /* read: half [3072][inner], at a multiple of 16; may be missing */
  const void* feed_write; /* read: half [3], at a multiple of 16; may be missing */
  const void* feed_keep; /* read: half [3], at a multiple of 16; may be missing */
  const void* shares; /* read: half [4][up(rows, 4) / 4][768], at a multiple of 16; may be missing. the experts' sums of the four cards for this card's rows */
  const void* shares_norm; /* read: half [768], at a multiple of 16; may be missing */
  const void* up; /* read: half [3072][768], at a multiple of 16; may be missing */
  const void* next_read; /* read: half [3], at a multiple of 16. the read of the next mixer, or of the end */
  const void* next_norm; /* read: half [3072], at a multiple of 16 */
  const void* short_read; /* read: half [3], at a multiple of 16; may be missing. the next layer's shortcut to its router */
  const void* short_norm; /* read: half [3072], at a multiple of 16; may be missing */
  const void* gate; /* read: half [512][3072], at a multiple of 16; may be missing */
  const void* bias; /* read: f32 [512], at a multiple of 4; may be missing */
  const void* down; /* read: half [768][3072], at a multiple of 16; may be missing */
  const void* project; /* read: half [4632][3072], at a multiple of 16; may be missing. the next recurrence's matrix */
  void* projected; /* written: half [rows][4632], at a multiple of 16; may be missing */
  void* fed; /* work space: half [own][3072], at a multiple of 16; may be missing */
  void* fed_sizes; /* work space: f32 [own][32], at a multiple of 16; may be missing */
  void* hidden; /* work space: half [own][inner], at a multiple of 16; may be missing */
  void* summed; /* work space: half [own][768], at a multiple of 16; may be missing */
  void* shortcut; /* work space: half [own][3072], at a multiple of 16; may be missing */
  void* short_sizes; /* work space: f32 [own][32], at a multiple of 16; may be missing */
  void* logits; /* work space: f32 [own][512], at a multiple of 16; may be missing */
  void* seen0; /* read and written: half [rows][3072], at a multiple of 16; may be missing. on card 0: the next mixer's input before its norm */
  void* seen1; /* read and written: half [rows][3072], at a multiple of 16; may be missing. on card 1: the next mixer's input before its norm */
  void* seen2; /* read and written: half [rows][3072], at a multiple of 16; may be missing. on card 2: the next mixer's input before its norm */
  void* seen3; /* read and written: half [rows][3072], at a multiple of 16; may be missing. on card 3: the next mixer's input before its norm */
  void* sizes0; /* read and written: f32 [rows][32], at a multiple of 16; may be missing. on card 0: its squares in 24 parts */
  void* sizes1; /* read and written: f32 [rows][32], at a multiple of 16; may be missing. on card 1: its squares in 24 parts */
  void* sizes2; /* read and written: f32 [rows][32], at a multiple of 16; may be missing. on card 2: its squares in 24 parts */
  void* sizes3; /* read and written: f32 [rows][32], at a multiple of 16; may be missing. on card 3: its squares in 24 parts */
  void* latent0; /* read and written: half [rows][768], at a multiple of 16; may be missing. on card 0: what the experts take */
  void* latent1; /* read and written: half [rows][768], at a multiple of 16; may be missing. on card 1: what the experts take */
  void* latent2; /* read and written: half [rows][768], at a multiple of 16; may be missing. on card 2: what the experts take */
  void* latent3; /* read and written: half [rows][768], at a multiple of 16; may be missing. on card 3: what the experts take */
  void* ids0; /* read and written: i32 [rows][10], at a multiple of 8; may be missing */
  void* ids1; /* read and written: i32 [rows][10], at a multiple of 8; may be missing */
  void* ids2; /* read and written: i32 [rows][10], at a multiple of 8; may be missing */
  void* ids3; /* read and written: i32 [rows][10], at a multiple of 8; may be missing */
  void* gains0; /* read and written: f32 [rows][10], at a multiple of 8; may be missing */
  void* gains1; /* read and written: f32 [rows][10], at a multiple of 8; may be missing */
  void* gains2; /* read and written: f32 [rows][10], at a multiple of 8; may be missing */
  void* gains3; /* read and written: f32 [rows][10], at a multiple of 8; may be missing */
  void* desk0; /* read and written: i32 [256], at a multiple of 16; may be missing */
  void* desk1; /* read and written: i32 [256], at a multiple of 16; may be missing */
  void* desk2; /* read and written: i32 [256], at a multiple of 16; may be missing */
  void* desk3; /* read and written: i32 [256], at a multiple of 16; may be missing */
} state_nano_between_t;
DOORS_CHECK(sizeof(state_nano_between_t) == 512, "layout");
DOORS_CHECK(offsetof(state_nano_between_t, desk3) == 504, "layout");
int32_t state_nano_between(const state_nano_between_t* d, void* queue);

/* The numbers of a long pass's words go to the cards that keep their rows, once all cards are through with the pass before */
typedef struct state_nano_words_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 4..=4 */
  int32_t stride; /* 16..=1073741824 */
  void* box0; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box1; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box2; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box3; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  int32_t rows; /* 65..=4096 */
  int32_t entries; /* 1..=65536. of the words' table on a card */
  const void* tokens; /* read: i32 [rows], at a multiple of 4 */
  const void* shard; /* read: half [entries][3072], at a multiple of 16 */
  void* mixed0; /* read and written: half [up(rows, 4) / 4][3072], at a multiple of 16 */
  void* mixed1; /* read and written: half [up(rows, 4) / 4][3072], at a multiple of 16 */
  void* mixed2; /* read and written: half [up(rows, 4) / 4][3072], at a multiple of 16 */
  void* mixed3; /* read and written: half [up(rows, 4) / 4][3072], at a multiple of 16 */
} state_nano_words_t;
DOORS_CHECK(sizeof(state_nano_words_t) == 104, "layout");
DOORS_CHECK(offsetof(state_nano_words_t, mixed3) == 96, "layout");
int32_t state_nano_words(const state_nano_words_t* d, void* queue);

/* The last read of a long pass, after its norm, of all rows on every card */
typedef struct state_nano_final_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 1..=4 */
  int32_t stride; /* 16..=1073741824 */
  void* box0; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing */
  void* box1; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing */
  void* box2; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing */
  void* box3; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing */
  int32_t rows; /* 65..=4096 */
  int32_t first; /* 0..=4095 */
  int32_t own; /* 1..=1024 */
  const void* sizes; /* read: f32 [rows][32], at a multiple of 16 */
  void* seen0; /* read and written: half [rows][3072], at a multiple of 16; may be missing */
  void* seen1; /* read and written: half [rows][3072], at a multiple of 16; may be missing */
  void* seen2; /* read and written: half [rows][3072], at a multiple of 16; may be missing */
  void* seen3; /* read and written: half [rows][3072], at a multiple of 16; may be missing */
} state_nano_final_t;
DOORS_CHECK(sizeof(state_nano_final_t) == 104, "layout");
DOORS_CHECK(offsetof(state_nano_final_t, seen3) == 96, "layout");
int32_t state_nano_final(const state_nano_final_t* d, void* queue);

/* Gather four normalized quarters for the next Nano mixer */
typedef struct state_nano_read_share_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 4..=4 */
  int32_t stride; /* 16..=1073741824 */
  void* box0; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box1; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box2; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box3; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  int32_t rows; /* 512..=4096 */
  const void* input; /* read: half [rows / 4][3072], at a multiple of 16 */
  void* output; /* written: half [rows][3072], at a multiple of 16 */
} state_nano_read_share_t;
DOORS_CHECK(sizeof(state_nano_read_share_t) == 72, "layout");
DOORS_CHECK(offsetof(state_nano_read_share_t, output) == 64, "layout");
int32_t state_nano_read_share(const state_nano_read_share_t* d, void* queue);

/* TP4 ordered expert sum, norm and up projection kept on the owning rank */
typedef struct state_nano_read_up_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 4..=4 */
  int32_t stride; /* 16..=1073741824 */
  void* box0; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box1; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box2; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box3; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  int32_t rows; /* 512..=4096 */
  const void* input; /* read: half [rows][768], at a multiple of 16 */
  const void* norm; /* read: half [768], at a multiple of 16 */
  const void* matrix; /* read: half [3072][768], at a multiple of 16 */
  void* mid; /* work space: half [rows][768], at a multiple of 16 */
  void* output; /* written: half [rows / 4][3072], at a multiple of 16 */
} state_nano_read_up_t;
DOORS_CHECK(sizeof(state_nano_read_up_t) == 96, "layout");
DOORS_CHECK(offsetof(state_nano_read_up_t, output) == 88, "layout");
int32_t state_nano_read_up(const state_nano_read_up_t* d, void* queue);

/* TP4 whole output projection by row quarters and three-stream update */
typedef struct state_nano_read_rows_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 4..=4 */
  int32_t stride; /* 16..=1073741824 */
  void* box0; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box1; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box2; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box3; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  int32_t rows; /* 512..=4096. whole 128-row tiles per rank */
  int32_t width; /* 384..=3072. one rank's width */
  const void* input; /* read: half [rows][width], at a multiple of 16. mixer columns or full FFN rows of this rank */
  const void* matrix; /* read: half [3072][4 * width], at a multiple of 16 */
  void* heads; /* work space: half [rows][width], at a multiple of 16; may be missing. mixers gather four sets of columns */
  void* partial; /* work space: half [rows / 4][3072], at a multiple of 16 */
  void* wide; /* read and written: half [rows][3][3072], at a multiple of 16 */
  const void* write; /* read: half [3], at a multiple of 16 */
  const void* retention; /* read: half [3], at a multiple of 16 */
  const void* routed; /* read: half [rows][3072], at a multiple of 16; may be missing */
  const void* read; /* read: half [3], at a multiple of 16; may be missing */
  const void* norm; /* read: half [3072], at a multiple of 16; may be missing */
  void* output; /* written: half [rows][3072], at a multiple of 16; may be missing */
} state_nano_read_rows_t;
DOORS_CHECK(sizeof(state_nano_read_rows_t) == 144, "layout");
DOORS_CHECK(offsetof(state_nano_read_rows_t, output) == 136, "layout");
int32_t state_nano_read_rows(const state_nano_read_rows_t* d, void* queue);

/* TP4 prompt projection, reduce-scatter, all-gather and three-stream update */
typedef struct state_nano_read_wide_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 4..=4 */
  int32_t stride; /* 16..=1073741824 */
  void* box0; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box1; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box2; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box3; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  int32_t rows; /* 65..=4096 */
  int32_t width; /* 384..=6144 */
  int32_t streams; /* 3..=3 */
  const void* input; /* read: half [rows][width], at a multiple of 16 */
  const void* matrix; /* read: half [3072][width], at a multiple of 16 */
  void* partial; /* work space: half [rows][3072], at a multiple of 16 */
  void* wide; /* read and written: half [rows][3][3072], at a multiple of 16 */
  const void* write; /* read: half [3], at a multiple of 16 */
  const void* retention; /* read: half [3], at a multiple of 16 */
  const void* routed; /* read: half [rows][3072], at a multiple of 16; may be missing */
  const void* read; /* read: half [3], at a multiple of 16; may be missing */
  const void* norm; /* read: half [3072], at a multiple of 16; may be missing */
  void* output; /* written: half [rows][3072], at a multiple of 16; may be missing */
} state_nano_read_wide_t;
DOORS_CHECK(sizeof(state_nano_read_wide_t) == 144, "layout");
DOORS_CHECK(offsetof(state_nano_read_wide_t, output) == 136, "layout");
int32_t state_nano_read_wide(const state_nano_read_wide_t* d, void* queue);

/* Nano TP4 prompt convolution and chunked GDP for one span */
typedef struct state_nano_read_t {
  int32_t rows; /* 65..=4096 */
  int32_t slots; /* 1..=24 */
  const void* banked; /* read: i32 [1][4], at a multiple of 4. 0, rows, slot or -1 for warmup, bank to begin in * 16 + save prompt */
  const void* projected; /* read: half [rows][4632], at a multiple of 16 */
  const void* taps; /* read: half [4224][4], at a multiple of 16 */
  const void* decay; /* read: half [6], at a multiple of 16 */
  const void* bias; /* read: half [6], at a multiple of 16 */
  const void* norm; /* read: half [6][64], at a multiple of 16 */
  void* tail; /* read and written: half [slots][10][3][4224], at a multiple of 16 */
  void* state; /* read and written: f32 [slots][10][6][128][64], at a multiple of 4 */
  void* output; /* written: half [rows][6][64], at a multiple of 16 */
  void* conv; /* work space: half [rows][4224], at a multiple of 16 */
  void* gated; /* work space: f32 [rows][6][64], at a multiple of 4 */
  void* wy; /* work space: half [up(rows, 16) / 16][6][18178], at a multiple of 16 */
} state_nano_read_t;
DOORS_CHECK(sizeof(state_nano_read_t) == 104, "layout");
DOORS_CHECK(offsetof(state_nano_read_t, wy) == 96, "layout");
int32_t state_nano_read(const state_nano_read_t* d, void* queue);

/* Depthwise convolution and three successive corrections per head */
typedef struct state_gdp_t {
  int32_t rows; /* 1..=4096 */
  int32_t heads; /* 6..=12 */
  int32_t slots; /* 1..=24 */
  int32_t groups; /* 1..=24 */
  const void* banked; /* read: i32 [groups][4], at a multiple of 4. first row, length, distinct slot, bank to begin in * 16 + save prompt (0/1) */
  const void* projected; /* read: half [rows][heads * 772], at a multiple of 16 */
  const void* taps; /* read: half [heads * 704][4], at a multiple of 16 */
  const void* decay; /* read: half [heads], at a multiple of 16. A_log */
  const void* bias; /* read: half [heads], at a multiple of 16. dt_bias */
  const void* norm; /* read: half [heads][64], at a multiple of 16 */
  void* tail; /* read and written: half [slots][10][3][heads * 704], at a multiple of 16 */
  void* state; /* read and written: f32 [slots][10][heads][128][64], at a multiple of 4 */
  void* output; /* written: half [rows][heads][64], at a multiple of 16 */
  void* conv; /* work space: half [rows][heads * 704], at a multiple of 16 */
  void* gated; /* work space: f32 [rows][heads][64], at a multiple of 4. before weighted RMS */
} state_gdp_t;
DOORS_CHECK(sizeof(state_gdp_t) == 104, "layout");
DOORS_CHECK(offsetof(state_gdp_t, gated) == 96, "layout");
int32_t state_gdp(const state_gdp_t* d, void* queue);

/* Replicate B embedding to four streams and set pre to (1,0,0,0) */
typedef struct state_seed_t {
  int32_t rows; /* 1..=4092 */
  const void* ids; /* read: i32 [rows], at a multiple of 4 */
  const void* table; /* read: u8 [129280][5120][2], at a multiple of 16 */
  void* wide; /* written: f32 [rows][4][5120], at a multiple of 4 */
  void* pre; /* written: f32 [rows][4], at a multiple of 4 */
  void* mix; /* written: f32 [rows][20], at a multiple of 4; may be missing. no gains, and a transport that leaves the streams as they are */
} state_seed_t;
DOORS_CHECK(sizeof(state_seed_t) == 48, "layout");
DOORS_CHECK(offsetof(state_seed_t, mix) == 40, "layout");
int32_t state_seed(const state_seed_t* d, void* queue);

/* state_seed fused with draft_spark_stamp (following=None) for the drafter's guesses */
typedef struct state_seed_stamp_t {
  int32_t rows; /* 1..=6 */
  const void* ids; /* read: i32 [rows], at a multiple of 4 */
  const void* table; /* read: u8 [129280][5120][2], at a multiple of 16 */
  const void* meta; /* read: i32 [8], at a multiple of 4 */
  void* wide; /* written: f32 [rows][4][5120], at a multiple of 4 */
  void* pre; /* written: f32 [rows][4], at a multiple of 4 */
  void* mix; /* written: f32 [rows][20], at a multiple of 4 */
  void* kept; /* written: i32 [1], at a multiple of 4 */
  void* positions; /* written: u64 [rows], at a multiple of 8 */
  void* angles; /* written: f32 [rows][64], at a multiple of 4 */
  void* clear; /* written: i32 [4162], at a multiple of 4 */
} state_seed_stamp_t;
DOORS_CHECK(sizeof(state_seed_stamp_t) == 88, "layout");
DOORS_CHECK(offsetof(state_seed_stamp_t, clear) == 80, "layout");
int32_t state_seed_stamp(const state_seed_stamp_t* d, void* queue);

/* Multi-chat state_seed_stamp (2..=4 chats, 5 guesses each) in one launch */
typedef struct state_seed_stamp_many_t {
  int32_t chats; /* 2..=4 */
  const void* table; /* read: u8 [129280][5120][2], at a multiple of 16 */
  const void* ids0; /* read: i32 [5], at a multiple of 4 */
  const void* ids1; /* read: i32 [5], at a multiple of 4 */
  const void* ids2; /* read: i32 [5], at a multiple of 4; may be missing */
  const void* ids3; /* read: i32 [5], at a multiple of 4; may be missing */
  const void* meta0; /* read: i32 [8], at a multiple of 4 */
  const void* meta1; /* read: i32 [8], at a multiple of 4 */
  const void* meta2; /* read: i32 [8], at a multiple of 4; may be missing */
  const void* meta3; /* read: i32 [8], at a multiple of 4; may be missing */
  void* wide; /* written: f32 [chats * 5][4][5120], at a multiple of 4 */
  void* pre; /* written: f32 [chats * 5][4], at a multiple of 4 */
  void* mix; /* written: f32 [chats * 5][20], at a multiple of 4 */
  void* kept0; /* written: i32 [1], at a multiple of 4 */
  void* kept1; /* written: i32 [1], at a multiple of 4 */
  void* kept2; /* written: i32 [1], at a multiple of 4; may be missing */
  void* kept3; /* written: i32 [1], at a multiple of 4; may be missing */
  void* positions0; /* written: u64 [5], at a multiple of 8 */
  void* positions1; /* written: u64 [5], at a multiple of 8 */
  void* positions2; /* written: u64 [5], at a multiple of 8; may be missing */
  void* positions3; /* written: u64 [5], at a multiple of 8; may be missing */
  void* angles0; /* written: f32 [5][64], at a multiple of 4 */
  void* angles1; /* written: f32 [5][64], at a multiple of 4 */
  void* angles2; /* written: f32 [5][64], at a multiple of 4; may be missing */
  void* angles3; /* written: f32 [5][64], at a multiple of 4; may be missing */
  void* clear0; /* written: i32 [4162], at a multiple of 4 */
  void* clear1; /* written: i32 [4162], at a multiple of 4 */
  void* clear2; /* written: i32 [4162], at a multiple of 4; may be missing */
  void* clear3; /* written: i32 [4162], at a multiple of 4; may be missing */
} state_seed_stamp_many_t;
DOORS_CHECK(sizeof(state_seed_stamp_many_t) == 232, "layout");
DOORS_CHECK(offsetof(state_seed_stamp_many_t, clear3) == 224, "layout");
int32_t state_seed_stamp_many(const state_seed_stamp_many_t* d, void* queue);

/* Project 24 scaled rows then add the gated value to each stream */
typedef struct state_engram_t {
  int32_t rows; /* 1..=4092 */
  int32_t span; /* 1..=200000000 */
  const void* features; /* read: u8 [rows][24][264], at a multiple of 16. each 256 E4M3FN then 8 E8M0 */
  const void* matrix; /* read: u8 [span], at a multiple of 16. F[25600,6144], B q[4,5120], B k[4,5120] */
  void* wide; /* read and written: f32 [rows][4][5120], at a multiple of 4 */
  void* temp; /* work space: f32 [rows][25600], at a multiple of 4 */
} state_engram_t;
DOORS_CHECK(sizeof(state_engram_t) == 40, "layout");
DOORS_CHECK(offsetof(state_engram_t, temp) == 32, "layout");
int32_t state_engram(const state_engram_t* d, void* queue);

/* The Engram's rows as FP16, rounded once; a missing row is the last one again */
typedef struct state_engram_rows_t {
  int32_t rows; /* 1..=6 */
  const void* features; /* read: u8 [rows][24][264], at a multiple of 8 */
  void* output; /* written: half [6][6144], at a multiple of 16 */
} state_engram_rows_t;
DOORS_CHECK(sizeof(state_engram_rows_t) == 24, "layout");
DOORS_CHECK(offsetof(state_engram_rows_t, output) == 16, "layout");
int32_t state_engram_rows(const state_engram_rows_t* d, void* queue);

/* Every stream takes the value by as much as its key says */
typedef struct state_engram_gate_t {
  int32_t rows; /* 1..=6 */
  const void* vectors; /* read: half [rows][5][5120], at a multiple of 4. four keys, then the value */
  const void* weight; /* read: f32 [4][5120], at a multiple of 8. q times k */
  void* wide; /* read and written: f32 [rows][4][5120], at a multiple of 8 */
} state_engram_gate_t;
DOORS_CHECK(sizeof(state_engram_gate_t) == 32, "layout");
DOORS_CHECK(offsetof(state_engram_gate_t, wide) == 24, "layout");
int32_t state_engram_gate(const state_engram_gate_t* d, void* queue);

/* The Engram's rows as FP16 for up to eight rows */
typedef struct state_engram_rows8_t {
  int32_t rows; /* 1..=8 */
  const void* features; /* read: u8 [rows][24][264], at a multiple of 8 */
  void* output; /* written: half [8][6144], at a multiple of 16 */
} state_engram_rows8_t;
DOORS_CHECK(sizeof(state_engram_rows8_t) == 24, "layout");
DOORS_CHECK(offsetof(state_engram_rows8_t, output) == 16, "layout");
int32_t state_engram_rows8(const state_engram_rows8_t* d, void* queue);

/* Every stream takes the value by as much as its key says, up to eight rows */
typedef struct state_engram_gate8_t {
  int32_t rows; /* 1..=8 */
  const void* vectors; /* read: half [rows][5][5120], at a multiple of 4 */
  const void* weight; /* read: f32 [4][5120], at a multiple of 8 */
  void* wide; /* read and written: f32 [rows][4][5120], at a multiple of 8 */
} state_engram_gate8_t;
DOORS_CHECK(sizeof(state_engram_gate8_t) == 32, "layout");
DOORS_CHECK(offsetof(state_engram_gate8_t, wide) == 24, "layout");
int32_t state_engram_gate8(const state_engram_gate8_t* d, void* queue);

/* Read with the old pre and compute gains, transport and next pre */
typedef struct state_sinkhorn_t {
  int32_t rows; /* 1..=4092 */
  int32_t span; /* 1..=3000000 */
  const void* wide; /* read: f32 [rows][4][5120], at a multiple of 4 */
  const void* matrix; /* read: u8 [span], at a multiple of 16. f32 fn[24,20480], scale[3], base[24], B norm[5120] */
  void* pre; /* read and written: f32 [rows][4], at a multiple of 4 */
  void* hidden; /* written: half [rows][5120], at a multiple of 16 */
  void* mix; /* written: f32 [rows][20], at a multiple of 4 */
} state_sinkhorn_t;
DOORS_CHECK(sizeof(state_sinkhorn_t) == 48, "layout");
DOORS_CHECK(offsetof(state_sinkhorn_t, mix) == 40, "layout");
int32_t state_sinkhorn(const state_sinkhorn_t* d, void* queue);

/* wide[j] becomes gain[j] times result plus sum_i C[i,j] wide[i] */
typedef struct state_transport_t {
  int32_t rows; /* 1..=4092 */
  const void* mix; /* read: f32 [rows][20], at a multiple of 4 */
  int32_t shares; /* 1..=4. one reduced vector or four local stripes */
  const void* result; /* read: half [shares][rows][5120], at a multiple of 16 */
  void* wide; /* read and written: f32 [rows][4][5120], at a multiple of 4 */
} state_transport_t;
DOORS_CHECK(sizeof(state_transport_t) == 40, "layout");
DOORS_CHECK(offsetof(state_transport_t, wide) == 32, "layout");
int32_t state_transport(const state_transport_t* d, void* queue);

/* Elementwise mean of the four input streams before one of 37,38,39, times 2^-6 as in flash_read_tap */
typedef struct state_tap_t {
  int32_t rows; /* 1..=4092 */
  const void* wide; /* read: f32 [rows][4][5120], at a multiple of 4 */
  void* mean; /* written: half [rows][5120], at a multiple of 16 */
} state_tap_t;
DOORS_CHECK(sizeof(state_tap_t) == 24, "layout");
DOORS_CHECK(offsetof(state_tap_t, mean) == 16, "layout");
int32_t state_tap(const state_tap_t* d, void* queue);

/* Select the local Q, K, V, z, b and a rows from an intact projection */
typedef struct state_delta_project_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 2..=4 */
  int32_t rows; /* 1..=4096 */
  const void* hidden; /* read: half [rows][2048], at a multiple of 16 */
  const void* matrix; /* read: half [12352][2048], at a multiple of 16 */
  void* projected; /* written: half [rows][12352 / cards], at a multiple of 16 */
} state_delta_project_t;
DOORS_CHECK(sizeof(state_delta_project_t) == 40, "layout");
DOORS_CHECK(offsetof(state_delta_project_t, projected) == 32, "layout");
int32_t state_delta_project(const state_delta_project_t* d, void* queue);

/* One Q and K per pair of local value heads */
typedef struct state_delta_part_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 2..=4 */
  int32_t rows; /* 1..=4096 */
  int32_t keep; /* 1..=8 */
  const void* projected; /* read: half [rows][12352 / cards], at a multiple of 16 */
  const void* conv; /* read: half [8192][4], at a multiple of 16 */
  const void* decay; /* read: half [32 / cards], at a multiple of 16 */
  const void* bias; /* read: half [32 / cards], at a multiple of 16 */
  const void* norm; /* read: half [128], at a multiple of 16 */
  const void* past; /* read: half [3][8192 / cards], at a multiple of 16 */
  const void* before; /* read: f32 [32 / cards][128][128], at a multiple of 4 */
  void* history; /* written: half [keep][3][8192 / cards], at a multiple of 16 */
  void* matrices; /* written: f32 [keep][32 / cards][128][128], at a multiple of 4 */
  void* output; /* written: half [rows][4096 / cards], at a multiple of 16 */
  void* scratch; /* work space: f32 [rows][8192 / cards], at a multiple of 4 */
} state_delta_part_t;
DOORS_CHECK(sizeof(state_delta_part_t) == 104, "layout");
DOORS_CHECK(offsetof(state_delta_part_t, scratch) == 96, "layout");
int32_t state_delta_part(const state_delta_part_t* d, void* queue);

/* Take rank-ordered FP32 sums while loading the four-stream mixer */
typedef struct state_qwen_mix_t {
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
  void* wide; /* read and written: f32 [rows][4][2048], at a multiple of 4 */
  const void* norm; /* read: half [4][2048], at a multiple of 16 */
  const void* down; /* read: half [256][8192], at a multiple of 16 */
  const void* up; /* read: half [8192][256], at a multiple of 16 */
  const void* block; /* read: half [4][8192], at a multiple of 16; may be missing */
  void* hidden; /* written: half [rows][2048], at a multiple of 16 */
  void* gains; /* read and written: f32 [rows][4], at a multiple of 4 */
  void* scratch; /* work space: f32 [rows][8192 + 256], at a multiple of 4 */
} state_qwen_mix_t;
DOORS_CHECK(sizeof(state_qwen_mix_t) == 128, "layout");
DOORS_CHECK(offsetof(state_qwen_mix_t, scratch) == 120, "layout");
int32_t state_qwen_mix(const state_qwen_mix_t* d, void* queue);

/* The four streams of up to sixteen rows, each of four cards a quarter of both matrices; before it, if named, a half layer's last matrix */
typedef struct state_qwen_mixer_t {
  int32_t rank; /* 0..=3 */
  int32_t rows; /* 1..=16 */
  int32_t incoming; /* 0..=1 */
  const void* seen; /* read: half [rows][1024], at a multiple of 16; may be missing */
  const void* matrix; /* read: half [2048][4096], at a multiple of 16; may be missing */
  void* state; /* read and written: u8 [256], at a multiple of 16 */
  void* post0; /* read and written: u8 [1010944], at a multiple of 16 */
  void* post1; /* read and written: u8 [1010944], at a multiple of 16 */
  void* post2; /* read and written: u8 [1010944], at a multiple of 16 */
  void* post3; /* read and written: u8 [1010944], at a multiple of 16 */
  void* wide; /* read and written: f32 [rows][4][2048], at a multiple of 16 */
  const void* norm; /* read: half [4][2048], at a multiple of 16 */
  const void* down; /* read: half [256][8192], at a multiple of 16 */
  const void* up; /* read: half [8192][256], at a multiple of 16 */
  const void* block; /* read: half [4][8192], at a multiple of 16; may be missing */
  void* hidden; /* written: half [rows][2048], at a multiple of 16 */
  void* gains; /* read and written: f32 [rows][4], at a multiple of 4 */
  void* work; /* read and written: f32 [147664], at a multiple of 16 */
} state_qwen_mixer_t;
DOORS_CHECK(sizeof(state_qwen_mixer_t) == 136, "layout");
DOORS_CHECK(offsetof(state_qwen_mixer_t, work) == 128, "layout");
int32_t state_qwen_mixer(const state_qwen_mixer_t* d, void* queue);

/* All of a state layer that comes before its experts, for up to sixteen rows of up to eight chats on one of four cards, with the mixer behind it */
typedef struct state_qwen_delta_t {
  int32_t rank; /* 0..=3 */
  int32_t rows; /* 1..=16. one chat's stand together */
  int32_t slots; /* 1..=64. chats that the card has room for */
  int32_t which[8]; /* 0..=63. each chat's slot */
  int32_t counts[8]; /* 0..=8. each chat's rows; 0 behind the last one */
  int32_t stride; /* 188928..=67108864. bytes from a chat's tapes to those of the next slot, a multiple of 16 */
  void* state; /* read and written: u8 [256], at a multiple of 16 */
  void* post0; /* read and written: u8 [1010944], at a multiple of 16 */
  void* post1; /* read and written: u8 [1010944], at a multiple of 16 */
  void* post2; /* read and written: u8 [1010944], at a multiple of 16 */
  void* post3; /* read and written: u8 [1010944], at a multiple of 16 */
  void* hidden; /* read and written: half [rows][2048], at a multiple of 16. taken by the projection, then given by the mixer */
  const void* matrix; /* read: half [12352][2048], at a multiple of 16 */
  const void* conv; /* read: half [8192][4], at a multiple of 16 */
  const void* decay; /* read: half [8], at a multiple of 16 */
  const void* bias; /* read: half [8], at a multiple of 16 */
  const void* norm; /* read: half [128], at a multiple of 16 */
  const void* pending; /* read: i32 [slots][4], at a multiple of 4. one word: rows of the chat's last round that stayed + 16 * the tape they are in + 32 if the past is in tail */
  void* before; /* read and written: f32 [slots][8][128][128], at a multiple of 16. the state before the rows of the last round, then before these */
  const void* tail; /* read: half [slots][3][2048], at a multiple of 16 */
  void* tapes; /* read and written: u8 [slots][stride], at a multiple of 16. what the rows of two rounds do to the state: the first 188,928 bytes of a slot's part */
  const void* last; /* read: half [2048][4096], at a multiple of 16 */
  void* wide; /* read and written: f32 [rows][4][2048], at a multiple of 16 */
  const void* mix_norm; /* read: half [4][2048], at a multiple of 16 */
  const void* mix_down; /* read: half [256][8192], at a multiple of 16 */
  const void* mix_up; /* read: half [8192][256], at a multiple of 16 */
  const void* mix_block; /* read: half [4][8192], at a multiple of 16; may be missing */
  void* mixed; /* written: half [rows][2048], at a multiple of 16; may be missing. if named, the mixer gives its rows here */
  void* gains; /* read and written: f32 [rows][4], at a multiple of 4 */
  void* mix_work; /* read and written: f32 [147664], at a multiple of 16 */
  void* work; /* read and written: u32 [123456], at a multiple of 16 */
} state_qwen_delta_t;
DOORS_CHECK(sizeof(state_qwen_delta_t) == 280, "layout");
DOORS_CHECK(offsetof(state_qwen_delta_t, work) == 272, "layout");
int32_t state_qwen_delta(const state_qwen_delta_t* d, void* queue);

/* What the n-grams of up to sixteen rows stand for, one of four cards' part: its stream's keys, and a quarter of the values, which all are told */
typedef struct state_qwen_features_t {
  int32_t rank; /* 0..=3 */
  int32_t rows; /* 1..=16. one chat's stand together */
  int32_t slots; /* 1..=64 */
  int32_t which[8]; /* 0..=63. each chat's slot */
  int32_t counts[8]; /* 0..=8. each chat's rows; 0 behind the last one */
  int32_t stride; /* 16..=67108864. bytes from a slot's letters to those of the next one; this and the next one are multiples of 16 */
  int32_t first; /* 0..=67108848. where in a slot's letters its rows' features stand, as qwen_lexical has them: 2,048 bytes a row */
  float scale; /* 0.005126953125 */
  const void* letters; /* read: u8 [slots][stride], at a multiple of 16 */
  const void* key; /* read: half [8192][2048], at a multiple of 16. read is this card's quarter of both */
  const void* value; /* read: half [2048][2048], at a multiple of 16 */
  void* keys; /* written: f32 [rows][2048], at a multiple of 16 */
  void* mail0; /* read and written: u8 [131328], at a multiple of 16. links/qwen_lexed.cuh */
  void* mail1; /* read and written: u8 [131328], at a multiple of 16 */
  void* mail2; /* read and written: u8 [131328], at a multiple of 16 */
  void* mail3; /* read and written: u8 [131328], at a multiple of 16 */
} state_qwen_features_t;
DOORS_CHECK(sizeof(state_qwen_features_t) == 152, "layout");
DOORS_CHECK(offsetof(state_qwen_features_t, mail3) == 144, "layout");
int32_t state_qwen_features(const state_qwen_features_t* d, void* queue);

/* The n-gram update of up to sixteen rows on one of four cards, behind the first layer's experts, and the mixer behind it */
typedef struct state_qwen_lexed_t {
  int32_t rank; /* 0..=3 */
  int32_t rows; /* 1..=16 */
  int32_t slots; /* 1..=64 */
  int32_t which[8]; /* 0..=63 */
  int32_t counts[8]; /* 0..=8 */
  void* state; /* read and written: u8 [256], at a multiple of 16 */
  void* post0; /* read and written: u8 [1010944], at a multiple of 16 */
  void* post1; /* read and written: u8 [1010944], at a multiple of 16 */
  void* post2; /* read and written: u8 [1010944], at a multiple of 16 */
  void* post3; /* read and written: u8 [1010944], at a multiple of 16 */
  void* mail0; /* read and written: u8 [131328], at a multiple of 16. as qwen_features has filled them; zero behind this */
  void* mail1; /* read and written: u8 [131328], at a multiple of 16 */
  void* mail2; /* read and written: u8 [131328], at a multiple of 16 */
  void* mail3; /* read and written: u8 [131328], at a multiple of 16 */
  void* hidden; /* written: half [rows][2048], at a multiple of 16 */
  const void* keys; /* read: f32 [rows][2048], at a multiple of 16 */
  const void* nk; /* read: half [4][2048], at a multiple of 16. these five as qwen_lexical has them */
  const void* nq; /* read: half [4][2048], at a multiple of 16 */
  const void* nc; /* read: half [4][2048], at a multiple of 16 */
  const void* conv; /* read: half [8192][4], at a multiple of 16 */
  const void* past; /* read: half [slots][9][8192], at a multiple of 16 */
  void* history; /* read and written: half [slots][8][9][8192], at a multiple of 16. behind each of a chat's rows */
  void* wide; /* read and written: f32 [rows][4][2048], at a multiple of 16 */
  const void* mix_norm; /* read: half [4][2048], at a multiple of 16 */
  const void* mix_down; /* read: half [256][8192], at a multiple of 16 */
  const void* mix_up; /* read: half [8192][256], at a multiple of 16 */
  const void* mix_block; /* read: half [4][8192], at a multiple of 16; may be missing */
  void* gains; /* read and written: f32 [rows][4], at a multiple of 4 */
  void* mix_work; /* read and written: f32 [147664], at a multiple of 16 */
} state_qwen_lexed_t;
DOORS_CHECK(sizeof(state_qwen_lexed_t) == 272, "layout");
DOORS_CHECK(offsetof(state_qwen_lexed_t, mix_work) == 264, "layout");
int32_t state_qwen_lexed(const state_qwen_lexed_t* d, void* queue);

/* Bring the rows of a chat's last written round that stayed into the states of all its state layers */
typedef struct state_qwen_settle_t {
  int32_t layers; /* 1..=48 */
  int32_t slots; /* 1..=64 */
  int32_t slot; /* 0..=63 */
  int32_t stride; /* 188928..=67108864. as in qwen_delta, so the next two */
  const void* pending; /* read: i32 [slots][4], at a multiple of 4 */
  const void* tapes; /* read: u8 [layers][slots][stride], at a multiple of 16 */
  void* before; /* read and written: f32 [layers][slots][8][128][128], at a multiple of 16 */
  void* tail; /* read and written: half [layers][slots][3][2048], at a multiple of 16 */
} state_qwen_settle_t;
DOORS_CHECK(sizeof(state_qwen_settle_t) == 48, "layout");
DOORS_CHECK(offsetof(state_qwen_settle_t, tail) == 40, "layout");
int32_t state_qwen_settle(const state_qwen_settle_t* d, void* queue);

/* The four streams of up to sixteen rows on one card; before it, if named, a half layer's last matrix */
typedef struct state_qwen_mixer_one_t {
  int32_t rows; /* 1..=16 */
  int32_t incoming; /* 0..=1 */
  const void* seen; /* read: half [rows][4096], at a multiple of 16; may be missing */
  const void* matrix; /* read: half [2048][4096], at a multiple of 16; may be missing */
  void* state; /* read and written: u8 [256], at a multiple of 16 */
  void* post; /* read and written: u8 [419584], at a multiple of 16 */
  void* wide; /* read and written: f32 [rows][4][2048], at a multiple of 16 */
  const void* norm; /* read: half [4][2048], at a multiple of 16 */
  const void* down; /* read: half [256][8192], at a multiple of 16 */
  const void* up; /* read: half [8192][256], at a multiple of 16 */
  const void* block; /* read: half [4][8192], at a multiple of 16; may be missing */
  void* hidden; /* written: half [rows][2048], at a multiple of 16 */
  void* gains; /* read and written: f32 [rows][4], at a multiple of 4 */
  void* work; /* read and written: f32 [590032], at a multiple of 16 */
} state_qwen_mixer_one_t;
DOORS_CHECK(sizeof(state_qwen_mixer_one_t) == 104, "layout");
DOORS_CHECK(offsetof(state_qwen_mixer_one_t, work) == 96, "layout");
int32_t state_qwen_mixer_one(const state_qwen_mixer_one_t* d, void* queue);

/* The four streams of up to sixteen rows on one card with twelve-bit weights; before it, if named, a half layer's last matrix */
typedef struct state_qwen_mixer_twelve_one_t {
  int32_t rows; /* 1..=16 */
  int32_t incoming; /* 0..=1 */
  float scale[3]; /* 2^(by - 3) for down, up, and optional matrix */
  const void* seen; /* read: half [rows][4096], at a multiple of 16; may be missing */
  const void* matrix; /* read: u8 [12582912], at a multiple of 16; may be missing. 2048 x 4096 in twelve-bit units */
  void* state; /* read and written: u8 [256], at a multiple of 16 */
  void* post; /* read and written: u8 [419584], at a multiple of 16 */
  void* wide; /* read and written: f32 [rows][4][2048], at a multiple of 16 */
  const void* norm; /* read: half [4][2048], at a multiple of 16 */
  const void* down; /* read: u8 [3145728], at a multiple of 16. 256 x 8192 in twelve-bit units */
  const void* up; /* read: u8 [3145728], at a multiple of 16. 8192 x 256 in twelve-bit units */
  const void* block; /* read: half [4][8192], at a multiple of 16; may be missing */
  void* hidden; /* written: half [rows][2048], at a multiple of 16 */
  void* gains; /* read and written: f32 [rows][4], at a multiple of 4 */
  void* work; /* read and written: f32 [590032], at a multiple of 16 */
} state_qwen_mixer_twelve_one_t;
DOORS_CHECK(sizeof(state_qwen_mixer_twelve_one_t) == 120, "layout");
DOORS_CHECK(offsetof(state_qwen_mixer_twelve_one_t, work) == 112, "layout");
int32_t state_qwen_mixer_twelve_one(const state_qwen_mixer_twelve_one_t* d, void* queue);

/* All of a state layer that comes before its experts, for up to sixteen rows of up to eight chats on one card, with the mixer behind it */
typedef struct state_qwen_delta_one_t {
  int32_t rows; /* 1..=16 */
  int32_t slots; /* 1..=64 */
  int32_t which[8]; /* 0..=63 */
  int32_t counts[8]; /* 0..=8 */
  int32_t stride; /* 755712..=67108864. bytes from a chat's tapes to those of the next slot, a multiple of 16 */
  void* state; /* read and written: u8 [256], at a multiple of 16 */
  void* post; /* read and written: u8 [419584], at a multiple of 16 */
  void* hidden; /* read and written: half [rows][2048], at a multiple of 16 */
  const void* matrix; /* read: half [12352][2048], at a multiple of 16 */
  const void* conv; /* read: half [8192][4], at a multiple of 16 */
  const void* decay; /* read: half [32], at a multiple of 16 */
  const void* bias; /* read: half [32], at a multiple of 16 */
  const void* norm; /* read: half [128], at a multiple of 16 */
  const void* pending; /* read: i32 [slots][4], at a multiple of 4 */
  void* before; /* read and written: f32 [slots][32][128][128], at a multiple of 16 */
  const void* tail; /* read: half [slots][3][8192], at a multiple of 16 */
  void* tapes; /* read and written: u8 [slots][stride], at a multiple of 16 */
  const void* last; /* read: half [2048][4096], at a multiple of 16 */
  void* wide; /* read and written: f32 [rows][4][2048], at a multiple of 16 */
  const void* mix_norm; /* read: half [4][2048], at a multiple of 16 */
  const void* mix_down; /* read: half [256][8192], at a multiple of 16 */
  const void* mix_up; /* read: half [8192][256], at a multiple of 16 */
  const void* mix_block; /* read: half [4][8192], at a multiple of 16; may be missing */
  void* mixed; /* written: half [rows][2048], at a multiple of 16; may be missing */
  void* gains; /* read and written: f32 [rows][4], at a multiple of 4 */
  void* mix_work; /* read and written: f32 [590032], at a multiple of 16 */
  void* work; /* read and written: u32 [493632], at a multiple of 16 */
} state_qwen_delta_one_t;
DOORS_CHECK(sizeof(state_qwen_delta_one_t) == 256, "layout");
DOORS_CHECK(offsetof(state_qwen_delta_one_t, work) == 248, "layout");
int32_t state_qwen_delta_one(const state_qwen_delta_one_t* d, void* queue);

/* All of a state layer that comes before its experts, with twelve-bit projection, output, and mixer weights, for up to sixteen rows of up to eight chats on one card, with the mixer behind it */
typedef struct state_qwen_delta_twelve_one_t {
  int32_t rows; /* 1..=16 */
  int32_t slots; /* 1..=64 */
  int32_t which[8]; /* 0..=63 */
  int32_t counts[8]; /* 0..=8 */
  int32_t stride; /* 755712..=67108864. bytes from a chat's tapes to those of the next slot, a multiple of 16 */
  float scale[4]; /* 2^(by - 3) for matrix, last, mix_down, and mix_up */
  void* state; /* read and written: u8 [256], at a multiple of 16 */
  void* post; /* read and written: u8 [419584], at a multiple of 16 */
  void* hidden; /* read and written: half [rows][2048], at a multiple of 16 */
  const void* matrix; /* read: u8 [37945344], at a multiple of 16. 12352 x 2048 in twelve-bit units */
  const void* conv; /* read: half [8192][4], at a multiple of 16 */
  const void* decay; /* read: half [32], at a multiple of 16 */
  const void* bias; /* read: half [32], at a multiple of 16 */
  const void* norm; /* read: half [128], at a multiple of 16 */
  const void* pending; /* read: i32 [slots][4], at a multiple of 4 */
  void* before; /* read and written: f32 [slots][32][128][128], at a multiple of 16 */
  const void* tail; /* read: half [slots][3][8192], at a multiple of 16 */
  void* tapes; /* read and written: u8 [slots][stride], at a multiple of 16 */
  const void* last; /* read: u8 [12582912], at a multiple of 16. 2048 x 4096 in twelve-bit units */
  void* wide; /* read and written: f32 [rows][4][2048], at a multiple of 16 */
  const void* mix_norm; /* read: half [4][2048], at a multiple of 16 */
  const void* mix_down; /* read: u8 [3145728], at a multiple of 16. 256 x 8192 in twelve-bit units */
  const void* mix_up; /* read: u8 [3145728], at a multiple of 16. 8192 x 256 in twelve-bit units */
  const void* mix_block; /* read: half [4][8192], at a multiple of 16; may be missing */
  void* mixed; /* written: half [rows][2048], at a multiple of 16; may be missing */
  void* gains; /* read and written: f32 [rows][4], at a multiple of 4 */
  void* mix_work; /* read and written: f32 [590032], at a multiple of 16 */
  void* work; /* read and written: u32 [493632], at a multiple of 16 */
} state_qwen_delta_twelve_one_t;
DOORS_CHECK(sizeof(state_qwen_delta_twelve_one_t) == 272, "layout");
DOORS_CHECK(offsetof(state_qwen_delta_twelve_one_t, work) == 264, "layout");
int32_t state_qwen_delta_twelve_one(const state_qwen_delta_twelve_one_t* d, void* queue);

/* All of a state layer that comes before its experts, with twelve-bit projection, output, and mixer weights, for 9 to 64 rows of up to eight chats on one card, with the mixer behind it */
typedef struct state_qwen_delta_wide_twelve_one_t {
  int32_t rows; /* 9..=64 */
  int32_t slots; /* 1..=64 */
  int32_t which[8]; /* 0..=63 */
  int32_t counts[8]; /* 0..=8 */
  int32_t stride; /* 755712..=67108864. bytes from a chat's tapes to those of the next slot, a multiple of 16 */
  float scale[4]; /* 2^(by - 3) for matrix, last, mix_down, and mix_up */
  void* hidden; /* read and written: half [rows][2048], at a multiple of 16 */
  const void* matrix; /* read: u8 [37945344], at a multiple of 16. 12352 x 2048 in twelve-bit units */
  const void* conv; /* read: half [8192][4], at a multiple of 16 */
  const void* decay; /* read: half [32], at a multiple of 16 */
  const void* bias; /* read: half [32], at a multiple of 16 */
  const void* norm; /* read: half [128], at a multiple of 16 */
  const void* pending; /* read: i32 [slots][4], at a multiple of 4 */
  void* before; /* read and written: f32 [slots][32][128][128], at a multiple of 16 */
  const void* tail; /* read: half [slots][3][8192], at a multiple of 16 */
  void* tapes; /* read and written: u8 [slots][stride], at a multiple of 16 */
  const void* last; /* read: u8 [12582912], at a multiple of 16. 2048 x 4096 in twelve-bit units */
  void* wide; /* read and written: f32 [rows][4][2048], at a multiple of 16 */
  const void* mix_norm; /* read: half [4][2048], at a multiple of 16 */
  const void* mix_down; /* read: u8 [3145728], at a multiple of 16. 256 x 8192 in twelve-bit units */
  const void* mix_up; /* read: u8 [3145728], at a multiple of 16. 8192 x 256 in twelve-bit units */
  const void* mix_block; /* read: half [4][8192], at a multiple of 16; may be missing */
  void* mixed; /* written: half [rows][2048], at a multiple of 16; may be missing */
  void* gains; /* read and written: f32 [rows][4], at a multiple of 4 */
  void* work; /* work space: u8 [4734976], at a multiple of 256 */
} state_qwen_delta_wide_twelve_one_t;
DOORS_CHECK(sizeof(state_qwen_delta_wide_twelve_one_t) == 248, "layout");
DOORS_CHECK(offsetof(state_qwen_delta_wide_twelve_one_t, work) == 240, "layout");
int32_t state_qwen_delta_wide_twelve_one(const state_qwen_delta_wide_twelve_one_t* d, void* queue);

/* Expand a Qwen4 twelve-bit matrix (standard, shared_up, or shared_down) to exact row-major FP16 */
typedef struct state_qwen_open_twelve_t {
  int32_t rows; /* 256..=12352. multiple of 8 */
  int32_t cols; /* 256..=8192. multiple of 128 */
  int32_t layout; /* 0..=2. 0=standard, 1=shared_up (512x2048), 2=shared_down (2048x512) */
  float scale; /* 2^(by - 3) */
  const void* codes; /* read: u8 [((rows * cols) * 3) / 2], at a multiple of 16 */
  void* output; /* written: half [rows][cols], at a multiple of 16 */
} state_qwen_open_twelve_t;
DOORS_CHECK(sizeof(state_qwen_open_twelve_t) == 32, "layout");
DOORS_CHECK(offsetof(state_qwen_open_twelve_t, output) == 24, "layout");
int32_t state_qwen_open_twelve(const state_qwen_open_twelve_t* d, void* queue);

/* Bring the rows of a chat's last written round that stayed into the states of all its state layers on one card */
typedef struct state_qwen_settle_one_t {
  int32_t layers; /* 1..=48 */
  int32_t slots; /* 1..=64 */
  int32_t slot; /* 0..=63 */
  int32_t stride; /* 755712..=67108864 */
  const void* pending; /* read: i32 [slots][4], at a multiple of 4 */
  const void* tapes; /* read: u8 [layers][slots][stride], at a multiple of 16 */
  void* before; /* read and written: f32 [layers][slots][32][128][128], at a multiple of 16 */
  void* tail; /* read and written: half [layers][slots][3][8192], at a multiple of 16 */
} state_qwen_settle_one_t;
DOORS_CHECK(sizeof(state_qwen_settle_one_t) == 48, "layout");
DOORS_CHECK(offsetof(state_qwen_settle_one_t, tail) == 40, "layout");
int32_t state_qwen_settle_one(const state_qwen_settle_one_t* d, void* queue);

/* What the n-grams of up to sixteen rows stand for on one card: all four streams' keys and the values */
typedef struct state_qwen_features_one_t {
  int32_t rows; /* 1..=16 */
  int32_t slots; /* 1..=64 */
  int32_t which[8]; /* 0..=63 */
  int32_t counts[8]; /* 0..=8 */
  int32_t stride; /* 16..=67108864 */
  int32_t first; /* 0..=67108848 */
  float scale;
  const void* letters; /* read: u8 [slots][stride], at a multiple of 16 */
  const void* key; /* read: half [8192][2048], at a multiple of 16 */
  const void* value; /* read: half [2048][2048], at a multiple of 16 */
  void* keys; /* written: f32 [rows][4][2048], at a multiple of 16 */
  void* mail; /* read and written: u8 [131328], at a multiple of 16 */
} state_qwen_features_one_t;
DOORS_CHECK(sizeof(state_qwen_features_one_t) == 128, "layout");
DOORS_CHECK(offsetof(state_qwen_features_one_t, mail) == 120, "layout");
int32_t state_qwen_features_one(const state_qwen_features_one_t* d, void* queue);

/* The n-gram update of up to sixteen rows on one card, behind the first layer's experts, and the mixer behind it */
typedef struct state_qwen_lexed_one_t {
  int32_t rows; /* 1..=16 */
  int32_t slots; /* 1..=64 */
  int32_t which[8]; /* 0..=63 */
  int32_t counts[8]; /* 0..=8 */
  void* state; /* read and written: u8 [256], at a multiple of 16 */
  void* post; /* read and written: u8 [419584], at a multiple of 16 */
  void* mail; /* read and written: u8 [131328], at a multiple of 16 */
  void* hidden; /* written: half [rows][2048], at a multiple of 16 */
  const void* keys; /* read: f32 [rows][4][2048], at a multiple of 16 */
  const void* nk; /* read: half [4][2048], at a multiple of 16 */
  const void* nq; /* read: half [4][2048], at a multiple of 16 */
  const void* nc; /* read: half [4][2048], at a multiple of 16 */
  const void* conv; /* read: half [8192][4], at a multiple of 16 */
  const void* past; /* read: half [slots][9][8192], at a multiple of 16 */
  void* history; /* read and written: half [slots][8][9][8192], at a multiple of 16 */
  void* wide; /* read and written: f32 [rows][4][2048], at a multiple of 16 */
  const void* mix_norm; /* read: half [4][2048], at a multiple of 16 */
  const void* mix_down; /* read: half [256][8192], at a multiple of 16 */
  const void* mix_up; /* read: half [8192][256], at a multiple of 16 */
  const void* mix_block; /* read: half [4][8192], at a multiple of 16; may be missing */
  void* gains; /* read and written: f32 [rows][4], at a multiple of 4 */
  void* mix_work; /* read and written: f32 [590032], at a multiple of 16 */
} state_qwen_lexed_one_t;
DOORS_CHECK(sizeof(state_qwen_lexed_one_t) == 216, "layout");
DOORS_CHECK(offsetof(state_qwen_lexed_one_t, mix_work) == 208, "layout");
int32_t state_qwen_lexed_one(const state_qwen_lexed_one_t* d, void* queue);

/* Take expert sums while unpacking n-gram features for this chat */
typedef struct state_qwen_lexical_t {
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
  int32_t start; /* 0..=4095 */
  const void* gains; /* read: f32 [rows][4], at a multiple of 4 */
  int32_t keep; /* 1..=8. rows at up to 8, one final boundary for longer reads */
  float scale; /* 0.005126953125 */
  const void* features; /* read: u8 [rows][16][128], at a multiple of 16. E4M3FN times scale, host lookup, bigrams then trigrams */
  const void* key; /* read: half [8192][2048], at a multiple of 16 */
  const void* value; /* read: half [2048][2048], at a multiple of 16. one projection shared across streams */
  const void* nk; /* read: half [4][2048], at a multiple of 16. d = dot(RMS(key*features,nk),RMS(wide,nq))/sqrt(2048) per stream */
  const void* nq; /* read: half [4][2048], at a multiple of 16 */
  const void* nc; /* read: half [4][2048], at a multiple of 16. g = sigmoid(sign(d)*sqrt(max(abs(d),1e-6))) * value projection */
  const void* conv; /* read: half [8192][4], at a multiple of 16. taps -9,-6,-3,0 on RMS(g,nc) */
  const void* past; /* read: half [9][8192], at a multiple of 16. oldest first, normalized values */
  void* history; /* written: half [keep][9][8192], at a multiple of 16 */
  void* wide; /* read and written: f32 [rows][4][2048], at a multiple of 4. add g + SiLU(depthwise conv) */
  void* scratch; /* work space: f32 [rows][(8192 * 3) + 2048], at a multiple of 4 */
} state_qwen_lexical_t;
DOORS_CHECK(sizeof(state_qwen_lexical_t) == 168, "layout");
DOORS_CHECK(offsetof(state_qwen_lexical_t, scratch) == 160, "layout");
int32_t state_qwen_lexical(const state_qwen_lexical_t* d, void* queue);

/* Expand all 24 Engram features of a prompt without padding */
typedef struct state_flash_read_rows_t {
  int32_t rows; /* 7..=4092 */
  const void* features; /* read: u8 [rows][24][264], at a multiple of 8 */
  void* output; /* written: half [rows][6144], at a multiple of 16 */
} state_flash_read_rows_t;
DOORS_CHECK(sizeof(state_flash_read_rows_t) == 24, "layout");
DOORS_CHECK(offsetof(state_flash_read_rows_t, output) == 16, "layout");
int32_t state_flash_read_rows(const state_flash_read_rows_t* d, void* queue);

/* Apply Engram directly from the four independent quarters in exchange memory */
typedef struct state_flash_read_gate_t {
  int32_t rows; /* 1..=4092 */
  const void* vectors; /* read: half [4][rows][6400], at a multiple of 4 */
  const void* weight; /* read: f32 [4][5120], at a multiple of 8 */
  void* wide; /* read and written: f32 [rows][4][5120], at a multiple of 8 */
} state_flash_read_gate_t;
DOORS_CHECK(sizeof(state_flash_read_gate_t) == 32, "layout");
DOORS_CHECK(offsetof(state_flash_read_gate_t, wide) == 24, "layout");
int32_t state_flash_read_gate(const state_flash_read_gate_t* d, void* queue);

/* Fold of 24 products and the squares in twenty pieces */
typedef struct state_flash_read_fold_t {
  int32_t rows; /* 1..=4092 */
  const void* wide; /* read: f32 [rows][4][5120], at a multiple of 8 */
  const void* matrix; /* read: u8 [1976832], at a multiple of 256 */
  void* dots; /* written: f32 [rows][20][24], at a multiple of 8 */
  void* squares; /* written: f32 [rows][20], at a multiple of 4 */
} state_flash_read_fold_t;
DOORS_CHECK(sizeof(state_flash_read_fold_t) == 40, "layout");
DOORS_CHECK(offsetof(state_flash_read_fold_t, squares) == 32, "layout");
int32_t state_flash_read_fold(const state_flash_read_fold_t* d, void* queue);

/* Expand residuals and fold the resulting streams in the same register order */
typedef struct state_flash_read_update_t {
  int32_t rows; /* 1..=4092 */
  const void* mix; /* read: f32 [rows][20], at a multiple of 16 */
  const void* result; /* read: half [rows][5120], at a multiple of 8 */
  void* wide; /* read and written: f32 [rows][4][5120], at a multiple of 16 */
  const void* matrix; /* read: u8 [1976832], at a multiple of 256 */
  void* dots; /* written: f32 [rows][20][24], at a multiple of 8 */
  void* squares; /* written: f32 [rows][20], at a multiple of 4 */
} state_flash_read_update_t;
DOORS_CHECK(sizeof(state_flash_read_update_t) == 56, "layout");
DOORS_CHECK(offsetof(state_flash_read_update_t, squares) == 48, "layout");
int32_t state_flash_read_update(const state_flash_read_update_t* d, void* queue);

/* Read with previous pre while solving the new Sinkhorn matrix */
typedef struct state_flash_read_mix_t {
  int32_t rows; /* 1..=4092 */
  const void* wide; /* read: f32 [rows][4][5120], at a multiple of 16 */
  const void* matrix; /* read: u8 [1976832], at a multiple of 256 */
  const void* dots; /* read: f32 [rows][20][24], at a multiple of 8 */
  const void* squares; /* read: f32 [rows][20], at a multiple of 4 */
  void* pre; /* read and written: f32 [rows][4], at a multiple of 16 */
  void* mix; /* written: f32 [rows][20], at a multiple of 16 */
  void* hidden; /* written: half [rows][5120], at a multiple of 8 */
} state_flash_read_mix_t;
DOORS_CHECK(sizeof(state_flash_read_mix_t) == 64, "layout");
DOORS_CHECK(offsetof(state_flash_read_mix_t, hidden) == 56, "layout");
int32_t state_flash_read_mix(const state_flash_read_mix_t* d, void* queue);

/* Mix an owned quarter and post its normalized rows to all four projection inputs */
typedef struct state_flash_read_post_t {
  int32_t rows; /* 1..=1023 */
  const void* wide; /* read: f32 [rows][4][5120], at a multiple of 16 */
  const void* matrix; /* read: u8 [1976832], at a multiple of 256 */
  const void* dots; /* read: f32 [rows][20][24], at a multiple of 8 */
  const void* squares; /* read: f32 [rows][20], at a multiple of 4 */
  void* pre; /* read and written: f32 [rows][4], at a multiple of 16 */
  void* mix; /* written: f32 [rows][20], at a multiple of 16 */
  void* dst0; /* read and written: half [rows][5120], at a multiple of 16 */
  void* dst1; /* read and written: half [rows][5120], at a multiple of 16 */
  void* dst2; /* read and written: half [rows][5120], at a multiple of 16 */
  void* dst3; /* read and written: half [rows][5120], at a multiple of 16 */
} state_flash_read_post_t;
DOORS_CHECK(sizeof(state_flash_read_post_t) == 88, "layout");
DOORS_CHECK(offsetof(state_flash_read_post_t, dst3) == 80, "layout");
int32_t state_flash_read_post(const state_flash_read_post_t* d, void* queue);

/* Expand a reduced update into four FP32 streams */
typedef struct state_flash_read_write_t {
  int32_t rows; /* 1..=4092 */
  const void* mix; /* read: f32 [rows][20], at a multiple of 16 */
  const void* result; /* read: half [rows][5120], at a multiple of 8 */
  void* wide; /* read and written: f32 [rows][4][5120], at a multiple of 16 */
} state_flash_read_write_t;
DOORS_CHECK(sizeof(state_flash_read_write_t) == 32, "layout");
DOORS_CHECK(offsetof(state_flash_read_write_t, wide) == 24, "layout");
int32_t state_flash_read_write(const state_flash_read_write_t* d, void* queue);

/* Store only the last 256 prompt taps as FP16 at the served scale */
typedef struct state_flash_read_tap_t {
  int32_t rows; /* 1..=4092 */
  const void* wide; /* read: f32 [rows][4][5120], at a multiple of 16 */
  void* tap; /* read and written: half [rows][5120], at a multiple of 8 */
} state_flash_read_tap_t;
DOORS_CHECK(sizeof(state_flash_read_tap_t) == 24, "layout");
DOORS_CHECK(offsetof(state_flash_read_tap_t, tap) == 16, "layout");
int32_t state_flash_read_tap(const state_flash_read_tap_t* d, void* queue);

/* Walk a prompt in groups of eight rows on each local value head */
typedef struct state_qwen_long_delta_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 2..=4 */
  int32_t rows; /* 1024..=4096 */
  int32_t keep; /* 1..=1 */
  const void* projected; /* read: half [rows][12352 / cards], at a multiple of 16 */
  const void* conv; /* read: half [8192][4], at a multiple of 16 */
  const void* decay; /* read: half [32 / cards], at a multiple of 16 */
  const void* bias; /* read: half [32 / cards], at a multiple of 16 */
  const void* norm; /* read: half [128], at a multiple of 16 */
  const void* past; /* read: half [3][8192 / cards], at a multiple of 16 */
  const void* before; /* read: f32 [32 / cards][128][128], at a multiple of 4 */
  void* history; /* written: half [keep][3][8192 / cards], at a multiple of 16 */
  void* matrices; /* written: f32 [keep][32 / cards][128][128], at a multiple of 4 */
  void* output; /* written: half [rows][4096 / cards], at a multiple of 16 */
  void* scratch; /* work space: f32 [rows][8192 / cards], at a multiple of 16 */
} state_qwen_long_delta_t;
DOORS_CHECK(sizeof(state_qwen_long_delta_t) == 104, "layout");
DOORS_CHECK(offsetof(state_qwen_long_delta_t, scratch) == 96, "layout");
int32_t state_qwen_long_delta(const state_qwen_long_delta_t* d, void* queue);

/* Project the owned rows, their nine neighbours and the next history */
typedef struct state_qwen_long_lexical_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 2..=4 */
  int32_t most; /* 1..=32768 */
  int32_t columns; /* 1024..=1024 */
  void* state; /* read and written: u8 [256], at a multiple of 16 */
  void* mail0; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16 */
  void* mail1; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16 */
  void* mail2; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing */
  void* mail3; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing */
  int32_t rows; /* 1024..=4096 */
  int32_t start; /* 0..=0 */
  const void* gains; /* read: f32 [rows][4], at a multiple of 4 */
  int32_t keep; /* 1..=1 */
  float scale; /* 0.005126953125 */
  const void* features; /* read: u8 [rows][16][128], at a multiple of 16. E4M3FN times scale, host lookup, bigrams then trigrams */
  const void* key; /* read: half [8192][2048], at a multiple of 16 */
  const void* value; /* read: half [2048][2048], at a multiple of 16. one projection shared across streams */
  const void* nk; /* read: half [4][2048], at a multiple of 16. d = dot(RMS(key*features,nk),RMS(wide,nq))/sqrt(2048) per stream */
  const void* nq; /* read: half [4][2048], at a multiple of 16 */
  const void* nc; /* read: half [4][2048], at a multiple of 16. g = sigmoid(sign(d)*sqrt(max(abs(d),1e-6))) * value projection */
  const void* conv; /* read: half [8192][4], at a multiple of 16. taps -9,-6,-3,0 on RMS(g,nc) */
  const void* past; /* read: half [9][8192], at a multiple of 16. oldest first, normalized values */
  void* history; /* written: half [keep][9][8192], at a multiple of 16 */
  void* wide; /* read and written: f32 [rows][4][2048], at a multiple of 4. add g + SiLU(depthwise conv) */
  void* scratch; /* work space: f32 [rows][(8192 * 3) + 2048], at a multiple of 4 */
} state_qwen_long_lexical_t;
DOORS_CHECK(sizeof(state_qwen_long_lexical_t) == 168, "layout");
DOORS_CHECK(offsetof(state_qwen_long_lexical_t, scratch) == 160, "layout");
int32_t state_qwen_long_lexical(const state_qwen_long_lexical_t* d, void* queue);

/* Mix four residual streams with FP16 M8 weights */
typedef struct state_m8_t {
  int32_t rows; /* 1..=4096 */
  int32_t inject; /* 0..=1 */
  const void* wide; /* read: f32 [rows][8192], at a multiple of 4 */
  const void* norm; /* read: half [8192], at a multiple of 16 */
  const void* down; /* read: half [32 + inject][512][8][16], at a multiple of 16 */
  const void* up; /* read: half [128][4][16][16][16], at a multiple of 16 */
  void* hidden; /* written: half [rows][2048], at a multiple of 16 */
  void* gains; /* written: f32 [rows][4], at a multiple of 4 */
  void* scratch; /* work space: f32 [rows][8448], at a multiple of 4 */
} state_m8_t;
DOORS_CHECK(sizeof(state_m8_t) == 64, "layout");
DOORS_CHECK(offsetof(state_m8_t, scratch) == 56, "layout");
int32_t state_m8(const state_m8_t* d, void* queue);

/* Inject the last result and mix four residual streams with M8 weights */
typedef struct state_add_m8_t {
  int32_t rows; /* 1..=4096 */
  int32_t inject; /* 0..=1 */
  const void* result; /* read: half [rows][2048], at a multiple of 16 */
  void* wide; /* read and written: f32 [rows][8192], at a multiple of 4 */
  const void* norm; /* read: half [8192], at a multiple of 16 */
  const void* down; /* read: half [32 + inject][512][8][16], at a multiple of 16 */
  const void* up; /* read: half [128][4][16][16][16], at a multiple of 16 */
  void* hidden; /* written: half [rows][2048], at a multiple of 16 */
  void* gains; /* read and written: f32 [rows][4], at a multiple of 4 */
  void* scratch; /* work space: f32 [rows][8448], at a multiple of 4 */
} state_add_m8_t;
DOORS_CHECK(sizeof(state_add_m8_t) == 72, "layout");
DOORS_CHECK(offsetof(state_add_m8_t, scratch) == 64, "layout");
int32_t state_add_m8(const state_add_m8_t* d, void* queue);

/* Take rank-ordered FP32 sums while loading the four-stream mixer */
typedef struct state_qwen_m8_t {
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
  int32_t inject; /* 0..=1 */
  void* wide; /* read and written: f32 [rows][8192], at a multiple of 4 */
  const void* norm; /* read: half [8192], at a multiple of 16 */
  const void* down; /* read: half [32 + inject][512][8][16], at a multiple of 16 */
  const void* up; /* read: half [128][4][16][16][16], at a multiple of 16 */
  void* hidden; /* written: half [rows][2048], at a multiple of 16 */
  void* gains; /* read and written: f32 [rows][4], at a multiple of 4 */
  void* scratch; /* work space: f32 [rows][8448], at a multiple of 4 */
} state_qwen_m8_t;
DOORS_CHECK(sizeof(state_qwen_m8_t) == 120, "layout");
DOORS_CHECK(offsetof(state_qwen_m8_t, scratch) == 112, "layout");
int32_t state_qwen_m8(const state_qwen_m8_t* d, void* queue);

/* Advance the state of a medium Qwen prompt turn in groups of four rows */
typedef struct state_qwen_turn_delta_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 2..=4 */
  int32_t rows; /* 512..=1023 */
  int32_t keep; /* 1..=1 */
  const void* projected; /* read: half [rows][12352 / cards], at a multiple of 16 */
  const void* conv; /* read: half [8192][4], at a multiple of 16 */
  const void* decay; /* read: half [32 / cards], at a multiple of 16 */
  const void* bias; /* read: half [32 / cards], at a multiple of 16 */
  const void* norm; /* read: half [128], at a multiple of 16 */
  const void* past; /* read: half [3][8192 / cards], at a multiple of 16 */
  const void* before; /* read: f32 [32 / cards][128][128], at a multiple of 4 */
  void* history; /* written: half [keep][3][8192 / cards], at a multiple of 16 */
  void* matrices; /* written: f32 [keep][32 / cards][128][128], at a multiple of 4 */
  void* output; /* written: half [rows][4096 / cards], at a multiple of 16 */
  void* scratch; /* work space: f32 [rows][8192 / cards], at a multiple of 16 */
} state_qwen_turn_delta_t;
DOORS_CHECK(sizeof(state_qwen_turn_delta_t) == 104, "layout");
DOORS_CHECK(offsetof(state_qwen_turn_delta_t, scratch) == 96, "layout");
int32_t state_qwen_turn_delta(const state_qwen_turn_delta_t* d, void* queue);

/* Project the owned part of a prompt turn and the nine lexical neighbours */
typedef struct state_qwen_turn_lexical_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 2..=4 */
  int32_t most; /* 1..=32768 */
  int32_t columns; /* 1024..=1024 */
  void* state; /* read and written: u8 [256], at a multiple of 16 */
  void* mail0; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16 */
  void* mail1; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16 */
  void* mail2; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing */
  void* mail3; /* read and written: u8 [(768 * most) + (((4 * cards) * most) * columns)], at a multiple of 16; may be missing */
  int32_t rows; /* 512..=1023 */
  int32_t start; /* 0..=0 */
  const void* gains; /* read: f32 [rows][4], at a multiple of 4 */
  int32_t keep; /* 1..=1 */
  float scale; /* 0.005126953125 */
  const void* features; /* read: u8 [rows][16][128], at a multiple of 16. E4M3FN times scale, host lookup, bigrams then trigrams */
  const void* key; /* read: half [8192][2048], at a multiple of 16 */
  const void* value; /* read: half [2048][2048], at a multiple of 16. one projection shared across streams */
  const void* nk; /* read: half [4][2048], at a multiple of 16. d = dot(RMS(key*features,nk),RMS(wide,nq))/sqrt(2048) per stream */
  const void* nq; /* read: half [4][2048], at a multiple of 16 */
  const void* nc; /* read: half [4][2048], at a multiple of 16. g = sigmoid(sign(d)*sqrt(max(abs(d),1e-6))) * value projection */
  const void* conv; /* read: half [8192][4], at a multiple of 16. taps -9,-6,-3,0 on RMS(g,nc) */
  const void* past; /* read: half [9][8192], at a multiple of 16. oldest first, normalized values */
  void* history; /* written: half [keep][9][8192], at a multiple of 16 */
  void* wide; /* read and written: f32 [rows][4][2048], at a multiple of 4. add g + SiLU(depthwise conv) */
  void* scratch; /* work space: f32 [rows][(8192 * 3) + 2048], at a multiple of 4 */
} state_qwen_turn_lexical_t;
DOORS_CHECK(sizeof(state_qwen_turn_lexical_t) == 168, "layout");
DOORS_CHECK(offsetof(state_qwen_turn_lexical_t, scratch) == 160, "layout");
int32_t state_qwen_turn_lexical(const state_qwen_turn_lexical_t* d, void* queue);

/* Advance the state of a prompt on four cards, 32 rows at a time, on the tensor cores */
typedef struct state_qwen_block_delta_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 4..=4 */
  int32_t rows; /* 256..=4096 */
  int32_t keep; /* 1..=1 */
  const void* projected; /* read: half [rows][12352 / cards], at a multiple of 16 */
  const void* conv; /* read: half [8192][4], at a multiple of 16 */
  const void* decay; /* read: half [32 / cards], at a multiple of 16 */
  const void* bias; /* read: half [32 / cards], at a multiple of 16 */
  const void* norm; /* read: half [128], at a multiple of 16 */
  const void* past; /* read: half [3][8192 / cards], at a multiple of 16 */
  const void* before; /* read: f32 [32 / cards][128][128], at a multiple of 4 */
  void* history; /* written: half [keep][3][8192 / cards], at a multiple of 16 */
  void* matrices; /* written: f32 [keep][32 / cards][128][128], at a multiple of 4 */
  void* output; /* written: half [rows][4096 / cards], at a multiple of 16 */
  void* scratch; /* work space: f32 [rows][8192 / cards], at a multiple of 16 */
} state_qwen_block_delta_t;
DOORS_CHECK(sizeof(state_qwen_block_delta_t) == 104, "layout");
DOORS_CHECK(offsetof(state_qwen_block_delta_t, scratch) == 96, "layout");
int32_t state_qwen_block_delta(const state_qwen_block_delta_t* d, void* queue);

/* Advance the state of a prompt on one card, 32 rows at a time, on the tensor cores */
typedef struct state_qwen_block_delta_one_t {
  int32_t rows; /* 9..=4096 */
  int32_t keep; /* 1..=1 */
  const void* projected; /* read: half [rows][12352], at a multiple of 16 */
  const void* conv; /* read: half [8192][4], at a multiple of 16 */
  const void* decay; /* read: half [32], at a multiple of 16 */
  const void* bias; /* read: half [32], at a multiple of 16 */
  const void* norm; /* read: half [128], at a multiple of 16 */
  const void* past; /* read: half [3][8192], at a multiple of 16 */
  const void* before; /* read: f32 [32][128][128], at a multiple of 4 */
  void* history; /* written: half [keep][3][8192], at a multiple of 16 */
  void* matrices; /* written: f32 [keep][32][128][128], at a multiple of 4 */
  void* output; /* written: half [rows][4096], at a multiple of 16 */
  void* scratch; /* work space: f32 [up(rows, 32) / 32][231936], at a multiple of 16 */
} state_qwen_block_delta_one_t;
DOORS_CHECK(sizeof(state_qwen_block_delta_one_t) == 96, "layout");
DOORS_CHECK(offsetof(state_qwen_block_delta_one_t, scratch) == 88, "layout");
int32_t state_qwen_block_delta_one(const state_qwen_block_delta_one_t* d, void* queue);

/* The same, but what the heads make of a row goes to the card that keeps the row's streams, beside what the three others put there */
typedef struct state_qwen_block_inner_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 4..=4 */
  int32_t rows; /* 256..=4096 */
  int32_t stripe; /* 64..=1024 */
  int32_t keep; /* 1..=1 */
  const void* projected; /* read: half [rows][12352 / cards], at a multiple of 16 */
  const void* conv; /* read: half [8192][4], at a multiple of 16 */
  const void* decay; /* read: half [32 / cards], at a multiple of 16 */
  const void* bias; /* read: half [32 / cards], at a multiple of 16 */
  const void* norm; /* read: half [128], at a multiple of 16 */
  const void* past; /* read: half [3][8192 / cards], at a multiple of 16 */
  const void* before; /* read: f32 [32 / cards][128][128], at a multiple of 4 */
  void* history; /* written: half [keep][3][8192 / cards], at a multiple of 16 */
  void* matrices; /* written: f32 [keep][32 / cards][128][128], at a multiple of 4 */
  void* inner0; /* read and written: half [stripe][4096], at a multiple of 16 */
  void* inner1; /* read and written: half [stripe][4096], at a multiple of 16 */
  void* inner2; /* read and written: half [stripe][4096], at a multiple of 16 */
  void* inner3; /* read and written: half [stripe][4096], at a multiple of 16 */
  void* scratch; /* work space: f32 [rows][8192 / cards], at a multiple of 16 */
} state_qwen_block_inner_t;
DOORS_CHECK(sizeof(state_qwen_block_inner_t) == 136, "layout");
DOORS_CHECK(offsetof(state_qwen_block_inner_t, scratch) == 128, "layout");
int32_t state_qwen_block_inner(const state_qwen_block_inner_t* d, void* queue);

/* Put a local mixer's rows in the full hidden matrix of all four cards */
typedef struct state_qwen_gather_t {
  int32_t rank; /* 0..=3 */
  int32_t rows; /* 17..=4096 */
  int32_t stripe; /* 5..=1024 */
  int32_t owned; /* 2..=1024 */
  void* state; /* read and written: u8 [256], at a multiple of 16 */
  void* mail0; /* read and written: u8 [768], at a multiple of 16 */
  void* mail1; /* read and written: u8 [768], at a multiple of 16 */
  void* mail2; /* read and written: u8 [768], at a multiple of 16 */
  void* mail3; /* read and written: u8 [768], at a multiple of 16 */
  const void* local; /* read: half [owned][2048], at a multiple of 16 */
  void* hidden; /* written: half [rows][2048], at a multiple of 16 */
  void* peer0; /* written: half [owned][2048], at a multiple of 16 */
  void* peer1; /* written: half [owned][2048], at a multiple of 16 */
  void* peer2; /* written: half [owned][2048], at a multiple of 16 */
} state_qwen_gather_t;
DOORS_CHECK(sizeof(state_qwen_gather_t) == 96, "layout");
DOORS_CHECK(offsetof(state_qwen_gather_t, peer2) == 88, "layout");
int32_t state_qwen_gather(const state_qwen_gather_t* d, void* queue);

/* Add the first experts and project the local rows, leaving normalized halves in place of the shares */
typedef struct state_qwen_ngram_t {
  int32_t rank; /* 0..=3 */
  int32_t rows; /* 17..=4096 */
  int32_t stripe; /* 5..=1024 */
  int32_t owned; /* 2..=1024 */
  void* state; /* read and written: u8 [256], at a multiple of 16 */
  void* mail0; /* read and written: u8 [768], at a multiple of 16 */
  void* mail1; /* read and written: u8 [768], at a multiple of 16 */
  void* mail2; /* read and written: u8 [768], at a multiple of 16 */
  void* mail3; /* read and written: u8 [768], at a multiple of 16 */
  void* share; /* read and written: half [4][stripe][2048], at a multiple of 16 */
  const void* gains; /* read: f32 [owned][4], at a multiple of 16 */
  float scale;
  const void* features; /* read: u8 [owned][2048], at a multiple of 16 */
  const void* key; /* read: half [8192][2048], at a multiple of 16 */
  const void* value; /* read: half [2048][2048], at a multiple of 16 */
  const void* nk; /* read: half [4][2048], at a multiple of 16 */
  const void* nq; /* read: half [4][2048], at a multiple of 16 */
  const void* nc; /* read: half [4][2048], at a multiple of 16 */
  void* wide; /* read and written: f32 [owned][4][2048], at a multiple of 16 */
  void* gated; /* written: f32 [owned][4][2048], at a multiple of 16 */
  void* scratch; /* work space: f32 [owned][12288], at a multiple of 16 */
} state_qwen_ngram_t;
DOORS_CHECK(sizeof(state_qwen_ngram_t) == 152, "layout");
DOORS_CHECK(offsetof(state_qwen_ngram_t, scratch) == 144, "layout");
int32_t state_qwen_ngram(const state_qwen_ngram_t* d, void* queue);

/* Convolve this chat's local rows and keep its last nine normalized rows on each card */
typedef struct state_qwen_convolve_t {
  int32_t rank; /* 0..=3 */
  int32_t rows; /* 17..=4096 */
  int32_t stripe; /* 5..=1024 */
  int32_t owned; /* 2..=1024 */
  const void* state; /* read: u8 [256], at a multiple of 16 */
  int32_t start; /* 0..=4095 */
  int32_t count; /* 1..=4096 */
  int32_t keep; /* 1..=8 */
  const void* share0; /* read: half [stripe][8192], at a multiple of 16 */
  const void* share1; /* read: half [stripe][8192], at a multiple of 16 */
  const void* share2; /* read: half [stripe][8192], at a multiple of 16 */
  const void* share3; /* read: half [stripe][8192], at a multiple of 16 */
  const void* conv; /* read: half [8192][4], at a multiple of 16 */
  const void* past; /* read: half [9][8192], at a multiple of 16 */
  void* history; /* written: half [keep][9][8192], at a multiple of 16 */
  const void* gated; /* read: f32 [owned][8192], at a multiple of 16 */
  void* wide; /* read and written: f32 [owned][8192], at a multiple of 16 */
} state_qwen_convolve_t;
DOORS_CHECK(sizeof(state_qwen_convolve_t) == 112, "layout");
DOORS_CHECK(offsetof(state_qwen_convolve_t, wide) == 104, "layout");
int32_t state_qwen_convolve(const state_qwen_convolve_t* d, void* queue);

#undef DOORS_CHECK
#ifdef __cplusplus
}
#endif
