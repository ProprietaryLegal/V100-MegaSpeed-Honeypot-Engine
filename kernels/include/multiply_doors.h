/* made by doors-make from kernels/multiply/doors.def. Do not change it here. */
#pragma once
#include <stddef.h>
#include <stdint.h>

/* The library gives this number back from multiply_doors(): the engine refuses one that was built for other doors. */
#define MULTIPLY_DOORS 0x8b660753ba3859a1ull

#ifdef __cplusplus
extern "C" {
#define DOORS_CHECK static_assert
#else
#define DOORS_CHECK _Static_assert
#endif

uint64_t multiply_doors(void);
/* What must be ready once a card, before anything waits. 0 is good. */
int32_t multiply_open(void* queue);
/* Why the last call of this thread was not good. */
const char* multiply_why(void);

/* One matrix, the rows of a round */
typedef struct multiply_plain_t {
  int32_t rows; /* 1..=512 */
  int32_t width; /* 128..=32768. values in a row that is read, a multiple of 128 */
  int32_t columns; /* 32..=524288. values in a row that is written, a multiple of 32 */
  int32_t parts; /* 1..=64. at most width / 64 */
  float scale; /* the matrix's global scale */
  const void* codes; /* read: u4 [columns][width], at a multiple of 16 */
  const void* scales; /* read: u8 [columns][width / 16], at a multiple of 16 */
  const void* bases; /* read: u8 [columns], at a multiple of 16; may be missing */
  const void* input; /* read: half [rows][width], at a multiple of 16 */
  void* sums; /* work space: f32 [up(columns, 64)][parts][up(rows, 8)], at a multiple of 4; may be missing */
  void* met; /* read and written: u32 [up(rows, 8) / 8][up(columns, 64) / 64], at a multiple of 4; may be missing */
  void* output; /* written: half [rows][columns], at a multiple of 16 */
} multiply_plain_t;
DOORS_CHECK(sizeof(multiply_plain_t) == 80, "layout");
DOORS_CHECK(offsetof(multiply_plain_t, output) == 72, "layout");
int32_t multiply_plain(const multiply_plain_t* d, void* queue);

/* Q, gate, K and V in one multiply, each to a place of its own, the rows of a round */
typedef struct multiply_split_t {
  int32_t rows; /* 1..=512 */
  int32_t width; /* 128..=32768. values in a row that is read, a multiple of 128 */
  int32_t columns; /* 32..=65536. of Q, and as many of the gate; a multiple of 32 */
  int32_t kv_columns; /* 32..=65536. of K, and as many of V; a multiple of 32 */
  int32_t parts; /* 1..=64. at most width / 64 */
  float scale[4]; /* global scales of Q, gate, K, V */
  const void* codes; /* read: u4 [(2 * columns) + (2 * kv_columns)][width], at a multiple of 16. the panels of Q, of the gate, of K, of V */
  const void* scales; /* read: u8 [(2 * columns) + (2 * kv_columns)][width / 16], at a multiple of 16 */
  const void* bases; /* read: u8 [(2 * columns) + (2 * kv_columns)], at a multiple of 16; may be missing */
  const void* input; /* read: half [rows][width], at a multiple of 16 */
  void* sums; /* work space: f32 [(2 * columns) + (2 * kv_columns)][parts][up(rows, 8)], at a multiple of 4; may be missing */
  void* met; /* read and written: u32 [up(rows, 8) / 8][((2 * columns) + (2 * kv_columns)) / 64], at a multiple of 4; may be missing */
  void* q; /* written: half [rows][columns], at a multiple of 16 */
  void* gate; /* written: half [rows][columns], at a multiple of 16 */
  void* k; /* written: half [rows][kv_columns], at a multiple of 16 */
  void* v; /* written: half [rows][kv_columns], at a multiple of 16 */
} multiply_split_t;
DOORS_CHECK(sizeof(multiply_split_t) == 120, "layout");
DOORS_CHECK(offsetof(multiply_split_t, v) == 112, "layout");
int32_t multiply_split(const multiply_split_t* d, void* queue);

/* Gate and up in one multiply: silu(gate) * up, the rows of a round */
typedef struct multiply_silu_t {
  int32_t rows; /* 1..=512 */
  int32_t width; /* 128..=32768. values in a row that is read, a multiple of 128 */
  int32_t columns; /* 32..=262144. of the gate, of up and of what is written; a multiple of 32 */
  int32_t parts; /* 1..=64. at most width / 64 */
  float scale[2]; /* global scales of gate and up */
  const void* codes; /* read: u4 [2 * columns][width], at a multiple of 16. the panels of the gate, then those of up */
  const void* scales; /* read: u8 [2 * columns][width / 16], at a multiple of 16 */
  const void* bases; /* read: u8 [2 * columns], at a multiple of 16; may be missing */
  const void* input; /* read: half [rows][width], at a multiple of 16 */
  void* sums; /* work space: f32 [2 * columns][parts][up(rows, 8)], at a multiple of 4; may be missing */
  void* met; /* read and written: u32 [up(rows, 8) / 8][columns / 32], at a multiple of 4; may be missing */
  void* output; /* written: half [rows][columns], at a multiple of 16 */
} multiply_silu_t;
DOORS_CHECK(sizeof(multiply_silu_t) == 80, "layout");
DOORS_CHECK(offsetof(multiply_silu_t, output) == 72, "layout");
int32_t multiply_silu(const multiply_silu_t* d, void* queue);

/* One matrix, the rows of a prompt */
typedef struct multiply_tall_plain_t {
  int32_t rows; /* 1..=16384 */
  int32_t width; /* 128..=40960. values in a row that is read, a multiple of 128 */
  int32_t columns; /* 32..=524288. values in a row that is written, a multiple of 32 */
  float scale; /* the matrix's global scale */
  const void* codes; /* read: u4 [columns][width], at a multiple of 16 */
  const void* scales; /* read: u8 [columns][width / 16], at a multiple of 16 */
  const void* input; /* read: half [rows][width], at a multiple of 16 */
  void* output; /* written: half [rows][columns], at a multiple of 16 */
} multiply_tall_plain_t;
DOORS_CHECK(sizeof(multiply_tall_plain_t) == 48, "layout");
DOORS_CHECK(offsetof(multiply_tall_plain_t, output) == 40, "layout");
int32_t multiply_tall_plain(const multiply_tall_plain_t* d, void* queue);

/* Q, gate, K and V in one multiply, each to a place of its own, the rows of a prompt */
typedef struct multiply_tall_split_t {
  int32_t rows; /* 1..=16384 */
  int32_t width; /* 128..=32768. values in a row that is read, a multiple of 128 */
  int32_t columns; /* 32..=65536. of Q, and as many of the gate; a multiple of 32 */
  int32_t kv_columns; /* 32..=65536. of K, and as many of V; a multiple of 32 */
  float scale[4]; /* global scales of Q, gate, K, V */
  const void* codes; /* read: u4 [(2 * columns) + (2 * kv_columns)][width], at a multiple of 16. the panels of Q, of the gate, of K, of V */
  const void* scales; /* read: u8 [(2 * columns) + (2 * kv_columns)][width / 16], at a multiple of 16 */
  const void* input; /* read: half [rows][width], at a multiple of 16 */
  void* q; /* written: half [rows][columns], at a multiple of 16 */
  void* gate; /* written: half [rows][columns], at a multiple of 16 */
  void* k; /* written: half [rows][kv_columns], at a multiple of 16 */
  void* v; /* written: half [rows][kv_columns], at a multiple of 16 */
} multiply_tall_split_t;
DOORS_CHECK(sizeof(multiply_tall_split_t) == 88, "layout");
DOORS_CHECK(offsetof(multiply_tall_split_t, v) == 80, "layout");
int32_t multiply_tall_split(const multiply_tall_split_t* d, void* queue);

/* Gate and up in one multiply: silu(gate) * up, the rows of a prompt */
typedef struct multiply_tall_silu_t {
  int32_t rows; /* 1..=16384 */
  int32_t width; /* 128..=32768. values in a row that is read, a multiple of 128 */
  int32_t columns; /* 32..=262144. of the gate, of up and of what is written; a multiple of 32 */
  float scale[2]; /* global scales of gate and up */
  const void* codes; /* read: u4 [2 * columns][width], at a multiple of 16. the panels of the gate, then those of up */
  const void* scales; /* read: u8 [2 * columns][width / 16], at a multiple of 16 */
  const void* input; /* read: half [rows][width], at a multiple of 16 */
  void* output; /* written: half [rows][columns], at a multiple of 16 */
} multiply_tall_silu_t;
DOORS_CHECK(sizeof(multiply_tall_silu_t) == 56, "layout");
DOORS_CHECK(offsetof(multiply_tall_silu_t, output) == 48, "layout");
int32_t multiply_tall_silu(const multiply_tall_silu_t* d, void* queue);

/* A prompt matrix expanded once, with one final half rounding */
typedef struct multiply_lt_plain_t {
  int32_t rows; /* 1..=4096 */
  int32_t width; /* 128..=19968 */
  int32_t columns; /* 32..=6656 */
  float scale;
  const void* codes; /* read: u4 [columns][width], at a multiple of 16 */
  const void* scales; /* read: u8 [columns][width / 16], at a multiple of 16 */
  const void* input; /* read: half [rows][width], at a multiple of 16 */
  void* expanded; /* work space: half [columns][width], at a multiple of 256 */
  void* output; /* written: half [rows][columns], at a multiple of 16 */
} multiply_lt_plain_t;
DOORS_CHECK(sizeof(multiply_lt_plain_t) == 56, "layout");
DOORS_CHECK(offsetof(multiply_lt_plain_t, output) == 48, "layout");
int32_t multiply_lt_plain(const multiply_lt_plain_t* d, void* queue);

/* A prompt attention product, scaled from FP32 into four outputs */
typedef struct multiply_lt_split_t {
  int32_t rows; /* 1..=4096 */
  int32_t width; /* 128..=6656 */
  int32_t columns; /* 32..=4096 */
  int32_t kv_columns; /* 32..=256 */
  float scale[4];
  const void* codes; /* read: u4 [(2 * columns) + (2 * kv_columns)][width], at a multiple of 16 */
  const void* scales; /* read: u8 [(2 * columns) + (2 * kv_columns)][width / 16], at a multiple of 16 */
  const void* input; /* read: half [rows][width], at a multiple of 16 */
  void* expanded; /* work space: half [(2 * columns) + (2 * kv_columns)][width], at a multiple of 256 */
  void* sums; /* work space: f32 [rows][(2 * columns) + (2 * kv_columns)], at a multiple of 256 */
  void* q; /* written: half [rows][columns], at a multiple of 16 */
  void* gate; /* written: half [rows][columns], at a multiple of 16 */
  void* k; /* written: half [rows][kv_columns], at a multiple of 16 */
  void* v; /* written: half [rows][kv_columns], at a multiple of 16 */
} multiply_lt_split_t;
DOORS_CHECK(sizeof(multiply_lt_split_t) == 104, "layout");
DOORS_CHECK(offsetof(multiply_lt_split_t, v) == 96, "layout");
int32_t multiply_lt_split(const multiply_lt_split_t* d, void* queue);

/* Gate and up in three paired slabs, kept in FP32 through SiLU */
typedef struct multiply_lt_silu_t {
  int32_t rows; /* 1..=4096 */
  int32_t width; /* 128..=6656 */
  int32_t columns; /* 96..=19968. a multiple of 96 */
  float scale[2];
  const void* codes; /* read: u4 [2 * columns][width], at a multiple of 16 */
  const void* scales; /* read: u8 [2 * columns][width / 16], at a multiple of 16 */
  const void* input; /* read: half [rows][width], at a multiple of 16 */
  void* expanded; /* work space: half [(2 * columns) / 3][width], at a multiple of 256 */
  void* sums; /* work space: f32 [rows][(2 * columns) / 3], at a multiple of 256 */
  void* output; /* written: half [rows][columns], at a multiple of 16 */
} multiply_lt_silu_t;
DOORS_CHECK(sizeof(multiply_lt_silu_t) == 72, "layout");
DOORS_CHECK(offsetof(multiply_lt_silu_t, output) == 64, "layout");
int32_t multiply_lt_silu(const multiply_lt_silu_t* d, void* queue);

/* Five Muse target taps through the drafter's fc matrix */
typedef struct multiply_tall_taps_t {
  int32_t rows; /* 1..=8192 */
  float scale;
  const void* codes; /* read: u4 [6656][33280], at a multiple of 16 */
  const void* scales; /* read: u8 [6656][2080], at a multiple of 16 */
  const void* taps; /* read: half [rows][5][6656], at a multiple of 16 */
  void* output; /* written: half [rows][6656], at a multiple of 16 */
} multiply_tall_taps_t;
DOORS_CHECK(sizeof(multiply_tall_taps_t) == 40, "layout");
DOORS_CHECK(offsetof(multiply_tall_taps_t, output) == 32, "layout");
int32_t multiply_tall_taps(const multiply_tall_taps_t* d, void* queue);

/* Nano FP16 projections with a shared 32-column panel */
typedef struct multiply_nano_panel_t {
  int32_t rows; /* 9..=64 */
  int32_t width; /* 3072..=3072 */
  int32_t columns; /* 8..=248320. a multiple of eight */
  const void* input; /* read: half [rows][width], at a multiple of 16 */
  const void* matrix; /* read: half [columns][width], at a multiple of 16 */
  void* output; /* written: half [rows][columns], at a multiple of 16 */
} multiply_nano_panel_t;
DOORS_CHECK(sizeof(multiply_nano_panel_t) == 40, "layout");
DOORS_CHECK(offsetof(multiply_nano_panel_t, output) == 32, "layout");
int32_t multiply_nano_panel(const multiply_nano_panel_t* d, void* queue);

/* FP16 matrix projections including concatenated output rows */
typedef struct multiply_half_rows_t {
  int32_t rows; /* 1..=4096 */
  int32_t width; /* 1..=12352 */
  int32_t columns; /* 1..=248320 */
  const void* input; /* read: half [rows][width], at a multiple of 16 */
  const void* matrix; /* read: half [columns][width], at a multiple of 16 */
  void* output; /* written: half [rows][columns], at a multiple of 16 */
} multiply_half_rows_t;
DOORS_CHECK(sizeof(multiply_half_rows_t) == 40, "layout");
DOORS_CHECK(offsetof(multiply_half_rows_t, output) == 32, "layout");
int32_t multiply_half_rows(const multiply_half_rows_t* d, void* queue);

/* QPN8 projections, 128 inputs per scale, with optional FP16 B and A */
typedef struct multiply_qpn8_t {
  int32_t rows; /* 1..=4096 */
  int32_t width; /* 2048..=10240 */
  int32_t columns; /* 32..=12288 */
  int32_t gates; /* 0..=64 */
  int32_t indexed; /* 0..=1 */
  const void* input; /* read: half [rows][width], at a multiple of 16 */
  const void* matrix; /* read: u8 [(columns * width) + ((columns * width) / 64)], at a multiple of 16 */
  const void* ba; /* read: half [64][2048], at a multiple of 16; may be missing */
  void* output; /* written: half [rows][columns + gates], at a multiple of 16 */
} multiply_qpn8_t;
DOORS_CHECK(sizeof(multiply_qpn8_t) == 56, "layout");
DOORS_CHECK(offsetof(multiply_qpn8_t, output) == 48, "layout");
int32_t multiply_qpn8(const multiply_qpn8_t* d, void* queue);

/* Open the local Q, gate, relative, sink, K and V strips as FP16 prompt tiles */
typedef struct multiply_ink_open_local_t {
  const void* head; /* read: i32 [16], at a multiple of 16; may be missing */
  const void* matrix; /* read: u8 [18216768], at a multiple of 16 */
  void* opened; /* written: u8 [35109760], at a multiple of 16 */
} multiply_ink_open_local_t;
DOORS_CHECK(sizeof(multiply_ink_open_local_t) == 24, "layout");
DOORS_CHECK(offsetof(multiply_ink_open_local_t, opened) == 16, "layout");
int32_t multiply_ink_open_local(const multiply_ink_open_local_t* d, void* queue);

/* Open the global wide strips with dynamic K and V taps */
typedef struct multiply_ink_open_global_t {
  const void* head; /* read: i32 [16], at a multiple of 16; may be missing */
  const void* matrix; /* read: u8 [18447296], at a multiple of 16 */
  void* opened; /* written: u8 [35699840], at a multiple of 16 */
} multiply_ink_open_global_t;
DOORS_CHECK(sizeof(multiply_ink_open_global_t) == 24, "layout");
DOORS_CHECK(offsetof(multiply_ink_open_global_t, opened) == 16, "layout");
int32_t multiply_ink_open_global(const multiply_ink_open_global_t* d, void* queue);

/* Open the 9-bit output projection as FP16 prompt tiles */
typedef struct multiply_ink_open_out_t {
  const void* head; /* read: i32 [16], at a multiple of 16; may be missing */
  const void* matrix; /* read: u8 [8202240], at a multiple of 16 */
  void* opened; /* written: u8 [14174208], at a multiple of 16 */
} multiply_ink_open_out_t;
DOORS_CHECK(sizeof(multiply_ink_open_out_t) == 24, "layout");
DOORS_CHECK(offsetof(multiply_ink_open_out_t, opened) == 16, "layout");
int32_t multiply_ink_open_out(const multiply_ink_open_out_t* d, void* queue);

/* Inkling global projection at the start of the middle stage, eight slots */
typedef struct multiply_ink_wide_t {
  const void* head; /* read: i32 [16], at a multiple of 16 */
  const void* matrix; /* read: u8 [18447296], at a multiple of 16 */
  const void* xq; /* read: half [8][4608], at a multiple of 16 */
  const void* xk; /* read: half [8][4608], at a multiple of 16 */
  const void* xv; /* read: half [8][4608], at a multiple of 16 */
  void* wide; /* written: half [8][3872], at a multiple of 16 */
} multiply_ink_wide_t;
DOORS_CHECK(sizeof(multiply_ink_wide_t) == 48, "layout");
DOORS_CHECK(offsetof(multiply_ink_wide_t, wide) == 40, "layout");
int32_t multiply_ink_wide(const multiply_ink_wide_t* d, void* queue);

/* An fp12 projection with a single half rounding */
typedef struct multiply_twelve_plain_t {
  int32_t rows; /* 1..=8192 */
  int32_t width; /* 128..=19968 */
  int32_t columns; /* 8..=6656 */
  int32_t parts; /* 4..=16 */
  float scale;
  int32_t eight; /* 0..=1 */
  const void* codes; /* read: u8 [columns][(width * (96 - (31 * eight))) / 64], at a multiple of 16 */
  const void* input; /* read: half [rows][width], at a multiple of 16 */
  void* expanded; /* work space: half [columns][width], at a multiple of 256 */
  void* output; /* written: half [rows][columns], at a multiple of 16 */
} multiply_twelve_plain_t;
DOORS_CHECK(sizeof(multiply_twelve_plain_t) == 56, "layout");
DOORS_CHECK(offsetof(multiply_twelve_plain_t, output) == 48, "layout");
int32_t multiply_twelve_plain(const multiply_twelve_plain_t* d, void* queue);

/* Four contiguous fp12 projections into separate Q, gate, K, V rows */
typedef struct multiply_twelve_split_t {
  int32_t rows; /* 1..=8192 */
  int32_t width; /* 128..=6656 */
  int32_t columns; /* 8..=4096 */
  int32_t kv_columns; /* 8..=256 */
  int32_t parts; /* 4..=16 */
  float scale[4];
  const void* codes; /* read: u8 [(2 * columns) + (2 * kv_columns)][(width * 3) / 2], at a multiple of 16 */
  const void* input; /* read: half [rows][width], at a multiple of 16 */
  void* expanded; /* work space: half [(2 * columns) + (2 * kv_columns)][width], at a multiple of 256 */
  void* sums; /* work space: f32 [rows][(2 * columns) + (2 * kv_columns)], at a multiple of 256 */
  void* q; /* written: half [rows][columns], at a multiple of 16 */
  void* gate; /* written: half [rows][columns], at a multiple of 16 */
  void* k; /* written: half [rows][kv_columns], at a multiple of 16 */
  void* v; /* written: half [rows][kv_columns], at a multiple of 16 */
} multiply_twelve_split_t;
DOORS_CHECK(sizeof(multiply_twelve_split_t) == 104, "layout");
DOORS_CHECK(offsetof(multiply_twelve_split_t, v) == 96, "layout");
int32_t multiply_twelve_split(const multiply_twelve_split_t* d, void* queue);

/* Gate and up in three pairs of fp12 slabs, FP32 through SiLU */
typedef struct multiply_twelve_silu_t {
  int32_t rows; /* 1..=8192 */
  int32_t width; /* 128..=6656 */
  int32_t columns; /* 24..=19968 */
  int32_t parts; /* 4..=16 */
  float scale[2];
  int32_t eight; /* 0..=1 */
  const void* codes; /* read: u8 [2 * columns][(width * (96 - (31 * eight))) / 64], at a multiple of 16 */
  const void* input; /* read: half [rows][width], at a multiple of 16 */
  void* expanded; /* work space: half [(2 * columns) / 3][width], at a multiple of 256 */
  void* sums; /* work space: f32 [rows][(2 * columns) / 3], at a multiple of 256 */
  void* output; /* written: half [rows][columns], at a multiple of 16 */
} multiply_twelve_silu_t;
DOORS_CHECK(sizeof(multiply_twelve_silu_t) == 72, "layout");
DOORS_CHECK(offsetof(multiply_twelve_silu_t, output) == 64, "layout");
int32_t multiply_twelve_silu(const multiply_twelve_silu_t* d, void* queue);

/* Send an fp12 prompt projection to the owners of its 128-row tiles in FP32 */
typedef struct multiply_twelve_deal_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 2..=4 */
  int32_t stride; /* 16..=1073741824 */
  void* box0; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box1; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box2; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing */
  void* box3; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing */
  int32_t rows; /* 81..=8192 */
  int32_t width; /* 1024..=9984 */
  int32_t parts; /* 4..=16 */
  float scale;
  int32_t eight; /* 0..=1 */
  const void* codes; /* read: u8 [6656][(width * (96 - (31 * eight))) / 64], at a multiple of 16 */
  const void* input; /* read: half [rows][width], at a multiple of 16 */
  void* expanded; /* work space: half [6656][width], at a multiple of 256 */
  void* sums; /* work space: f32 [rows][6656], at a multiple of 256 */
} multiply_twelve_deal_t;
DOORS_CHECK(sizeof(multiply_twelve_deal_t) == 104, "layout");
DOORS_CHECK(offsetof(multiply_twelve_deal_t, sums) == 96, "layout");
int32_t multiply_twelve_deal(const multiply_twelve_deal_t* d, void* queue);

/* Read fp12 strips directly for writing or the head */
typedef struct multiply_twelve_rows_t {
  int32_t rows; /* 1..=128 */
  int32_t width; /* 128..=19968 */
  int32_t columns; /* 8..=202240 */
  int32_t parts; /* 4..=16 */
  float scale;
  int32_t eight; /* 0..=1 */
  const void* codes; /* read: u8 [columns][(width * (96 - (31 * eight))) / 64], at a multiple of 16 */
  const void* input; /* read: half [rows][width], at a multiple of 16 */
  void* output; /* written: half [rows][columns], at a multiple of 16 */
} multiply_twelve_rows_t;
DOORS_CHECK(sizeof(multiply_twelve_rows_t) == 48, "layout");
DOORS_CHECK(offsetof(multiply_twelve_rows_t, output) == 40, "layout");
int32_t multiply_twelve_rows(const multiply_twelve_rows_t* d, void* queue);

#undef DOORS_CHECK
#ifdef __cplusplus
}
#endif
