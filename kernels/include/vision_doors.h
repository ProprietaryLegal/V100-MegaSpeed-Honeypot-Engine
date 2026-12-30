/* made by doors-make from kernels/vision/doors.def. Do not change it here. */
#pragma once
#include <stddef.h>
#include <stdint.h>

/* The library gives this number back from vision_doors(): the engine refuses one that was built for other doors. */
#define VISION_DOORS 0x17078a54d04302c8ull

#ifdef __cplusplus
extern "C" {
#define DOORS_CHECK static_assert
#else
#define DOORS_CHECK _Static_assert
#endif

uint64_t vision_doors(void);
/* What must be ready once a card, before anything waits. 0 is good. */
int32_t vision_open(void* queue);
/* Why the last call of this thread was not good. */
const char* vision_why(void);

/* Repeat planar RGB, project exact signed numerators and divide by 255 in float */
typedef struct vision_patch_t {
  int32_t rows; /* 4..=16384 */
  const void* input; /* read: u8 [rows][588], at a multiple of 16 */
  const void* weight; /* read: half [1536][1176], at a multiple of 16 */
  void* past; /* written: f32 [rows][1536], at a multiple of 4 */
} vision_patch_t;
DOORS_CHECK(sizeof(vision_patch_t) == 32, "layout");
DOORS_CHECK(offsetof(vision_patch_t, past) == 24, "layout");
int32_t vision_patch(const vision_patch_t* d, void* queue);

/* FP16 rows times transposed FP16 weights. QKV with bias, feed-forward up, adapter and projection */
typedef struct vision_dense_t {
  int32_t rows; /* 1..=16384 */
  int32_t width; /* 1536..=6144 */
  int32_t columns; /* 4096..=8960 */
  const void* input; /* read: half [rows][width], at a multiple of 16 */
  const void* weight; /* read: half [columns][width], at a multiple of 16 */
  const void* bias; /* read: half [columns], at a multiple of 16; may be missing. only QKV */
  void* output; /* written: half [rows][columns], at a multiple of 16 */
} vision_dense_t;
DOORS_CHECK(sizeof(vision_dense_t) == 48, "layout");
DOORS_CHECK(offsetof(vision_dense_t, output) == 40, "layout");
int32_t vision_dense(const vision_dense_t* d, void* queue);

/* Add the four position taps to projected patches and apply the first affine LayerNorm */
typedef struct vision_start_t {
  int32_t rows; /* 4..=16384 */
  const void* table; /* read: half [1024][1536], at a multiple of 16 */
  const void* index; /* read: i32 [rows][4], at a multiple of 4 */
  const void* share; /* read: f32 [rows][4], at a multiple of 4 */
  const void* weight; /* read: half [1536], at a multiple of 16 */
  const void* bias; /* read: half [1536], at a multiple of 16 */
  void* past; /* read and written: f32 [rows][1536], at a multiple of 4 */
} vision_start_t;
DOORS_CHECK(sizeof(vision_start_t) == 56, "layout");
DOORS_CHECK(offsetof(vision_start_t, past) == 48, "layout");
int32_t vision_start(const vision_start_t* d, void* queue);

/* Affine LayerNorm of the FP32 residual, population variance and epsilon 1e-5 */
typedef struct vision_center_t {
  int32_t rows; /* 4..=16384 */
  const void* past; /* read: f32 [rows][1536], at a multiple of 4 */
  const void* weight; /* read: half [1536], at a multiple of 16 */
  const void* bias; /* read: half [1536], at a multiple of 16 */
  void* output; /* written: half [rows][1536], at a multiple of 16 */
} vision_center_t;
DOORS_CHECK(sizeof(vision_center_t) == 40, "layout");
DOORS_CHECK(offsetof(vision_center_t, output) == 32, "layout");
int32_t vision_center(const vision_center_t* d, void* queue);

/* Two-axis RoPE on Q and K, pairing the first and last 48 values of each head */
typedef struct vision_turn_t {
  int32_t rows; /* 4..=16384 */
  const void* angles; /* read: f32 [rows][2][48], at a multiple of 4. cos then sin */
  void* qkv; /* read and written: half [rows][3][16][96], at a multiple of 16 */
} vision_turn_t;
DOORS_CHECK(sizeof(vision_turn_t) == 24, "layout");
DOORS_CHECK(offsetof(vision_turn_t, qkv) == 16, "layout");
int32_t vision_turn(const vision_turn_t* d, void* queue);

/* Bidirectional attention. Each tile takes up to 64 queries of one window or one picture */
typedef struct vision_attend_t {
  int32_t rows; /* 4..=16384 */
  int32_t tiles; /* 1..=4096 */
  const void* spans; /* read: i32 [tiles][3], at a multiple of 4. first query, first key, exclusive end of keys and queries */
  const void* qkv; /* read: half [rows][3][16][96], at a multiple of 32 */
  void* output; /* written: half [rows][1536], at a multiple of 16 */
} vision_attend_t;
DOORS_CHECK(sizeof(vision_attend_t) == 32, "layout");
DOORS_CHECK(offsetof(vision_attend_t, output) == 24, "layout");
int32_t vision_attend(const vision_attend_t* d, void* queue);

/* Attention output or feed-forward down projection, bias and residual addition, all in FP32 */
typedef struct vision_add_t {
  int32_t rows; /* 1..=16384 */
  int32_t width; /* 1536..=8960. 1536 or 8960 */
  const void* input; /* read: half [rows][width], at a multiple of 16 */
  const void* weight; /* read: half [1536][width], at a multiple of 16 */
  const void* bias; /* read: half [1536], at a multiple of 16 */
  void* past; /* read and written: f32 [rows][1536], at a multiple of 4 */
} vision_add_t;
DOORS_CHECK(sizeof(vision_add_t) == 40, "layout");
DOORS_CHECK(offsetof(vision_add_t, past) == 32, "layout");
int32_t vision_add(const vision_add_t* d, void* queue);

/* Add the feed-forward bias if present and apply erf GELU */
typedef struct vision_gelu_t {
  int32_t rows; /* 1..=4096 */
  int32_t width; /* 4096..=8960. 4096 adapter, 8960 feed-forward */
  const void* bias; /* read: half [width], at a multiple of 16; may be missing. only feed-forward */
  void* values; /* read and written: half [rows][width], at a multiple of 16 */
} vision_gelu_t;
DOORS_CHECK(sizeof(vision_gelu_t) == 24, "layout");
DOORS_CHECK(offsetof(vision_gelu_t, values) == 16, "layout");
int32_t vision_gelu(const vision_gelu_t* d, void* queue);

/* Gather the four window rows of each raster cell, interleaved by channel */
typedef struct vision_shuffle_t {
  int32_t cells; /* 1..=4096 */
  const void* source; /* read: i32 [cells][4], at a multiple of 4. top left, top right, bottom left, bottom right */
  const void* input; /* read: half [cells][4][1536], at a multiple of 16 */
  void* output; /* written: half [cells][6144], at a multiple of 16 */
} vision_shuffle_t;
DOORS_CHECK(sizeof(vision_shuffle_t) == 32, "layout");
DOORS_CHECK(offsetof(vision_shuffle_t, output) == 24, "layout");
int32_t vision_shuffle(const vision_shuffle_t* d, void* queue);

/* Replace exactly the image rows of the prompt after table normalization */
typedef struct vision_put_t {
  int32_t rows; /* 1..=4096 */
  int32_t cells; /* 1..=4096 */
  const void* source; /* read: i32 [rows], at a multiple of 4. raster cell in the batch, -1 leaves a word alone */
  const void* features; /* read: half [cells][6656], at a multiple of 16 */
  void* past; /* read and written: half [rows][6656], at a multiple of 16 */
} vision_put_t;
DOORS_CHECK(sizeof(vision_put_t) == 32, "layout");
DOORS_CHECK(offsetof(vision_put_t, past) == 24, "layout");
int32_t vision_put(const vision_put_t* d, void* queue);

/* Planar RGB bytes as signed numerators, projected and divided by 255 in FP32 */
typedef struct vision_flash_patch_t {
  int32_t rows; /* 1..=9216 */
  const void* input; /* read: u8 [rows][588], at a multiple of 16 */
  const void* weight; /* read: half [1024][588], at a multiple of 4 */
  const void* bias; /* read: half [1024], at a multiple of 16 */
  void* past; /* written: f32 [rows][1024], at a multiple of 4 */
} vision_flash_patch_t;
DOORS_CHECK(sizeof(vision_flash_patch_t) == 40, "layout");
DOORS_CHECK(offsetof(vision_flash_patch_t, past) == 32, "layout");
int32_t vision_flash_patch(const vision_flash_patch_t* d, void* queue);

/* RMS norm of the FP32 residual, epsilon 1e-6 */
typedef struct vision_flash_center_t {
  int32_t rows; /* 1..=9216 */
  int32_t first; /* 0..=9215 */
  int32_t all; /* 1..=9216 */
  const void* past; /* read: f32 [rows][1024], at a multiple of 4 */
  const void* weight; /* read: half [1024], at a multiple of 16 */
  void* out0; /* written: half [all][1024], at a multiple of 16 */
  void* out1; /* written: half [all][1024], at a multiple of 16; may be missing */
  void* out2; /* written: half [all][1024], at a multiple of 16; may be missing */
  void* out3; /* written: half [all][1024], at a multiple of 16; may be missing */
} vision_flash_center_t;
DOORS_CHECK(sizeof(vision_flash_center_t) == 64, "layout");
DOORS_CHECK(offsetof(vision_flash_center_t, out3) == 56, "layout");
int32_t vision_flash_center(const vision_flash_center_t* d, void* queue);

/* Q, K and V with their bias; Q and K turned by a patch's line and column. K and V go to every card */
typedef struct vision_flash_split_t {
  int32_t rows; /* 1..=9216 */
  int32_t first; /* 0..=9215 */
  int32_t all; /* 1..=9216 */
  int32_t columns; /* 1..=3072. patches in a line */
  int32_t places; /* 1..=3072. the larger of lines and columns */
  const void* input; /* read: half [rows][1024], at a multiple of 16 */
  const void* weight; /* read: half [3072][1024], at a multiple of 16 */
  const void* bias; /* read: half [3072], at a multiple of 16 */
  const void* angles; /* read: f32 [places][2][16], at a multiple of 4. cosines, then sines, for a line's or a column's number */
  void* q; /* written: half [rows][16][64], at a multiple of 16 */
  void* kv0; /* written: half [all][2][16][64], at a multiple of 16 */
  void* kv1; /* written: half [all][2][16][64], at a multiple of 16; may be missing */
  void* kv2; /* written: half [all][2][16][64], at a multiple of 16; may be missing */
  void* kv3; /* written: half [all][2][16][64], at a multiple of 16; may be missing */
} vision_flash_split_t;
DOORS_CHECK(sizeof(vision_flash_split_t) == 96, "layout");
DOORS_CHECK(offsetof(vision_flash_split_t, kv3) == 88, "layout");
int32_t vision_flash_split(const vision_flash_split_t* d, void* queue);

/* Every own patch looks at all patches of its picture */
typedef struct vision_flash_attend_t {
  int32_t rows; /* 1..=9216 */
  int32_t all; /* 1..=9216 */
  const void* q; /* read: half [rows][16][64], at a multiple of 16 */
  const void* kv; /* read: half [all][2][16][64], at a multiple of 16 */
  void* output; /* written: half [rows][1024], at a multiple of 16 */
} vision_flash_attend_t;
DOORS_CHECK(sizeof(vision_flash_attend_t) == 32, "layout");
DOORS_CHECK(offsetof(vision_flash_attend_t, output) == 24, "layout");
int32_t vision_flash_attend(const vision_flash_attend_t* d, void* queue);

/* Projection back to the residual, times a power of two, with the bias if there is one, all in FP32 */
typedef struct vision_flash_add_t {
  int32_t rows; /* 1..=9216 */
  int32_t width; /* 1024..=2816. one of the two */
  float factor;
  const void* input; /* read: half [rows][width], at a multiple of 16 */
  const void* weight; /* read: half [1024][width], at a multiple of 16 */
  const void* bias; /* read: half [1024], at a multiple of 16; may be missing */
  void* past; /* read and written: f32 [rows][1024], at a multiple of 4 */
} vision_flash_add_t;
DOORS_CHECK(sizeof(vision_flash_add_t) == 48, "layout");
DOORS_CHECK(offsetof(vision_flash_add_t, past) == 40, "layout");
int32_t vision_flash_add(const vision_flash_add_t* d, void* queue);

/* silu of the first 2816 columns times the others, times a power of two */
typedef struct vision_flash_gate_t {
  int32_t rows; /* 1..=9216 */
  float factor;
  const void* input; /* read: half [rows][1024], at a multiple of 16 */
  const void* weight; /* read: half [5632][1024], at a multiple of 16 */
  void* output; /* written: half [rows][2816], at a multiple of 16 */
} vision_flash_gate_t;
DOORS_CHECK(sizeof(vision_flash_gate_t) == 32, "layout");
DOORS_CHECK(offsetof(vision_flash_gate_t, output) == 24, "layout");
int32_t vision_flash_gate(const vision_flash_gate_t* d, void* queue);

/* The three by three patches of a cell, channel by channel; beyond the picture's edge they are zeros */
typedef struct vision_flash_cells_t {
  int32_t cells; /* 1..=1024 */
  int32_t first; /* 0..=1023 */
  int32_t lines; /* 1..=3072. of patches */
  int32_t columns; /* 1..=3072 */
  const void* input; /* read: half [lines * columns][1024], at a multiple of 16 */
  void* output; /* written: half [cells][9216], at a multiple of 16 */
} vision_flash_cells_t;
DOORS_CHECK(sizeof(vision_flash_cells_t) == 32, "layout");
DOORS_CHECK(offsetof(vision_flash_cells_t, output) == 24, "layout");
int32_t vision_flash_cells(const vision_flash_cells_t* d, void* queue);

/* A cell to 5120 numbers, bias, GELU by the error function */
typedef struct vision_flash_widen_t {
  int32_t rows; /* 1..=1024 */
  const void* input; /* read: half [rows][9216], at a multiple of 16 */
  const void* weight; /* read: half [5120][9216], at a multiple of 16 */
  const void* bias; /* read: half [5120], at a multiple of 16 */
  void* output; /* written: half [rows][5120], at a multiple of 16 */
} vision_flash_widen_t;
DOORS_CHECK(sizeof(vision_flash_widen_t) == 40, "layout");
DOORS_CHECK(offsetof(vision_flash_widen_t, output) == 32, "layout");
int32_t vision_flash_widen(const vision_flash_widen_t* d, void* queue);

/* The rows of the cells, on every card where they stand between the picture's new lines */
typedef struct vision_flash_rows_t {
  int32_t rows; /* 1..=1024 */
  int32_t first; /* 0..=1023. cell */
  int32_t across; /* 1..=1024. cells in a line */
  int32_t taken; /* 4..=1024. rows of the whole picture */
  const void* input; /* read: half [rows][5120], at a multiple of 16 */
  const void* weight; /* read: half [5120][5120], at a multiple of 16 */
  const void* bias; /* read: half [5120], at a multiple of 16 */
  void* out0; /* written: half [taken][5120], at a multiple of 16 */
  void* out1; /* written: half [taken][5120], at a multiple of 16; may be missing */
  void* out2; /* written: half [taken][5120], at a multiple of 16; may be missing */
  void* out3; /* written: half [taken][5120], at a multiple of 16; may be missing */
} vision_flash_rows_t;
DOORS_CHECK(sizeof(vision_flash_rows_t) == 72, "layout");
DOORS_CHECK(offsetof(vision_flash_rows_t, out3) == 64, "layout");
int32_t vision_flash_rows(const vision_flash_rows_t* d, void* queue);

/* The rows for the picture's start, for the end of each of its lines and for its end */
typedef struct vision_flash_frame_t {
  int32_t lines; /* 1..=1024. of cells */
  int32_t across; /* 1..=1024 */
  const void* start; /* read: half [5120], at a multiple of 16 */
  const void* line; /* read: half [5120], at a multiple of 16 */
  const void* end; /* read: half [5120], at a multiple of 16 */
  void* output; /* read and written: half [(lines * (across + 1)) + 2][5120], at a multiple of 16 */
} vision_flash_frame_t;
DOORS_CHECK(sizeof(vision_flash_frame_t) == 40, "layout");
DOORS_CHECK(offsetof(vision_flash_frame_t, output) == 32, "layout");
int32_t vision_flash_frame(const vision_flash_frame_t* d, void* queue);

/* A picture's rows in place of the words' embeddings, in all four streams */
typedef struct vision_flash_over_t {
  int32_t rows; /* 1..=4092 */
  int32_t taken; /* 1..=16384. rows that are kept of pictures */
  const void* source; /* read: i32 [rows], at a multiple of 4. which of them, -1 for a word */
  const void* kept; /* read: half [taken][5120], at a multiple of 16 */
  void* wide; /* read and written: f32 [rows][4][5120], at a multiple of 4 */
} vision_flash_over_t;
DOORS_CHECK(sizeof(vision_flash_over_t) == 32, "layout");
DOORS_CHECK(offsetof(vision_flash_over_t, wide) == 24, "layout");
int32_t vision_flash_over(const vision_flash_over_t* d, void* queue);

/* Project repeated planar RGB and add the interpolated position */
typedef struct vision_qwen_patch_t {
  int32_t rows; /* 4..=4096 */
  int32_t first; /* 0..=16380 */
  int32_t lines; /* 2..=8192 */
  int32_t across; /* 2..=8192 */
  const void* input; /* read: u8 [rows][768], at a multiple of 16 */
  const void* weight; /* read: half [1152][1536], at a multiple of 16 */
  const void* bias; /* read: half [1152], at a multiple of 16 */
  const void* table; /* read: half [2304][1152], at a multiple of 16 */
  void* past; /* written: f32 [rows][1152], at a multiple of 4 */
} vision_qwen_patch_t;
DOORS_CHECK(sizeof(vision_qwen_patch_t) == 56, "layout");
DOORS_CHECK(offsetof(vision_qwen_patch_t, past) == 48, "layout");
int32_t vision_qwen_patch(const vision_qwen_patch_t* d, void* queue);

/* Layer norm with epsilon 1e-6 */
typedef struct vision_qwen_center_t {
  int32_t rows; /* 4..=4096 */
  const void* past; /* read: f32 [rows][1152], at a multiple of 4 */
  const void* weight; /* read: half [1152], at a multiple of 16 */
  const void* bias; /* read: half [1152], at a multiple of 16 */
  void* output; /* written: half [rows][1152], at a multiple of 16 */
} vision_qwen_center_t;
DOORS_CHECK(sizeof(vision_qwen_center_t) == 40, "layout");
DOORS_CHECK(offsetof(vision_qwen_center_t, output) == 32, "layout");
int32_t vision_qwen_center(const vision_qwen_center_t* d, void* queue);

/* QKV, feed-forward with tanh GELU, merger with erf GELU or final projection */
typedef struct vision_qwen_dense_t {
  int32_t rows; /* 1..=4096 */
  int32_t width; /* 1152..=4608 */
  int32_t columns; /* 2048..=4608 */
  const void* input; /* read: half [rows][width], at a multiple of 16 */
  const void* weight; /* read: half [columns][width], at a multiple of 16 */
  const void* bias; /* read: half [columns], at a multiple of 16 */
  void* output; /* written: half [rows][columns], at a multiple of 16 */
} vision_qwen_dense_t;
DOORS_CHECK(sizeof(vision_qwen_dense_t) == 48, "layout");
DOORS_CHECK(offsetof(vision_qwen_dense_t, output) == 40, "layout");
int32_t vision_qwen_dense(const vision_qwen_dense_t* d, void* queue);

/* Turn query and key by patch line and column, keep the values */
typedef struct vision_qwen_turn_t {
  int32_t rows; /* 4..=4096 */
  int32_t first; /* 0..=16380 */
  int32_t across; /* 2..=8192 */
  int32_t places; /* 2..=8192 */
  const void* angles; /* read: f32 [places][2][18], at a multiple of 4 */
  const void* input; /* read: half [rows][3456], at a multiple of 16 */
  void* q; /* written: half [rows][1152], at a multiple of 16 */
  void* kv; /* written: half [rows][2304], at a multiple of 16 */
} vision_qwen_turn_t;
DOORS_CHECK(sizeof(vision_qwen_turn_t) == 48, "layout");
DOORS_CHECK(offsetof(vision_qwen_turn_t, kv) == 40, "layout");
int32_t vision_qwen_turn(const vision_qwen_turn_t* d, void* queue);

/* Each local query against all keys and values of one still */
typedef struct vision_qwen_attend_t {
  int32_t rows; /* 4..=4096 */
  int32_t total; /* 4..=16384 */
  const void* q; /* read: half [rows][1152], at a multiple of 16 */
  const void* kv; /* read: half [total][2304], at a multiple of 16 */
  void* output; /* written: half [rows][1152], at a multiple of 16 */
} vision_qwen_attend_t;
DOORS_CHECK(sizeof(vision_qwen_attend_t) == 32, "layout");
DOORS_CHECK(offsetof(vision_qwen_attend_t, output) == 24, "layout");
int32_t vision_qwen_attend(const vision_qwen_attend_t* d, void* queue);

/* Attention or feed-forward projection with bias into the residual */
typedef struct vision_qwen_add_t {
  int32_t rows; /* 4..=4096 */
  int32_t width; /* 1152..=4304 */
  const void* input; /* read: half [rows][width], at a multiple of 16 */
  const void* weight; /* read: half [1152][width], at a multiple of 16 */
  const void* bias; /* read: half [1152], at a multiple of 16 */
  void* past; /* read and written: f32 [rows][1152], at a multiple of 4 */
} vision_qwen_add_t;
DOORS_CHECK(sizeof(vision_qwen_add_t) == 40, "layout");
DOORS_CHECK(offsetof(vision_qwen_add_t, past) == 32, "layout");
int32_t vision_qwen_add(const vision_qwen_add_t* d, void* queue);

/* Place the selected cells in all four text streams */
typedef struct vision_qwen_over_t {
  int32_t rows; /* 1..=4096 */
  int32_t taken; /* 1..=16384 */
  const void* source; /* read: i32 [rows], at a multiple of 4 */
  const void* kept; /* read: half [taken][2048], at a multiple of 16 */
  void* wide; /* read and written: f32 [rows][4][2048], at a multiple of 4 */
} vision_qwen_over_t;
DOORS_CHECK(sizeof(vision_qwen_over_t) == 32, "layout");
DOORS_CHECK(offsetof(vision_qwen_over_t, wide) == 24, "layout");
int32_t vision_qwen_over(const vision_qwen_over_t* d, void* queue);

#undef DOORS_CHECK
#ifdef __cplusplus
}
#endif
