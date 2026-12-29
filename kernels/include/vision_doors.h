/* made by doors-make from kernels/vision/doors.def. Do not change it here. */
#pragma once
#include <stddef.h>
#include <stdint.h>

/* The library gives this number back from vision_doors(): the engine refuses one that was built for other doors. */
#define VISION_DOORS 0x833dd3999c834982ull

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

/* FP16 rows times transposed FP16 weights. QKV with bias, adapter and projection */
typedef struct vision_dense_t {
  int32_t rows; /* 1..=16384 */
  int32_t width; /* 1536..=6144 */
  int32_t columns; /* 4096..=6656 */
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

#undef DOORS_CHECK
#ifdef __cplusplus
}
#endif
