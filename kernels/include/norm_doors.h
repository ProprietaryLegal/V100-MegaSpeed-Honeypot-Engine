/* made by doors-make from kernels/norm/doors.def. Do not change it here. */
#pragma once
#include <stddef.h>
#include <stdint.h>

/* The library gives this number back from norm_doors(): the engine refuses one that was built for other doors. */
#define NORM_DOORS 0xabef77a7a3c7d2acull

#ifdef __cplusplus
extern "C" {
#define DOORS_CHECK static_assert
#else
#define DOORS_CHECK _Static_assert
#endif

uint64_t norm_doors(void);
/* What must be ready once a card, before anything waits. 0 is good. */
int32_t norm_open(void* queue);
/* Why the last call of this thread was not good. */
const char* norm_why(void);

/* The first rows of a pass: words -> rows of the table, normed without weights; and those normed again for the first layer. One program */
typedef struct norm_first_t {
  int32_t rows; /* 1..=8192 */
  int32_t width; /* 128..=32768. a multiple of 128 */
  int32_t words; /* 1..=16777216. rows of the table */
  float eps;
  float scale; /* the table's global scale */
  const void* word; /* read: i32 [rows], at a multiple of 4. a number that is no row of the table gives a row of zeros */
  const void* codes; /* read: u4 [words][width], at a multiple of 16. NVFP4 as in the checkpoint: row after row, the even value in the low half of a byte */
  const void* scales; /* read: u8 [words][width / 16], at a multiple of 16 */
  const void* next; /* read: half [width], at a multiple of 16. the first layer's norm, which counts as 1 + w */
  void* past; /* written: half [rows][width], at a multiple of 16 */
  void* hidden; /* written: half [rows][width], at a multiple of 16 */
} norm_first_t;
DOORS_CHECK(sizeof(norm_first_t) == 72, "layout");
DOORS_CHECK(offsetof(norm_first_t, hidden) == 64, "layout");
int32_t norm_first(const norm_first_t* d, void* queue);

/* What a layer gave is normed and added to the rows that go past it; the sum, normed for what comes next, takes its place. One program */
typedef struct norm_sandwich_t {
  int32_t rows; /* 1..=8192 */
  int32_t width; /* 6656..=6656 */
  float post_eps;
  float next_eps;
  int32_t next_gemma; /* next counts as 1 + w; false only before the head */
  void* hidden; /* read and written: half [rows][width], at a multiple of 16 */
  void* past; /* read and written: half [rows][width], at a multiple of 16 */
  const void* post; /* read: half [width], at a multiple of 16. counts as 1 + w */
  const void* next; /* read: half [width], at a multiple of 16 */
} norm_sandwich_t;
DOORS_CHECK(sizeof(norm_sandwich_t) == 56, "layout");
DOORS_CHECK(offsetof(norm_sandwich_t, next) == 48, "layout");
int32_t norm_sandwich(const norm_sandwich_t* d, void* queue);

/* RMS norm of whole rows */
typedef struct norm_rms_t {
  int32_t rows; /* 1..=4096 */
  int32_t width; /* 128..=32768. a multiple of 8 */
  float eps;
  int32_t gemma; /* the weight counts as 1 + w */
  const void* input; /* read: half [rows][width], at a multiple of 16 */
  const void* weight; /* read: half [width], at a multiple of 16 */
  void* output; /* written: half [rows][width], at a multiple of 16. may be the input itself */
} norm_rms_t;
DOORS_CHECK(sizeof(norm_rms_t) == 40, "layout");
DOORS_CHECK(offsetof(norm_rms_t, output) == 32, "layout");
int32_t norm_rms(const norm_rms_t* d, void* queue);

/* Muse word rows from an FP16 table, followed by the two input norms */
typedef struct norm_first_half_t {
  int32_t rows; /* 1..=8192 */
  int32_t words; /* 202240..=202240 */
  float eps;
  const void* word; /* read: i32 [rows], at a multiple of 4 */
  const void* table; /* read: half [words][6656], at a multiple of 16 */
  const void* next; /* read: half [6656], at a multiple of 16 */
  void* past; /* written: half [rows][6656], at a multiple of 16 */
  void* hidden; /* written: half [rows][6656], at a multiple of 16 */
} norm_first_half_t;
DOORS_CHECK(sizeof(norm_first_half_t) == 56, "layout");
DOORS_CHECK(offsetof(norm_first_half_t, hidden) == 48, "layout");
int32_t norm_first_half(const norm_first_half_t* d, void* queue);

#undef DOORS_CHECK
#ifdef __cplusplus
}
#endif
