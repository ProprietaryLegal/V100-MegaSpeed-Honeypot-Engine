/* made by doors-make from kernels/experts/doors.def. Do not change it here. */
#pragma once
#include <stddef.h>
#include <stdint.h>

/* The library gives this number back from experts_doors(): the engine refuses one that was built for other doors. */
#define EXPERTS_DOORS 0xeb9296e0ea57f7beull

#ifdef __cplusplus
extern "C" {
#define DOORS_CHECK static_assert
#else
#define DOORS_CHECK _Static_assert
#endif

uint64_t experts_doors(void);
/* What must be ready once a card, before anything waits. 0 is good. */
int32_t experts_open(void* queue);
/* Why the last call of this thread was not good. */
const char* experts_why(void);

/* Softmax over 256, select eight, renormalize, group slots by expert */
typedef struct experts_route_t {
  int32_t rows; /* 1..=4096 */
  const void* hidden; /* read: half [rows][2048], at a multiple of 16 */
  const void* router; /* read: half [256][2048], at a multiple of 16 */
  void* weights; /* written: f32 [rows][8], at a multiple of 4. descending score, lower expert on a tie */
  void* perm; /* written: i32 [rows * 8], at a multiple of 4. slots 8*r+j sorted by (expert,slot) */
  void* ids; /* written: i32 [rows * 8], at a multiple of 4. distinct experts ascending, then -1 */
  void* offsets; /* written: i32 [(rows * 8) + 1], at a multiple of 4. prefix counts starting at 0, pad with 8*rows */
} experts_route_t;
DOORS_CHECK(sizeof(experts_route_t) == 56, "layout");
DOORS_CHECK(offsetof(experts_route_t, offsets) == 48, "layout");
int32_t experts_route(const experts_route_t* d, void* queue);

/* NVFP4 W13 SwiGLU and W2, weighted sum of eight routed experts */
typedef struct experts_skinny_t {
  int32_t rows; /* 1..=4096 */
  int32_t width; /* 128..=512. only 128 (TP4) or 512 (TP1) */
  const void* hidden; /* read: half [rows][2048], at a multiple of 16 */
  const void* weights; /* read: f32 [rows][8], at a multiple of 4 */
  const void* perm; /* read: i32 [rows * 8], at a multiple of 4 */
  const void* ids; /* read: i32 [rows * 8], at a multiple of 4 */
  const void* offsets; /* read: i32 [(rows * 8) + 1], at a multiple of 4 */
  const void* w13; /* read: u4 [256][2][width][2048], at a multiple of 16. gate then up inside each expert */
  const void* s13; /* read: u8 [256][2][width][128], at a multiple of 16 */
  const void* g13; /* read: f32 [256], at a multiple of 4. one common gate/up global per expert */
  const void* w2; /* read: u4 [256][2048][width], at a multiple of 16 */
  const void* s2; /* read: u8 [256][2048][width / 16], at a multiple of 16 */
  const void* g2; /* read: f32 [256], at a multiple of 4 */
  void* middle; /* work space: half [rows][8][width], at a multiple of 16. SiLU(gate*x) * (up*x), no clamp */
  void* partial; /* work space: f32 [rows][8][2048], at a multiple of 4 */
  void* routed; /* written: f32 [rows][2048], at a multiple of 4. sum weighted W2*middle, rank-local */
} experts_skinny_t;
DOORS_CHECK(sizeof(experts_skinny_t) == 120, "layout");
DOORS_CHECK(offsetof(experts_skinny_t, routed) == 112, "layout");
int32_t experts_skinny(const experts_skinny_t* d, void* queue);

/* Add the sigmoid-gated shared SwiGLU to the rank-summed routed output */
typedef struct experts_shared_t {
  int32_t rows; /* 1..=4096 */
  const void* hidden; /* read: half [rows][2048], at a multiple of 16 */
  const void* routed; /* read: f32 [rows][2048], at a multiple of 4 */
  const void* gate; /* read: half [512][2048], at a multiple of 16 */
  const void* up; /* read: half [512][2048], at a multiple of 16 */
  const void* down; /* read: half [2048][512], at a multiple of 16 */
  const void* bypass; /* read: half [2048], at a multiple of 16. multiply shared output by sigmoid(dot(bypass,hidden)) */
  void* middle; /* work space: half [rows][512], at a multiple of 16 */
  void* result; /* written: half [rows][2048], at a multiple of 16 */
} experts_shared_t;
DOORS_CHECK(sizeof(experts_shared_t) == 72, "layout");
DOORS_CHECK(offsetof(experts_shared_t, result) == 64, "layout");
int32_t experts_shared(const experts_shared_t* d, void* queue);

/* One group per chosen slot, in row order */
typedef struct experts_direct_t {
  int32_t rows; /* 1..=8 */
  const void* hidden; /* read: half [rows][2048], at a multiple of 16 */
  const void* router; /* read: half [256][2048], at a multiple of 16 */
  void* weights; /* written: f32 [rows][8], at a multiple of 4 */
  void* perm; /* written: i32 [rows * 8], at a multiple of 4 */
  void* ids; /* written: i32 [rows * 8], at a multiple of 4 */
  void* offsets; /* written: i32 [(rows * 8) + 1], at a multiple of 4 */
} experts_direct_t;
DOORS_CHECK(sizeof(experts_direct_t) == 56, "layout");
DOORS_CHECK(offsetof(experts_direct_t, offsets) == 48, "layout");
int32_t experts_direct(const experts_direct_t* d, void* queue);

/* Tanh-clamped squared ReLU after dense or shared first projection */
typedef struct experts_squared_t {
  int32_t rows; /* 1..=4096 */
  int32_t width; /* 1024..=6144 */
  void* hidden; /* read and written: half [rows][width], at a multiple of 16. max(0,16*tanh(x/16))^2 */
} experts_squared_t;
DOORS_CHECK(sizeof(experts_squared_t) == 16, "layout");
DOORS_CHECK(offsetof(experts_squared_t, hidden) == 8, "layout");
int32_t experts_squared(const experts_squared_t* d, void* queue);

/* Gather quarter-row routing and latent input for the TP4 prompt */
typedef struct experts_nano_read_join_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 4..=4 */
  int32_t stride; /* 16..=1073741824 */
  void* box0; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box1; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box2; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box3; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  int32_t rows; /* 512..=4096. multiple of 512 */
  const void* local_ids; /* read: i32 [rows / 4][10], at a multiple of 4 */
  const void* local_gains; /* read: f32 [rows / 4][10], at a multiple of 4 */
  const void* local_latent; /* read: half [rows / 4][768], at a multiple of 16 */
  void* ids; /* written: i32 [rows][10], at a multiple of 4 */
  void* gains; /* written: f32 [rows][10], at a multiple of 4 */
  void* latent; /* written: half [rows][768], at a multiple of 16 */
} experts_nano_read_join_t;
DOORS_CHECK(sizeof(experts_nano_read_join_t) == 104, "layout");
DOORS_CHECK(offsetof(experts_nano_read_join_t, latent) == 96, "layout");
int32_t experts_nano_read_join(const experts_nano_read_join_t* d, void* queue);

/* Gather uneven quarters of the Nano routing and latent input */
typedef struct experts_nano_read_tail_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 4..=4 */
  int32_t stride; /* 16..=1073741824 */
  void* box0; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box1; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box2; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  void* box3; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16 */
  int32_t rows; /* 512..=4096 */
  const void* local_ids; /* read: i32 [up((rows - rank), 4) / 4][10], at a multiple of 4 */
  const void* local_gains; /* read: f32 [up((rows - rank), 4) / 4][10], at a multiple of 4 */
  const void* local_latent; /* read: half [up((rows - rank), 4) / 4][768], at a multiple of 16 */
  void* ids; /* written: i32 [rows][10], at a multiple of 4 */
  void* gains; /* written: f32 [rows][10], at a multiple of 4 */
  void* latent; /* written: half [rows][768], at a multiple of 16 */
} experts_nano_read_tail_t;
DOORS_CHECK(sizeof(experts_nano_read_tail_t) == 104, "layout");
DOORS_CHECK(offsetof(experts_nano_read_tail_t, latent) == 96, "layout");
int32_t experts_nano_read_tail(const experts_nano_read_tail_t* d, void* queue);

/* Nano routed projection with 16 ordered FP32 part sums */
typedef struct experts_nano_read_down_t {
  int32_t rows; /* 256..=1024. 256 or 1024 */
  const void* input; /* read: half [rows][3072], at a multiple of 16 */
  const void* matrix; /* read: half [768][3072], at a multiple of 16 */
  void* output; /* written: half [rows][768], at a multiple of 16 */
} experts_nano_read_down_t;
DOORS_CHECK(sizeof(experts_nano_read_down_t) == 32, "layout");
DOORS_CHECK(offsetof(experts_nano_read_down_t, output) == 24, "layout");
int32_t experts_nano_read_down(const experts_nano_read_down_t* d, void* queue);

/* Nano 3072-wide prompt inputs with one FP32 sum */
typedef struct experts_nano_read_linear_t {
  int32_t rows; /* 65..=4096 */
  int32_t columns; /* 512..=12288 */
  const void* input; /* read: half [rows][3072], at a multiple of 16 */
  const void* matrix; /* read: half [columns][3072], at a multiple of 16 */
  void* output; /* written: half [rows][columns], at a multiple of 16 */
} experts_nano_read_linear_t;
DOORS_CHECK(sizeof(experts_nano_read_linear_t) == 32, "layout");
DOORS_CHECK(offsetof(experts_nano_read_linear_t, output) == 24, "layout");
int32_t experts_nano_read_linear(const experts_nano_read_linear_t* d, void* queue);

/* Nano prompt 512-way router with FP32 scores and ten stable winners */
typedef struct experts_nano_read_router_t {
  int32_t rows; /* 65..=4096 */
  const void* shortcut; /* read: half [rows][3072], at a multiple of 16 */
  const void* gate; /* read: half [512][3072], at a multiple of 16 */
  const void* bias; /* read: f32 [512], at a multiple of 4 */
  void* logits; /* work space: f32 [rows][512], at a multiple of 4 */
  void* ids; /* written: i32 [rows][10], at a multiple of 4 */
  void* gains; /* written: f32 [rows][10], at a multiple of 4 */
} experts_nano_read_router_t;
DOORS_CHECK(sizeof(experts_nano_read_router_t) == 56, "layout");
DOORS_CHECK(offsetof(experts_nano_read_router_t, gains) == 48, "layout");
int32_t experts_nano_read_router(const experts_nano_read_router_t* d, void* queue);

/* Score the pre-mixer shortcut and return ten normalized sigmoid weights */
typedef struct experts_choose_ten_t {
  int32_t rows; /* 1..=4096 */
  const void* shortcut; /* read: half [rows][3072], at a multiple of 16 */
  const void* gate; /* read: half [512][3072], at a multiple of 16 */
  const void* bias; /* read: f32 [512], at a multiple of 4 */
  void* ids; /* written: i32 [rows][10], at a multiple of 4 */
  void* gains; /* written: f32 [rows][10], at a multiple of 4 */
} experts_choose_ten_t;
DOORS_CHECK(sizeof(experts_choose_ten_t) == 48, "layout");
DOORS_CHECK(offsetof(experts_choose_ten_t, gains) == 40, "layout");
int32_t experts_choose_ten(const experts_choose_ten_t* d, void* queue);

/* MXFP4 feed-forward at width 768 with sharded expert interiors */
typedef struct experts_latent_t {
  int32_t rows; /* 1..=4096 */
  int32_t width; /* 1024..=2048 */
  const void* x; /* read: half [rows][768], at a multiple of 16 */
  const void* ids; /* read: i32 [rows][10], at a multiple of 4 */
  const void* gains; /* read: f32 [rows][10], at a multiple of 4 */
  const void* w1; /* read: u8 [512][width][384], at a multiple of 16 */
  const void* s1; /* read: u8 [512][width][24], at a multiple of 16 */
  const void* w2; /* read: u8 [512][768][width / 2], at a multiple of 16 */
  const void* s2; /* read: u8 [512][768][width / 32], at a multiple of 16 */
  void* mid; /* work space: half [rows][10][width], at a multiple of 16 */
  void* output; /* written: half [rows][768], at a multiple of 16 */
} experts_latent_t;
DOORS_CHECK(sizeof(experts_latent_t) == 80, "layout");
DOORS_CHECK(offsetof(experts_latent_t, output) == 72, "layout");
int32_t experts_latent(const experts_latent_t* d, void* queue);

/* One GDP span and its independent prompt experts */
typedef struct experts_nano_read_beside_t {
  int32_t rows; /* 1024..=4096 */
  int32_t slots; /* 1..=24 */
  const void* banked; /* read: i32 [1][4], at a multiple of 4. 0, rows, slot or -1 for warmup, bank to begin in * 16 + save prompt */
  const void* projected; /* read: half [rows][4632], at a multiple of 16 */
  const void* taps; /* read: half [4224][4], at a multiple of 16 */
  const void* decay; /* read: half [6], at a multiple of 16 */
  const void* bias; /* read: half [6], at a multiple of 16 */
  const void* norm; /* read: half [6][64], at a multiple of 16 */
  void* tail; /* read and written: half [slots][10][3][4224], at a multiple of 16 */
  void* state; /* read and written: f32 [slots][10][6][128][64], at a multiple of 4 */
  void* mixed; /* written: half [rows][6][64], at a multiple of 16 */
  void* conv; /* work space: half [rows][4224], at a multiple of 16 */
  void* gated; /* work space: f32 [rows][6][64], at a multiple of 4 */
  void* wy; /* work space: half [up(rows, 16) / 16][6][18178], at a multiple of 16 */
  const void* x; /* read: half [rows][768], at a multiple of 16 */
  const void* ids; /* read: i32 [rows][10], at a multiple of 4 */
  const void* gains; /* read: f32 [rows][10], at a multiple of 4 */
  const void* w1; /* read: u8 [512][1024][384], at a multiple of 16 */
  const void* s1; /* read: u8 [512][1024][24], at a multiple of 16 */
  const void* w2; /* read: u8 [512][768][512], at a multiple of 16 */
  const void* s2; /* read: u8 [512][768][32], at a multiple of 16 */
  void* mid; /* work space: half [rows][10][1024], at a multiple of 16 */
  void* output; /* written: half [rows][768], at a multiple of 16 */
} experts_nano_read_beside_t;
DOORS_CHECK(sizeof(experts_nano_read_beside_t) == 176, "layout");
DOORS_CHECK(offsetof(experts_nano_read_beside_t, output) == 168, "layout");
int32_t experts_nano_read_beside(const experts_nano_read_beside_t* d, void* queue);

/* A recurrence and the routed experts of a long pass, or one of them; what they make goes to the cards that keep the rows */
typedef struct experts_nano_pass_mix_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 1..=4. one: a test on one card, only its own rows come out */
  int32_t stride; /* 16..=1073741824 */
  void* box0; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing */
  void* box1; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing */
  void* box2; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing */
  void* box3; /* read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing */
  int32_t rows; /* 65..=4096. of one chat, side by side, cut in four; the first cards have one more */
  int32_t slots; /* 1..=24 */
  const void* banked; /* read: i32 [1][4], at a multiple of 4; may be missing. 0, rows, slot or -1 for warmup, bank to begin in * 16 + save prompt */
  const void* projected; /* read: half [rows][4632], at a multiple of 16; may be missing */
  const void* taps; /* read: half [4224][4], at a multiple of 16; may be missing */
  const void* decay; /* read: half [6], at a multiple of 16; may be missing */
  const void* bias; /* read: half [6], at a multiple of 16; may be missing */
  const void* norm; /* read: half [6][64], at a multiple of 16; may be missing */
  void* tail; /* read and written: half [slots][10][3][4224], at a multiple of 16; may be missing */
  void* state; /* read and written: f32 [slots][10][6][128][64], at a multiple of 4; may be missing */
  void* conv; /* work space: half [rows][4224], at a multiple of 16; may be missing */
  void* gated; /* work space: f32 [rows][6][64], at a multiple of 4; may be missing */
  void* wy; /* work space: half [up(rows, 16) / 16][6][18178], at a multiple of 16; may be missing */
  void* mixed0; /* read and written: half [up(rows, 4) / 4][4][384], at a multiple of 16; may be missing. on card 0: its rows' heads, card by card */
  void* mixed1; /* read and written: half [up(rows, 4) / 4][4][384], at a multiple of 16; may be missing */
  void* mixed2; /* read and written: half [up(rows, 4) / 4][4][384], at a multiple of 16; may be missing */
  void* mixed3; /* read and written: half [up(rows, 4) / 4][4][384], at a multiple of 16; may be missing */
  const void* x; /* read: half [rows][768], at a multiple of 16; may be missing */
  const void* ids; /* read: i32 [rows][10], at a multiple of 4; may be missing */
  const void* gains; /* read: f32 [rows][10], at a multiple of 4; may be missing */
  const void* w1; /* read: u8 [512][1024][384], at a multiple of 16; may be missing */
  const void* s1; /* read: u8 [512][1024][24], at a multiple of 16; may be missing */
  const void* w2; /* read: u8 [512][768][512], at a multiple of 16; may be missing */
  const void* s2; /* read: u8 [512][768][32], at a multiple of 16; may be missing */
  void* mid; /* work space: half [rows][10][1024], at a multiple of 16; may be missing */
  void* shares0; /* read and written: half [4][up(rows, 4) / 4][768], at a multiple of 16; may be missing. on card 0: its rows' sums of experts, card by card */
  void* shares1; /* read and written: half [4][up(rows, 4) / 4][768], at a multiple of 16; may be missing */
  void* shares2; /* read and written: half [4][up(rows, 4) / 4][768], at a multiple of 16; may be missing */
  void* shares3; /* read and written: half [4][up(rows, 4) / 4][768], at a multiple of 16; may be missing */
} experts_nano_pass_mix_t;
DOORS_CHECK(sizeof(experts_nano_pass_mix_t) == 272, "layout");
DOORS_CHECK(offsetof(experts_nano_pass_mix_t, shares3) == 264, "layout");
int32_t experts_nano_pass_mix(const experts_nano_pass_mix_t* d, void* queue);

/* Nano TP4 prompt, both MXFP4 projections in groups of 48 */
typedef struct experts_nano_read_t {
  int32_t rows; /* 65..=4096 */
  const void* x; /* read: half [rows][768], at a multiple of 16 */
  const void* ids; /* read: i32 [rows][10], at a multiple of 4 */
  const void* gains; /* read: f32 [rows][10], at a multiple of 4 */
  const void* w1; /* read: u8 [512][1024][384], at a multiple of 16 */
  const void* s1; /* read: u8 [512][1024][24], at a multiple of 16 */
  const void* w2; /* read: u8 [512][768][512], at a multiple of 16 */
  const void* s2; /* read: u8 [512][768][32], at a multiple of 16 */
  void* mid; /* work space: half [rows][10][1024], at a multiple of 16 */
  void* output; /* written: half [rows][768], at a multiple of 16 */
} experts_nano_read_t;
DOORS_CHECK(sizeof(experts_nano_read_t) == 80, "layout");
DOORS_CHECK(offsetof(experts_nano_read_t, output) == 72, "layout");
int32_t experts_nano_read(const experts_nano_read_t* d, void* queue);

/* Six of 384 or three of 128 with correction only at selection */
typedef struct experts_rank_slots_t {
  int32_t rows; /* 1..=4092 */
  int32_t count; /* 128..=384 */
  int32_t picks; /* 3..=6 */
  const void* hidden; /* read: half [rows][5120], at a multiple of 16 */
  const void* router; /* read: u8 [count][5120][2], at a multiple of 16 */
  const void* bias; /* read: f32 [count], at a multiple of 4 */
  void* gains; /* written: f32 [rows][picks], at a multiple of 4 */
  void* perm; /* written: i32 [rows * picks], at a multiple of 4 */
  void* ids; /* written: i32 [rows * picks], at a multiple of 4 */
  void* offsets; /* written: i32 [(rows * picks) + 1], at a multiple of 4 */
  const void* kinds; /* read: u8 [rows], at a multiple of 1; may be missing. 1: a picture's row, chosen with picture_bias; without it all rows are words */
  const void* picture_bias; /* read: f32 [count], at a multiple of 4; may be missing */
} experts_rank_slots_t;
DOORS_CHECK(sizeof(experts_rank_slots_t) == 88, "layout");
DOORS_CHECK(offsetof(experts_rank_slots_t, picture_bias) == 80, "layout");
int32_t experts_rank_slots(const experts_rank_slots_t* d, void* queue);

/* Rank share of routed and shared experts, followed by links.sum */
typedef struct experts_bank_t {
  int32_t rows; /* 1..=4092 */
  int32_t picks; /* 3..=6 */
  int32_t rank; /* 0..=3 */
  int32_t count; /* 128..=384. 128 drafter or 384 target */
  int32_t blocks; /* 1..=11000000. matrix bytes / 256, may exceed 2 GiB */
  const void* hidden; /* read: half [rows][5120], at a multiple of 16 */
  const void* gains; /* read: f32 [rows][picks], at a multiple of 4 */
  const void* perm; /* read: i32 [rows * picks], at a multiple of 4 */
  const void* ids; /* read: i32 [rows * picks], at a multiple of 4 */
  const void* offsets; /* read: i32 [(rows * picks) + 1], at a multiple of 4 */
  const void* lines; /* read: i32 [count][4], at a multiple of 4; may be missing */
  const void* matrix; /* read: u8 [blocks][256], at a multiple of 16 */
  const void* up; /* read: u8 [count][1152][2720], at a multiple of 8; may be missing. as six_moe has them: all codes, then all scales */
  const void* down; /* read: u8 [count][5120][306], at a multiple of 8; may be missing. as six_moe has them */
  void* temp; /* work space: f32 [rows][8192], at a multiple of 4 */
  void* partial; /* written: half [rows][5120], at a multiple of 16 */
} experts_bank_t;
DOORS_CHECK(sizeof(experts_bank_t) == 112, "layout");
DOORS_CHECK(offsetof(experts_bank_t, partial) == 104, "layout");
int32_t experts_bank(const experts_bank_t* d, void* queue);

/* Router, choice, plan and experts of a round in one launch, and the coefficients that links.six_settle left */
typedef struct experts_six_moe_t {
  void* status; /* read and written: u32 [1], at a multiple of 4. first fault in this rank's exchange header */
  int32_t rows; /* 1..=6 */
  const void* hidden; /* read: half [rows][5120], at a multiple of 16 */
  const void* router; /* read: u8 [384][5120][2], at a multiple of 16 */
  const void* bias; /* read: f32 [384], at a multiple of 16 */
  const void* sums; /* read: f32 [6][80][32], at a multiple of 16 */
  const void* half; /* read: u8 [1976832], at a multiple of 256 */
  void* pre; /* written: f32 [rows][4], at a multiple of 16 */
  void* mix; /* written: f32 [rows][20], at a multiple of 16 */
  const void* up; /* read: u8 [384][1152][2560], at a multiple of 8 */
  const void* up_scale; /* read: u64 [384][36][8][32], at a multiple of 8. twenty scales in a word: placed.cuh */
  const void* down; /* read: u8 [384][5120][288], at a multiple of 8 */
  const void* down_scale; /* read: u64 [384][160][32], at a multiple of 8 */
  const void* codes0; /* read: u8 [576][2560], at a multiple of 16. the shared expert's gate, then its up, in planes as attention.latent_query has them */
  const void* high0; /* read: u32 [576][160], at a multiple of 16 */
  const void* scale0; /* read: half [576][160][2], at a multiple of 16 */
  const void* codes1; /* read: u8 [576][2560], at a multiple of 16 */
  const void* high1; /* read: u32 [576][160], at a multiple of 16 */
  const void* scale1; /* read: half [576][160][2], at a multiple of 16 */
  const void* low; /* read: u32 [160][18][32][4], at a multiple of 16. its third matrix */
  const void* step; /* read: f32 [160][18][32][2], at a multiple of 8. step * 2^130, offset */
  const void* top; /* read: u32 [160][18][32], at a multiple of 4 */
  void* scores; /* written: f32 [5][6][384], at a multiple of 16. of a fifth of the places each */
  void* weights; /* written: f32 [rows][6], at a multiple of 4 */
  void* ids; /* written: i32 [rows][6], at a multiple of 4 */
  void* jobs; /* written: u32 [37][4], at a multiple of 16. the shared expert, then the chosen ones, ascending; how one is written: six.cu, Job */
  void* work; /* read and written: u32 [64], at a multiple of 4. zero before and after */
  void* middle; /* written: half [42][1152], at a multiple of 4. a route's 576 gates, then what they pass on, in the jobs' order; from 36 on the shared expert's rows */
  void* routes; /* written: half [rows * 6][5120], at a multiple of 4. not yet weighted */
  void* shared; /* written: half [rows][5120], at a multiple of 4 */
} experts_six_moe_t;
DOORS_CHECK(sizeof(experts_six_moe_t) == 240, "layout");
DOORS_CHECK(offsetof(experts_six_moe_t, shared) == 232, "layout");
int32_t experts_six_moe(const experts_six_moe_t* d, void* queue);

/* The coefficients that links.six_settle left, where no other launch takes them along */
typedef struct experts_six_balance_t {
  int32_t rows; /* 1..=6 */
  const void* sums; /* read: f32 [6][80][32], at a multiple of 16 */
  const void* half; /* read: u8 [1976832], at a multiple of 256 */
  void* pre; /* written: f32 [rows][4], at a multiple of 16 */
  void* mix; /* written: f32 [rows][20], at a multiple of 16 */
} experts_six_balance_t;
DOORS_CHECK(sizeof(experts_six_balance_t) == 40, "layout");
DOORS_CHECK(offsetof(experts_six_balance_t, mix) == 32, "layout");
int32_t experts_six_balance(const experts_six_balance_t* d, void* queue);

/* Router, choice, plan and experts of a multi-chat round of up to eight rows in one launch */
typedef struct experts_eight_moe_t {
  void* status; /* read and written: u32 [1], at a multiple of 4 */
  int32_t rows; /* 1..=8 */
  const void* hidden; /* read: half [rows][5120], at a multiple of 16 */
  const void* router; /* read: u8 [384][5120][2], at a multiple of 16 */
  const void* bias; /* read: f32 [384], at a multiple of 16 */
  const void* sums; /* read: f32 [8][80][32], at a multiple of 16 */
  const void* half; /* read: u8 [1976832], at a multiple of 256 */
  void* pre; /* written: f32 [rows][4], at a multiple of 16 */
  void* mix; /* written: f32 [rows][20], at a multiple of 16 */
  const void* up; /* read: u8 [384][1152][2560], at a multiple of 8 */
  const void* up_scale; /* read: u64 [384][36][8][32], at a multiple of 8. twenty scales in a word: placed.cuh */
  const void* down; /* read: u8 [384][5120][288], at a multiple of 8 */
  const void* down_scale; /* read: u64 [384][160][32], at a multiple of 8 */
  const void* codes0; /* read: u8 [576][2560], at a multiple of 16 */
  const void* high0; /* read: u32 [576][160], at a multiple of 16 */
  const void* scale0; /* read: half [576][160][2], at a multiple of 16 */
  const void* codes1; /* read: u8 [576][2560], at a multiple of 16 */
  const void* high1; /* read: u32 [576][160], at a multiple of 16 */
  const void* scale1; /* read: half [576][160][2], at a multiple of 16 */
  const void* low; /* read: u32 [160][18][32][4], at a multiple of 16 */
  const void* step; /* read: f32 [160][18][32][2], at a multiple of 8 */
  const void* top; /* read: u32 [160][18][32], at a multiple of 4 */
  void* scores; /* written: f32 [5][8][384], at a multiple of 16 */
  void* weights; /* written: f32 [rows][6], at a multiple of 4 */
  void* ids; /* written: i32 [rows][6], at a multiple of 4 */
  void* jobs; /* written: u32 [49][4], at a multiple of 16 */
  void* work; /* read and written: u32 [64], at a multiple of 4 */
  void* middle; /* written: half [56][1152], at a multiple of 4 */
  void* routes; /* written: half [rows * 6][5120], at a multiple of 4 */
  void* shared; /* written: half [rows][5120], at a multiple of 4 */
} experts_eight_moe_t;
DOORS_CHECK(sizeof(experts_eight_moe_t) == 240, "layout");
DOORS_CHECK(offsetof(experts_eight_moe_t, shared) == 232, "layout");
int32_t experts_eight_moe(const experts_eight_moe_t* d, void* queue);

/* The coefficients that links.eight_settle left, for up to eight rows */
typedef struct experts_eight_balance_t {
  int32_t rows; /* 1..=8 */
  const void* sums; /* read: f32 [8][80][32], at a multiple of 16 */
  const void* half; /* read: u8 [1976832], at a multiple of 256 */
  void* pre; /* written: f32 [rows][4], at a multiple of 16 */
  void* mix; /* written: f32 [rows][20], at a multiple of 16 */
} experts_eight_balance_t;
DOORS_CHECK(sizeof(experts_eight_balance_t) == 40, "layout");
DOORS_CHECK(offsetof(experts_eight_balance_t, mix) == 32, "layout");
int32_t experts_eight_balance(const experts_eight_balance_t* d, void* queue);

/* DeepSeek read, 32 or 40 rows per tile, unweighted routes */
typedef struct experts_flash_read_t {
  void* status; /* read and written: u32 [1], at a multiple of 4. first fault in this rank's exchange header */
  int32_t rows; /* 7..=4092 */
  const void* hidden; /* read: half [rows][5120], at a multiple of 16 */
  const void* ids; /* read: i32 [rows][6], at a multiple of 4 */
  const void* gate; /* read: u8 [384][1152][2560], at a multiple of 8 */
  const void* gate_scale; /* read: u64 [384][36][8][32], at a multiple of 8. twenty scales in a word: placed.cuh */
  const void* down; /* read: u8 [384][5120][288], at a multiple of 8 */
  const void* down_scale; /* read: u64 [384][160][32], at a multiple of 8 */
  void* plan; /* written: u32 [1153][4], at a multiple of 16 */
  void* order; /* written: u16 [rows][6], at a multiple of 16 */
  void* mid; /* written: half [rows * 6][576], at a multiple of 16 */
  void* output; /* written: half [rows * 6][5120], at a multiple of 8 */
} experts_flash_read_t;
DOORS_CHECK(sizeof(experts_flash_read_t) == 96, "layout");
DOORS_CHECK(offsetof(experts_flash_read_t, output) == 88, "layout");
int32_t experts_flash_read(const experts_flash_read_t* d, void* queue);

/* Restore the third matrix in output-major order */
typedef struct experts_flash_third_t {
  const void* low; /* read: u32 [160][18][32][4], at a multiple of 16 */
  const void* scale; /* read: f32 [160][18][32][2], at a multiple of 8 */
  const void* top; /* read: u32 [160][18][32], at a multiple of 4 */
  void* output; /* written: half [5120][576], at a multiple of 16 */
} experts_flash_third_t;
DOORS_CHECK(sizeof(experts_flash_third_t) == 32, "layout");
DOORS_CHECK(offsetof(experts_flash_third_t, output) == 24, "layout");
int32_t experts_flash_third(const experts_flash_third_t* d, void* queue);

/* Clipped SwiGLU on the paired shared projection */
typedef struct experts_flash_act_t {
  int32_t rows; /* 7..=4092 */
  const void* middle; /* read: half [rows][1152], at a multiple of 16 */
  void* output; /* written: half [rows][576], at a multiple of 16 */
} experts_flash_act_t;
DOORS_CHECK(sizeof(experts_flash_act_t) == 24, "layout");
DOORS_CHECK(offsetof(experts_flash_act_t, output) == 16, "layout");
int32_t experts_flash_act(const experts_flash_act_t* d, void* queue);

/* Weight the six routes, round once, add the shared part and round again */
typedef struct experts_flash_join_t {
  int32_t rows; /* 7..=4092 */
  const void* routes; /* read: half [rows * 6][5120], at a multiple of 8 */
  const void* gains; /* read: f32 [rows][6], at a multiple of 4 */
  const void* shared; /* read: half [rows][5120], at a multiple of 8 */
  void* output; /* written: half [rows][5120], at a multiple of 8 */
  const void* ids; /* read: i32 [rows][6], at a multiple of 4; may be missing */
  const void* places; /* read: i32 [384], at a multiple of 4; may be missing. when present, routes with places[id] < 0 are skipped (computed by EXL3) */
} experts_flash_join_t;
DOORS_CHECK(sizeof(experts_flash_join_t) == 56, "layout");
DOORS_CHECK(offsetof(experts_flash_join_t, places) == 48, "layout");
int32_t experts_flash_join(const experts_flash_join_t* d, void* queue);

/* Join the six routes and the shared part directly into the receivers' slots */
typedef struct experts_flash_join_post_t {
  int32_t rows; /* 8..=4092. true count, last quarter can be short or empty */
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 4..=4 */
  int32_t stride; /* 16..=1073741824 */
  void* box0; /* read and written: u8 [256 + (6 * stride)], at a multiple of 16 */
  void* box1; /* read and written: u8 [256 + (6 * stride)], at a multiple of 16 */
  void* box2; /* read and written: u8 [256 + (6 * stride)], at a multiple of 16 */
  void* box3; /* read and written: u8 [256 + (6 * stride)], at a multiple of 16 */
  const void* routes; /* read: half [rows * 6][5120], at a multiple of 8 */
  const void* gains; /* read: f32 [rows][6], at a multiple of 4 */
  const void* shared; /* read: half [rows][5120], at a multiple of 8 */
  void* output; /* written: half [up(rows, 4) / 4][5120], at a multiple of 16 */
  const void* ids; /* read: i32 [rows][6], at a multiple of 4; may be missing */
  const void* places; /* read: i32 [384], at a multiple of 4; may be missing. when present, routes with places[id] < 0 are skipped (computed by EXL3) */
} experts_flash_join_post_t;
DOORS_CHECK(sizeof(experts_flash_join_post_t) == 96, "layout");
DOORS_CHECK(offsetof(experts_flash_join_post_t, places) == 88, "layout");
int32_t experts_flash_join_post(const experts_flash_join_post_t* d, void* queue);

/* Group the winning slots and compute this rank's shared expert inputs */
typedef struct experts_qwen_route_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 2..=4 */
  int32_t rows; /* 1..=4096 */
  const void* hidden; /* read: half [rows][2048], at a multiple of 16 */
  const void* router; /* read: half [256][2048], at a multiple of 16 */
  const void* gate; /* read: half [512 / cards][2048], at a multiple of 16 */
  const void* up; /* read: half [512 / cards][2048], at a multiple of 16 */
  const void* bypass; /* read: half [2048], at a multiple of 16 */
  void* middle; /* written: half [rows][512 / cards], at a multiple of 16 */
  void* gain; /* written: f32 [rows], at a multiple of 4 */
  void* weights; /* written: f32 [rows][8], at a multiple of 4 */
  void* perm; /* written: i32 [rows * 8], at a multiple of 4 */
  void* ids; /* written: i32 [rows * 8], at a multiple of 4 */
  void* offsets; /* written: i32 [(rows * 8) + 1], at a multiple of 4 */
  void* scores; /* work space: f32 [rows][256], at a multiple of 4 */
} experts_qwen_route_t;
DOORS_CHECK(sizeof(experts_qwen_route_t) == 112, "layout");
DOORS_CHECK(offsetof(experts_qwen_route_t, scores) == 104, "layout");
int32_t experts_qwen_route(const experts_qwen_route_t* d, void* queue);

/* Add the local shared expert to routed outputs and post to the next mixer */
typedef struct experts_qwen_send_t {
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
  const void* routed; /* read: f32 [rows][2048], at a multiple of 4 */
  const void* middle; /* read: half [rows][512 / cards], at a multiple of 16 */
  const void* gain; /* read: f32 [rows], at a multiple of 4 */
  const void* down; /* read: half [2048][512], at a multiple of 16 */
} experts_qwen_send_t;
DOORS_CHECK(sizeof(experts_qwen_send_t) == 96, "layout");
DOORS_CHECK(offsetof(experts_qwen_send_t, down) == 88, "layout");
int32_t experts_qwen_send(const experts_qwen_send_t* d, void* queue);

/* A round's experts on one of four cards in one launch: router, choice, plan, the chosen experts and the shared one; then the next mixer */
typedef struct experts_qwen_moe_t {
  int32_t rank; /* 0..=3 */
  int32_t rows; /* 1..=16 */
  void* state; /* read and written: u8 [256], at a multiple of 16 */
  void* post0; /* read and written: u8 [1010944], at a multiple of 16. links/qwen_letters.cuh */
  void* post1; /* read and written: u8 [1010944], at a multiple of 16 */
  void* post2; /* read and written: u8 [1010944], at a multiple of 16 */
  void* post3; /* read and written: u8 [1010944], at a multiple of 16 */
  void* hidden; /* read and written: half [rows][2048], at a multiple of 16. taken by the experts, then given by the mixer */
  const void* router; /* read: half [256][2048], at a multiple of 16 */
  const void* gate; /* read: half [128][2048], at a multiple of 16. this card's quarter of the shared expert */
  const void* up; /* read: half [128][2048], at a multiple of 16 */
  const void* bypass; /* read: half [2048], at a multiple of 16 */
  const void* down; /* read: half [2048][512], at a multiple of 16. whole; read are this card's 128 places */
  const void* w13; /* read: u4 [256][2][128][2048], at a multiple of 8. as skinny has them */
  const void* s13; /* read: u8 [256][2][128][128], at a multiple of 16 */
  const void* g13; /* read: f32 [256], at a multiple of 4 */
  const void* w2; /* read: u4 [256][2048][128], at a multiple of 8 */
  const void* s2; /* read: u8 [256][2048][8], at a multiple of 16 */
  const void* g2; /* read: f32 [256], at a multiple of 4 */
  void* scores; /* read and written: f32 [16][3][32][4], at a multiple of 16. of a row for eight experts each: the four best, the other four, who they are; as all of these three zero before and after */
  void* middle; /* read and written: half [129][16][16][8], at a multiple of 16. what gate and up let through, of the chosen experts in the order of their numbers, then of the shared one: eight places of all rows lie together */
  void* work; /* read and written: u32 [352], at a multiple of 16 */
  void* wide; /* read and written: f32 [rows][4][2048], at a multiple of 16. from here on the mixer behind the experts, as state's qwen_mixer has it */
  void* gains; /* read and written: f32 [rows][4], at a multiple of 4 */
  void* mixed; /* written: half [rows][2048], at a multiple of 16; may be missing. if named, the mixer gives its rows here */
  const void* mix_norm; /* read: half [4][2048], at a multiple of 16; may be missing. these and mix_up all or none: without them the sums stay with the four cards for the launch behind, which takes them as this one's mixer would */
  const void* mix_down; /* read: half [256][8192], at a multiple of 16; may be missing */
  const void* mix_up; /* read: half [8192][256], at a multiple of 16; may be missing */
  const void* mix_block; /* read: half [4][8192], at a multiple of 16; may be missing */
  void* mix_work; /* read and written: f32 [147664], at a multiple of 16 */
} experts_qwen_moe_t;
DOORS_CHECK(sizeof(experts_qwen_moe_t) == 232, "layout");
DOORS_CHECK(offsetof(experts_qwen_moe_t, mix_work) == 224, "layout");
int32_t experts_qwen_moe(const experts_qwen_moe_t* d, void* queue);

/* A round's whole experts on one card in one launch: router, choice, plan, the chosen experts and the shared one; then the next mixer */
typedef struct experts_qwen_moe_one_t {
  int32_t rows; /* 1..=16 */
  void* state; /* read and written: u8 [256], at a multiple of 16 */
  void* post; /* read and written: u8 [419584], at a multiple of 16 */
  void* hidden; /* read and written: half [rows][2048], at a multiple of 16 */
  const void* router; /* read: half [256][2048], at a multiple of 16 */
  const void* gate; /* read: half [512][2048], at a multiple of 16 */
  const void* up; /* read: half [512][2048], at a multiple of 16 */
  const void* bypass; /* read: half [2048], at a multiple of 16 */
  const void* down; /* read: half [2048][512], at a multiple of 16 */
  const void* w13; /* read: u4 [256][2][512][2048], at a multiple of 8 */
  const void* s13; /* read: u8 [256][2][512][128], at a multiple of 16 */
  const void* g13; /* read: f32 [256], at a multiple of 4 */
  const void* w2; /* read: u4 [256][2048][512], at a multiple of 8 */
  const void* s2; /* read: u8 [256][2048][32], at a multiple of 16 */
  const void* g2; /* read: f32 [256], at a multiple of 4 */
  void* scores; /* read and written: f32 [16][3][32][4], at a multiple of 16 */
  void* middle; /* read and written: half [129][16][64][8], at a multiple of 16 */
  void* work; /* read and written: u32 [352], at a multiple of 16 */
  void* wide; /* read and written: f32 [rows][4][2048], at a multiple of 16 */
  void* gains; /* read and written: f32 [rows][4], at a multiple of 4 */
  void* mixed; /* written: half [rows][2048], at a multiple of 16; may be missing */
  const void* mix_norm; /* read: half [4][2048], at a multiple of 16; may be missing */
  const void* mix_down; /* read: half [256][8192], at a multiple of 16; may be missing */
  const void* mix_up; /* read: half [8192][256], at a multiple of 16; may be missing */
  const void* mix_block; /* read: half [4][8192], at a multiple of 16; may be missing */
  void* mix_work; /* read and written: f32 [590032], at a multiple of 16 */
} experts_qwen_moe_one_t;
DOORS_CHECK(sizeof(experts_qwen_moe_one_t) == 208, "layout");
DOORS_CHECK(offsetof(experts_qwen_moe_one_t, mix_work) == 200, "layout");
int32_t experts_qwen_moe_one(const experts_qwen_moe_one_t* d, void* queue);

/* A round's whole experts on one card with twelve-bit shared expert and mixer weights */
typedef struct experts_qwen_moe_twelve_one_t {
  int32_t rows; /* 1..=16 */
  float scale[5]; /* 2^(by - 3) for gate, up, down, mix_down, mix_up */
  void* state; /* read and written: u8 [256], at a multiple of 16 */
  void* post; /* read and written: u8 [419584], at a multiple of 16 */
  void* hidden; /* read and written: half [rows][2048], at a multiple of 16 */
  const void* router; /* read: half [256][2048], at a multiple of 16 */
  const void* gate; /* read: u8 [1572864], at a multiple of 16. 512 x 2048 in twelve-bit shared_up units */
  const void* up; /* read: u8 [1572864], at a multiple of 16. 512 x 2048 in twelve-bit shared_up units */
  const void* bypass; /* read: half [2048], at a multiple of 16 */
  const void* down; /* read: u8 [1572864], at a multiple of 16. 2048 x 512 in twelve-bit shared_down units */
  const void* w13; /* read: u4 [256][2][512][2048], at a multiple of 8 */
  const void* s13; /* read: u8 [256][2][512][128], at a multiple of 16 */
  const void* g13; /* read: f32 [256], at a multiple of 4 */
  const void* w2; /* read: u4 [256][2048][512], at a multiple of 8 */
  const void* s2; /* read: u8 [256][2048][32], at a multiple of 16 */
  const void* g2; /* read: f32 [256], at a multiple of 4 */
  void* scores; /* read and written: f32 [16][3][32][4], at a multiple of 16 */
  void* middle; /* read and written: half [129][16][64][8], at a multiple of 16 */
  void* work; /* read and written: u32 [352], at a multiple of 16 */
  void* wide; /* read and written: f32 [rows][4][2048], at a multiple of 16 */
  void* gains; /* read and written: f32 [rows][4], at a multiple of 4 */
  void* mixed; /* written: half [rows][2048], at a multiple of 16; may be missing */
  const void* mix_norm; /* read: half [4][2048], at a multiple of 16; may be missing */
  const void* mix_down; /* read: u8 [3145728], at a multiple of 16; may be missing. 256 x 8192 in twelve-bit units */
  const void* mix_up; /* read: u8 [3145728], at a multiple of 16; may be missing. 8192 x 256 in twelve-bit units */
  const void* mix_block; /* read: half [4][8192], at a multiple of 16; may be missing */
  void* mix_work; /* read and written: f32 [590032], at a multiple of 16 */
} experts_qwen_moe_twelve_one_t;
DOORS_CHECK(sizeof(experts_qwen_moe_twelve_one_t) == 224, "layout");
DOORS_CHECK(offsetof(experts_qwen_moe_twelve_one_t, mix_work) == 216, "layout");
int32_t experts_qwen_moe_twelve_one(const experts_qwen_moe_twelve_one_t* d, void* queue);

/* A round's whole experts on one card for 1 to 64 rows, reading each chosen expert's weights once, with the next mixer */
typedef struct experts_qwen_wide_one_t {
  int32_t rows; /* 1..=64 */
  void* hidden; /* read and written: half [rows][2048], at a multiple of 16 */
  const void* router; /* read: half [256][2048], at a multiple of 16 */
  const void* gate; /* read: half [512][2048], at a multiple of 16 */
  const void* up; /* read: half [512][2048], at a multiple of 16 */
  const void* bypass; /* read: half [2048], at a multiple of 16 */
  const void* down; /* read: half [2048][512], at a multiple of 16 */
  const void* w13; /* read: u4 [256][2][512][2048], at a multiple of 8 */
  const void* s13; /* read: u8 [256][2][512][128], at a multiple of 16 */
  const void* g13; /* read: f32 [256], at a multiple of 4 */
  const void* w2; /* read: u4 [256][2048][512], at a multiple of 8 */
  const void* s2; /* read: u8 [256][2048][32], at a multiple of 16 */
  const void* g2; /* read: f32 [256], at a multiple of 4 */
  void* work; /* work space: u8 [5015552], at a multiple of 256 */
  void* wide; /* read and written: f32 [rows][4][2048], at a multiple of 16 */
  void* gains; /* read and written: f32 [rows][4], at a multiple of 4 */
  void* mixed; /* written: half [rows][2048], at a multiple of 16; may be missing */
  const void* mix_norm; /* read: half [4][2048], at a multiple of 16; may be missing */
  const void* mix_down; /* read: half [256][8192], at a multiple of 16; may be missing */
  const void* mix_up; /* read: half [8192][256], at a multiple of 16; may be missing */
  const void* mix_block; /* read: half [4][8192], at a multiple of 16; may be missing */
} experts_qwen_wide_one_t;
DOORS_CHECK(sizeof(experts_qwen_wide_one_t) == 168, "layout");
DOORS_CHECK(offsetof(experts_qwen_wide_one_t, mix_block) == 160, "layout");
int32_t experts_qwen_wide_one(const experts_qwen_wide_one_t* d, void* queue);

/* A round's whole experts on one card for 1 to 64 rows with twelve-bit shared expert and mixer weights */
typedef struct experts_qwen_wide_twelve_one_t {
  int32_t rows; /* 1..=64 */
  float scale[5]; /* 2^(by - 3) for gate, up, down, mix_down, mix_up */
  void* hidden; /* read and written: half [rows][2048], at a multiple of 16 */
  const void* router; /* read: half [256][2048], at a multiple of 16 */
  const void* gate; /* read: u8 [1572864], at a multiple of 16. 512 x 2048 in twelve-bit shared_up units */
  const void* up; /* read: u8 [1572864], at a multiple of 16. 512 x 2048 in twelve-bit shared_up units */
  const void* bypass; /* read: half [2048], at a multiple of 16 */
  const void* down; /* read: u8 [1572864], at a multiple of 16. 2048 x 512 in twelve-bit shared_down units */
  const void* w13; /* read: u4 [256][2][512][2048], at a multiple of 8 */
  const void* s13; /* read: u8 [256][2][512][128], at a multiple of 16 */
  const void* g13; /* read: f32 [256], at a multiple of 4 */
  const void* w2; /* read: u4 [256][2048][512], at a multiple of 8 */
  const void* s2; /* read: u8 [256][2048][32], at a multiple of 16 */
  const void* g2; /* read: f32 [256], at a multiple of 4 */
  void* work; /* work space: u8 [5015552], at a multiple of 256 */
  void* wide; /* read and written: f32 [rows][4][2048], at a multiple of 16 */
  void* gains; /* read and written: f32 [rows][4], at a multiple of 4 */
  void* mixed; /* written: half [rows][2048], at a multiple of 16; may be missing */
  const void* mix_norm; /* read: half [4][2048], at a multiple of 16; may be missing */
  const void* mix_down; /* read: u8 [3145728], at a multiple of 16; may be missing. 256 x 8192 in twelve-bit units */
  const void* mix_up; /* read: u8 [3145728], at a multiple of 16; may be missing. 8192 x 256 in twelve-bit units */
  const void* mix_block; /* read: half [4][8192], at a multiple of 16; may be missing */
} experts_qwen_wide_twelve_one_t;
DOORS_CHECK(sizeof(experts_qwen_wide_twelve_one_t) == 184, "layout");
DOORS_CHECK(offsetof(experts_qwen_wide_twelve_one_t, mix_block) == 176, "layout");
int32_t experts_qwen_wide_twelve_one(const experts_qwen_wide_twelve_one_t* d, void* queue);

/* Place up to 16 rows of FP16 expert sums into a one-card PostT<1> page for state_qwen_lexed_one */
typedef struct experts_qwen_post_one_t {
  int32_t rows; /* 1..=16 */
  const void* sums; /* read: half [rows][2048], at a multiple of 16 */
  void* post; /* read and written: u8 [419584], at a multiple of 16 */
} experts_qwen_post_one_t;
DOORS_CHECK(sizeof(experts_qwen_post_one_t) == 24, "layout");
DOORS_CHECK(offsetof(experts_qwen_post_one_t, post) == 16, "layout");
int32_t experts_qwen_post_one(const experts_qwen_post_one_t* d, void* queue);

/* Full FP32 gate projection on this rank's quarter of a prompt */
typedef struct experts_flash_logits_t {
  int32_t rows; /* 7..=4092 */
  int32_t rank; /* 0..=3 */
  const void* hidden; /* read: half [rows][5120], at a multiple of 16 */
  const void* router; /* read: u8 [384][5120][2], at a multiple of 16 */
  void* logits; /* written: f32 [up(rows, 4) / 4][384], at a multiple of 16 */
} experts_flash_logits_t;
DOORS_CHECK(sizeof(experts_flash_logits_t) == 32, "layout");
DOORS_CHECK(offsetof(experts_flash_logits_t, logits) == 24, "layout");
int32_t experts_flash_logits(const experts_flash_logits_t* d, void* queue);

/* Biased top six with unbiased gains, posted to all four ranks */
typedef struct experts_flash_choose_t {
  int32_t rows; /* 7..=4092 */
  int32_t rank; /* 0..=3 */
  const void* logits; /* read: f32 [up(rows, 4) / 4][384], at a multiple of 16 */
  const void* bias; /* read: f32 [384], at a multiple of 16 */
  void* dst0; /* read and written: u8 [rows][48], at a multiple of 16 */
  void* dst1; /* read and written: u8 [rows][48], at a multiple of 16 */
  void* dst2; /* read and written: u8 [rows][48], at a multiple of 16 */
  void* dst3; /* read and written: u8 [rows][48], at a multiple of 16 */
  const void* kinds; /* read: u8 [rows], at a multiple of 1; may be missing. as in rank_slots */
  const void* picture_bias; /* read: f32 [384], at a multiple of 16; may be missing */
} experts_flash_choose_t;
DOORS_CHECK(sizeof(experts_flash_choose_t) == 72, "layout");
DOORS_CHECK(offsetof(experts_flash_choose_t, picture_bias) == 64, "layout");
int32_t experts_flash_choose(const experts_flash_choose_t* d, void* queue);

/* Choose experts by row stripe, share winners, then group slots in order */
typedef struct experts_qwen_long_route_t {
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 2..=4 */
  int32_t rows; /* 1024..=4096 */
  const void* hidden; /* read: half [rows][2048], at a multiple of 16 */
  const void* router; /* read: half [256][2048], at a multiple of 16 */
  const void* gate; /* read: half [512 / cards][2048], at a multiple of 16 */
  const void* up; /* read: half [512 / cards][2048], at a multiple of 16 */
  const void* bypass; /* read: half [2048], at a multiple of 16 */
  void* middle; /* written: half [rows][512 / cards], at a multiple of 16 */
  void* gain; /* written: f32 [rows], at a multiple of 4 */
  void* weights; /* written: f32 [rows][8], at a multiple of 4 */
  void* perm; /* written: i32 [rows * 8], at a multiple of 4 */
  void* ids; /* written: i32 [rows * 8], at a multiple of 4 */
  void* offsets; /* written: i32 [(rows * 8) + 1], at a multiple of 4 */
  void* scores; /* work space: f32 [rows][256], at a multiple of 16 */
  void* state; /* read and written: u8 [256], at a multiple of 16 */
  void* mail0; /* read and written: u8 [768], at a multiple of 16 */
  void* mail1; /* read and written: u8 [768], at a multiple of 16 */
  void* mail2; /* read and written: u8 [768], at a multiple of 16; may be missing */
  void* mail3; /* read and written: u8 [768], at a multiple of 16; may be missing */
  void* peer0; /* written: f32 [rows][16], at a multiple of 16 */
  void* peer1; /* written: f32 [rows][16], at a multiple of 16; may be missing */
  void* peer2; /* written: f32 [rows][16], at a multiple of 16; may be missing */
} experts_qwen_long_route_t;
DOORS_CHECK(sizeof(experts_qwen_long_route_t) == 176, "layout");
DOORS_CHECK(offsetof(experts_qwen_long_route_t, peer2) == 168, "layout");
int32_t experts_qwen_long_route(const experts_qwen_long_route_t* d, void* queue);

/* The eight routed experts of every row of a prompt on one of four cards: what each of them adds to the row, as halves */
typedef struct experts_qwen_rows_t {
  int32_t rows; /* 64..=4096 */
  const void* hidden; /* read: half [rows][2048], at a multiple of 16 */
  const void* weights; /* read: f32 [rows][8], at a multiple of 4 */
  const void* perm; /* read: i32 [rows * 8], at a multiple of 4 */
  const void* ids; /* read: i32 [rows * 8], at a multiple of 4 */
  const void* offsets; /* read: i32 [(rows * 8) + 1], at a multiple of 4 */
  const void* w13; /* read: u4 [256][2][128][2048], at a multiple of 16. gate then up inside each expert */
  const void* s13; /* read: u8 [256][2][128][128], at a multiple of 16 */
  const void* g13; /* read: f32 [256], at a multiple of 4. one common gate/up global per expert */
  const void* w2; /* read: u4 [256][2048][128], at a multiple of 16 */
  const void* s2; /* read: u8 [256][2048][8], at a multiple of 16 */
  const void* g2; /* read: f32 [256], at a multiple of 4 */
  void* middle; /* work space: half [rows][8][128], at a multiple of 16. SiLU(gate*x) * (up*x), no clamp */
  void* parts; /* written: half [rows][8][2048], at a multiple of 16. links qwen_share_experts adds them */
} experts_qwen_rows_t;
DOORS_CHECK(sizeof(experts_qwen_rows_t) == 112, "layout");
DOORS_CHECK(offsetof(experts_qwen_rows_t, parts) == 104, "layout");
int32_t experts_qwen_rows(const experts_qwen_rows_t* d, void* queue);

/* The eight routed experts of every row of a prompt on one card: what each of them adds to the row, as halves */
typedef struct experts_qwen_rows_one_t {
  int32_t rows; /* 9..=4096 */
  const void* hidden; /* read: half [rows][2048], at a multiple of 16 */
  const void* weights; /* read: f32 [rows][8], at a multiple of 4 */
  const void* perm; /* read: i32 [rows * 8], at a multiple of 4 */
  const void* ids; /* read: i32 [rows * 8], at a multiple of 4 */
  const void* offsets; /* read: i32 [(rows * 8) + 1], at a multiple of 4 */
  const void* w13; /* read: u4 [256][2][512][2048], at a multiple of 16. gate then up inside each expert */
  const void* s13; /* read: u8 [256][2][512][128], at a multiple of 16 */
  const void* g13; /* read: f32 [256], at a multiple of 4. one common gate/up global per expert */
  const void* w2; /* read: u4 [256][2048][512], at a multiple of 16 */
  const void* s2; /* read: u8 [256][2048][32], at a multiple of 16 */
  const void* g2; /* read: f32 [256], at a multiple of 4 */
  void* middle; /* work space: half [rows][8][512], at a multiple of 16. SiLU(gate*x) * (up*x), no clamp */
  void* parts; /* written: half [rows][8][2048], at a multiple of 16. experts qwen_shared_one adds them */
} experts_qwen_rows_one_t;
DOORS_CHECK(sizeof(experts_qwen_rows_one_t) == 112, "layout");
DOORS_CHECK(offsetof(experts_qwen_rows_one_t, parts) == 104, "layout");
int32_t experts_qwen_rows_one(const experts_qwen_rows_one_t* d, void* queue);

/* Add the sigmoid-gated shared SwiGLU to the eight routed half contributions on one card */
typedef struct experts_qwen_shared_one_t {
  int32_t rows; /* 9..=4096 */
  const void* hidden; /* read: half [rows][2048], at a multiple of 16 */
  const void* parts; /* read: half [rows][8][2048], at a multiple of 16 */
  const void* gate; /* read: half [512][2048], at a multiple of 16 */
  const void* up; /* read: half [512][2048], at a multiple of 16 */
  const void* down; /* read: half [2048][512], at a multiple of 16 */
  const void* bypass; /* read: half [2048], at a multiple of 16. multiply shared output by sigmoid(dot(bypass,hidden)) */
  void* middle; /* work space: half [rows][512], at a multiple of 16 */
  void* result; /* written: half [rows][2048], at a multiple of 16 */
} experts_qwen_shared_one_t;
DOORS_CHECK(sizeof(experts_qwen_shared_one_t) == 72, "layout");
DOORS_CHECK(offsetof(experts_qwen_shared_one_t, result) == 64, "layout");
int32_t experts_qwen_shared_one(const experts_qwen_shared_one_t* d, void* queue);

/* Shared expert middle and bypass gain for one quarter of Qwen4 columns */
typedef struct experts_qwen_short_gate_t {
  int32_t rows; /* 65..=511 */
  const void* hidden; /* read: half [rows][2048], at a multiple of 16 */
  const void* gate; /* read: half [128][2048], at a multiple of 16 */
  const void* up; /* read: half [128][2048], at a multiple of 16 */
  const void* bypass; /* read: half [2048], at a multiple of 16 */
  void* middle; /* written: half [rows][128], at a multiple of 16 */
  void* gain; /* written: f32 [rows], at a multiple of 4 */
} experts_qwen_short_gate_t;
DOORS_CHECK(sizeof(experts_qwen_short_gate_t) == 56, "layout");
DOORS_CHECK(offsetof(experts_qwen_short_gate_t, gain) == 48, "layout");
int32_t experts_qwen_short_gate(const experts_qwen_short_gate_t* d, void* queue);

/* Six-row experts with one address per expert and an unchanged shared part */
typedef struct experts_placed_six_t {
  void* status; /* read and written: u32 [1], at a multiple of 4. first fault in this rank's exchange header */
  int32_t rows; /* 1..=6 */
  const void* hidden; /* read: half [rows][5120], at a multiple of 16 */
  const void* router; /* read: u8 [384][5120][2], at a multiple of 16 */
  const void* bias; /* read: f32 [384], at a multiple of 16 */
  const void* sums; /* read: f32 [6][80][32], at a multiple of 16 */
  const void* half; /* read: u8 [1976832], at a multiple of 256 */
  void* pre; /* written: f32 [rows][4], at a multiple of 16 */
  void* mix; /* written: f32 [rows][20], at a multiple of 16 */
  const void* up; /* read: u8 [384][1152][2560], at a multiple of 8 */
  const void* up_scale; /* read: u64 [384][36][8][32], at a multiple of 8. twenty scales in a word: placed.cuh */
  const void* down; /* read: u8 [384][5120][288], at a multiple of 8 */
  const void* down_scale; /* read: u64 [384][160][32], at a multiple of 8 */
  const void* codes0; /* read: u8 [576][2560], at a multiple of 16. the shared expert's gate, then its up, in planes as attention.latent_query has them */
  const void* high0; /* read: u32 [576][160], at a multiple of 16 */
  const void* scale0; /* read: half [576][160][2], at a multiple of 16 */
  const void* codes1; /* read: u8 [576][2560], at a multiple of 16 */
  const void* high1; /* read: u32 [576][160], at a multiple of 16 */
  const void* scale1; /* read: half [576][160][2], at a multiple of 16 */
  const void* low; /* read: u32 [160][18][32][4], at a multiple of 16. its third matrix */
  const void* step; /* read: f32 [160][18][32][2], at a multiple of 8. step * 2^130, offset */
  const void* top; /* read: u32 [160][18][32], at a multiple of 4 */
  void* scores; /* written: f32 [5][6][384], at a multiple of 16. of a fifth of the places each */
  void* weights; /* written: f32 [rows][6], at a multiple of 4 */
  void* ids; /* written: i32 [rows][6], at a multiple of 4 */
  void* jobs; /* written: u32 [37][4], at a multiple of 16. the shared expert, then the chosen ones, ascending; how one is written: six.cu, Job */
  void* work; /* read and written: u32 [64], at a multiple of 4. zero before and after */
  void* middle; /* written: half [42][1152], at a multiple of 4. a route's 576 gates, then what they pass on, in the jobs' order; from 36 on the shared expert's rows */
  void* routes; /* written: half [rows * 6][5120], at a multiple of 4. not yet weighted */
  void* shared; /* written: half [rows][5120], at a multiple of 4 */
  int32_t slots; /* 1..=15360. places of the pool that all layers share */
  const void* places; /* read: i32 [384], at a multiple of 4. -1 selects the original quarter, otherwise a place of the pool */
  const void* cache; /* read: u8 [slots][4538368], at a multiple of 16. a place holds a quarter whole: up codes, up scales, down codes, down scales */
  void* carried; /* written: u8 [36][4538368], at a multiple of 16. only the missing jobs, indexed by first route in sorted order */
} experts_placed_six_t;
DOORS_CHECK(sizeof(experts_placed_six_t) == 272, "layout");
DOORS_CHECK(offsetof(experts_placed_six_t, carried) == 264, "layout");
int32_t experts_placed_six(const experts_placed_six_t* d, void* queue);

/* Read the routed quarters from their original planes or their local slots */
typedef struct experts_placed_read_t {
  void* status; /* read and written: u32 [1], at a multiple of 4. first fault in this rank's exchange header */
  int32_t rows; /* 7..=4092 */
  const void* hidden; /* read: half [rows][5120], at a multiple of 16 */
  const void* ids; /* read: i32 [rows][6], at a multiple of 4 */
  const void* gate; /* read: u8 [384][1152][2560], at a multiple of 8 */
  const void* gate_scale; /* read: u64 [384][36][8][32], at a multiple of 8. twenty scales in a word: placed.cuh */
  const void* down; /* read: u8 [384][5120][288], at a multiple of 8 */
  const void* down_scale; /* read: u64 [384][160][32], at a multiple of 8 */
  void* plan; /* written: u32 [1153][4], at a multiple of 16 */
  void* order; /* written: u16 [rows][6], at a multiple of 16 */
  void* mid; /* written: half [rows * 6][576], at a multiple of 16 */
  void* output; /* written: half [rows * 6][5120], at a multiple of 8 */
  int32_t slots; /* 1..=15360. places of the pool that all layers share */
  const void* places; /* read: i32 [384], at a multiple of 4. -1 selects the original quarter, otherwise a place of the pool */
  const void* cache; /* read: u8 [slots][4538368], at a multiple of 16. a place holds a quarter whole: up codes, up scales, down codes, down scales */
} experts_placed_read_t;
DOORS_CHECK(sizeof(experts_placed_read_t) == 120, "layout");
DOORS_CHECK(offsetof(experts_placed_read_t, cache) == 112, "layout");
int32_t experts_placed_read(const experts_placed_read_t* d, void* queue);

/* Retain frequently chosen 1214 experts using the same recorded queue */
typedef struct experts_keep_t {
  void* status; /* read and written: u32 [1], at a multiple of 4 */
  int32_t rows; /* 1..=33252. all the pieces of one layer: eight full ones, and the 512 to 515 rows that end a prompt */
  const void* ids; /* read: i32 [rows][6], at a multiple of 4 */
  int32_t slots; /* 1..=15360. places of the pool that all layers share */
  void* places; /* read and written: i32 [384], at a multiple of 4 */
  void* history; /* read and written: u32 [384], at a multiple of 4. per expert, one use adds 65536, retained fraction 1021/1024 per row */
  void* moves; /* work space: u32 [385][4], at a multiple of 16. count then one move per replaced slot */
  void* cache; /* read and written: u8 [slots][4538368], at a multiple of 16 */
  const void* up; /* read: u8 [384][1152][2560], at a multiple of 8 */
  const void* up_scale; /* read: u64 [384][36][8][32], at a multiple of 8. twenty scales in a word: placed.cuh */
  const void* down; /* read: u8 [384][5120][288], at a multiple of 8 */
  const void* down_scale; /* read: u64 [384][160][32], at a multiple of 8 */
} experts_keep_t;
DOORS_CHECK(sizeof(experts_keep_t) == 96, "layout");
DOORS_CHECK(offsetof(experts_keep_t, down_scale) == 88, "layout");
int32_t experts_keep(const experts_keep_t* d, void* queue);

/* Retain the quarters fetched by the current write without reading the host twice */
typedef struct experts_keep_six_t {
  void* status; /* read and written: u32 [1], at a multiple of 4 */
  int32_t rows; /* 1..=6 */
  const void* ids; /* read: i32 [rows][6], at a multiple of 4 */
  int32_t slots; /* 1..=15360. places of the pool that all layers share */
  void* places; /* read and written: i32 [384], at a multiple of 4 */
  void* history; /* read and written: u32 [384], at a multiple of 4 */
  void* moves; /* work space: u32 [385][4], at a multiple of 16 */
  void* cache; /* read and written: u8 [slots][4538368], at a multiple of 16 */
  const void* carried; /* read: u8 [36][4538368], at a multiple of 16 */
} experts_keep_six_t;
DOORS_CHECK(sizeof(experts_keep_six_t) == 72, "layout");
DOORS_CHECK(offsetof(experts_keep_six_t, carried) == 64, "layout");
int32_t experts_keep_six(const experts_keep_six_t* d, void* queue);

/* Take the lent places from the experts that a card has put there while it read */
typedef struct experts_forget_t {
  int32_t count; /* 384..=15360. 384 a layer */
  int32_t own; /* 1..=15360. the lent places have the numbers before this one */
  void* places; /* read and written: i32 [count], at a multiple of 4. whoever lies there is nowhere from now on */
} experts_forget_t;
DOORS_CHECK(sizeof(experts_forget_t) == 16, "layout");
DOORS_CHECK(offsetof(experts_forget_t, places) == 8, "layout");
int32_t experts_forget(const experts_forget_t* d, void* queue);

/* Time sixteen expert quarters from the pinned planes during board warm-up */
typedef struct experts_time_read_t {
  int32_t rank; /* 0..=3 */
  const void* source; /* read: u8 [16][4538368], at a multiple of 16 */
  void* ticks; /* work space: u64 [1], at a multiple of 8 */
  void* copy; /* written: u8 [16][4538368], at a multiple of 16 */
  void* times; /* read and written: u32 [4], at a multiple of 4. microseconds for one quarter, one writer per rank */
} experts_time_read_t;
DOORS_CHECK(sizeof(experts_time_read_t) == 40, "layout");
DOORS_CHECK(offsetof(experts_time_read_t, times) == 32, "layout");
int32_t experts_time_read(const experts_time_read_t* d, void* queue);

/* Assign the cheapest missing experts to the processor before arrivals start */
typedef struct experts_split_read_t {
  void* status; /* read and written: u32 [1], at a multiple of 4 */
  int32_t rows; /* 7..=4092 */
  const void* ids; /* read: i32 [rows][6], at a multiple of 4 */
  const void* places; /* read: i32 [384], at a multiple of 4 */
  const void* processor; /* read: u32 [4], at a multiple of 4. microseconds for 1, 4, 16 and 64 rows */
  const void* links; /* read: u32 [4], at a multiple of 4. one time per rank on this board */
  void* selected; /* written: u32 [386], at a multiple of 4 */
} experts_split_read_t;
DOORS_CHECK(sizeof(experts_split_read_t) == 56, "layout");
DOORS_CHECK(offsetof(experts_split_read_t, selected) == 48, "layout");
int32_t experts_split_read(const experts_split_read_t* d, void* queue);

/* Fill selected slots beside the resident gate strips, then read the remaining tiles */
typedef struct experts_prefetch_read_t {
  void* status; /* read and written: u32 [1], at a multiple of 4. first fault in this rank's exchange header */
  int32_t rows; /* 7..=4092 */
  const void* hidden; /* read: half [rows][5120], at a multiple of 16 */
  const void* ids; /* read: i32 [rows][6], at a multiple of 4 */
  const void* gate; /* read: u8 [384][1152][2560], at a multiple of 8 */
  const void* gate_scale; /* read: u64 [384][36][8][32], at a multiple of 8. twenty scales in a word: placed.cuh */
  const void* down; /* read: u8 [384][5120][288], at a multiple of 8 */
  const void* down_scale; /* read: u64 [384][160][32], at a multiple of 8 */
  void* plan; /* written: u32 [1153][4], at a multiple of 16 */
  void* order; /* written: u16 [rows][6], at a multiple of 16 */
  void* mid; /* written: half [rows * 6][576], at a multiple of 16 */
  void* output; /* written: half [rows * 6][5120], at a multiple of 8 */
  int32_t slots; /* 1..=15360. places of the pool that all layers share */
  void* places; /* read and written: i32 [384], at a multiple of 4. -1 selects the original quarter, otherwise a place of the pool */
  void* cache; /* read and written: u8 [slots][4538368], at a multiple of 16. a place holds a quarter whole: up codes, up scales, down codes, down scales */
  void* history; /* read and written: u32 [384], at a multiple of 4 */
  const void* selected; /* read: u32 [386], at a multiple of 4; may be missing. zero the processor's routes, count every visit */
} experts_prefetch_read_t;
DOORS_CHECK(sizeof(experts_prefetch_read_t) == 136, "layout");
DOORS_CHECK(offsetof(experts_prefetch_read_t, selected) == 128, "layout");
int32_t experts_prefetch_read(const experts_prefetch_read_t* d, void* queue);

/* Split the remaining misses, optionally forecast the next bank */
typedef struct experts_split_sweep_t {
  void* status; /* read and written: u32 [1], at a multiple of 4 */
  int32_t rows; /* 14..=12276 */
  int32_t layer; /* 0..=19 */
  const void* ids; /* read: i32 [rows][6], at a multiple of 4 */
  const void* places; /* read: i32 [384], at a multiple of 4 */
  const void* history; /* read: u32 [384], at a multiple of 4 */
  const void* active; /* read: i32 [385], at a multiple of 4. current bank's tag and 384 positions */
  const void* future_places; /* read: i32 [384], at a multiple of 4; may be missing */
  const void* future_history; /* read: u32 [384], at a multiple of 4; may be missing */
  const void* priority; /* read: u16 [20][384], at a multiple of 16; may be missing. two alternating banks only */
  const void* processor; /* read: u32 [4], at a multiple of 4 */
  const void* links; /* read: u32 [4], at a multiple of 4 */
  void* selected; /* written: u32 [770], at a multiple of 4. current flags, compact row count, ticket, next flags */
} experts_split_sweep_t;
DOORS_CHECK(sizeof(experts_split_sweep_t) == 96, "layout");
DOORS_CHECK(offsetof(experts_split_sweep_t, selected) == 88, "layout");
int32_t experts_split_sweep(const experts_split_sweep_t* d, void* queue);

/* Pack only participating rows into the first rank's mailbox */
typedef struct experts_sweep_send_t {
  void* status; /* read and written: u32 [1], at a multiple of 4 */
  int32_t rows; /* 14..=12276 */
  int32_t layer; /* 0..=19 */
  const void* hidden; /* read: half [rows][5120], at a multiple of 16 */
  const void* ids; /* read: i32 [rows][6], at a multiple of 4 */
  const void* gains; /* read: f32 [rows][6], at a multiple of 4 */
  void* mail; /* read and written: u32 [22020096], at a multiple of 16 */
  void* selected; /* read and written: u32 [770], at a multiple of 4 */
  void* offsets; /* written: i32 [rows], at a multiple of 4 */
} experts_sweep_send_t;
DOORS_CHECK(sizeof(experts_sweep_send_t) == 64, "layout");
DOORS_CHECK(offsetof(experts_sweep_send_t, offsets) == 56, "layout");
int32_t experts_sweep_send(const experts_sweep_send_t* d, void* queue);

/* Add one piece of the processor reply to its shared expert */
typedef struct experts_sweep_sum_t {
  void* status; /* read and written: u32 [1], at a multiple of 4 */
  int32_t rows; /* 7..=4092 */
  const void* mail; /* read: u32 [22020096], at a multiple of 16 */
  const void* selected; /* read: u32 [770], at a multiple of 4 */
  const void* offsets; /* read: i32 [rows], at a multiple of 4 */
  void* sum; /* read and written: half [rows][5120], at a multiple of 4 */
} experts_sweep_sum_t;
DOORS_CHECK(sizeof(experts_sweep_sum_t) == 48, "layout");
DOORS_CHECK(offsetof(experts_sweep_sum_t, sum) == 40, "layout");
int32_t experts_sweep_sum(const experts_sweep_sum_t* d, void* queue);

/* Give places to the experts that the routed rows miss, then to those the next rows are likely to miss */
typedef struct experts_bank_choose_t {
  void* status; /* read and written: u32 [1], at a multiple of 4 */
  int32_t layer; /* 0..=39 */
  int32_t piece; /* 0..=8. its attention is about to start. 0: the layer's first choice, what was sent for it already stays */
  int32_t rows; /* 8..=33252. of all pieces */
  int32_t first; /* 0..=33251. the rows from here to `routed` were routed since the choice before */
  int32_t routed; /* 0..=33252 */
  const void* ids; /* read: i32 [rows][6], at a multiple of 4 */
  int32_t slots; /* 1..=15360. places of the pool that all layers share */
  const void* places; /* read: i32 [384], at a multiple of 4 */
  const void* history; /* read: u32 [384], at a multiple of 4 */
  int32_t quota; /* 0..=384. so many at most */
  int32_t width; /* 1..=384 */
  void* table; /* read and written: i32 [2312], at a multiple of 16. bank.cuh, Table */
  void* arrivals; /* written: i32 [770], at a multiple of 8. how many, nothing, then expert and place of each */
} experts_bank_choose_t;
DOORS_CHECK(sizeof(experts_bank_choose_t) == 88, "layout");
DOORS_CHECK(offsetof(experts_bank_choose_t, arrivals) == 80, "layout");
int32_t experts_bank_choose(const experts_bank_choose_t* d, void* queue);

/* Fill a borrowed layer's places from its current directory */
typedef struct experts_refill_t {
  void* status; /* read and written: u32 [1], at a multiple of 4 */
  int32_t layer; /* 9..=39 */
  int32_t slots; /* 1..=15360 */
  const void* source; /* read: u8 [384][4538368], at a multiple of 16 */
  const void* places; /* read: i32 [384], at a multiple of 4 */
  void* cache; /* read and written: u8 [slots][4538368], at a multiple of 16 */
} experts_refill_t;
DOORS_CHECK(sizeof(experts_refill_t) == 40, "layout");
DOORS_CHECK(offsetof(experts_refill_t, cache) == 32, "layout");
int32_t experts_refill(const experts_refill_t* d, void* queue);

/* Bring arrivals. The runner has the copy engine do it, on a queue beside the main one */
typedef struct experts_bank_bring_t {
  void* status; /* read and written: u32 [1], at a multiple of 4 */
  int32_t half; /* 0..=2. 0: up, 1: down, 2: both */
  int32_t behind; /* 0..=1. 1: their places are free when all that stands before this in the main queue is done, 0: when they were chosen */
  const void* source; /* read: u8 [384][4538368], at a multiple of 16. up codes, up scales, down codes, down scales */
  int32_t width; /* 1..=384 */
  const void* arrivals; /* read: i32 [770], at a multiple of 8 */
  void* pool; /* read and written: u8 [width][4538368], at a multiple of 16. the same four planes */
} experts_bank_bring_t;
DOORS_CHECK(sizeof(experts_bank_bring_t) == 48, "layout");
DOORS_CHECK(offsetof(experts_bank_bring_t, pool) == 40, "layout");
int32_t experts_bank_bring(const experts_bank_bring_t* d, void* queue);

/* What a layer's rows still miss after the last routing, and the tiles of its products */
typedef struct experts_bank_rest_t {
  void* status; /* read and written: u32 [1], at a multiple of 4 */
  int32_t layer; /* 0..=39 */
  int32_t rows; /* 8..=33252 */
  int32_t first; /* 0..=33251. the rows from here on were routed since the choice before */
  const void* ids; /* read: i32 [rows][6], at a multiple of 4 */
  int32_t slots; /* 1..=15360. places of the pool that all layers share */
  const void* places; /* read: i32 [384], at a multiple of 4 */
  const void* history; /* read: u32 [384], at a multiple of 4 */
  int32_t width; /* 1..=384 */
  void* table; /* read and written: i32 [2312], at a multiple of 16 */
  void* arrivals; /* written: i32 [770], at a multiple of 8. the last ones */
  const void* selected; /* read: u32 [384], at a multiple of 4; may be missing. not zero: the processor computes this expert's rows */
  void* plan; /* written: u32 [5760][4], at a multiple of 16 */
  void* order; /* written: u32 [rows][6], at a multiple of 16 */
} experts_bank_rest_t;
DOORS_CHECK(sizeof(experts_bank_rest_t) == 104, "layout");
DOORS_CHECK(offsetof(experts_bank_rest_t, order) == 96, "layout");
int32_t experts_bank_rest(const experts_bank_rest_t* d, void* queue);

/* The first products of the experts that are there, or of the last arrivals */
typedef struct experts_bank_gate_t {
  void* status; /* read and written: u32 [1], at a multiple of 4 */
  int32_t late; /* 0..=1 */
  int32_t rows; /* 8..=33252 */
  const void* hidden; /* read: half [rows][5120], at a multiple of 16 */
  void* plan; /* read and written: u32 [5760][4], at a multiple of 16 */
  const void* order; /* read: u32 [rows][6], at a multiple of 16 */
  void* mid; /* read and written: half [rows * 6][576], at a multiple of 16 */
  int32_t slots; /* 1..=15360. places of the pool that all layers share */
  const void* cache; /* read: u8 [slots][4538368], at a multiple of 16 */
  int32_t width; /* 1..=384 */
  const void* pool; /* read: u8 [width][4538368], at a multiple of 16 */
} experts_bank_gate_t;
DOORS_CHECK(sizeof(experts_bank_gate_t) == 80, "layout");
DOORS_CHECK(offsetof(experts_bank_gate_t, pool) == 72, "layout");
int32_t experts_bank_gate(const experts_bank_gate_t* d, void* queue);

/* The second products of all, in bands of columns, and the weighted sum of every row */
typedef struct experts_bank_down_t {
  void* status; /* read and written: u32 [1], at a multiple of 4 */
  int32_t rows; /* 8..=33252 */
  void* hidden; /* written: half [rows][5120], at a multiple of 16. weighted routes, rounded before the shared expert */
  const void* ids; /* read: i32 [rows][6], at a multiple of 4 */
  const void* gains; /* read: f32 [rows][6], at a multiple of 4 */
  void* plan; /* read and written: u32 [5760][4], at a multiple of 16 */
  const void* order; /* read: u32 [rows][6], at a multiple of 16 */
  const void* mid; /* read: half [rows * 6][576], at a multiple of 16 */
  void* band; /* work space: half [rows * 6][256], at a multiple of 16 */
  int32_t slots; /* 1..=15360. places of the pool that all layers share */
  const void* cache; /* read: u8 [slots][4538368], at a multiple of 16 */
  int32_t width; /* 1..=384 */
  const void* pool; /* read: u8 [width][4538368], at a multiple of 16 */
  const void* selected; /* read: u32 [384], at a multiple of 4; may be missing */
} experts_bank_down_t;
DOORS_CHECK(sizeof(experts_bank_down_t) == 112, "layout");
DOORS_CHECK(offsetof(experts_bank_down_t, selected) == 104, "layout");
int32_t experts_bank_down(const experts_bank_down_t* d, void* queue);

/* The keeper takes over arrivals: up behind the first products, down behind the second ones */
typedef struct experts_bank_keep_t {
  void* status; /* read and written: u32 [1], at a multiple of 4 */
  int32_t half; /* 0..=1 */
  int32_t rows; /* 8..=33252 */
  const void* ids; /* read: i32 [rows][6], at a multiple of 4 */
  int32_t slots; /* 1..=15360. places of the pool that all layers share */
  void* places; /* read and written: i32 [384], at a multiple of 4 */
  void* cache; /* read and written: u8 [slots][4538368], at a multiple of 16 */
  void* history; /* read and written: u32 [384], at a multiple of 4 */
  int32_t width; /* 1..=384 */
  void* table; /* read and written: i32 [2312], at a multiple of 16 */
  const void* pool; /* read: u8 [width][4538368], at a multiple of 16 */
  const void* selected; /* read: u32 [384], at a multiple of 4; may be missing */
} experts_bank_keep_t;
DOORS_CHECK(sizeof(experts_bank_keep_t) == 88, "layout");
DOORS_CHECK(offsetof(experts_bank_keep_t, selected) == 80, "layout");
int32_t experts_bank_keep(const experts_bank_keep_t* d, void* queue);

/* Add the shared expert to the rounded routes and post the four quarters */
typedef struct experts_sweep_post_t {
  int32_t rows; /* 8..=4092 */
  int32_t rank; /* 0..=3 */
  int32_t cards; /* 4..=4 */
  int32_t stride; /* 16..=1073741824 */
  void* box0; /* read and written: u8 [256 + (6 * stride)], at a multiple of 16 */
  void* box1; /* read and written: u8 [256 + (6 * stride)], at a multiple of 16 */
  void* box2; /* read and written: u8 [256 + (6 * stride)], at a multiple of 16 */
  void* box3; /* read and written: u8 [256 + (6 * stride)], at a multiple of 16 */
  const void* routed; /* read: half [rows][5120], at a multiple of 16 */
  const void* shared; /* read: half [rows][5120], at a multiple of 16 */
  void* output; /* written: half [up(rows, 4) / 4][5120], at a multiple of 16 */
} experts_sweep_post_t;
DOORS_CHECK(sizeof(experts_sweep_post_t) == 72, "layout");
DOORS_CHECK(offsetof(experts_sweep_post_t, output) == 64, "layout");
int32_t experts_sweep_post(const experts_sweep_post_t* d, void* queue);

/* Ask the processor for misses while the card computes resident and shared experts */
typedef struct experts_host_six_t {
  void* status; /* read and written: u32 [1], at a multiple of 4. first fault in this rank's exchange header */
  int32_t rows; /* 1..=6 */
  const void* hidden; /* read: half [rows][5120], at a multiple of 16 */
  const void* router; /* read: u8 [384][5120][2], at a multiple of 16 */
  const void* bias; /* read: f32 [384], at a multiple of 16 */
  const void* sums; /* read: f32 [6][80][32], at a multiple of 16 */
  const void* half; /* read: u8 [1976832], at a multiple of 256 */
  void* pre; /* written: f32 [rows][4], at a multiple of 16 */
  void* mix; /* written: f32 [rows][20], at a multiple of 16 */
  const void* up; /* read: u8 [384][1152][2560], at a multiple of 8 */
  const void* up_scale; /* read: u64 [384][36][8][32], at a multiple of 8. twenty scales in a word: placed.cuh */
  const void* down; /* read: u8 [384][5120][288], at a multiple of 8 */
  const void* down_scale; /* read: u64 [384][160][32], at a multiple of 8 */
  const void* codes0; /* read: u8 [576][2560], at a multiple of 16. the shared expert's gate, then its up, in planes as attention.latent_query has them */
  const void* high0; /* read: u32 [576][160], at a multiple of 16 */
  const void* scale0; /* read: half [576][160][2], at a multiple of 16 */
  const void* codes1; /* read: u8 [576][2560], at a multiple of 16 */
  const void* high1; /* read: u32 [576][160], at a multiple of 16 */
  const void* scale1; /* read: half [576][160][2], at a multiple of 16 */
  const void* low; /* read: u32 [160][18][32][4], at a multiple of 16. its third matrix */
  const void* step; /* read: f32 [160][18][32][2], at a multiple of 8. step * 2^130, offset */
  const void* top; /* read: u32 [160][18][32], at a multiple of 4 */
  void* scores; /* written: f32 [5][6][384], at a multiple of 16. of a fifth of the places each */
  void* weights; /* written: f32 [rows][6], at a multiple of 4 */
  void* ids; /* written: i32 [rows][6], at a multiple of 4 */
  void* jobs; /* written: u32 [37][4], at a multiple of 16. the shared expert, then the chosen ones, ascending; how one is written: six.cu, Job */
  void* work; /* read and written: u32 [64], at a multiple of 4. zero before and after */
  void* middle; /* written: half [42][1152], at a multiple of 4. a route's 576 gates, then what they pass on, in the jobs' order; from 36 on the shared expert's rows */
  void* routes; /* written: half [rows * 6][5120], at a multiple of 4. not yet weighted */
  void* shared; /* written: half [rows][5120], at a multiple of 4 */
  int32_t slots; /* 1..=15360. places of the pool that all layers share */
  const void* places; /* read: i32 [384], at a multiple of 4. -1 selects the original quarter, otherwise a place of the pool */
  const void* cache; /* read: u8 [slots][4538368], at a multiple of 16. a place holds a quarter whole: up codes, up scales, down codes, down scales */
  int32_t layer; /* 0..=39 */
  int32_t rank; /* 0..=3 */
  void* mail; /* read and written: u32 [22020096], at a multiple of 16. each card writes its quarter of the rows there, the first one the routes and what its layer chose */
  const void* turn; /* read: u32 [1], at a multiple of 4. the round's own number */
  const void* shares; /* read: u8 [12], at a multiple of 16. by the kind of a layer (host.cuh, kind_of): so many quarters of a tile the cards compute for every expert without a place */
  void* asked; /* written: u32 [4], at a multiple of 16. for links.host_settle: a bit for each route without a result here, then one for each that the processor is asked */
} experts_host_six_t;
DOORS_CHECK(sizeof(experts_host_six_t) == 304, "layout");
DOORS_CHECK(offsetof(experts_host_six_t, asked) == 296, "layout");
int32_t experts_host_six(const experts_host_six_t* d, void* queue);

/* Send selected routes to the processor, one outstanding request per board */
typedef struct experts_host_post_t {
  void* status; /* read and written: u32 [1], at a multiple of 4 */
  int32_t rows; /* 1..=4092 */
  int32_t layer; /* 0..=39 */
  void* mail; /* read and written: u32 [22020096], at a multiple of 16 */
  void* selected; /* read and written: u32 [386], at a multiple of 4. first 384 flags indexed by expert, last two words reserved through host_sum */
  const void* hidden; /* read: half [rows][5120], at a multiple of 16 */
  const void* ids; /* read: i32 [rows][6], at a multiple of 4 */
  const void* gains; /* read: f32 [rows][6], at a multiple of 4 */
} experts_host_post_t;
DOORS_CHECK(sizeof(experts_host_post_t) == 56, "layout");
DOORS_CHECK(offsetof(experts_host_post_t, gains) == 48, "layout");
int32_t experts_host_post(const experts_host_post_t* d, void* queue);

/* Collect the weighted four-quarter sum once on the posting rank */
typedef struct experts_host_sum_t {
  void* status; /* read and written: u32 [1], at a multiple of 4 */
  int32_t rows; /* 1..=4092 */
  void* mail; /* read and written: u32 [22020096], at a multiple of 16 */
  const void* selected; /* read: u32 [386], at a multiple of 4 */
  const void* ids; /* read: i32 [rows][6], at a multiple of 4 */
  int32_t add; /* 0..=1. 0 for the sum alone, 1 to add into the shared expert */
  void* sum; /* read and written: half [rows][5120], at a multiple of 4 */
} experts_host_sum_t;
DOORS_CHECK(sizeof(experts_host_sum_t) == 56, "layout");
DOORS_CHECK(offsetof(experts_host_sum_t, sum) == 48, "layout");
int32_t experts_host_sum(const experts_host_sum_t* d, void* queue);

/* Four-part EXL3 experts for a read of 7 to 4,092 rows, writing or adding weighted partial sums */
typedef struct experts_exl3_read_t {
  void* status; /* read and written: u32 [1], at a multiple of 4 */
  int32_t rows; /* 7..=4092 */
  int32_t held; /* 1..=384 */
  int32_t words; /* 1..=536870912 */
  int32_t add; /* 0..=1. 0: write partial sums, 1: add into existing output (e.g. shared expert) */
  int32_t slots; /* 8448..=24552. max EXL3 route slots per wave that fit in scratch */
  const void* hidden; /* read: half [rows][5120], at a multiple of 16 */
  const void* ids; /* read: i32 [rows][6], at a multiple of 4 */
  const void* gains; /* read: f32 [rows][6], at a multiple of 4 */
  const void* local; /* read: i32 [384], at a multiple of 16 */
  const void* blocks; /* read: i32 [held], at a multiple of 16 */
  const void* bits; /* read: i32 [2][held], at a multiple of 16 */
  const void* off; /* read: u64 [3][held], at a multiple of 16 */
  const void* scales; /* read: half [3][held][5760], at a multiple of 16 */
  const void* tr; /* read: u32 [words], at a multiple of 16 */
  void* scratch; /* work space: u8 [524288 + (min((rows * 6), slots) * 21760)], at a multiple of 16 */
  void* output; /* read and written: half [rows][5120], at a multiple of 8 */
} experts_exl3_read_t;
DOORS_CHECK(sizeof(experts_exl3_read_t) == 120, "layout");
DOORS_CHECK(offsetof(experts_exl3_read_t, output) == 112, "layout");
int32_t experts_exl3_read(const experts_exl3_read_t* d, void* queue);

/* Read the resident native subset of a mixed layer by directory (EXL3 routes skipped by join) */
typedef struct experts_mixed_read_t {
  void* status; /* read and written: u32 [1], at a multiple of 4. first fault in this rank's exchange header */
  int32_t rows; /* 7..=4092 */
  const void* hidden; /* read: half [rows][5120], at a multiple of 16 */
  const void* ids; /* read: i32 [rows][6], at a multiple of 4 */
  void* plan; /* written: u32 [1153][4], at a multiple of 16 */
  void* order; /* written: u16 [rows][6], at a multiple of 16 */
  void* mid; /* written: half [rows * 6][576], at a multiple of 16 */
  void* output; /* written: half [rows * 6][5120], at a multiple of 8 */
  int32_t slots; /* 1..=384 */
  const void* places; /* read: i32 [384], at a multiple of 4. -1: expert lies in EXL3, otherwise slot in cache */
  const void* cache; /* read: u8 [slots][4538368], at a multiple of 16. resident native quarters in words.rs form */
} experts_mixed_read_t;
DOORS_CHECK(sizeof(experts_mixed_read_t) == 88, "layout");
DOORS_CHECK(offsetof(experts_mixed_read_t, cache) == 80, "layout");
int32_t experts_mixed_read(const experts_mixed_read_t* d, void* queue);

/* Six-row router, shared expert, resident native and four-part EXL3 experts in one crew of 160 blocks */
typedef struct experts_crew_six_t {
  void* status; /* read and written: u32 [1], at a multiple of 4. first fault in this rank's exchange header */
  int32_t rows; /* 1..=6 */
  const void* hidden; /* read: half [rows][5120], at a multiple of 16 */
  const void* router; /* read: u8 [384][5120][2], at a multiple of 16 */
  const void* bias; /* read: f32 [384], at a multiple of 16 */
  const void* sums; /* read: f32 [6][80][32], at a multiple of 16 */
  const void* half; /* read: u8 [1976832], at a multiple of 256 */
  void* pre; /* written: f32 [rows][4], at a multiple of 16 */
  void* mix; /* written: f32 [rows][20], at a multiple of 16 */
  const void* codes0; /* read: u8 [576][2560], at a multiple of 16. the shared expert's gate, then its up */
  const void* high0; /* read: u32 [576][160], at a multiple of 16 */
  const void* scale0; /* read: half [576][160][2], at a multiple of 16 */
  const void* codes1; /* read: u8 [576][2560], at a multiple of 16 */
  const void* high1; /* read: u32 [576][160], at a multiple of 16 */
  const void* scale1; /* read: half [576][160][2], at a multiple of 16 */
  const void* low; /* read: u32 [160][18][32][4], at a multiple of 16. its third matrix */
  const void* step; /* read: f32 [160][18][32][2], at a multiple of 8 */
  const void* top; /* read: u32 [160][18][32], at a multiple of 4 */
  void* scores; /* written: f32 [5][6][384], at a multiple of 16 */
  void* weights; /* written: f32 [rows][6], at a multiple of 4 */
  void* ids; /* written: i32 [rows][6], at a multiple of 4 */
  void* jobs; /* written: u32 [37][4], at a multiple of 16 */
  void* work; /* read and written: u32 [64], at a multiple of 4. zero before and after */
  void* middle; /* written: half [42][1152], at a multiple of 4 */
  void* routes; /* written: half [rows * 6][5120], at a multiple of 8. native and EXL3 routes written; missing routes untouched */
  void* shared; /* written: half [rows][5120], at a multiple of 4 */
  int32_t slots; /* 1..=384. resident native quarters of this layer */
  const void* places; /* read: i32 [384], at a multiple of 4. -1: expert lies in EXL3, otherwise slot in cache */
  const void* cache; /* read: u8 [slots][4538368], at a multiple of 16. resident native quarters in words.rs form */
  int32_t held; /* 1..=384. EXL3 experts held on this card */
  int32_t words; /* 1..=536870912 */
  const void* local; /* read: i32 [384], at a multiple of 16. -1: expert is native, otherwise slot in EXL3 bank */
  const void* blocks; /* read: i32 [held], at a multiple of 16 */
  const void* bits; /* read: i32 [2][held], at a multiple of 16 */
  const void* off; /* read: u64 [3][held], at a multiple of 16 */
  const void* scales; /* read: half [3][held][5760], at a multiple of 16 */
  const void* tr; /* read: u32 [words], at a multiple of 16 */
  void* scratch; /* work space: u8 [2048 + ((rows * 6) * 42240)], at a multiple of 16 */
} experts_crew_six_t;
DOORS_CHECK(sizeof(experts_crew_six_t) == 296, "layout");
DOORS_CHECK(offsetof(experts_crew_six_t, scratch) == 288, "layout");
int32_t experts_crew_six(const experts_crew_six_t* d, void* queue);

/* Eight-row router, shared expert, resident native and four-part EXL3 experts in one crew of 160 blocks */
typedef struct experts_crew_eight_t {
  void* status; /* read and written: u32 [1], at a multiple of 4. first fault in this rank's exchange header */
  int32_t rows; /* 1..=8 */
  const void* hidden; /* read: half [rows][5120], at a multiple of 16 */
  const void* router; /* read: u8 [384][5120][2], at a multiple of 16 */
  const void* bias; /* read: f32 [384], at a multiple of 16 */
  const void* sums; /* read: f32 [8][80][32], at a multiple of 16 */
  const void* half; /* read: u8 [1976832], at a multiple of 256 */
  void* pre; /* written: f32 [rows][4], at a multiple of 16 */
  void* mix; /* written: f32 [rows][20], at a multiple of 16 */
  const void* codes0; /* read: u8 [576][2560], at a multiple of 16. the shared expert's gate, then its up */
  const void* high0; /* read: u32 [576][160], at a multiple of 16 */
  const void* scale0; /* read: half [576][160][2], at a multiple of 16 */
  const void* codes1; /* read: u8 [576][2560], at a multiple of 16 */
  const void* high1; /* read: u32 [576][160], at a multiple of 16 */
  const void* scale1; /* read: half [576][160][2], at a multiple of 16 */
  const void* low; /* read: u32 [160][18][32][4], at a multiple of 16. its third matrix */
  const void* step; /* read: f32 [160][18][32][2], at a multiple of 8 */
  const void* top; /* read: u32 [160][18][32], at a multiple of 4 */
  void* scores; /* written: f32 [5][8][384], at a multiple of 16 */
  void* weights; /* written: f32 [rows][6], at a multiple of 4 */
  void* ids; /* written: i32 [rows][6], at a multiple of 4 */
  void* jobs; /* written: u32 [49][4], at a multiple of 16 */
  void* work; /* read and written: u32 [64], at a multiple of 4. zero before and after */
  void* middle; /* written: half [56][1152], at a multiple of 4 */
  void* routes; /* written: half [rows * 6][5120], at a multiple of 8. native and EXL3 routes written; missing routes untouched */
  void* shared; /* written: half [rows][5120], at a multiple of 4 */
  int32_t slots; /* 1..=384. resident native quarters of this layer */
  const void* places; /* read: i32 [384], at a multiple of 4. -1: expert lies in EXL3, otherwise slot in cache */
  const void* cache; /* read: u8 [slots][4538368], at a multiple of 16. resident native quarters in words.rs form */
  int32_t held; /* 1..=384. EXL3 experts held on this card */
  int32_t words; /* 1..=536870912 */
  const void* local; /* read: i32 [384], at a multiple of 16. -1: expert is native, otherwise slot in EXL3 bank */
  const void* blocks; /* read: i32 [held], at a multiple of 16 */
  const void* bits; /* read: i32 [2][held], at a multiple of 16 */
  const void* off; /* read: u64 [3][held], at a multiple of 16 */
  const void* scales; /* read: half [3][held][5760], at a multiple of 16 */
  const void* tr; /* read: u32 [words], at a multiple of 16 */
  void* scratch; /* work space: u8 [2048 + ((rows * 6) * 42240)], at a multiple of 16 */
} experts_crew_eight_t;
DOORS_CHECK(sizeof(experts_crew_eight_t) == 296, "layout");
DOORS_CHECK(offsetof(experts_crew_eight_t, scratch) == 288, "layout");
int32_t experts_crew_eight(const experts_crew_eight_t* d, void* queue);

#undef DOORS_CHECK
#ifdef __cplusplus
}
#endif
