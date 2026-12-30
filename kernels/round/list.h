/* SPDX-License-Identifier: Apache-2.0
 *
 * A walk is several launches in one program: its blocks stay on the card and go through a list of steps. This is how the list is made.
 */
#ifndef HONEYPOT_ROUND_LIST_H
#define HONEYPOT_ROUND_LIST_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Whose struct a launch has: the door's, with addresses of the card. */
enum round_kind {
  ROUND_SPLIT = 1, /* multiply_split_t */
  ROUND_PLAIN,     /* multiply_plain_t */
  ROUND_SILU,      /* multiply_silu_t */
  ROUND_WINDOW,    /* attention_round_window_t */
  ROUND_ALL,       /* attention_round_all_t */
  ROUND_SANDWICH,  /* norm_sandwich_t */
  ROUND_TAP,       /* draft_tap_t */
  ROUND_ATTEND,    /* links_attend_t */
  ROUND_SHARED,    /* links_sandwich_t */
  ROUND_WINDOWS,   /* attention_rounds_window_t */
  ROUND_ALLS,      /* attention_rounds_all_t */
  ROUND_INLET,     /* links_inlet_t: with this and the next two a walk goes through the drafter's layers, and through nothing else */
  ROUND_BACK,      /* links_look_t */
  ROUND_OUTLET,    /* links_outlet_t */
  ROUND_TWELVE_ROWS,   /* multiply_twelve_rows_t */
  ROUND_TWELVE_SPLIT,  /* multiply_twelve_split_t */
  ROUND_TWELVE_SILU,   /* multiply_twelve_silu_t */
  ROUND_TWELVE_SHARED, /* links_twelve_t */
  ROUND_EIGHT,         /* attention_round_eight_t */
  ROUND_EIGHTS,        /* attention_rounds_eight_t */
  ROUND_ATTEND_EIGHT   /* links_attend_eight_t */
};

typedef struct {
  int32_t kind;
  const void* door;
} round_launch_t;

enum round_rows {
  ROUND_ONE,     /* the attention is that of one chat */
  ROUND_SEVERAL, /* of several chats */
  ROUND_DRAFTS   /* the layers are the drafter's, for one chat or several */
};

#define ROUND_STEP_BYTES 192
#define ROUND_COUNTS 256 /* u32 of the card's memory that a walk counts in: zero before the first one, and every walk leaves them zero */

typedef struct {
  int32_t launches; /* so many, from the first on, are in this walk; 0: none, and round_why() says why not the first */
  int32_t steps;    /* so many of ROUND_STEP_BYTES each were written */
  int32_t heads;    /* of Q; 0 if no attention is among them */
  int32_t cards;    /* that share the model, 1, 2 or 4 */
  int32_t several;  /* whose rows they are: ROUND_ONE, ROUND_SEVERAL or ROUND_DRAFTS */
  int32_t rows;     /* the program's: for up to 8 or for up to 16 */
} round_list_t;

/* Joins launches that follow each other in one queue: takes as many as one walk can, from the first on, and writes its steps into `list`, which has room for
 * `room` of them (four times `count` is always enough). It is for the host; round_walk takes the address where the runner puts a copy on the card. The
 * numbers that come out are those of the launches one by one, to the last bit. */
round_list_t round_list(const round_launch_t* launches, int32_t count, void* list, int32_t room);

#ifdef __cplusplus
}
#endif
#endif
