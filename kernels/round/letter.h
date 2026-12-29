/* SPDX-License-Identifier: Apache-2.0
 *
 * What the host tells a card in front of a round lies in many places of the card. One launch brings all of it there: a copy of the driver for each piece costs the
 * host up to 3 us, and the card stands still meanwhile. What the card says behind a round comes the same way: a copy engine begins some microseconds late.
 */
#ifndef HONEYPOT_ROUND_LETTER_H
#define HONEYPOT_ROUND_LETTER_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ROUND_PIECES 160 /* so many in one launch at most */

typedef struct {
  uint32_t* to; /* the card's own memory, or the host's that it can reach */
  const uint32_t* from;
  uint32_t words; /* of four bytes, at least one */
} round_piece_t;

/* Puts 1 to ROUND_PIECES pieces in line on `queue`. None may write where another reads or writes: the card does them side by side. 0, or round_why() says why not. */
int32_t round_letter(const round_piece_t* pieces, int32_t count, void* queue);

#ifdef __cplusplus
}
#endif
#endif
