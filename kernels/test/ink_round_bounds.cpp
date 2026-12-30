// SPDX-License-Identifier: Apache-2.0
// Only the processor sees a damaged header. Check the live word range
// against the actual number of slots and places in a recording.
#include "../common/ink_round.cuh"

static_assert(ink::fits(1, 38, 8, 2, 4096));
static_assert(ink::fits(0, 4096, 0, 1, 4096));
static_assert(ink::fits(0, 4088, 8, 1, 4096));
static_assert(ink::fits(0, 4094, 8, 1, 8192));
static_assert(!ink::fits(0, 4094, 8, 1, 4096));
static_assert(!ink::fits(1, 38, 8, 1, 4096));
static_assert(!ink::fits(-1, 38, 8, 2, 4096));
static_assert(!ink::fits(0, -1, 8, 2, 4096));
static_assert(!ink::fits(0, 38, 9, 2, 4096));
static_assert(!ink::fits(0, 38, -1, 2, 4096));
static_assert(!ink::fits(0, INT32_MAX, 8, 2, 4096));
