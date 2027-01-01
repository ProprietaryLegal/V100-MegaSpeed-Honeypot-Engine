// SPDX-License-Identifier: Apache-2.0
// Instantiate the resident mixed native read separately so flash_read.o and placed_read.o stay unchanged.
#define HONEYPOT_PLACED_READ
#define HONEYPOT_MIXED_READ
#include "flash_read.cu"
