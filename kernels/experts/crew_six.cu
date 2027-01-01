// SPDX-License-Identifier: Apache-2.0
// Instantiate the fused native + EXL3 round crew separately so six.o, placed_six.o and host.o stay unchanged.
#define HONEYPOT_KEEP_SIX
#define HONEYPOT_CREW_SIX
#include "six.cu"
