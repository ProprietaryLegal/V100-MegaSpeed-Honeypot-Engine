// SPDX-License-Identifier: Apache-2.0
#include "../common/door.hpp"
#include "../include/round_doors.h"

uint64_t round_doors(void) { return ROUND_DOORS; }
int32_t round_open(void*) { return honeypot::Kernels::bring("round_open"); }
const char* round_why(void) { return honeypot::why; }
