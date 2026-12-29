// SPDX-License-Identifier: Apache-2.0
#include "../common/door.hpp"
#include "../include/multiply_doors.h"

uint64_t multiply_doors(void) { return MULTIPLY_DOORS; }
int32_t multiply_open(void*) { return honeypot::Kernels::bring("multiply_open"); }
const char* multiply_why(void) { return honeypot::why; }
