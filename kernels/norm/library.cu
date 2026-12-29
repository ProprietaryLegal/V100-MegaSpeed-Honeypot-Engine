// SPDX-License-Identifier: Apache-2.0
#include "../common/door.hpp"
#include "../include/norm_doors.h"

uint64_t norm_doors(void) { return NORM_DOORS; }
int32_t norm_open(void*) { return honeypot::Kernels::bring("norm_open"); }
const char* norm_why(void) { return honeypot::why; }
