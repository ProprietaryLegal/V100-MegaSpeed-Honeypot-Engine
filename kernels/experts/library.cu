// SPDX-License-Identifier: Apache-2.0
#include "../common/door.hpp"
#include "../include/experts_doors.h"

uint64_t experts_doors(void) { return EXPERTS_DOORS; }
int32_t experts_open(void*) { return honeypot::Kernels::bring("experts_open"); }
const char* experts_why(void) { return honeypot::why; }
