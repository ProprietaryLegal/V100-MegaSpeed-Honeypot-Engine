// SPDX-License-Identifier: Apache-2.0
#include "../common/door.hpp"
#include "../include/state_doors.h"

uint64_t state_doors(void) { return STATE_DOORS; }
int32_t state_open(void*) { return honeypot::Kernels::bring("state_open"); }
const char* state_why(void) { return honeypot::why; }
