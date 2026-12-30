// SPDX-License-Identifier: Apache-2.0
#include "../common/door.hpp"
#include "../include/draft_doors.h"

uint64_t draft_doors(void) { return DRAFT_DOORS; }
int32_t draft_open(void*) { return honeypot::Kernels::bring("draft_open"); }
const char* draft_why(void) { return honeypot::why; }
