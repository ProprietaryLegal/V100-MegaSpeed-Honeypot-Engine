// SPDX-License-Identifier: Apache-2.0
#include "../common/door.hpp"
#include "../include/head_doors.h"

uint64_t head_doors(void) { return HEAD_DOORS; }
int32_t head_open(void*) { return honeypot::Kernels::bring("head_open"); }
const char* head_why(void) { return honeypot::why; }
