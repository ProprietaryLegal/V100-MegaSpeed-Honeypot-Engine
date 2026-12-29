// SPDX-License-Identifier: Apache-2.0
#include "../common/door.hpp"
#include "../include/attention_doors.h"

uint64_t attention_doors(void) { return ATTENTION_DOORS; }
int32_t attention_open(void*) { return honeypot::Kernels::bring("attention_open"); }
const char* attention_why(void) { return honeypot::why; }
