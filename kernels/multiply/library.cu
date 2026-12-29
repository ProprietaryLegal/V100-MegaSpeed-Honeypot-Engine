// SPDX-License-Identifier: Apache-2.0
#include "../common/door.hpp"
#include "../include/multiply_doors.h"

uint64_t multiply_doors(void) { return MULTIPLY_DOORS; }
namespace honeypot { int open_products(void* queue); }

int32_t multiply_open(void* queue) {
  if (int rc = honeypot::Kernels::bring("multiply_open")) return rc;
  return honeypot::open_products(queue);
}
const char* multiply_why(void) { return honeypot::why; }
