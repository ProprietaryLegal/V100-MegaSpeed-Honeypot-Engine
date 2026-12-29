// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "take.cuh"

#include "../include/links_doors.h"

namespace honeypot::links {
// links_sandwich with a matrix behind it: joined.cu.
int32_t launch_joined(const char* door, const links_sandwich_t& d, void* queue);
}  // namespace honeypot::links
