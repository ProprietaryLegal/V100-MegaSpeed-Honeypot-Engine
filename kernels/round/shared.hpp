// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "step.cuh"

namespace honeypot::walk {
// round_walk for a card that shares the model with one or three others: shared.cu.
int32_t walk_shared(const char* door, const Walk& w, int heads, int cards, bool several, int rows, void* queue);
// The same for the drafter's layers: draft.cu.
int32_t walk_draft(const char* door, const Walk& w, int cards, int rows, void* queue);
}  // namespace honeypot::walk
