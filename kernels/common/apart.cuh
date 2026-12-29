// SPDX-License-Identifier: Apache-2.0
// Where the words lie that every unit reads at the same time.
//
// A slice of the second cache answers one sector of 32 bytes a cycle, and the next slice begins 256 bytes on. MEASURED on a V100: 80
// units that read the same 1920 bytes at once wait 1336 cycles for them. With a sector here and the next one 256 bytes on they wait
// 305, and one unit alone waits 250.
#pragma once

namespace honeypot {
constexpr int Sector = 8, Between = 64;  // words
__host__ __device__ constexpr int apart(int word) { return word / Sector * Between + word % Sector; }
}  // namespace honeypot
