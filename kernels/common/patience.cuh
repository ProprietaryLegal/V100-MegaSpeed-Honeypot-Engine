// SPDX-License-Identifier: Apache-2.0
// How long a card looks for another card's word before it says who did not write it. One number for all kernels.
//
// The card that is waited for is as a rule sound, and it is its thread on the host that comes late: the others are in the middle of an order of which it still puts its part
// in line. The system holds a thread up while other programs want all processors or a lot of memory. MEASURED, 2026-12-29, beside programs that took a large part of it: 1 MiB of fresh
// memory after 0.1 to 7.4 s, for two minutes on end; with a tenth of a second here an engine ended. A card that is broken says so itself, at once. A thread that
// was held up tells the log (crates/runner/src/beat.rs): notes that the cards wrote of long waits made Qwen4's rounds 0.4 to 0.8 % slower (MEASURED).
#pragma once

#ifndef PATIENCE  // where somebody is not to come at all, in a test, it is less: MORE=-DPATIENCE=100000000ull kernels/build.sh
#define PATIENCE 5'000'000'000ull
#endif

namespace honeypot::links {
constexpr unsigned long long Patience = PATIENCE;  // ns
}
