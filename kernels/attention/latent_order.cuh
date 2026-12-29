// SPDX-License-Identifier: Apache-2.0
// PLI Labs, engine 4784adc3, v41place/place.cu. Changed for Honeypot.
#pragma once
#include <cstdint>

// One byte per piece, little endian: third + 4 * fourth. The first pair
// commutes. Reject malformed orders before the first device load.
inline bool latent_order(const uint32_t (&words)[12], uint8_t (&code)[48]) {
  for (int i = 0; i < 48; ++i) {
    const unsigned b = (words[i / 4] >> (8 * (i % 4))) & 255;
    const int third = b & 3, fourth = b >> 2;
    if (fourth > 3 || third == fourth) return false;
    int one = 0;
    while (one == third || one == fourth) ++one;
    code[i] = static_cast<uint8_t>(one | (6 - one - third - fourth) << 2 | third << 4 | fourth << 6);
  }
  return true;
}
