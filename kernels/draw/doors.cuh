// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../common/door.hpp"
#include "../include/draw_doors.h"
#include <cmath>

namespace honeypot::draw {

template <class Door>
bool dimensions(const Door* d) {
  return d && d->rows >= 1 && d->rows <= 160 && d->words >= 1 && d->words <= 524288 &&
         d->columns >= 1 && d->columns <= 524288 && d->scores;
}

template <class Door>
bool local(const Door* d) {
  return dimensions(d) && d->first >= 0 && d->first < 524288;
}

template <class Door>
bool gathered(const Door* d) {
  return d && d->rows >= 1 && d->rows <= 160 && d->words >= 1 && d->words <= 524288 &&
         d->columns >= 1 && d->columns <= 524288 && d->parts >= 1 && d->parts <= 4 &&
         d->parts * d->columns >= d->words && d->dice && d->drawn;
}

}  // namespace honeypot::draw
