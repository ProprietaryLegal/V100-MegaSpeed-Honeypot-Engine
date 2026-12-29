// SPDX-License-Identifier: Apache-2.0
// The C library since glibc 2.42 (Ubuntu 26.04) has rsqrt, sinpi and cospi of its own. CUDA 12.8 declares the three otherwise, and no kernel would compile.
// Every header of the C library asks this one what it may declare: here the answer to that group of functions is no. An older library has no such group.
#include_next <bits/libc-header-start.h>
#undef __GLIBC_USE_IEC_60559_FUNCS_EXT_C23
#define __GLIBC_USE_IEC_60559_FUNCS_EXT_C23 0
