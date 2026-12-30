// SPDX-License-Identifier: Apache-2.0
// Instantiate the same round separately. Even unused handoff fields in
// RoutedDown changed register allocation in the resident kernel on sm_70.
#define HONEYPOT_KEEP_SIX
#include "six.cu"
