// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "step.cuh"
#include "../include/attention_doors.h"
#include "../include/experts_doors.h"
#include "../include/head_doors.h"
#include "../include/links_doors.h"
#include "../links/mail.cuh"
#include "../include/multiply_doors.h"
#include "../include/state_doors.h"

// Same host ABI and storage as round_list. These numbers and their program
// are private to the Qwen door.
extern "C" round_list_t round_qwen_list(const round_launch_t*, int32_t, void*, int32_t);

namespace honeypot::qwen {
using walk::Blocks;
using walk::Here;
using walk::Step;

enum class Door { Project = 1, Mix, AddMix, Delta, Direct, Skinny, Shared, Inject, Indexed, Head, Expand, Lexical,
                  DeltaProject, DeltaPart, IndexedProject, IndexedPart, Out, Receive, SplitRoute, Send, SplitLexical, PeerBest,
                  PlaneDelta, PlaneIndex, PlaneOut, M8, ReceiveM8, Scan, Pick, Limit };
enum class Op {
  Project = 64, Mix, AddMix, Prepare, Verify, Norm, Route, Winners, Collect, Gate, Down,
  Combine, SharedGate, SharedAdd, Inject, Cache, Score, Select, Attend, Head, Shortlist, Best, Expand, Unpack, LexProject, LexGate, Convolve,
  DeltaProject, IndexedProject, Out, Receive, SplitRoute, Send, SplitLexical, PeerBest,
  PlaneDelta, PlaneIndex, PlaneOut, M8, ReceiveM8, Scan, Pick, Rescore, Limit
};

constexpr int Shards = 20;
static_assert(Shards * 8 == Blocks && 3 * walk::Apart + Blocks <= ROUND_COUNTS);

// Only unpack needs both the lexical features and the mail. The full
// lexical descriptor plus a mail would not fit in one step.
struct Routed {
  experts_qwen_send_t send;
  const float* partial;
  float* output;
};
struct LexReceive {
  links::Mail mail;
  const float* gains;
  const void* features;
  void* wide;
  void* scratch;
  float scale;
};
struct Router {
  experts_direct_t d;
  float* scores;
};
struct Combine {
  const float* partial;
  float* routed;
  void* middle;
};
}  // namespace honeypot::qwen
