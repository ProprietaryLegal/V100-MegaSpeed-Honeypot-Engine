// SPDX-License-Identifier: Apache-2.0
/* When each card of a program was at work, by the card's own clock. CUDA loads this library into any program that is started with
 * CUDA_INJECTION64_PATH=<this file>; the program itself is not changed. One line a piece of work goes to the file named by CARDS_OUT:
 * the card, what it was (round: a recorded one; launch, copy, fill), when it began and when it ended, in nanoseconds of CLOCK_MONOTONIC.
 * cc -O2 -shared -fPIC -I$CUDA/include cards.c -o cards.so -L$CUDA/lib64 -lcupti -Wl,-rpath,$CUDA/lib64 */
#include <cupti.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { BUFFER = 1 << 20, EVERY_MS = 200 };
static FILE* out;

static void check(CUptiResult result, const char* what) {
  const char* why = "?";
  if (result == CUPTI_SUCCESS) return;
  cuptiGetResultString(result, &why);
  fprintf(stderr, "cards: %s: %s\n", what, why);
  exit(1);
}

static uint64_t CUPTIAPI host_clock(void) {
  struct timespec now;
  clock_gettime(CLOCK_MONOTONIC, &now);
  return (uint64_t)now.tv_sec * 1000000000u + (uint64_t)now.tv_nsec;
}

static void CUPTIAPI wanted(uint8_t** buffer, size_t* bytes, size_t* records) {
  *buffer = aligned_alloc(8, BUFFER);
  *bytes = *buffer ? BUFFER : 0;
  *records = 0;
}

static void line(const char* what, uint32_t card, uint64_t begin, uint64_t end) {
  if (!begin || !end) fprintf(out, "timeless %s\n", what);
  else fprintf(out, "%u %s %llu %llu\n", card, what, (unsigned long long)begin, (unsigned long long)end);
}

static void CUPTIAPI filled(CUcontext context, uint32_t stream, uint8_t* buffer, size_t bytes, size_t valid) {
  CUpti_Activity* one = NULL;
  size_t lost = 0;
  (void)bytes;
  while (cuptiActivityGetNextRecord(buffer, valid, &one) == CUPTI_SUCCESS) {
    if (one->kind == CUPTI_ACTIVITY_KIND_GRAPH_TRACE) {
      const CUpti_ActivityGraphTrace2* g = (const CUpti_ActivityGraphTrace2*)one;
      line("round", g->deviceId, g->start, g->end);
    } else if (one->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) {
      const CUpti_ActivityKernel9* k = (const CUpti_ActivityKernel9*)one;
      line("launch", k->deviceId, k->start, k->end);
    } else if (one->kind == CUPTI_ACTIVITY_KIND_MEMCPY) {
      const CUpti_ActivityMemcpy6* m = (const CUpti_ActivityMemcpy6*)one;
      line("copy", m->deviceId, m->start, m->end);
    } else if (one->kind == CUPTI_ACTIVITY_KIND_MEMSET) {
      const CUpti_ActivityMemset4* m = (const CUpti_ActivityMemset4*)one;
      line("fill", m->deviceId, m->start, m->end);
    }
  }
  if (cuptiActivityGetNumDroppedRecords(context, stream, &lost) == CUPTI_SUCCESS && lost) fprintf(out, "lost %zu\n", lost);
  fflush(out);
  free(buffer);
}

static void last(void) { cuptiActivityFlushAll(1); }

/* CUPTI's own flush gives out only what is full, some ten seconds late. This one gives out whatever is complete. */
static void* often(void* nothing) {
  const struct timespec rest = {0, EVERY_MS * 1000000};
  while (nanosleep(&rest, NULL) == 0) check(cuptiActivityFlushAll(0), "the flush");
  return nothing;
}

/* The name is CUDA's. */
int InitializeInjection(void) {
  const char* path = getenv("CARDS_OUT");
  if (!path || !(out = fopen(path, "w"))) {
    fprintf(stderr, "cards: CARDS_OUT names no file that can be written\n");
    exit(1);
  }
  check(cuptiActivityRegisterTimestampCallback(host_clock), "the clock");
  check(cuptiActivityRegisterCallbacks(wanted, filled), "the buffers");
  /* As one piece each, a recorded round costs nothing to look at; but on some cards the driver has no time for it. Then every launch of it is looked at. */
  if (!getenv("CARDS_LAUNCHES")) check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_GRAPH_TRACE), "recorded rounds");
  check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL), "launches");
  check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMCPY), "copies");
  check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMSET), "fills");
  atexit(last);
  pthread_t thread;
  if (pthread_create(&thread, NULL, often, NULL)) {
    fprintf(stderr, "cards: no thread for the flush\n");
    exit(1);
  }
  return 1;
}
