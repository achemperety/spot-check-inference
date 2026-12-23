// Memory freed by one stage is taken by the next one while it is still in the cache, and is never returned to the kernel in between:
// fresh pages would cost the prover a fifth of its time.
#pragma once
#include <cstddef>
#include <cstdlib>
#include <new>
#include <malloc.h>
struct HeapSetup { HeapSetup() { mallopt(M_MMAP_MAX, 0); mallopt(M_TRIM_THRESHOLD, 2147483647); mallopt(M_TOP_PAD, 1 << 26); } };
static const HeapSetup heap_setup;
template <class T> T *big_alloc(size_t n) { T *p = (T *)aligned_alloc(64, (n * sizeof(T) + 63) & ~(size_t)63); if (!p) throw std::bad_alloc(); return p; }
static inline void big_free(void *p) { free(p); }
