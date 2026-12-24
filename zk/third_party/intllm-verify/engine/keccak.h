#pragma once
#include <stddef.h>
#include <stdint.h>
#pragma GCC visibility push(protected) /* see engine.c */
void kk_hash(const uint8_t *in, size_t len, uint8_t *out32);
/* n messages of equal length at base + i*stride -> n digests */
void kk_many(const uint8_t *base, size_t stride, size_t len, size_t n, uint8_t *out, int par);
/* 8 messages (or fewer) in rows of `stride` bytes that the caller owns up to the next multiple of 136: padded in place */
void kk_rows8(uint8_t *base, size_t stride, size_t len, size_t n, uint8_t *out);
#pragma GCC visibility pop
