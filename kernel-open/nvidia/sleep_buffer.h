/* SPDX-License-Identifier: MIT */
#ifndef NV_RS_SLEEP_BUFFER_H
#define NV_RS_SLEEP_BUFFER_H

#include <linux/types.h>

struct nv_rs_pci;

/* System memory that a copy engine saves video memory to and restores it from: chunks of 2 MiB where the system has
 * them, else smaller ones. */
int nv_rs_sleep_buffer_alloc(struct nv_rs_pci *pci, u64 bytes, void **out);
void nv_rs_sleep_buffer_free(void *handle);
/* Keeps a buffer that the GPU may still use until nv_rs_sleep_buffer_free_abandoned(), once the GPU's DMA has stopped. The
 * caller of both holds the RM API node's lock. */
void nv_rs_sleep_buffer_abandon(void *handle, u32 gpu_id);
void nv_rs_sleep_buffer_free_abandoned(u32 gpu_id);
/* For a GPU that is given up without that: they go with its other memory (nv_rs_retain()), after a reset of the device. */
void nv_rs_sleep_buffer_retain_abandoned(u32 gpu_id);
/* The bus address and size of a chunk; 0 past the last one. */
u64 nv_rs_sleep_buffer_chunk(const void *handle, size_t index, u64 *dma);
/* The CPU address of the 4 KiB at `offset`; NULL past the end. May sleep. */
void *nv_rs_sleep_buffer_at(const void *handle, u64 offset);
/* Hands the buffer to the CPU (after the device wrote it) or to the device. */
void nv_rs_sleep_buffer_sync(void *handle, bool for_cpu);
/* Self-test: writes a pattern that depends on `seed` and the offset; counts the 64-bit words that differ from it. */
void nv_rs_sleep_buffer_fill(void *handle, u64 seed);
u64 nv_rs_sleep_buffer_mismatches(const void *handle, u64 seed);

#endif
