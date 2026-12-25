/* SPDX-License-Identifier: MIT */
/*
 * HMM (615-H step H3a): the kernel facilities the pageable-fault service needs, after OGKM 615.71.09
 * kernel-open/nvidia-uvm/uvm_hmm.c and uvm_va_space_mm.c, for the fault worker's pass over deferred pageable faults
 * (uvm_node.c, H3b-3); reports/hmm-rea/README.md sections 11 and 12.
 *
 * Lock rules (section 11.3): none of these is called with the RM API node lock or nv_rs_uvm_lock held, except
 * nv_rs_hmm_read_retry and the dma helpers, which take nothing that touches the mm. The invalidate callback takes
 * only nv_rs_hmm_mutex, which nobody holds while touching user memory or the mmap_lock.
 */
#ifndef NV_RS_HMM_ADAPTER_H
#define NV_RS_HMM_ADAPTER_H

#include <linux/types.h>

struct mm_struct;
struct nv_rs_hmm_notifier;

/* uvm_va_space_mm_register's __mmu_notifier_register(NULL, mm) (uvm_va_space_mm.c:199-213): lets
 * mmu_interval_notifier_insert run later under the mmap_lock held for read. Takes the mmap_lock for write. */
int nv_rs_hmm_register_mm(struct mm_struct *mm);
/* The same without sleeping on the mmap_lock (returns -EBUSY when it is held): the fault worker may run while a
 * CPU invalidation callback holds the mmap_lock and GPU teardown waits for the worker to stop. */
int nv_rs_hmm_register_mm_try(struct mm_struct *mm);

/* hmm_va_block_find_create's mmu_interval_notifier_insert over [start, start + length) (uvm_hmm.c:667-673); cookie is
 * handed to the invalidate path. Caller holds the mmap_lock for read, after nv_rs_hmm_register_mm. */
int nv_rs_hmm_notifier_insert(struct mm_struct *mm, u64 start, u64 length, u64 cookie,
                              struct nv_rs_hmm_notifier **out);

/* mmu_interval_notifier_remove: waits for a running invalidate, so no lock the invalidate takes may be held. */
void nv_rs_hmm_notifier_remove(struct nv_rs_hmm_notifier *notifier);

/* uvm_hmm_vma_is_valid (uvm_hmm.c:573-589) for addr: 0 with the VMA's bounds and whether it is writable and VM_IO or
 * VM_PFNMAP, -EFAULT when stock would cancel. Caller holds the mmap_lock for read. */
int nv_rs_hmm_vma_check(struct mm_struct *mm, u64 addr, u64 *vm_start, u64 *vm_end, bool *writable,
                        bool *io_pfnmap);

/* uvm_is_valid_vma_range (uvm_policy.c:40-58 [OGKM 615]): VMAs cover [start, start + length) without a hole. Caller
 * holds the mmap_lock for read. */
bool nv_rs_hmm_vma_range_valid(struct mm_struct *mm, u64 start, u64 length);

/* UVM_MIGRATE to the CPU over pageable memory (uvm_hmm_migrate_ranges, uvm_hmm.c:3464-3510 [OGKM 615]), a VMA at a
 * time: -EFAULT at an address hmm_va_block_find_create refuses (uvm_hmm_vma_is_valid), else the pages made resident on
 * the CPU, a device-private page brought back to system memory by its migrate_to_ram and a page resident nowhere
 * faulted in (uvm_hmm_va_block_migrate_locked's CPU destination, uvm_hmm.c:3319-3462, and hmm_make_resident_cpu:
 * write access on a VM_WRITE VMA, a VM_IO or VM_PFNMAP VMA populated for write). The pages are populated as
 * uvm_populate_pageable_vma does it, so an error is that function's errno where stock's hmm_range_fault would give
 * -EFAULT. Caller holds the mmap_lock for read and none of the driver's locks: a migrate_to_ram takes them. */
int nv_rs_hmm_make_resident_cpu(struct mm_struct *mm, u64 start, u64 length);

/* The VMA half of hmm_va_block_find_create's refusal (uvm_hmm_vma_is_valid, uvm_hmm.c:573-589 [OGKM 615]) over
 * [start, start + length) without populating a page: -EFAULT at the first address nv_rs_hmm_make_resident_cpu would
 * refuse, else 0. For a GPU destination whose pages move at their GPU fault (stock divergence SD-172). Caller holds
 * the mmap_lock for read. */
int nv_rs_hmm_vma_eligible_range(struct mm_struct *mm, u64 start, u64 length);

/* hmm_make_resident_cpu's hmm_range_fault (uvm_hmm.c:2479-2541) over npages pages from start, write access when
 * write: pfns[] receives the HMM pfns, *seq the notifier sequence to check with nv_rs_hmm_read_retry before the pages
 * are used. -EBUSY means a concurrent invalidation: retry. Caller holds the mmap_lock for read. */
int nv_rs_hmm_range_fault(struct nv_rs_hmm_notifier *notifier, u64 start, u64 npages, bool write, u64 *pfns,
                          unsigned long *seq);

/* mmu_interval_read_retry under nv_rs_hmm_mutex: true when an invalidation ran since nv_rs_hmm_range_fault. */
bool nv_rs_hmm_read_retry(struct nv_rs_hmm_notifier *notifier, unsigned long seq);

/* The mutex the invalidate callback holds; hold it from nv_rs_hmm_read_retry until the GPU mapping is written. */
void nv_rs_hmm_lock(void);
void nv_rs_hmm_unlock(void);

/* The page hmm_range_fault returned may be written through (HMM_PFN_WRITE). */
bool nv_rs_hmm_pfn_writable(u64 hmm_pfn);
void nv_rs_hmm_pfn_get(u64 hmm_pfn);
void nv_rs_hmm_pfn_put(u64 hmm_pfn);

/* The GPU's DMA address of the page behind an HMM pfn, and its release. No page reference is taken: the mapping is
 * valid until the notifier's invalidation, which unmaps it (uvm_hmm.c: struct page pointers dropped there). */
u64 nv_rs_hmm_dma_map(u32 gpu_id, u64 hmm_pfn, void **dev_out);
void nv_rs_hmm_dma_unmap(void *dev, u64 dma);
/* HMM H4a: a GPU's device-private pages over `size` bytes of video memory (uvm_devmem.c) */
struct nv_rs_hmm_devmem;
int nv_rs_hmm_devmem_get(u32 gpu_id, u64 size, struct nv_rs_hmm_devmem **out);
void nv_rs_hmm_devmem_put(struct nv_rs_hmm_devmem *devmem);
u64 nv_rs_hmm_devmem_pfn(const struct nv_rs_hmm_devmem *devmem, u64 offset);
const void *nv_rs_hmm_devmem_owner_id(void);
void nv_rs_hmm_devmem_exit(void);
/* the device's GPU went: its video memory is not used again (set under the RM API node lock) */
void nv_rs_hmm_devmem_set_dead(struct nv_rs_hmm_devmem *devmem);
bool nv_rs_hmm_devmem_dead(const struct nv_rs_hmm_devmem *devmem);
bool nv_rs_hmm_devmem_has_roots(struct nv_rs_hmm_devmem *devmem);
/* HMM H4b: the device's video memory in 2 MiB roots, handed out a page at a time; a root's record comes first, so
 * that adding the root cannot fail for want of memory once its video memory is allocated */
struct nv_rs_hmm_root;
struct nv_rs_hmm_root *nv_rs_hmm_root_alloc(void);
void nv_rs_hmm_root_free(struct nv_rs_hmm_root *root);
int nv_rs_hmm_devmem_add_root(struct nv_rs_hmm_devmem *devmem, struct nv_rs_hmm_root *root, u64 offset, u32 handle);
int nv_rs_hmm_devmem_alloc_page(struct nv_rs_hmm_devmem *devmem, u64 *offset);
void nv_rs_hmm_devmem_free_page(struct nv_rs_hmm_devmem *devmem, u64 offset);
bool nv_rs_hmm_devmem_take_empty_root(struct nv_rs_hmm_devmem *devmem, u64 *offset, u32 *handle);
/* HMM H4c: one page's migration to a GPU (uvm_hmm_va_block_service_locked); the caller holds mmap_lock from setup to
 * finalize */
#define NV_RS_HMM_MIGRATE_NONE 0
#define NV_RS_HMM_MIGRATE_COPY 1
#define NV_RS_HMM_MIGRATE_SAME 2
struct nv_rs_hmm_migration;
bool nv_rs_hmm_must_use_sysmem(struct mm_struct *mm, u64 addr);
struct nv_rs_hmm_migration *nv_rs_hmm_migration_alloc(void);
void nv_rs_hmm_migration_free(struct nv_rs_hmm_migration *m);
int nv_rs_hmm_migrate_setup(struct nv_rs_hmm_migration *m, const struct nv_rs_hmm_devmem *devmem, struct mm_struct *mm,
                            u64 addr, const void *block);
u64 nv_rs_hmm_migrate_src_dma(const struct nv_rs_hmm_migration *m, u32 gpu_id, void **dev_out);
void nv_rs_hmm_migrate_dst(struct nv_rs_hmm_migration *m, struct nv_rs_hmm_devmem *devmem, u64 offset);
bool nv_rs_hmm_migrate_commit(struct nv_rs_hmm_migration *m);
void nv_rs_hmm_migrate_finalize(struct nv_rs_hmm_migration *m);
u64 nv_rs_hmm_migrate_same_offset(const struct nv_rs_hmm_migration *m, const struct nv_rs_hmm_devmem *devmem);
u64 nv_rs_hmm_devmem_hmm_pfn(const struct nv_rs_hmm_devmem *devmem, u64 offset);
/* HMM H4d: the device page's block (its GPU PTE), the link dropped when the block goes, and a migration's destination
 * given back when it does not reach migrate_vma_pages */
void nv_rs_hmm_devmem_set_block(struct nv_rs_hmm_devmem *devmem, u64 offset, void *block);
void nv_rs_hmm_pfn_unlink(u64 hmm_pfn, void *block);
void nv_rs_hmm_migrate_drop_dst(struct nv_rs_hmm_migration *m);
/* a copy nv_rs_uvm_hmm_copy could not see complete (-ETIMEDOUT): its system page stays referenced and DMA-mapped, and
 * its destination device page allocated, until the GPU's DMA is confirmed stopped (nv_rs_hmm_kept_release); under the
 * RM API node lock */
void nv_rs_hmm_migrate_keep(struct nv_rs_hmm_migration *m, u32 gpu_id, void *dev, u64 dma);
/* the records nv_rs_hmm_migrate_keep takes, reserved before the copy is submitted (false: not submitted) */
bool nv_rs_hmm_migrate_reserve_keep(struct nv_rs_hmm_migration *m);
void nv_rs_hmm_kept_release(u32 gpu_id);
/* HMM H4e: every used device page that `evictable` takes (with nv_rs_hmm_lock held) goes back to system memory; how
 * many could not now. `rm_locked`: the caller holds the RM API node lock */
u32 nv_rs_hmm_devmem_evict(struct nv_rs_hmm_devmem *devmem, bool (*evictable)(void *block, u64 hmm_pfn, void *ctx),
                           void *ctx, bool rm_locked);
/* Rust (uvm_node.rs): a 2 MiB root out of the RM video allocator, and its release; caller holds the RM API node lock */
int nv_rs_uvm_hmm_vram_root_alloc(u32 gpu_id, u64 *offset, u32 *handle);
void nv_rs_uvm_hmm_vram_root_free(u32 gpu_id, u32 handle);
/* the roots of gpu_id stay reserved: its DMA is quarantined (under the RM API node lock) */
bool nv_rs_uvm_hmm_vram_roots_held(u32 gpu_id);
/* Rust (uvm_node.rs): one page copy, or a zero fill of a video page, on the GPU's UVM kernel channel, waited for;
 * video memory by offset when the flag is set, else system memory by DMA address; caller holds the RM API node lock.
 * -ETIMEDOUT: the push was submitted but not seen to complete, so the GPU may still access both pages */
int nv_rs_uvm_hmm_copy(u32 gpu_id, u64 dst, bool dst_video, u64 src, bool src_video, u64 size);
int nv_rs_uvm_hmm_zero(u32 gpu_id, u64 offset, u64 size);

#endif
