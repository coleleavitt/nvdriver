// SPDX-License-Identifier: MIT
/*
 * HMM (615-H step H3a), see hmm_adapter.h. After OGKM 615.71.09 kernel-open/nvidia-uvm/uvm_hmm.c and
 * uvm_va_space_mm.c; used by the fault worker's pass for deferred pageable faults (uvm_node.c, H3b-3).
 */
#include <linux/build_bug.h>
#include <linux/device.h>
#include <linux/dma-mapping.h>
#include <linux/errno.h>
#include <linux/mm.h>
#include <linux/mutex.h>
#include <linux/sched.h>
#include <linux/slab.h>
#include <linux/types.h>
#if IS_ENABLED(CONFIG_HMM_MIRROR) && IS_ENABLED(CONFIG_MMU_NOTIFIER)
#include <linux/hmm.h>
#include <linux/mmu_notifier.h>
#include <linux/userfaultfd_k.h>
#endif

#include "hmm_adapter.h"
#include "uvm_node.h"

void *nv_rs_uvm_dev_get(u32 gpu_id);

static DEFINE_MUTEX(nv_rs_hmm_mutex);

void nv_rs_hmm_lock(void)
{
    mutex_lock(&nv_rs_hmm_mutex);
}

void nv_rs_hmm_unlock(void)
{
    mutex_unlock(&nv_rs_hmm_mutex);
}

bool nv_rs_hmm_vma_range_valid(struct mm_struct *mm, u64 start, u64 length)
{
    const u64 end = start + length;
    struct vm_area_struct *vma;

    if (!mm)
        return false;
    vma = find_vma_intersection(mm, (unsigned long)start, (unsigned long)end);
    while (vma && vma->vm_start <= start) {
        if (vma->vm_end >= end)
            return true;
        start = vma->vm_end;
        vma = find_vma_intersection(mm, (unsigned long)start, (unsigned long)end);
    }
    return false;
}

#if IS_ENABLED(CONFIG_HMM_MIRROR) && IS_ENABLED(CONFIG_MMU_NOTIFIER)

/* hmm_pfns are unsigned long in the kernel; the Rust side hands u64 arrays. */
static_assert(sizeof(unsigned long) == sizeof(u64));

struct nv_rs_hmm_notifier {
    struct mmu_interval_notifier mni;
    u64 cookie;
};

/*
 * hmm_invalidate (uvm_hmm.c:416-517): soft-dirty and release events need nothing (a full-range MMU_NOTIFY_UNMAP
 * follows the release in exit_mmap); a non-blockable range (only the OOM reaper) is refused; otherwise the sequence is
 * advanced under the mutex the mapping side holds, so a pending nv_rs_hmm_range_fault result is retried, and the GPU's
 * PTEs in the range are cleared and its TLB invalidated (nv_rs_uvm_hmm_invalidate, uvm_node.c).
 */
static bool nv_rs_hmm_invalidate(struct mmu_interval_notifier *mni, const struct mmu_notifier_range *range,
                                 unsigned long cur_seq)
{
    if (range->event == MMU_NOTIFY_SOFT_DIRTY || range->event == MMU_NOTIFY_RELEASE)
        return true;
    /* The driver's own migrations do not invalidate its mappings (stock hmm_invalidate, uvm_hmm.c:447-449, 615.71.09):
     * the migration updates them itself (nv_rs_uvm_hmm_retire_others). Stock relies on the one va_block lock every
     * GPU's fault on the address takes; here each GPU has its own block, so the sequence still advances: a
     * nv_rs_hmm_range_fault result another block got before the page moved is retried rather than mapped (its system
     * page is released once the move completes). Never called with nv_rs_hmm_mutex held: the migrations start
     * without it. NULL owner (no device-private support) never matches a range's owner. */
    if ((range->event == MMU_NOTIFY_MIGRATE || range->event == MMU_NOTIFY_EXCLUSIVE) &&
        nv_rs_hmm_devmem_owner_id() && range->owner == nv_rs_hmm_devmem_owner_id()) {
        mutex_lock(&nv_rs_hmm_mutex);
        mmu_interval_set_seq(mni, cur_seq);
        mutex_unlock(&nv_rs_hmm_mutex);
        return true;
    }
    if (!mmu_notifier_range_blockable(range))
        return false;
    mutex_lock(&nv_rs_hmm_mutex);
    mmu_interval_set_seq(mni, cur_seq);
    /* the GPU stops mapping the range before the callback returns (H3c) */
    nv_rs_uvm_hmm_invalidate(container_of(mni, struct nv_rs_hmm_notifier, mni)->cookie, range->start, range->end);
    mutex_unlock(&nv_rs_hmm_mutex);
    return true;
}

static const struct mmu_interval_notifier_ops nv_rs_hmm_notifier_ops = {
    .invalidate = nv_rs_hmm_invalidate,
};

int nv_rs_hmm_register_mm(struct mm_struct *mm)
{
    int ret;

    if (!mm)
        return -EINVAL;
    mmap_write_lock(mm);
    ret = __mmu_notifier_register(NULL, mm);
    mmap_write_unlock(mm);
    return ret;
}

int nv_rs_hmm_register_mm_try(struct mm_struct *mm)
{
    int ret;

    if (!mm)
        return -EINVAL;
    if (!down_write_trylock(&mm->mmap_lock))
        return -EBUSY;
    ret = __mmu_notifier_register(NULL, mm);
    mmap_write_unlock(mm);
    return ret;
}

int nv_rs_hmm_notifier_insert(struct mm_struct *mm, u64 start, u64 length, u64 cookie,
                              struct nv_rs_hmm_notifier **out)
{
    struct nv_rs_hmm_notifier *notifier;
    int ret;

    if (!mm || !out || !length)
        return -EINVAL;
    notifier = kzalloc(sizeof(*notifier), GFP_KERNEL);
    if (!notifier)
        return -ENOMEM;
    notifier->cookie = cookie;
    ret = mmu_interval_notifier_insert(&notifier->mni, mm, (unsigned long)start, (unsigned long)length,
                                       &nv_rs_hmm_notifier_ops);
    if (ret) {
        kfree(notifier);
        return ret;
    }
    *out = notifier;
    return 0;
}

void nv_rs_hmm_notifier_remove(struct nv_rs_hmm_notifier *notifier)
{
    if (!notifier)
        return;
    mmu_interval_notifier_remove(&notifier->mni);
    kfree(notifier);
}

int nv_rs_hmm_vma_check(struct mm_struct *mm, u64 addr, u64 *vm_start, u64 *vm_end, bool *writable,
                        bool *io_pfnmap)
{
    struct vm_area_struct *vma;

    if (!mm)
        return -EINVAL;
    vma = find_vma(mm, (unsigned long)addr);
    /* uvm_hmm_vma_is_valid with allow_unreadable_vma false: no userfaultfd, not a UVM mapping, readable */
    if (!vma || addr < vma->vm_start || userfaultfd_armed(vma) || nv_rs_uvm_vma_is_managed(vma) ||
        !(vma->vm_flags & VM_READ))
        return -EFAULT;
    if (vm_start)
        *vm_start = vma->vm_start;
    if (vm_end)
        *vm_end = vma->vm_end;
    if (writable)
        *writable = !!(vma->vm_flags & VM_WRITE);
    if (io_pfnmap)
        *io_pfnmap = !!(vma->vm_flags & (VM_IO | VM_PFNMAP));
    return 0;
}

#if defined(NV_RS_GUP_REMOTE_HAS_VMAS)
#define nv_rs_get_user_pages_remote(mm, start, n, flags, pages) \
    get_user_pages_remote(mm, start, n, flags, pages, NULL, NULL)
#else
#define nv_rs_get_user_pages_remote(mm, start, n, flags, pages) \
    get_user_pages_remote(mm, start, n, flags, pages, NULL)
#endif

/* uvm_populate_pageable.c's handle_fault (:49-70 [OGKM 615]): each page faulted as a remote access */
static int nv_rs_hmm_handle_fault(struct vm_area_struct *vma, u64 start, u64 end, bool write)
{
    unsigned int flags = FAULT_FLAG_REMOTE | (write ? FAULT_FLAG_WRITE : 0);
    u64 addr;

    for (addr = start; addr < end; addr += PAGE_SIZE) {
        vm_fault_t ret = handle_mm_fault(vma, (unsigned long)addr, flags, NULL);

        if (ret & VM_FAULT_ERROR)
            return vm_fault_to_errno(ret, flags);
        cond_resched();
    }
    return 0;
}

/* uvm_populate_pageable_vma (uvm_populate_pageable.c:92-157 [OGKM 615]) over [start, end), inside one VMA: two rounds
 * of handle_fault, then get_user_pages_remote over the range unless the VMA is VM_IO or VM_PFNMAP (should_use_gup with
 * UVM_POPULATE_PAGEABLE_FLAG_ALLOW_SPECIAL); fewer pages than asked is -ENOMEM. Stock passes no page array; here the
 * pages are taken a batch at a time and put again, which faults the same pages. */
static int nv_rs_hmm_populate_vma(struct vm_area_struct *vma, u64 start, u64 end, bool write, bool special)
{
    struct page *pages[16];
    int err;

    err = nv_rs_hmm_handle_fault(vma, start, end, write);
    if (!err)
        err = nv_rs_hmm_handle_fault(vma, start, end, write);
    if (err || special)
        return err;
    while (start < end) {
        unsigned long n = min_t(u64, ARRAY_SIZE(pages), (end - start) >> PAGE_SHIFT);
        long got = nv_rs_get_user_pages_remote(vma->vm_mm, (unsigned long)start, n, write ? FOLL_WRITE : 0, pages);
        long i;

        if (got < 0)
            return (int)got;
        for (i = 0; i < got; i++)
            put_page(pages[i]);
        if ((unsigned long)got < n)
            return -ENOMEM;
        start += (u64)got << PAGE_SHIFT;
        cond_resched();
    }
    return 0;
}

/* [start, start + length) a VMA at a time: each checked as uvm_hmm_vma_is_valid does, and populated when populate */
static int nv_rs_hmm_vma_walk(struct mm_struct *mm, u64 start, u64 length, bool populate)
{
    const u64 end = start + length;
    u64 addr = start;

    while (addr < end) {
        u64 vm_start = 0, vm_end = 0, stop;
        bool writable = false, special = false;
        struct vm_area_struct *vma;
        int err;

        err = nv_rs_hmm_vma_check(mm, addr, &vm_start, &vm_end, &writable, &special);
        if (err)
            return err;
        vma = find_vma(mm, (unsigned long)addr);
        stop = min(end, vm_end);
        /* hmm_make_resident_cpu: write access on a VM_WRITE VMA; a VM_IO or VM_PFNMAP one is populated for write */
        err = populate ? nv_rs_hmm_populate_vma(vma, addr, stop, writable || special, special) : 0;
        if (err)
            return err;
        addr = stop;
    }
    return 0;
}

int nv_rs_hmm_make_resident_cpu(struct mm_struct *mm, u64 start, u64 length)
{
    return nv_rs_hmm_vma_walk(mm, start, length, true);
}

int nv_rs_hmm_vma_eligible_range(struct mm_struct *mm, u64 start, u64 length)
{
    return nv_rs_hmm_vma_walk(mm, start, length, false);
}

int nv_rs_hmm_range_fault(struct nv_rs_hmm_notifier *notifier, u64 start, u64 npages, bool write, u64 *pfns,
                          unsigned long *seq)
{
    struct hmm_range range = {
        .notifier = notifier ? &notifier->mni : NULL,
        .start = (unsigned long)start,
        .end = (unsigned long)(start + npages * PAGE_SIZE),
        .hmm_pfns = (unsigned long *)pfns,
        /* stock asks for write access when the fault is a write or the VMA is writable; the caller decides */
        .default_flags = HMM_PFN_REQ_FAULT | (write ? HMM_PFN_REQ_WRITE : 0),
        .pfn_flags_mask = 0,
        /* device-private pages are H4 (dev_private_owner = &g_uvm_global in stock) */
        .dev_private_owner = NULL,
    };
    int ret;

    if (!notifier || !pfns || !seq || !npages || (start & ~PAGE_MASK))
        return -EINVAL;
    range.notifier_seq = mmu_interval_read_begin(&notifier->mni);
    ret = hmm_range_fault(&range);
    if (ret)
        return ret;
    *seq = range.notifier_seq;
    return 0;
}

bool nv_rs_hmm_read_retry(struct nv_rs_hmm_notifier *notifier, unsigned long seq)
{
    return !notifier || mmu_interval_read_retry(&notifier->mni, seq);
}

bool nv_rs_hmm_pfn_writable(u64 hmm_pfn)
{
    return (hmm_pfn & HMM_PFN_VALID) && (hmm_pfn & HMM_PFN_WRITE);
}

/* A reference on the page of `hmm_pfn`, so it is not freed or reused while the GPU may still translate to it (its
 * PTE or TLB entry could not be retired); dropped with nv_rs_hmm_pfn_put once it is. */
void nv_rs_hmm_pfn_get(u64 hmm_pfn)
{
    if (hmm_pfn & HMM_PFN_VALID)
        get_page(hmm_pfn_to_page((unsigned long)hmm_pfn));
}

void nv_rs_hmm_pfn_put(u64 hmm_pfn)
{
    if (hmm_pfn & HMM_PFN_VALID)
        put_page(hmm_pfn_to_page((unsigned long)hmm_pfn));
}

u64 nv_rs_hmm_dma_map(u32 gpu_id, u64 hmm_pfn, void **dev_out)
{
    struct device *dev;
    struct page *page;
    dma_addr_t dma;

    if (!dev_out || !(hmm_pfn & HMM_PFN_VALID))
        return 0;
    *dev_out = NULL;
    dev = nv_rs_uvm_dev_get(gpu_id);
    if (!dev)
        return 0;
    page = hmm_pfn_to_page((unsigned long)hmm_pfn);
    /* the GPU writes the page itself and nothing syncs it for the CPU: a page swiotlb would bounce is not mapped (the
     * page-table pages follow the same rule, nv_rs_uvm_alloc_pt_page_for_dev) */
    if (!nv_rs_uvm_dma_maps_directly(dev, (u64)page_to_phys(page))) {
        put_device(dev);
        return 0;
    }
    dma = dma_map_page(dev, page, 0, PAGE_SIZE, DMA_BIDIRECTIONAL);
    if (dma_mapping_error(dev, dma)) {
        put_device(dev);
        return 0;
    }
    *dev_out = dev;
    return (u64)dma;
}

void nv_rs_hmm_dma_unmap(void *dev_ptr, u64 dma)
{
    struct device *dev = dev_ptr;

    if (!dev)
        return;
    dma_unmap_page(dev, (dma_addr_t)dma, PAGE_SIZE, DMA_BIDIRECTIONAL);
    put_device(dev);
}

#else /* no HMM mirror or MMU notifiers: UVM_IS_CONFIG_HMM() is false and pageable access stays off */

struct nv_rs_hmm_notifier {
    u64 cookie;
};

int nv_rs_hmm_register_mm(struct mm_struct *mm)
{
    return -EOPNOTSUPP;
}

int nv_rs_hmm_register_mm_try(struct mm_struct *mm)
{
    (void)mm;
    return -EOPNOTSUPP;
}

int nv_rs_hmm_notifier_insert(struct mm_struct *mm, u64 start, u64 length, u64 cookie,
                              struct nv_rs_hmm_notifier **out)
{
    return -EOPNOTSUPP;
}

void nv_rs_hmm_notifier_remove(struct nv_rs_hmm_notifier *notifier)
{
}

int nv_rs_hmm_vma_check(struct mm_struct *mm, u64 addr, u64 *vm_start, u64 *vm_end, bool *writable,
                        bool *io_pfnmap)
{
    return -EOPNOTSUPP;
}

int nv_rs_hmm_make_resident_cpu(struct mm_struct *mm, u64 start, u64 length)
{
    return -EOPNOTSUPP;
}

int nv_rs_hmm_vma_eligible_range(struct mm_struct *mm, u64 start, u64 length)
{
    return -EOPNOTSUPP;
}

int nv_rs_hmm_range_fault(struct nv_rs_hmm_notifier *notifier, u64 start, u64 npages, bool write, u64 *pfns,
                          unsigned long *seq)
{
    return -EOPNOTSUPP;
}

bool nv_rs_hmm_read_retry(struct nv_rs_hmm_notifier *notifier, unsigned long seq)
{
    return true;
}

bool nv_rs_hmm_pfn_writable(u64 hmm_pfn)
{
    return false;
}

void nv_rs_hmm_pfn_get(u64 hmm_pfn)
{
}

void nv_rs_hmm_pfn_put(u64 hmm_pfn)
{
}

u64 nv_rs_hmm_dma_map(u32 gpu_id, u64 hmm_pfn, void **dev_out)
{
    return 0;
}

void nv_rs_hmm_dma_unmap(void *dev_ptr, u64 dma)
{
}

#endif

#if IS_ENABLED(CONFIG_HMM_MIRROR) && IS_ENABLED(CONFIG_MMU_NOTIFIER) && IS_ENABLED(CONFIG_DEVICE_PRIVATE) && \
    defined(NV_RS_HAVE_MIGRATE_DEVICE_RANGE) && !(defined(CONFIG_ARM64) && !defined(DIRECT_MAP_PHYSMEM_END))
/*
 * HMM H4a: the device-private pages of a GPU's video memory (uvm_devmem.c:192-268, 615.71.09). One
 * MEMORY_DEVICE_PRIVATE pagemap per GPU over its allocatable video memory; a GPU page's PFN is
 * (range.start + video offset) >> PAGE_SHIFT. A range a GPU gave back is kept for the next GPU that needs the same
 * size (devmem_reuse_pagemap, uvm_devmem_deinit) and goes at module unload (uvm_devmem_exit, :562-573).
 * UVM_CAN_USE_DEVICE_PRIVATE_MEMREMAP_PAGES() (uvm_linux.h:110-119) is false on arm64 without DIRECT_MAP_PHYSMEM_END,
 * and UVM_IS_CONFIG_HMM() (uvm_linux.h:89-93) needs migrate_device_range (6.1).
 */
#include <linux/bitmap.h>
#include <linux/fs.h>
#include <linux/highmem.h>
#include <linux/hugetlb.h>
#include <linux/ioport.h>
#include <linux/memremap.h>
#include <linux/migrate.h>
#include <linux/module.h>
#include <linux/rmap.h>
#include <linux/spinlock.h>

#if !defined(NV_RS_HAVE_PAGE_PGMAP)
/* uvm_linux.h:272-276 */
static inline struct dev_pagemap *page_pgmap(const struct page *page)
{
    return page->pgmap;
}
#endif

/* A 2 MiB root of video memory (UVM_CHUNK_SIZE_MAX) split into device pages: stock's PMM takes root chunks from the
 * PMA and hands HMM PAGE_SIZE user chunks (fill_dst_pfn, uvm_hmm.c:2137). `handle` names the root's RM memory object
 * for nv_rs_uvm_hmm_vram_root_free. */
#define NV_RS_HMM_ROOT_BYTES (2ull << 20)
#define NV_RS_HMM_ROOT_PAGES (NV_RS_HMM_ROOT_BYTES >> PAGE_SHIFT)
struct nv_rs_hmm_root {
    struct list_head link;
    u64 offset;
    u32 handle;
    u32 used;
    DECLARE_BITMAP(pages, NV_RS_HMM_ROOT_PAGES);
};

struct nv_rs_hmm_devmem {
    struct list_head link;
    struct dev_pagemap pagemap;
    u64 size;
    /* the GPU the range serves now (set by nv_rs_hmm_devmem_get) */
    u32 gpu_id;
    /* that GPU went (nv_rs_hmm_devmem_set_dead, under the RM API node lock): its video memory is not copied, mapped or
     * added to again, so a GPU later bound at the same gpu_id never reaches it through a page of this range */
    bool dead;
    /* the roots and their pages; page_free runs in any context, so a spinlock and no RM API lock */
    spinlock_t lock;
    struct list_head roots;
};

/* the pgmap owner, as stock's &g_uvm_global: migrate_vma's pgmap_owner and the MMU_NOTIFY_MIGRATE filter */
static char nv_rs_hmm_devmem_owner;
static DEFINE_MUTEX(nv_rs_hmm_devmem_mutex);
static LIST_HEAD(nv_rs_hmm_devmem_unused);

/* devmem_page_free: the page's video memory goes back to its root (the root itself only through
 * nv_rs_hmm_devmem_take_empty_root, under the RM API lock), and the page's pin of the module goes
 * (nv_rs_hmm_migrate_dst). */
static void nv_rs_hmm_devmem_free(struct page *page)
{
    struct nv_rs_hmm_devmem *devmem = container_of(page_pgmap(page), struct nv_rs_hmm_devmem, pagemap);

    page->zone_device_data = NULL;
    nv_rs_hmm_devmem_free_page(devmem, PFN_PHYS(page_to_pfn(page)) - devmem->pagemap.range.start);
    module_put(THIS_MODULE);
}

#if defined(NV_RS_PAGEMAP_OPS_HAS_FOLIO_FREE)
static void nv_rs_hmm_devmem_folio_free(struct folio *folio)
{
    nv_rs_hmm_devmem_free(&folio->page);
}
#else
static void nv_rs_hmm_devmem_page_free(struct page *page)
{
    nv_rs_hmm_devmem_free(page);
}
#endif

extern int nv_rs_rmapi_node_trylock(void);
extern void nv_rs_rmapi_node_unlock(void);

/* A copy nv_rs_uvm_hmm_copy submitted but could not see complete (-ETIMEDOUT: the push went to the GPU, its semaphore
 * never came): the GPU may still read or write its system page, so the page keeps a reference and its DMA mapping
 * until that GPU's DMA is confirmed stopped (nv_rs_hmm_kept_release, from nv_rs_uvm_hmm_gpu_quiesced). Without the
 * confirmation they are never released: a leak, never a reuse. The channel takes no further push after a timeout
 * (uvm_kchan broken), so no later copy of this GPU instance reads or writes video memory the late one may touch. */
struct nv_rs_hmm_kept {
    struct list_head link;
    u32 gpu_id;
    /* referenced by the record, or NULL (the zero page) */
    struct page *page;
    void *dev;
    u64 dma;
};
static LIST_HEAD(nv_rs_hmm_kept_list);
static DEFINE_SPINLOCK(nv_rs_hmm_kept_lock);

/* A record for a copy that may not be confirmed, allocated before the copy is submitted: a copy is not submitted
 * without one, so a page the GPU may still read or write is always released once it stops (nv_rs_hmm_kept_release),
 * never kept for good for want of memory. NULL without memory. Sleeps. */
static struct nv_rs_hmm_kept *nv_rs_hmm_keep_reserve(void)
{
    return kmalloc(sizeof(struct nv_rs_hmm_kept), GFP_KERNEL);
}

/* `page`'s reference (the caller's), and `dma` on `dev`, pass to the reserved record `k`. Called under the RM API node
 * lock, which GPU teardown holds while it confirms the GPU stopped (nv_rs_uvm_hmm_gpu_quiesced): the record is in the
 * list before that release can run. */
static void nv_rs_hmm_keep_record(struct nv_rs_hmm_kept *k, u32 gpu_id, struct page *page, void *dev, u64 dma)
{
    k->gpu_id = gpu_id;
    k->page = page;
    k->dev = dev;
    k->dma = dma;
    spin_lock(&nv_rs_hmm_kept_lock);
    list_add_tail(&k->link, &nv_rs_hmm_kept_list);
    spin_unlock(&nv_rs_hmm_kept_lock);
}

static void nv_rs_hmm_keep(struct nv_rs_hmm_kept *k, u32 gpu_id, struct page *page, void *dev, u64 dma)
{
    pr_warn_ratelimited("nvidia_rs: UVM: HMM: copy on GPU %x not confirmed; page kept until it stops\n", gpu_id);
    nv_rs_hmm_keep_record(k, gpu_id, page, dev, dma);
}

/* `gpu_id`'s DMA is confirmed stopped (nv_rs_uvm_hmm_gpu_quiesced): the pages its unconfirmed copies kept go. */
void nv_rs_hmm_kept_release(u32 gpu_id)
{
    struct nv_rs_hmm_kept *k, *next;
    LIST_HEAD(gone);

    spin_lock(&nv_rs_hmm_kept_lock);
    list_for_each_entry_safe(k, next, &nv_rs_hmm_kept_list, link) {
        if (k->gpu_id == gpu_id)
            list_move_tail(&k->link, &gone);
    }
    spin_unlock(&nv_rs_hmm_kept_lock);
    list_for_each_entry_safe(k, next, &gone, link) {
        list_del(&k->link);
        if (k->dma)
            nv_rs_hmm_dma_unmap(k->dev, k->dma);
        if (k->page)
            put_page(k->page);
        kfree(k);
    }
}

/* Whether a record of a copy never confirmed keeps `page` (its reference keeps the kernel from moving it). */
static bool nv_rs_hmm_page_kept(struct page *page)
{
    struct nv_rs_hmm_kept *k;
    bool kept = false;

    spin_lock(&nv_rs_hmm_kept_lock);
    list_for_each_entry(k, &nv_rs_hmm_kept_list, link) {
        if (k->page == page) {
            kept = true;
            break;
        }
    }
    spin_unlock(&nv_rs_hmm_kept_lock);
    return kept;
}

/* One attempt at retiring the GPU PTE of the device page `page` at `addr` (nv_rs_uvm_hmm_cpu_fault_retire, for the
 * block the page's zone_device_data names): true once none is left and its TLB invalidate is confirmed. */
static bool nv_rs_hmm_cpu_fault_retire(struct page *page, unsigned long addr)
{
    void *block;
    bool retired;

    mutex_lock(&nv_rs_hmm_mutex);
    block = page->zone_device_data;
    retired = !block || nv_rs_uvm_hmm_cpu_fault_retire(block, addr);
    mutex_unlock(&nv_rs_hmm_mutex);
    return retired;
}

/* devmem_fault -> uvm_va_space_cpu_fault_hmm -> hmm_block_cpu_fault_locked (uvm_hmm.c:2735-2838, 615.71.09): the CPU
 * touched a device page, which goes back to a new system page (alloc_page, uvm_hmm.c:236-242): migrate_vma_setup with
 * the faulting page, the GPU's PTE of the page retired and its TLB invalidate confirmed (the block the page's
 * zone_device_data names, nv_rs_uvm_hmm_cpu_fault_retire) before the copy from video memory, as stock's
 * uvm_va_block_make_resident_copy unmaps every mapped processor before it copies (uvm_va_block.c, 615.71.09), so no GPU
 * write after the copy is lost; then migrate_vma_pages and migrate_vma_finalize, which frees the device page. A retire
 * that is not confirmed leaves the device page where it is (held) and the fault comes again (VM_FAULT_NOPAGE); that
 * hold's reference would keep migrate_vma_setup from isolating the page (migrate_vma_check_page), so a fault retires
 * first, before the setup, and again once the setup isolated the page. A page a copy never confirmed keeps
 * (nv_rs_hmm_keep) is not moved until its GPU stops: the access fails (VM_FAULT_SIGBUS) rather than fault again.
 * mmap_lock is held and the RM API lock comes before it, so that lock is only tried: busy is stock's
 * NV_ERR_BUSY_RETRY, VM_FAULT_NOPAGE, and the fault comes again. A failed copy is VM_FAULT_SIGBUS, as stock's
 * devmem_fault for an error of the fault service (uvm_devmem.c:176-185); one the GPU may still complete keeps the new
 * page and the device page it reads (nv_rs_hmm_keep). A page whose GPU went before it could move back
 * (nv_rs_uvm_hmm_gpu_evict) comes back zeroed, as stock's eviction leaves a page whose copy failed
 * (uvm_hmm_pmm_gpu_evict_pfn, uvm_hmm.c:243-248). */
static vm_fault_t nv_rs_hmm_devmem_migrate_to_ram(struct vm_fault *vmf)
{
    struct nv_rs_hmm_devmem *devmem = container_of(page_pgmap(vmf->page), struct nv_rs_hmm_devmem, pagemap);
    u64 offset = PFN_PHYS(page_to_pfn(vmf->page)) - devmem->pagemap.range.start;
    unsigned long addr = vmf->address & PAGE_MASK;
    unsigned long src = 0, dst = 0;
    struct migrate_vma args = {
        .vma = vmf->vma,
        .start = addr,
        .end = addr + PAGE_SIZE,
        .src = &src,
        .dst = &dst,
        .flags = MIGRATE_VMA_SELECT_DEVICE_PRIVATE | MIGRATE_VMA_SELECT_DEVICE_COHERENT,
        .pgmap_owner = &nv_rs_hmm_devmem_owner,
        .fault_page = vmf->page,
    };
    struct nv_rs_hmm_kept *kept = NULL, *kept_src = NULL;
    struct page *dpage;
    vm_fault_t ret = 0;
    void *dev = NULL;
    u64 dma = 0;
    int err;

    /* the invalidation of our own migration is skipped by the notifier (the owner filter): the GPU side of the page
     * goes here, before the copy reads it. Not for a GPU that went: its PTEs were retired when it went
     * (nv_rs_uvm_hmm_gpu_evict) and it is not copied from; a GPU that goes meanwhile fails the retire, and the fault
     * that comes again finds it gone. Before the setup, so that a confirmed retire drops an earlier attempt's hold. */
    if (!nv_rs_hmm_devmem_dead(devmem) && !nv_rs_hmm_cpu_fault_retire(vmf->page, addr))
        return VM_FAULT_NOPAGE;
    if (migrate_vma_setup(&args))
        return VM_FAULT_SIGBUS;
    if (!(src & MIGRATE_PFN_MIGRATE)) {
        /* another fault or a migration moved it already, or a copy the GPU may still complete keeps it */
        if (nv_rs_hmm_page_kept(vmf->page))
            ret = VM_FAULT_SIGBUS;
        goto finalize;
    }
    /* isolated now: no GPU maps it from here on, unless one did since the retire above */
    if (!nv_rs_hmm_devmem_dead(devmem) && !nv_rs_hmm_cpu_fault_retire(vmf->page, addr)) {
        ret = VM_FAULT_NOPAGE;
        goto finalize;
    }
    dpage = alloc_page(GFP_HIGHUSER_MOVABLE);
    if (!dpage) {
        ret = VM_FAULT_OOM;
        goto finalize;
    }
    lock_page(dpage);
    dst = migrate_pfn(page_to_pfn(dpage));
    if (nv_rs_hmm_devmem_dead(devmem)) {
        clear_highpage(dpage);
        goto move;
    }
    /* no copy is submitted without the records that keep both pages if it is not confirmed */
    kept = nv_rs_hmm_keep_reserve();
    kept_src = nv_rs_hmm_keep_reserve();
    if (!kept || !kept_src) {
        ret = VM_FAULT_OOM;
        goto drop;
    }
    dma = nv_rs_hmm_dma_map(devmem->gpu_id, (u64)(page_to_pfn(dpage) | HMM_PFN_VALID), &dev);
    if (!dma) {
        ret = VM_FAULT_SIGBUS;
        goto drop;
    }
    if (!nv_rs_rmapi_node_trylock()) {
        ret = VM_FAULT_NOPAGE;
        goto unmap;
    }
    /* the GPU went since the check above: not copied from (its gpu_id may name another GPU by now) */
    if (nv_rs_hmm_devmem_dead(devmem)) {
        nv_rs_rmapi_node_unlock();
        nv_rs_hmm_dma_unmap(dev, dma);
        dma = 0;
        clear_highpage(dpage);
        goto move;
    }
    err = nv_rs_uvm_hmm_copy(devmem->gpu_id, dma, false, offset, true, PAGE_SIZE);
    if (err == -ETIMEDOUT) {
        /* the GPU may still write the new page and read the device page: the new one stays referenced and mapped, and
         * is not installed, and the device page referenced, so that its video memory is not handed out again (kept
         * before the RM API lock goes, so that a teardown taking it next releases them) */
        unlock_page(dpage);
        nv_rs_hmm_keep(kept, devmem->gpu_id, dpage, dev, dma);
        get_page(vmf->page);
        nv_rs_hmm_keep_record(kept_src, devmem->gpu_id, vmf->page, NULL, 0);
        kept = kept_src = NULL;
        nv_rs_rmapi_node_unlock();
        dst = 0;
        ret = VM_FAULT_SIGBUS;
        goto finalize;
    }
    nv_rs_rmapi_node_unlock();
    if (err) {
        ret = VM_FAULT_SIGBUS;
        goto unmap;
    }
move:
    migrate_vma_pages(&args);
    if (dma)
        nv_rs_hmm_dma_unmap(dev, dma);
    goto finalize;
unmap:
    nv_rs_hmm_dma_unmap(dev, dma);
drop:
    /* nothing copied: migrate_vma_finalize must not install the page */
    unlock_page(dpage);
    put_page(dpage);
    dst = 0;
finalize:
    kfree(kept);
    kfree(kept_src);
    migrate_vma_finalize(&args);
    return ret;
}

static const struct dev_pagemap_ops nv_rs_hmm_devmem_ops = {
#if defined(NV_RS_PAGEMAP_OPS_HAS_FOLIO_FREE)
    .folio_free = nv_rs_hmm_devmem_folio_free,
#else
    .page_free = nv_rs_hmm_devmem_page_free,
#endif
    .migrate_to_ram = nv_rs_hmm_devmem_migrate_to_ram,
};

/* devmem_reuse_pagemap / devmem_alloc_pagemap: a kept range of this size, else a new one, for `gpu_id`. Sleeps; call it
 * without nv_rs_hmm_lock or the UVM and RM API locks. */
int nv_rs_hmm_devmem_get(u32 gpu_id, u64 size, struct nv_rs_hmm_devmem **out)
{
    struct nv_rs_hmm_devmem *devmem;
    struct resource *res;
    void *ptr;

    if (!out || !size || (size & ~PAGE_MASK))
        return -EINVAL;
    mutex_lock(&nv_rs_hmm_devmem_mutex);
    list_for_each_entry(devmem, &nv_rs_hmm_devmem_unused, link) {
        if (devmem->size == size) {
            list_del_init(&devmem->link);
            devmem->gpu_id = gpu_id;
            devmem->dead = false;
            mutex_unlock(&nv_rs_hmm_devmem_mutex);
            *out = devmem;
            return 0;
        }
    }
    mutex_unlock(&nv_rs_hmm_devmem_mutex);

    res = request_free_mem_region(&iomem_resource, size, "nvidia-rs-hmm");
    if (IS_ERR(res))
        return PTR_ERR(res);
    devmem = kzalloc(sizeof(*devmem), GFP_KERNEL);
    if (!devmem) {
        release_mem_region(res->start, resource_size(res));
        return -ENOMEM;
    }
    INIT_LIST_HEAD(&devmem->link);
    spin_lock_init(&devmem->lock);
    INIT_LIST_HEAD(&devmem->roots);
    devmem->size = size;
    devmem->gpu_id = gpu_id;
    devmem->pagemap.type = MEMORY_DEVICE_PRIVATE;
    devmem->pagemap.range.start = res->start;
    devmem->pagemap.range.end = res->end;
    devmem->pagemap.nr_range = 1;
    devmem->pagemap.ops = &nv_rs_hmm_devmem_ops;
    devmem->pagemap.owner = &nv_rs_hmm_devmem_owner;
    /* the NUMA node does not matter for device-private pages */
    ptr = memremap_pages(&devmem->pagemap, NUMA_NO_NODE);
    if (IS_ERR(ptr)) {
        kfree(devmem);
        release_mem_region(res->start, resource_size(res));
        return PTR_ERR(ptr);
    }
    *out = devmem;
    return 0;
}

/* uvm_devmem_deinit: the range is kept for reuse. Every root has gone back first (nv_rs_hmm_devmem_take_empty_root). */
void nv_rs_hmm_devmem_put(struct nv_rs_hmm_devmem *devmem)
{
    if (!devmem)
        return;
    WARN_ON(!list_empty(&devmem->roots));
    mutex_lock(&nv_rs_hmm_devmem_mutex);
    list_add_tail(&devmem->link, &nv_rs_hmm_devmem_unused);
    mutex_unlock(&nv_rs_hmm_devmem_mutex);
}

/* uvm_devmem_get_gpu_pfn */
u64 nv_rs_hmm_devmem_pfn(const struct nv_rs_hmm_devmem *devmem, u64 offset)
{
    return (devmem->pagemap.range.start + offset) >> PAGE_SHIFT;
}

const void *nv_rs_hmm_devmem_owner_id(void)
{
    return &nv_rs_hmm_devmem_owner;
}

/* The GPU of `devmem` goes (nv_rs_uvm_hmm_gpu_evict, under the RM API node lock): from now on its pages are not copied
 * from or to, mapped, or given new roots. */
void nv_rs_hmm_devmem_set_dead(struct nv_rs_hmm_devmem *devmem)
{
    WRITE_ONCE(devmem->dead, true);
}

/* Whether the GPU of `devmem` went. Final once true; read under the RM API node lock before video memory is used. */
bool nv_rs_hmm_devmem_dead(const struct nv_rs_hmm_devmem *devmem)
{
    return READ_ONCE(devmem->dead);
}

/* Whether a root is left (a device page still in use). */
bool nv_rs_hmm_devmem_has_roots(struct nv_rs_hmm_devmem *devmem)
{
    unsigned long flags;
    bool any;

    spin_lock_irqsave(&devmem->lock, flags);
    any = !list_empty(&devmem->roots);
    spin_unlock_irqrestore(&devmem->lock, flags);
    return any;
}

/* A root's record, allocated before its video memory so that adding it cannot fail once that is allocated. Sleeps. */
struct nv_rs_hmm_root *nv_rs_hmm_root_alloc(void)
{
    return kzalloc(sizeof(struct nv_rs_hmm_root), GFP_KERNEL);
}

void nv_rs_hmm_root_free(struct nv_rs_hmm_root *root)
{
    kfree(root);
}

/* A root from nv_rs_uvm_hmm_vram_root_alloc joins the device's pages in `root` (nv_rs_hmm_root_alloc), which the device
 * owns from then on. -EINVAL for a range the device does not span: the caller keeps `root` and frees the video
 * memory. */
int nv_rs_hmm_devmem_add_root(struct nv_rs_hmm_devmem *devmem, struct nv_rs_hmm_root *root, u64 offset, u32 handle)
{
    unsigned long flags;

    if (!devmem || !root || !IS_ALIGNED(offset, NV_RS_HMM_ROOT_BYTES) || offset >= devmem->size ||
        devmem->size - offset < NV_RS_HMM_ROOT_BYTES)
        return -EINVAL;
    root->offset = offset;
    root->handle = handle;
    spin_lock_irqsave(&devmem->lock, flags);
    list_add_tail(&root->link, &devmem->roots);
    spin_unlock_irqrestore(&devmem->lock, flags);
    return 0;
}

/* A free page of some root: its video memory offset. -ENOMEM when every root is full (add one, then retry). */
int nv_rs_hmm_devmem_alloc_page(struct nv_rs_hmm_devmem *devmem, u64 *offset)
{
    struct nv_rs_hmm_root *root;
    unsigned long flags, bit;
    int ret = -ENOMEM;

    spin_lock_irqsave(&devmem->lock, flags);
    list_for_each_entry(root, &devmem->roots, link) {
        bit = find_first_zero_bit(root->pages, NV_RS_HMM_ROOT_PAGES);
        if (bit < NV_RS_HMM_ROOT_PAGES) {
            __set_bit(bit, root->pages);
            root->used++;
            *offset = root->offset + ((u64)bit << PAGE_SHIFT);
            ret = 0;
            break;
        }
    }
    spin_unlock_irqrestore(&devmem->lock, flags);
    return ret;
}

/* The page at video memory offset `offset` is free again: from page_free, or a pre-allocated page that did not
 * migrate (gpu_chunk_free_preallocated). An offset no root holds, or a free page, is ignored. */
void nv_rs_hmm_devmem_free_page(struct nv_rs_hmm_devmem *devmem, u64 offset)
{
    struct nv_rs_hmm_root *root;
    unsigned long flags;

    spin_lock_irqsave(&devmem->lock, flags);
    list_for_each_entry(root, &devmem->roots, link) {
        if (offset - root->offset < NV_RS_HMM_ROOT_BYTES && offset >= root->offset) {
            if (__test_and_clear_bit((offset - root->offset) >> PAGE_SHIFT, root->pages))
                root->used--;
            break;
        }
    }
    spin_unlock_irqrestore(&devmem->lock, flags);
}

/* A root without a used page leaves the device: its offset and handle for nv_rs_uvm_hmm_vram_root_free. False when
 * every root has a page in use. */
bool nv_rs_hmm_devmem_take_empty_root(struct nv_rs_hmm_devmem *devmem, u64 *offset, u32 *handle)
{
    struct nv_rs_hmm_root *root, *found = NULL;
    unsigned long flags;

    spin_lock_irqsave(&devmem->lock, flags);
    list_for_each_entry(root, &devmem->roots, link) {
        if (!root->used) {
            list_del(&root->link);
            found = root;
            break;
        }
    }
    spin_unlock_irqrestore(&devmem->lock, flags);
    if (!found)
        return false;
    *offset = found->offset;
    *handle = found->handle;
    kfree(found);
    return true;
}

/* uvm_devmem_exit, at module unload: every GPU has given its range back. No device page exists here: each one pins
 * the module (nv_rs_hmm_migrate_dst), so memunmap_pages does not wait for a reference that never goes. */
void nv_rs_hmm_devmem_exit(void)
{
    struct nv_rs_hmm_devmem *devmem, *next;

    struct nv_rs_hmm_kept *k, *k_next;

    /* the records of copies never confirmed: their system pages and DMA mappings stay as they are (the GPU was not
     * seen to stop) */
    spin_lock(&nv_rs_hmm_kept_lock);
    list_for_each_entry_safe(k, k_next, &nv_rs_hmm_kept_list, link) {
        list_del(&k->link);
        kfree(k);
    }
    spin_unlock(&nv_rs_hmm_kept_lock);
    mutex_lock(&nv_rs_hmm_devmem_mutex);
    list_for_each_entry_safe(devmem, next, &nv_rs_hmm_devmem_unused, link) {
        list_del(&devmem->link);
        memunmap_pages(&devmem->pagemap);
        release_mem_region(devmem->pagemap.range.start, range_len(&devmem->pagemap.range));
        kfree(devmem);
    }
    mutex_unlock(&nv_rs_hmm_devmem_mutex);
}
/* vma_has_cow_sharing (uvm_hmm.c:3994-4011) */
static bool nv_rs_hmm_vma_has_cow_sharing(struct vm_area_struct *vma)
{
    if (!vma || !vma->anon_vma)
        return false;
    /* child: the chain has entries for ancestor anon_vmas besides its own */
    if (!list_is_singular(&vma->anon_vma_chain))
        return true;
    /* parent: its anon_vma has children from fork() (racy, as stock: at worst a page is not migrated) */
    return READ_ONCE(vma->anon_vma->num_children) > 1;
}

/* uvm_hmm_must_use_sysmem with migrations enabled (uvm_hmm.c:4015-4040): the page at `addr` stays in system memory
 * and the GPU maps it remotely. Caller holds mmap_lock. */
bool nv_rs_hmm_must_use_sysmem(struct mm_struct *mm, u64 addr)
{
    struct vm_area_struct *vma = vma_lookup(mm, (unsigned long)addr);
    /* VM_SPECIAL and is_vm_hugetlb_page() spelled out: Linux 7.4 has neither */
    const unsigned long unmovable = VM_IO | VM_DONTEXPAND | VM_PFNMAP | VM_MIXEDMAP | VM_HUGETLB;

    return !vma || nv_rs_hmm_vma_has_cow_sharing(vma) || !vma_is_anonymous(vma) || (vma->vm_flags & unmovable) ||
           vma_is_dax(vma);
}

/* One page's migration to a GPU (uvm_hmm_va_block_service_locked, uvm_hmm.c:3050-3200, for a one-page region). */
struct nv_rs_hmm_migration {
    struct migrate_vma args;
    unsigned long src;
    unsigned long dst;
    /* the records nv_rs_hmm_migrate_keep needs for the source and the destination (nv_rs_hmm_migrate_reserve_keep),
     * freed by nv_rs_hmm_migrate_finalize when not used */
    struct nv_rs_hmm_kept *keep[2];
};

struct nv_rs_hmm_migration *nv_rs_hmm_migration_alloc(void)
{
    return kzalloc(sizeof(struct nv_rs_hmm_migration), GFP_KERNEL);
}

void nv_rs_hmm_migration_free(struct nv_rs_hmm_migration *m)
{
    kfree(m);
}

/* migrate_vma_setup for the page at `addr` (mmap_lock held; migrate_vma_setup_locked): the source page is locked and
 * its CPU mapping replaced by a migration entry until nv_rs_hmm_migrate_finalize. Returns a negative errno, or
 * NV_RS_HMM_MIGRATE_NONE (nothing isolated: H3's remote mapping), _COPY (a system page or none, to copy or zero) or
 * _SAME (already a page of `devmem` that `block` holds: only the GPU mapping, fill_dst_pfn's same_devmem case). A
 * device page of `devmem` that another block holds, or none, is _NONE too: stock's device page belongs to one VA
 * space's block (gpu_chunk_add, uvm_hmm.c:1887), and H3's hmm_range_fault then brings it back to system memory
 * (dev_private_owner NULL), where the faulting block maps it. After 0 or more, the caller calls
 * nv_rs_hmm_migrate_finalize. */
int nv_rs_hmm_migrate_setup(struct nv_rs_hmm_migration *m, const struct nv_rs_hmm_devmem *devmem, struct mm_struct *mm,
                            u64 addr, const void *block)
{
    struct page *page;
    int ret;

    memset(m, 0, sizeof(*m));
    m->args.vma = vma_lookup(mm, (unsigned long)addr);
    if (!m->args.vma)
        return -EFAULT;
    m->args.start = (unsigned long)addr & PAGE_MASK;
    m->args.end = m->args.start + PAGE_SIZE;
    m->args.src = &m->src;
    m->args.dst = &m->dst;
    m->args.flags = MIGRATE_VMA_SELECT_SYSTEM | MIGRATE_VMA_SELECT_DEVICE_PRIVATE | MIGRATE_VMA_SELECT_DEVICE_COHERENT;
    m->args.pgmap_owner = &nv_rs_hmm_devmem_owner;
    ret = migrate_vma_setup(&m->args);
    if (ret < 0) {
        m->args.vma = NULL;
        return ret;
    }
    if (!(m->src & MIGRATE_PFN_MIGRATE))
        return NV_RS_HMM_MIGRATE_NONE;
    page = migrate_pfn_to_page(m->src);
    if (page && is_zone_device_page(page)) {
        /* a device page of another GPU or driver: not migrated here (stock copies GPU to GPU) */
        if (page_pgmap(page) != &devmem->pagemap)
            return NV_RS_HMM_MIGRATE_NONE;
        /* the link changes under nv_rs_hmm_lock; only `block`'s own fault worker sets it to `block` */
        if (READ_ONCE(page->zone_device_data) != block)
            return NV_RS_HMM_MIGRATE_NONE;
        return NV_RS_HMM_MIGRATE_SAME;
    }
    return NV_RS_HMM_MIGRATE_COPY;
}

/* The copy source of a _COPY migration for the GPU: the system page, or the zero page for an empty anonymous page
 * (dmamap_src_sysmem_and_fill_dst: "a zero page will be allocated on the GPU"). Released with nv_rs_hmm_dma_unmap. */
u64 nv_rs_hmm_migrate_src_dma(const struct nv_rs_hmm_migration *m, u32 gpu_id, void **dev_out)
{
    struct page *page = migrate_pfn_to_page(m->src);

    if (!page)
        page = ZERO_PAGE(0);
    return nv_rs_hmm_dma_map(gpu_id, (u64)(page_to_pfn(page) | HMM_PFN_VALID), dev_out);
}

/* The copy from nv_rs_hmm_migrate_src_dma at `dma` on `dev` into the destination device page was not confirmed
 * (-ETIMEDOUT): until `gpu_id`'s DMA is confirmed stopped (nv_rs_hmm_kept_release), the source page keeps a reference
 * and the mapping, which the GPU may still read, and the destination a reference, so that its video memory, which the
 * GPU may still write, is not handed out again: nv_rs_hmm_migrate_drop_dst then leaves it allocated, its root is not
 * empty and stays with the device, not the RM allocator. It names no block (a scan of the device skips it). Called
 * under the RM API node lock. */
void nv_rs_hmm_migrate_keep(struct nv_rs_hmm_migration *m, u32 gpu_id, void *dev, u64 dma)
{
    struct page *page = migrate_pfn_to_page(m->src), *dpage = migrate_pfn_to_page(m->dst);

    if (page)
        get_page(page);
    nv_rs_hmm_keep(m->keep[0], gpu_id, page, dev, dma);
    m->keep[0] = NULL;
    if (dpage) {
        dpage->zone_device_data = NULL;
        get_page(dpage);
        nv_rs_hmm_keep_record(m->keep[1], gpu_id, dpage, NULL, 0);
        m->keep[1] = NULL;
    }
}

/* The records nv_rs_hmm_migrate_keep takes, before the copy is submitted: false without memory, and the copy is then
 * not submitted. Sleeps. */
bool nv_rs_hmm_migrate_reserve_keep(struct nv_rs_hmm_migration *m)
{
    m->keep[0] = nv_rs_hmm_keep_reserve();
    m->keep[1] = nv_rs_hmm_keep_reserve();
    return m->keep[0] && m->keep[1];
}

/* fill_dst_pfn (uvm_hmm.c:2121-2176): the destination is the device page at video memory `offset` of `devmem`, from
 * nv_rs_hmm_devmem_alloc_page. If the kernel does not migrate it, migrate_vma_finalize frees it (page_free). Each
 * device page pins the module from here until its page_free: its pagemap's ops (migrate_to_ram, page_free) are this
 * module's, and a page a CPU page table or a kept record still holds (an eviction that did not finish, a copy never
 * confirmed) must never reach unloaded code; rmmod reports the module in use meanwhile. */
void nv_rs_hmm_migrate_dst(struct nv_rs_hmm_migration *m, struct nv_rs_hmm_devmem *devmem, u64 offset)
{
    struct page *dpage = pfn_to_page(nv_rs_hmm_devmem_pfn(devmem, offset));

#if defined(NV_RS_ZONE_DEVICE_PAGE_INIT_HAS_PGMAP)
    zone_device_page_init(dpage, page_pgmap(dpage), 0);
#else
    zone_device_page_init(dpage);
#endif
    __module_get(THIS_MODULE);
    m->dst = migrate_pfn(page_to_pfn(dpage));
}

/* migrate_vma_pages, after the copy: true when the page moved (the source is still marked to migrate). */
bool nv_rs_hmm_migrate_commit(struct nv_rs_hmm_migration *m)
{
    migrate_vma_pages(&m->args);
    return !!(m->src & MIGRATE_PFN_MIGRATE);
}

/* The device page at video memory `offset` of `devmem` as an hmm pfn, for a page reference on it
 * (nv_rs_hmm_pfn_get). */
u64 nv_rs_hmm_devmem_hmm_pfn(const struct nv_rs_hmm_devmem *devmem, u64 offset)
{
    return nv_rs_hmm_devmem_pfn(devmem, offset) | HMM_PFN_VALID;
}

/* uvm_hmm_pmm_gpu_evict_pfn (uvm_hmm.c:222-256): the device page at `offset` goes back to a new system page, whoever
 * maps it (migrate_device_range). Eviction cannot fail, so a failed copy leaves a zeroed page, as stock's
 * memzero_page; so does a page of a GPU that went (nv_rs_hmm_devmem_dead), which is not copied from. The GPU mapping is
 * not touched: callers evict once that GPU VA space is stopped. The source page is locked here, so the RM API lock is
 * only tried, unless the caller holds it (`rm_locked`, GPU removal). 0, or -EBUSY to try again (stock
 * NV_ERR_BUSY_RETRY whenever the page did not move), or -ENOMEM (stock NV_ERR_NO_MEMORY: tried again as well; also
 * without a record for a copy that may not be confirmed, so the copy is not submitted). A copy the GPU may still
 * complete keeps its page (nv_rs_hmm_keep) and is tried again with a new one. */
static int nv_rs_hmm_devmem_evict_page(struct nv_rs_hmm_devmem *devmem, u64 offset, bool rm_locked)
{
    unsigned long src = 0, dst = 0;
    struct nv_rs_hmm_kept *kept, *kept_src;
    struct page *dpage, *spage;
    void *dev = NULL;
    u64 dma = 0;
    int err;

    if (migrate_device_range(&src, nv_rs_hmm_devmem_pfn(devmem, offset), 1))
        return -EBUSY;
    if (!(src & MIGRATE_PFN_MIGRATE))
        goto finalize;
    dpage = alloc_page(GFP_HIGHUSER_MOVABLE);
    if (!dpage) {
        /* the device page stays (dst 0): finalize restores it */
        migrate_device_finalize(&src, &dst, 1);
        return -ENOMEM;
    }
    lock_page(dpage);
    if (!nv_rs_hmm_devmem_dead(devmem)) {
        kept = nv_rs_hmm_keep_reserve();
        kept_src = nv_rs_hmm_keep_reserve();
        if (!kept || !kept_src) {
            kfree(kept);
            kfree(kept_src);
            unlock_page(dpage);
            put_page(dpage);
            migrate_device_finalize(&src, &dst, 1);
            return -ENOMEM;
        }
        dma = nv_rs_hmm_dma_map(devmem->gpu_id, (u64)(page_to_pfn(dpage) | HMM_PFN_VALID), &dev);
        if (!dma || (!rm_locked && !nv_rs_rmapi_node_trylock())) {
            if (dma)
                nv_rs_hmm_dma_unmap(dev, dma);
            kfree(kept);
            kfree(kept_src);
            unlock_page(dpage);
            put_page(dpage);
            migrate_device_finalize(&src, &dst, 1);
            return -EBUSY;
        }
        /* not copied from once the GPU went (checked again under the lock) */
        err = nv_rs_hmm_devmem_dead(devmem) ? -ENODEV :
              nv_rs_uvm_hmm_copy(devmem->gpu_id, dma, false, offset, true, PAGE_SIZE);
        if (err == -ETIMEDOUT) {
            /* kept before the RM API lock goes: the new page the GPU may still write, and the device page it may
             * still read, whose video memory is then not handed out again */
            unlock_page(dpage);
            nv_rs_hmm_keep(kept, devmem->gpu_id, dpage, dev, dma);
            spage = migrate_pfn_to_page(src);
            if (spage) {
                get_page(spage);
                nv_rs_hmm_keep_record(kept_src, devmem->gpu_id, spage, NULL, 0);
                kept_src = NULL;
            }
            kept = NULL;
        }
        if (!rm_locked)
            nv_rs_rmapi_node_unlock();
        kfree(kept);
        kfree(kept_src);
        if (err == -ETIMEDOUT) {
            migrate_device_finalize(&src, &dst, 1);
            return -EBUSY;
        }
        nv_rs_hmm_dma_unmap(dev, dma);
        if (err)
            clear_highpage(dpage);
    } else {
        clear_highpage(dpage);
    }
    dst = migrate_pfn(page_to_pfn(dpage));
    migrate_device_pages(&src, &dst, 1);
finalize:
    migrate_device_finalize(&src, &dst, 1);
    return (src & MIGRATE_PFN_MIGRATE) ? 0 : -EBUSY;
}

/* uvm_hmm_unregister_gpu's scan (uvm_hmm.c:340-368): every used device page that `evictable` takes (called with
 * nv_rs_hmm_lock held, so the page's block, its zone_device_data, cannot go meanwhile; the page's hmm pfn tells it
 * which) goes back to system memory. Racy like stock's: a page freed or reused meanwhile is skipped or found again
 * next time. Returns how many pages taken could not be evicted now. `rm_locked`: the caller holds the RM API node lock
 * (GPU removal). Sleeps; called without nv_rs_hmm_lock and mmap_lock. */
u32 nv_rs_hmm_devmem_evict(struct nv_rs_hmm_devmem *devmem, bool (*evictable)(void *block, u64 hmm_pfn, void *ctx),
                           void *ctx, bool rm_locked)
{
    struct nv_rs_hmm_root *root;
    u32 count = 0, n_roots = 0, n, i, j, left = 0;
    u64 *roots, *pages;
    unsigned long flags, bit;

    spin_lock_irqsave(&devmem->lock, flags);
    list_for_each_entry(root, &devmem->roots, link)
        count++;
    spin_unlock_irqrestore(&devmem->lock, flags);
    if (!count)
        return 0;
    roots = kvmalloc_array(count, sizeof(*roots), GFP_KERNEL);
    pages = kmalloc_array(NV_RS_HMM_ROOT_PAGES, sizeof(*pages), GFP_KERNEL);
    if (!roots || !pages) {
        kvfree(roots);
        kfree(pages);
        return 1;
    }
    spin_lock_irqsave(&devmem->lock, flags);
    list_for_each_entry(root, &devmem->roots, link) {
        if (n_roots == count)
            break;
        roots[n_roots++] = root->offset;
    }
    spin_unlock_irqrestore(&devmem->lock, flags);
    for (i = 0; i < n_roots; i++) {
        n = 0;
        /* nv_rs_hmm_lock before the device's spinlock, as page_drop's page_free under it */
        nv_rs_hmm_lock();
        spin_lock_irqsave(&devmem->lock, flags);
        list_for_each_entry(root, &devmem->roots, link) {
            if (root->offset != roots[i])
                continue;
            for_each_set_bit(bit, root->pages, NV_RS_HMM_ROOT_PAGES) {
                u64 offset = root->offset + ((u64)bit << PAGE_SHIFT);

                if (evictable(pfn_to_page(nv_rs_hmm_devmem_pfn(devmem, offset))->zone_device_data,
                              nv_rs_hmm_devmem_hmm_pfn(devmem, offset), ctx))
                    pages[n++] = offset;
            }
            break;
        }
        spin_unlock_irqrestore(&devmem->lock, flags);
        nv_rs_hmm_unlock();
        for (j = 0; j < n; j++) {
            if (nv_rs_hmm_devmem_evict_page(devmem, pages[j], rm_locked))
                left++;
        }
    }
    kvfree(roots);
    kfree(pages);
    return left;
}

/* The block whose GPU PTE maps the device page at `offset`: the CPU fault on it retires that PTE (migrate_to_ram).
 * Changes under nv_rs_hmm_lock. */
void nv_rs_hmm_devmem_set_block(struct nv_rs_hmm_devmem *devmem, u64 offset, void *block)
{
    pfn_to_page(nv_rs_hmm_devmem_pfn(devmem, offset))->zone_device_data = block;
}

/* The device page of `hmm_pfn` forgets `block` (the block goes); nothing for a system page or another block's. Under
 * nv_rs_hmm_lock. */
void nv_rs_hmm_pfn_unlink(u64 hmm_pfn, void *block)
{
    struct page *page;

    if (!(hmm_pfn & HMM_PFN_VALID))
        return;
    page = hmm_pfn_to_page((unsigned long)hmm_pfn);
    if (is_device_private_page(page) && page->zone_device_data == block)
        page->zone_device_data = NULL;
}

/* A _COPY migration that does not reach migrate_vma_pages gives its destination back, so migrate_vma_finalize does not
 * install an uncopied page: unlocked and released, it returns to its root (page_free). */
void nv_rs_hmm_migrate_drop_dst(struct nv_rs_hmm_migration *m)
{
    struct page *dpage = migrate_pfn_to_page(m->dst);

    if (!dpage)
        return;
    unlock_page(dpage);
    put_page(dpage);
    m->dst = 0;
}

/* The video memory offset of the device page a _SAME migration found. */
u64 nv_rs_hmm_migrate_same_offset(const struct nv_rs_hmm_migration *m, const struct nv_rs_hmm_devmem *devmem)
{
    return PFN_PHYS(m->src >> MIGRATE_PFN_SHIFT) - devmem->pagemap.range.start;
}

/* migrate_vma_finalize: the pages are unlocked and the source (moved) or the destination (not moved) released.
 * The GPU mapping of the new page is written before this (uvm_hmm_gpu_fault_finalize_and_map). */
void nv_rs_hmm_migrate_finalize(struct nv_rs_hmm_migration *m)
{
    kfree(m->keep[0]);
    kfree(m->keep[1]);
    m->keep[0] = m->keep[1] = NULL;
    if (m->args.vma)
        migrate_vma_finalize(&m->args);
    m->args.vma = NULL;
}
#else /* no HMM, no device-private pages, or arm64 without DIRECT_MAP_PHYSMEM_END: H4 stays off */
int nv_rs_hmm_devmem_get(u32 gpu_id, u64 size, struct nv_rs_hmm_devmem **out)
{
    return -EOPNOTSUPP;
}

void nv_rs_hmm_devmem_set_block(struct nv_rs_hmm_devmem *devmem, u64 offset, void *block)
{
}

void nv_rs_hmm_pfn_unlink(u64 hmm_pfn, void *block)
{
}

void nv_rs_hmm_migrate_drop_dst(struct nv_rs_hmm_migration *m)
{
}

void nv_rs_hmm_devmem_put(struct nv_rs_hmm_devmem *devmem)
{
}

u64 nv_rs_hmm_devmem_pfn(const struct nv_rs_hmm_devmem *devmem, u64 offset)
{
    return 0;
}

const void *nv_rs_hmm_devmem_owner_id(void)
{
    return NULL;
}

void nv_rs_hmm_devmem_set_dead(struct nv_rs_hmm_devmem *devmem)
{
}

bool nv_rs_hmm_devmem_dead(const struct nv_rs_hmm_devmem *devmem)
{
    return true;
}

bool nv_rs_hmm_devmem_has_roots(struct nv_rs_hmm_devmem *devmem)
{
    return false;
}

struct nv_rs_hmm_root *nv_rs_hmm_root_alloc(void)
{
    return NULL;
}

void nv_rs_hmm_root_free(struct nv_rs_hmm_root *root)
{
}

int nv_rs_hmm_devmem_add_root(struct nv_rs_hmm_devmem *devmem, struct nv_rs_hmm_root *root, u64 offset, u32 handle)
{
    return -EOPNOTSUPP;
}

void nv_rs_hmm_kept_release(u32 gpu_id)
{
}

int nv_rs_hmm_devmem_alloc_page(struct nv_rs_hmm_devmem *devmem, u64 *offset)
{
    return -EOPNOTSUPP;
}

void nv_rs_hmm_devmem_free_page(struct nv_rs_hmm_devmem *devmem, u64 offset)
{
}

bool nv_rs_hmm_devmem_take_empty_root(struct nv_rs_hmm_devmem *devmem, u64 *offset, u32 *handle)
{
    return false;
}

bool nv_rs_hmm_must_use_sysmem(struct mm_struct *mm, u64 addr)
{
    return true;
}

struct nv_rs_hmm_migration *nv_rs_hmm_migration_alloc(void)
{
    return NULL;
}

void nv_rs_hmm_migration_free(struct nv_rs_hmm_migration *m)
{
}

int nv_rs_hmm_migrate_setup(struct nv_rs_hmm_migration *m, const struct nv_rs_hmm_devmem *devmem, struct mm_struct *mm,
                            u64 addr, const void *block)
{
    return -EOPNOTSUPP;
}

void nv_rs_hmm_migrate_keep(struct nv_rs_hmm_migration *m, u32 gpu_id, void *dev, u64 dma)
{
}

bool nv_rs_hmm_migrate_reserve_keep(struct nv_rs_hmm_migration *m)
{
    return false;
}

u64 nv_rs_hmm_migrate_src_dma(const struct nv_rs_hmm_migration *m, u32 gpu_id, void **dev_out)
{
    return 0;
}

void nv_rs_hmm_migrate_dst(struct nv_rs_hmm_migration *m, struct nv_rs_hmm_devmem *devmem, u64 offset)
{
}

bool nv_rs_hmm_migrate_commit(struct nv_rs_hmm_migration *m)
{
    return false;
}

u32 nv_rs_hmm_devmem_evict(struct nv_rs_hmm_devmem *devmem, bool (*evictable)(void *block, u64 hmm_pfn, void *ctx),
                           void *ctx, bool rm_locked)
{
    return 0;
}

void nv_rs_hmm_migrate_finalize(struct nv_rs_hmm_migration *m)
{
}

u64 nv_rs_hmm_migrate_same_offset(const struct nv_rs_hmm_migration *m, const struct nv_rs_hmm_devmem *devmem)
{
    return 0;
}

u64 nv_rs_hmm_devmem_hmm_pfn(const struct nv_rs_hmm_devmem *devmem, u64 offset)
{
    return 0;
}

void nv_rs_hmm_devmem_exit(void)
{
}
#endif
