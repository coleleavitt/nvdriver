// SPDX-License-Identifier: MIT
/*
 * Native Linux dma-buf + P2PDMA export over GPU BAR1/VRAM bus addresses.
 *
 * Single- and multi-extent RM video memory exports (including batched
 * NV_ESC_EXPORT_TO_DMABUF_FD calls for >128 VMM chunks), contiguous physical
 * range coalescing, >1 GiB scatterlist segmentation, optional write-combined
 * CPU mmap, and revocation when the GPU goes away. Importers must be
 * peer-to-peer capable and revocable (dma_buf_attach_revocable()), e.g. the
 * NVMe dma-buf I/O path of io_uring.
 */
#include <linux/atomic.h>
#include <linux/dma-buf.h>
#include <linux/dma-mapping.h>
#include <linux/dma-resv.h>
#include <linux/err.h>
#include <linux/file.h>
#include <linux/fs.h>
#include <linux/list.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/pci-p2pdma.h>
#include <linux/pci.h>
#include <linux/pm_runtime.h>
#include <linux/scatterlist.h>
#include <linux/slab.h>
#include <linux/version.h>
#include <linux/vmalloc.h>
#include <linux/wait.h>
#include <linux/workqueue.h>
#include "dmabuf_p2p.h"
#include "pci_adapter.h"
#include "rmapi_node.h"

#if defined(NV_RS_HAVE_MODULE_IMPORT_NS_STR) || LINUX_VERSION_CODE >= KERNEL_VERSION(6, 13, 0)
MODULE_IMPORT_NS("DMA_BUF");
#elif LINUX_VERSION_CODE >= KERNEL_VERSION(5, 16, 0) || defined(RHEL_RELEASE_CODE)
MODULE_IMPORT_NS(DMA_BUF);
#endif

/* Keep each sg_dma_len well under U32_MAX and strictly PAGE_SIZE-aligned. */
#define NV_RS_DMABUF_MAX_SEG_SIZE (1ULL << 30)

struct nv_rs_dmabuf_priv {
    struct list_head list;
    struct mutex lock;
    struct dma_buf *dmabuf;
    struct pci_dev *pdev;
    bool pm_held;
    u64 owner;
    u32 h_client;
    u32 gpu_id;
    u32 total_objects;
    u32 filled_objects;
    u64 total_size;
    u64 filled_size;
    bool allow_mmap;
    bool revoked;
    /* live importer mappings (map_dma_buf not yet unmapped); a revoke waits for 0 */
    u32 mapped;
    wait_queue_head_t unmap_wq;
    /* the BAR1 pieces, in dma-buf offset order (an object may have several) */
    struct nv_rs_dmabuf_extent *extents;
    u32 num_extents;
    u32 cap_extents;
    /* one pin per filled object (NULL for the raw BAR1 export); dropped on release, or by
     * a revoke (pins_dropped) */
    struct nv_rs_dmabuf_pin *pins;
    u32 cap_pins;
    bool pins_dropped;
    /* true when at least one pin holds or will need a dynamic BAR1 translation (revoked on runtime stop) */
    bool has_dyn_bar1;
    /* hybrid export: extents are VRAM offsets until the first map/mmap places them in BAR1 */
    bool bar1_deferred;
    /* BAR1 bus addresses while a deferred export is held; NULL otherwise */
    struct nv_rs_dmabuf_extent *placed;
    u32 num_placed;
    u32 bar1_holds;
    u64 bar1_cookie;
    /* the revoke has invalidated the importers (used by the revoker only) */
    bool revoke_invalidated;
};

static DEFINE_MUTEX(nv_rs_dmabuf_revoke_lock);
static DEFINE_MUTEX(nv_rs_dmabuf_list_lock);
static LIST_HEAD(nv_rs_dmabuf_list);
/* struct nv_rs_dmabuf_removal entries, under nv_rs_dmabuf_list_lock */
static LIST_HEAD(nv_rs_dmabuf_removals);
static atomic_t nv_rs_dmabuf_live_count = ATOMIC_INIT(0);
bool nv_rs_dmabuf_any_live(void)
{
    return atomic_read(&nv_rs_dmabuf_live_count) != 0;
}
static const struct nv_rs_dmabuf_extent *nv_rs_dmabuf_map_extents(const struct nv_rs_dmabuf_priv *priv,
                                                                  u32 *num);
static int nv_rs_dmabuf_bar1_get_locked(struct nv_rs_dmabuf_priv *priv);
static void nv_rs_dmabuf_bar1_put_locked(struct nv_rs_dmabuf_priv *priv);
static void nv_rs_dmabuf_bar1_release_locked(struct nv_rs_dmabuf_priv *priv);
extern void nv_rs_rmapi_node_lock(void);
extern void nv_rs_rmapi_node_unlock(void);
extern u32 nv_rs_rmapi_dmabuf_bar1_map(u32 gpu_id, const struct nv_rs_dmabuf_range *vram, u32 n,
                                       struct nv_rs_dmabuf_range *out, u32 max_ranges,
                                       u64 *cookie_out, u32 *num_out);
extern void nv_rs_rmapi_dmabuf_bar1_unmap(u32 gpu_id, u64 cookie);
/* Bumped, under nv_rs_dmabuf_list_lock, by each release once it has left nv_rs_dmabuf_list. */
static atomic_t nv_rs_dmabuf_release_seq = ATOMIC_INIT(0);
static DECLARE_WAIT_QUEUE_HEAD(nv_rs_dmabuf_release_wq);

/* Opt-in load-time flag permitting verified drain-on-notify unpinned dynamic peer2peer
 * importers (amdgpu, mlx5_core ODP RDMA, nvme) when dma_buf_attach_revocable() is unavailable
 * or not set. Kept off by default so strict bounded-time revoke semantics remain the default
 * on GPU removal. */
static bool dmabuf_p2p_dynamic;
module_param(dmabuf_p2p_dynamic, bool, 0444);
MODULE_PARM_DESC(dmabuf_p2p_dynamic,
                 "Allow verified drain-on-notify unpinned dynamic peer2peer dma-buf importers (amdgpu/mlx5_core/nvme) without dma_buf_attach_revocable (default: 0)");

static inline void nv_rs_dmabuf_invalidate(struct dma_buf *dmabuf)
{
#ifdef NV_RS_HAVE_DMABUF_INVALIDATE_MAPPINGS
    dma_buf_invalidate_mappings(dmabuf);
#else
    dma_buf_move_notify(dmabuf);
#endif
}

static inline bool nv_rs_dmabuf_try_get(struct dma_buf *dmabuf)
{
    if (!dmabuf || !dmabuf->file)
        return false;
#ifdef NV_RS_HAVE_GET_FILE_ACTIVE
    return get_file_active(&dmabuf->file) != NULL;
#else
    return atomic_long_inc_not_zero(&dmabuf->file->f_count) != 0;
#endif
}

static bool nv_rs_dmabuf_importer_drains_on_notify(struct dma_buf_attachment *attachment)
{
    const char *drv_name;

    if (!attachment->dev || !attachment->dev->driver || !attachment->dev->driver->name)
        return false;
    drv_name = attachment->dev->driver->name;
    /* Only admit unpinned dynamic importers verified to call dma_buf_unmap_attachment()
     * from move_notify/invalidate_mappings so nv_rs_dmabuf_wait_idle() drains in bounded
     * time on GPU removal:
     * - amdgpu: amdgpu_dma_buf_move_notify -> ttm_bo_validate({}) -> amdgpu_ttm_backend_unbind
     * - mlx5_core (mlx5_ib ODP): mlx5_ib_dmabuf_invalidate_cb -> ib_umem_dmabuf_unmap_pages
     *   (pinned ib_umem_dmabuf_attach_pinned_ops is rejected in nv_rs_dmabuf_pin())
     * - nvme: drains I/O and unmaps synchronously on invalidation
     * Intel xe's Linux <= 6.12 move_notify evicts to XE_PL_SYSTEM without unmapping the
     * exporter scatterlist, so xe and other unverified drivers require
     * dma_buf_attach_revocable(). */
    return strcmp(drv_name, "amdgpu") == 0 ||
           strcmp(drv_name, "mlx5_core") == 0 ||
           strcmp(drv_name, "nvme") == 0;
}

static bool nv_rs_dmabuf_attach_allowed(struct dma_buf_attachment *attachment)
{
#if defined(NV_RS_HAVE_DMABUF_ATTACH_REVOCABLE)
    if (dma_buf_attach_revocable(attachment))
        return true;
#endif
    if (!dmabuf_p2p_dynamic || !attachment->importer_ops)
        return false;
#if defined(NV_RS_HAVE_DMABUF_INVALIDATE_MAPPINGS)
    if (!attachment->importer_ops->invalidate_mappings)
        return false;
#else
    if (!attachment->importer_ops->move_notify)
        return false;
#endif
    return nv_rs_dmabuf_importer_drains_on_notify(attachment);
}

/* Stock's option of the same name (580.178.04 nv-reg.h:930-946); 0 differs (stock divergence SD-45). */
static unsigned int grdma_pci_topo_check_override;
module_param_named(NVreg_GrdmaPciTopoCheckOverride, grdma_pci_topo_check_override, uint, 0444);
MODULE_PARM_DESC(NVreg_GrdmaPciTopoCheckOverride,
                 "PCI topology check for dma-buf importers (0 = warn, default; 1 = allow silently; 2 = refuse all)");

unsigned int nv_rs_dmabuf_topo_check_override(void)
{
    return grdma_pci_topo_check_override;
}

/* Whether `dev` may import. Where the platform does not route peer-to-peer traffic, its DMA can be dropped or go
 * astray without an error. The kernel's list of platforms that do misses many that work, so this only warns. */
static bool nv_rs_dmabuf_topology_allowed(struct pci_dev *gpu, struct device *dev)
{
    if (grdma_pci_topo_check_override == 1)
        return true;
    if (grdma_pci_topo_check_override == 2)
        return false;
#if defined(CONFIG_X86)
    /* A virtual machine does not show the real topology. */
    if (boot_cpu_has(X86_FEATURE_HYPERVISOR))
        return true;
#endif
    /* Without CONFIG_PCI_P2PDMA the kernel has no list, and its stub always says no. */
    if (IS_ENABLED(CONFIG_PCI_P2PDMA) && dev_is_pci(dev) && pci_p2pdma_distance(gpu, dev, false) < 0)
        dev_warn_ratelimited(&gpu->dev,
                             "dma-buf: the kernel does not list the PCIe path to %s as safe for peer-to-peer DMA: if data is wrong or missing, this is the likely cause (NVreg_GrdmaPciTopoCheckOverride=1 silences this)\n",
                             dev_name(dev));
    return true;
}

static int nv_rs_dmabuf_attach(struct dma_buf *dmabuf,
                               struct dma_buf_attachment *attachment)
{
    struct nv_rs_dmabuf_priv *priv = dmabuf->priv;
    bool revoked;

    if (!attachment || !attachment->dev || !priv)
        return -EINVAL;
    /* The scatterlist carries BAR1 bus addresses with no struct page: only importers that
     * declared they handle peer-to-peer memory (importer_ops->allow_peer2peer) may map it. */
    if (!attachment->peer2peer)
        return -EOPNOTSUPP;
    /* The GPU can go away under the importer (revoke): by default only revocable importers
     * (dma_buf_attach_revocable()) may attach. With dmabuf_p2p_dynamic=1, verified
     * drain-on-notify dynamic importers (amdgpu, mlx5_core ODP RDMA, nvme) may also attach
     * for cross-vendor PCIe P2P and are drained via nv_rs_dmabuf_invalidate() on GPU removal. */
    if (!nv_rs_dmabuf_attach_allowed(attachment))
        return -EOPNOTSUPP;
    if (!nv_rs_dmabuf_topology_allowed(priv->pdev, attachment->dev))
        return -EOPNOTSUPP;

    mutex_lock(&priv->lock);
    revoked = priv->revoked;
    mutex_unlock(&priv->lock);
    return revoked ? -ENODEV : 0;
}

static void nv_rs_dmabuf_detach(struct dma_buf *dmabuf,
                                struct dma_buf_attachment *attachment)
{
    (void)dmabuf;
    (void)attachment;
}

static unsigned int nv_rs_dmabuf_count_segments_locked(const struct nv_rs_dmabuf_priv *priv)
{
    const struct nv_rs_dmabuf_extent *extents;
    unsigned int segs = 0;
    u32 i = 0, num = 0;

    extents = nv_rs_dmabuf_map_extents(priv, &num);
    if (!extents)
        return 0;
    while (i < num) {
        phys_addr_t run_phys = extents[i].bar1_phys;
        u64 run_len = extents[i].size;

        i++;
        while (i < num &&
               extents[i].bar1_phys == run_phys + (phys_addr_t)run_len) {
            run_len += extents[i].size;
            i++;
        }
        segs += (unsigned int)DIV_ROUND_UP_ULL(run_len, NV_RS_DMABUF_MAX_SEG_SIZE);
    }
    return segs;
}

static struct sg_table *nv_rs_dmabuf_map(struct dma_buf_attachment *attachment,
                                         enum dma_data_direction dir)
{
    struct nv_rs_dmabuf_priv *priv = attachment ? attachment->dmabuf->priv : NULL;
    struct sg_table *sgt = NULL;
    struct scatterlist *sg;
    unsigned int n_segs, mapped = 0;
    u32 i = 0;
    int err;

    if (!priv || !priv->pdev || !pci_device_is_present(priv->pdev))
        return ERR_PTR(-ENODEV);

    if (priv->bar1_deferred)
        nv_rs_rmapi_node_lock();
    mutex_lock(&priv->lock);
    err = -ENODEV;
    if (priv->revoked)
        goto out_unlock;
    err = -EINVAL;
    if (priv->total_objects == 0 ||
        priv->filled_objects != priv->total_objects ||
        priv->filled_size != priv->total_size)
        goto out_unlock;
    err = nv_rs_dmabuf_bar1_get_locked(priv);
    if (err)
        goto out_unlock;

    err = -EINVAL;
    n_segs = nv_rs_dmabuf_count_segments_locked(priv);
    if (n_segs == 0)
        goto out_put;

    err = -ENOMEM;
    sgt = kzalloc(sizeof(*sgt), GFP_KERNEL);
    if (!sgt)
        goto out_put;

    err = sg_alloc_table(sgt, n_segs, GFP_KERNEL);
    if (err)
        goto out_free;

    sg = sgt->sgl;
    {
        const struct nv_rs_dmabuf_extent *extents;
        u32 num = 0;

        extents = nv_rs_dmabuf_map_extents(priv, &num);
        while (i < num) {
            phys_addr_t run_phys = extents[i].bar1_phys;
            u64 run_len = extents[i].size;

            i++;
            while (i < num &&
                   extents[i].bar1_phys == run_phys + (phys_addr_t)run_len) {
                run_len += extents[i].size;
                i++;
            }

            while (run_len > 0) {
                u64 chunk = min_t(u64, run_len, NV_RS_DMABUF_MAX_SEG_SIZE);
                dma_addr_t dma_addr = dma_map_resource(attachment->dev, run_phys,
                                                       chunk, dir,
                                                       DMA_ATTR_SKIP_CPU_SYNC);
                if (dma_mapping_error(attachment->dev, dma_addr)) {
                    struct scatterlist *u_sg;
                    unsigned int j;

                    for_each_sg(sgt->sgl, u_sg, mapped, j) {
                        dma_unmap_resource(attachment->dev, sg_dma_address(u_sg),
                                           sg_dma_len(u_sg), dir,
                                           DMA_ATTR_SKIP_CPU_SYNC);
                    }
                    sg_free_table(sgt);
                    err = -EIO;
                    goto out_free;
                }

                sg_assign_page(sg, NULL);
                sg->offset = 0;
                sg->length = 0;
                sg_dma_address(sg) = dma_addr;
                sg_dma_len(sg) = (unsigned int)chunk;
                mapped++;
                sg = sg_next(sg);

                run_phys += (phys_addr_t)chunk;
                run_len -= chunk;
            }
        }
    }

    sgt->nents = mapped;
    WRITE_ONCE(priv->mapped, priv->mapped + 1);
    mutex_unlock(&priv->lock);
    if (priv->bar1_deferred)
        nv_rs_rmapi_node_unlock();
    return sgt;

out_free:
    kfree(sgt);
out_put:
    nv_rs_dmabuf_bar1_put_locked(priv);
out_unlock:
    mutex_unlock(&priv->lock);
    if (priv->bar1_deferred)
        nv_rs_rmapi_node_unlock();
    return ERR_PTR(err);
}

static void nv_rs_dmabuf_unmap(struct dma_buf_attachment *attachment,
                               struct sg_table *sgt,
                               enum dma_data_direction dir)
{
    struct nv_rs_dmabuf_priv *priv = attachment ? attachment->dmabuf->priv : NULL;
    struct scatterlist *sg;
    unsigned int i;

    if (!attachment || !sgt || !sgt->sgl)
        return;

    for_each_sgtable_dma_sg(sgt, sg, i) {
        dma_unmap_resource(attachment->dev, sg_dma_address(sg),
                           sg_dma_len(sg), dir, DMA_ATTR_SKIP_CPU_SYNC);
    }
    sg_free_table(sgt);
    kfree(sgt);

    if (priv) {
        if (priv->bar1_deferred)
            nv_rs_rmapi_node_lock();
        mutex_lock(&priv->lock);
        if (priv->mapped) {
            nv_rs_dmabuf_bar1_put_locked(priv);
            WRITE_ONCE(priv->mapped, priv->mapped - 1);
            if (!priv->mapped)
                wake_up_all(&priv->unmap_wq);
        }
        mutex_unlock(&priv->lock);
        if (priv->bar1_deferred)
            nv_rs_rmapi_node_unlock();
    }
}

/* CPU mappings are filled in at fault time, not at mmap time: the kernel links a new VMA into
 * the file's i_mmap only after .mmap returns, so a revoke racing an mmap could not zap pages
 * inserted by .mmap itself (unmap_mapping_range would not see the VMA yet). A fault always
 * comes after the link, and it checks `revoked` under priv->lock, which the revoke sets before
 * it zaps: every page is either zapped or never inserted. */
static vm_fault_t nv_rs_dmabuf_vm_fault(struct vm_fault *vmf)
{
    struct vm_area_struct *vma = vmf->vma;
    struct nv_rs_dmabuf_priv *priv = vma->vm_private_data;
    u64 off = (u64)vmf->pgoff << PAGE_SHIFT, cursor = 0;
    vm_fault_t ret = VM_FAULT_SIGBUS;
    u32 i;

    if (!priv)
        return VM_FAULT_SIGBUS;
    mutex_lock(&priv->lock);
    if (!priv->revoked && off < priv->total_size) {
        const struct nv_rs_dmabuf_extent *extents;
        u32 num = 0;

        extents = nv_rs_dmabuf_map_extents(priv, &num);
        if (extents) {
            for (i = 0; i < num; i++) {
                u64 len = extents[i].size;

                if (off < cursor + len) {
                    phys_addr_t phys = extents[i].bar1_phys + (phys_addr_t)(off - cursor);

                    ret = vmf_insert_pfn(vma, vmf->address, phys >> PAGE_SHIFT);
                    break;
                }
                cursor += len;
            }
        }
    }
    mutex_unlock(&priv->lock);
    return ret;
}

static void nv_rs_dmabuf_vm_open(struct vm_area_struct *vma)
{
    struct nv_rs_dmabuf_priv *priv = vma->vm_private_data;

    mutex_lock(&priv->lock);
    if (priv->bar1_deferred && !WARN_ON_ONCE(!priv->bar1_holds))
        priv->bar1_holds++;
    mutex_unlock(&priv->lock);
}

static void nv_rs_dmabuf_vm_close(struct vm_area_struct *vma)
{
    struct nv_rs_dmabuf_priv *priv = vma->vm_private_data;

    if (!priv->bar1_deferred)
        return;
    nv_rs_rmapi_node_lock();
    mutex_lock(&priv->lock);
    nv_rs_dmabuf_bar1_put_locked(priv);
    mutex_unlock(&priv->lock);
    nv_rs_rmapi_node_unlock();
}

static const struct vm_operations_struct nv_rs_dmabuf_vm_ops = {
    .open = nv_rs_dmabuf_vm_open,
    .close = nv_rs_dmabuf_vm_close,
    .fault = nv_rs_dmabuf_vm_fault,
};

static int nv_rs_dmabuf_mmap(struct dma_buf *dmabuf, struct vm_area_struct *vma)
{
    struct nv_rs_dmabuf_priv *priv = dmabuf->priv;
    u64 req_off, req_len;
    int ret = 0;

    if (!priv)
        return -EINVAL;

    if (priv->bar1_deferred)
        nv_rs_rmapi_node_lock();
    mutex_lock(&priv->lock);
    if (!priv->allow_mmap) {
        ret = -EPERM;
        goto out_unlock;
    }
    if (priv->revoked) {
        ret = -ENODEV;
        goto out_unlock;
    }
    if (priv->filled_objects != priv->total_objects ||
        priv->filled_size != priv->total_size) {
        ret = -EINVAL;
        goto out_unlock;
    }

    /* Shared mappings only: a private one may be COW (VM_MAYWRITE without VM_SHARED, the fd is
     * O_RDWR), and vmf_insert_pfn() BUG()s on a COW VM_PFNMAP mapping. */
    if (!(vma->vm_flags & VM_SHARED)) {
        ret = -EINVAL;
        goto out_unlock;
    }
    req_off = (u64)vma->vm_pgoff << PAGE_SHIFT;
    req_len = (u64)(vma->vm_end - vma->vm_start);
    if (req_len == 0 || req_off >= priv->total_size || req_len > priv->total_size - req_off) {
        ret = -EINVAL;
        goto out_unlock;
    }
    ret = nv_rs_dmabuf_bar1_get_locked(priv);
    if (ret)
        goto out_unlock;

    vma->vm_page_prot = pgprot_writecombine(vma->vm_page_prot);
#if defined(NV_RS_HAVE_VMA_FLAGS_SET_WORD)
    vma_flags_set_word(&vma->flags, VM_IO | VM_PFNMAP | VM_DONTEXPAND | VM_DONTDUMP);
#elif defined(NV_RS_HAVE_VM_FLAGS_SET) || LINUX_VERSION_CODE >= KERNEL_VERSION(6, 3, 0)
    vm_flags_set(vma, VM_IO | VM_PFNMAP | VM_DONTEXPAND | VM_DONTDUMP);
#else
    vma->vm_flags |= VM_IO | VM_PFNMAP | VM_DONTEXPAND | VM_DONTDUMP;
#endif
    vma->vm_ops = &nv_rs_dmabuf_vm_ops;
    vma->vm_private_data = priv;

out_unlock:
    mutex_unlock(&priv->lock);
    if (priv->bar1_deferred)
        nv_rs_rmapi_node_unlock();
    return ret;
}

/* Keeps the GPU of a new dma-buf out of runtime suspend. It never resumes the GPU: the PCI device
 * may have been bound again since the caller chose it. -EAGAIN asks the caller to wake its binding. */
static int nv_rs_dmabuf_pm_hold(struct nv_rs_dmabuf_priv *priv)
{
    int rc = nv_rs_pci_dev_power_get_if_active(priv->pdev);

    /* Negative: runtime PM is disabled, so there is nothing to hold, unless its error recovery is
     * about to enable it again. */
    if (rc == 0 || (rc < 0 && nv_rs_pci_dev_pm_may_need_wake(priv->pdev)))
        return -EAGAIN;
    priv->pm_held = rc > 0;
    return 0;
}

static void nv_rs_dmabuf_pm_drop(struct nv_rs_dmabuf_priv *priv)
{
    if (priv->pm_held) {
        priv->pm_held = false;
        nv_rs_pci_dev_power_put_autosuspend(priv->pdev);
    }
}

static void nv_rs_dmabuf_free_priv(struct nv_rs_dmabuf_priv *priv)
{
    WARN_ON_ONCE(priv->bar1_deferred && priv->placed);
    nv_rs_dmabuf_pm_drop(priv);
    pci_dev_put(priv->pdev);
    kvfree(priv->placed);
    kvfree(priv->pins);
    kvfree(priv->extents);
    mutex_destroy(&priv->lock);
    kfree(priv);
}

/* Released dma-bufs whose pins are still held wait here (on their `list`) for the work item to
 * drop the pins under nv_rs_rmapi_lock: a dma-buf can be released with that lock held (the last
 * reference may be the one a revoke or an append took). */
static LIST_HEAD(nv_rs_dmabuf_unpin_list);
static DEFINE_SPINLOCK(nv_rs_dmabuf_unpin_lock);

static void nv_rs_dmabuf_unpin_work_fn(struct work_struct *work)
{
    for (;;) {
        struct nv_rs_dmabuf_priv *priv;

        spin_lock(&nv_rs_dmabuf_unpin_lock);
        priv = list_first_entry_or_null(&nv_rs_dmabuf_unpin_list, struct nv_rs_dmabuf_priv, list);
        if (priv)
            list_del_init(&priv->list);
        spin_unlock(&nv_rs_dmabuf_unpin_lock);
        if (!priv)
            break;
        nv_rs_rmapi_node_lock();
        mutex_lock(&priv->lock);
        nv_rs_dmabuf_bar1_release_locked(priv);
        mutex_unlock(&priv->lock);
        nv_rs_dmabuf_unpin_pins_locked(priv->pins, priv->filled_objects);
        nv_rs_rmapi_node_unlock();
        nv_rs_dmabuf_free_priv(priv);
    }
}
static DECLARE_WORK(nv_rs_dmabuf_unpin_work, nv_rs_dmabuf_unpin_work_fn);

void nv_rs_dmabuf_flush_unpins(void)
{
    flush_work(&nv_rs_dmabuf_unpin_work);
}

static void nv_rs_dmabuf_release(struct dma_buf *dmabuf)
{
    struct nv_rs_dmabuf_priv *priv = dmabuf->priv;

    if (!priv)
        return;

    /* Leaving the list and queuing the unpin happen in one hold of the list lock: a GPU-removal
     * revoke that finds the dma-buf gone from the list then finds its pins queued, and flushes
     * them before the GPU leaves the RM. Without pins the runtime-PM hold goes here too, before
     * the device can be bound again. The count drops last: a revoke that reads 0 skips the lock. */
    mutex_lock(&nv_rs_dmabuf_list_lock);
    if (!list_empty(&priv->list))
        list_del_init(&priv->list);
    if (priv->pins && priv->filled_objects && !priv->pins_dropped) {
        spin_lock(&nv_rs_dmabuf_unpin_lock);
        list_add_tail(&priv->list, &nv_rs_dmabuf_unpin_list);
        spin_unlock(&nv_rs_dmabuf_unpin_lock);
        schedule_work(&nv_rs_dmabuf_unpin_work);
        priv = NULL;
    } else {
        nv_rs_dmabuf_pm_drop(priv);
    }
    atomic_dec(&nv_rs_dmabuf_live_count);
    atomic_inc(&nv_rs_dmabuf_release_seq);
    mutex_unlock(&nv_rs_dmabuf_list_lock);
    wake_up_all(&nv_rs_dmabuf_release_wq);
    if (priv)
        nv_rs_dmabuf_free_priv(priv);
}

/* pin/unpin make this a dynamic exporter. Before 6.16 ("dma-buf: stop mapping sg_tables on
 * attach") a static exporter with a dynamic importer gets its mapping cached at attach time, and
 * the importer's unmap of the cached table never reaches unmap_dma_buf: `mapped` would stay up
 * until detach and a revoke would wait for it. A placement does not move while an importer has it
 * mapped, so a pin has nothing to hold in place — however, non-revocable pinned importers (such as ib_umem_dmabuf_attach_pinned_ops
 * with a warning-only move_notify, or kernels without CONFIG_DMABUF_MOVE_NOTIFY) cannot drain
 * their mappings on revoke. Only allow pin() when dma_buf_attach_revocable() guarantees bounded
 * revocation; verified drain-on-notify unpinned dynamic peer2peer importers (amdgpu,
 * mlx5_core ODP RDMA, nvme) do not call pin() and remain admitted when dmabuf_p2p_dynamic=1. */
static int nv_rs_dmabuf_pin(struct dma_buf_attachment *attachment)
{
#if defined(NV_RS_HAVE_DMABUF_ATTACH_REVOCABLE)
    if (dma_buf_attach_revocable(attachment))
        return 0;
#endif
    return -EOPNOTSUPP;
}

static void nv_rs_dmabuf_unpin(struct dma_buf_attachment *attachment)
{
}

static const struct dma_buf_ops nv_rs_dmabuf_ops = {
    .attach = nv_rs_dmabuf_attach,
    .pin = nv_rs_dmabuf_pin,
    .unpin = nv_rs_dmabuf_unpin,
    .detach = nv_rs_dmabuf_detach,
    .map_dma_buf = nv_rs_dmabuf_map,
    .unmap_dma_buf = nv_rs_dmabuf_unmap,
    .mmap = nv_rs_dmabuf_mmap,
    .release = nv_rs_dmabuf_release,
};

/* Validate a batch of extents against the bytes the dma-buf still has room for; returns its size
 * or 0 when it does not fit. */
static u64 nv_rs_dmabuf_batch_size(const struct nv_rs_dmabuf_extent *extents, u32 num_extents,
                                   u64 room)
{
    u64 batch = 0;
    u32 i;

    for (i = 0; i < num_extents; i++) {
        if (extents[i].size == 0 || (extents[i].size & (PAGE_SIZE - 1)) ||
            (extents[i].bar1_phys & (PAGE_SIZE - 1)) || extents[i].size > room - batch)
            return 0;
        batch += extents[i].size;
    }
    return batch;
}

/* Make room for `more` extents after the filled ones. */
static int nv_rs_dmabuf_reserve_extents(struct nv_rs_dmabuf_priv *priv, u32 more)
{
    struct nv_rs_dmabuf_extent *grown;
    u32 cap;

    /* the whole dma-buf, not only one call's batch: appends would otherwise grow it unbounded */
    if (more > NV_RS_DMABUF_MAX_EXTENTS - priv->num_extents)
        return -EINVAL;
    if (priv->num_extents + more <= priv->cap_extents)
        return 0;
    cap = min_t(u32, max_t(u32, priv->num_extents + more, priv->cap_extents * 2),
                NV_RS_DMABUF_MAX_EXTENTS);
    grown = kvmalloc_array(cap, sizeof(*grown), GFP_KERNEL_ACCOUNT);
    if (!grown)
        return -ENOMEM;
    if (priv->num_extents)
        memcpy(grown, priv->extents, (size_t)priv->num_extents * sizeof(*grown));
    kvfree(priv->extents);
    priv->extents = grown;
    priv->cap_extents = cap;
    return 0;
}

/* Room for `more` pins after the filled ones. The array grows with the objects actually
 * appended, not to the declared total up front: an export left incomplete holds only what it
 * was given. Charged to the caller's memory cgroup, as the extents are. */
static int nv_rs_dmabuf_reserve_pins(struct nv_rs_dmabuf_priv *priv, u32 more)
{
    struct nv_rs_dmabuf_pin *grown;
    u32 cap;

    if (more > priv->total_objects - priv->filled_objects)
        return -EINVAL;
    if (priv->filled_objects + more <= priv->cap_pins)
        return 0;
    cap = min_t(u32, max_t(u32, priv->filled_objects + more, priv->cap_pins * 2),
                priv->total_objects);
    grown = kvmalloc_array(cap, sizeof(*grown), GFP_KERNEL_ACCOUNT);
    if (!grown)
        return -ENOMEM;
    if (priv->filled_objects)
        memcpy(grown, priv->pins, (size_t)priv->filled_objects * sizeof(*grown));
    kvfree(priv->pins);
    priv->pins = grown;
    priv->cap_pins = cap;
    return 0;
}

static bool nv_rs_dmabuf_pins_have_dyn_bar1(const struct nv_rs_dmabuf_pin *pins, u32 num_pins)
{
    u32 i;

    if (!pins)
        return false;
    for (i = 0; i < num_pins; i++) {
        if (pins[i].dyn_bar1_cookie != 0 ||
            pins[i].bar1_deferred == NV_RS_DMABUF_BAR1_DEFERRED_DYNAMIC)
            return true;
    }
    return false;
}

/* The extents of one dma-buf are all VRAM offsets or all bus addresses: a VRAM offset taken for a bus address
 * would hand out system memory. */
static bool nv_rs_dmabuf_pins_deferred_is(const struct nv_rs_dmabuf_pin *pins, u32 num_pins,
                                          bool deferred)
{
    u32 i;

    for (i = 0; i < num_pins; i++) {
        if ((pins[i].bar1_deferred != NV_RS_DMABUF_BAR1_PLACED) != deferred)
            return false;
    }
    return true;
}

/* Lock order: mmap_lock -> dma_resv -> nv_rs_rmapi_lock -> priv->lock. An importer maps and
 * unmaps with the reservation held; .mmap and VMA close run under mmap_lock.
 * stock divergence SD-34: a CPU mmap places the export and holds it, not only an importer map. */

/* Releases a deferred BAR1 placement. With nv_rs_rmapi_lock and priv->lock held. */
static void nv_rs_dmabuf_bar1_release_locked(struct nv_rs_dmabuf_priv *priv)
{
    if (!priv->placed)
        return;
    nv_rs_rmapi_dmabuf_bar1_unmap(priv->gpu_id, priv->bar1_cookie);
    kvfree(priv->placed);
    priv->placed = NULL;
    priv->num_placed = 0;
    priv->bar1_cookie = 0;
}

/* Places a deferred export into BAR1 on the first hold. Later holds reuse that placement.
 * With nv_rs_rmapi_lock and priv->lock held. */
static int nv_rs_dmabuf_bar1_get_locked(struct nv_rs_dmabuf_priv *priv)
{
    struct nv_rs_dmabuf_range *vram;
    struct nv_rs_dmabuf_range *bar1;
    struct nv_rs_dmabuf_extent *placed;
    resource_size_t bar1_start, bar1_len;
    u64 cookie = 0;
    u32 n = 0, cap, i;
    u32 st;

    if (!priv->bar1_deferred)
        return 0;
    if (priv->bar1_holds) {
        if (priv->bar1_holds == U32_MAX)
            return -EOVERFLOW;
        priv->bar1_holds++;
        return 0;
    }
    if (!priv->pdev || !pci_device_is_present(priv->pdev))
        return -ENODEV;
    bar1_start = pci_resource_start(priv->pdev, nv_rs_pci_bar_index(priv->pdev, 1));
    bar1_len = pci_resource_len(priv->pdev, nv_rs_pci_bar_index(priv->pdev, 1));
    if (!bar1_start)
        return -ENODEV;

    vram = kvmalloc_array(priv->num_extents, sizeof(*vram), GFP_KERNEL);
    if (!vram)
        return -ENOMEM;
    for (i = 0; i < priv->num_extents; i++) {
        vram[i].bar1_offset = (u64)priv->extents[i].bar1_phys;
        vram[i].size = priv->extents[i].size;
    }

    cap = priv->num_extents;
    for (;;) {
        bar1 = kvmalloc_array(cap, sizeof(*bar1), GFP_KERNEL);
        if (!bar1) {
            kvfree(vram);
            return -ENOMEM;
        }
        st = nv_rs_rmapi_dmabuf_bar1_map(priv->gpu_id, vram, priv->num_extents, bar1, cap,
                                         &cookie, &n);
        if (st != 0x00000002u)
            break;
        kvfree(bar1);
        if (n <= cap || n > NV_RS_DMABUF_MAX_EXTENTS) {
            kvfree(vram);
            return -EOPNOTSUPP;
        }
        cap = n;
    }
    kvfree(vram);
    if (st == 0x00000051u) {
        kvfree(bar1);
        return -ENOMEM;
    }
    if (st == 0x0000001au) {
        kvfree(bar1);
        return -ENOSPC;
    }
    if (st == 0x00000056u) {
        kvfree(bar1);
        return -ENODEV;
    }
    if (st != 0) {
        kvfree(bar1);
        return -EIO;
    }

    placed = kvmalloc_array(n, sizeof(*placed), GFP_KERNEL);
    if (!placed) {
        nv_rs_rmapi_dmabuf_bar1_unmap(priv->gpu_id, cookie);
        kvfree(bar1);
        return -ENOMEM;
    }
    for (i = 0; i < n; i++) {
        if ((bar1[i].bar1_offset & (PAGE_SIZE - 1)) || bar1[i].bar1_offset >= (u64)bar1_len ||
            bar1[i].size > (u64)bar1_len - bar1[i].bar1_offset) {
            nv_rs_rmapi_dmabuf_bar1_unmap(priv->gpu_id, cookie);
            kvfree(placed);
            kvfree(bar1);
            return -EIO;
        }
        placed[i].bar1_phys = bar1_start + (resource_size_t)bar1[i].bar1_offset;
        placed[i].size = bar1[i].size;
    }
    kvfree(bar1);
    priv->placed = placed;
    priv->num_placed = n;
    priv->bar1_cookie = cookie;
    priv->bar1_holds = 1;
    return 0;
}

static void nv_rs_dmabuf_bar1_put_locked(struct nv_rs_dmabuf_priv *priv)
{
    if (!priv->bar1_deferred || WARN_ON_ONCE(!priv->bar1_holds))
        return;
    if (--priv->bar1_holds == 0)
        nv_rs_dmabuf_bar1_release_locked(priv);
}

static const struct nv_rs_dmabuf_extent *nv_rs_dmabuf_map_extents(const struct nv_rs_dmabuf_priv *priv,
                                                                  u32 *num)
{
    if (priv->bar1_deferred) {
        *num = priv->num_placed;
        return priv->placed;
    }
    *num = priv->num_extents;
    return priv->extents;
}

/* pins == NULL is the raw BAR1 export (no RM memory, one object). */
static bool nv_rs_dmabuf_removing_locked(struct pci_dev *pdev)
{
    struct nv_rs_dmabuf_removal *r;

    lockdep_assert_held(&nv_rs_dmabuf_list_lock);
    list_for_each_entry(r, &nv_rs_dmabuf_removals, list) {
        if (r->pdev == pdev)
            return true;
    }
    return false;
}

enum nv_rs_dmabuf_revoke_scope {
    NV_RS_DMABUF_REVOKE_ALL = 0,
    NV_RS_DMABUF_REVOKE_DYN_BAR1,
    NV_RS_DMABUF_REVOKE_BAR1_ABOVE,
};

/* Whether a BAR1 address of the export lies outside the static window [0, static_end). A deferred
 * export without a hold has none: its next map places it by the border of that time. A hold with a
 * cookie reaches into the dynamic window by design; the runtime stop revokes it. With priv->lock
 * held. */
static bool nv_rs_dmabuf_bar1_above_locked(const struct nv_rs_dmabuf_priv *priv,
                                           resource_size_t bar1_start,
                                           u64 static_end)
{
    const struct nv_rs_dmabuf_extent *extents;
    u32 num = 0, i;

    if (priv->has_dyn_bar1 || priv->bar1_cookie)
        return false;
    extents = nv_rs_dmabuf_map_extents(priv, &num);
    if (!extents)
        return false;
    if (!bar1_start)
        return true;
    for (i = 0; i < num; i++) {
        u64 phys = (u64)extents[i].bar1_phys;
        u64 off;

        if (phys < (u64)bar1_start)
            return true;
        off = phys - (u64)bar1_start;
        if (off >= static_end || extents[i].size > static_end - off)
            return true;
    }
    return false;
}

static bool nv_rs_dmabuf_matches_revoke(struct nv_rs_dmabuf_priv *priv,
                                        struct pci_dev *pdev,
                                        enum nv_rs_dmabuf_revoke_scope scope,
                                        resource_size_t bar1_start,
                                        u64 static_end)
{
    bool match = false;

    if (priv->pdev != pdev)
        return false;
    /* A map or its release changes the placement under priv->lock. */
    mutex_lock(&priv->lock);
    switch (scope) {
    case NV_RS_DMABUF_REVOKE_ALL:
        match = true;
        break;
    case NV_RS_DMABUF_REVOKE_DYN_BAR1:
        /* An export that was all static when it was created is placed in the dynamic window if the
         * border has moved below it since: then only the cookie tells. */
        match = priv->has_dyn_bar1 || priv->bar1_cookie;
        break;
    case NV_RS_DMABUF_REVOKE_BAR1_ABOVE:
        match = nv_rs_dmabuf_bar1_above_locked(priv, bar1_start, static_end);
        break;
    }
    mutex_unlock(&priv->lock);
    return match;
}

static struct dma_buf *nv_rs_dmabuf_create_internal(
    struct pci_dev *pdev,
    u64 owner,
    u32 h_client,
    u32 gpu_id,
    u32 total_objects,
    u64 total_size,
    bool allow_mmap,
    const struct nv_rs_dmabuf_extent *extents,
    u32 num_extents,
    const struct nv_rs_dmabuf_pin *pins,
    u32 num_pins)
{
    DEFINE_DMA_BUF_EXPORT_INFO(exp_info);
    struct nv_rs_dmabuf_priv *priv;
    struct dma_buf *dmabuf;
    u64 batch_size;
    bool has_dyn_bar1;
    int error;

    if (!pins)
        num_pins = total_objects;
    if (!pdev || !extents || total_objects == 0 ||
        total_objects > NV_RS_DMABUF_MAX_OBJECTS ||
        num_extents == 0 || num_pins == 0 || num_pins > total_objects ||
        total_size == 0 || (total_size & (PAGE_SIZE - 1)))
        return ERR_PTR(-EINVAL);
    if (pins && !nv_rs_dmabuf_pins_deferred_is(pins, num_pins, pins[0].bar1_deferred != 0))
        return ERR_PTR(-EINVAL);

    batch_size = nv_rs_dmabuf_batch_size(extents, num_extents, total_size);
    if (batch_size == 0 || (num_pins == total_objects && batch_size != total_size))
        return ERR_PTR(-EINVAL);

    priv = kzalloc(sizeof(*priv), GFP_KERNEL_ACCOUNT);
    if (!priv)
        return ERR_PTR(-ENOMEM);
    INIT_LIST_HEAD(&priv->list);
    mutex_init(&priv->lock);
    init_waitqueue_head(&priv->unmap_wq);
    if (nv_rs_dmabuf_reserve_extents(priv, num_extents))
        goto err_free;
    if (pins) {
        priv->total_objects = total_objects;
        if (nv_rs_dmabuf_reserve_pins(priv, num_pins))
            goto err_free;
        memcpy(priv->pins, pins, (size_t)num_pins * sizeof(*pins));
    }

    priv->pdev = pci_dev_get(pdev);
    priv->owner = owner;
    priv->h_client = h_client;
    priv->gpu_id = gpu_id;
    priv->total_objects = total_objects;
    priv->filled_objects = num_pins;
    priv->total_size = total_size;
    priv->filled_size = batch_size;
    priv->allow_mmap = allow_mmap;
    has_dyn_bar1 = nv_rs_dmabuf_pins_have_dyn_bar1(pins, num_pins);
    priv->has_dyn_bar1 = has_dyn_bar1;
    priv->bar1_deferred = pins && pins[0].bar1_deferred;
    memcpy(priv->extents, extents, (size_t)num_extents * sizeof(*extents));
    priv->num_extents = num_extents;

    exp_info.ops = &nv_rs_dmabuf_ops;
    exp_info.size = total_size;
    exp_info.flags = O_RDWR | O_CLOEXEC;
    exp_info.priv = priv;

    /* Held from the removal/runtime-live/static-limit check to the list insertion: a removal,
     * dynamic-BAR1 runtime revoke, or hybrid static-limit publication either already closed
     * admission (refused here) or runs later and finds the dma-buf listed. */
    mutex_lock(&nv_rs_dmabuf_list_lock);
    if (nv_rs_dmabuf_removing_locked(pdev) ||
        (has_dyn_bar1 && !nv_rs_rmapi_dyn_bar1_is_live(gpu_id))) {
        mutex_unlock(&nv_rs_dmabuf_list_lock);
        /* the pins go back to the caller */
        nv_rs_dmabuf_free_priv(priv);
        return ERR_PTR(-ENODEV);
    }
    if (!pins) {
        u64 static_limit = 0;

        if (nv_rs_rmapi_pdev_bar1_static_limit(pdev, &static_limit)) {
            resource_size_t bar1_start =
                pci_resource_start(pdev, nv_rs_pci_bar_index(pdev, 1));
            bool above;

            mutex_lock(&priv->lock);
            above = nv_rs_dmabuf_bar1_above_locked(priv, bar1_start, static_limit);
            mutex_unlock(&priv->lock);
            if (above) {
                mutex_unlock(&nv_rs_dmabuf_list_lock);
                nv_rs_dmabuf_free_priv(priv);
                return ERR_PTR(-ERANGE);
            }
        }
    }
    /* Taken and, if the export fails, given back under the list lock, as in the release. */
    error = nv_rs_dmabuf_pm_hold(priv);
    if (error) {
        mutex_unlock(&nv_rs_dmabuf_list_lock);
        nv_rs_dmabuf_free_priv(priv);
        return ERR_PTR(error);
    }
    dmabuf = dma_buf_export(&exp_info);
    if (IS_ERR(dmabuf)) {
        nv_rs_dmabuf_pm_drop(priv);
        mutex_unlock(&nv_rs_dmabuf_list_lock);
        nv_rs_dmabuf_free_priv(priv);
        return dmabuf;
    }

    priv->dmabuf = dmabuf;
    atomic_inc(&nv_rs_dmabuf_live_count);
    list_add_tail(&priv->list, &nv_rs_dmabuf_list);
    mutex_unlock(&nv_rs_dmabuf_list_lock);
    return dmabuf;

err_free:
    kvfree(priv->pins);
    kvfree(priv->extents);
    mutex_destroy(&priv->lock);
    kfree(priv);
    return ERR_PTR(-ENOMEM);
}

struct dma_buf *nv_rs_dmabuf_export_create(struct pci_dev *pdev,
                                           u64 owner,
                                           u32 h_client,
                                           u32 gpu_id,
                                           u32 total_objects,
                                           u64 total_size,
                                           bool allow_mmap,
                                           const struct nv_rs_dmabuf_extent *extents,
                                           u32 num_extents,
                                           const struct nv_rs_dmabuf_pin *pins,
                                           u32 num_pins)
{
    if (!pins)
        return ERR_PTR(-EINVAL);
    return nv_rs_dmabuf_create_internal(pdev, owner, h_client, gpu_id, total_objects,
                                        total_size, allow_mmap, extents, num_extents, pins,
                                        num_pins);
}

int nv_rs_dmabuf_reserve_fd(struct nv_rs_dmabuf_pending *pending, struct dma_buf *dmabuf)
{
    int fd = get_unused_fd_flags(O_CLOEXEC);

    if (fd < 0) {
        dma_buf_put(dmabuf);
        return fd;
    }
    pending->dmabuf = dmabuf;
    pending->fd = fd;
    return fd;
}

void nv_rs_dmabuf_publish_fd(struct nv_rs_dmabuf_pending *pending, bool delivered)
{
    if (!pending->dmabuf)
        return;
    if (delivered) {
        fd_install(pending->fd, pending->dmabuf->file);
    } else {
        put_unused_fd(pending->fd);
        dma_buf_put(pending->dmabuf);
    }
    pending->dmabuf = NULL;
}

int nv_rs_dmabuf_export_append_fd(int fd,
                                  u64 owner,
                                  u32 h_client,
                                  u32 gpu_id,
                                  u32 total_objects,
                                  u32 index,
                                  const struct nv_rs_dmabuf_extent *extents,
                                  u32 num_extents,
                                  const struct nv_rs_dmabuf_pin *pins,
                                  u32 num_pins)
{
    struct dma_buf *dmabuf;
    struct nv_rs_dmabuf_priv *priv;
    u64 batch_size;
    bool batch_has_dyn;
    bool list_locked = false;
    int ret = 0;

    if (fd < 0 || !extents || num_extents == 0 || !pins || num_pins == 0)
        return -EINVAL;

    dmabuf = dma_buf_get(fd);
    if (IS_ERR(dmabuf))
        return PTR_ERR(dmabuf);

    if (dmabuf->ops != &nv_rs_dmabuf_ops || !dmabuf->priv) {
        dma_buf_put(dmabuf);
        return -EINVAL;
    }

    batch_has_dyn = nv_rs_dmabuf_pins_have_dyn_bar1(pins, num_pins);
    priv = dmabuf->priv;
    if (batch_has_dyn) {
        mutex_lock(&nv_rs_dmabuf_list_lock);
        list_locked = true;
    }
    mutex_lock(&priv->lock);
    if (priv->revoked || (batch_has_dyn && !nv_rs_rmapi_dyn_bar1_is_live(gpu_id))) {
        ret = -ENODEV;
        goto out_unlock;
    }
    if (!priv->pins || priv->owner != owner || priv->h_client != h_client ||
        priv->gpu_id != gpu_id || priv->total_objects != total_objects ||
        index != priv->filled_objects ||
        num_pins > priv->total_objects - priv->filled_objects ||
        !nv_rs_dmabuf_pins_deferred_is(pins, num_pins, priv->bar1_deferred)) {
        ret = -EINVAL;
        goto out_unlock;
    }

    batch_size = nv_rs_dmabuf_batch_size(extents, num_extents,
                                         priv->total_size - priv->filled_size);
    if (batch_size == 0 ||
        (priv->filled_objects + num_pins == priv->total_objects &&
         priv->filled_size + batch_size != priv->total_size)) {
        ret = -EINVAL;
        goto out_unlock;
    }
    ret = nv_rs_dmabuf_reserve_extents(priv, num_extents);
    if (ret)
        goto out_unlock;
    ret = nv_rs_dmabuf_reserve_pins(priv, num_pins);
    if (ret)
        goto out_unlock;

    /* Publish has_dyn_bar1 only after all fallible reservations succeed, while still holding
     * list_lock -> priv->lock so a failed append leaves a static-only export intact and a
     * committed dynamic append cannot escape a concurrent runtime revoke scan. */
    if (batch_has_dyn)
        priv->has_dyn_bar1 = true;

    memcpy(&priv->extents[priv->num_extents], extents, (size_t)num_extents * sizeof(*extents));
    priv->num_extents += num_extents;
    memcpy(&priv->pins[index], pins, (size_t)num_pins * sizeof(*pins));
    priv->filled_objects += num_pins;
    priv->filled_size += batch_size;

out_unlock:
    mutex_unlock(&priv->lock);
    if (list_locked)
        mutex_unlock(&nv_rs_dmabuf_list_lock);
    dma_buf_put(dmabuf);
    return ret;
}

/* dma_buf_invalidate_mappings() returning does not mean the importers stopped (see its
 * kernel-doc): wait until the fences on the reservation object retire, then until every
 * mapping has been unmapped. Only revocable importers can attach, and they unmap in bounded
 * time after the invalidation; the NVMe dma-buf I/O path has already drained its I/O and
 * unmapped when the invalidation returns. Map refuses a revoked buffer, so the count only
 * falls. */
static void nv_rs_dmabuf_wait_idle(struct dma_buf *dmabuf, struct nv_rs_dmabuf_priv *priv)
{
#ifdef NV_RS_HAVE_DMA_RESV_USAGE
    dma_resv_wait_timeout(dmabuf->resv, DMA_RESV_USAGE_BOOKKEEP, false, MAX_SCHEDULE_TIMEOUT);
#else
    dma_resv_wait_timeout(dmabuf->resv, true, false, MAX_SCHEDULE_TIMEOUT);
#endif
    while (!wait_event_timeout(priv->unmap_wq, READ_ONCE(priv->mapped) == 0, 10 * HZ))
        pr_warn("nvidia_rs: dma-buf revoke: still waiting for %u importer mapping(s) to be unmapped\n",
                READ_ONCE(priv->mapped));
}

/* Dma-bufs revoked by nv_rs_dmabuf_revoke_all() that still hold pins, each with a reference,
 * until nv_rs_dmabuf_drop_pdev_pins() drops the pins under nv_rs_rmapi_lock. */
static LIST_HEAD(nv_rs_dmabuf_revoked_list);

/* Whether a matching dma-buf over `pdev` is still on the live list. After the revoke's scan
 * only those whose last reference was already going remain: their release has not reached the
 * list yet. */
static bool nv_rs_dmabuf_pdev_listed(struct pci_dev *pdev,
                                     enum nv_rs_dmabuf_revoke_scope scope,
                                     resource_size_t bar1_start,
                                     u64 static_end,
                                     int *seq)
{
    struct nv_rs_dmabuf_priv *priv;
    bool listed = false;

    mutex_lock(&nv_rs_dmabuf_list_lock);
    *seq = atomic_read(&nv_rs_dmabuf_release_seq);
    list_for_each_entry(priv, &nv_rs_dmabuf_list, list) {
        if (nv_rs_dmabuf_matches_revoke(priv, pdev, scope, bar1_start, static_end)) {
            listed = true;
            break;
        }
    }
    mutex_unlock(&nv_rs_dmabuf_list_lock);
    return listed;
}

/* Revokes every matching dma-buf over `pdev` in passes, so that one slow importer does not keep
 * the others reading: first mark them all revoked (attach, map and faults refuse from then on)
 * and zap their CPU mappings, then invalidate their importers (those whose reservation object is
 * free first), and only then wait for each to go idle. One that still holds pins goes on the
 * revoked list with its reference. Admission is already closed before entering (device removal,
 * dyn_bar1_runtime_live=false, or dyn_bar1_static_end published; an export of video memory also
 * needs a started GPU to resolve it, whose window ends where it was published), so a single scan
 * finds them all; one already being released is waited for until its release has queued its pins, which the
 * caller flushes. */
static void nv_rs_dmabuf_revoke_all(struct pci_dev *pdev,
                                    enum nv_rs_dmabuf_revoke_scope scope,
                                    u64 static_end)
{
    struct nv_rs_dmabuf_priv *priv, *tmp;
    resource_size_t bar1_start = 0;
    LIST_HEAD(revoking);
    int seq;

    if (scope == NV_RS_DMABUF_REVOKE_BAR1_ABOVE)
        bar1_start = pci_resource_start(pdev, nv_rs_pci_bar_index(pdev, 1));

    mutex_lock(&nv_rs_dmabuf_revoke_lock);
    if (!atomic_read(&nv_rs_dmabuf_live_count)) {
        mutex_unlock(&nv_rs_dmabuf_revoke_lock);
        return;
    }

    mutex_lock(&nv_rs_dmabuf_list_lock);
    list_for_each_entry_safe(priv, tmp, &nv_rs_dmabuf_list, list) {
        if (!nv_rs_dmabuf_matches_revoke(priv, pdev, scope, bar1_start, static_end))
            continue;
        mutex_lock(&priv->lock);
        priv->revoked = true;
        mutex_unlock(&priv->lock);
        /* A dma-buf with no reference left stays listed until its release takes it off. */
        if (nv_rs_dmabuf_try_get(priv->dmabuf))
            list_move_tail(&priv->list, &revoking);
    }
    mutex_unlock(&nv_rs_dmabuf_list_lock);

    /* Zap CPU mappings (bAllowMmap): a later access faults, sees `revoked` and gets SIGBUS
     * instead of reaching a GPU that is gone. This takes no lock an importer holds. */
    list_for_each_entry(priv, &revoking, list) {
        struct dma_buf *dmabuf = priv->dmabuf;

        if (dmabuf->file && dmabuf->file->f_mapping)
            unmap_mapping_range(dmabuf->file->f_mapping, 0, 0, 1);
    }
    /* Invalidate the importers' mappings, first of the dma-bufs whose reservation object is
     * free, so that one an importer holds does not delay the others. */
    list_for_each_entry(priv, &revoking, list) {
        struct dma_buf *dmabuf = priv->dmabuf;

        if (!dma_resv_trylock(dmabuf->resv))
            continue;
        nv_rs_dmabuf_invalidate(dmabuf);
        dma_resv_unlock(dmabuf->resv);
        priv->revoke_invalidated = true;
    }
    list_for_each_entry(priv, &revoking, list) {
        struct dma_buf *dmabuf = priv->dmabuf;

        if (priv->revoke_invalidated)
            continue;
        dma_resv_lock(dmabuf->resv, NULL);
        nv_rs_dmabuf_invalidate(dmabuf);
        dma_resv_unlock(dmabuf->resv);
        priv->revoke_invalidated = true;
    }

    /* The references held keep release away from priv->list until the dma_buf_put below. */
    list_for_each_entry_safe(priv, tmp, &revoking, list) {
        struct dma_buf *dmabuf = priv->dmabuf;

        nv_rs_dmabuf_wait_idle(dmabuf, priv);
        /* Importers are drained and mappings revoked; retire the runtime-PM hold now so a
         * lingering revoked dma-buf fd from an old binding cannot block RTD3 after rebind. */
        mutex_lock(&priv->lock);
        nv_rs_dmabuf_pm_drop(priv);
        mutex_unlock(&priv->lock);
        /* Nothing reaches the memory any more: its frames may go with the GPU. */
        mutex_lock(&nv_rs_dmabuf_list_lock);
        list_del_init(&priv->list);
        if (priv->pins && !priv->pins_dropped) {
            list_add_tail(&priv->list, &nv_rs_dmabuf_revoked_list);
            mutex_unlock(&nv_rs_dmabuf_list_lock);
            continue;
        }
        mutex_unlock(&nv_rs_dmabuf_list_lock);
        dma_buf_put(dmabuf);
    }

    while (nv_rs_dmabuf_pdev_listed(pdev, scope, bar1_start, static_end, &seq))
        wait_event(nv_rs_dmabuf_release_wq, atomic_read(&nv_rs_dmabuf_release_seq) != seq);
    mutex_unlock(&nv_rs_dmabuf_revoke_lock);
}

void nv_rs_dmabuf_revoke_pdev(struct pci_dev *pdev, struct nv_rs_dmabuf_removal *removal)
{
    removal->pdev = pdev;
    mutex_lock(&nv_rs_dmabuf_list_lock);
    list_add_tail(&removal->list, &nv_rs_dmabuf_removals);
    mutex_unlock(&nv_rs_dmabuf_list_lock);

    nv_rs_dmabuf_revoke_all(pdev, NV_RS_DMABUF_REVOKE_ALL, 0);
}

void nv_rs_dmabuf_revoke_dyn_bar1(struct pci_dev *pdev)
{
    if (!pdev)
        return;
    nv_rs_dmabuf_revoke_all(pdev, NV_RS_DMABUF_REVOKE_DYN_BAR1, 0);
}

void nv_rs_dmabuf_revoke_bar1_above(struct pci_dev *pdev, u64 static_end)
{
    if (!pdev)
        return;
    nv_rs_dmabuf_revoke_all(pdev, NV_RS_DMABUF_REVOKE_BAR1_ABOVE, static_end);
}

void nv_rs_dmabuf_drop_pdev_pins(struct pci_dev *pdev)
{
    struct nv_rs_dmabuf_priv *priv, *tmp;
    LIST_HEAD(drop);

    mutex_lock(&nv_rs_dmabuf_list_lock);
    list_for_each_entry_safe(priv, tmp, &nv_rs_dmabuf_revoked_list, list) {
        if (priv->pdev == pdev)
            list_move_tail(&priv->list, &drop);
    }
    mutex_unlock(&nv_rs_dmabuf_list_lock);

    list_for_each_entry_safe(priv, tmp, &drop, list) {
        list_del_init(&priv->list);
        mutex_lock(&priv->lock);
        nv_rs_dmabuf_bar1_release_locked(priv);
        mutex_unlock(&priv->lock);
        nv_rs_dmabuf_unpin_pins_locked(priv->pins, priv->filled_objects);
        priv->pins_dropped = true;
        dma_buf_put(priv->dmabuf);
    }
}

void nv_rs_dmabuf_removal_done(struct nv_rs_dmabuf_removal *removal)
{
    mutex_lock(&nv_rs_dmabuf_list_lock);
    list_del(&removal->list);
    mutex_unlock(&nv_rs_dmabuf_list_lock);
}

struct dma_buf *nv_rs_dmabuf_export_bar1(struct pci_dev *pdev,
                                         u64 bar1_offset,
                                         u64 size)
{
    resource_size_t bar1_start, bar1_len;
    struct nv_rs_dmabuf_extent ext;
    u64 static_limit = 0;

    if (!pdev || size == 0 || (size & (PAGE_SIZE - 1)) || (bar1_offset & (PAGE_SIZE - 1)))
        return ERR_PTR(-EINVAL);

    bar1_start = pci_resource_start(pdev, nv_rs_pci_bar_index(pdev, 1));
    bar1_len = pci_resource_len(pdev, nv_rs_pci_bar_index(pdev, 1));
    if (!bar1_start || bar1_offset >= (u64)bar1_len || size > (u64)bar1_len - bar1_offset)
        return ERR_PTR(-ERANGE);
    if (nv_rs_rmapi_pdev_bar1_static_limit(pdev, &static_limit) &&
        (bar1_offset >= static_limit || size > static_limit - bar1_offset))
        return ERR_PTR(-ERANGE);

    ext.bar1_phys = bar1_start + (resource_size_t)bar1_offset;
    ext.size = size;

    return nv_rs_dmabuf_create_internal(pdev, 0, 0, 0, 1, size, false, &ext, 1, NULL, 0);
}
EXPORT_SYMBOL(nv_rs_dmabuf_export_bar1);

int nv_rs_dmabuf_export_bar1_fd(struct pci_dev *pdev,
                                u64 bar1_offset,
                                u64 size)
{
    struct dma_buf *dmabuf;
    int fd;

    dmabuf = nv_rs_dmabuf_export_bar1(pdev, bar1_offset, size);
    if (IS_ERR(dmabuf))
        return PTR_ERR(dmabuf);

    fd = dma_buf_fd(dmabuf, O_RDWR | O_CLOEXEC);
    if (fd < 0)
        dma_buf_put(dmabuf);
    return fd;
}
EXPORT_SYMBOL(nv_rs_dmabuf_export_bar1_fd);

int nv_rs_p2p_get_pages(struct pci_dev *pdev,
                        u64 bar1_offset,
                        u64 length,
                        struct nv_rs_p2p_page_table **page_table)
{
    resource_size_t bar1_start, bar1_len;
    struct nv_rs_p2p_page_table *pt;
    u64 count, i;

    if (!pdev || !page_table || length == 0)
        return -EINVAL;
    if ((bar1_offset & (NV_RS_P2P_PAGE_SIZE_64KB - 1)) ||
        (length & (NV_RS_P2P_PAGE_SIZE_64KB - 1)))
        return -EINVAL;

    bar1_start = pci_resource_start(pdev, nv_rs_pci_bar_index(pdev, 1));
    bar1_len = pci_resource_len(pdev, nv_rs_pci_bar_index(pdev, 1));
    if (!bar1_start || bar1_offset >= (u64)bar1_len || length > (u64)bar1_len - bar1_offset)
        return -ERANGE;

    count = length / NV_RS_P2P_PAGE_SIZE_64KB;
    if (count == 0 || count > (1ULL << 20))
        return -EINVAL;

    pt = kzalloc(sizeof(*pt), GFP_KERNEL);
    if (!pt)
        return -ENOMEM;

    pt->pages = kcalloc((size_t)count, sizeof(struct nv_rs_p2p_page *), GFP_KERNEL);
    if (!pt->pages) {
        kfree(pt);
        return -ENOMEM;
    }

    pt->version = 0x00010000u;
    pt->page_size = NV_RS_P2P_PAGE_SIZE_64KB;
    pt->entries = (u32)count;

    for (i = 0; i < count; i++) {
        pt->pages[i] = kzalloc(sizeof(struct nv_rs_p2p_page), GFP_KERNEL);
        if (!pt->pages[i]) {
            pt->entries = (u32)i;
            nv_rs_p2p_free_page_table(pt);
            return -ENOMEM;
        }
        pt->pages[i]->physical_address =
            (u64)bar1_start + bar1_offset + i * NV_RS_P2P_PAGE_SIZE_64KB;
        pt->pages[i]->registers_volatile = 0;
    }

    *page_table = pt;
    return 0;
}
EXPORT_SYMBOL(nv_rs_p2p_get_pages);

int nv_rs_p2p_free_page_table(struct nv_rs_p2p_page_table *page_table)
{
    u32 i;
    if (!page_table)
        return -EINVAL;
    if (page_table->pages) {
        for (i = 0; i < page_table->entries; i++)
            kfree(page_table->pages[i]);
        kfree(page_table->pages);
    }
    kfree(page_table);
    return 0;
}
EXPORT_SYMBOL(nv_rs_p2p_free_page_table);

int nv_rs_p2p_put_pages(struct nv_rs_p2p_page_table *page_table)
{
    return nv_rs_p2p_free_page_table(page_table);
}
EXPORT_SYMBOL(nv_rs_p2p_put_pages);
