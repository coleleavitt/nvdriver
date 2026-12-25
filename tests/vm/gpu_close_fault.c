// Guest-only fault injection around the unchanged production DMA close body.
#include <linux/atomic.h>
#include <linux/errno.h>
#include "dma_adapter.h"
#undef nv_rs_dma_context_close
static atomic_t failures = ATOMIC_INIT(0);
void vm_gpu_fail_closes(unsigned int count);
int nv_rs_dma_context_close(struct nv_rs_dma_context *context);
void vm_gpu_fail_closes(unsigned int count) { atomic_set(&failures, count); }
int nv_rs_dma_context_close(struct nv_rs_dma_context *context)
{
    if (atomic_dec_if_positive(&failures) >= 0) return -EBUSY;
    return nv_rs_dma_context_close_inner(context);
}
