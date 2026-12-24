/* SPDX-License-Identifier: MIT */
#ifndef NV_RS_UVM_NODE_H
#define NV_RS_UVM_NODE_H
struct device;
struct mm_struct;
struct vm_area_struct;
struct nv_rs_uvm_handle;
int nv_rs_uvm_node_init(void);
void nv_rs_uvm_node_exit(void);
void nv_rs_uvm_unmap_gpu_dev(struct device *dev);
void nv_rs_uvm_retire_pci_dma(struct device *dev);
void nv_rs_uvm_vid_area_ending(unsigned int gpu_id);
/* Whether a program has a GPU VA space on the GPU. */
bool nv_rs_uvm_gpu_in_use(unsigned int gpu_id);
void nv_rs_uvm_schedule_deferred_drain(void);
/* Whether a streaming DMA mapping of the page at `phys` reaches it without a swiotlb bounce buffer. */
bool nv_rs_uvm_dma_maps_directly(struct device *dev, u64 phys);
/* HMM H3a (uvm_node.c): the bound mm of a VA-space file for the pageable-fault service, and whether a VMA is one of
 * this module's mappings (uvm_vma_is_managed) */
struct mm_struct *nv_rs_uvm_mm_retain(struct nv_rs_uvm_handle *va);
void nv_rs_uvm_mm_release(struct nv_rs_uvm_handle *va);
bool nv_rs_uvm_vma_is_managed(struct vm_area_struct *vma);
/* HMM H3c (uvm_node.c): the GPU side of an HMM block's invalidation, for the notifier (hmm_adapter.c), which holds
 * nv_rs_hmm_lock: cookie is the block nv_rs_hmm_notifier_insert was given. */
void nv_rs_uvm_hmm_invalidate(u64 cookie, u64 start, u64 end);
bool nv_rs_uvm_hmm_cpu_fault_retire(void *block, u64 address);
/* Rust-called UVM/HMM lifecycle and budget callbacks (uvm_node.rs, ga10x.rs). */
void nv_rs_uvm_fault_poll_r620_abandon(void);
u64 nv_rs_uvm_eager_budget_bytes(void);
void nv_rs_uvm_hmm_tree_gone(u32 gpu_id, u64 va_space);
void nv_rs_uvm_hmm_tree_lost(u32 gpu_id, u64 va_space);
void nv_rs_uvm_hmm_gpu_quiesced(u32 gpu_id);
void nv_rs_uvm_hmm_tree_held(u32 gpu_id, u64 va_space);
bool nv_rs_uvm_hmm_range_taken(u32 gpu_id, u64 va_space, u64 start, u64 end);
void nv_rs_uvm_gpu_unpublished(u32 gpu_id);
#endif
