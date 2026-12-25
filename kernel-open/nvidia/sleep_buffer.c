// SPDX-License-Identifier: MIT
#include <linux/dma-mapping.h>
#include <linux/errno.h>
#include <linux/list.h>
#include <linux/mm.h>
#include <linux/sched.h>
#include <linux/slab.h>
#include "dma_adapter.h"
#include "pci_adapter.h"
#include "sleep_buffer.h"

#define NV_RS_SLEEP_MAX_ORDER get_order(2UL << 20)

struct nv_rs_sleep_chunk {
	struct page *page;
	dma_addr_t dma;
	u64 start; /* its offset in the buffer */
	unsigned int order;
};

struct nv_rs_sleep_buffer {
	struct nv_rs_pci *pci;
	struct device *dev;
	struct nv_rs_sleep_chunk *chunks;
	size_t count;
	/* once abandoned */
	struct list_head abandoned;
	u32 gpu_id;
	struct nv_rs_retained retained;
};

static LIST_HEAD(nv_rs_sleep_abandoned);

void nv_rs_sleep_buffer_free(void *handle)
{
	struct nv_rs_sleep_buffer *b = handle;
	size_t i;

	if (!b)
		return;
	for (i = 0; i < b->count; ++i) {
		dma_unmap_page(b->dev, b->chunks[i].dma, PAGE_SIZE << b->chunks[i].order, DMA_BIDIRECTIONAL);
		__free_pages(b->chunks[i].page, b->chunks[i].order);
		cond_resched();
	}
	kvfree(b->chunks);
	nv_rs_pci_put(b->pci);
	kfree(b);
}

void nv_rs_sleep_buffer_abandon(void *handle, u32 gpu_id)
{
	struct nv_rs_sleep_buffer *b = handle;

	b->gpu_id = gpu_id;
	list_add(&b->abandoned, &nv_rs_sleep_abandoned);
}

void nv_rs_sleep_buffer_free_abandoned(u32 gpu_id)
{
	struct nv_rs_sleep_buffer *b, *next;

	list_for_each_entry_safe(b, next, &nv_rs_sleep_abandoned, abandoned) {
		if (b->gpu_id != gpu_id)
			continue;
		list_del(&b->abandoned);
		nv_rs_sleep_buffer_free(b);
	}
}

static void nv_rs_sleep_buffer_free_retained(struct nv_rs_retained *r)
{
	nv_rs_sleep_buffer_free(container_of(r, struct nv_rs_sleep_buffer, retained));
}

void nv_rs_sleep_buffer_retain_abandoned(u32 gpu_id)
{
	struct nv_rs_sleep_buffer *b, *next;

	list_for_each_entry_safe(b, next, &nv_rs_sleep_abandoned, abandoned) {
		struct nv_rs_pci *pci = b->pci;

		if (b->gpu_id != gpu_id)
			continue;
		list_del(&b->abandoned);
		/* The buffer belongs to the other list from here on. */
		b->pci = NULL;
		nv_rs_retain(&b->retained, b->dev, nv_rs_sleep_buffer_free_retained);
		nv_rs_pci_put(pci);
	}
}

int nv_rs_sleep_buffer_alloc(struct nv_rs_pci *pci, u64 bytes, void **out)
{
	struct nv_rs_sleep_buffer *b;
	unsigned int order = NV_RS_SLEEP_MAX_ORDER;
	u64 total = PAGE_ALIGN(bytes), left = total;

	if (!pci || !left || !out)
		return -EINVAL;
	*out = NULL;
	if (!nv_rs_pci_get(pci))
		return -ENODEV;
	b = kzalloc(sizeof(*b), GFP_KERNEL);
	if (!b) {
		nv_rs_pci_put(pci);
		return -ENOMEM;
	}
	b->pci = pci;
	b->dev = nv_rs_pci_device(pci);
	/* enough for a buffer of single pages */
	b->chunks = kvcalloc(left >> PAGE_SHIFT, sizeof(*b->chunks), GFP_KERNEL);
	if (!b->chunks)
		goto fail;
	while (left) {
		struct nv_rs_sleep_chunk *c = &b->chunks[b->count];
		gfp_t gfp = GFP_KERNEL | __GFP_NOWARN;

		while ((PAGE_SIZE << order) > left)
			--order;
		/* no OOM killer: without the memory the GPU is torn down instead */
		gfp |= order ? __GFP_NORETRY | __GFP_COMP : __GFP_RETRY_MAYFAIL;
		c->page = alloc_pages(gfp, order);
		if (!c->page) {
			if (!order)
				goto fail;
			--order;
			continue;
		}
		c->order = order;
		c->start = total - left;
		c->dma = dma_map_page(b->dev, c->page, 0, PAGE_SIZE << order, DMA_BIDIRECTIONAL);
		if (dma_mapping_error(b->dev, c->dma)) {
			__free_pages(c->page, order);
			if (!order)
				goto fail;
			--order; /* a bounce buffer takes less than 2 MiB */
			continue;
		}
		++b->count;
		left -= PAGE_SIZE << order;
		cond_resched();
	}
	*out = b;
	return 0;
fail:
	nv_rs_sleep_buffer_free(b);
	return -ENOMEM;
}

u64 nv_rs_sleep_buffer_chunk(const void *handle, size_t index, u64 *dma)
{
	const struct nv_rs_sleep_buffer *b = handle;

	if (!b || index >= b->count)
		return 0;
	*dma = b->chunks[index].dma;
	return PAGE_SIZE << b->chunks[index].order;
}

void *nv_rs_sleep_buffer_at(const void *handle, u64 offset)
{
	const struct nv_rs_sleep_buffer *b = handle;
	size_t low = 0, high = b ? b->count : 0;

	cond_resched();
	while (low < high) {
		size_t i = low + (high - low) / 2;
		const struct nv_rs_sleep_chunk *c = &b->chunks[i];

		if (offset < c->start)
			high = i;
		else if (offset - c->start >= PAGE_SIZE << c->order)
			low = i + 1;
		else
			return page_address(c->page) + (offset - c->start);
	}
	return NULL;
}

void nv_rs_sleep_buffer_sync(void *handle, bool for_cpu)
{
	struct nv_rs_sleep_buffer *b = handle;
	size_t i;

	for (i = 0; b && i < b->count; ++i) {
		size_t bytes = PAGE_SIZE << b->chunks[i].order;

		if (for_cpu)
			dma_sync_single_for_cpu(b->dev, b->chunks[i].dma, bytes, DMA_BIDIRECTIONAL);
		else
			dma_sync_single_for_device(b->dev, b->chunks[i].dma, bytes, DMA_BIDIRECTIONAL);
	}
}

static u64 nv_rs_sleep_pattern(u64 seed, u64 word)
{
	return (seed + word) * 0x9e3779b97f4a7c15ULL;
}

void nv_rs_sleep_buffer_fill(void *handle, u64 seed)
{
	struct nv_rs_sleep_buffer *b = handle;
	u64 word = 0;
	size_t i, j;

	for (i = 0; b && i < b->count; ++i) {
		u64 *at = page_address(b->chunks[i].page);

		for (j = 0; j < (PAGE_SIZE << b->chunks[i].order) / sizeof(*at); ++j)
			at[j] = nv_rs_sleep_pattern(seed, word++);
		cond_resched();
	}
}

u64 nv_rs_sleep_buffer_mismatches(const void *handle, u64 seed)
{
	const struct nv_rs_sleep_buffer *b = handle;
	u64 word = 0, wrong = 0;
	size_t i, j;

	for (i = 0; b && i < b->count; ++i) {
		const u64 *at = page_address(b->chunks[i].page);

		for (j = 0; j < (PAGE_SIZE << b->chunks[i].order) / sizeof(*at); ++j)
			wrong += at[j] != nv_rs_sleep_pattern(seed, word++);
		cond_resched();
	}
	return wrong;
}
