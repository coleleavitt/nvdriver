/* SPDX-License-Identifier: MIT */
#ifndef NV_RS_IRQ_ADAPTER_H
#define NV_RS_IRQ_ADAPTER_H
#ifndef NV_RS_IRQ_HOST_FIXTURE
#include <linux/types.h>
#endif
struct nv_rs_pci;
struct nv_rs_irq;
#define NV_RS_IRQ_MAX_VECTORS 8U
#define NV_RS_IRQ_MSIX 1U
#define NV_RS_IRQ_MSI 2U
#define NV_RS_IRQ_INTX 4U
#define NV_RS_IRQ_NONE 0U
#define NV_RS_IRQ_HANDLED 1U
#define NV_RS_IRQ_WAKE_THREAD 2U
struct nv_rs_irq_ops {
    int (*mask)(void *context);
    int (*unmask)(void *context);
    unsigned int (*top)(void *context, unsigned int vector);
    void (*thread)(void *context, unsigned int vector);
};
/* HAL callbacks own source acknowledgement/masking; no default acknowledgement.
 * context must remain valid until successful close. Mask/unmask run in process
 * context; top runs hardirq and must not sleep. Thread must be non-null. */
int nv_rs_irq_prepare(struct nv_rs_pci *pci, unsigned int allowed,
                     unsigned int max_vectors, const struct nv_rs_irq_ops *ops,
                     void *context, struct nv_rs_irq **out);
/* Supply actual Linux PCI capabilities and the RM-approved MSI-X count.
 * Zero admitted MSI-X vectors excludes that route. Handler request failure is
 * terminal after allocation, just as in the original cold PCI start path. */
int nv_rs_irq_prepare_cold_pci(struct nv_rs_pci *pci, unsigned int msi_config,
                              unsigned int admitted_msix_vectors, bool msi_capable,
                              bool legacy_irq_present, const struct nv_rs_irq_ops *ops,
                              void *context, struct nv_rs_irq **out);
/* Caller verifies that the powered device cannot generate interrupts. These
 * handlers own the Linux lines but cannot arm until a real HAL is bound. */
int nv_rs_irq_register_cold_pci(struct nv_rs_pci *pci, unsigned int msi_config,
                               unsigned int admitted_msix_vectors, bool msi_capable,
                               bool legacy_irq_present, struct nv_rs_irq **out);
int nv_rs_irq_bind(struct nv_rs_irq *, const struct nv_rs_irq_ops *, void *context);
#ifndef NV_RS_IRQ_HOST_FIXTURE
int nv_rs_irq_cold_capabilities(struct nv_rs_pci *pci, bool query_msix,
                                unsigned int *msix_vectors, bool *msi_capable,
                                bool *legacy_irq_present);
void nv_rs_irq_msix_boot_timeout(struct nv_rs_pci *pci, u8 progress);
void nv_rs_irq_stats_dump(void);
#endif
int nv_rs_irq_arm(struct nv_rs_irq *irq);
int nv_rs_irq_quiesce(struct nv_rs_irq *irq);
/* Failed mask retains every handler/vector/PCI/module lease for retry. */
int nv_rs_irq_close(struct nv_rs_irq *irq);
int nv_rs_irq_close_lost(struct nv_rs_irq *irq);
/* Retire the callback context after draining handlers and before freeing the owner. */
int nv_rs_irq_close_notify(struct nv_rs_irq *irq, void (*retire)(void *));
unsigned int nv_rs_irq_vectors(const struct nv_rs_irq *irq);
unsigned int nv_rs_irq_mode(const struct nv_rs_irq *irq);
#endif
