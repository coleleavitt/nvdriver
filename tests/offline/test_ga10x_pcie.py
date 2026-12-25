#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compile the actual Linux PCI collectors against a synthetic bus."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

_VM_TESTS = str(Path(__file__).resolve().parents[1] / "vm")
if _VM_TESTS not in sys.path:
    sys.path.insert(0, _VM_TESTS)
from cc_helper import cc_cmd, run_probe  # noqa: E402


SOURCE = Path(__file__).resolve().parents[2] / "kernel-open/nvidia/ga10x_adapter.c"

MOCK = r"""
#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <linux/pci_regs.h>
typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
#define PCI_BASE_CLASS_BRIDGE 6
struct pci_dev {
    struct pci_dev *parent;
    u32 bus, class, bdf, link, caps;
    u16 vendor, device, subsystem_vendor, subsystem_device, control;
    int error;
};
static struct pci_dev devices[4];
static int refs;
static struct pci_dev *pci_get_device(u16 v, u16 d, struct pci_dev *last)
{
    if (last)
        --refs;
    for (struct pci_dev *p = last ? last + 1 : devices; p < devices + 4; ++p)
        if (p->vendor == v && p->device == d) {
            ++refs;
            return p;
        }
    return NULL;
}
#define pci_domain_nr(bus) (bus)
#define pci_dev_id(p) ((p)->bdf)
#define pci_upstream_bridge(p) ((p)->parent)
static int pcie_capability_read_dword(struct pci_dev *p, int reg, u32 *out)
{
    assert(reg == PCI_EXP_LNKCAP || reg == PCI_EXP_DEVCAP2);
    *out = reg == PCI_EXP_LNKCAP ? p->link : p->caps;
    return reg == p->error;
}
static int pcie_capability_read_word(struct pci_dev *p, int reg, u16 *out)
{
    assert(reg == PCI_EXP_DEVCTL2);
    *out = p->control;
    return reg == p->error;
}
"""

CASES = r"""
static struct nv_rs_ga10x_pci_info probe(struct pci_dev *gpu, struct pci_dev *root)
{
    struct nv_rs_ga10x_pci_info info = {0};
    nv_rs_ga10x_upstream_ports(gpu, root, &info);
    return info;
}

int main(void)
{
    struct pci_dev root = { .link = 0x800, .caps = 0x800, .control = 0x400 };
    struct pci_dev gpu = { .parent = &root };
    struct nv_rs_ga10x_pci_info info = probe(&gpu, &root);
    assert(!info.behind_bridge && info.upstream_address_valid);
    assert(info.upstream_l1_supported && info.upstream_ltr_supported);
    assert(!info.upstream_l0s_unsupported && !info.upstream_l1_unsupported);

    struct pci_dev mid = root, near = root;
    mid.parent = &root;
    near.parent = &mid;
    gpu.parent = &near;
    info = probe(&gpu, &root);
    assert(info.behind_bridge && info.upstream_l0s_unsupported);
    assert(info.upstream_l1_supported && !info.upstream_l1_unsupported);
    assert(info.upstream_ltr_supported);
    mid.control = 0;
    assert(!probe(&gpu, &root).upstream_ltr_supported);
    mid.control = 0x400;
    root.caps = 0;
    assert(!probe(&gpu, &root).upstream_ltr_supported);
    root.caps = 0x800;
    mid.error = PCI_EXP_DEVCTL2;
    assert(!probe(&gpu, &root).upstream_ltr_supported);
    mid.error = 0;
    near.link = 0x400;
    info = probe(&gpu, &root);
    assert(!info.upstream_l1_supported && info.upstream_l1_unsupported);
    assert(!info.upstream_l0s_unsupported && info.upstream_ltr_supported);
    near.error = PCI_EXP_LNKCAP;
    info = probe(&gpu, &root);
    assert(info.upstream_l0s_unsupported && info.upstream_l1_unsupported);
    near.error = 0;
    near.caps = near.link = ~0U;
    info = probe(&gpu, &root);
    assert(!info.upstream_l1_supported && !info.upstream_ltr_supported);
    /* R580 _nv049075rm +0x380. Model a real immediate link ending
     * without a root port, then add a distinct root above it. Only the
     * latter topology gets the GPU-specific ASPM disable flags. */
    near.error = 0;
    near.caps = PCI_EXP_DEVCAP2_LTR;
    for (unsigned bits = 0; bits < 4; ++bits) {
        near.link = bits << 10;
        near.parent = NULL;
        info = probe(&gpu, NULL);
        assert(info.upstream_address_valid && !info.behind_bridge);
        assert(info.upstream_l1_supported == !!(bits & 2));
        assert(!info.upstream_l0s_unsupported && !info.upstream_l1_unsupported);
        assert(!info.upstream_ltr_supported);
        near.parent = &root;
        info = probe(&gpu, &root);
        assert(info.upstream_address_valid && info.behind_bridge);
        assert(info.upstream_l1_supported == !!(bits & 2));
        assert(info.upstream_l0s_unsupported == !(bits & 1));
        assert(info.upstream_l1_unsupported == !(bits & 2));
        assert(info.upstream_ltr_supported);
    }
    gpu.parent = NULL;
    assert(!probe(&gpu, NULL).upstream_address_valid);

    for (unsigned i = 0; i < 4; ++i)
        devices[i] = (struct pci_dev){.vendor = 0x1022, .device = 0x790e,
            .class = 0x060100, .bdf = 4 - i, .subsystem_vendor = 0x1043,
            .subsystem_device = i};
    devices[2].bus = 1;
    devices[3].class = 0x030000;
    u16 sv, sd;
    assert(nv_rs_ga10x_bridge_subsystem(0, 0x1022, 0x790e, &sv, &sd));
    assert(!refs && sv == 0x1043 && sd == 1);
    assert(!nv_rs_ga10x_bridge_subsystem(2, 0x1022, 0x790e, &sv, &sd));
    assert(!refs);
    return 0;
}
"""


class GspPcieTests(unittest.TestCase):
    def test_upstream_ports_and_domain_local_chipset(self):
        src = SOURCE.read_text()
        start = src.index("struct nv_rs_ga10x_pci_info {")
        struct = src[start:src.index("};", start) + 2]
        start = src.index("bool nv_rs_ga10x_bridge_subsystem(")
        helpers = src[start:src.index("int nv_rs_ga10x_pci_info(", start)]
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "ports"
            subprocess.run(
                [*cc_cmd(), "-std=c11", "-Wall", "-Wextra", "-Werror", "-x", "c", "-", "-o", exe],
                input=MOCK + struct + "\n" + helpers + CASES, text=True, check=True,
            )
            run_probe(exe, "ga10x_pcie")


if __name__ == "__main__":
    unittest.main()
