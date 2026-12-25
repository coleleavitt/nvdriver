"""Compile the actual CA7D route helpers against a synthetic register file."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
_VM_TESTS = str(ROOT / "tests/vm")
if _VM_TESTS not in sys.path:
    sys.path.insert(0, _VM_TESTS)
from cc_helper import cc_cmd, run_probe  # noqa: E402

SOURCE = ROOT / 'kernel-open/nvidia-modeset/nvidia_rs_modeset.c'


def helper(text, signature):
    a = text.index('static ' + signature + '(')
    return text[a:text.index('\n}', a) + 2]


class RouteTests(unittest.TestCase):
    def test_boot_route(self):
        text = SOURCE.read_text()
        functions = '\n'.join(helper(text, sig) for sig in (
            'bool ca_dp_route_matches',
            'void ca_capture_boot_route',
            'u32 ca_possible_heads',
            'bool ca_can_switch_sst',
            'bool ca_use_rgb8',
            'int ca_secondary_tile',
            'int ca_check_route',
        ))
        drm = (ROOT / "kernel-open/nvidia-drm/nvidia_rs_drm.c").read_text()
        functions += "\n" + helper(drm, "bool nv_rs_boot_topology_valid")
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / 'test'
            subprocess.run([*cc_cmd(), '-std=gnu11', '-Wall', '-Werror',
                            '-x', 'c', '-', '-o', str(exe)], check=True, text=True,
                           input=FIXTURE.replace('HELPERS', functions))
            run_probe(exe, 'ca7d_route')


FIXTURE = r"""
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <errno.h>
#include <string.h>
typedef uint32_t u32;
#define NV_RS_KMS_MAX_HEADS 4
#define BIT(n) (1U << (n))
#define __iomem
#define readl(p) (*(const u32 *)(p))
#define pr_info(...) ((void)0)
#define NVDISP_SOR_PROTO_DP_A 8
#define NVDISP_SOR_PROTO_DP_B 9
#define NVDISP_CORE_SOR_SET_CTRL_BASE 0x300
#define NVDISP_CORE_HEAD_BASE 0x2000
#define NVDISP_CORE_WIN_SET_CTRL_BASE 0x1000
#define NVDISP_HEAD_SET_DISPLAY_ID0 0x20
enum {NV_RS_KMS_CONN_DP, NV_RS_KMS_CONN_HDMI, NV_RS_KMS_CONN_EDP};
static bool ca_sst = true, ca_multi = true, ca_rgb8 = true;
struct nv_rs_kms_device {
    struct {u32 core_channel_class, max_sors;} caps;
    u32 boot_display_mask, ca_boot_head, ca_boot_sor, ca_boot_dpy;
    void *disp_bar0;
    bool hw_channels_ready, dp_uhbr_capable, unplugged;
    u32 num_heads;
    struct {bool hw_active, hw_detach_pending; u32 hw_dpy_id;} heads[4];
};
static bool kms_dp_is_disconnected(const struct nv_rs_kms_device *dev, u32 dpy)
{
    assert(dpy == dev->ca_boot_dpy);
    return dev->unplugged;
}
HELPERS
int main(void)
{
    u32 r[0x4000 / 4] = {0};
    struct nv_rs_kms_device d = {
        .caps = {0xca7d, 4}, .num_heads = 4, .disp_bar0 = r, .hw_channels_ready = true,
    };
    for (unsigned head = 0; head < 4; head++) {
        for (unsigned sor = 0; sor < 4; sor++) {
            memset(r, 0, sizeof(r));
            u32 id = BIT(head * 4 + sor);
            d.boot_display_mask = id;
            r[(0x300 + 0x20 * sor) / 4] = ((8 + (sor & 1)) << 8) | BIT(head);
            ca_capture_boot_route(&d, 4);
            assert(d.ca_boot_dpy == id && d.ca_boot_sor == sor && d.ca_boot_head == head);
            assert(ca_possible_heads(&d, id, id, 15) == BIT(head));
            assert(!(ca_possible_heads(&d, BIT(24), id, 15) & BIT(head)));
            assert(ca_possible_heads(&d, BIT(24), 0, 15) == 15);
            assert(__builtin_popcount(ca_possible_heads(&d, BIT(24), id, 15)) == 2);
            assert(ca_check_route(&d, id, head) == 0);
            unsigned mask = ca_possible_heads(&d, BIT(24), id, 15);
            unsigned side = __builtin_ctz(mask);
            assert(nv_rs_boot_topology_valid(BIT(head) | BIT(side), BIT(head), mask, BIT(head)));
            assert(!nv_rs_boot_topology_valid(BIT(side), BIT(head), mask, 0));
            assert(!nv_rs_boot_topology_valid(BIT(head), BIT(head), mask, BIT(side)));
            assert(!nv_rs_boot_topology_valid(15, BIT(head), mask, BIT(head)));
            assert(nv_rs_boot_topology_valid(0, BIT(head), mask, 0));
            assert(ca_check_route(&d, BIT(24), side) == -EINVAL);
            assert(ca_check_route(&d, id, side) == -EINVAL);
            d.heads[head].hw_active = true;
            d.heads[head].hw_dpy_id = id;
            for (unsigned i = 0; i < 4; i++)
                assert(ca_check_route(&d, BIT(24), i) == ((mask & BIT(i)) ? 0 : -EINVAL));
            d.heads[head].hw_detach_pending = true;
            assert(ca_check_route(&d, BIT(24), side) == -EINVAL);
            d.heads[head].hw_detach_pending = false;
            d.heads[head].hw_active = false;
            d.unplugged = true;
            assert(ca_check_route(&d, BIT(24), side) == 0);
            d.unplugged = false;
            assert(ca_use_rgb8(&d, id, NV_RS_KMS_CONN_DP));
            assert(ca_use_rgb8(&d, BIT(24), NV_RS_KMS_CONN_HDMI));
            ca_multi = false;
            assert(!ca_use_rgb8(&d, BIT(24), NV_RS_KMS_CONN_HDMI));
            assert(ca_possible_heads(&d, id, id, 15) == 15);
            ca_multi = true;
            assert(!ca_use_rgb8(&d, id, NV_RS_KMS_CONN_EDP));
            ca_rgb8 = false;
            assert(!ca_use_rgb8(&d, id, NV_RS_KMS_CONN_DP));
            ca_rgb8 = true;
            r[(0x2020 + 0x800 * head) / 4] = BIT(30);
            ca_capture_boot_route(&d, 4);
            assert(!d.ca_boot_dpy);
        }
    }
    memset(r, 0, sizeof(r));
    d.boot_display_mask = 4;
    assert(ca_can_switch_sst(&d));
    d.dp_uhbr_capable = true;
    assert(!ca_can_switch_sst(&d));
    d.dp_uhbr_capable = false;
    d.heads[3].hw_detach_pending = true;
    assert(!ca_can_switch_sst(&d));
    d.heads[3].hw_detach_pending = false;
    r[0x300/4] = 0x801;
    assert(!ca_can_switch_sst(&d));
    r[0x320/4] = 0x902;
    ca_capture_boot_route(&d, 4);
    assert(!d.ca_boot_dpy);
    r[0x320/4] = 0;
    d.boot_display_mask = 6;
    ca_capture_boot_route(&d, 4);
    assert(!d.ca_boot_dpy);
    d.boot_display_mask = 4;
    d.caps.core_channel_class = 0xc97d;
    ca_capture_boot_route(&d, 4);
    assert(!d.ca_boot_dpy);
    assert(ca_secondary_tile(r, 1, 1) == 2);
    r[0x2060/4] = BIT(2);
    assert(ca_secondary_tile(r, 1, 1) == 3);
    r[0x1014/4] = BIT(3);
    assert(ca_secondary_tile(r, 1, 1) == -EBUSY);
    return 0;
}
"""
if __name__ == '__main__':
    unittest.main()
