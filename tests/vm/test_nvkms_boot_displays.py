"""Exercise QUERY_DISP's firmware boot mask across mocked connector snapshots."""

import ctypes
from pathlib import Path
import subprocess
import tempfile
import unittest

if __package__:
    from .cc_helper import cc_cmd
else:
    from cc_helper import cc_cmd

SOURCE = Path(__file__).resolve().parents[2] / "kernel-open/nvidia-modeset/nvidia_rs_modeset.c"

MOCK = r"""
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
typedef uint32_t u32;
typedef uint8_t u8;
#define __user
#define NV_RS_KMS_MAX_CONNECTORS 16
#define GFP_KERNEL 0
#define NV_KMS_H_DISP_COMMON 0x73
#define kcalloc(count, size, flags) calloc(count, size)
#define kfree free
#define mutex_lock(p) ((void)(p))
#define mutex_unlock(p) ((void)(p))
#define strscpy(out, s, size) snprintf(out, size, "%s", s)
#include <stdio.h>
struct nv_rs_kms_device { u32 boot_display_mask; };
struct nv_rs_kms_connector_info { u32 dpy_id; bool connected; };
struct nv_rs_kms_device_slot { u32 num_disps, num_conns; bool conns_valid;
    struct nv_rs_kms_device *kms_dev; struct nv_rs_kms_connector_info conns[16]; };
struct nv_rs_modeset_file { int lock; struct nv_rs_kms_device_slot slot; };
struct nv_rs_kms_ioctl_params { uintptr_t address; u32 size; };
static u32 current_connections, boot_mask, rm_status, probes;
static int copy_to_user(void *dst, const void *src, size_t n) { memcpy(dst, src, n); return 0; }
#define copy_from_user copy_to_user
#define kms_dev_get(d) (d)
#define kms_close_device(d) ((void)(d))
#define nv_rs_nvkms_validate_query_disp(...) 0
static struct nv_rs_kms_device_slot *nv_rs_modeset_find_device_locked(struct nv_rs_modeset_file *f, u32 h) {
    return h == 1 ? &f->slot : NULL;
}
static int kms_query_connectors(struct nv_rs_kms_device *dev, struct nv_rs_kms_connector_info *out,
                                u32 n, u32 *count) {
    (void)dev;
    assert(n >= 3);
    for (u32 i = 0; i < 3; i++)
        out[i] = (struct nv_rs_kms_connector_info){1U << i, !!(current_connections & (1U << i))};
    *count = 3;
    return 0;
}
static u32 kms_rm_control(u32 client, u32 object, u32 cmd, void *data, u32 len) {
    u32 *p = data;
    assert(client == 1 && object == NV_KMS_H_DISP_COMMON && cmd == 0x73011e && len == 8);
    assert(p[0] == 0 && p[1] == 0);
    probes++;
    p[1] = boot_mask;
    return rm_status;
}
"""


def function(source, prefix):
    start = source.index(prefix)
    return source[start:source.index("\n}\n", start) + 2]  # not the "\n} while (0)" of a macro in the body


class BootDisplaysTests(unittest.TestCase):
    def test_disconnect_and_hotplug_do_not_redefine_boot_outputs(self):
        source = SOURCE.read_text()
        init = function(source, "static void kms_init_rm_display_session(")
        selected = "\n".join(line for line in init.splitlines() if "kms_get_boot_displays(" in line)
        self.assertIn("kms_get_boot_displays(", selected)
        prefix = "static u32 kms_get_boot_displays("
        helper = function(source, prefix) if prefix in source else ""
        define = "\n".join(line for line in source.splitlines() if line.startswith(
            "#define NV0073_CMD_SYSTEM_GET_BOOT_DISPLAYS"))
        query = function(source, "static long nv_rs_modeset_query_disp(")
        wrapper = r"""
u32 run(u32 mask, u32 status, u32 connected) {
    u32 req[43] = {1, 1};
    struct nv_rs_kms_ioctl_params p = {(uintptr_t)req, sizeof(req)};
    struct nv_rs_kms_device device = {0}, *dev = &device;
    struct nv_rs_modeset_file file = {.slot = {.num_disps = 1, .kms_dev = dev}};
    u32 h_client = 1;
    (void)h_client;
    boot_mask = mask; rm_status = status; probes = 0;
""" + selected + r"""
    current_connections = 7;
    assert(nv_rs_modeset_query_disp(&file, &p) == 0);
    assert(req[2] == 7 && req[6] == 3);
    current_connections = connected;
    assert(nv_rs_modeset_query_disp(&file, &p) == 0);
    assert(req[2] == 7 && req[6] == 3);
    return req[3];
}
u32 num_probes(void) { return probes; }
"""
        with tempfile.TemporaryDirectory() as tmp:
            lib = Path(tmp) / "query.so"
            subprocess.run([*cc_cmd(), "-shared", "-fPIC", "-Wall", "-Werror",
                            "-Wno-unused-but-set-variable", "-Wno-unused-function", "-x", "c",
                            "-", "-o", str(lib)], input="\n".join((MOCK, define, helper, query, wrapper)),
                           text=True, check=True)
            test = ctypes.CDLL(str(lib))
            for mask, status in [(0, 0), (2, 0), (5, 0), (5, 0x56)]:
                for connected in [0, 1, 2, 7]:
                    with self.subTest(mask=mask, status=status, connected=connected):
                        self.assertEqual(test.run(mask, status, connected), 0 if status else mask)
                        self.assertEqual(test.num_probes(), 1)


if __name__ == "__main__":
    unittest.main()
