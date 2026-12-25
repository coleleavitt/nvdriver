#!/usr/bin/env python3
"""Compiled-C regression test for NVKMS cursor-off cache invalidation (#1741).

Verifies that NV_RS_KMS_CMD_SET_CURSOR_IMAGE with surface 0 clears both
hw_cursor_handle_id and hw_cursor_w (in addition to cursor_surface_handle)
under commit_lock + nv_rs_kms_lock, so:
1. A subsequent DRM commit using the same cursor handle and width sees
   cursor_changed == true and re-programs the cursor on Core.
2. kms_move_cursor() rejects moving the disabled cursor (-EINVAL).
"""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tests/vm") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests/vm"))
from cc_helper import cc_cmd, run_probe  # noqa: E402

MODESET_SOURCE = ROOT / "kernel-open/nvidia-modeset/nvidia_rs_modeset.c"


def extract_function(source: str, signature_prefix: str) -> str:
    """Extract a complete C function definition starting with signature_prefix."""
    pos = 0
    while True:
        start = source.index(signature_prefix, pos)
        open_paren = source.index("(", start)
        depth = 0
        close_paren = -1
        for i in range(open_paren, len(source)):
            ch = source[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    close_paren = i
                    break
        if close_paren < 0:
            raise ValueError(f"Unmatched '(' in {signature_prefix}")
        after = source[close_paren + 1 :].lstrip()
        if after.startswith("{"):
            end = source.index("\n}\n", close_paren) + 3
            return source[start:end]
        pos = close_paren + 1


HARNESS_PREFIX = r"""
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef uint8_t u8;
typedef uint32_t u32;
typedef int32_t s32;
typedef uint64_t u64;
#define __user
#define __iomem

#define NVDISP_CORE_UPDATE    0x0200U
#define NVDISP_CORE_HEAD_BASE 0x2000U

struct mutex { int held; };
static inline void mutex_lock(struct mutex *m) { m->held++; }
static inline void mutex_unlock(struct mutex *m) { assert(m->held > 0); m->held--; }

static struct mutex nv_rs_modeset_owner_lock;
static struct mutex nv_rs_kms_lock;

struct nv_rs_kms_ioctl_params {
    u64 address;
    u32 size;
};

struct nv_rs_modeset_file { struct mutex lock; };

struct nv_rs_kms_head_commit {
    u32 head;
    u32 cursor_w;
};

struct nv_rs_kms_pb {
    void *cpu_va;
};

struct nv_rs_kms_gpu_caps {
    u32 core_channel_class;
    u32 cursor_channel_class;
};

struct nv_rs_kms_head_state {
    bool hw_active;
    u32 cursor_surface_handle;
    u64 hw_cursor_handle_id;
    u32 hw_cursor_w;
};

struct nv_rs_kms_device {
    struct mutex commit_lock;
    bool removing;
    u8 *disp_bar0;
    bool hw_channels_ready;
    bool cursor_ready[4];
    struct nv_rs_kms_pb core_pb;
    u32 core_put;
    u32 num_heads;
    struct nv_rs_kms_gpu_caps caps;
    struct nv_rs_kms_head_state heads[4];
};

static struct nv_rs_kms_device g_dev;
static int g_cursor_push_calls = 0;
static u32 g_last_hbase = 0;
static int g_core_kickoffs = 0;
static int g_cursor_moves = 0;

static bool kms_dev_removing_locked(const struct nv_rs_kms_device *dev) {
    assert(nv_rs_kms_lock.held > 0);
    return dev->removing;
}

static bool nvdisp_core_is_c9_plus(const struct nv_rs_kms_device *dev) {
    return dev->caps.core_channel_class >= 0xc97dU;
}

static unsigned long copy_from_user(void *to, const void *from, unsigned long n) {
    memcpy(to, from, n);
    return 0;
}
static unsigned long copy_to_user(void *to, const void *from, unsigned long n) {
    memcpy(to, from, n);
    return 0;
}
static int nv_rs_nvkms_validate_set_cursor_image(u64 addr, u32 size, u32 dev, u32 disp, u32 head) {
    (void)addr; (void)size; (void)dev; (void)disp; (void)head;
    return 0;
}
static int nv_rs_modeset_authorize_disp_head_locked(struct nv_rs_modeset_file *f, u32 dev_h,
                                                    u32 disp_h, u32 head, bool allow_layer_perms,
                                                    struct nv_rs_kms_device **out_dev) {
    (void)dev_h; (void)disp_h; (void)allow_layer_perms;
    assert(nv_rs_modeset_owner_lock.held == 1);
    assert(f->lock.held == 1);
    if (head >= g_dev.num_heads)
        return -EINVAL;
    *out_dev = &g_dev;
    return 0;
}
static bool nv_rs_nvkms_surface_exists(u64 owner, u32 dev, u32 surf) {
    (void)owner; (void)dev; (void)surf;
    return false;
}
static bool nvdisp_pb_make_room(void *ctrl, struct nv_rs_kms_pb *pb, u32 *put, u32 words) {
    (void)ctrl; (void)pb; (void)put; (void)words;
    return true;
}
static void kms_hw_push_cursor_core(struct nv_rs_kms_device *dev, u32 hbase,
                                    const struct nv_rs_kms_head_commit *c) {
    (void)dev; (void)c;
    g_last_hbase = hbase;
    g_cursor_push_calls++;
}
static void nvdisp_pb_push1(struct nv_rs_kms_pb *pb, u32 *put, u32 method, u32 val) {
    (void)pb; (void)method; (void)val;
    (*put)++;
}
static void nvdisp_pb_kickoff(void *ctrl, u32 put) {
    (void)ctrl; (void)put;
    g_core_kickoffs++;
}
static void kms_hw_cursor_imm_move(struct nv_rs_kms_device *dev, u32 head, s32 x, s32 y) {
    (void)dev; (void)head; (void)x; (void)y;
    g_cursor_moves++;
}
"""

HARNESS_MAIN = r"""
int main(void) {
    u8 fake_bar0[0x4000] = { 0 };
    u8 fake_pb[256] = { 0 };
    u32 payload[13] = { 0 };
    struct nv_rs_modeset_file f = { 0 };
    struct nv_rs_kms_ioctl_params p = {
        .address = (u64)(uintptr_t)payload,
        .size = sizeof(payload),
    };

    memset(&g_dev, 0, sizeof(g_dev));
    g_dev.disp_bar0 = fake_bar0;
    g_dev.hw_channels_ready = true;
    g_dev.cursor_ready[0] = true;
    g_dev.core_pb.cpu_va = fake_pb;
    g_dev.num_heads = 1;
    g_dev.caps.cursor_channel_class = 0xc57a;

    /* Step 1: DRM commit previously programmed cursor handle 0x1234, width 64. */
    const u64 cur_handle_id = 0x1234ULL;
    const u32 cur_w = 64U;
    g_dev.heads[0].hw_active = true;
    g_dev.heads[0].cursor_surface_handle = 7U;
    g_dev.heads[0].hw_cursor_handle_id = cur_handle_id;
    g_dev.heads[0].hw_cursor_w = cur_w;

    /* Step 2: NVKMS client turns cursor off (surfaceHandle == 0). */
    payload[0] = 1U; /* deviceHandle */
    payload[1] = 1U; /* dispHandle */
    payload[2] = 0U; /* head */
    payload[3] = 0U; /* surfaceHandle = 0 (cursor off) */
    payload[12] = 0xdeadbeefU; /* reply status overwritten with 0 */

    long rc = nv_rs_modeset_set_cursor_image(&f, &p);
    assert(rc == 0);
    assert(payload[12] == 0U);
    assert(g_cursor_push_calls == 1);
    assert(g_core_kickoffs == 1);
    assert(nv_rs_modeset_owner_lock.held == 0);
    assert(f.lock.held == 0);
    assert(g_dev.commit_lock.held == 0);
    assert(nv_rs_kms_lock.held == 0);

    /* Step 3: Cache must be invalidated so the next DRM commit with the same
     * cursor handle + width sees cursor_changed == true and re-programs Core. */
    assert(g_dev.heads[0].cursor_surface_handle == 0U);
    assert(g_dev.heads[0].hw_cursor_handle_id == 0ULL);
    assert(g_dev.heads[0].hw_cursor_w == 0U);
    bool cursor_changed = (g_dev.heads[0].hw_cursor_handle_id != cur_handle_id) ||
                          (g_dev.heads[0].hw_cursor_w != cur_w);
    assert(cursor_changed);

    /* Step 4: kms_move_cursor must reject moving the disabled cursor. */
    assert(kms_move_cursor(&g_dev, 0, 100, 200) == -EINVAL);
    assert(g_cursor_moves == 0);

    /* Step 5: Verify head stride on head 1 for C3-C8 (0x400) vs Blackwell C9+ (0x800). */
    g_dev.num_heads = 2;
    g_dev.cursor_ready[1] = true;
    payload[2] = 1U;
    g_dev.caps.core_channel_class = 0xc67dU;
    assert(nv_rs_modeset_set_cursor_image(&f, &p) == 0);
    assert(g_last_hbase == 0x2400U);

    g_dev.caps.core_channel_class = 0xc97dU;
    assert(nv_rs_modeset_set_cursor_image(&f, &p) == 0);
    assert(g_last_hbase == 0x2800U);

    /* Step 6: GPU-removal early admission cutoff under commit_lock. */
    g_dev.removing = true;
    int kicks_before = g_core_kickoffs;
    assert(nv_rs_modeset_set_cursor_image(&f, &p) == -ENODEV);
    assert(g_core_kickoffs == kicks_before);
    assert(nv_rs_modeset_owner_lock.held == 0);
    assert(f.lock.held == 0);
    assert(g_dev.commit_lock.held == 0);
    assert(nv_rs_kms_lock.held == 0);
    return 0;
}
"""


class TestModesetCursorOff(unittest.TestCase):
    def test_nvkms_cursor_off_invalidates_drm_cursor_cache(self) -> None:
        source = MODESET_SOURCE.read_text(encoding="utf-8")
        funcs = "\n".join(
            [
                extract_function(source, "static int kms_move_cursor("),
                extract_function(source, "static long nv_rs_modeset_set_cursor_image("),
            ]
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            src_path = Path(tmpdir) / "test_cursor_off.c"
            bin_path = Path(tmpdir) / "test_cursor_off"
            src_path.write_text(
                HARNESS_PREFIX + "\n" + funcs + "\n" + HARNESS_MAIN,
                encoding="utf-8",
            )
            compile_res = subprocess.run(
                [*cc_cmd(), "-Wall", "-Wextra", "-Werror", str(src_path), "-o", str(bin_path)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                compile_res.returncode,
                0,
                f"compile failed:\nSTDOUT:\n{compile_res.stdout}\nSTDERR:\n{compile_res.stderr}",
            )
            try:
                run_probe(bin_path, "modeset_cursor_off", cwd=tmpdir, capture_output=True, text=True)
            except subprocess.CalledProcessError as exc:
                self.fail(
                    f"test binary failed (rc={exc.returncode}):\nSTDOUT:\n{exc.stdout}\nSTDERR:\n{exc.stderr}"
                )


if __name__ == "__main__":
    unittest.main()
