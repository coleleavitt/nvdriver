"""Exercise the connector indices and names returned by the standalone NVKMS query handlers."""

from pathlib import Path
import subprocess
import tempfile
import unittest

if __package__:
    from .cc_helper import cc_cmd, run_probe
else:
    from cc_helper import cc_cmd, run_probe

ROOT = Path(__file__).resolve().parents[2] / "kernel-open/nvidia-modeset"
MOCK = r'''
#include <assert.h>
#include <stdint.h>
#include <stdbool.h>
#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
typedef uint32_t u32;
typedef uint16_t u16;
typedef uint8_t u8;
#define U32_MAX UINT32_MAX
#define __user
#define READ_ONCE(x) (x)
/* No user copy may run while the query holds a KMS reference: the GPU's removal waits for every one of them. */
static int kms_refs;
#define copy_from_user(d, s, n) (assert(kms_refs == 0), memcpy(d, s, n), 0)
#define copy_to_user copy_from_user
#define mutex_lock(l) ((void)0)
#define mutex_unlock(l) ((void)0)
#define nv_rs_nvkms_validate_query_dpy_dynamic_data(...) 0
#define nv_rs_nvkms_validate_query_connector_static_data(...) 0
#define kvzalloc(n,g) calloc(1,n)
#define kzalloc kvzalloc
#define kfree free
#define kvfree free
#define kms_dev_get(x) ((x) ? (kms_refs++, (x)) : (x))
#define kms_close_device(x) ((void)(x), assert(kms_refs > 0), kms_refs--)
#define kms_get_edid(...) 0
#define strscpy(d,s,n) snprintf(d,n,"%s",s)
#define NV_RS_KMS_EDID_MAX_BYTES 2048
#define NVDISP_SOR_PROTO_DP_A 0x8U
#define NVDISP_SOR_PROTO_DP_B 0x9U
static size_t nv_rs_nvkms_edid_name(const u8 *edid, u32 len, u8 *name, size_t max) {
    return len >= 128 && edid[57] == 0xfc
        ? (size_t)snprintf((char *)name, max, "%.13s", (const char *)edid + 59) : 0;
}
'''
FIXTURE = r'''
struct nv_rs_kms_device { int unused; };
static struct nv_rs_kms_device mock_kms;
struct nv_rs_kms_device_slot { u32 num_disps, num_conns; struct nv_rs_kms_device *kms_dev; struct nv_rs_kms_connector_info conns[8]; };
struct nv_rs_modeset_file { struct nv_rs_kms_device_slot dev; bool abi_620; };
struct nv_rs_kms_ioctl_params { uintptr_t address; u32 size; };
#define nv_rs_modeset_find_device_locked(f, h) ((h) == 1 ? &(f)->dev : NULL)
'''
CASES = r'''
/* offsetof() in struct NvKmsQueryDpyDynamicDataReply, compiled from nvkms-api.h of 580.178.04 and of 620.73.04
 * (620.85.02 is identical). The two layouts agree up to physicalDimensions. */
struct reply_layout { u32 size, edid_size, edid_valid, edid_native_did, edid_buffer; };
static const struct reply_layout layout_580 = {0x8910, 0xce, 0xd0, 0, 0xd1};
static const struct reply_layout layout_620 = {0x8918, 0xd6, 0xd8, 0xd9, 0xda};

static void check_reply_layout(struct nv_rs_modeset_file *file, bool abi_620) {
    const struct reply_layout *l = abi_620 ? &layout_620 : &layout_580;
    static u8 buf[0x818 + 0x8918];
    u8 *reply = buf + 0x818, *edid = buf + 22;
    struct nv_rs_kms_ioctl_params p = {(uintptr_t)buf, 0x818 + l->size};
    u16 size;
    u32 pclk;

    memset(buf, 0, sizeof(buf));
    file->abi_620 = abi_620;
    buf[0] = 1; buf[4] = 1; buf[8] = 1; buf[14] = 1; buf[20] = 128;
    memset(edid + 1, 0xff, 6); edid[21] = 60; edid[22] = 34;
    for (u32 j = 0; j < 127; j++) edid[127] -= edid[j];
    memset(reply, 0xaa, l->size);
    assert(nv_rs_modeset_query_dpy_dynamic_data(file, &p) == 0);
    memcpy(&pclk, reply + 0x80, sizeof(pclk));
    assert(pclk != 0 && reply[0x84] == 1 && reply[0x85] == 0 && reply[0x86] == 34 && reply[0x87] == 60);
    memcpy(&size, reply + l->edid_size, sizeof(size));
    assert(size == 128 && reply[l->edid_valid] == 1);
    assert(!abi_620 || reply[l->edid_native_did] == 0);
    assert(memcmp(reply + l->edid_buffer, edid, 128) == 0);
    /* every other field after physicalDimensions is reported as 0 */
    for (u32 j = 0x88; j < l->size; j++)
        assert((j >= l->edid_size && j < l->edid_buffer + 128) || reply[j] == 0);
    p.size = 0x818 + (abi_620 ? layout_580.size : layout_620.size);
    assert(nv_rs_modeset_query_dpy_dynamic_data(file, &p) == -EINVAL);
    file->abi_620 = false;
}

int main(void) {
    struct nv_rs_modeset_file file = { .dev = { .num_disps = 1, .num_conns = 8, .kms_dev = &mock_kms } };
    const u32 types[] = {NV_RS_KMS_CONN_HDMI, NV_RS_KMS_CONN_DP, NV_RS_KMS_CONN_DP, NV_RS_KMS_CONN_VGA,
                         NV_RS_KMS_CONN_EDP, NV_RS_KMS_CONN_DP, NV_RS_KMS_CONN_DVI, NV_RS_KMS_CONN_HDMI};
    /* As stock nvkms: one connector per display ID, numbered in display-ID order. Display IDs
     * 1 and 5 share DP++ port 9: 1 drives DP and 5 drives TMDS, so 5 is DP-3 with a TMDS
     * signal and isDP 0. Display ID 2 has no OR info and falls back to its class. */
    const u32 legacy[] = {0, 1, 2, 0, 3, 4, 5, 6}, index[] = {0, 0, 1, 0, 2, 3, 0, 1};
    const u32 physical[] = {2, 9, U32_MAX, 8, 10, 9, 12, 9};
    const u32 location[] = {2, 9, U32_MAX, 8, 10, 9, 12, 9};
    const u32 or_type[] = {2, 2, 0, 1, 2, 2, 2, 2}, or_proto[] = {1, 8, U32_MAX, 0, 9, 1, 1, 1};
    const u32 signal[] = {2, 3, 3, 0, 3, 2, 2, 2}, is_dp[] = {0, 1, 1, 0, 1, 0, 0, 0};
    const char *names[] = {"HDMI-0", "DP-0", "DP-1", "VGA-0", "DP-2", "DP-3", "DVI-D-0", "HDMI-1"};
    for (u32 i = 0; i < 8; i++) {
        struct nv_rs_kms_connector_info *ci = &file.dev.conns[i];
        ci->dpy_id = 1u << i; ci->physical_index = physical[i]; ci->type = types[i]; ci->connected = 1;
        ci->physical_location = location[i]; ci->or_type = or_type[i]; ci->or_protocol = or_proto[i];
    }
    for (u32 i = 0; i < 8; i++) {
        u32 static_buf[11] = {1, 1, i + 1};
        struct nv_rs_kms_ioctl_params s = {(uintptr_t)static_buf, sizeof(static_buf)};
        u8 dynamic_buf[37160] = {0}, *edid = dynamic_buf + 22;
        struct nv_rs_kms_ioctl_params d = {(uintptr_t)dynamic_buf, sizeof(dynamic_buf)};
        const char *name = (char *)dynamic_buf + 0x818;
        dynamic_buf[0] = 1; dynamic_buf[4] = 1; dynamic_buf[8] = 1u << i;
        assert(nv_rs_modeset_query_dpy_dynamic_data(&file, &d) == 0);
        assert(strcmp(name, names[i]) == 0);
        assert(nv_rs_modeset_query_connector_static_data(&file, &s) == 0);
        assert(static_buf[5] == legacy[i] && static_buf[7] == index[i] && static_buf[9] == (physical[i] == U32_MAX ? i : physical[i]));
        assert(static_buf[8] == signal[i] && ((u8 *)static_buf)[16] == is_dp[i]);
        assert(((u8 *)static_buf)[17] == 0 && ((u8 *)static_buf)[18] == 1);
        assert(static_buf[10] == (location[i] == U32_MAX ? 0 : location[i]));
        dynamic_buf[14] = 1; dynamic_buf[20] = 128;
        memset(edid + 1, 0xff, 6); edid[57] = 0xfc;
        memcpy(edid + 59, "ABCDEFGHIJKLM", 13);
        for (u32 j = 0; j < 127; j++) edid[127] -= edid[j];
        assert(nv_rs_modeset_query_dpy_dynamic_data(&file, &d) == 0);
        char expected[32];
        snprintf(expected, sizeof(expected), "ABCDEFGHIJKLM (%s)", names[i]);
        assert(strcmp(name, expected) == 0);
        assert(kms_refs == 0);
    }
    check_reply_layout(&file, false);
    check_reply_layout(&file, true);
}
'''


class ConnectorNamesTests(unittest.TestCase):
    def test_connector_ordinal_and_display_name(self):
        abi = (ROOT / "nv_rs_kms_abi.h").read_text()
        start = abi.index("enum nv_rs_kms_connector_type {")
        end = abi.index("};", abi.index("struct nv_rs_kms_connector_info {", start)) + 2
        code = (ROOT / "nvidia_rs_modeset.c").read_text()
        static_query = code.index("static long nv_rs_modeset_query_connector_static_data(")
        helper = code.find("struct nv_rs_connector_class {")
        dynamic_query = code.index("static long nv_rs_modeset_query_dpy_dynamic_data(")
        parts = [MOCK, abi[start:end], FIXTURE, code[helper:static_query],
                 code[static_query:code.index("\n}", static_query) + 2],
                 code[dynamic_query:code.index("\n}", dynamic_query) + 2], CASES]
        with tempfile.TemporaryDirectory() as tmp:
            probe = Path(tmp) / "probe"
            subprocess.run([*cc_cmd(), "-std=gnu11", "-Wall", "-Werror", "-x", "c", "-", "-o", str(probe)],
                           input="\n".join(parts), text=True, check=True)
            run_probe(probe, "connector_ordinal_and_display_name", cwd=tmp)


if __name__ == "__main__":
    unittest.main()
