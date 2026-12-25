"""Exercise the stock-format QUERY_DPY_STATIC_DATA reply without a KMS device."""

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
#include <errno.h>
#include <stdint.h>
#include <string.h>
typedef uint32_t u32;
typedef uint8_t u8;
#define __user
#define copy_from_user(d, s, n) (memcpy(d, s, n), 0)
#define copy_to_user copy_from_user
#define mutex_lock(l) ((void)0)
#define mutex_unlock(l) ((void)0)
#define nv_rs_nvkms_validate_query_dpy_static_data(...) 0
#define static_assert _Static_assert
'''
FIXTURE = r'''
struct nv_rs_kms_device_slot { u32 num_disps, num_conns; struct nv_rs_kms_connector_info conns[2]; };
struct nv_rs_modeset_file { struct nv_rs_kms_device_slot device; };
struct nv_rs_kms_ioctl_params { uintptr_t address; u32 size; };
#define nv_rs_modeset_find_device_locked(f, h) ((h) == 1 ? &(f)->device : NULL)
'''
CASES = r'''
struct reply { u32 connector, type; char dp_address[64]; u8 internal, mst; u32 heads; };
int main(void) {
    struct nv_rs_modeset_file file = { .device = { .num_disps = 1, .num_conns = 2 } };
    struct { u32 device, disp, dpy; struct reply reply; } args = { .device = 1, .disp = 1, .dpy = 4 };
    struct nv_rs_kms_ioctl_params params = { (uintptr_t)&args, sizeof(args) };
    struct nv_rs_kms_connector_info *ci = &file.device.conns[1];
    ci->dpy_id = 4; ci->possible_heads = 0x5; ci->internal = 1;
    ci->display_type = 2; /* NV0073 display type DFP */
    assert(sizeof(args) == 92 && sizeof(*ci) == 40);
    assert(nv_rs_modeset_query_dpy_static_data(&file, &params) == 0);
    assert(args.reply.connector == 2 && args.reply.heads == 0x5);
    assert(args.reply.type == 2 && args.reply.internal && !args.reply.mst);
    ci->internal = 0; ci->is_dp_mst = 1; ci->possible_heads = 2;
    assert(nv_rs_modeset_query_dpy_static_data(&file, &params) == 0);
    assert(!args.reply.internal && args.reply.mst && args.reply.heads == 2);
    args.dpy = 8;
    assert(nv_rs_modeset_query_dpy_static_data(&file, &params) == -EINVAL);
}
'''


class StaticRoutingTests(unittest.TestCase):
    def test_return_cached_display_routing(self):
        abi = (ROOT / 'nv_rs_kms_abi.h').read_text()
        start = abi.index('struct nv_rs_kms_connector_info {')
        connector = abi[start:abi.index('};', start) + 2]
        code = (ROOT / 'nvidia_rs_modeset.c').read_text()
        start = code.index('static long nv_rs_modeset_query_dpy_static_data(')
        handler = code[start:code.index('\n}', start) + 2]
        with tempfile.TemporaryDirectory() as tmp:
            probe = Path(tmp) / 'probe'
            subprocess.run([*cc_cmd(), '-std=c11', '-Wall', '-Werror', '-x', 'c', '-', '-o', str(probe)],
                           input='\n'.join((MOCK, connector, FIXTURE, handler, CASES)), text=True, check=True)
            run_probe(probe, 'return_cached_display_routing', cwd=tmp)


if __name__ == "__main__":
    unittest.main()
