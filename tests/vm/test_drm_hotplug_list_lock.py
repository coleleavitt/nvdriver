"""A hotplug event can light a head and wait for its vblank, so the DRM callbacks must not hold nv_rs_drm_list_lock,
which the vblank callback takes, while they send one."""

import subprocess
import tempfile
import unittest
from pathlib import Path

if __package__:
    from .cc_helper import cc_cmd, run_probe
else:
    from cc_helper import cc_cmd, run_probe

from test_modeset_dp_dsc import DRM_SOURCE, extract_function

MOCK = r"""
#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
typedef uint32_t u32;
struct mutex { bool held; };
static void mutex_lock(struct mutex *m) { assert(!m->held); m->held = true; }
static void mutex_unlock(struct mutex *m) { assert(m->held); m->held = false; }
struct drm_device { int refs, sections; bool unplugged; };
struct drm_crtc { int vblanks; };
struct nv_rs_drm_device { u32 gpu_id, num_heads; struct drm_device *dev; struct { struct drm_crtc base; } crtcs[2]; };
static struct drm_device drm[2];
static struct nv_rs_drm_device devices[2] = {
    { .gpu_id = 0x100, .num_heads = 2, .dev = &drm[0] }, { .gpu_id = 0x200, .num_heads = 2, .dev = &drm[1] } };
static int nv_rs_drm_devices;
#define list_for_each_entry(p, head, member) \
    for ((void)(head), p = devices; p < devices + 2; p++)
static struct mutex nv_rs_drm_list_lock;
static bool modeset = true;
static void drm_dev_get(struct drm_device *d) { d->refs++; }
static void drm_dev_put(struct drm_device *d) { assert(d->refs-- > 0); }
static bool drm_dev_enter(struct drm_device *d, int *idx) { *idx = d == &drm[1]; d->sections += !d->unplugged; return !d->unplugged; }
static void drm_dev_exit(int idx) { drm[idx].sections--; }
static void drm_crtc_handle_vblank(struct drm_crtc *c) { c->vblanks++; }
static int events, polls;
static void nv_rs_drm_cb_vblank(u32 gpu_id, u32 head);
/* a poll that is under way also sends the event, and disabling waits for it */
static void drm_kms_helper_poll_disable(struct drm_device *d) { assert(d->refs == 1); polls--; nv_rs_drm_cb_vblank(0x200, 1); }
static void drm_kms_helper_poll_enable(struct drm_device *d) { assert(d->refs == 1); polls++; }
static void drm_kms_helper_hotplug_event(struct drm_device *d) {
    assert(d->refs == 1 && d->sections == 1);
    nv_rs_drm_cb_vblank(0x200, 1); /* the head it lights completes */
    events++;
}
"""

MAIN = r"""
int main(void) {
    nv_rs_drm_cb_hotplug(0x200, 1);
    assert(events == 1 && devices[1].crtcs[1].base.vblanks == 1);
    nv_rs_drm_cb_gpu_suspend(0x200);
    nv_rs_drm_cb_gpu_resume(0x200);
    assert(events == 2 && polls == 0 && devices[1].crtcs[1].base.vblanks == 3);
    nv_rs_drm_cb_hotplug(0x300, 1); /* not ours */
    drm[1].unplugged = true;
    nv_rs_drm_cb_hotplug(0x200, 1);
    modeset = false;
    nv_rs_drm_cb_hotplug(0x100, 1);
    assert(events == 2 && !nv_rs_drm_list_lock.held);
    for (int i = 0; i < 2; i++)
        assert(drm[i].refs == 0 && drm[i].sections == 0);
    return 0;
}
"""


class DrmHotplugListLock(unittest.TestCase):
    def test_no_event_under_the_lock_the_vblank_callback_takes(self):
        source = DRM_SOURCE.read_text()
        funcs = [extract_function(source, f"static {name}(") for name in (
            "struct drm_device *nv_rs_drm_get_modeset_dev", "void nv_rs_drm_cb_gpu_suspend",
            "void nv_rs_drm_send_hotplug", "void nv_rs_drm_cb_gpu_resume", "void nv_rs_drm_cb_hotplug",
            "void nv_rs_drm_cb_vblank")]
        with tempfile.TemporaryDirectory() as tmp:
            probe = Path(tmp) / "hotplug"
            subprocess.run([*cc_cmd(), "-std=gnu11", "-Wall", "-Werror", "-x", "c", "-", "-o", str(probe)],
                           input="\n".join([MOCK, *funcs, MAIN]), text=True, check=True)
            run_probe(probe, "drm_hotplug_list_lock", cwd=tmp)


if __name__ == "__main__":
    unittest.main()
