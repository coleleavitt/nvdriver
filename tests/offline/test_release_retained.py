"""release_retained (pci_driver.c): what it refuses, and that memory is freed only after a successful reset."""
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
PRELUDE = r"""
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/types.h>
typedef uint32_t u32;
struct device { int refs, pm; bool locked; };
struct device_driver { int unused; };
struct pci_dev { struct device dev; };
static struct pci_dev gpu;
static int pci_bus_type;
static bool kept, freed, quiesced;
static int reset_error, resets;
static struct device *bus_find_device_by_name(int *bus, struct device *start, const char *name) {
    assert(bus == &pci_bus_type && !start);
    if (strcmp(name, "0000:01:00.0\n")) return NULL;
    ++gpu.dev.refs; return &gpu.dev;
}
#define to_pci_dev(d) ((struct pci_dev *)(d))
static int resume_error, resumes, vfs;
static bool sriov_pending;
static int pm_runtime_resume_and_get(struct device *d) { ++resumes; if (!resume_error) ++d->pm; return resume_error; }
static int pci_num_vf(struct pci_dev *p) { (void)p; return vfs; }
static bool nv_rs_sriov_teardown_pending(const struct pci_dev *p) { (void)p; return sriov_pending; }
#define CONFIG_PCI_IOV 1
#define pm_runtime_put_noidle(d) (--(d)->pm)
#define put_device(d) (--(d)->refs)
#define dev_warn(d, ...) ((void)(d), (void)snprintf(NULL, 0, __VA_ARGS__))
#define dev_info dev_warn
static bool lock_busy;
static int pci_dev_trylock(struct pci_dev *p) {
    assert(p->dev.pm && !p->dev.locked); p->dev.locked = !lock_busy; return !lock_busy;
}
static void pci_dev_unlock(struct pci_dev *p) { assert(p->dev.locked); p->dev.locked = false; }
static bool gone_before_lock;
static bool nv_rs_has_retained(struct device *d) { return kept && !(d->locked && gone_before_lock); }
static int nv_rs_pci_flr_unbound(struct pci_dev *p) { assert(p->dev.locked); ++resets; return reset_error; }
static unsigned int nv_rs_free_retained(struct device *d) {
    assert(d->locked && resets && !reset_error && quiesced); freed = true; return 3;
}
static u32 nv_rs_pdev_gpu_id(struct pci_dev *p) { (void)p; return 0x100; }
static bool table_full;
static bool nv_rs_modeset_dma_note_gpu_quiescence(u32 id, bool q) {
    assert(id == 0x100 && !freed); quiesced = q && !table_full; return !table_full;
}
"""
MAIN = r"""
static ssize_t run(const char *name, bool has, int error) {
    struct device_driver driver = {0};
    kept = has; reset_error = error; resets = 0; freed = quiesced = false;
    ssize_t rc = release_retained_store(&driver, name, strlen(name));
    assert(!gpu.dev.refs && !gpu.dev.pm && !gpu.dev.locked && freed == quiesced);
    return rc;
}
int main(void) {
    const char *name = "0000:01:00.0\n";
    assert(run("0000:02:00.0\n", true, 0) == -ENODEV && !resets && !freed);
    /* a function nothing was kept for is not even woken; the answer under the device lock is the one that counts */
    assert(run(name, false, 0) == -ENOENT && !resumes && !resets && !freed);
    gone_before_lock = true; assert(run(name, true, 0) == -ENOENT && resumes == 1 && !resets && !freed); gone_before_lock = false;
    assert(run(name, true, -EBUSY) == -EBUSY && !freed);
    assert(run(name, true, -ENOTTY) == -ENOTTY && resets == 1 && !freed);
    resume_error = -EINVAL; assert(run(name, true, 0) == -EINVAL && !resets && !freed); resume_error = 0;
    lock_busy = true; assert(run(name, true, 0) == -EBUSY && !resets && !freed); lock_busy = false;
    vfs = 1; assert(run(name, true, 0) == -EBUSY && !resets && !freed); vfs = 0;
    sriov_pending = true; assert(run(name, true, 0) == -EBUSY && !resets && !freed); sriov_pending = false;
    table_full = true; assert(run(name, true, 0) == -ENOSPC && resets == 1 && !freed); table_full = false;
    assert(run(name, true, 0) == (ssize_t)strlen(name) && resets == 1 && freed);
    return 0;
}
"""


class ReleaseRetainedTests(unittest.TestCase):
    def test_frees_only_after_a_successful_reset(self):
        source = (ROOT / "kernel-open/nvidia/pci_driver.c").read_text()
        start = source.index("static ssize_t release_retained_store(")
        store = source[start:source.index("static DRIVER_ATTR_WO(release_retained)", start)]
        with tempfile.TemporaryDirectory() as d:
            c, exe = Path(d) / "fixture.c", Path(d) / "fixture"
            c.write_text(PRELUDE + store + MAIN)
            subprocess.run([*cc_cmd(), "-std=gnu11", "-Wall", "-Werror", "-Wno-unused-function", str(c), "-o", str(exe)],
                           check=True)
            run_probe(exe, "release_retained")


if __name__ == "__main__":
    unittest.main()
