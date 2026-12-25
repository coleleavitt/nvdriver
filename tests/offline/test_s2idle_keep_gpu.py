"""s2idle_keep_gpu (pci_driver.c): when a suspend leaves the GPU running, and what resume does then."""
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

_VM_TESTS = str(Path(__file__).resolve().parents[1] / "vm")
if _VM_TESTS not in sys.path:
    sys.path.insert(0, _VM_TESTS)
from cc_helper import cc_cmd, run_probe  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PRELUDE = r"""
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
typedef uint32_t u32;
typedef int suspend_state_t;
#define EIO 5
#define EBUSY 16
#define NV_RS_GATE_DRAIN_MS 12000u
#define ENOSYS 38
#define CONFIG_SUSPEND 1
#define PM_SUSPEND_ON 0
#define PM_SUSPEND_TO_IDLE 1
#define PM_SUSPEND_MEM 3
#define NV_RS_PM_ACTION_STANDBY 1u
#define READ_ONCE(x) (x)
#define dev_info(d, ...) ((void)(d), (void)snprintf(NULL, 0, __VA_ARGS__))
#define dev_err dev_info
#define dev_warn dev_info
struct device { int unused; };
struct pci_dev { struct device dev; bool state_saved; };
struct nv_rs_gpu_owner { int unused; };
#define to_pci_dev(d) ((struct pci_dev *)(d))
static struct nv_rs_gpu_owner owner;
static int s2idle_keep_gpu;
static bool suspended, active, in_use, lost, stopped, bound;
static int supplied, pm_suspend_target_state, saves, save_error, teardowns, resumes;
static void *pci_get_drvdata(struct pci_dev *p) { (void)p; return bound ? &owner : NULL; }
static void *nv_rs_gpu_owner_state(struct nv_rs_gpu_owner *o) { return o; }
static int gate_error;
static bool gate_closed;
static unsigned int nv_rs_pm_gate_timeouts, gate_timeouts;
static int nv_rs_gate_close(const void *d, unsigned int ms) { (void)d; (void)ms; gate_closed = !gate_error; return gate_error; }
static void nv_rs_gate_open(const void *d) { (void)d; gate_closed = false; }
static unsigned int nv_rs_gate_timeouts(void) { return gate_timeouts; }
static bool nv_rs_gpu_pm_is_suspended(const void *g) { (void)g; return suspended; }
static bool nv_rs_gpu_owner_runtime_active(struct nv_rs_gpu_owner *o) { (void)o; return active; }
static bool nv_rs_gpu_pm_has_resume_failed(const void *g) { (void)g; return false; }
static int power_supply_is_system_supplied(void) { return supplied; }
static u32 nv_rs_pdev_gpu_id(struct pci_dev *p) { (void)p; return 0x100; }
static bool sleep_save_vram;
static int system_freezable_wq, nv_rs_pm_restart_work, queued;
#define msecs_to_jiffies(ms) (ms)
#define queue_delayed_work(q, w, d) ((void)(q), (void)(w), (void)(d), ++queued)
static bool nv_rs_uvm_gpu_in_use(u32 id) { assert(id == 0x100 && (gate_closed || sleep_save_vram)); return in_use; }
/* waits for ever on a GPU without GSP-RM, whose worker holds the mutex */
static int nv_rs_gpu_pm_verify_alive(void *g) { (void)g; assert(!stopped); return lost ? -EIO : 0; }
static bool nv_rs_ga10x_gsp_alive(u32 id) { assert(id == 0x100); return !stopped; }
#define NV_RS_PM_QUARANTINE_NONE 0
static bool asleep; static int save_result, d3_error, power_error, restore_error, displays;
static void nv_rs_modeset_notify_suspend(u32 id) { (void)id; --displays; }
static void nv_rs_modeset_notify_resume(u32 id) { (void)id; ++displays; }
static bool saved_for_hibernation, nv_rs_pm_image_made; static int reserved;
static void nv_rs_ga10x_sleep_reserve(u32 id, bool reserve) { (void)id; reserved = reserve; }
static bool gets_idle, mappings_away, channels_off, diagnostic_held, late_save, kept, gone; static int quiesces;
/* the save stops the channels; only a restore or a teardown lets them run again */
static int nv_rs_ga10x_sleep_save(u32 id, bool hibernate)
{
    (void)id; assert(!asleep); saved_for_hibernation = hibernate;
    asleep = kept = save_result == 0;
    channels_off = mappings_away = asleep || late_save;
    return save_result;
}
static void nv_rs_rmapi_fail_user_mappings(u32 id) { (void)id; assert(mappings_away); gone = true; }
static void nv_rs_ga10x_sleep_discard(u32 id) { (void)id; assert(asleep); kept = false; }
static bool unsupported; static bool nv_rs_ga10x_sleep_supported(u32 id) { (void)id; return !unsupported; }
static bool exported; static bool nv_rs_dmabuf_any_live(void) { return exported; }
static bool nv_rs_ga10x_asleep(u32 id) { (void)id; return asleep; }
static int nv_rs_ga10x_sleep_restore(u32 id, bool powered)
{
    int error = !powered ? -EIO : kept ? restore_error : -EBUSY;

    (void)id; asleep = kept = false; /* what was saved is used up, also when the restore fails */
    if (!error) channels_off = mappings_away = false;
    return error;
}
#define device_lock(d) ((void)(d))
#define device_unlock(d) ((void)(d))
static bool nv_rs_ga10x_sleep_quiesce(u32 id) { (void)id; ++quiesces; mappings_away = gets_idle; return gets_idle; }
static bool nv_rs_ga10x_sleep_end(u32 id) { (void)id; if (!channels_off) mappings_away = false; return !channels_off; }
static bool nv_rs_gpu_owner_wait_diagnostic_open(struct nv_rs_gpu_owner *o, unsigned int ms)
{ (void)o; assert(ms); return !diagnostic_held; }
static int nv_rs_pm_enter_d3hot(struct pci_dev *p, bool runtime)
{ assert(!runtime); p->state_saved = true; return d3_error; }
static int power_failures; /* how many tries fail before one works */
static int nv_rs_pm_power_on_and_verify(struct device *d, struct pci_dev *p, struct nv_rs_gpu_owner *o, void *g, u32 id,
                                        u32 q, bool *r)
{ (void)d; (void)o; (void)g; (void)id; assert(q == 0 && !r && p->state_saved);
  if (nv_rs_pm_image_made) assert(gate_closed);
  return power_failures > 0 ? --power_failures, -EIO : power_error; }
static int config_saves, returned_to_d3;
static int nv_rs_pci_save_state_master_disabled(struct pci_dev *p) { p->state_saved = true; ++config_saves; return 0; }
static void nv_rs_pm_return_to_d3hot(struct pci_dev *p, bool disable) { (void)p; assert(disable); ++returned_to_d3; }
/* as the PCI core: the flag is set before the part that can fail */
static int pci_save_state(struct pci_dev *p) { ++saves; p->state_saved = true; return save_error; }
#define NV_RS_PM_ACTION_HIBERNATE 0u
static int teardown_error;
static int nv_rs_pm_do_suspend(struct device *d, u32 action) {
    (void)d; assert(action <= NV_RS_PM_ACTION_STANDBY && gate_closed); ++teardowns; suspended = !teardown_error;
    if (suspended && channels_off) channels_off = mappings_away = false; /* the teardown ends the pause */
    return teardown_error;
}
static int nv_rs_pm_do_resume(struct device *d) { (void)d; assert(gate_closed); if (suspended) ++resumes; suspended = false; return 0; }
"""
MAIN = r"""
static void reset(void) {
    s2idle_keep_gpu = 1; active = in_use = bound = true; supplied = 1; suspended = lost = stopped = false;
    sleep_save_vram = asleep = false; save_result = d3_error = power_error = restore_error = displays = 0;
    late_save = kept = channels_off = mappings_away = gone = false;
    pm_suspend_target_state = PM_SUSPEND_TO_IDLE; saves = save_error = teardowns = resumes = 0;
    gate_error = 0; gate_closed = false; gate_timeouts = nv_rs_pm_gate_timeouts;
}
#define TORN_DOWN(change) do { reset(); change; assert(nv_rs_pmops_suspend(&pdev.dev) == 0); \
    assert(teardowns == 1 && gate_closed); assert(nv_rs_pmops_resume(&pdev.dev) == 0 && !gate_closed); } while (0)
/* the GPU stays on; its PCI state is saved only in the noirq phase, so an aborted sleep writes nothing back */
#define STAYS_ON(change) do { reset(); change; assert(nv_rs_pmops_prepare(&pdev.dev) == 1); \
    assert(nv_rs_pmops_suspend(&pdev.dev) == 0 && teardowns == 0 && !pdev.state_saved && gate_closed); \
    assert(nv_rs_pmops_suspend_noirq(&pdev.dev) == 0 && pdev.state_saved); \
    assert(nv_rs_pmops_resume_noirq(&pdev.dev) == 0 && !pdev.state_saved); \
    assert(nv_rs_pmops_resume(&pdev.dev) == 0 && teardowns == 0 && resumes == 0 && !gate_closed); } while (0)
#define NOT_REFUSED(change) do { reset(); s2idle_keep_gpu = 2; pm_suspend_target_state = PM_SUSPEND_MEM; change; \
    assert(nv_rs_pmops_prepare(&pdev.dev) == 1); } while (0)
int main(void) {
    struct pci_dev pdev = { 0 };
    STAYS_ON((void)0);
    STAYS_ON(s2idle_keep_gpu = 2; in_use = false; supplied = 0);
    /* S3 would end the session */
    reset(); s2idle_keep_gpu = 2; pm_suspend_target_state = PM_SUSPEND_MEM;
    assert(nv_rs_pmops_prepare(&pdev.dev) == -EBUSY && teardowns == 0);
    /* nothing to lose, not asked for, or a hibernation (or the boot that restores one) */
    NOT_REFUSED(active = false);
    NOT_REFUSED(stopped = true);
    NOT_REFUSED(s2idle_keep_gpu = 1);
    NOT_REFUSED(pm_suspend_target_state = PM_SUSPEND_ON);
    /* a GPU that was powered down keeps the state its own suspend saved */
    reset(); s2idle_keep_gpu = 0;
    assert(nv_rs_pmops_suspend(&pdev.dev) == 0 && teardowns == 1);
    pdev.state_saved = true;
    assert(nv_rs_pmops_suspend_noirq(&pdev.dev) == 0 && saves == 0);
    assert(nv_rs_pmops_resume_noirq(&pdev.dev) == 0 && pdev.state_saved);
    pdev.state_saved = false;
    /* without a saved state the PCI core would power the GPU down: give the sleep up, with nothing to write back, if
     * possible before a GPU is torn down */
    for (int keep = 1; keep <= 2; keep++) {
        reset(); s2idle_keep_gpu = keep; save_error = -EIO;
        assert(nv_rs_pmops_prepare(&pdev.dev) == -EIO && saves == 1 && !pdev.state_saved);
        active = false;
        assert(nv_rs_pmops_prepare(&pdev.dev) == 1 && saves == 1);
    }
    reset(); s2idle_keep_gpu = 0; save_error = -EIO;
    assert(nv_rs_pmops_prepare(&pdev.dev) == 1 && saves == 0);
    reset();
    assert(nv_rs_pmops_suspend(&pdev.dev) == 0);
    save_error = -EIO;
    assert(nv_rs_pmops_suspend_noirq(&pdev.dev) == -EIO && !pdev.state_saved);
    assert(nv_rs_pmops_resume(&pdev.dev) == 0 && teardowns == 0 && !gate_closed);
    /* a call is still inside, or another GPU gave up: the sleep is refused before the GPU is touched */
    reset(); gate_error = -EBUSY;
    assert(nv_rs_pmops_suspend(&pdev.dev) == -EBUSY && teardowns == 0 && !gate_closed);
    reset(); ++gate_timeouts;
    assert(nv_rs_pmops_suspend(&pdev.dev) == -EBUSY && teardowns == 0 && !gate_closed);
    TORN_DOWN(s2idle_keep_gpu = 0);
    TORN_DOWN(s2idle_keep_gpu = 2; lost = true);
    TORN_DOWN(pm_suspend_target_state = PM_SUSPEND_MEM);
    TORN_DOWN(active = false);
    TORN_DOWN(supplied = 0);
    TORN_DOWN(supplied = -ENOSYS); /* a kernel without CONFIG_POWER_SUPPLY cannot tell */
    TORN_DOWN(in_use = false);
    TORN_DOWN(lost = true);
    TORN_DOWN(stopped = true);
    /* it stayed on, but was lost while the system slept */
    reset();
    assert(nv_rs_pmops_suspend(&pdev.dev) == 0 && teardowns == 0);
    lost = true;
    assert(nv_rs_pmops_resume(&pdev.dev) == 0 && teardowns == 1 && resumes == 1 && !gate_closed);
    /* it cannot be torn down: no success for a GPU whose GSP-RM is gone */
    reset();
    assert(nv_rs_pmops_suspend(&pdev.dev) == 0);
    stopped = true; teardown_error = -EIO;
    assert(nv_rs_pmops_resume(&pdev.dev) == -EIO && resumes == 0 && !gate_closed);
    teardown_error = 0;
    /* the GPU answers, but its GSP-RM is gone */
    reset();
    assert(nv_rs_pmops_suspend(&pdev.dev) == 0 && teardowns == 0);
    stopped = true;
    assert(nv_rs_pmops_resume(&pdev.dev) == 0 && teardowns == 1 && resumes == 1 && !gate_closed);
    /* on battery its state is saved, and returns */
    reset(); sleep_save_vram = true; supplied = 0;
    assert(nv_rs_pmops_suspend(&pdev.dev) == 0 && asleep && teardowns == 0 && saves == 0 && gate_closed);
    /* it is powered down: the PCI state that its suspend saved stays as it is until the resume writes it back */
    assert(nv_rs_pmops_suspend_noirq(&pdev.dev) == 0 && saves == 0);
    assert(nv_rs_pmops_resume_noirq(&pdev.dev) == 0 && pdev.state_saved);
    assert(nv_rs_pmops_resume(&pdev.dev) == 0 && !asleep && teardowns == 0 && resumes == 0 && displays == 0 && !gate_closed);
    /* not without a program, and not when the save fails */
    TORN_DOWN((sleep_save_vram = true, supplied = 0, in_use = false));
    TORN_DOWN((sleep_save_vram = true, supplied = 0, save_result = -EIO));
    assert(displays == 0);
    /* nor while another device can use its video memory */
    exported = true;
    TORN_DOWN((sleep_save_vram = true, supplied = 0));
    exported = false;
    /* a GPU whose GSP-RM cannot save itself is not prepared either */
    reset(); sleep_save_vram = unsupported = true; quiesces = 0;
    assert(nv_rs_pm_quiesce(&pdev.dev, &pdev) == 0 && quiesces == 0);
    unsupported = false;
    /* its state does not return: it starts anew */
    reset(); sleep_save_vram = true; supplied = 0;
    assert(nv_rs_pmops_suspend(&pdev.dev) == 0 && asleep);
    restore_error = -EIO;
    assert(nv_rs_pmops_resume(&pdev.dev) == 0 && !asleep && teardowns == 1 && resumes == 1);
    /* the GPU does not power on: its state stays for a second try, before the user tasks run */
    for (int i = 0; i < 2; ++i) {
        reset(); sleep_save_vram = true; supplied = 0; queued = 0;
        assert(nv_rs_pmops_suspend(&pdev.dev) == 0 && asleep);
        power_error = -EIO;
        assert(nv_rs_pmops_resume(&pdev.dev) == -EIO && asleep && kept && teardowns == 0 && gate_closed);
        if (i) power_error = 0;
        nv_rs_pmops_complete(&pdev.dev);
        assert(asleep == !i && !kept && mappings_away == !i && teardowns == 0 && queued == !i && gone == !i && !gate_closed);
    }
    /* never torn down while it is off, also in the next sleep, and restarted without its programs when it powers on */
    {
        bool blocked = false;

        reset(); sleep_save_vram = true; supplied = 0; queued = 0;
        assert(nv_rs_pmops_suspend(&pdev.dev) == 0);
        power_error = -EIO;
        assert(nv_rs_pmops_resume(&pdev.dev) == -EIO);
        nv_rs_pmops_complete(&pdev.dev);
        assert(nv_rs_pm_quiesce(&pdev.dev, NULL) == 0 && asleep && queued == 2);
        assert(nv_rs_pm_restart_one(&pdev.dev, &blocked) == 0 && blocked && asleep && !gate_closed);
        config_saves = 0;
        assert(nv_rs_pmops_suspend(&pdev.dev) == 0 && asleep && gate_closed && config_saves == 1 && saves == 0);
        assert(nv_rs_pmops_resume(&pdev.dev) == -EIO && asleep && teardowns == 0);
        nv_rs_pmops_complete(&pdev.dev);
        assert(asleep && mappings_away && !gate_closed);
        /* a call into the driver does not end: off again until the next try */
        power_error = 0; blocked = false; gate_error = -EBUSY;
        assert(nv_rs_pm_restart_one(&pdev.dev, &blocked) == 0 && blocked && asleep && returned_to_d3 == 1);
        blocked = false; gate_error = 0;
        assert(nv_rs_pm_restart_one(&pdev.dev, &blocked) == 0 && !blocked && !asleep && !mappings_away);
        assert(teardowns == 1 && resumes == 1 && !gate_closed);
    }
    /* a save that fails after the pause: the teardown ends the pause */
    reset(); sleep_save_vram = true; supplied = 0; save_result = -EIO; late_save = true; teardown_error = -EIO;
    assert(nv_rs_pmops_suspend(&pdev.dev) == -EIO && !asleep && channels_off && mappings_away && !gate_closed);
    teardown_error = 0;
    assert(nv_rs_pmops_suspend(&pdev.dev) == 0 && teardowns == 2 && !channels_off && !mappings_away);
    assert(nv_rs_pmops_resume(&pdev.dev) == 0 && resumes == 1 && !gate_closed);
    /* before the freeze: only for a GPU that will be saved; after the suspend the programs have it back */
    reset(); quiesces = 0; gets_idle = true;
    assert(nv_rs_pm_quiesce(&pdev.dev, &pdev) == 0 && quiesces == 0);
    sleep_save_vram = true;
    assert(nv_rs_pm_quiesce(&pdev.dev, &pdev) == 0 && quiesces == 1 && mappings_away && reserved);
    assert(nv_rs_pm_quiesce(&pdev.dev, NULL) == 0 && quiesces == 1 && !mappings_away && !reserved);
    /* a GPU that does not get idle keeps its programs running and does not stop the suspend */
    gets_idle = false;
    assert(nv_rs_pm_quiesce(&pdev.dev, &pdev) == 0 && quiesces == 2 && !mappings_away && !reserved);
    /* hibernation: the image has the saved state, and the GPU stays off while it is written, also after .complete */
    reset(); sleep_save_vram = true;
    assert(nv_rs_pmops_freeze(&pdev.dev) == 0 && asleep && saved_for_hibernation && teardowns == 0);
    assert(nv_rs_pmops_thaw(&pdev.dev) == 0);
    nv_rs_pmops_complete(&pdev.dev);
    assert(asleep && kept && gate_closed && nv_rs_pm_image_made);
    /* the kernel that loads the image of a test_resume quiesces the GPU, which is still off */
    assert(nv_rs_pmops_freeze(&pdev.dev) == 0 && asleep && kept && teardowns == 0);
    nv_rs_pm_image_made = false; /* as in the image */
    assert(nv_rs_pmops_restore(&pdev.dev) == 0 && !asleep && teardowns == 0 && resumes == 0 && displays == 0 && !gate_closed);
    /* the GPU does not power on from the image: the second try is in .complete */
    assert(nv_rs_pmops_freeze(&pdev.dev) == 0);
    power_error = -EIO;
    assert(nv_rs_pmops_restore(&pdev.dev) == -EIO && asleep && kept && gate_closed);
    power_error = 0;
    nv_rs_pmops_complete(&pdev.dev);
    assert(!asleep && !mappings_away && teardowns == 0 && !gate_closed);
    /* it fails after the snapshot: no restore, so the notifier wakes the GPU, or gives the programs up */
    for (int i = 0; i < 2; ++i) {
        reset(); sleep_save_vram = true; queued = 0; reserved = 1;
        assert(nv_rs_pmops_freeze(&pdev.dev) == 0 && nv_rs_pmops_thaw(&pdev.dev) == 0);
        nv_rs_pmops_complete(&pdev.dev);
        assert(asleep && gate_closed);
        power_error = i ? -EIO : 0;
        assert(nv_rs_pm_quiesce(&pdev.dev, NULL) == 0 && asleep == i && mappings_away == i && gone == i && queued == i);
        assert(!kept && !reserved && teardowns == 0 && !gate_closed);
        nv_rs_pm_image_made = false; /* as the notifier does after all devices */
    }
    /* there it gets a second try too */
    reset(); sleep_save_vram = true; queued = 0;
    assert(nv_rs_pmops_freeze(&pdev.dev) == 0 && nv_rs_pmops_thaw(&pdev.dev) == 0);
    power_failures = 1;
    assert(nv_rs_pm_quiesce(&pdev.dev, NULL) == 0 && !asleep && !gone && !mappings_away && teardowns == 0 && queued == 0);
    assert(!gate_closed && power_failures == 0);
    nv_rs_pm_image_made = false;
    /* without the option a hibernation tears the GPU down as before */
    reset();
    assert(nv_rs_pmops_freeze(&pdev.dev) == 0 && !asleep && teardowns == 1);
    assert(nv_rs_pmops_restore(&pdev.dev) == 0 && resumes == 1 && !gate_closed);
    reset();
    assert(nv_rs_pmops_freeze(&pdev.dev) == 0 && nv_rs_pmops_thaw(&pdev.dev) == 0 && !gate_closed);
    /* channels left off by a failed restore: torn down once the diagnostic open is gone, not while it is there */
    for (int i = 0; i < 2; ++i) {
        reset(); channels_off = mappings_away = true; diagnostic_held = i; queued = 0;
        assert(nv_rs_pm_quiesce(&pdev.dev, NULL) == 0 && teardowns == !i && resumes == !i && mappings_away == i && !gate_closed);
        assert(queued == i);
    }
    /* the work tries again while the teardown is refused, and restarts the GPU when it is not */
    bool blocked = false;
    teardown_error = -EIO;
    assert(nv_rs_pm_restart_one(&pdev.dev, &blocked) == 0 && blocked && resumes == 0 && mappings_away && !gate_closed);
    teardown_error = 0; blocked = false;
    assert(nv_rs_pm_restart_one(&pdev.dev, &blocked) == 0 && !blocked && resumes == 1 && !mappings_away && !gate_closed);
    channels_off = diagnostic_held = mappings_away = false;
    /* neither the saved state nor a teardown: no success */
    reset(); sleep_save_vram = true; supplied = 0;
    assert(nv_rs_pmops_suspend(&pdev.dev) == 0 && asleep);
    restore_error = teardown_error = -EIO;
    assert(nv_rs_pmops_resume(&pdev.dev) == -EIO && gate_closed);
    nv_rs_pmops_complete(&pdev.dev);
    assert(teardowns == 1 && resumes == 0 && channels_off && mappings_away && !gate_closed);
    teardown_error = 0;
    assert(nv_rs_pm_quiesce(&pdev.dev, NULL) == 0 && teardowns == 2 && resumes == 1);
    assert(!channels_off && !mappings_away && !gate_closed);
    /* D3 refused: the programs go on */
    reset(); sleep_save_vram = true; supplied = 0; d3_error = -EIO;
    assert(nv_rs_pmops_suspend(&pdev.dev) == -EIO && !asleep && teardowns == 0 && displays == 0 && !gate_closed);
    return 0;
}
"""


class S2idleKeepGpu(unittest.TestCase):
    def test_decision_and_resume(self) -> None:
        source = (ROOT / "kernel-open/nvidia/pci_driver.c").read_text()
        functions = [
            re.search(rf"^static \w+ {name}\([^;{{]*\n{{.*?^}}\n", source, re.S | re.M).group(0)
            for name in (
                "nv_rs_pm_running", "nv_rs_pm_session_alive", "nv_rs_pm_save_state", "nv_rs_pm_target",
                "nv_rs_pmops_prepare", "nv_rs_pm_stays_on", "nv_rs_pm_can_save", "nv_rs_pm_saved",
                "nv_rs_pm_power_on_saved", "nv_rs_pm_restore_saved", "nv_rs_pm_resume_saved",
                "nv_rs_pm_restart_later", "nv_rs_pm_resume_last", "nv_rs_pmops_complete", "nv_rs_pm_restart_blocked", "nv_rs_pm_restart_asleep",
                "nv_rs_pm_restart_one", "nv_rs_pm_quiesce", "nv_rs_pm_system_suspend", "nv_rs_pm_system_resume",
                "nv_rs_pmops_freeze", "nv_rs_pmops_thaw", "nv_rs_pmops_restore", "nv_rs_pmops_suspend",
                "nv_rs_pmops_suspend_noirq", "nv_rs_pmops_resume_noirq", "nv_rs_pmops_resume")
        ]
        table = re.search(r"dev_pm_ops nv_rs_pm_ops = \{.*?^\};", source, re.S | re.M).group(0)
        for phase in ("prepare", "complete", "suspend", "suspend_noirq", "resume_noirq", "resume", "freeze", "thaw",
                      "restore"):
            self.assertRegex(table, rf"\.{phase}\s*= nv_rs_pmops_{phase},")
        with tempfile.TemporaryDirectory() as directory:
            program = Path(directory, "test")
            Path(directory, "test.c").write_text(PRELUDE + "\n".join(functions) + MAIN)
            subprocess.run(
                [*cc_cmd(), "-std=c2x", "-Wall", "-Wextra", "-Werror",
                 f"{directory}/test.c", "-o", program], check=True)
            run_probe(program, "s2idle_keep_gpu")


if __name__ == "__main__":
    unittest.main()
