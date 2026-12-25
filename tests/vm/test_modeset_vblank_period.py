"""Check the virtual display clock and the hardware watchdog with public DRM timings."""

from fractions import Fraction
from pathlib import Path
import subprocess
import tempfile
import unittest

if __package__:
    from .cc_helper import cc_cmd, run_probe
else:
    from cc_helper import cc_cmd, run_probe

SOURCE = Path(__file__).resolve().parents[2] / "kernel-open/nvidia-modeset/nvidia_rs_modeset.c"

MOCK = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <assert.h>
#include <stdbool.h>
typedef uint32_t u32;
typedef uint64_t u64;
enum hrtimer_restart { HRTIMER_NORESTART };
struct hrtimer {
    u64 expires;
    enum hrtimer_restart (*function)(struct hrtimer *);
};
struct nv_rs_kms_head_state {
    struct { u32 htotal, vtotal, pixel_clock_khz, flags; } mode;
    struct nv_rs_kms_device *dev;
    struct hrtimer virtual_timer;
    u64 virtual_deadline_ns, virtual_period_ns;
    int vblank_enabled, vblank_waiters_count, hw_vblank_seen;
    int vblank_work, vblank_work_lock;
};
struct nv_rs_kms_device {
    u32 gpu_id, num_heads;
    struct nv_rs_kms_head_state heads[1];
};
static u64 mock_now;
static bool running;
#define container_of(p, t, f) ((t *)((char *)(p) - offsetof(t, f)))
#define EINVAL 22
#define nv_rs_kms_wq 1
#define hrtimer_init(t, clock, mode) ((void)0)
#define hrtimer_setup(t, fn, clock, mode) ((t)->function = (fn))
#define hrtimer_cancel(t) ((t)->expires = 0)
#define hrtimer_try_to_cancel(t) do { if (!running) hrtimer_cancel(t); } while (0)
#define cancel_delayed_work(w) (work = -1)
#define atomic_set(p, n) (*(p) = (n))
static int atomic_xchg(int *p, int v) { int old = *p; *p = v; return old; }
static int work;
#define U16_MAX UINT16_MAX
#define NSEC_PER_SEC 1000000000U
#define NSEC_PER_MSEC 1000000U
#define ns_to_ktime(v) (v)
#define ktime_get_ns() mock_now
#define hrtimer_start(t, at, mode) ((t)->expires = (at))
#define atomic_read(v) (*(v))
#define queue_delayed_work(wq, w, delay) ((void)(w), work = (delay))
#define spin_lock_irqsave(l, f) do { (f) = 0; assert(!*(l)); *(l) = 1; } while (0)
#define spin_unlock_irqrestore(l, f) do { (void)(f); assert(*(l)); *(l) = 0; } while (0)
#define div64_u64_rem(n, d, r) do { *(r) = (n) % (d); } while (0)
static unsigned int test_hz;
#define HZ test_hz
#define READ_ONCE(v) (v)
static bool kms_vblank_sem_active(struct nv_rs_kms_head_state *hs) { (void)hs; return false; }
#define DRM_MODE_FLAG_INTERLACE (1U << 4)
#define DRM_MODE_FLAG_DBLSCAN (1U << 5)
#define max_t(t, a, b) ((t)(a) > (t)(b) ? (t)(a) : (t)(b))
#define msecs_to_jiffies(ms) (((ms) * HZ + 999UL) / 1000UL)
#define div_u64(n, d) ((n) / (d))
#define div64_u64(n, d) ((n) / (d))
"""
WRAPPER = """
unsigned long run(u32 hz, u32 htotal, u32 vtotal, u32 clock, u32 flags) {
    struct nv_rs_kms_head_state hs = {{htotal, vtotal, clock, flags}};
    test_hz = hz;
    return kms_vblank_delay_jiffies(&hs);
}
static void virtual_clock(void) {
    struct nv_rs_kms_device dev = {0};
    struct nv_rs_kms_head_state hs = { .dev = &dev, .vblank_enabled = 1 };
    unsigned long flags;
    const u64 period = 4165221;
    test_hz = 250;
    mock_now = 1000000000;
    kms_virtual_timer_init(&hs);
    kms_start_vblank_locked(&hs);
    assert(hs.virtual_timer.expires == mock_now + 16 * NSEC_PER_MSEC);
    hs.mode.htotal = 2720;
    hs.mode.vtotal = 1619;
    hs.mode.pixel_clock_khz = 1057250;
    kms_virtual_set_period(&hs);
    u64 first = mock_now + period;
    assert(hs.virtual_timer.expires == first);
    for (unsigned i = 0; i < 1000; i++) {
        mock_now = first + i * period + 750000;
        assert(kms_virtual_tick(&hs));
        assert(hs.virtual_timer.expires == first + (i + 1) * period);
        /* A page flip or an extra waiter cannot push the next deadline out. */
        mock_now += 500000;
        kms_virtual_set_period(&hs);
        spin_lock_irqsave(&hs.vblank_work_lock, flags);
        kms_start_vblank_locked(&hs);
        spin_unlock_irqrestore(&hs.vblank_work_lock, flags);
        assert(!kms_virtual_tick(&hs));
    }
    mock_now = first + 1007 * period + 25;
    assert(kms_virtual_tick(&hs));
    assert(hs.virtual_timer.expires == first + 1008 * period);
    hs.vblank_enabled = 0;
    mock_now = hs.virtual_timer.expires;
    assert(kms_virtual_tick(&hs));
    assert(hs.virtual_deadline_ns == 0);
    assert(!kms_virtual_tick(&hs));
    kms_start_vblank_locked(&hs);
    mock_now += period;
    assert(kms_virtual_tick(&hs));
    assert(hs.virtual_deadline_ns == 0);
    /* Physical heads keep using the existing delayed work clock. */
    dev.gpu_id = 1;
    kms_start_vblank_locked(&hs);
    assert(work == 1 && !hs.virtual_deadline_ns);
    assert(kms_virtual_tick(&hs));
}

static void cancel_and_reenable(void) {
    struct nv_rs_kms_device dev = { .num_heads = 1 };
    struct nv_rs_kms_head_state *hs = &dev.heads[0];
    struct hrtimer *timer = &hs->virtual_timer;
    hs->dev = &dev;
    kms_virtual_timer_init(hs);
    assert(!kms_enable_vblank(&dev, 0));
    mock_now = timer->expires;
    /* A callback that was already running can queue work after the
     * non-synchronous cancellation. It must not signal the new mode. */
    running = true;
    kms_disable_vblank(&dev, 0);
    assert(!hs->virtual_deadline_ns && work == -1);
    assert(timer->function(timer) == HRTIMER_NORESTART && work == 0);
    running = false;
    assert(!kms_virtual_tick(hs));
    hs->mode.htotal = 2080;
    hs->mode.vtotal = 1235;
    hs->mode.pixel_clock_khz = 154000;
    kms_virtual_set_period(hs);
    assert(!hs->virtual_deadline_ns);
    assert(!kms_enable_vblank(&dev, 0));
    assert(timer->expires == mock_now + hs->virtual_period_ns);
    assert(!kms_virtual_tick(hs));

    /* Disabling DRM must leave an outstanding NVKMS one-shot intact. */
    hs->vblank_waiters_count = 1;
    kms_disable_vblank(&dev, 0);
    assert(timer->expires && timer->expires == hs->virtual_deadline_ns);
    mock_now = timer->expires;
    assert(kms_virtual_tick(hs) && !hs->virtual_deadline_ns);
    hs->vblank_waiters_count = 0;
    assert(!kms_enable_vblank(&dev, 0));
    mock_now = timer->expires;
    assert(timer->function(timer) == HRTIMER_NORESTART);
    kms_virtual_timer_fini(hs);
    assert(!timer->expires && !kms_virtual_tick(hs));
}

int main(int argc, char **argv) {
    if (argc == 1) {
        virtual_clock();
        cancel_and_reenable();
        return 0;
    }
    assert(argc == 6);
    printf("%lu", run(atoi(argv[1]), atoi(argv[2]), atoi(argv[3]), atoi(argv[4]), atoi(argv[5])));
    return 0;
}
"""


class VblankPeriodTests(unittest.TestCase):
    def test_cta_fields_and_kernel_timer_resolution(self):
        source = SOURCE.read_text()
        start = source.index("static u64 kms_vblank_ticks(")
        # vblank-sem helpers sit between the virtual clock and the unicast signal
        end = source.index("struct nv_rs_kms_vblank_sem_data_one_head {", start)
        enable = source.index("static int kms_enable_vblank(", end)
        disable = source.index("static int kms_get_crc32(", enable)
        program = MOCK + source[start:end] + source[enable:disable] + WRAPPER
        with tempfile.TemporaryDirectory() as tmp:
            probe = Path(tmp) / "period"
            for flags in ([], ["-DNV_RS_HAVE_HRTIMER_SETUP"]):
                subprocess.run([*cc_cmd(), "-Wall", "-Werror", *flags, "-x", "c", "-", "-o", str(probe)],
                               input=program, text=True, check=True)
                case = f"modeset_vblank_period{''.join(flags)}"
                run_probe(probe, case, cwd=tmp)

            def run(*args):
                try:
                    out = subprocess.check_output([str(probe), *map(str, args)], cwd=tmp, timeout=15)
                except subprocess.TimeoutExpired as exc:
                    raise AssertionError(
                        f"modeset_vblank_period({', '.join(map(str, args))}) probe timed out after 15s"
                    ) from exc
                return int(out)

            # CTA VIC 32, 33, 16, 5, 63, 1, plus double-scan and sub-tick periods.
            modes = [(2750, 1125, 74250, 0, 24), (2640, 1125, 74250, 0, 25),
                     (2200, 1125, 148500, 0, 60), (2200, 1125, 74250, 16, 60),
                     (2200, 1125, 297000, 0, 120), (800, 525, 25175, 0, Fraction(25175, 420)),
                     (2200, 1125, 148500, 32, 30), (1000, 1000, 1200000, 0, 1200)]
            for hz in (100, 250, 300, 1000):
                for h, v, clock, flags, refresh in modes:
                    with self.subTest(hz=hz, refresh=refresh, flags=flags):
                        expected = int(Fraction(hz, 1) / refresh + Fraction(1, 2))
                        self.assertEqual(run(hz, h, v, clock, flags), max(1, expected))
                for missing in [(0, 1125, 148500), (2200, 0, 148500), (2200, 1125, 0)]:
                    self.assertEqual(run(hz, *missing, 0), (16 * hz + 999) // 1000)


if __name__ == "__main__":
    unittest.main()
