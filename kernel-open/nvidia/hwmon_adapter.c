// SPDX-License-Identifier: MIT
/*
 * Native Linux /sys/class/hwmon interface for nvidia_rs.ko.
 *
 * Exposes standard lm-sensors / btop / nvtop / Prometheus node_exporter channels:
 *   - temp1_input (millidegrees C), temp1_max (slowdown mC), temp1_crit (shutdown mC)
 *   - temp2_input / temp2_label ("hotspot", GPU hotspot millidegrees C when present)
 *   - temp3_input / temp3_label ("mem", VRAM junction millidegrees C when present)
 *   - power1_average (microwatts), power1_cap (active TGP limit microwatts)
 *   - in0_input (millivolts)
 *   - opt-in (`hwmon_12vhpwr_pins=1|2`): curr1..6 (mA, labels, 9500 mA crit on
 *     12V-2x6 monitors) and in1..6 (mV, labels) from allowlisted 12V-2x6 I2C
 *     monitors (via GSP-RM NV40_I2C) or PMGR multi-rail channels
 * plus live GPU clock, utilization, and P-state sysfs attributes:
 *   - gpc_clock_mhz, mem_clock_mhz, gpu_util_pct, mem_util_pct, pstate
 *
 * On GA10x+ GSP-RM GPUs (or devices registered with a custom poll callback via
 * nv_rs_hwmon_register_dev_poll), reading any sensor transparently refreshes
 * telemetry (rate-limited by `hwmon_poll_ms`, default 500 ms, 0 = passive NVML
 * mirror only), making /sys/class/hwmon standalone without requiring a daemon.
 */
#include <linux/atomic.h>
#include <linux/build_bug.h>
#include <linux/device.h>
#include <linux/hwmon.h>
#include <linux/hwmon-sysfs.h>
#include <linux/jiffies.h>
#include <linux/limits.h>
#include <linux/math64.h>
#include <linux/minmax.h>
#include <linux/moduleparam.h>
#include <linux/mutex.h>
#include <linux/pci.h>
#include <linux/spinlock.h>
#include <linux/sysfs.h>
#include <linux/time64.h>
#include <linux/timekeeping.h>
#include <linux/workqueue.h>
#include "hwmon_adapter.h"

#define NV_RS_HWMON_MAX_GPUS 32
#define NV_RS_HWMON_POLL_MAX_MS 60000u
#define NV_RS_HWMON_LIMIT_BITS \
    (NV_RS_HWMON_VALID_TEMP_MAX | NV_RS_HWMON_VALID_TEMP_CRIT | NV_RS_HWMON_VALID_POWER_CAP)
/* Served-age bounds. Both are below the 2.5 s acquisition window the
 * owner's thermal controller accepts (its stale threshold), so a
 * successful hwmon read can satisfy the controller's freshness
 * contract. The bounds are never extended to bridge a long polling
 * interval: a configured hwmon_poll_ms above the active bound
 * legitimately returns -ENODATA between eligible acquisitions rather
 * than serving stale data. */
#define NV_RS_HWMON_MIRROR_MAX_AGE_MS 2000u
#define NV_RS_HWMON_ACTIVE_MAX_AGE_MS 2000u
/* Longest period between two polls of a live-limits provider by its
 * observer (nv_rs_hwmon_observe_fn), whatever hwmon_poll_ms is. The RUSD
 * provider dates a change against the poll before and serves it only
 * within 2 x its poll interval + 1 s (gsp_route::rusd_hwmon_sample), at
 * least 1200 ms for the shortest interval GSP-RM takes (100 ms), so a
 * healthy producer is never rejected; a stopped one still is. */
#define NV_RS_HWMON_OBSERVE_MAX_MS 500u
#define NV_RS_HWMON_PIN_MAX_AGE_MS    2000u
#define NV_RS_HWMON_LIVE_MASK                                             \
    (NV_RS_HWMON_VALID_TEMP | NV_RS_HWMON_VALID_TEMP_HOTSPOT |            \
     NV_RS_HWMON_VALID_TEMP_MEM | NV_RS_HWMON_VALID_POWER |               \
     NV_RS_HWMON_VALID_VOLT | NV_RS_HWMON_VALID_GPC_CLK |                 \
     NV_RS_HWMON_VALID_MEM_CLK | NV_RS_HWMON_VALID_GPU_UTIL |             \
     NV_RS_HWMON_VALID_MEM_UTIL | NV_RS_HWMON_VALID_PSTATE |              \
     NV_RS_HWMON_VALID_PIN_TELEMETRY)

enum nv_rs_hwmon_live_channel {
    NV_RS_HWMON_LIVE_TEMP = 0,
    NV_RS_HWMON_LIVE_TEMP_HOTSPOT,
    NV_RS_HWMON_LIVE_TEMP_MEM,
    NV_RS_HWMON_LIVE_POWER,
    NV_RS_HWMON_LIVE_VOLT,
    NV_RS_HWMON_LIVE_GPC_CLK,
    NV_RS_HWMON_LIVE_MEM_CLK,
    NV_RS_HWMON_LIVE_GPU_UTIL,
    NV_RS_HWMON_LIVE_MEM_UTIL,
    NV_RS_HWMON_LIVE_PSTATE,
    NV_RS_HWMON_LIVE_PIN_TELEMETRY,
    NV_RS_HWMON_LIVE_COUNT,
};

static const u32 nv_rs_hwmon_live_bits[NV_RS_HWMON_LIVE_COUNT] = {
    NV_RS_HWMON_VALID_TEMP,          NV_RS_HWMON_VALID_TEMP_HOTSPOT,
    NV_RS_HWMON_VALID_TEMP_MEM,      NV_RS_HWMON_VALID_POWER,
    NV_RS_HWMON_VALID_VOLT,          NV_RS_HWMON_VALID_GPC_CLK,
    NV_RS_HWMON_VALID_MEM_CLK,       NV_RS_HWMON_VALID_GPU_UTIL,
    NV_RS_HWMON_VALID_MEM_UTIL,      NV_RS_HWMON_VALID_PSTATE,
    NV_RS_HWMON_VALID_PIN_TELEMETRY,
};

static_assert(sizeof(struct nv_rs_hwmon_sample) == 128,
              "nv_rs_hwmon_sample ABI mismatch with Rust HwmonSample");

/*
 * CONFIG_HWMON is optional: Debian's cloud-amd64 kernel ships with it unset, and
 * hwmon_device_register_with_info()/hwmon_device_unregister() are then not built
 * at all, so modpost fails on the module. The telemetry plumbing below is a
 * convenience view over RM data that already exists -- compile it out and let the
 * Rust side mirror telemetry into nothing rather than refusing to build.
 */
#if IS_ENABLED(CONFIG_HWMON)

static unsigned int hwmon_poll_ms = 500;
module_param(hwmon_poll_ms, uint, 0644);
MODULE_PARM_DESC(hwmon_poll_ms,
                 "Minimum interval (ms) between active GSP-RM hwmon polls on sysfs read (default 500, 0 = passive mirror only; intervals above the 2 s served-age bound can return -ENODATA between polls once cached samples expire - freshness is never extended to bridge the gap). A GPU served from its RUSD buffer (GMCAPI releases) is read by its own observer at least every 500 ms while this is not 0. This controls host-side reads only: GSP-RM is asked to collect the hwmon sections into the buffer when the buffer is linked, whatever this is. After the provider was unavailable (e.g. a GSP-RM restart) the observer resumes with the next sysfs read");

static unsigned int hwmon_12vhpwr_pins;
static int nv_rs_hwmon_12vhpwr_pins_set(const char *val, const struct kernel_param *kp)
{
    unsigned int parsed = 0;
    int rc = kstrtouint(val, 0, &parsed);

    if (rc)
        return rc;
    if (parsed > 2u)
        return -EINVAL;
    *(unsigned int *)kp->arg = parsed;
    return 0;
}
static const struct kernel_param_ops nv_rs_hwmon_12vhpwr_pins_ops = {
    .set = nv_rs_hwmon_12vhpwr_pins_set,
    .get = param_get_uint,
};
module_param_cb(hwmon_12vhpwr_pins, &nv_rs_hwmon_12vhpwr_pins_ops, &hwmon_12vhpwr_pins, 0444);
MODULE_PARM_DESC(hwmon_12vhpwr_pins,
                 "Opt-in hwmon curr1..6 and in1..6 per-pin/multi-rail telemetry (0=off default, 1=allowlisted 12V-2x6 monitors via GSP-RM I2C + PMGR multi-rail, 2=force-probe I2C 0x2b + PMGR multi-rail)");

u32 nv_rs_hwmon_12vhpwr_pins(void)
{
    unsigned int mode = READ_ONCE(hwmon_12vhpwr_pins);
    return mode <= 2u ? (u32)mode : 0u;
}

u32 nv_rs_hwmon_poll_ms(void)
{
    return (u32)READ_ONCE(hwmon_poll_ms);
}

extern void nv_rs_rmapi_node_lock(void);
extern void nv_rs_rmapi_node_unlock(void);
extern int nv_rs_ga10x_hwmon_poll(u32 gpu_id, struct nv_rs_hwmon_sample *out);
/* The GPU's RUSD session (0: none); needs no lock. */
extern u32 nv_rs_ga10x_hwmon_session(u32 gpu_id);

struct nv_rs_hwmon_slot {
    bool in_use;
    bool removing;
    u32 gpu_id;
    /* Monotonic registration instance ID assigned under nv_rs_hwmon_lock and
     * published under sample_lock; distinguishes same-ID re-registrations (ABA). */
    u64 reg_seq;
    struct device *dev;
    struct device *hwmon_dev;
    nv_rs_hwmon_poll_fn poll_fn;
    void *poll_cookie;
    /* Live temp1 channel label (see nv_rs_hwmon_label): static string
     * literal, never freed. */
    const char *label;
    struct mutex poll_lock;
    spinlock_t sample_lock;
    u64 mirror_seq;
    bool has_poll;
    bool attempted;
    unsigned long last_poll_jiffies;
    unsigned long live_stamps[NV_RS_HWMON_LIVE_COUNT];
    /* The source's own deadline for a channel's value on CLOCK_MONOTONIC
     * (ktime_get_ns; NV_RS_HWMON_VALID_SOURCE_AGE; 0: none, the stamp is
     * the copy). */
    u64 live_src_deadline_ns[NV_RS_HWMON_LIVE_COUNT];
    /* The provider's session (nv_rs_hwmon_session) a dated value was read
     * in: a value of an earlier one is not served, however fresh. */
    u32 live_session[NV_RS_HWMON_LIVE_COUNT];
    u64 pub_seq[NV_RS_HWMON_LIVE_COUNT];
    atomic_t valid_mask;
    atomic_t temp_mc;
    atomic_t temp_hotspot_mc;
    atomic_t temp_mem_mc;
    atomic_t temp_max_mc;
    atomic_t temp_crit_mc;
    atomic64_t power_uw;
    atomic64_t power_cap_uw;
    atomic_t volt_mv;
    atomic_t gpc_mhz;
    atomic_t mem_mhz;
    atomic_t gpu_util_pct;
    atomic_t mem_util_pct;
    atomic_t pstate;
    /* Live fan channels updated via nv_rs_hwmon_update_fan() (outside 128-byte HwmonSample). */
    atomic_t fan_valid_mask;
    atomic_t fan_pwm;
    atomic_t fan_rpm;
    unsigned long fan_pwm_stamp;
    unsigned long fan_rpm_stamp;
    /* The provider measures the limits at every poll
     * (NV_RS_HWMON_VALID_LIMITS_LIVE, the RUSD one). Static limit
     * providers leave this false. */
    bool limits_live;
    /* The limit bits whose held value that provider measured, at
     * limits_stamp: only these are served within the live age bound and
     * dropped with the provider. A limit published otherwise (a poll
     * without NV_RS_HWMON_VALID_LIMITS_LIVE, nv_rs_hwmon_set_limits) is
     * static: it has no age bound, whatever the provider is. */
    u32 limits_live_bits;
    unsigned long limits_stamp;
    u64 limits_src_deadline_ns;
    u32 limits_session;
    /* Periodic poll of a live-limits provider (nv_rs_hwmon_observe_fn),
     * armed under poll_lock while observing is set. */
    bool observing;
    struct delayed_work observe_work;
    /* Protected by sample_lock. */
    u8 pin_valid_mask;
    u8 pin_source;
    u8 pin_guard_flags;
    unsigned long pin_stamps[NV_RS_HWMON_PIN_COUNT];
    u32 curr_pin_ma[NV_RS_HWMON_PIN_COUNT];
    u32 in_pin_mv[NV_RS_HWMON_PIN_COUNT];
};

static DEFINE_MUTEX(nv_rs_hwmon_lock);
/*
 * Initialize sample_lock statically once at load time rather than in
 * nv_rs_hwmon_register_dev_poll(): direct publishers look up slots without
 * nv_rs_hwmon_lock and may still contend on sample_lock across an
 * unregister/re-register cycle, so re-initializing the lock on slot reuse
 * would race with an in-flight acquirer.
 */
static struct nv_rs_hwmon_slot nv_rs_hwmon_slots[NV_RS_HWMON_MAX_GPUS] = {
    [0 ... NV_RS_HWMON_MAX_GPUS - 1] = {
        .sample_lock = __SPIN_LOCK_UNLOCKED(nv_rs_hwmon_slots.sample_lock),
    },
};

/*
 * Monotonic registration instance sequence (written only under
 * nv_rs_hwmon_lock, read locklessly by direct lookup callers). Every
 * registration receives a strictly greater positive ID, and a slot never
 * changes index during a registration's lifetime.
 */
static atomic64_t nv_rs_hwmon_reg_seq = ATOMIC64_INIT(0);

/*
 * Shared ownership-release helper for both registration-failure rollback and
 * final unregister teardown. Caller holds nv_rs_hwmon_lock.
 */
static void nv_rs_hwmon_release_slot(struct nv_rs_hwmon_slot *slot,
                                     bool mark_removing)
{
    unsigned long flags;

    spin_lock_irqsave(&slot->sample_lock, flags);
    if (mark_removing)
        WRITE_ONCE(slot->removing, true);
    WRITE_ONCE(slot->gpu_id, 0);
    WRITE_ONCE(slot->reg_seq, 0);
    WRITE_ONCE(slot->in_use, false);
    spin_unlock_irqrestore(&slot->sample_lock, flags);
}

/*
 * Single ownership predicate shared by the unlocked candidate scan and the
 * under-lock validation in nv_rs_hwmon_lock_slot(): pairs with the smp_wmb()
 * before publishing slot->reg_seq in nv_rs_hwmon_register_dev_poll(). Rejecting
 * reg_seq > max_reg_seq guarantees that any registration created after the
 * caller entered nv_rs_hwmon_lock_slot() (whether in the same slot or a
 * different slot) is never matched by a stale in-flight operation.
 */
static bool nv_rs_hwmon_slot_serves(const struct nv_rs_hwmon_slot *slot,
                                    u32 gpu_id, u64 max_reg_seq)
{
    u64 reg_seq = READ_ONCE(slot->reg_seq);

    if (reg_seq == 0 || reg_seq > max_reg_seq)
        return false;
    smp_rmb();
    return READ_ONCE(slot->in_use) &&
           !READ_ONCE(slot->removing) &&
           READ_ONCE(slot->gpu_id) == gpu_id;
}

/*
 * Locate the active slot serving gpu_id as of call entry and return it with
 * slot->sample_lock held (IRQ state saved in *flags), or NULL if none matches.
 *
 * Because a registered slot never moves indices while active and any new
 * registration receives a strictly greater reg_seq than max_reg_seq, a single
 * scan plus under-lock recheck prevents both same-slot and cross-slot ABA
 * overwrites regardless of where the caller is preempted.
 */
static u64 nv_rs_hwmon_capture_reg_seq(void)
{
    return (u64)atomic64_read(&nv_rs_hwmon_reg_seq);
}

static struct nv_rs_hwmon_slot *nv_rs_hwmon_lock_slot_at(u32 gpu_id,
                                                         u64 max_reg_seq,
                                                         unsigned long *flags)
{
    int i;

    if (max_reg_seq == 0)
        return NULL;
    smp_rmb();
    for (i = 0; i < NV_RS_HWMON_MAX_GPUS; i++) {
        struct nv_rs_hwmon_slot *slot = &nv_rs_hwmon_slots[i];

        if (!nv_rs_hwmon_slot_serves(slot, gpu_id, max_reg_seq))
            continue;
        spin_lock_irqsave(&slot->sample_lock, *flags);
        if (nv_rs_hwmon_slot_serves(slot, gpu_id, max_reg_seq))
            return slot;
        spin_unlock_irqrestore(&slot->sample_lock, *flags);
        return NULL;
    }
    return NULL;
}

static struct nv_rs_hwmon_slot *nv_rs_hwmon_lock_slot(u32 gpu_id,
                                                      unsigned long *flags)
{
    return nv_rs_hwmon_lock_slot_at(gpu_id, nv_rs_hwmon_capture_reg_seq(), flags);
}

static u32 nv_rs_hwmon_gpu_id(struct pci_dev *pdev)
{
    return (((u32)pci_domain_nr(pdev->bus) & 0xffffu) << 16) |
           ((u32)pdev->bus->number << 8) |
           (u32)PCI_SLOT(pdev->devfn);
}

/* Board-specific live-TSENSE temp1_label. The owner's thermal controller
 * identity-checks the Tesla P100 PCIe 16 GB (PH400, 0x10de:0x15f8) against
 * "PH400 live TSENSE", so that exact label is published only for that board;
 * every other board gets the honest generic label. The label is a static
 * literal: no allocation, no lifetime. No kernel-version guard is needed:
 * struct hwmon_ops.read_string and HWMON_T_LABEL predate the supported
 * kernel floor (present in v5.4, support starts at 5.15). */
#if IS_ENABLED(CONFIG_HWMON)
static const char *nv_rs_hwmon_label_for(u16 vendor, u16 device)
{
    if (vendor == PCI_VENDOR_ID_NVIDIA && device == 0x15f8)
        return "PH400 live TSENSE";
    return "nvdriver live TSENSE";
}

static const char *nv_rs_hwmon_label(struct device *dev)
{
    if (dev_is_pci(dev))
        return nv_rs_hwmon_label_for(to_pci_dev(dev)->vendor,
                                     to_pci_dev(dev)->device);
    return "nvdriver live TSENSE";
}
#endif /* CONFIG_HWMON */

static void nv_rs_hwmon_apply_sample(struct nv_rs_hwmon_slot *slot,
                                     const struct nv_rs_hwmon_sample *s)
{
    u32 m = s->valid_mask;

    if (!m)
        return;
    if (m & NV_RS_HWMON_VALID_TEMP)
        atomic_set(&slot->temp_mc, s->temp_mc);
    if (m & NV_RS_HWMON_VALID_TEMP_HOTSPOT)
        atomic_set(&slot->temp_hotspot_mc, s->temp_hotspot_mc);
    if (m & NV_RS_HWMON_VALID_TEMP_MEM)
        atomic_set(&slot->temp_mem_mc, s->temp_mem_mc);
    if (m & NV_RS_HWMON_VALID_TEMP_MAX)
        atomic_set(&slot->temp_max_mc, s->temp_max_mc);
    if (m & NV_RS_HWMON_VALID_TEMP_CRIT)
        atomic_set(&slot->temp_crit_mc, s->temp_crit_mc);
    if (m & NV_RS_HWMON_VALID_POWER)
        atomic64_set(&slot->power_uw, (s64)s->power_uw);
    if (m & NV_RS_HWMON_VALID_POWER_CAP)
        atomic64_set(&slot->power_cap_uw, (s64)s->power_cap_uw);
    if (m & NV_RS_HWMON_VALID_VOLT)
        atomic_set(&slot->volt_mv, (int)s->volt_mv);
    if (m & NV_RS_HWMON_VALID_GPC_CLK)
        atomic_set(&slot->gpc_mhz, (int)s->gpc_mhz);
    if (m & NV_RS_HWMON_VALID_MEM_CLK)
        atomic_set(&slot->mem_mhz, (int)s->mem_mhz);
    if (m & NV_RS_HWMON_VALID_GPU_UTIL)
        atomic_set(&slot->gpu_util_pct, (int)s->gpu_util_pct);
    if (m & NV_RS_HWMON_VALID_MEM_UTIL)
        atomic_set(&slot->mem_util_pct, (int)s->mem_util_pct);
    if (m & NV_RS_HWMON_VALID_PSTATE)
        atomic_set(&slot->pstate, (int)s->pstate);
    /* published here, a limit is static; the live poll marks the ones it
     * measured afterwards (nv_rs_hwmon_refresh) */
    slot->limits_live_bits &= ~(m & NV_RS_HWMON_LIMIT_BITS);
    atomic_or((int)(m & ~NV_RS_HWMON_VALID_PIN_TELEMETRY), &slot->valid_mask);
}

static bool nv_rs_hwmon_pin_age_fresh(unsigned long stamp);

static void nv_rs_hwmon_apply_pin_sample(struct nv_rs_hwmon_slot *slot,
                                         const struct nv_rs_hwmon_sample *s,
                                         unsigned long pin_stamp,
                                         bool replace_all)
{
    u8 incoming = s->pin_valid_mask & 0x3fu;
    unsigned int p;

    if (!incoming)
        return;
    if (replace_all) {
        slot->pin_valid_mask = incoming;
        for (p = 0; p < NV_RS_HWMON_PIN_COUNT; p++) {
            if (incoming & (1u << p)) {
                slot->curr_pin_ma[p] = s->curr_pin_ma[p];
                slot->in_pin_mv[p] = s->in_pin_mv[p];
                slot->pin_stamps[p] = pin_stamp;
            } else {
                slot->curr_pin_ma[p] = 0;
                slot->in_pin_mv[p] = 0;
            }
        }
    } else {
        for (p = 0; p < NV_RS_HWMON_PIN_COUNT; p++) {
            if (incoming & (1u << p)) {
                slot->curr_pin_ma[p] = s->curr_pin_ma[p];
                slot->in_pin_mv[p] = s->in_pin_mv[p];
                slot->pin_stamps[p] = pin_stamp;
                slot->pin_valid_mask |= (u8)(1u << p);
            } else if ((slot->pin_valid_mask & (1u << p)) &&
                       !nv_rs_hwmon_pin_age_fresh(slot->pin_stamps[p])) {
                slot->pin_valid_mask &= (u8)~(1u << p);
            }
        }
    }
    slot->pin_source = s->pin_source;
    slot->pin_guard_flags = s->pin_guard_flags;
    atomic_or(NV_RS_HWMON_VALID_PIN_TELEMETRY, &slot->valid_mask);
}

static void nv_rs_hwmon_warn_pin_guard(u32 gpu_id, const struct nv_rs_hwmon_sample *s)
{
    u32 max_ma = 0;
    u32 min_ma = UINT_MAX;
    unsigned int p;
    u8 mask;

    if (!(s->valid_mask & NV_RS_HWMON_VALID_PIN_TELEMETRY) ||
        s->pin_source != NV_RS_HWMON_PIN_SRC_12VHPWR ||
        s->pin_guard_flags == 0)
        return;
    mask = s->pin_valid_mask & 0x3fu;
    if (!mask)
        return;
    for (p = 0; p < NV_RS_HWMON_PIN_COUNT; p++) {
        if (mask & (1u << p)) {
            if (s->curr_pin_ma[p] > max_ma)
                max_ma = s->curr_pin_ma[p];
            if (s->curr_pin_ma[p] < min_ma)
                min_ma = s->curr_pin_ma[p];
        }
    }
    pr_warn_ratelimited(
        "nvidia_rs: gpu 0x%08x 12VHPWR pin guard alert (flags=0x%x max=%u mA min=%u mA crit=%d mA)\n",
        gpu_id, (unsigned int)s->pin_guard_flags, max_ma,
        min_ma == UINT_MAX ? 0u : min_ma, NV_RS_HWMON_12VHPWR_CRIT_MA);
}

static unsigned long nv_rs_hwmon_live_ttl_jiffies(unsigned int poll_ms)
{
    unsigned long active_ms;

    if (poll_ms == 0)
        return msecs_to_jiffies(NV_RS_HWMON_MIRROR_MAX_AGE_MS);
    if (poll_ms > NV_RS_HWMON_POLL_MAX_MS)
        poll_ms = NV_RS_HWMON_POLL_MAX_MS;
    active_ms = 2u * poll_ms + 1000u;
    if (active_ms > NV_RS_HWMON_ACTIVE_MAX_AGE_MS)
        active_ms = NV_RS_HWMON_ACTIVE_MAX_AGE_MS;
    return msecs_to_jiffies(active_ms);
}

/* A live reading is only served while the last publication that
 * carried its channel is younger than the bounded served-age window,
 * and, for a source that dates its values (src_deadline_ns not 0),
 * before the source's own deadline, read on the source's clock
 * (CLOCK_MONOTONIC). The stamp of such a value is its measurement, not
 * the copy, so a copy renewed from an old measurement does not extend
 * its life, and the deadline is absolute, so neither does a delay
 * between the provider's poll and the copy. The unsigned jiffies
 * difference is wrap-safe over the full counter width; on every
 * supported target (x86_64, arm64) that is 64 bits of jiffies, so an
 * ancient stamp can never compare young. */
/* The session of the slot's source: the GPU's RUSD link for the built-in
 * GSP-RM provider (a relink or a GSP-RM teardown starts another, or none),
 * 0 for a provider of its own. A dated value (src_deadline_ns not 0) read
 * in another session than the current one came from a firmware that no
 * longer writes the buffer and is not served. Needs no lock. */
static u32 nv_rs_hwmon_session(const struct nv_rs_hwmon_slot *slot)
{
    return slot->poll_fn ? 0 : nv_rs_ga10x_hwmon_session(slot->gpu_id);
}

static bool nv_rs_hwmon_age_fresh(unsigned long stamp, u64 src_deadline_ns)
{
    unsigned long ttl = nv_rs_hwmon_live_ttl_jiffies(READ_ONCE(hwmon_poll_ms));

    if ((unsigned long)(jiffies - stamp) >= ttl)
        return false;
    return !src_deadline_ns || ktime_get_ns() < src_deadline_ns;
}

/* The longest measurement age a stamp is dated back by: older values are
 * past every served-age bound anyway. */
#define NV_RS_HWMON_SOURCE_AGE_MAX_MS 60000u

/* The stamp and source deadline of a polled sample's values: their
 * measurement when the provider dates them (NV_RS_HWMON_VALID_SOURCE_AGE),
 * else now. The measurement is converted to a jiffies stamp at the copy,
 * rounding its age up, so the adapter's own age bound never understates
 * it; the source's deadline is kept as it is, on its own clock. */
static void nv_rs_hwmon_sample_date(const struct nv_rs_hwmon_sample *s,
                                    unsigned long *stamp, u64 *src_deadline_ns)
{
    u64 now_ns;
    u64 now_ms;
    u64 age_ms;
    u32 since_ms;
    s32 left_ms;

    *stamp = jiffies;
    *src_deadline_ns = 0;
    if (!(s->valid_mask & NV_RS_HWMON_VALID_SOURCE_AGE))
        return;
    now_ns = ktime_get_ns();
    now_ms = div_u64(now_ns, NSEC_PER_MSEC);
    /* The sample's times are the low 32 bits of CLOCK_MONOTONIC milliseconds:
     * their distance to now is exact modulo 2^32. A measurement after now has
     * age 0. Truncated to the millisecond, the measurement is never later
     * than it was, so the age is never understated. */
    since_ms = (u32)now_ms - s->source_time_ms;
    if ((s32)since_ms < 0)
        since_ms = 0;
    if (since_ms > now_ms)
        since_ms = (u32)now_ms;
    age_ms = div_u64(now_ns - (now_ms - since_ms) * NSEC_PER_MSEC +
                         NSEC_PER_MSEC - 1,
                     NSEC_PER_MSEC);
    if (age_ms > NV_RS_HWMON_SOURCE_AGE_MAX_MS)
        age_ms = NV_RS_HWMON_SOURCE_AGE_MAX_MS;
    *stamp -= msecs_to_jiffies((unsigned int)age_ms);
    /* The deadline on the full clock; one that has passed is 1 (0 means "no
     * source deadline"). */
    left_ms = (s32)(s->source_deadline_ms - (u32)now_ms);
    *src_deadline_ns = left_ms > 0 ? (now_ms + (u64)left_ms) * NSEC_PER_MSEC : 1;
}

/* Stops serving the limits a live-limits provider measured: without its
 * current measurement they are not known. Static limits stay. Caller
 * holds sample_lock. */
static void nv_rs_hwmon_drop_live_limits(struct nv_rs_hwmon_slot *slot)
{
    atomic_andnot(slot->limits_live_bits, &slot->valid_mask);
    slot->limits_live_bits = 0;
    slot->limits_live = false;
}

static unsigned long nv_rs_hwmon_poll_ttl(void)
{
    unsigned int poll_ms = READ_ONCE(hwmon_poll_ms);

    if (poll_ms > NV_RS_HWMON_POLL_MAX_MS)
        poll_ms = NV_RS_HWMON_POLL_MAX_MS;
    return msecs_to_jiffies(poll_ms);
}

/* The observer's period: the poll interval, at most
 * NV_RS_HWMON_OBSERVE_MAX_MS. */
static unsigned long nv_rs_hwmon_observe_ttl(void)
{
    return min_t(unsigned long, nv_rs_hwmon_poll_ttl(),
                 msecs_to_jiffies(NV_RS_HWMON_OBSERVE_MAX_MS));
}

/* Pin/rail telemetry enforces an independent 2-second TTL measured from the
 * sample's acquisition time (carried via pin_acq_age_ms), independent of
 * hwmon_poll_ms. */
static bool nv_rs_hwmon_pin_age_fresh(unsigned long stamp)
{
    return (unsigned long)(jiffies - stamp) < msecs_to_jiffies(NV_RS_HWMON_PIN_MAX_AGE_MS);
}

static bool nv_rs_hwmon_pin_stamp_for_sample(const struct nv_rs_hwmon_sample *sample,
                                             unsigned long now,
                                             unsigned long *out_stamp)
{
    if (sample->pin_acq_age_ms >= NV_RS_HWMON_PIN_MAX_AGE_MS)
        return false;
    *out_stamp = now - msecs_to_jiffies(sample->pin_acq_age_ms);
    return true;
}

/* Keep opt-in curr1..6 / in1..6 channel semantics immutable per GPU registration:
 * once bound to either dedicated 12VHPWR connector pins or PMGR rails, reject
 * samples from the other source so labels and readings can never disagree. */
static bool nv_rs_hwmon_pin_source_compatible(const struct nv_rs_hwmon_slot *slot,
                                              u8 pin_source)
{
    if (pin_source == NV_RS_HWMON_PIN_SRC_NONE)
        return false;
    return slot->pin_source == NV_RS_HWMON_PIN_SRC_NONE ||
           slot->pin_source == pin_source;
}

/* Polls the provider unless the last attempt is younger than ttl (sysfs
 * readers: the poll interval; the observer: its own period). */
static void nv_rs_hwmon_refresh(struct nv_rs_hwmon_slot *slot, unsigned long ttl)
{
    unsigned int poll_ms = READ_ONCE(hwmon_poll_ms);
    unsigned long flags;
    struct nv_rs_hwmon_sample sample;
    unsigned long stamp;
    u64 src_deadline_ns;
    u64 seq_before[NV_RS_HWMON_LIVE_COUNT];
    u32 session;
    nv_rs_hwmon_poll_fn poll_fn;
    void *poll_cookie;
    u32 gpu_id;
    bool warn_pin = false;
    int rc;
    int i;

    if (!slot || poll_ms == 0 || READ_ONCE(slot->removing))
        return;

    /* Rate-limit repeated attempts with the poll interval, but never
     * gate the very first attempt: a freshly registered slot must
     * acquire immediately (the zero-initialized attempt timestamp is
     * a sentinel, not a real attempt). Failures and unsupported
     * providers stay rate-limited once an attempt has happened. */
    if (READ_ONCE(slot->attempted) &&
        time_before(jiffies, READ_ONCE(slot->last_poll_jiffies) + ttl))
        return;

    mutex_lock(&slot->poll_lock);
    if (READ_ONCE(slot->removing) ||
        (READ_ONCE(slot->attempted) &&
         time_before(jiffies, READ_ONCE(slot->last_poll_jiffies) + ttl))) {
        mutex_unlock(&slot->poll_lock);
        return;
    }

    gpu_id = READ_ONCE(slot->gpu_id);
    poll_fn = slot->poll_fn;
    poll_cookie = slot->poll_cookie;
    memset(&sample, 0, sizeof(sample));
    if (!poll_fn) {
        /* Lock order: poll_lock -> rmapi_node_lock -> sample_lock. */
        nv_rs_rmapi_node_lock();
        if (READ_ONCE(slot->removing)) {
            nv_rs_rmapi_node_unlock();
            mutex_unlock(&slot->poll_lock);
            return;
        }
    }
    spin_lock_irqsave(&slot->sample_lock, flags);
    for (i = 0; i < NV_RS_HWMON_LIVE_COUNT; i++)
        seq_before[i] = slot->pub_seq[i];
    spin_unlock_irqrestore(&slot->sample_lock, flags);
    rc = poll_fn ? poll_fn(poll_cookie, &sample)
                 : nv_rs_ga10x_hwmon_poll(gpu_id, &sample);
    /* the built-in provider's session cannot change while the RM API lock is
     * held, so it is the one the sample was read in */
    session = poll_fn ? 0 : nv_rs_ga10x_hwmon_session(gpu_id);
    if (READ_ONCE(slot->removing)) {
        if (rc != 0 && rc != -ENODEV) {
            spin_lock_irqsave(&slot->sample_lock, flags);
            for (i = 0; i < NV_RS_HWMON_LIVE_COUNT; i++)
                atomic_andnot(nv_rs_hwmon_live_bits[i], &slot->valid_mask);
            slot->pin_valid_mask = 0;
            spin_unlock_irqrestore(&slot->sample_lock, flags);
        }
        if (!poll_fn)
            nv_rs_rmapi_node_unlock();
        mutex_unlock(&slot->poll_lock);
        return;
    }
    if (rc == -ENODEV) {
        /* No active acquisition attempt was possible: no provider/owner
         * exists (e.g. mirror-only GPU, stopped clock, or runtime not
         * started yet). This is not an acquired-channel error: recent
         * mirror publications are retained and expire by their own
         * per-channel age bound. Limits a live-limits provider measured
         * are not retained: with the provider gone there is no current
         * measurement of them. Static limits stay. The provider is
         * retried on the next window and is never latched, so a runtime
         * that appears later acquires normally. */
        spin_lock_irqsave(&slot->sample_lock, flags);
        nv_rs_hwmon_drop_live_limits(slot);
        spin_unlock_irqrestore(&slot->sample_lock, flags);
        if (!poll_fn)
            nv_rs_rmapi_node_unlock();
        WRITE_ONCE(slot->last_poll_jiffies, jiffies);
        WRITE_ONCE(slot->attempted, true);
        mutex_unlock(&slot->poll_lock);
        return;
    }

    /* The attempted acquisition is authoritative per channel, with
     * publication ordering by per-channel publication sequence: any
     * publication that touched a channel while the poll was in flight
     * (including in the same jiffy as the poll start) wins for that
     * channel. A failed result invalidates every live channel it
     * covers. A successful result applies the channels it carries and
     * conservatively invalidates the channels it did not acquire:
     * with the current provider API an absent channel cannot be told
     * apart from a failed acquisition, so error semantics are
     * preserved until the provider supplies per-channel
     * acquisition/error status. Provider sample contents are never
     * consulted on failure. Static limit attributes are preserved
     * across failures and are applied from successful poll results
     * as before. */
    nv_rs_hwmon_sample_date(&sample, &stamp, &src_deadline_ns);
    spin_lock_irqsave(&slot->sample_lock, flags);
    for (i = 0; i < NV_RS_HWMON_LIVE_COUNT; i++) {
        u32 bit = nv_rs_hwmon_live_bits[i];
        bool pin = i == NV_RS_HWMON_LIVE_PIN_TELEMETRY;
        /* pin and rail values are dated by their own acquisition age */
        unsigned long ch_stamp = stamp;
        u64 ch_deadline_ns = pin ? 0 : src_deadline_ns;
        bool ok = rc == 0 && (sample.valid_mask & bit);

        if (slot->pub_seq[i] != seq_before[i])
            continue;
        if (ok && pin &&
            (!(sample.pin_valid_mask & 0x3fu) ||
             !nv_rs_hwmon_pin_stamp_for_sample(&sample, jiffies, &ch_stamp) ||
             !nv_rs_hwmon_pin_source_compatible(slot, sample.pin_source)))
            ok = false;
        if (ok) {
            if (pin) {
                nv_rs_hwmon_apply_pin_sample(slot, &sample, ch_stamp, true);
                warn_pin = true;
            } else {
                struct nv_rs_hwmon_sample s = sample;

                s.valid_mask = bit;
                nv_rs_hwmon_apply_sample(slot, &s);
            }
            slot->live_stamps[i] = ch_stamp;
            slot->live_src_deadline_ns[i] = ch_deadline_ns;
            slot->live_session[i] = session;
        } else {
            atomic_andnot(bit, &slot->valid_mask);
            if (pin)
                slot->pin_valid_mask = 0;
        }
    }
    if (rc == 0) {
        struct nv_rs_hwmon_sample s = sample;

        /* A provider that measures the limits at every poll (the RUSD
         * one) leaves out a limit it has no current value for: stop
         * serving the value it measured before instead of keeping it.
         * Static limits are kept, but not limits a live provider
         * measured before. */
        if (sample.valid_mask & NV_RS_HWMON_VALID_LIMITS_LIVE) {
            /* A measurement already past its age bound or the source's
             * deadline at the copy is no current value: it replaces
             * nothing, not even a static limit. */
            if (!nv_rs_hwmon_age_fresh(stamp, src_deadline_ns))
                s.valid_mask &= ~NV_RS_HWMON_LIMIT_BITS;
            atomic_andnot(slot->limits_live_bits & ~s.valid_mask, &slot->valid_mask);
            slot->limits_live_bits &= s.valid_mask;
            slot->limits_live = true;
        } else {
            nv_rs_hwmon_drop_live_limits(slot);
        }
        s.valid_mask &= NV_RS_HWMON_LIMIT_BITS;
        nv_rs_hwmon_apply_sample(slot, &s);
        /* live limits are dated like the live channels of the sample */
        if (slot->limits_live) {
            slot->limits_live_bits |= s.valid_mask;
            slot->limits_stamp = stamp;
            slot->limits_src_deadline_ns = src_deadline_ns;
            slot->limits_session = session;
        }
    } else {
        /* A failed poll gives no current measurement of live limits. */
        nv_rs_hwmon_drop_live_limits(slot);
    }
    spin_unlock_irqrestore(&slot->sample_lock, flags);
    if (warn_pin)
        nv_rs_hwmon_warn_pin_guard(gpu_id, &sample);
    if (!poll_fn)
        nv_rs_rmapi_node_unlock();

    /* Rate-limit the next attempt regardless of the outcome. */
    WRITE_ONCE(slot->last_poll_jiffies, jiffies);
    WRITE_ONCE(slot->attempted, true);
    if (rc == 0)
        WRITE_ONCE(slot->has_poll, true);
    /* A live-limits provider dates a change of its values only against
     * the poll before (gsp_route::rusd_hwmon_sample): keep polling it at
     * the observer's period, so neither readers slower than its age bound
     * nor a hwmon_poll_ms above it starve a healthy producer. The
     * observer re-arms itself while the provider is live and stops when a
     * poll finds it unavailable (failure, -ENODEV, e.g. during a GSP-RM
     * restart), not when a read finds its limits expired. It is restarted by reads only: the next sysfs refresh
     * that finds the provider again (at most hwmon_poll_ms after the
     * last attempt) arms it, and that poll is the new baseline, served
     * from the next change on. A relink alone does not restart it. */
    if (slot->limits_live && !slot->observing && !READ_ONCE(slot->removing)) {
        slot->observing = true;
        schedule_delayed_work(&slot->observe_work, nv_rs_hwmon_observe_ttl());
    }
    mutex_unlock(&slot->poll_lock);
}

static void nv_rs_hwmon_maybe_refresh(struct nv_rs_hwmon_slot *slot)
{
    nv_rs_hwmon_refresh(slot, nv_rs_hwmon_poll_ttl());
}

static void nv_rs_hwmon_observe_fn(struct work_struct *work)
{
    struct nv_rs_hwmon_slot *slot =
        container_of(to_delayed_work(work), struct nv_rs_hwmon_slot, observe_work);

    nv_rs_hwmon_refresh(slot, nv_rs_hwmon_observe_ttl());
    mutex_lock(&slot->poll_lock);
    if (READ_ONCE(slot->removing) || READ_ONCE(hwmon_poll_ms) == 0 || !slot->limits_live)
        slot->observing = false;
    else
        schedule_delayed_work(&slot->observe_work, nv_rs_hwmon_observe_ttl());
    mutex_unlock(&slot->poll_lock);
}

static umode_t nv_rs_hwmon_is_visible(const void *drvdata,
                                      enum hwmon_sensor_types type,
                                      u32 attr,
                                      int channel)
{
    (void)drvdata;
    switch (type) {
    case hwmon_temp:
        if (channel == 0) {
            if (attr == hwmon_temp_input || attr == hwmon_temp_max ||
                attr == hwmon_temp_crit || attr == hwmon_temp_label)
                return 0444;
            return 0;
        }
        if (channel == 1 || channel == 2) {
            if (attr == hwmon_temp_input || attr == hwmon_temp_label)
                return 0444;
            return 0;
        }
        return 0;
    case hwmon_power:
        if (channel == 0 &&
            (attr == hwmon_power_average || attr == hwmon_power_cap))
            return 0444;
        return 0;
    case hwmon_in:
        if (channel == 0 && attr == hwmon_in_input)
            return 0444;
        if (nv_rs_hwmon_12vhpwr_pins() != 0 &&
            channel >= 1 && channel <= (int)NV_RS_HWMON_PIN_COUNT &&
            (attr == hwmon_in_input || attr == hwmon_in_label))
            return 0444;
        return 0;
    case hwmon_curr:
        if (nv_rs_hwmon_12vhpwr_pins() != 0 &&
            channel >= 0 && channel < (int)NV_RS_HWMON_PIN_COUNT &&
            (attr == hwmon_curr_input || attr == hwmon_curr_label || attr == hwmon_curr_crit))
            return 0444;
        return 0;
    case hwmon_pwm:
        if (channel == 0 && attr == hwmon_pwm_input)
            return 0444;
        return 0;
    case hwmon_fan:
        if (channel == 0 && attr == hwmon_fan_input)
            return 0444;
        return 0;
    default:
        return 0;
    }
}

static int nv_rs_hwmon_read_pin(struct nv_rs_hwmon_slot *slot,
                                unsigned int pin_idx,
                                bool is_volt,
                                bool is_crit,
                                long *val)
{
    unsigned long stamp;
    unsigned long flags;
    u32 mask;
    u8 pin_mask;
    u8 pin_src;
    long value = 0;

    if (pin_idx >= NV_RS_HWMON_PIN_COUNT)
        return -EINVAL;
    nv_rs_hwmon_maybe_refresh(slot);
    if (READ_ONCE(slot->removing))
        return -ENODATA;
    spin_lock_irqsave(&slot->sample_lock, flags);
    if (READ_ONCE(slot->removing)) {
        spin_unlock_irqrestore(&slot->sample_lock, flags);
        return -ENODATA;
    }
    mask = (u32)atomic_read(&slot->valid_mask);
    stamp = slot->pin_stamps[pin_idx];
    pin_mask = slot->pin_valid_mask;
    pin_src = slot->pin_source;
    value = is_volt ? (long)slot->in_pin_mv[pin_idx] : (long)slot->curr_pin_ma[pin_idx];
    if (!(mask & NV_RS_HWMON_VALID_PIN_TELEMETRY) ||
        !(pin_mask & (1u << pin_idx)) ||
        !nv_rs_hwmon_pin_age_fresh(stamp)) {
        if (pin_mask & (1u << pin_idx)) {
            slot->pin_valid_mask &= (u8)~(1u << pin_idx);
            if (slot->pin_valid_mask == 0)
                atomic_andnot(NV_RS_HWMON_VALID_PIN_TELEMETRY, &slot->valid_mask);
        }
        spin_unlock_irqrestore(&slot->sample_lock, flags);
        return -ENODATA;
    }
    spin_unlock_irqrestore(&slot->sample_lock, flags);

    if (is_crit) {
        if (pin_src != NV_RS_HWMON_PIN_SRC_12VHPWR)
            return -ENODATA;
        *val = NV_RS_HWMON_12VHPWR_CRIT_MA;
        return 0;
    }
    *val = value;
    return 0;
}

/* Coherent live-channel read: validity bit, acquisition stamp and
 * value are taken in one critical section so a publication can never
 * pair an old value with a new stamp. The age is then evaluated
 * against the channel's own stamp. */
static int nv_rs_hwmon_read_live(struct nv_rs_hwmon_slot *slot, int idx,
                                 long *val)
{
    u32 bit = nv_rs_hwmon_live_bits[idx];
    unsigned long stamp;
    u64 src_deadline_ns;
    unsigned long flags;
    u32 mask, session;
    long value = 0;

    nv_rs_hwmon_maybe_refresh(slot);
    if (READ_ONCE(slot->removing))
        return -ENODATA;
    spin_lock_irqsave(&slot->sample_lock, flags);
    /* Read under sample_lock: a publication tagged with a newer session
     * cannot land between this lookup and the compare below. */
    session = nv_rs_hwmon_session(slot);
    if (READ_ONCE(slot->removing)) {
        spin_unlock_irqrestore(&slot->sample_lock, flags);
        return -ENODATA;
    }
    mask = (u32)atomic_read(&slot->valid_mask);
    stamp = slot->live_stamps[idx];
    src_deadline_ns = slot->live_src_deadline_ns[idx];
    switch (idx) {
    case NV_RS_HWMON_LIVE_TEMP:
        value = atomic_read(&slot->temp_mc);
        break;
    case NV_RS_HWMON_LIVE_TEMP_HOTSPOT:
        value = atomic_read(&slot->temp_hotspot_mc);
        break;
    case NV_RS_HWMON_LIVE_TEMP_MEM:
        value = atomic_read(&slot->temp_mem_mc);
        break;
    case NV_RS_HWMON_LIVE_POWER:
        value = (long)atomic64_read(&slot->power_uw);
        break;
    case NV_RS_HWMON_LIVE_VOLT:
        value = atomic_read(&slot->volt_mv);
        break;
    case NV_RS_HWMON_LIVE_GPC_CLK:
        value = atomic_read(&slot->gpc_mhz);
        break;
    case NV_RS_HWMON_LIVE_MEM_CLK:
        value = atomic_read(&slot->mem_mhz);
        break;
    case NV_RS_HWMON_LIVE_GPU_UTIL:
        value = atomic_read(&slot->gpu_util_pct);
        break;
    case NV_RS_HWMON_LIVE_MEM_UTIL:
        value = atomic_read(&slot->mem_util_pct);
        break;
    case NV_RS_HWMON_LIVE_PSTATE:
        value = atomic_read(&slot->pstate);
        break;
    }
    if (!(mask & bit) || !nv_rs_hwmon_age_fresh(stamp, src_deadline_ns) ||
        (src_deadline_ns && slot->live_session[idx] != session)) {
        /* A stale channel stays invalid: clear its valid bit so a
         * jiffies wraparound cannot revive an ancient reading. The
         * clear happens inside the same critical section that
         * observed the stale age, so a concurrently published sample
         * (poll or mirror) is never discarded. */
        if (mask & bit)
            atomic_andnot(bit, &slot->valid_mask);
        spin_unlock_irqrestore(&slot->sample_lock, flags);
        return -ENODATA;
    }
    spin_unlock_irqrestore(&slot->sample_lock, flags);

    if (bit == NV_RS_HWMON_VALID_POWER && value <= 0)
        return -ENODATA;
    *val = value;
    return 0;
}

/* Limit read: validity bit, value and, for the limits a live-limits
 * provider measured (limits_live_bits), the age of their measurement, in
 * one critical section. A live limit older than the live age bound is not
 * served and stops being valid; static limits have no age, also on a
 * live-limits provider's slot. Expiry is not a provider failure: the
 * provider stays live-limits (limits_live), so its observer keeps polling
 * and its next sample serves the limits again. */
static int nv_rs_hwmon_read_limit(struct nv_rs_hwmon_slot *slot, u32 bit,
                                  long *val)
{
    unsigned long flags;
    long value;
    u32 session;

    nv_rs_hwmon_maybe_refresh(slot);
    if (READ_ONCE(slot->removing))
        return -ENODATA;
    spin_lock_irqsave(&slot->sample_lock, flags);
    session = nv_rs_hwmon_session(slot); /* under sample_lock, as above */
    if (slot->limits_live_bits &&
        (!nv_rs_hwmon_age_fresh(slot->limits_stamp, slot->limits_src_deadline_ns) ||
         (slot->limits_src_deadline_ns && slot->limits_session != session))) {
        atomic_andnot(slot->limits_live_bits, &slot->valid_mask);
        slot->limits_live_bits = 0;
    }
    if (!((u32)atomic_read(&slot->valid_mask) & bit)) {
        spin_unlock_irqrestore(&slot->sample_lock, flags);
        return -ENODATA;
    }
    if (bit == NV_RS_HWMON_VALID_TEMP_MAX)
        value = atomic_read(&slot->temp_max_mc);
    else if (bit == NV_RS_HWMON_VALID_TEMP_CRIT)
        value = atomic_read(&slot->temp_crit_mc);
    else
        value = (long)atomic64_read(&slot->power_cap_uw);
    spin_unlock_irqrestore(&slot->sample_lock, flags);
    if (bit == NV_RS_HWMON_VALID_POWER_CAP && value <= 0)
        return -ENODATA;
    *val = value;
    return 0;
}

static int nv_rs_hwmon_read_fan(struct nv_rs_hwmon_slot *slot,
                                u32 bit,
                                long *val)
{
    unsigned long flags;
    unsigned long stamp;
    u32 mask;
    long value;

    if (READ_ONCE(slot->removing))
        return -ENODATA;
    spin_lock_irqsave(&slot->sample_lock, flags);
    if (READ_ONCE(slot->removing)) {
        spin_unlock_irqrestore(&slot->sample_lock, flags);
        return -ENODATA;
    }
    mask = (u32)atomic_read(&slot->fan_valid_mask);
    if (bit == NV_RS_HWMON_FAN_VALID_PWM) {
        stamp = slot->fan_pwm_stamp;
        value = atomic_read(&slot->fan_pwm);
    } else {
        stamp = slot->fan_rpm_stamp;
        value = atomic_read(&slot->fan_rpm);
    }
    /* Fan channels arrive only via the direct publisher nv_rs_hwmon_update_fan()
     * (never via active read-time polling), so always bound freshness by the
     * mirror TTL rather than the hwmon_poll_ms-derived active-poll window. */
    if (!(mask & bit) ||
        (unsigned long)(jiffies - stamp) >= msecs_to_jiffies(NV_RS_HWMON_MIRROR_MAX_AGE_MS)) {
        if (mask & bit)
            atomic_andnot(bit, &slot->fan_valid_mask);
        spin_unlock_irqrestore(&slot->sample_lock, flags);
        return -ENODATA;
    }
    spin_unlock_irqrestore(&slot->sample_lock, flags);
    *val = value;
    return 0;
}

static int nv_rs_hwmon_read(struct device *dev,
                            enum hwmon_sensor_types type,
                            u32 attr,
                            int channel,
                            long *val)
{
    struct nv_rs_hwmon_slot *slot = dev_get_drvdata(dev);

    if (!slot)
        return -EINVAL;

    switch (type) {
    case hwmon_temp:
        if (channel == 1) {
            if (attr == hwmon_temp_input)
                return nv_rs_hwmon_read_live(slot, NV_RS_HWMON_LIVE_TEMP_HOTSPOT, val);
            return -EOPNOTSUPP;
        }
        if (channel == 2) {
            if (attr == hwmon_temp_input)
                return nv_rs_hwmon_read_live(slot, NV_RS_HWMON_LIVE_TEMP_MEM, val);
            return -EOPNOTSUPP;
        }
        if (channel != 0)
            return -EINVAL;
        if (attr == hwmon_temp_input)
            return nv_rs_hwmon_read_live(slot, NV_RS_HWMON_LIVE_TEMP, val);
        if (attr == hwmon_temp_max)
            return nv_rs_hwmon_read_limit(slot, NV_RS_HWMON_VALID_TEMP_MAX, val);
        if (attr == hwmon_temp_crit)
            return nv_rs_hwmon_read_limit(slot, NV_RS_HWMON_VALID_TEMP_CRIT, val);
        return -EOPNOTSUPP;
    case hwmon_power:
        if (channel != 0)
            return -EINVAL;
        if (attr == hwmon_power_average)
            return nv_rs_hwmon_read_live(slot, NV_RS_HWMON_LIVE_POWER, val);
        if (attr == hwmon_power_cap)
            return nv_rs_hwmon_read_limit(slot, NV_RS_HWMON_VALID_POWER_CAP, val);
        return -EOPNOTSUPP;
    case hwmon_in:
        if (channel == 0) {
            if (attr == hwmon_in_input)
                return nv_rs_hwmon_read_live(slot, NV_RS_HWMON_LIVE_VOLT, val);
            return -EOPNOTSUPP;
        }
        if (channel >= 1 && channel <= (int)NV_RS_HWMON_PIN_COUNT) {
            if (attr == hwmon_in_input)
                return nv_rs_hwmon_read_pin(slot, (unsigned int)(channel - 1), true, false, val);
            return -EOPNOTSUPP;
        }
        return -EINVAL;
    case hwmon_curr:
        if (channel >= 0 && channel < (int)NV_RS_HWMON_PIN_COUNT) {
            if (attr == hwmon_curr_input)
                return nv_rs_hwmon_read_pin(slot, (unsigned int)channel, false, false, val);
            if (attr == hwmon_curr_crit)
                return nv_rs_hwmon_read_pin(slot, (unsigned int)channel, false, true, val);
            return -EOPNOTSUPP;
        }
        return -EINVAL;
    case hwmon_pwm:
        if (channel == 0 && attr == hwmon_pwm_input)
            return nv_rs_hwmon_read_fan(slot, NV_RS_HWMON_FAN_VALID_PWM, val);
        return -EOPNOTSUPP;
    case hwmon_fan:
        if (channel == 0 && attr == hwmon_fan_input)
            return nv_rs_hwmon_read_fan(slot, NV_RS_HWMON_FAN_VALID_RPM, val);
        return -EOPNOTSUPP;
    default:
        return -EOPNOTSUPP;
    }
}

static const char *const nv_rs_hwmon_pin_labels_12vhpwr[NV_RS_HWMON_PIN_COUNT] = {
    "12vhpwr_pin1", "12vhpwr_pin2", "12vhpwr_pin3",
    "12vhpwr_pin4", "12vhpwr_pin5", "12vhpwr_pin6",
};
static const char *const nv_rs_hwmon_pin_labels_pmgr[NV_RS_HWMON_PIN_COUNT] = {
    "pwr_rail1", "pwr_rail2", "pwr_rail3",
    "pwr_rail4", "pwr_rail5", "pwr_rail6",
};
static const char *const nv_rs_hwmon_pin_labels_generic[NV_RS_HWMON_PIN_COUNT] = {
    "pwr_ch1", "pwr_ch2", "pwr_ch3",
    "pwr_ch4", "pwr_ch5", "pwr_ch6",
};

static const char *nv_rs_hwmon_pin_label(struct nv_rs_hwmon_slot *slot, unsigned int idx)
{
    unsigned long flags;
    u8 src;

    spin_lock_irqsave(&slot->sample_lock, flags);
    src = slot->pin_source;
    spin_unlock_irqrestore(&slot->sample_lock, flags);
    if (src == NV_RS_HWMON_PIN_SRC_NONE) {
        nv_rs_hwmon_maybe_refresh(slot);
        spin_lock_irqsave(&slot->sample_lock, flags);
        src = slot->pin_source;
        spin_unlock_irqrestore(&slot->sample_lock, flags);
    }
    if (src == NV_RS_HWMON_PIN_SRC_12VHPWR)
        return nv_rs_hwmon_pin_labels_12vhpwr[idx];
    if (src == NV_RS_HWMON_PIN_SRC_PMGR_RAIL)
        return nv_rs_hwmon_pin_labels_pmgr[idx];
    return nv_rs_hwmon_pin_labels_generic[idx];
}

static int nv_rs_hwmon_read_string(struct device *dev,
                                   enum hwmon_sensor_types type,
                                   u32 attr,
                                   int channel,
                                   const char **str)
{
    struct nv_rs_hwmon_slot *slot = dev_get_drvdata(dev);

    if (!slot)
        return -EOPNOTSUPP;
    if (type == hwmon_temp && attr == hwmon_temp_label) {
        if (channel == 0) {
            if (!slot->label)
                return -EOPNOTSUPP;
            *str = slot->label;
            return 0;
        }
        if (channel == 1) {
            *str = "hotspot";
            return 0;
        }
        if (channel == 2) {
            *str = "mem";
            return 0;
        }
        return -EOPNOTSUPP;
    }
    if (type == hwmon_curr && attr == hwmon_curr_label &&
        channel >= 0 && channel < (int)NV_RS_HWMON_PIN_COUNT) {
        *str = nv_rs_hwmon_pin_label(slot, (unsigned int)channel);
        return 0;
    }
    if (type == hwmon_in && attr == hwmon_in_label &&
        channel >= 1 && channel <= (int)NV_RS_HWMON_PIN_COUNT) {
        *str = nv_rs_hwmon_pin_label(slot, (unsigned int)(channel - 1));
        return 0;
    }
    return -EOPNOTSUPP;
}

static const struct hwmon_channel_info *nv_rs_hwmon_info[] = {
    HWMON_CHANNEL_INFO(temp,
                       HWMON_T_INPUT | HWMON_T_MAX | HWMON_T_CRIT | HWMON_T_LABEL,
                       HWMON_T_INPUT | HWMON_T_LABEL,
                       HWMON_T_INPUT | HWMON_T_LABEL),
    HWMON_CHANNEL_INFO(power, HWMON_P_AVERAGE | HWMON_P_CAP),
    HWMON_CHANNEL_INFO(in,
                       HWMON_I_INPUT,
                       HWMON_I_INPUT | HWMON_I_LABEL,
                       HWMON_I_INPUT | HWMON_I_LABEL,
                       HWMON_I_INPUT | HWMON_I_LABEL,
                       HWMON_I_INPUT | HWMON_I_LABEL,
                       HWMON_I_INPUT | HWMON_I_LABEL,
                       HWMON_I_INPUT | HWMON_I_LABEL),
    HWMON_CHANNEL_INFO(curr,
                       HWMON_C_INPUT | HWMON_C_LABEL | HWMON_C_CRIT,
                       HWMON_C_INPUT | HWMON_C_LABEL | HWMON_C_CRIT,
                       HWMON_C_INPUT | HWMON_C_LABEL | HWMON_C_CRIT,
                       HWMON_C_INPUT | HWMON_C_LABEL | HWMON_C_CRIT,
                       HWMON_C_INPUT | HWMON_C_LABEL | HWMON_C_CRIT,
                       HWMON_C_INPUT | HWMON_C_LABEL | HWMON_C_CRIT),
    HWMON_CHANNEL_INFO(pwm, HWMON_PWM_INPUT),
    HWMON_CHANNEL_INFO(fan, HWMON_F_INPUT),
    NULL,
};

static const struct hwmon_ops nv_rs_hwmon_ops = {
    .is_visible = nv_rs_hwmon_is_visible,
    .read = nv_rs_hwmon_read,
    .read_string = nv_rs_hwmon_read_string,
};

static const struct hwmon_chip_info nv_rs_hwmon_chip_info = {
    .ops = &nv_rs_hwmon_ops,
    .info = nv_rs_hwmon_info,
};

static ssize_t gpc_clock_mhz_show(struct device *dev,
                                  struct device_attribute *attr,
                                  char *buf)
{
    struct nv_rs_hwmon_slot *slot = dev_get_drvdata(dev);
    long v;
    int rc;
    (void)attr;

    if (!slot)
        return -EINVAL;
    rc = nv_rs_hwmon_read_live(slot, NV_RS_HWMON_LIVE_GPC_CLK, &v);
    if (rc)
        return rc;
    return sysfs_emit(buf, "%d\n", (int)v);
}
static DEVICE_ATTR_RO(gpc_clock_mhz);

static ssize_t mem_clock_mhz_show(struct device *dev,
                                  struct device_attribute *attr,
                                  char *buf)
{
    struct nv_rs_hwmon_slot *slot = dev_get_drvdata(dev);
    long v;
    int rc;
    (void)attr;

    if (!slot)
        return -EINVAL;
    rc = nv_rs_hwmon_read_live(slot, NV_RS_HWMON_LIVE_MEM_CLK, &v);
    if (rc)
        return rc;
    return sysfs_emit(buf, "%d\n", (int)v);
}
static DEVICE_ATTR_RO(mem_clock_mhz);

static ssize_t gpu_util_pct_show(struct device *dev,
                                 struct device_attribute *attr,
                                 char *buf)
{
    struct nv_rs_hwmon_slot *slot = dev_get_drvdata(dev);
    long v;
    int rc;
    (void)attr;

    if (!slot)
        return -EINVAL;
    rc = nv_rs_hwmon_read_live(slot, NV_RS_HWMON_LIVE_GPU_UTIL, &v);
    if (rc)
        return rc;
    return sysfs_emit(buf, "%d\n", (int)v);
}
static DEVICE_ATTR_RO(gpu_util_pct);

static ssize_t mem_util_pct_show(struct device *dev,
                                 struct device_attribute *attr,
                                 char *buf)
{
    struct nv_rs_hwmon_slot *slot = dev_get_drvdata(dev);
    long v;
    int rc;
    (void)attr;

    if (!slot)
        return -EINVAL;
    rc = nv_rs_hwmon_read_live(slot, NV_RS_HWMON_LIVE_MEM_UTIL, &v);
    if (rc)
        return rc;
    return sysfs_emit(buf, "%d\n", (int)v);
}
static DEVICE_ATTR_RO(mem_util_pct);

static ssize_t pstate_show(struct device *dev,
                           struct device_attribute *attr,
                           char *buf)
{
    struct nv_rs_hwmon_slot *slot = dev_get_drvdata(dev);
    long v;
    int rc;
    (void)attr;

    if (!slot)
        return -EINVAL;
    rc = nv_rs_hwmon_read_live(slot, NV_RS_HWMON_LIVE_PSTATE, &v);
    if (rc)
        return rc;
    return sysfs_emit(buf, "P%d\n", (int)v);
}
static DEVICE_ATTR_RO(pstate);

static struct attribute *nv_rs_hwmon_extra_attrs[] = {
    &dev_attr_gpc_clock_mhz.attr,
    &dev_attr_mem_clock_mhz.attr,
    &dev_attr_gpu_util_pct.attr,
    &dev_attr_mem_util_pct.attr,
    &dev_attr_pstate.attr,
    NULL,
};
ATTRIBUTE_GROUPS(nv_rs_hwmon_extra);

int nv_rs_hwmon_register_dev_poll(struct device *dev, u32 gpu_id,
                                  nv_rs_hwmon_poll_fn poll_fn, void *cookie)
{
    int i;
    struct nv_rs_hwmon_slot *slot = NULL;
    struct device *hwmon;

    if (!dev)
        return -EINVAL;

    mutex_lock(&nv_rs_hwmon_lock);
    for (i = 0; i < NV_RS_HWMON_MAX_GPUS; i++) {
        if (nv_rs_hwmon_slots[i].in_use && nv_rs_hwmon_slots[i].dev == dev) {
            mutex_unlock(&nv_rs_hwmon_lock);
            return -EEXIST;
        }
        if (!slot && !nv_rs_hwmon_slots[i].in_use)
            slot = &nv_rs_hwmon_slots[i];
    }
    if (!slot) {
        mutex_unlock(&nv_rs_hwmon_lock);
        return -ENOSPC;
    }

    mutex_init(&slot->poll_lock);
    slot->dev = dev;
    slot->poll_fn = poll_fn;
    slot->poll_cookie = cookie;
    slot->label = nv_rs_hwmon_label(dev);
    slot->observing = false;
    INIT_DELAYED_WORK(&slot->observe_work, nv_rs_hwmon_observe_fn);

    /*
     * Reset all telemetry state and publish slot ownership under sample_lock
     * (never re-initializing sample_lock itself) so an in-flight direct
     * publisher from an earlier registration cannot race reset or stamp a
     * freshly registered GPU.
     */
    {
        unsigned long flags;
        spin_lock_irqsave(&slot->sample_lock, flags);
        slot->mirror_seq = 0;
        /* Start with valid_mask = 0 (-ENODATA for every sensor) until live telemetry
         * arrives; never publish fabricated placeholder readings (#141). */
        slot->has_poll = false;
        slot->attempted = false;
        slot->last_poll_jiffies = 0;
        memset(slot->live_stamps, 0, sizeof(slot->live_stamps));
        memset(slot->live_src_deadline_ns, 0, sizeof(slot->live_src_deadline_ns));
        memset(slot->live_session, 0, sizeof(slot->live_session));
        memset(slot->pub_seq, 0, sizeof(slot->pub_seq));
        atomic_set(&slot->valid_mask, 0);
        atomic_set(&slot->temp_mc, 0);
        atomic_set(&slot->temp_hotspot_mc, 0);
        atomic_set(&slot->temp_mem_mc, 0);
        atomic_set(&slot->temp_max_mc, 0);
        atomic_set(&slot->temp_crit_mc, 0);
        atomic64_set(&slot->power_uw, 0);
        atomic64_set(&slot->power_cap_uw, 0);
        atomic_set(&slot->volt_mv, 0);
        atomic_set(&slot->gpc_mhz, 0);
        atomic_set(&slot->mem_mhz, 0);
        atomic_set(&slot->gpu_util_pct, 0);
        atomic_set(&slot->mem_util_pct, 0);
        atomic_set(&slot->pstate, 0);
        atomic_set(&slot->fan_valid_mask, 0);
        atomic_set(&slot->fan_pwm, 0);
        atomic_set(&slot->fan_rpm, 0);
        slot->fan_pwm_stamp = 0;
        slot->fan_rpm_stamp = 0;
        slot->limits_live = false;
        slot->limits_live_bits = 0;
        slot->limits_stamp = 0;
        slot->limits_src_deadline_ns = 0;
        slot->limits_session = 0;
        slot->pin_valid_mask = 0;
        slot->pin_source = NV_RS_HWMON_PIN_SRC_NONE;
        slot->pin_guard_flags = 0;
        memset(slot->pin_stamps, 0, sizeof(slot->pin_stamps));
        memset(slot->curr_pin_ma, 0, sizeof(slot->curr_pin_ma));
        memset(slot->in_pin_mv, 0, sizeof(slot->in_pin_mv));
        u64 reg_seq = (u64)atomic64_read(&nv_rs_hwmon_reg_seq) + 1;

        WRITE_ONCE(slot->removing, false);
        WRITE_ONCE(slot->gpu_id, gpu_id);
        WRITE_ONCE(slot->in_use, true);
        smp_wmb();
        WRITE_ONCE(slot->reg_seq, reg_seq);
        smp_wmb();
        atomic64_set(&nv_rs_hwmon_reg_seq, (s64)reg_seq);
        spin_unlock_irqrestore(&slot->sample_lock, flags);
    }

    hwmon = hwmon_device_register_with_info(dev, "nvdriver", slot,
                                            &nv_rs_hwmon_chip_info,
                                            nv_rs_hwmon_extra_groups);
    if (IS_ERR(hwmon)) {
        int err = PTR_ERR(hwmon);
        nv_rs_hwmon_release_slot(slot, true);
        slot->dev = NULL;
        slot->poll_fn = NULL;
        slot->poll_cookie = NULL;
        mutex_unlock(&nv_rs_hwmon_lock);
        return err;
    }

    slot->hwmon_dev = hwmon;
    mutex_unlock(&nv_rs_hwmon_lock);
    return 0;
}

int nv_rs_hwmon_register_dev(struct device *dev, u32 gpu_id)
{
    return nv_rs_hwmon_register_dev_poll(dev, gpu_id, NULL, NULL);
}

void nv_rs_hwmon_unregister_dev(struct device *dev)
{
    int i;
    if (!dev)
        return;

    mutex_lock(&nv_rs_hwmon_lock);
    for (i = 0; i < NV_RS_HWMON_MAX_GPUS; i++) {
        if (nv_rs_hwmon_slots[i].in_use && nv_rs_hwmon_slots[i].dev == dev) {
            struct nv_rs_hwmon_slot *slot = &nv_rs_hwmon_slots[i];
            struct device *hwmon = slot->hwmon_dev;
            unsigned long flags;
            /* Keep gpu_id and in_use intact while hwmon_device_unregister()
             * drains sysfs readers; in-flight polls see removing (never
             * gpu_id == 0) and register() cannot reuse this slot prematurely.
             * Flip removing under sample_lock so any direct publisher already
             * holding sample_lock completes before teardown proceeds. */
            spin_lock_irqsave(&slot->sample_lock, flags);
            WRITE_ONCE(slot->removing, true);
            spin_unlock_irqrestore(&slot->sample_lock, flags);
            slot->hwmon_dev = NULL;
            slot->dev = NULL;
            mutex_unlock(&nv_rs_hwmon_lock);
            if (hwmon)
                hwmon_device_unregister(hwmon);
            /* Readers are drained, so only the observer can still poll:
             * it sees removing and does not re-arm. */
            cancel_delayed_work_sync(&slot->observe_work);
            /* Drain any in-flight poll_fn() before clearing callback state and
             * releasing the slot so teardown can safely free the cookie. */
            mutex_lock(&slot->poll_lock);
            slot->poll_fn = NULL;
            slot->poll_cookie = NULL;
            mutex_unlock(&slot->poll_lock);
            mutex_lock(&nv_rs_hwmon_lock);
            nv_rs_hwmon_release_slot(slot, false);
            mutex_unlock(&nv_rs_hwmon_lock);
            return;
        }
    }
    mutex_unlock(&nv_rs_hwmon_lock);
}

int nv_rs_hwmon_register(struct pci_dev *pdev)
{
    if (!pdev)
        return -EINVAL;
    return nv_rs_hwmon_register_dev(&pdev->dev, nv_rs_hwmon_gpu_id(pdev));
}

void nv_rs_hwmon_unregister(struct pci_dev *pdev)
{
    if (pdev)
        nv_rs_hwmon_unregister_dev(&pdev->dev);
}

void nv_rs_hwmon_update(u32 gpu_id,
                        u32 temp_c,
                        u32 power_mw,
                        u32 volt_uv,
                        u32 gpc_mhz,
                        u32 mem_mhz,
                        u32 gpu_util_pct,
                        u32 mem_util_pct)
{
    struct nv_rs_hwmon_sample s;

    memset(&s, 0, sizeof(s));
    if (temp_c > 0 && temp_c <= 150) {
        s.temp_mc = (s32)(temp_c * 1000u);
        s.valid_mask |= NV_RS_HWMON_VALID_TEMP;
    }
    if (power_mw > 0) {
        s.power_uw = (u64)power_mw * 1000ULL;
        s.valid_mask |= NV_RS_HWMON_VALID_POWER;
    }
    if (volt_uv >= 1000u) {
        s.volt_mv = min_t(u32, volt_uv / 1000u, (u32)INT_MAX);
        s.valid_mask |= NV_RS_HWMON_VALID_VOLT;
    }
    if (gpc_mhz > 0) {
        s.gpc_mhz = min_t(u32, gpc_mhz, (u32)INT_MAX);
        s.valid_mask |= NV_RS_HWMON_VALID_GPC_CLK;
    }
    if (mem_mhz > 0) {
        s.mem_mhz = min_t(u32, mem_mhz, (u32)INT_MAX);
        s.valid_mask |= NV_RS_HWMON_VALID_MEM_CLK;
    }
    s.gpu_util_pct = gpu_util_pct > 100 ? 100 : gpu_util_pct;
    s.mem_util_pct = mem_util_pct > 100 ? 100 : mem_util_pct;
    s.valid_mask |= NV_RS_HWMON_VALID_GPU_UTIL | NV_RS_HWMON_VALID_MEM_UTIL;
    nv_rs_hwmon_update_sample(gpu_id, &s);
}

/* Counts as a publication, so a poll already in flight cannot bring the old value back. */
static void nv_rs_hwmon_invalidate_live(u32 gpu_id, int idx)
{
    unsigned long flags;
    struct nv_rs_hwmon_slot *slot = nv_rs_hwmon_lock_slot(gpu_id, &flags);

    if (!slot)
        return;
    atomic_andnot(nv_rs_hwmon_live_bits[idx], &slot->valid_mask);
    slot->pub_seq[idx]++;
    slot->mirror_seq++;
    spin_unlock_irqrestore(&slot->sample_lock, flags);
}

void nv_rs_hwmon_invalidate_mem_clk(u32 gpu_id)
{
    nv_rs_hwmon_invalidate_live(gpu_id, NV_RS_HWMON_LIVE_MEM_CLK);
}

void nv_rs_hwmon_invalidate_volt(u32 gpu_id)
{
    nv_rs_hwmon_invalidate_live(gpu_id, NV_RS_HWMON_LIVE_VOLT);
}

static void nv_rs_hwmon_update_fan_channel(struct nv_rs_hwmon_slot *slot,
                                           u32 fan_mask,
                                           u32 bit,
                                           u32 value,
                                           u32 max_val,
                                           atomic_t *dst,
                                           unsigned long *stamp,
                                           unsigned long now)
{
    if (fan_mask & bit) {
        atomic_set(dst, (int)min_t(u32, value, max_val));
        *stamp = now;
        atomic_or(bit, &slot->fan_valid_mask);
    } else {
        atomic_andnot(bit, &slot->fan_valid_mask);
        atomic_set(dst, 0);
    }
}

void nv_rs_hwmon_update_fan(u32 gpu_id, u32 fan_mask, u32 pwm_0_255, u32 rpm)
{
    /* Snapshot the registration cutoff at function entry so preemption
     * before lock acquisition cannot write or clear a newer same-ID
     * registration; read jiffies under sample_lock so concurrent writers
     * to the same registration stamp in lock order. */
    u64 max_reg_seq = nv_rs_hwmon_capture_reg_seq();
    unsigned long flags;
    unsigned long now;
    struct nv_rs_hwmon_slot *slot;

    if (max_reg_seq == 0)
        return;
    slot = nv_rs_hwmon_lock_slot_at(gpu_id, max_reg_seq, &flags);
    if (!slot)
        return;
    now = jiffies;
    nv_rs_hwmon_update_fan_channel(slot, fan_mask, NV_RS_HWMON_FAN_VALID_PWM,
                                   pwm_0_255, 255u, &slot->fan_pwm,
                                   &slot->fan_pwm_stamp, now);
    nv_rs_hwmon_update_fan_channel(slot, fan_mask, NV_RS_HWMON_FAN_VALID_RPM,
                                   rpm, (u32)INT_MAX, &slot->fan_rpm,
                                   &slot->fan_rpm_stamp, now);
    spin_unlock_irqrestore(&slot->sample_lock, flags);
}

void nv_rs_hwmon_update_sample(u32 gpu_id, const struct nv_rs_hwmon_sample *sample)
{
    /* Snapshot the registration cutoff at function entry, before sample
     * preparation, so preemption between preparing eff and starting the slot
     * scan cannot match a newer same-ID registration. (The C ABI takes only
     * gpu_id; callers that outlive an unregister before calling here are
     * serialized by teardown drain.) */
    u64 max_reg_seq = nv_rs_hwmon_capture_reg_seq();
    struct nv_rs_hwmon_sample eff;
    struct nv_rs_hwmon_slot *slot;
    unsigned long flags;
    unsigned long now;
    unsigned long pin_stamp = 0;
    int c;

    if (!sample || !sample->valid_mask || max_reg_seq == 0)
        return;
    eff = *sample;
    now = jiffies;
    if ((eff.valid_mask & NV_RS_HWMON_VALID_PIN_TELEMETRY) &&
        !nv_rs_hwmon_pin_stamp_for_sample(&eff, now, &pin_stamp)) {
        eff.valid_mask &= ~NV_RS_HWMON_VALID_PIN_TELEMETRY;
        if (!eff.valid_mask)
            return;
    }
    slot = nv_rs_hwmon_lock_slot_at(gpu_id, max_reg_seq, &flags);
    if (!slot)
        return;
    if ((eff.valid_mask & NV_RS_HWMON_VALID_PIN_TELEMETRY) &&
        (!(eff.pin_valid_mask & 0x3fu) ||
         !nv_rs_hwmon_pin_source_compatible(slot, eff.pin_source)))
        eff.valid_mask &= ~NV_RS_HWMON_VALID_PIN_TELEMETRY;
    if (!eff.valid_mask) {
        spin_unlock_irqrestore(&slot->sample_lock, flags);
        return;
    }
    /* Mirror snapshots are incremental: they set the
     * channels they carry and stamp those channels only;
     * they never invalidate channels they do not carry,
     * so an unrelated field update cannot age out a fresh
     * temperature or an omitted PMGR rail. */
    for (c = 0; c < NV_RS_HWMON_LIVE_COUNT; c++)
        if (eff.valid_mask & nv_rs_hwmon_live_bits[c]) {
            slot->live_stamps[c] =
                (c == NV_RS_HWMON_LIVE_PIN_TELEMETRY) ? pin_stamp : now;
            slot->live_src_deadline_ns[c] = 0;
            slot->pub_seq[c]++;
        }
    slot->mirror_seq++;
    if (eff.valid_mask & NV_RS_HWMON_VALID_PIN_TELEMETRY)
        nv_rs_hwmon_apply_pin_sample(slot, &eff, pin_stamp, false);
    nv_rs_hwmon_apply_sample(slot, &eff);
    spin_unlock_irqrestore(&slot->sample_lock, flags);
    nv_rs_hwmon_warn_pin_guard(gpu_id, &eff);
}

void nv_rs_hwmon_mark_polled(u32 gpu_id)
{
    unsigned long flags;
    struct nv_rs_hwmon_slot *slot = nv_rs_hwmon_lock_slot(gpu_id, &flags);

    if (!slot)
        return;
    /* Rate-limit only: a poll completion does not claim a
     * fresh temperature. Temperature validity and age come
     * exclusively from a publication that carries
     * VALID_TEMP. */
    WRITE_ONCE(slot->last_poll_jiffies, jiffies);
    WRITE_ONCE(slot->attempted, true);
    spin_unlock_irqrestore(&slot->sample_lock, flags);
}

u8 nv_rs_hwmon_bound_pin_source(u32 gpu_id)
{
    unsigned long flags;
    struct nv_rs_hwmon_slot *slot = nv_rs_hwmon_lock_slot(gpu_id, &flags);
    u8 src;

    if (!slot)
        return NV_RS_HWMON_PIN_SRC_NONE;
    src = slot->pin_source;
    spin_unlock_irqrestore(&slot->sample_lock, flags);
    return src;
}

void nv_rs_hwmon_set_limits(u32 gpu_id,
                            u32 power_cap_mw,
                            u32 temp_max_c,
                            u32 temp_crit_c)
{
    struct nv_rs_hwmon_sample s;

    memset(&s, 0, sizeof(s));
    if (power_cap_mw != 0) {
        s.power_cap_uw = (u64)power_cap_mw * 1000ULL;
        s.valid_mask |= NV_RS_HWMON_VALID_POWER_CAP;
    }
    if (temp_max_c != 0) {
        s.temp_max_mc = (s32)(min_t(u32, temp_max_c, (u32)(INT_MAX / 1000)) * 1000u);
        s.valid_mask |= NV_RS_HWMON_VALID_TEMP_MAX;
    }
    if (temp_crit_c != 0) {
        s.temp_crit_mc = (s32)(min_t(u32, temp_crit_c, (u32)(INT_MAX / 1000)) * 1000u);
        s.valid_mask |= NV_RS_HWMON_VALID_TEMP_CRIT;
    }
    nv_rs_hwmon_update_sample(gpu_id, &s);
}

#else /* !IS_ENABLED(CONFIG_HWMON) */

/*
 * No in-kernel hwmon class. Registration is a no-op success so probe continues;
 * all telemetry sinks discard their input. NVML/nvidia-smi paths are unaffected.
 */
int nv_rs_hwmon_register_dev_poll(struct device *dev, u32 gpu_id,
                                  nv_rs_hwmon_poll_fn poll_fn, void *cookie)
{
    (void)dev;
    (void)gpu_id;
    (void)poll_fn;
    (void)cookie;
    return 0;
}

int nv_rs_hwmon_register_dev(struct device *dev, u32 gpu_id)
{
    return nv_rs_hwmon_register_dev_poll(dev, gpu_id, NULL, NULL);
}

void nv_rs_hwmon_unregister_dev(struct device *dev)
{
    (void)dev;
}

int nv_rs_hwmon_register(struct pci_dev *pdev)
{
    (void)pdev;
    return 0;
}

void nv_rs_hwmon_unregister(struct pci_dev *pdev)
{
    (void)pdev;
}

void nv_rs_hwmon_update(u32 gpu_id, u32 temp_c, u32 power_mw, u32 volt_uv,
                        u32 gpc_mhz, u32 mem_mhz, u32 gpu_util_pct, u32 mem_util_pct)
{
    (void)gpu_id; (void)temp_c; (void)power_mw; (void)volt_uv;
    (void)gpc_mhz; (void)mem_mhz; (void)gpu_util_pct; (void)mem_util_pct;
}

void nv_rs_hwmon_invalidate_mem_clk(u32 gpu_id)
{
    (void)gpu_id;
}

void nv_rs_hwmon_invalidate_volt(u32 gpu_id)
{
    (void)gpu_id;
}

void nv_rs_hwmon_update_fan(u32 gpu_id, u32 fan_mask, u32 pwm_0_255, u32 rpm)
{
    (void)gpu_id; (void)fan_mask; (void)pwm_0_255; (void)rpm;
}

void nv_rs_hwmon_update_sample(u32 gpu_id, const struct nv_rs_hwmon_sample *sample)
{
    (void)gpu_id; (void)sample;
}

void nv_rs_hwmon_mark_polled(u32 gpu_id)
{
    (void)gpu_id;
}

void nv_rs_hwmon_set_limits(u32 gpu_id, u32 power_cap_mw, u32 temp_max_c, u32 temp_crit_c)
{
    (void)gpu_id; (void)power_cap_mw; (void)temp_max_c; (void)temp_crit_c;
}

u32 nv_rs_hwmon_12vhpwr_pins(void)
{
    return 0;
}

u32 nv_rs_hwmon_poll_ms(void)
{
    return 0;
}

u8 nv_rs_hwmon_bound_pin_source(u32 gpu_id)
{
    (void)gpu_id;
    return NV_RS_HWMON_PIN_SRC_NONE;
}

#endif /* IS_ENABLED(CONFIG_HWMON) */
