/* Host-fixture behavioral tests for kernel-open/nvidia/hwmon_adapter.c.
 * Exercises the freshness semantics of the corrected implementation
 * without a GPU or a loaded module: successful equal temperatures, first
 * and repeated acquisition errors, partial samples without temperature,
 * recovery, passive-mirror expiry, cold retry throttling, a concurrent
 * mirror publication racing a failed poll, and preservation of static
 * limit attributes.
 *
 * Build (host):  cc -std=gnu11 -Wall -Wextra -Werror -Itests/hwmon-mock tests/hwmon-mock/fixture.c -o hwmon-fixture
 * Run:           ./hwmon-fixture
 * The gate builds and runs it in tools/test_pci_bridge.sh.
 */
#include <stdio.h>

#include "linux/linux_mock.h"
#include "../../kernel-open/nvidia/hwmon_adapter.c"

static struct hwmon_device_mock mock_hwmon;
static struct device mock_dev;
#if IS_ENABLED(CONFIG_HWMON)
static struct nv_rs_hwmon_sample mock_sample;
static int mock_poll_rc;
static int mock_poll_calls;
static int mock_poll_publishes;        /* fresh mirror temperature inside the poll */
static int mock_poll_publishes_limits; /* limits-only mirror inside the poll */
static int mock_poll_publishes_power;  /* power-only mirror inside the poll */
static int mock_fail_with_data;        /* failed poll still fills the sample */
static void (*mock_on_unregister)(void);
static void (*mock_on_poll)(void);
static int mock_register_err;
static const struct hwmon_chip_info *mock_registered_chip;

static int mock_rmapi_lock_calls;
static int mock_rmapi_lock_depth;

void nv_rs_rmapi_node_lock(void) { mock_rmapi_lock_calls++; mock_rmapi_lock_depth++; }
void nv_rs_rmapi_node_unlock(void) { assert(mock_rmapi_lock_depth > 0); mock_rmapi_lock_depth--; }

/* the built-in provider's RUSD session: a test changes it to model a relink */
static u32 mock_session;
u32 nv_rs_ga10x_hwmon_session(u32 gpu_id) { (void)gpu_id; return mock_session; }

int nv_rs_ga10x_hwmon_poll(u32 gpu_id, struct nv_rs_hwmon_sample *out)
{
    mock_poll_calls++;
    if (mock_on_poll)
        mock_on_poll();
    /* No artificial clock advance: publications made from inside the
     * poll happen in the same jiffy as the poll start, exercising the
     * per-channel publication-sequence ordering. */
    if (mock_poll_publishes) {
        struct nv_rs_hwmon_sample m;
        memset(&m, 0, sizeof(m));
        m.temp_mc = 42000;
        m.valid_mask = NV_RS_HWMON_VALID_TEMP;
        nv_rs_hwmon_update_sample(gpu_id, &m);
    }
    if (mock_poll_publishes_limits) {
        struct nv_rs_hwmon_sample m;
        memset(&m, 0, sizeof(m));
        m.power_cap_uw = 250000000u;
        m.valid_mask = NV_RS_HWMON_VALID_POWER_CAP;
        nv_rs_hwmon_update_sample(gpu_id, &m);
    }
    if (mock_poll_publishes_power) {
        struct nv_rs_hwmon_sample m;
        memset(&m, 0, sizeof(m));
        m.power_uw = 28000000u;
        m.valid_mask = NV_RS_HWMON_VALID_POWER;
        nv_rs_hwmon_update_sample(gpu_id, &m);
    }
    /* A failed acquisition carries no trustworthy sample data; the
     * fail-with-data flag models a broken provider that does. */
    if (mock_poll_rc == 0 || mock_fail_with_data)
        *out = mock_sample;
    return mock_poll_rc;
}

struct device *hwmon_device_register_with_info(struct device *dev, const char *name,
        const void *drvdata, const struct hwmon_chip_info *chip,
        const struct attribute_group *const *groups)
{
    (void)name; (void)groups;
    if (mock_register_err) {
        int err = mock_register_err;
        mock_register_err = 0;
        return ERR_PTR(err);
    }
    mock_registered_chip = chip;
    mock_hwmon.registered = 1;
    dev_set_drvdata(dev, (void *)drvdata);
    return (struct device *)&mock_hwmon;
}

void hwmon_device_unregister(struct device *hwmon)
{
    (void)hwmon;
    if (mock_on_unregister)
        mock_on_unregister();
    mock_hwmon.registered = 0;
}

static long read_temp(void)
{
    long val = 0;
    int rc = nv_rs_hwmon_read(&mock_dev, hwmon_temp, hwmon_temp_input, 0, &val);
    return rc ? rc : val;
}

static long read_power(void)
{
    long val = 0;
    int rc = nv_rs_hwmon_read(&mock_dev, hwmon_power, hwmon_power_average, 0, &val);
    return rc ? rc : val;
}

static long read_temp_max(void)
{
    long val = 0;
    int rc = nv_rs_hwmon_read(&mock_dev, hwmon_temp, hwmon_temp_max, 0, &val);
    return rc ? rc : val;
}

static long read_temp_crit(void)
{
    long val = 0;
    int rc = nv_rs_hwmon_read(&mock_dev, hwmon_temp, hwmon_temp_crit, 0, &val);
    return rc ? rc : val;
}

static long read_power_cap(void)
{
    long val = 0;
    int rc = nv_rs_hwmon_read(&mock_dev, hwmon_power, hwmon_power_cap, 0, &val);
    return rc ? rc : val;
}

static int read_volt(long *mv)
{
    return nv_rs_hwmon_read(&mock_dev, hwmon_in, hwmon_in_input, 0, mv);
}

static void sample_temp(int mc)
{
    memset(&mock_sample, 0, sizeof(mock_sample));
    mock_sample.temp_mc = mc;
    mock_sample.valid_mask = NV_RS_HWMON_VALID_TEMP;
}

static void sample_power_only(void)
{
    memset(&mock_sample, 0, sizeof(mock_sample));
    mock_sample.power_uw = 28000000u;
    mock_sample.valid_mask = NV_RS_HWMON_VALID_POWER;
}

static void reset_slot(void)
{
    memset(&mock_dev, 0, sizeof(mock_dev));
    mock_jiffies = 1000;
    mock_poll_rc = 0;
    mock_poll_calls = 0;
    mock_poll_publishes = 0;
    mock_poll_publishes_limits = 0;
    mock_poll_publishes_power = 0;
    mock_fail_with_data = 0;
    mock_on_unregister = NULL;
    mock_on_poll = NULL;
    mock_register_err = 0;
    mock_registered_chip = NULL;
    mock_before_spin_lock = NULL;
    mock_on_smp_rmb = NULL;
    mock_smp_rmb_skip = 0;
    mock_on_jiffies = NULL;
    mock_spin_lock_inits = 0;
    mock_rmapi_lock_calls = 0;
    mock_rmapi_lock_depth = 0;
    mock_set_hwmon_poll_ms(500);
    sample_temp(40000);
}

static int failures;

#define CHECK(cond, what)                                                     \
    do {                                                                      \
        if (cond) {                                                           \
            printf("PASS %s\n", what);                                        \
        } else {                                                              \
            printf("FAIL %s\n", what);                                        \
            failures++;                                                       \
        }                                                                     \
    } while (0)

static void test_successful_equal_temperatures(void)
{
    reset_slot();
    CHECK(nv_rs_hwmon_register_dev(&mock_dev, 1) == 0, "register");
    mock_jiffies += 1000;
    CHECK(read_temp() == 40000, "first successful acquisition");
    mock_jiffies += 1000;
    CHECK(read_temp() == 40000, "equal consecutive temperature stays valid");
    nv_rs_hwmon_unregister_dev(&mock_dev);
}

static void test_first_read_error_and_recovery(void)
{
    reset_slot();
    mock_poll_rc = -5;
    CHECK(nv_rs_hwmon_register_dev(&mock_dev, 2) == 0, "register");
    mock_jiffies += 1000;
    CHECK(read_temp() == -ENODATA, "first failed poll reports -ENODATA immediately");
    mock_poll_rc = 0;
    mock_jiffies += 1000;
    CHECK(read_temp() == 40000, "recovery after a failed poll");
    nv_rs_hwmon_unregister_dev(&mock_dev);
}

static void test_repeated_read_errors(void)
{
    reset_slot();
    mock_poll_rc = -5;
    CHECK(nv_rs_hwmon_register_dev(&mock_dev, 3) == 0, "register");
    mock_jiffies += 1000;
    CHECK(read_temp() == -ENODATA, "first error");
    mock_jiffies += 1000;
    CHECK(read_temp() == -ENODATA, "repeated error");
    mock_jiffies += 1000;
    CHECK(read_power() == -ENODATA, "other live channels invalidated too");
    nv_rs_hwmon_unregister_dev(&mock_dev);
}

static void test_partial_sample_without_temperature(void)
{
    reset_slot();
    CHECK(nv_rs_hwmon_register_dev(&mock_dev, 4) == 0, "register");
    mock_jiffies += 1000;
    CHECK(read_temp() == 40000, "baseline temperature");
    mock_jiffies += 1000;
    sample_power_only();
    CHECK(read_power() == 28000000, "power from partial sample");
    CHECK(read_temp() == -ENODATA, "missing temperature invalidates the channel");
    mock_jiffies += 1000;
    sample_temp(41000);
    CHECK(read_temp() == 41000, "temperature recovers");
    nv_rs_hwmon_unregister_dev(&mock_dev);
}

static void test_invalidated_voltage_is_gone_at_once(void)
{
    struct nv_rs_hwmon_sample m;
    long volt = 0;

    reset_slot();
    mock_set_hwmon_poll_ms(0);
    CHECK(nv_rs_hwmon_register_dev(&mock_dev, 6) == 0, "register");
    memset(&m, 0, sizeof(m));
    m.temp_mc = 40000;
    m.volt_mv = 825;
    m.valid_mask = NV_RS_HWMON_VALID_TEMP | NV_RS_HWMON_VALID_VOLT;
    nv_rs_hwmon_update_sample(6, &m);
    CHECK(read_volt(&volt) == 0 && volt == 825, "published voltage");
    nv_rs_hwmon_invalidate_volt(6);
    CHECK(read_volt(&volt) == -ENODATA, "invalidated voltage is gone without waiting");
    CHECK(read_temp() == 40000, "other channels stay");
    m.volt_mv = 718;
    nv_rs_hwmon_update_sample(6, &m);
    CHECK(read_volt(&volt) == 0 && volt == 718, "a voltage published later shows");
    nv_rs_hwmon_unregister_dev(&mock_dev);
    mock_set_hwmon_poll_ms(500);
}

static void test_invalidated_memory_clock_is_gone_at_once(void)
{
    struct nv_rs_hwmon_sample m = {
        .mem_mhz = 5505,
        .volt_mv = 825,
        .valid_mask = NV_RS_HWMON_VALID_MEM_CLK | NV_RS_HWMON_VALID_VOLT,
    };
    char buf[32];
    long volt = 0;

    reset_slot();
    mock_set_hwmon_poll_ms(0);
    CHECK(nv_rs_hwmon_register_dev(&mock_dev, 6) == 0, "register");
    nv_rs_hwmon_update_sample(6, &m);
    CHECK(mem_clock_mhz_show(&mock_dev, &dev_attr_mem_clock_mhz, buf) > 0 &&
          strcmp(buf, "5505\n") == 0, "published memory clock");
    nv_rs_hwmon_invalidate_mem_clk(6);
    CHECK(mem_clock_mhz_show(&mock_dev, &dev_attr_mem_clock_mhz, buf) == -ENODATA,
          "invalidated memory clock is gone without waiting");
    CHECK(read_volt(&volt) == 0 && volt == 825, "the voltage stays");
    nv_rs_hwmon_unregister_dev(&mock_dev);
    mock_set_hwmon_poll_ms(500);
}

static void invalidate_volt_during_poll(void)
{
    nv_rs_hwmon_invalidate_volt(7);
}

static void test_poll_does_not_restore_an_invalidated_voltage(void)
{
    long volt = 0;

    reset_slot();
    mock_sample.volt_mv = 825;
    mock_sample.valid_mask |= NV_RS_HWMON_VALID_VOLT;
    CHECK(nv_rs_hwmon_register_dev(&mock_dev, 7) == 0, "register");
    mock_on_poll = invalidate_volt_during_poll;
    mock_jiffies += 1000;
    CHECK(read_volt(&volt) == -ENODATA, "a poll in flight does not bring the voltage back");
    mock_on_poll = NULL;
    mock_jiffies += 1000;
    CHECK(read_volt(&volt) == 0 && volt == 825, "the next poll does");
    mock_jiffies += 1000;
    sample_temp(41000);
    CHECK(read_volt(&volt) == -ENODATA, "a poll without a voltage clears it");
    nv_rs_hwmon_unregister_dev(&mock_dev);
}

static void test_passive_mirror_expiry(void)
{
    struct nv_rs_hwmon_sample m;

    reset_slot();
    mock_set_hwmon_poll_ms(0);
    CHECK(nv_rs_hwmon_register_dev(&mock_dev, 5) == 0, "register");
    memset(&m, 0, sizeof(m));
    m.temp_mc = 40000;
    m.valid_mask = NV_RS_HWMON_VALID_TEMP;
    nv_rs_hwmon_update_sample(5, &m);
    mock_jiffies += 1000;
    CHECK(read_temp() == 40000, "mirror reading within the maximum age");
    mock_jiffies += 6000;
    CHECK(read_temp() == -ENODATA, "mirror reading expires past the maximum age");
    nv_rs_hwmon_unregister_dev(&mock_dev);
    mock_set_hwmon_poll_ms(500);
}

static void test_cold_retry_throttling(void)
{
    reset_slot();
    mock_poll_rc = -5;
    CHECK(nv_rs_hwmon_register_dev(&mock_dev, 6) == 0, "register");
    mock_jiffies += 1000;
    CHECK(read_temp() == -ENODATA, "cold first failure");
    CHECK(mock_poll_calls == 1, "one attempt so far");
    CHECK(read_temp() == -ENODATA, "immediate retry is throttled");
    CHECK(mock_poll_calls == 1, "no new attempt inside the rate-limit window");
    mock_jiffies += 1000;
    CHECK(read_temp() == -ENODATA, "retry after the window");
    CHECK(mock_poll_calls == 2, "attempt count advanced exactly once");
    nv_rs_hwmon_unregister_dev(&mock_dev);
}

static void test_concurrent_mirror_beats_failed_poll(void)
{
    reset_slot();
    CHECK(nv_rs_hwmon_register_dev(&mock_dev, 7) == 0, "register");
    mock_jiffies += 1000;
    CHECK(read_temp() == 40000, "baseline");
    mock_jiffies += 1000;
    mock_poll_publishes = 1;
    mock_poll_rc = -5;
    CHECK(read_temp() == 42000, "fresher mirror sample survives the failed poll");
    mock_poll_publishes = 0;
    nv_rs_hwmon_unregister_dev(&mock_dev);
}

static void test_static_limits_survive_failures(void)
{
    reset_slot();
    CHECK(nv_rs_hwmon_register_dev(&mock_dev, 8) == 0, "register");
    nv_rs_hwmon_set_limits(8, 250000, 90, 100);
    mock_jiffies += 1000;
    CHECK(read_temp() == 40000, "baseline temperature");
    mock_poll_rc = -5;
    mock_jiffies += 1000;
    CHECK(read_temp() == -ENODATA, "live temperature invalidated");
    CHECK(read_temp_max() == 90000, "static temp_max preserved");
    CHECK(read_temp_crit() == 100000, "static temp_crit preserved");
    CHECK(read_power_cap() == 250000000, "static power_cap preserved");
    nv_rs_hwmon_unregister_dev(&mock_dev);
}

static void test_limits_only_mirror_does_not_suppress_invalidation(void)
{
    reset_slot();
    CHECK(nv_rs_hwmon_register_dev(&mock_dev, 9) == 0, "register");
    mock_jiffies += 1000;
    CHECK(read_temp() == 40000, "baseline");
    mock_jiffies += 1000;
    mock_poll_publishes_limits = 1;
    mock_poll_rc = -5;
    CHECK(read_temp() == -ENODATA, "limits-only publication cannot suppress invalidation");
    CHECK(read_power_cap() == 250000000, "the limits publication itself landed");
    mock_poll_publishes_limits = 0;
    nv_rs_hwmon_unregister_dev(&mock_dev);
}

static void test_temp1_label_selection(void)
{
    struct pci_dev mock_pci;
    const char *label = NULL;
    int rc;

    memset(&mock_pci, 0, sizeof(mock_pci));
    CHECK(strcmp(nv_rs_hwmon_label_for(PCI_VENDOR_ID_NVIDIA, 0x15f8),
                 "PH400 live TSENSE") == 0,
          "PH400 (Tesla P100 PCIe 16GB) gets its live-TSENSE label");
    CHECK(strcmp(nv_rs_hwmon_label_for(PCI_VENDOR_ID_NVIDIA, 0x25b2),
                 "nvdriver live TSENSE") == 0,
          "other NVIDIA boards get the generic label");
    CHECK(strcmp(nv_rs_hwmon_label_for(0x1234, 0x15f8),
                 "nvdriver live TSENSE") == 0,
          "a non-NVIDIA vendor never gets the PH400 label");
    CHECK(nv_rs_hwmon_label(&mock_dev) != NULL &&
          strcmp(nv_rs_hwmon_label(&mock_dev), "nvdriver live TSENSE") == 0,
          "a non-PCI device gets the generic label");
    mock_pci.vendor = PCI_VENDOR_ID_NVIDIA;
    mock_pci.device = 0x15f8;
    mock_pci.dev.is_pci = 1;
    mock_pci.dev.pci = &mock_pci;
    CHECK(strcmp(nv_rs_hwmon_label(&mock_pci.dev), "PH400 live TSENSE") == 0,
          "a PCI PH400 device resolves the PH400 label");
    mock_pci.device = 0x25b2;
    CHECK(strcmp(nv_rs_hwmon_label(&mock_pci.dev), "nvdriver live TSENSE") == 0,
          "a PCI non-PH400 device resolves the generic label");
    reset_slot();
    CHECK(nv_rs_hwmon_register_dev(&mock_dev, 30) == 0, "register");
    rc = nv_rs_hwmon_read_string(&mock_dev, hwmon_temp, hwmon_temp_label, 0, &label);
    CHECK(rc == 0 && label && strcmp(label, "nvdriver live TSENSE") == 0,
          "read_string serves the registered slot label");
    rc = nv_rs_hwmon_read_string(&mock_dev, hwmon_temp, hwmon_temp_input, 0, &label);
    CHECK(rc == -EOPNOTSUPP, "read_string refuses non-label attributes");
    rc = nv_rs_hwmon_read_string(&mock_dev, hwmon_power, hwmon_power_cap, 0, &label);
    CHECK(rc == -EOPNOTSUPP, "read_string refuses non-temperature types");
    nv_rs_hwmon_unregister_dev(&mock_dev);
}

static void test_temperature_age_is_independent_of_other_telemetry(void)
{
    struct nv_rs_hwmon_sample m;
    long volt = 0;

    reset_slot();
    mock_set_hwmon_poll_ms(0);
    CHECK(nv_rs_hwmon_register_dev(&mock_dev, 10) == 0, "register");
    memset(&m, 0, sizeof(m));
    m.temp_mc = 40000;
    m.volt_mv = 825;
    m.valid_mask = NV_RS_HWMON_VALID_TEMP | NV_RS_HWMON_VALID_VOLT;
    nv_rs_hwmon_update_sample(10, &m);
    mock_jiffies += 1000;
    memset(&m, 0, sizeof(m));
    m.power_cap_uw = 250000000u;
    m.valid_mask = NV_RS_HWMON_VALID_POWER_CAP;
    nv_rs_hwmon_update_sample(10, &m);
    CHECK(read_temp() == 40000, "limits-only publication leaves temperature readable");
    CHECK(read_volt(&volt) == 0 && volt == 825,
          "limits-only publication leaves the voltage readable");
    mock_jiffies += 1600;
    CHECK(read_temp() == -ENODATA, "temperature expired by its own age, bit still set");
    CHECK(read_volt(&volt) == -ENODATA,
          "a voltage that later samples leave out expires too");
    CHECK(read_power_cap() == 250000000, "limits publication unaffected");
    nv_rs_hwmon_unregister_dev(&mock_dev);
    mock_set_hwmon_poll_ms(500);
}

static void test_unsupported_polling_keeps_bounded_mirror_and_recovers(void)
{
    struct nv_rs_hwmon_sample m;

    reset_slot();
    CHECK(nv_rs_hwmon_register_dev(&mock_dev, 11) == 0, "register");
    memset(&m, 0, sizeof(m));
    m.temp_mc = 40000;
    m.valid_mask = NV_RS_HWMON_VALID_TEMP;
    nv_rs_hwmon_update_sample(11, &m);
    mock_poll_rc = -ENODEV;
    mock_jiffies += 1000;
    CHECK(read_temp() == 40000, "recent mirror sample retained on ENODEV");
    CHECK(mock_poll_calls == 1, "one unsupported attempt");
    mock_jiffies += 500;
    CHECK(read_temp() == 40000, "mirror sample retained within its age bound");
    CHECK(mock_poll_calls == 2, "unsupported provider is retried, not latched");
    mock_jiffies += 1000;
    CHECK(read_temp() == -ENODATA, "mirror expiry still applies without fresh publications");
    mock_poll_rc = 0;
    mock_jiffies += 1000;
    CHECK(read_temp() == 40000, "recovery once the provider appears");
    CHECK(mock_poll_calls == 4, "active poll resumed");
    nv_rs_hwmon_unregister_dev(&mock_dev);
}

static void test_mark_polled_never_claims_temperature_freshness(void)
{
    struct nv_rs_hwmon_sample m;

    reset_slot();
    mock_set_hwmon_poll_ms(0);
    CHECK(nv_rs_hwmon_register_dev(&mock_dev, 12) == 0, "register");
    memset(&m, 0, sizeof(m));
    m.temp_mc = 40000;
    m.valid_mask = NV_RS_HWMON_VALID_TEMP;
    nv_rs_hwmon_update_sample(12, &m);
    mock_jiffies += 300;
    nv_rs_hwmon_mark_polled(12);
    mock_jiffies += 2000;
    CHECK(read_temp() == -ENODATA, "mark_polled does not refresh temperature age");
    nv_rs_hwmon_unregister_dev(&mock_dev);
    mock_set_hwmon_poll_ms(500);
}

static void test_failed_poll_ignores_untrusted_sample_bits(void)
{
    reset_slot();
    CHECK(nv_rs_hwmon_register_dev(&mock_dev, 13) == 0, "register");
    mock_jiffies += 1000;
    CHECK(read_temp() == 40000, "baseline");
    mock_jiffies += 1000;
    mock_poll_rc = -5;
    mock_fail_with_data = 1;
    CHECK(read_temp() == -ENODATA, "untrusted bits on failure cannot keep temperature alive");
    nv_rs_hwmon_unregister_dev(&mock_dev);
}

static void test_mirror_is_incremental(void)
{
    struct nv_rs_hwmon_sample m;

    reset_slot();
    mock_set_hwmon_poll_ms(0);
    CHECK(nv_rs_hwmon_register_dev(&mock_dev, 14) == 0, "register");
    memset(&m, 0, sizeof(m));
    m.temp_mc = 40000;
    m.valid_mask = NV_RS_HWMON_VALID_TEMP;
    nv_rs_hwmon_update_sample(14, &m);
    mock_jiffies += 500;
    memset(&m, 0, sizeof(m));
    m.power_uw = 28000000u;
    m.valid_mask = NV_RS_HWMON_VALID_POWER;
    nv_rs_hwmon_update_sample(14, &m);
    CHECK(read_temp() == 40000, "unrelated mirror update keeps temperature valid");
    CHECK(read_power() == 28000000, "the incremental power update landed");
    nv_rs_hwmon_unregister_dev(&mock_dev);
    mock_set_hwmon_poll_ms(500);
}

static void test_non_temp_mirror_does_not_block_poll_temperature(void)
{
    reset_slot();
    CHECK(nv_rs_hwmon_register_dev(&mock_dev, 15) == 0, "register");
    mock_jiffies += 1000;
    CHECK(read_temp() == 40000, "baseline");
    mock_jiffies += 1000;
    mock_poll_publishes_power = 1;
    CHECK(read_temp() == 40000, "power-only mirror cannot suppress the polled temperature");
    mock_poll_publishes_power = 0;
    nv_rs_hwmon_unregister_dev(&mock_dev);
}

static void test_poll_stale_temp_does_not_overwrite_newer_mirror_temp(void)
{
    reset_slot();
    CHECK(nv_rs_hwmon_register_dev(&mock_dev, 16) == 0, "register");
    mock_jiffies += 1000;
    CHECK(read_temp() == 40000, "baseline");
    mock_jiffies += 1000;
    mock_poll_publishes = 1;   /* same-jiffy mirror temp 42000 during the poll */
    sample_temp(41000);        /* the poll result itself carries 41000 */
    CHECK(read_temp() == 42000, "same-jiffy mirror temperature wins over the poll result");
    mock_poll_publishes = 0;
    nv_rs_hwmon_unregister_dev(&mock_dev);
}

static void test_static_limits_arrive_via_successful_polls(void)
{
    reset_slot();
    memset(&mock_sample, 0, sizeof(mock_sample));
    mock_sample.temp_mc = 40000;
    mock_sample.temp_max_mc = 90000;
    mock_sample.temp_crit_mc = 100000;
    mock_sample.power_cap_uw = 250000000u;
    mock_sample.valid_mask = NV_RS_HWMON_VALID_TEMP |
                             NV_RS_HWMON_VALID_TEMP_MAX |
                             NV_RS_HWMON_VALID_TEMP_CRIT |
                             NV_RS_HWMON_VALID_POWER_CAP;
    CHECK(nv_rs_hwmon_register_dev(&mock_dev, 17) == 0, "register");
    mock_jiffies += 1000;
    CHECK(read_temp() == 40000, "live temperature from the poll");
    CHECK(read_temp_max() == 90000, "temp_max published by the poll provider");
    CHECK(read_temp_crit() == 100000, "temp_crit published by the poll provider");
    CHECK(read_power_cap() == 250000000, "power_cap published by the poll provider");
    mock_poll_rc = -5;
    mock_jiffies += 1000;
    CHECK(read_temp() == -ENODATA, "failed poll invalidates live data");
    CHECK(read_temp_max() == 90000, "static limits survive the failed poll");
    CHECK(read_power_cap() == 250000000, "power_cap survives the failed poll");
    nv_rs_hwmon_unregister_dev(&mock_dev);
}

static void sample_live_limits(void)
{
    memset(&mock_sample, 0, sizeof(mock_sample));
    mock_sample.temp_mc = 40000;
    mock_sample.power_cap_uw = 500000000u;
    mock_sample.valid_mask = NV_RS_HWMON_VALID_TEMP | NV_RS_HWMON_VALID_POWER_CAP |
                             NV_RS_HWMON_VALID_LIMITS_LIVE;
}

/* Dates the sample's values: measured at measured_ms, served by the
 * source until measured_ms + ttl_ms (CLOCK_MONOTONIC; the mock's runs
 * with the jiffies, one per ms). */
static void sample_source_dated(unsigned long measured_ms, unsigned long ttl_ms)
{
    mock_sample.valid_mask |= NV_RS_HWMON_VALID_SOURCE_AGE;
    mock_sample.source_time_ms = (u32)measured_ms;
    mock_sample.source_deadline_ms = (u32)(measured_ms + ttl_ms);
}

/* The provider's poll takes 1 s before the adapter copies its sample. */
static void delay_poll_handoff(void)
{
    mock_jiffies += 1000;
}

/* A provider that dates its values (RUSD): served until the earlier of 2 s
 * after their measurement and the source's deadline, not after the copy,
 * so an old measurement copied late does not live longer. */
static void test_source_dated_values_expire_from_their_measurement(void)
{
    reset_slot();
    mock_jiffies = 10000;
    sample_live_limits();
    sample_source_dated(8500, 3000);
    CHECK(nv_rs_hwmon_register_dev(&mock_dev, 40) == 0, "register");
    CHECK(read_temp() == 40000, "a value measured 1.5 s before the poll is served");
    mock_set_hwmon_poll_ms(0); /* passive: no further poll renews it */
    mock_jiffies += 499;
    CHECK(read_temp() == 40000, "served up to 2 s after its measurement");
    CHECK(read_power_cap() == 500000000, "live limit dated the same way");
    mock_jiffies += 1;
    CHECK(read_temp() == -ENODATA, "expires 2 s after its measurement, 0.5 s after the copy");
    CHECK(read_power_cap() == -ENODATA, "live limit expires with it");
    nv_rs_hwmon_unregister_dev(&mock_dev);

    /* the source's deadline before the adapter's bound */
    reset_slot();
    mock_jiffies = 10000;
    sample_live_limits();
    sample_source_dated(9800, 1200);
    CHECK(nv_rs_hwmon_register_dev(&mock_dev, 41) == 0, "register");
    CHECK(read_temp() == 40000, "served");
    mock_set_hwmon_poll_ms(0);
    mock_jiffies += 999;
    CHECK(read_temp() == 40000, "served before the source's deadline");
    CHECK(read_power_cap() == 500000000, "live limit served before the source's deadline");
    mock_jiffies += 1;
    CHECK(read_temp() == -ENODATA, "expires at the source's deadline (1.2 s after its measurement)");
    CHECK(read_power_cap() == -ENODATA, "live limit expires at the source's deadline");
    nv_rs_hwmon_unregister_dev(&mock_dev);
    mock_set_hwmon_poll_ms(500);
}

/* A relink of the GPU's RUSD buffer (or a GSP-RM teardown) starts another
 * session: a dated value read in an earlier one is not served, however
 * fresh, by a passive or rate-limited read either. */
static void test_source_dated_values_of_an_earlier_session_are_dropped(void)
{
    reset_slot();
    mock_jiffies = 10000;
    mock_session = 1;
    sample_live_limits();
    sample_source_dated(9900, 3000);
    CHECK(nv_rs_hwmon_register_dev(&mock_dev, 43) == 0, "register");
    CHECK(read_temp() == 40000, "served in the session it was read in");
    CHECK(read_power_cap() == 500000000, "live limit served in its session");
    mock_set_hwmon_poll_ms(0); /* passive: nothing is read again */
    mock_session = 2;
    CHECK(read_temp() == -ENODATA, "a new session drops the value before its deadline");
    CHECK(read_power_cap() == -ENODATA, "and the live limits");
    mock_session = 1;
    CHECK(read_temp() == -ENODATA, "a dropped value stays dropped");
    nv_rs_hwmon_unregister_dev(&mock_dev);
    mock_set_hwmon_poll_ms(500);
    mock_session = 0;
}

/* The adapter copies the sample 1 s after the provider took it: the
 * values still expire from their measurement and the source's deadline,
 * not from the provider's poll or the copy. */
/* A live limit already past its deadline at the copy replaces nothing: a
 * static cap published before stays; a current measurement still replaces it. */
static void test_an_expired_live_limit_keeps_the_static_cap(void)
{
    reset_slot();
    mock_jiffies = 10000;
    sample_live_limits();
    sample_source_dated(9500, 1200);
    CHECK(nv_rs_hwmon_register_dev(&mock_dev, 46) == 0, "register");
    nv_rs_hwmon_set_limits(46, 250000, 0, 0);
    mock_on_poll = delay_poll_handoff;
    CHECK(read_power_cap() == 250000000, "an expired live cap does not replace the static cap");
    mock_on_poll = NULL;
    sample_live_limits();
    sample_source_dated(mock_jiffies, 3000);
    mock_jiffies += 1000;
    CHECK(read_power_cap() == 500000000, "a current live cap replaces the static cap");
    nv_rs_hwmon_unregister_dev(&mock_dev);
}

static void test_source_dated_values_expire_despite_a_delayed_handoff(void)
{
    reset_slot();
    mock_jiffies = 10000;
    sample_live_limits();
    sample_source_dated(9500, 3000);
    mock_on_poll = delay_poll_handoff;
    CHECK(nv_rs_hwmon_register_dev(&mock_dev, 42) == 0, "register");
    CHECK(read_temp() == 40000, "served after a delayed handoff");
    CHECK(mock_jiffies == 11000, "the handoff took 1 s");
    mock_on_poll = NULL;
    mock_set_hwmon_poll_ms(0);
    mock_jiffies += 499;
    CHECK(read_temp() == 40000, "served up to 2 s after its measurement");
    mock_jiffies += 1;
    CHECK(read_temp() == -ENODATA,
          "expires 2 s after its measurement, not 2 s after the poll began");
    CHECK(read_power_cap() == -ENODATA, "live limit expires with it");
    nv_rs_hwmon_unregister_dev(&mock_dev);

    /* the source's deadline falls inside the adapter's bound */
    reset_slot();
    mock_jiffies = 10000;
    sample_live_limits();
    sample_source_dated(9500, 1800);
    mock_on_poll = delay_poll_handoff;
    CHECK(nv_rs_hwmon_register_dev(&mock_dev, 43) == 0, "register");
    CHECK(read_temp() == 40000, "served after a delayed handoff");
    mock_on_poll = NULL;
    mock_set_hwmon_poll_ms(0);
    mock_jiffies += 299;
    CHECK(read_temp() == 40000, "served before the source's deadline");
    mock_jiffies += 1;
    CHECK(read_temp() == -ENODATA, "expires at the source's deadline whatever the handoff delay");
    nv_rs_hwmon_unregister_dev(&mock_dev);

    /* a deadline already past at the copy is never served */
    reset_slot();
    mock_jiffies = 10000;
    sample_live_limits();
    sample_source_dated(9500, 1200);
    mock_on_poll = delay_poll_handoff;
    CHECK(nv_rs_hwmon_register_dev(&mock_dev, 44) == 0, "register");
    CHECK(read_temp() == -ENODATA, "a sample past its deadline at the copy is not served");
    CHECK(read_power_cap() == -ENODATA, "nor its live limits");
    mock_on_poll = NULL;
    nv_rs_hwmon_unregister_dev(&mock_dev);
    mock_set_hwmon_poll_ms(500);
}

static struct nv_rs_hwmon_slot *slot_of(struct device *dev)
{
    return (struct nv_rs_hwmon_slot *)dev_get_drvdata(dev);
}

static void test_live_limits_expire_and_are_dropped_without_a_provider(void)
{
    reset_slot();
    sample_live_limits();
    CHECK(nv_rs_hwmon_register_dev(&mock_dev, 18) == 0, "register");
    CHECK(read_power_cap() == 500000000, "live power_cap from the poll");
    /* passive: no further poll, so the live cap ages out */
    mock_set_hwmon_poll_ms(0);
    mock_jiffies += 2001;
    CHECK(read_power_cap() == -ENODATA, "live power_cap expires with the live age bound");
    mock_set_hwmon_poll_ms(500);
    mock_jiffies += 1000;
    CHECK(read_power_cap() == 500000000, "live power_cap served again after a poll");
    mock_poll_rc = -ENODEV;
    mock_jiffies += 1000;
    CHECK(read_power_cap() == -ENODATA, "provider gone: live power_cap dropped");
    mock_poll_rc = 0;
    mock_jiffies += 1000;
    CHECK(read_power_cap() == 500000000, "provider back: live power_cap served");
    mock_poll_rc = -5;
    mock_jiffies += 1000;
    CHECK(read_power_cap() == -ENODATA, "failed poll: live power_cap dropped");
    nv_rs_hwmon_unregister_dev(&mock_dev);

    /* static limits are kept across -ENODEV */
    reset_slot();
    CHECK(nv_rs_hwmon_register_dev(&mock_dev, 19) == 0, "register static");
    nv_rs_hwmon_set_limits(19, 250000, 90, 100);
    mock_poll_rc = -ENODEV;
    mock_jiffies += 5000;
    CHECK(read_power_cap() == 250000000, "static power_cap survives -ENODEV and age");
    CHECK(read_temp_max() == 90000, "static temp_max survives -ENODEV and age");
    nv_rs_hwmon_unregister_dev(&mock_dev);
}

/* A limit published statically (an accepted 0x2080_e61e cap through
 * nv_rs_hwmon_set_limits) on a live-limits provider's slot is not one the
 * provider measured: it has no live age bound and stays when the provider
 * goes away; the limits the provider measured keep both. */
static void test_static_limits_on_a_live_limits_slot_keep_no_age_bound(void)
{
    reset_slot();
    sample_live_limits();
    CHECK(nv_rs_hwmon_register_dev(&mock_dev, 20) == 0, "register");
    CHECK(read_power_cap() == 500000000, "live power_cap from the poll");
    nv_rs_hwmon_set_limits(20, 250000, 90, 0);
    mock_set_hwmon_poll_ms(0);
    mock_jiffies += 2001;
    CHECK(read_power_cap() == 250000000, "static power_cap on a live-limits slot does not expire");
    CHECK(read_temp_max() == 90000, "static temp_max on a live-limits slot does not expire");
    mock_set_hwmon_poll_ms(500);
    mock_jiffies += 1000;
    CHECK(read_power_cap() == 500000000, "the provider's next measurement replaces the static cap");
    mock_poll_rc = -ENODEV;
    mock_jiffies += 1000;
    CHECK(read_power_cap() == -ENODATA, "provider gone: the cap it measured is dropped");
    CHECK(read_temp_max() == 90000, "provider gone: the static temp_max stays");
    mock_poll_rc = 0;
    nv_rs_hwmon_unregister_dev(&mock_dev);
}

static void test_live_limits_provider_is_observed_between_reads(void)
{
    struct nv_rs_hwmon_slot *slot;
    int calls;

    reset_slot();
    sample_live_limits();
    CHECK(nv_rs_hwmon_register_dev(&mock_dev, 20) == 0, "register");
    slot = slot_of(&mock_dev);
    CHECK(read_temp() == 40000, "first read polls");
    CHECK(slot->observe_work.pending && slot->observe_work.delay == msecs_to_jiffies(500),
          "live-limits provider arms the observer at the poll interval");
    calls = mock_poll_calls;
    mock_jiffies += 500;
    mock_run_delayed_work(&slot->observe_work);
    CHECK(mock_poll_calls == calls + 1, "observer polls without a reader");
    CHECK(slot->observe_work.pending, "observer re-arms while the provider is live");
    mock_poll_rc = -ENODEV;
    mock_jiffies += 500;
    mock_run_delayed_work(&slot->observe_work);
    CHECK(!slot->observe_work.pending && !slot->observing, "observer stops without a provider");
    nv_rs_hwmon_unregister_dev(&mock_dev);

    /* a poll interval above the RUSD age bound does not slow the observer */
    reset_slot();
    sample_live_limits();
    mock_set_hwmon_poll_ms(5000);
    CHECK(nv_rs_hwmon_register_dev(&mock_dev, 23) == 0, "register slow");
    slot = slot_of(&mock_dev);
    CHECK(read_temp() == 40000, "first read polls (slow interval)");
    CHECK(slot->observe_work.pending &&
              slot->observe_work.delay == msecs_to_jiffies(NV_RS_HWMON_OBSERVE_MAX_MS),
          "observer period is capped below the age bound");
    calls = mock_poll_calls;
    mock_jiffies += NV_RS_HWMON_OBSERVE_MAX_MS;
    mock_run_delayed_work(&slot->observe_work);
    CHECK(mock_poll_calls == calls + 1, "observer polls at its own period, not hwmon_poll_ms");
    CHECK(read_temp() == 40000, "slow-interval reader is served from the observer's poll");
    nv_rs_hwmon_unregister_dev(&mock_dev);

    /* a static provider is never observed */
    reset_slot();
    CHECK(nv_rs_hwmon_register_dev(&mock_dev, 21) == 0, "register static");
    CHECK(read_temp() == 40000, "static provider read");
    CHECK(!slot_of(&mock_dev)->observe_work.pending, "static provider not observed");
    nv_rs_hwmon_unregister_dev(&mock_dev);

    /* unregister cancels a pending observer */
    reset_slot();
    sample_live_limits();
    CHECK(nv_rs_hwmon_register_dev(&mock_dev, 22) == 0, "register again");
    slot = slot_of(&mock_dev);
    CHECK(read_temp() == 40000, "read arms");
    nv_rs_hwmon_unregister_dev(&mock_dev);
    CHECK(!slot->observe_work.pending, "unregister cancels the observer");
}

/* A read that finds the live limits expired stops serving them but keeps
 * the provider live: its observer keeps polling, even when it runs before
 * its period while the read path's refresh is rate-limited, and the next
 * observer poll serves the limits again. Only a failed poll or a missing
 * provider ends the provider state. */
static void test_expired_live_limits_keep_the_provider_observed(void)
{
    struct nv_rs_hwmon_slot *slot;
    int calls;

    reset_slot();
    mock_set_hwmon_poll_ms(5000);
    mock_jiffies = 10000;
    sample_live_limits();
    sample_source_dated(8400, 3000);
    CHECK(nv_rs_hwmon_register_dev(&mock_dev, 45) == 0, "register");
    slot = slot_of(&mock_dev);
    CHECK(read_power_cap() == 500000000, "a cap measured 1.6 s before the poll is served");
    CHECK(slot->observe_work.pending, "observer armed");
    calls = mock_poll_calls;
    mock_jiffies += 400;
    CHECK(read_power_cap() == -ENODATA, "the cap expires 2 s after its measurement");
    CHECK(mock_poll_calls == calls, "the read's refresh is rate-limited");
    CHECK(slot->limits_live, "expiry keeps the provider live");
    CHECK(read_power_cap() == -ENODATA, "the expired cap stays invalid");
    /* the observer runs early: rate-limited, it still re-arms */
    mock_run_delayed_work(&slot->observe_work);
    CHECK(mock_poll_calls == calls, "an early observer run does not poll");
    CHECK(slot->observe_work.pending && slot->observing, "the observer re-arms after the expiry");
    /* its next period polls a fresh measurement */
    sample_source_dated(10450, 3000);
    mock_jiffies += 100;
    mock_run_delayed_work(&slot->observe_work);
    CHECK(mock_poll_calls == calls + 1, "the observer polls at its period");
    CHECK(read_power_cap() == 500000000, "the next observer poll serves the cap again");
    /* a failed poll still ends the provider state */
    mock_poll_rc = -5;
    mock_jiffies += 500;
    mock_run_delayed_work(&slot->observe_work);
    CHECK(!slot->limits_live && !slot->observing, "a failed poll ends the provider state");
    CHECK(read_power_cap() == -ENODATA, "no cap after the failed poll");
    nv_rs_hwmon_unregister_dev(&mock_dev);
    mock_set_hwmon_poll_ms(500);
}

static void test_long_poll_interval_honors_request_and_exposes_expiry(void)
{
    reset_slot();
    mock_set_hwmon_poll_ms(60000);
    CHECK(nv_rs_hwmon_register_dev(&mock_dev, 18) == 0, "register");
    mock_jiffies += 61000;
    CHECK(read_temp() == 40000, "baseline acquisition after the cold-start window");
    CHECK(mock_poll_calls == 1, "one poll");
    mock_jiffies += 3000;
    CHECK(read_temp() == -ENODATA, "expired cache reports -ENODATA inside a long window");
    CHECK(mock_poll_calls == 1, "requested minimum interval is honored, not clamped");
    mock_jiffies += 58000;
    CHECK(read_temp() == 40000, "next eligible poll refreshes");
    CHECK(mock_poll_calls == 2, "poll advanced after the configured window");
    nv_rs_hwmon_unregister_dev(&mock_dev);
    mock_set_hwmon_poll_ms(500);
}

static void test_intermediate_poll_interval_returns_enodata_then_recovers(void)
{
    reset_slot();
    mock_set_hwmon_poll_ms(1000);
    CHECK(nv_rs_hwmon_register_dev(&mock_dev, 19) == 0, "register");
    mock_jiffies += 1000;
    CHECK(read_temp() == 40000, "acquisition");
    mock_jiffies += 500;
    CHECK(read_temp() == 40000, "fresh inside the interval and the age bound");
    CHECK(mock_poll_calls == 1, "no poll inside the requested window");
    mock_jiffies += 2000;
    CHECK(read_temp() == 40000, "expiry triggers a poll at the next eligible read");
    CHECK(mock_poll_calls == 2, "poll advanced exactly once");
    nv_rs_hwmon_unregister_dev(&mock_dev);
    mock_set_hwmon_poll_ms(500);
}

static void test_default_interval_never_starves_a_healthy_provider(void)
{
    reset_slot();
    CHECK(nv_rs_hwmon_register_dev(&mock_dev, 19) == 0, "register");
    mock_jiffies += 1000;
    CHECK(read_temp() == 40000, "first acquisition");
    CHECK(mock_poll_calls == 1, "one poll so far");
    mock_jiffies += 400;
    CHECK(read_temp() == 40000, "reading inside the poll window stays valid");
    CHECK(mock_poll_calls == 1, "no poll inside the rate-limit window");
    mock_jiffies += 200;
    CHECK(read_temp() == 40000, "next window re-polls and stays fresh");
    CHECK(mock_poll_calls == 2, "poll advanced exactly once");
    nv_rs_hwmon_unregister_dev(&mock_dev);
}

static void test_cold_start_acquires_immediately(void)
{
    reset_slot();
    mock_jiffies = 100; /* before the poll interval elapses since boot */
    CHECK(nv_rs_hwmon_register_dev(&mock_dev, 20) == 0, "register");
    CHECK(read_temp() == 40000, "first read acquires immediately, no sentinel throttle");
    CHECK(mock_poll_calls == 1, "exactly one poll");
    CHECK(read_temp() == 40000, "fresh reading served");
    CHECK(mock_poll_calls == 1, "no second poll inside the window");
    nv_rs_hwmon_unregister_dev(&mock_dev);
}

static void test_stale_and_dormant_channels_never_serve_beyond_the_bound(void)
{
    struct nv_rs_hwmon_sample m;

    reset_slot();
    mock_set_hwmon_poll_ms(0);
    CHECK(nv_rs_hwmon_register_dev(&mock_dev, 20) == 0, "register");
    memset(&m, 0, sizeof(m));
    m.temp_mc = 40000;
    m.valid_mask = NV_RS_HWMON_VALID_TEMP;
    nv_rs_hwmon_update_sample(20, &m);
    mock_jiffies += 100;
    CHECK(read_temp() == 40000, "fresh reading");
    mock_jiffies += 4000;
    CHECK(read_temp() == -ENODATA, "observed expiry invalidates the channel");
    mock_jiffies += 9223372036854775808UL; /* a huge dormant offset */
    CHECK(read_temp() == -ENODATA, "cleared channel cannot revive after a dormant period");
    nv_rs_hwmon_update_sample(20, &m);
    CHECK(read_temp() == 40000, "a new publication restores the channel");
    nv_rs_hwmon_unregister_dev(&mock_dev);
    mock_set_hwmon_poll_ms(500);
}

static long drain_read_rc;
static u32 drain_seen_gpu_id;

static void drain_probe_callback(void)
{
    const struct nv_rs_hwmon_slot *slot = dev_get_drvdata(&mock_dev);
    struct nv_rs_hwmon_sample m;

    drain_seen_gpu_id = slot ? READ_ONCE(slot->gpu_id) : 0;
    /* Concurrent sysfs read during hwmon_device_unregister() must skip polling. */
    drain_read_rc = read_temp();
    /* Concurrent mirror publication must also ignore removing slots. */
    memset(&m, 0, sizeof(m));
    m.temp_mc = 45000;
    m.valid_mask = NV_RS_HWMON_VALID_TEMP;
    nv_rs_hwmon_update_sample(21, &m);
}

static void test_unregister_drain_skips_poll_and_keeps_gpu_id(void)
{
    const struct nv_rs_hwmon_slot *slot;

    reset_slot();
    CHECK(nv_rs_hwmon_register_dev(&mock_dev, 21) == 0, "register drain slot");
    slot = dev_get_drvdata(&mock_dev);
    drain_read_rc = 0;
    drain_seen_gpu_id = 0;
    mock_on_unregister = drain_probe_callback;
    nv_rs_hwmon_unregister_dev(&mock_dev);
    mock_on_unregister = NULL;

    CHECK(drain_seen_gpu_id == 21, "gpu_id stays non-zero until hwmon_device_unregister finishes");
    CHECK(mock_poll_calls == 0, "in-flight read during unregister does not poll");
    CHECK(drain_read_rc == -ENODATA, "removing slot read returns -ENODATA without stale data");
    CHECK(slot->gpu_id == 0 && !slot->in_use, "slot released cleanly after unregister drain");
}

static void mark_removing_during_poll(void)
{
    struct nv_rs_hwmon_slot *slot = dev_get_drvdata(&mock_dev);

    if (slot)
        WRITE_ONCE(slot->removing, true);
}

static void test_removal_during_failing_poll_returns_enodata(void)
{
    struct nv_rs_hwmon_slot *slot;

    reset_slot();
    CHECK(nv_rs_hwmon_register_dev(&mock_dev, 22) == 0, "register mid-poll slot");
    slot = dev_get_drvdata(&mock_dev);
    mock_jiffies += 1000;
    CHECK(read_temp() == 40000, "initial cached reading valid");

    mock_jiffies += 600;
    mock_poll_rc = -5;
    mock_on_poll = mark_removing_during_poll;
    CHECK(read_temp() == -ENODATA, "failing poll during removal returns -ENODATA");
    mock_on_poll = NULL;
    CHECK((atomic_read(&slot->valid_mask) & NV_RS_HWMON_VALID_TEMP) == 0,
          "failing poll during removal invalidates valid_mask");
    WRITE_ONCE(slot->removing, false);
    nv_rs_hwmon_unregister_dev(&mock_dev);
}

struct mock_custom_ctx {
    u32 expected_magic;
    int rc;
    int calls;
    u32 gpc_mhz;
    int publish_mirror_gpc;
    int mark_removing;
    struct nv_rs_hwmon_slot *slot;
};

static int mock_custom_poll_fn(void *cookie, struct nv_rs_hwmon_sample *out)
{
    struct mock_custom_ctx *ctx = (struct mock_custom_ctx *)cookie;

    assert(ctx && ctx->expected_magic == 0x564f4c54U);
    assert(mock_rmapi_lock_depth == 0);
    ctx->calls++;
    if (ctx->mark_removing && ctx->slot)
        WRITE_ONCE(ctx->slot->removing, true);
    if (ctx->publish_mirror_gpc) {
        struct nv_rs_hwmon_sample m;
        memset(&m, 0, sizeof(m));
        m.gpc_mhz = 905;
        m.valid_mask = NV_RS_HWMON_VALID_GPC_CLK;
        nv_rs_hwmon_update_sample(23, &m);
    }
    if (ctx->rc != 0)
        return ctx->rc;
    memset(out, 0, sizeof(*out));
    out->gpc_mhz = ctx->gpc_mhz;
    out->temp_max_mc = 95000;
    out->temp_crit_mc = 105000;
    out->power_cap_uw = 15000000ULL;
    out->valid_mask = NV_RS_HWMON_VALID_GPC_CLK |
                      NV_RS_HWMON_VALID_TEMP_MAX |
                      NV_RS_HWMON_VALID_TEMP_CRIT |
                      NV_RS_HWMON_VALID_POWER_CAP;
    return 0;
}

static long read_gpc_clock_mhz(void)
{
    char buf[64];
    ssize_t rc = gpc_clock_mhz_show(&mock_dev, &dev_attr_gpc_clock_mhz, buf);
    long v = 0;
    int i = 0;

    if (rc < 0)
        return (long)rc;
    while (buf[i] >= '0' && buf[i] <= '9') {
        v = v * 10 + (buf[i] - '0');
        i++;
    }
    return v;
}

static void test_custom_poll_callback_live_gpc_clock(void)
{
    struct mock_custom_ctx ctx;
    struct nv_rs_hwmon_slot *slot;
    struct nv_rs_hwmon_sample m;

    reset_slot();
    memset(&ctx, 0, sizeof(ctx));
    ctx.expected_magic = 0x564f4c54U;
    ctx.rc = 0;
    ctx.gpc_mhz = 675;

    CHECK(nv_rs_hwmon_register_dev_poll(&mock_dev, 23, mock_custom_poll_fn, &ctx) == 0,
          "register_dev_poll with custom callback");
    slot = dev_get_drvdata(&mock_dev);
    ctx.slot = slot;
    CHECK(slot && slot->poll_fn == mock_custom_poll_fn && slot->poll_cookie == &ctx,
          "slot stores poll_fn and poll_cookie before sysfs reads");

    mock_jiffies += 1000;
    CHECK(read_gpc_clock_mhz() == 675, "custom poll_fn serves live gpc_clock_mhz");
    CHECK(mock_rmapi_lock_calls == 0 && mock_poll_calls == 0,
          "custom poll_fn bypasses rmapi_node_lock and ga10x poll");
    CHECK(read_temp_max() == 95000, "custom poll_fn populates temp_max");
    CHECK(read_temp_crit() == 105000, "custom poll_fn populates temp_crit");
    CHECK(read_power_cap() == 15000000, "custom poll_fn populates power_cap");
    CHECK(read_temp() == -ENODATA, "unpopulated live temp channel stays -ENODATA");
    CHECK(ctx.calls == 1, "one custom poll inside rate-limit window");

    /* Rate-limit skips second poll within 500 ms, then updates on next window. */
    mock_jiffies += 200;
    ctx.gpc_mhz = 1377;
    CHECK(read_gpc_clock_mhz() == 675 && ctx.calls == 1, "cached inside rate-limit window");
    mock_jiffies += 400;
    CHECK(read_gpc_clock_mhz() == 1377 && ctx.calls == 2, "refreshes after rate-limit window");

    /* -ENODATA invalidates gpc_clock_mhz while preserving static limits. */
    mock_jiffies += 600;
    ctx.rc = -ENODATA;
    CHECK(read_gpc_clock_mhz() == -ENODATA, "-ENODATA invalidates live gpc_clock_mhz");
    CHECK(read_temp_max() == 95000 && read_power_cap() == 15000000,
          "static limits preserved across -ENODATA");

    /* -ENODEV preserves recent mirror publication within its age bound. */
    memset(&m, 0, sizeof(m));
    m.gpc_mhz = 828;
    m.valid_mask = NV_RS_HWMON_VALID_GPC_CLK;
    nv_rs_hwmon_update_sample(23, &m);
    mock_jiffies += 600;
    ctx.rc = -ENODEV;
    CHECK(read_gpc_clock_mhz() == 828, "-ENODEV retains recent mirror sample");

    /* Concurrent same-jiffy mirror publication beats failing custom poll. */
    mock_jiffies += 600;
    ctx.rc = -5;
    ctx.publish_mirror_gpc = 1;
    CHECK(read_gpc_clock_mhz() == 905, "same-jiffy mirror beats failing custom poll");
    ctx.publish_mirror_gpc = 0;

    /* Removal during failing custom poll invalidates live mask and returns -ENODATA. */
    mock_jiffies += 600;
    ctx.rc = -5;
    ctx.mark_removing = 1;
    CHECK(read_gpc_clock_mhz() == -ENODATA, "removal during failing custom poll returns -ENODATA");
    CHECK((atomic_read(&slot->valid_mask) & NV_RS_HWMON_VALID_GPC_CLK) == 0,
          "removal during failing custom poll invalidates valid_mask");
    ctx.mark_removing = 0;
    WRITE_ONCE(slot->removing, false);

    nv_rs_hwmon_unregister_dev(&mock_dev);
    CHECK(slot->poll_fn == NULL && slot->poll_cookie == NULL && !slot->in_use,
          "unregister drains poll_lock and clears poll_fn/poll_cookie before freeing slot");
}

static long read_temp_ch(int channel)
{
    long v = -999999;
    int rc = nv_rs_hwmon_read(&mock_dev, hwmon_temp, hwmon_temp_input, channel, &v);
    return rc ? rc : v;
}

static void test_hotspot_and_vram_temp_channels(void)
{
    const char *label = NULL;
    long v = 0;
    struct nv_rs_hwmon_sample m;

    CHECK(sizeof(struct nv_rs_hwmon_sample) == 128, "nv_rs_hwmon_sample is 128 bytes");
    CHECK(nv_rs_hwmon_is_visible(NULL, hwmon_temp, hwmon_temp_input, 1) == 0444,
          "temp2_input is visible");
    CHECK(nv_rs_hwmon_is_visible(NULL, hwmon_temp, hwmon_temp_label, 1) == 0444,
          "temp2_label is visible");
    CHECK(nv_rs_hwmon_is_visible(NULL, hwmon_temp, hwmon_temp_max, 1) == 0,
          "temp2_max stays hidden");
    CHECK(nv_rs_hwmon_is_visible(NULL, hwmon_temp, hwmon_temp_input, 2) == 0444,
          "temp3_input is visible");
    CHECK(nv_rs_hwmon_is_visible(NULL, hwmon_temp, hwmon_temp_label, 2) == 0444,
          "temp3_label is visible");
    CHECK(nv_rs_hwmon_is_visible(NULL, hwmon_temp, hwmon_temp_input, 3) == 0,
          "temp4_input stays hidden");
    CHECK(nv_rs_hwmon_is_visible(NULL, hwmon_power, hwmon_power_average, 1) == 0,
          "power2 stays hidden");

    reset_slot();
    CHECK(nv_rs_hwmon_register_dev(&mock_dev, 31) == 0, "register hotspot/mem slot");
    CHECK(nv_rs_hwmon_read_string(&mock_dev, hwmon_temp, hwmon_temp_label, 1, &label) == 0 &&
          strcmp(label, "hotspot") == 0,
          "temp2_label is hotspot");
    CHECK(nv_rs_hwmon_read_string(&mock_dev, hwmon_temp, hwmon_temp_label, 2, &label) == 0 &&
          strcmp(label, "mem") == 0,
          "temp3_label is mem");
    CHECK(nv_rs_hwmon_read_string(&mock_dev, hwmon_temp, hwmon_temp_label, 3, &label) == -EOPNOTSUPP,
          "temp4_label refused");

    /* Single poll serves edge, hotspot, and VRAM junction together. */
    mock_sample.temp_mc = 64500;
    mock_sample.temp_hotspot_mc = 79250;
    mock_sample.temp_mem_mc = 86000;
    mock_sample.valid_mask = NV_RS_HWMON_VALID_TEMP |
                             NV_RS_HWMON_VALID_TEMP_HOTSPOT |
                             NV_RS_HWMON_VALID_TEMP_MEM;
    mock_poll_rc = 0;
    CHECK(read_temp_ch(0) == 64500, "temp1_input serves edge temp");
    CHECK(read_temp_ch(1) == 79250, "temp2_input serves hotspot temp");
    CHECK(read_temp_ch(2) == 86000, "temp3_input serves mem junction temp");
    CHECK(mock_poll_calls == 1, "all three temp channels served from one poll");
    CHECK(nv_rs_hwmon_read(&mock_dev, hwmon_temp, hwmon_temp_max, 1, &v) == -EOPNOTSUPP,
          "temp2_max read returns -EOPNOTSUPP");
    CHECK(nv_rs_hwmon_read(&mock_dev, hwmon_temp, hwmon_temp_input, 3, &v) == -EINVAL,
          "temp4_input read returns -EINVAL");

    /* Partial poll without VRAM channel invalidates temp3 while keeping edge/hotspot. */
    mock_jiffies += 600;
    mock_sample.temp_mc = 66000;
    mock_sample.temp_hotspot_mc = 81000;
    mock_sample.valid_mask = NV_RS_HWMON_VALID_TEMP | NV_RS_HWMON_VALID_TEMP_HOTSPOT;
    CHECK(read_temp_ch(0) == 66000, "edge updates on partial poll");
    CHECK(read_temp_ch(1) == 81000, "hotspot updates on partial poll");
    CHECK(read_temp_ch(2) == -ENODATA, "absent mem sensor returns -ENODATA");

    /* Passive mirror mode (hwmon_poll_ms=0): temp2 and temp3 expire independently. */
    mock_set_hwmon_poll_ms(0);
    memset(&m, 0, sizeof(m));
    m.temp_hotspot_mc = 77000;
    m.valid_mask = NV_RS_HWMON_VALID_TEMP_HOTSPOT;
    nv_rs_hwmon_update_sample(31, &m);
    mock_jiffies += 1500;
    memset(&m, 0, sizeof(m));
    m.temp_mem_mc = 84000;
    m.valid_mask = NV_RS_HWMON_VALID_TEMP_MEM;
    nv_rs_hwmon_update_sample(31, &m);
    mock_jiffies += 1000; /* hotspot age=2500ms (expired), mem age=1000ms (fresh) */
    CHECK(read_temp_ch(1) == -ENODATA, "expired mirror hotspot returns -ENODATA");
    CHECK(read_temp_ch(2) == 84000, "fresher mirror mem remains valid");

    nv_rs_hwmon_unregister_dev(&mock_dev);
}

static void test_12vhpwr_pin_and_pmgr_rail_channels(void)
{
    const char *label = NULL;
    long v = 0;
    struct nv_rs_hwmon_sample m;
    struct kernel_param kp = { .arg = &hwmon_12vhpwr_pins };

    /* 1. Default mode 0 hides curr1..6 and in1..6 while keeping in0 visible. */
    mock_set_hwmon_12vhpwr_pins(0);
    CHECK(nv_rs_hwmon_12vhpwr_pins() == 0, "default hwmon_12vhpwr_pins is 0");
    CHECK(nv_rs_hwmon_is_visible(NULL, hwmon_in, hwmon_in_input, 0) == 0444,
          "in0_input remains visible when hwmon_12vhpwr_pins=0");
    CHECK(nv_rs_hwmon_is_visible(NULL, hwmon_in, hwmon_in_input, 1) == 0,
          "in1_input hidden when hwmon_12vhpwr_pins=0");
    CHECK(nv_rs_hwmon_is_visible(NULL, hwmon_curr, hwmon_curr_input, 0) == 0,
          "curr1_input hidden when hwmon_12vhpwr_pins=0");

    /* 2. Parameter setter validates 0..=2 and rejects out-of-range values. */
    CHECK(nv_rs_hwmon_12vhpwr_pins_set("3", &kp) == -EINVAL,
          "hwmon_12vhpwr_pins rejects value > 2");
    CHECK(nv_rs_hwmon_12vhpwr_pins_set("1", &kp) == 0 && nv_rs_hwmon_12vhpwr_pins() == 1,
          "hwmon_12vhpwr_pins accepts 1");
    CHECK(nv_rs_hwmon_is_visible(NULL, hwmon_curr, hwmon_curr_input, 0) == 0444 &&
          nv_rs_hwmon_is_visible(NULL, hwmon_curr, hwmon_curr_label, 5) == 0444 &&
          nv_rs_hwmon_is_visible(NULL, hwmon_curr, hwmon_curr_crit, 5) == 0444 &&
          nv_rs_hwmon_is_visible(NULL, hwmon_curr, hwmon_curr_input, 6) == 0,
          "curr1..6 visible and curr7 hidden when hwmon_12vhpwr_pins=1");
    CHECK(nv_rs_hwmon_is_visible(NULL, hwmon_in, hwmon_in_input, 1) == 0444 &&
          nv_rs_hwmon_is_visible(NULL, hwmon_in, hwmon_in_label, 6) == 0444 &&
          nv_rs_hwmon_is_visible(NULL, hwmon_in, hwmon_in_input, 7) == 0,
          "in1..6 visible and in7 hidden when hwmon_12vhpwr_pins=1");

    /* 3. 12V-2x6 per-pin telemetry: labels, crit=9500 mA, readings, and guard alert. */
    reset_slot();
    mock_pin_guard_warns = 0;
    CHECK(nv_rs_hwmon_register_dev(&mock_dev, 32) == 0, "register 12vhpwr slot");
    CHECK(nv_rs_hwmon_bound_pin_source(32) == NV_RS_HWMON_PIN_SRC_NONE,
          "unbound slot reports PIN_SRC_NONE");
    CHECK(nv_rs_hwmon_read_string(&mock_dev, hwmon_curr, hwmon_curr_label, 0, &label) == 0 &&
          strcmp(label, "pwr_ch1") == 0,
          "generic label before first sample");

    memset(&mock_sample, 0, sizeof(mock_sample));
    mock_sample.valid_mask = NV_RS_HWMON_VALID_TEMP | NV_RS_HWMON_VALID_PIN_TELEMETRY;
    mock_sample.temp_mc = 55000;
    mock_sample.pin_valid_mask = 0x3f;
    mock_sample.pin_source = NV_RS_HWMON_PIN_SRC_12VHPWR;
    mock_sample.pin_guard_flags = NV_RS_HWMON_PIN_GUARD_OVERCURRENT | NV_RS_HWMON_PIN_GUARD_IMBALANCE;
    mock_sample.curr_pin_ma[0] = 9650;
    mock_sample.in_pin_mv[0] = 12040;
    mock_sample.curr_pin_ma[5] = 5800;
    mock_sample.in_pin_mv[5] = 12110;
    mock_jiffies += 1000;

    CHECK(nv_rs_hwmon_read(&mock_dev, hwmon_curr, hwmon_curr_input, 0, &v) == 0 && v == 9650,
          "curr1_input reports pin1 mA");
    CHECK(nv_rs_hwmon_read(&mock_dev, hwmon_in, hwmon_in_input, 1, &v) == 0 && v == 12040,
          "in1_input reports pin1 mV");
    CHECK(nv_rs_hwmon_read(&mock_dev, hwmon_curr, hwmon_curr_input, 5, &v) == 0 && v == 5800,
          "curr6_input reports pin6 mA");
    CHECK(nv_rs_hwmon_read(&mock_dev, hwmon_in, hwmon_in_input, 6, &v) == 0 && v == 12110,
          "in6_input reports pin6 mV");
    CHECK(nv_rs_hwmon_read(&mock_dev, hwmon_curr, hwmon_curr_crit, 0, &v) == 0 &&
          v == NV_RS_HWMON_12VHPWR_CRIT_MA,
          "curr1_crit reports 9500 mA for 12VHPWR source");
    CHECK(nv_rs_hwmon_read_string(&mock_dev, hwmon_curr, hwmon_curr_label, 0, &label) == 0 &&
          strcmp(label, "12vhpwr_pin1") == 0,
          "curr1_label switches to 12vhpwr_pin1");
    CHECK(nv_rs_hwmon_read_string(&mock_dev, hwmon_in, hwmon_in_label, 6, &label) == 0 &&
          strcmp(label, "12vhpwr_pin6") == 0,
          "in6_label switches to 12vhpwr_pin6");
    CHECK(mock_pin_guard_warns == 1, "12VHPWR guard alert logged on overcurrent/imbalance");

    /* 3b. Source immutability: once bound to 12VHPWR connector pins, PMGR rail mirrors
     *     cannot flip the same registered slot's labels or readings to PMGR rails. */
    memset(&m, 0, sizeof(m));
    m.valid_mask = NV_RS_HWMON_VALID_PIN_TELEMETRY;
    m.pin_valid_mask = 0x03;
    m.pin_source = NV_RS_HWMON_PIN_SRC_PMGR_RAIL;
    m.curr_pin_ma[0] = 3210;
    m.in_pin_mv[0] = 12288;
    m.curr_pin_ma[1] = 49096;
    m.in_pin_mv[1] = 750;
    nv_rs_hwmon_update_sample(32, &m);
    CHECK(nv_rs_hwmon_read_string(&mock_dev, hwmon_curr, hwmon_curr_label, 0, &label) == 0 &&
          strcmp(label, "12vhpwr_pin1") == 0,
          "12VHPWR-bound slot rejects PMGR rail source flip");
    CHECK(nv_rs_hwmon_bound_pin_source(32) == NV_RS_HWMON_PIN_SRC_12VHPWR,
          "bound pin source stays 12VHPWR");
    CHECK(nv_rs_hwmon_read(&mock_dev, hwmon_curr, hwmon_curr_input, 0, &v) == 0 && v == 9650,
          "12VHPWR-bound slot keeps connector pin reading intact");

    /* 4. PMGR multi-rail source on a separate GPU registration: pwr_railN labels, absent -ENODATA, crit -ENODATA. */
    nv_rs_hwmon_unregister_dev(&mock_dev);
    CHECK(nv_rs_hwmon_register_dev(&mock_dev, 32) == 0, "re-register slot for PMGR rails");
    CHECK(nv_rs_hwmon_bound_pin_source(32) == NV_RS_HWMON_PIN_SRC_NONE,
          "re-registered slot resets bound pin source");
    mock_set_hwmon_poll_ms(0); /* passive mirror only */
    CHECK(nv_rs_hwmon_poll_ms() == 0, "hwmon_poll_ms accessor reflects passive mode");
    nv_rs_hwmon_update_sample(32, &m);
    CHECK(nv_rs_hwmon_bound_pin_source(32) == NV_RS_HWMON_PIN_SRC_PMGR_RAIL,
          "PMGR mirror binds pin source to PMGR_RAIL");
    CHECK(nv_rs_hwmon_read(&mock_dev, hwmon_curr, hwmon_curr_input, 0, &v) == 0 && v == 3210,
          "PMGR rail1 current served");
    CHECK(nv_rs_hwmon_read(&mock_dev, hwmon_in, hwmon_in_input, 2, &v) == 0 && v == 750,
          "PMGR rail2 voltage served");
    CHECK(nv_rs_hwmon_read(&mock_dev, hwmon_curr, hwmon_curr_input, 2, &v) == -ENODATA,
          "unpopulated rail3 returns -ENODATA");
    CHECK(nv_rs_hwmon_read(&mock_dev, hwmon_curr, hwmon_curr_crit, 0, &v) == -ENODATA,
          "curr1_crit returns -ENODATA for heterogeneous PMGR rails");
    CHECK(nv_rs_hwmon_read_string(&mock_dev, hwmon_curr, hwmon_curr_label, 1, &label) == 0 &&
          strcmp(label, "pwr_rail2") == 0,
          "PMGR rail2 label is pwr_rail2");

    /* 4b. Incremental PMGR subset mirror: updating rail3 preserves still-fresh rail1/rail2
     *     while expiring each rail against its own acquisition timestamp. */
    {
        struct nv_rs_hwmon_sample sub;
        memset(&sub, 0, sizeof(sub));
        sub.valid_mask = NV_RS_HWMON_VALID_PIN_TELEMETRY;
        sub.pin_valid_mask = 0x04;
        sub.pin_source = NV_RS_HWMON_PIN_SRC_PMGR_RAIL;
        sub.curr_pin_ma[2] = 7777;
        sub.in_pin_mv[2] = 12050;
        mock_jiffies += 1000;
        nv_rs_hwmon_update_sample(32, &sub);
        CHECK(nv_rs_hwmon_read(&mock_dev, hwmon_curr, hwmon_curr_input, 0, &v) == 0 && v == 3210,
              "partial PMGR mirror preserves still-fresh rail1");
        CHECK(nv_rs_hwmon_read(&mock_dev, hwmon_curr, hwmon_curr_input, 2, &v) == 0 && v == 7777,
              "partial PMGR mirror adds rail3");
        mock_jiffies += 1200; /* rail1/rail2 age=2200ms (expired), rail3 age=1200ms (fresh) */
        CHECK(nv_rs_hwmon_read(&mock_dev, hwmon_curr, hwmon_curr_input, 0, &v) == -ENODATA,
              "rail1 expires on its own timestamp while rail3 stays fresh");
        CHECK(nv_rs_hwmon_read(&mock_dev, hwmon_curr, hwmon_curr_input, 2, &v) == 0 && v == 7777,
              "rail3 stays fresh after earlier rails expire");
    }

    /* 5. TTL expiry invalidates pin channels cleanly. */
    mock_jiffies += 2500;
    CHECK(nv_rs_hwmon_read(&mock_dev, hwmon_curr, hwmon_curr_input, 0, &v) == -ENODATA,
          "expired pin telemetry returns -ENODATA");

    /* 6. Independent 2 s pin TTL persists at 1500 ms even with hwmon_poll_ms=100 (-ENODEV),
     *    expires after 2000 ms, and still invalidates immediately on acquisition error (-EIO). */
    mock_set_hwmon_poll_ms(100);
    mock_poll_rc = -ENODEV;
    nv_rs_hwmon_update_sample(32, &m);
    mock_jiffies += 1500;
    CHECK(nv_rs_hwmon_read(&mock_dev, hwmon_curr, hwmon_curr_input, 0, &v) == 0 && v == 3210,
          "pin telemetry uses independent 2s TTL at 1500ms under hwmon_poll_ms=100");
    mock_jiffies += 501;
    CHECK(nv_rs_hwmon_read(&mock_dev, hwmon_curr, hwmon_curr_input, 0, &v) == -ENODATA,
          "pin telemetry expires past 2000ms under hwmon_poll_ms=100");
    nv_rs_hwmon_update_sample(32, &m);
    mock_poll_rc = -5;
    mock_jiffies += 200;
    CHECK(nv_rs_hwmon_read(&mock_dev, hwmon_curr, hwmon_curr_input, 0, &v) == -ENODATA,
          "acquisition error invalidates pin telemetry immediately");
    mock_poll_rc = 0;

    /* 7. Acquisition-time deadline: a poll returning pin_acq_age_ms=1500 under hwmon_poll_ms=2000
     *    leaves only 500 ms of served lifetime (expires past 2000 ms total age, not 3500 ms),
     *    and pin_acq_age_ms>=2000 is rejected immediately on publication. */
    mock_set_hwmon_poll_ms(2000);
    memset(&mock_sample, 0, sizeof(mock_sample));
    mock_sample.valid_mask = NV_RS_HWMON_VALID_PIN_TELEMETRY;
    mock_sample.pin_valid_mask = 0x01;
    mock_sample.pin_source = NV_RS_HWMON_PIN_SRC_PMGR_RAIL;
    mock_sample.curr_pin_ma[0] = 4321;
    mock_sample.in_pin_mv[0] = 12100;
    mock_sample.pin_acq_age_ms = 1500;
    mock_jiffies += 2500;
    CHECK(nv_rs_hwmon_read(&mock_dev, hwmon_curr, hwmon_curr_input, 0, &v) == 0 && v == 4321,
          "aged pin sample (1500ms) served while total age < 2000ms");
    mock_jiffies += 400; /* total age = 1900 ms < 2000 ms; throttled poll skipped */
    CHECK(nv_rs_hwmon_read(&mock_dev, hwmon_curr, hwmon_curr_input, 0, &v) == 0 && v == 4321,
          "aged pin sample remains valid at 1900ms total age");
    mock_jiffies += 200; /* total age = 2100 ms >= 2000 ms; throttled poll skipped */
    CHECK(nv_rs_hwmon_read(&mock_dev, hwmon_curr, hwmon_curr_input, 0, &v) == -ENODATA,
          "aged pin sample expires past 2000ms acquisition deadline");
    mock_sample.pin_acq_age_ms = 2000;
    mock_jiffies += 2500;
    CHECK(nv_rs_hwmon_read(&mock_dev, hwmon_curr, hwmon_curr_input, 0, &v) == -ENODATA,
          "pin sample already >= 2000ms old is rejected on publication");

    nv_rs_hwmon_unregister_dev(&mock_dev);
    mock_set_hwmon_poll_ms(500);
    mock_set_hwmon_12vhpwr_pins(0);
}

static struct device mock_dev_other;
static u32 preempt_target_gpu;
static u32 preempt_reassigned_gpu;
static int preempt_seed_temp_mc;
static int preempt_seed_mem_mhz;
static u8 preempt_seed_pin_src;
static bool preempt_rehome_target;
static u32 preempt_seed_fan_mask;
static u32 preempt_seed_fan_pwm;
static u32 preempt_seed_fan_rpm;

static void preempt_reassign_slot(void)
{
    struct nv_rs_hwmon_sample seed;
    u32 seed_gpu;

    nv_rs_hwmon_unregister_dev(&mock_dev);
    if (preempt_rehome_target) {
        assert(nv_rs_hwmon_register_dev(&mock_dev_other, preempt_reassigned_gpu) == 0);
        assert(nv_rs_hwmon_register_dev(&mock_dev, preempt_target_gpu) == 0);
        seed_gpu = preempt_target_gpu;
    } else {
        assert(nv_rs_hwmon_register_dev(&mock_dev, preempt_reassigned_gpu) == 0);
        seed_gpu = preempt_reassigned_gpu;
    }
    memset(&seed, 0, sizeof(seed));
    if (preempt_seed_temp_mc > 0) {
        seed.temp_mc = preempt_seed_temp_mc;
        seed.valid_mask |= NV_RS_HWMON_VALID_TEMP;
    }
    if (!preempt_rehome_target && preempt_seed_mem_mhz > 0) {
        seed.mem_mhz = preempt_seed_mem_mhz;
        seed.valid_mask |= NV_RS_HWMON_VALID_MEM_CLK;
    }
    if (!preempt_rehome_target && preempt_seed_pin_src != NV_RS_HWMON_PIN_SRC_NONE) {
        seed.pin_source = preempt_seed_pin_src;
        seed.pin_valid_mask = 0x1;
        seed.curr_pin_ma[0] = 1500;
        seed.in_pin_mv[0] = 12100;
        seed.valid_mask |= NV_RS_HWMON_VALID_PIN_TELEMETRY;
    }
    if (seed.valid_mask)
        nv_rs_hwmon_update_sample(seed_gpu, &seed);
    if (preempt_seed_fan_mask)
        nv_rs_hwmon_update_fan(seed_gpu, preempt_seed_fan_mask,
                               preempt_seed_fan_pwm, preempt_seed_fan_rpm);
}

static void preempt_mark_removing(void)
{
    struct nv_rs_hwmon_slot *slot = dev_get_drvdata(&mock_dev);
    WRITE_ONCE(slot->removing, true);
}

static void test_reregister_does_not_reinit_sample_lock(void)
{
    struct nv_rs_hwmon_sample s;

    reset_slot();
    mock_set_hwmon_poll_ms(0);
    CHECK(nv_rs_hwmon_slots[0].sample_lock.initialized == 1 &&
          nv_rs_hwmon_slots[NV_RS_HWMON_MAX_GPUS - 1].sample_lock.initialized == 1,
          "all slots carry statically initialized sample_lock");
    CHECK(nv_rs_hwmon_register_dev(&mock_dev, 41) == 0, "register initial slot");
    CHECK(mock_spin_lock_inits == 0, "register uses statically initialized sample_lock");
    nv_rs_hwmon_unregister_dev(&mock_dev);

    /* Failed hwmon_device_register_with_info() rolls back slot ownership cleanly. */
    mock_register_err = -ENOMEM;
    CHECK(nv_rs_hwmon_register_dev(&mock_dev, 42) == -ENOMEM,
          "register_dev propagates hwmon_device_register_with_info failure");
    memset(&s, 0, sizeof(s));
    s.temp_mc = 66000;
    s.valid_mask = NV_RS_HWMON_VALID_TEMP;
    nv_rs_hwmon_update_sample(42, &s);
    CHECK(!READ_ONCE(nv_rs_hwmon_slots[0].in_use) &&
          READ_ONCE(nv_rs_hwmon_slots[0].reg_seq) == 0 &&
          atomic_read(&nv_rs_hwmon_slots[0].valid_mask) == 0 &&
          nv_rs_hwmon_slots[0].mirror_seq == 0,
          "rolled-back slot is unowned and ignores direct update_sample");

    /* Reusing the rolled-back slot succeeds without lock re-init and with clean telemetry. */
    CHECK(nv_rs_hwmon_register_dev(&mock_dev, 42) == 0, "re-register rolled-back slot");
    CHECK(mock_spin_lock_inits == 0, "re-register never calls spin_lock_init on sample_lock");
    CHECK(read_temp() == -ENODATA, "reused rolled-back slot starts with cleared telemetry");
    nv_rs_hwmon_unregister_dev(&mock_dev);
    mock_set_hwmon_poll_ms(500);
}

static void test_preempted_direct_publishers_recheck_slot_under_lock(void)
{
    struct nv_rs_hwmon_sample s;
    struct nv_rs_hwmon_slot *slot;
    long val = 0;

    reset_slot();
    mock_set_hwmon_poll_ms(0);
    memset(&mock_dev_other, 0, sizeof(mock_dev_other));

    /* 1. update_sample preempted across unregister + reuse for another GPU. */
    CHECK(nv_rs_hwmon_register_dev(&mock_dev, 51) == 0, "register gpu 51");
    preempt_rehome_target = false;
    preempt_reassigned_gpu = 52;
    preempt_seed_temp_mc = 44000;
    preempt_seed_mem_mhz = 5505;
    preempt_seed_pin_src = NV_RS_HWMON_PIN_SRC_NONE;
    memset(&s, 0, sizeof(s));
    s.temp_mc = 99000;
    s.valid_mask = NV_RS_HWMON_VALID_TEMP;
    mock_before_spin_lock = preempt_reassign_slot;
    nv_rs_hwmon_update_sample(51, &s);
    CHECK(read_temp() == 44000, "preempted update_sample does not overwrite reassigned GPU");

    /* 2a. Same-ID, same-slot ABA re-registration before spin_lock_irqsave. */
    preempt_reassigned_gpu = 52;
    preempt_seed_temp_mc = 46000;
    preempt_seed_mem_mhz = 5505;
    preempt_seed_pin_src = NV_RS_HWMON_PIN_SRC_NONE;
    s.temp_mc = 98000;
    mock_before_spin_lock = preempt_reassign_slot;
    nv_rs_hwmon_update_sample(52, &s);
    CHECK(read_temp() == 46000,
          "same-ID same-slot ABA before lock drops stale publisher and keeps newer reading");

    /* 2b. Same-ID, same-slot ABA during unlocked lookup (between reg_seq read and gpu_id check):
     * reg_seq was captured first, so matching the new registration's gpu_id still fails
     * the under-lock reg_seq check and drops the stale sample. */
    preempt_reassigned_gpu = 52;
    preempt_seed_temp_mc = 47000;
    preempt_seed_mem_mhz = 5505;
    preempt_seed_pin_src = NV_RS_HWMON_PIN_SRC_NONE;
    s.temp_mc = 96000;
    /* Skip pass-0 entry smp_rmb(); fire inside slot 0's nv_rs_hwmon_slot_serves()
     * right after reading old reg_seq and before checking in_use/removing/gpu_id. */
    mock_smp_rmb_skip = 1;
    mock_on_smp_rmb = preempt_reassign_slot;
    nv_rs_hwmon_update_sample(52, &s);
    CHECK(mock_on_smp_rmb == NULL, "unlocked-lookup ABA preemption hook fired");
    CHECK(read_temp() == 47000,
          "same-ID same-slot ABA during unlocked lookup drops stale publisher and keeps newer reading");

    /* 2c. Same-ID, same-slot ABA during sample preparation (at now = jiffies, before
     * nv_rs_hwmon_lock_slot_at() is even entered): max_reg_seq was captured at function
     * entry, so re-registering GPU 52 during sample prep still rejects the stale sample. */
    preempt_reassigned_gpu = 52;
    preempt_seed_temp_mc = 48000;
    preempt_seed_mem_mhz = 5505;
    preempt_seed_pin_src = NV_RS_HWMON_PIN_SRC_NONE;
    s.temp_mc = 94000;
    mock_on_jiffies = preempt_reassign_slot;
    nv_rs_hwmon_update_sample(52, &s);
    CHECK(mock_on_jiffies == NULL, "sample-prep ABA preemption hook fired at jiffies read");
    CHECK(read_temp() == 48000,
          "same-ID same-slot ABA during sample prep drops stale publisher and keeps newer reading");

    /* 3. invalidate_mem_clk preempted across unregister + reuse for another GPU. */
    preempt_reassigned_gpu = 53;
    preempt_seed_temp_mc = 0;
    preempt_seed_mem_mhz = 5505;
    preempt_seed_pin_src = NV_RS_HWMON_PIN_SRC_NONE;
    mock_before_spin_lock = preempt_reassign_slot;
    nv_rs_hwmon_invalidate_mem_clk(52);
    slot = dev_get_drvdata(&mock_dev);
    CHECK((atomic_read(&slot->valid_mask) & NV_RS_HWMON_VALID_MEM_CLK) != 0 &&
          atomic_read(&slot->mem_mhz) == 5505,
          "preempted invalidate_mem_clk does not clear reassigned GPU clock");

    /* 4. mark_polled preempted across unregister + reuse for another GPU. */
    preempt_reassigned_gpu = 54;
    preempt_seed_temp_mc = 0;
    preempt_seed_mem_mhz = 0;
    preempt_seed_pin_src = NV_RS_HWMON_PIN_SRC_NONE;
    mock_before_spin_lock = preempt_reassign_slot;
    nv_rs_hwmon_mark_polled(53);
    slot = dev_get_drvdata(&mock_dev);
    CHECK(READ_ONCE(slot->gpu_id) == 54 && !READ_ONCE(slot->attempted),
          "preempted mark_polled does not stamp reassigned GPU 54");
    mock_jiffies += 25;
    nv_rs_hwmon_mark_polled(54);
    CHECK(READ_ONCE(slot->attempted) && READ_ONCE(slot->last_poll_jiffies) == mock_jiffies,
          "uncontended mark_polled stamps active GPU 54 and updates last_poll_jiffies");

    /* 5. bound_pin_source preempted across unregister + reuse for another GPU. */
    preempt_reassigned_gpu = 55;
    preempt_seed_temp_mc = 0;
    preempt_seed_mem_mhz = 0;
    preempt_seed_pin_src = NV_RS_HWMON_PIN_SRC_PMGR_RAIL;
    mock_before_spin_lock = preempt_reassign_slot;
    CHECK(nv_rs_hwmon_bound_pin_source(54) == NV_RS_HWMON_PIN_SRC_NONE,
          "preempted bound_pin_source does not read reassigned GPU pin source");
    CHECK(nv_rs_hwmon_bound_pin_source(55) == NV_RS_HWMON_PIN_SRC_PMGR_RAIL,
          "undisturbed bound_pin_source returns active GPU pin source");

    /* 6. Slot marked removing while preempted before sample_lock. */
    mock_before_spin_lock = preempt_mark_removing;
    nv_rs_hwmon_update_sample(55, &s);
    CHECK(nv_rs_hwmon_bound_pin_source(55) == NV_RS_HWMON_PIN_SRC_NONE,
          "bound_pin_source ignores slot marked removing");
    slot = dev_get_drvdata(&mock_dev);
    WRITE_ONCE(slot->removing, false);
    CHECK(read_temp() == -ENODATA,
          "preempted update_sample during removal stores nothing");
    nv_rs_hwmon_unregister_dev(&mock_dev);

    /* 7. Same-ID re-registration into another slot while preempted before lock:
     * earlier registration ended, so stale sample is dropped and neither slot is overwritten. */
    CHECK(nv_rs_hwmon_register_dev(&mock_dev, 60) == 0, "register gpu 60 in slot 0");
    preempt_rehome_target = true;
    preempt_target_gpu = 60;
    preempt_reassigned_gpu = 61;
    preempt_seed_temp_mc = 55000;
    memset(&s, 0, sizeof(s));
    s.temp_mc = 97000;
    s.valid_mask = NV_RS_HWMON_VALID_TEMP;
    mock_before_spin_lock = preempt_reassign_slot;
    nv_rs_hwmon_update_sample(60, &s);
    CHECK(nv_rs_hwmon_read(&mock_dev_other, hwmon_temp, hwmon_temp_input, 0, &val) == -ENODATA,
          "replacement gpu 61 in slot 0 stays untouched");
    CHECK(read_temp() == 55000,
          "cross-slot re-registration drops stale publisher and preserves new registration reading");
    nv_rs_hwmon_unregister_dev(&mock_dev);
    nv_rs_hwmon_unregister_dev(&mock_dev_other);

    /* 8. Cross-slot ABA during the unlocked scan itself: GPU 60 starts in slot 0.
     * Preemption fires at slot 0's smp_rmb() inside nv_rs_hwmon_slot_serves()
     * (after reading slot 0's old reg_seq and before reading gpu_id), unregisters
     * GPU 60, assigns slot 0 to GPU 61, and re-registers GPU 60 in slot 1 with
     * fresh 56 C telemetry. Resumed lookup rejects slot 0 (gpu_id == 61) and also
     * rejects slot 1 (new reg_seq > entry max_reg_seq), preserving 56 C. */
    CHECK(nv_rs_hwmon_register_dev(&mock_dev, 60) == 0, "register gpu 60 in slot 0 (unlocked cross-slot ABA)");
    preempt_rehome_target = true;
    preempt_target_gpu = 60;
    preempt_reassigned_gpu = 61;
    preempt_seed_temp_mc = 56000;
    memset(&s, 0, sizeof(s));
    s.temp_mc = 95000;
    s.valid_mask = NV_RS_HWMON_VALID_TEMP;
    /* Skip entry smp_rmb(); fire inside slot 0's nv_rs_hwmon_slot_serves(). */
    mock_smp_rmb_skip = 1;
    mock_on_smp_rmb = preempt_reassign_slot;
    nv_rs_hwmon_update_sample(60, &s);
    CHECK(mock_on_smp_rmb == NULL, "unlocked-scan cross-slot ABA hook fired deterministically");
    CHECK(nv_rs_hwmon_read(&mock_dev_other, hwmon_temp, hwmon_temp_input, 0, &val) == -ENODATA,
          "unlocked-scan cross-slot ABA leaves replacement gpu 61 in slot 0 untouched");
    CHECK(read_temp() == 56000,
          "unlocked-scan cross-slot ABA drops stale publisher and keeps slot 1 fresh reading");
    nv_rs_hwmon_unregister_dev(&mock_dev);
    nv_rs_hwmon_unregister_dev(&mock_dev_other);
    mock_set_hwmon_poll_ms(500);
}

static void test_fan_pwm_and_rpm_channels(void)
{
    long val = -1;
    u32 pwm_cfg = 0;
    u32 fan_cfg = 0;
    size_t i;

    reset_slot();
    preempt_seed_fan_mask = 0;
    preempt_seed_fan_pwm = 0;
    preempt_seed_fan_rpm = 0;
    CHECK(nv_rs_hwmon_register_dev(&mock_dev, 65) == 0, "register fan test slot");
    CHECK(mock_registered_chip != NULL && mock_registered_chip->info != NULL,
          "hwmon chip info registered");
    for (i = 0; mock_registered_chip && mock_registered_chip->info[i] != NULL; i++) {
        if (mock_registered_chip->info[i]->type == hwmon_pwm)
            pwm_cfg = mock_registered_chip->info[i]->config[0];
        else if (mock_registered_chip->info[i]->type == hwmon_fan)
            fan_cfg = mock_registered_chip->info[i]->config[0];
    }
    CHECK(pwm_cfg == HWMON_PWM_INPUT && (pwm_cfg & BIT(hwmon_pwm_input)) != 0 &&
          hwmon_pwm_input == 0,
          "registered pwm channel table exposes HWMON_PWM_INPUT at bit 0");
    CHECK(fan_cfg == HWMON_F_INPUT && (fan_cfg & BIT(hwmon_fan_input)) != 0 &&
          hwmon_fan_input == 1,
          "registered fan channel table exposes HWMON_F_INPUT at bit 1");
    CHECK(nv_rs_hwmon_is_visible(NULL, hwmon_pwm, hwmon_pwm_input, 0) == 0444,
          "pwm1 visible");
    CHECK(nv_rs_hwmon_is_visible(NULL, hwmon_fan, hwmon_fan_input, 0) == 0444,
          "fan1_input visible");
    CHECK(nv_rs_hwmon_read(&mock_dev, hwmon_pwm, hwmon_pwm_input, 0, &val) == -ENODATA,
          "pwm1 starts -ENODATA");
    CHECK(nv_rs_hwmon_read(&mock_dev, hwmon_fan, hwmon_fan_input, 0, &val) == -ENODATA,
          "fan1_input starts -ENODATA");

    /* Fan samples use the 2000 ms mirror TTL even when hwmon_poll_ms is short (100 ms ->
     * 1200 ms active-poll TTL): both inputs stay fresh at MIRROR_MAX_AGE_MS - 1 and expire
     * at MIRROR_MAX_AGE_MS. */
    mock_set_hwmon_poll_ms(100);
    nv_rs_hwmon_update_fan(65, NV_RS_HWMON_FAN_VALID_PWM | NV_RS_HWMON_FAN_VALID_RPM, 76, 1320);
    CHECK(nv_rs_hwmon_read(&mock_dev, hwmon_pwm, hwmon_pwm_input, 0, &val) == 0 && val == 76,
          "pwm1 serves live value");
    CHECK(nv_rs_hwmon_read(&mock_dev, hwmon_fan, hwmon_fan_input, 0, &val) == 0 && val == 1320,
          "fan1_input serves live RPM");

    mock_jiffies += msecs_to_jiffies(NV_RS_HWMON_MIRROR_MAX_AGE_MS - 1);
    CHECK(nv_rs_hwmon_read(&mock_dev, hwmon_pwm, hwmon_pwm_input, 0, &val) == 0 && val == 76,
          "pwm1 stays valid at MIRROR_MAX_AGE_MS - 1 under short hwmon_poll_ms=100");
    CHECK(nv_rs_hwmon_read(&mock_dev, hwmon_fan, hwmon_fan_input, 0, &val) == 0 && val == 1320,
          "fan1_input stays valid at MIRROR_MAX_AGE_MS - 1 under short hwmon_poll_ms=100");

    mock_jiffies += msecs_to_jiffies(1);
    CHECK(nv_rs_hwmon_read(&mock_dev, hwmon_pwm, hwmon_pwm_input, 0, &val) == -ENODATA,
          "stale pwm1 returns -ENODATA at MIRROR_MAX_AGE_MS");
    CHECK(nv_rs_hwmon_read(&mock_dev, hwmon_fan, hwmon_fan_input, 0, &val) == -ENODATA,
          "stale fan1_input returns -ENODATA at MIRROR_MAX_AGE_MS");

    /* Clamping and partial clear */
    nv_rs_hwmon_update_fan(65, NV_RS_HWMON_FAN_VALID_PWM | NV_RS_HWMON_FAN_VALID_RPM, 76, 1320);
    nv_rs_hwmon_update_fan(65, NV_RS_HWMON_FAN_VALID_PWM, 300, 0);
    CHECK(nv_rs_hwmon_read(&mock_dev, hwmon_pwm, hwmon_pwm_input, 0, &val) == 0 && val == 255,
          "pwm1 clamps to 255");
    CHECK(nv_rs_hwmon_read(&mock_dev, hwmon_fan, hwmon_fan_input, 0, &val) == -ENODATA,
          "omitted RPM bit clears fan1_input");

    /* Symmetric partial clear: RPM only clears pwm1 while keeping fan1_input readable */
    nv_rs_hwmon_update_fan(65, NV_RS_HWMON_FAN_VALID_PWM | NV_RS_HWMON_FAN_VALID_RPM, 76, 1320);
    nv_rs_hwmon_update_fan(65, NV_RS_HWMON_FAN_VALID_RPM, 0, 1480);
    CHECK(nv_rs_hwmon_read(&mock_dev, hwmon_pwm, hwmon_pwm_input, 0, &val) == -ENODATA,
          "omitted PWM bit clears pwm1");
    CHECK(nv_rs_hwmon_read(&mock_dev, hwmon_fan, hwmon_fan_input, 0, &val) == 0 && val == 1480,
          "fan1_input stays readable on RPM-only update");

    /* Passive card clear */
    nv_rs_hwmon_update_fan(65, NV_RS_HWMON_FAN_VALID_PWM | NV_RS_HWMON_FAN_VALID_RPM, 53, 1100);
    nv_rs_hwmon_update_fan(65, 0, 0, 0);
    CHECK(nv_rs_hwmon_read(&mock_dev, hwmon_pwm, hwmon_pwm_input, 0, &val) == -ENODATA,
          "cleared pwm1 returns -ENODATA");
    CHECK(nv_rs_hwmon_read(&mock_dev, hwmon_fan, hwmon_fan_input, 0, &val) == -ENODATA,
          "cleared fan1_input returns -ENODATA");

    /* Preempted fan update across unregister + same-ID re-registration must not overwrite
     * either the replacement GPU or the freshly seeded rehomed GPU 65. */
    nv_rs_hwmon_update_fan(65, NV_RS_HWMON_FAN_VALID_PWM | NV_RS_HWMON_FAN_VALID_RPM, 80, 1400);
    preempt_rehome_target = true;
    preempt_target_gpu = 65;
    preempt_reassigned_gpu = 66;
    preempt_seed_temp_mc = 0;
    preempt_seed_mem_mhz = 0;
    preempt_seed_pin_src = NV_RS_HWMON_PIN_SRC_NONE;
    preempt_seed_fan_mask = NV_RS_HWMON_FAN_VALID_PWM | NV_RS_HWMON_FAN_VALID_RPM;
    preempt_seed_fan_pwm = 88;
    preempt_seed_fan_rpm = 1450;
    mock_before_spin_lock = preempt_reassign_slot;
    nv_rs_hwmon_update_fan(65, NV_RS_HWMON_FAN_VALID_PWM | NV_RS_HWMON_FAN_VALID_RPM, 200, 3000);
    CHECK(nv_rs_hwmon_read(&mock_dev_other, hwmon_pwm, hwmon_pwm_input, 0, &val) == -ENODATA,
          "preempted update_fan leaves replacement gpu 66 pwm1 untouched");
    CHECK(nv_rs_hwmon_read(&mock_dev_other, hwmon_fan, hwmon_fan_input, 0, &val) == -ENODATA,
          "preempted update_fan leaves replacement gpu 66 fan1_input untouched");
    CHECK(nv_rs_hwmon_read(&mock_dev, hwmon_pwm, hwmon_pwm_input, 0, &val) == 0 && val == 88,
          "preempted update_fan drops stale write and preserves rehomed gpu 65 pwm1");
    CHECK(nv_rs_hwmon_read(&mock_dev, hwmon_fan, hwmon_fan_input, 0, &val) == 0 && val == 1450,
          "preempted update_fan drops stale write and preserves rehomed gpu 65 fan1_input");

    /* Preempted stale clear (fan_mask=0) during unlocked scan: seed live PWM and RPM on the
     * replacement registration of gpu 65 inside the hook AFTER re-registration, then assert
     * both seeded readings survive immediately after the stale clear returns. */
    nv_rs_hwmon_unregister_dev(&mock_dev_other);
    preempt_rehome_target = true;
    preempt_target_gpu = 65;
    preempt_reassigned_gpu = 67;
    preempt_seed_fan_mask = NV_RS_HWMON_FAN_VALID_PWM | NV_RS_HWMON_FAN_VALID_RPM;
    preempt_seed_fan_pwm = 92;
    preempt_seed_fan_rpm = 1550;
    mock_smp_rmb_skip = 1;
    mock_on_smp_rmb = preempt_reassign_slot;
    nv_rs_hwmon_update_fan(65, 0, 0, 0);
    CHECK(mock_on_smp_rmb == NULL, "update_fan ABA hook fired deterministically");
    CHECK(nv_rs_hwmon_read(&mock_dev_other, hwmon_pwm, hwmon_pwm_input, 0, &val) == -ENODATA,
          "preempted clear update_fan leaves replacement gpu 67 pwm1 untouched");
    CHECK(nv_rs_hwmon_read(&mock_dev_other, hwmon_fan, hwmon_fan_input, 0, &val) == -ENODATA,
          "preempted clear update_fan leaves replacement gpu 67 fan1_input untouched");
    CHECK(nv_rs_hwmon_read(&mock_dev, hwmon_pwm, hwmon_pwm_input, 0, &val) == 0 && val == 92,
          "preempted clear update_fan preserves post-reregistration rehomed gpu 65 pwm1");
    CHECK(nv_rs_hwmon_read(&mock_dev, hwmon_fan, hwmon_fan_input, 0, &val) == 0 && val == 1550,
          "preempted clear update_fan preserves post-reregistration rehomed gpu 65 fan1_input");

    nv_rs_hwmon_update_fan(65, NV_RS_HWMON_FAN_VALID_PWM | NV_RS_HWMON_FAN_VALID_RPM, 95, 1600);
    CHECK(nv_rs_hwmon_read(&mock_dev, hwmon_pwm, hwmon_pwm_input, 0, &val) == 0 && val == 95,
          "fresh update_fan still serves rehomed gpu 65 pwm1");
    CHECK(nv_rs_hwmon_read(&mock_dev, hwmon_fan, hwmon_fan_input, 0, &val) == 0 && val == 1600,
          "fresh update_fan still serves rehomed gpu 65 fan1_input");

    preempt_seed_fan_mask = 0;
    preempt_seed_fan_pwm = 0;
    preempt_seed_fan_rpm = 0;
    mock_set_hwmon_poll_ms(500);
    nv_rs_hwmon_unregister_dev(&mock_dev);
    nv_rs_hwmon_unregister_dev(&mock_dev_other);
}

#else /* !IS_ENABLED(CONFIG_HWMON) */

static int failures;

#define CHECK(cond, what)                                                     \
    do {                                                                      \
        if (cond) {                                                           \
            printf("PASS %s\n", what);                                        \
        } else {                                                              \
            printf("FAIL %s\n", what);                                        \
            failures++;                                                       \
        }                                                                     \
    } while (0)

static void test_disabled_hwmon_stubs(void)
{
    struct nv_rs_hwmon_sample m;

    memset(&m, 0, sizeof(m));
    memset(&mock_hwmon, 0, sizeof(mock_hwmon));
    CHECK(nv_rs_hwmon_12vhpwr_pins() == 0, "disabled hwmon reports hwmon_12vhpwr_pins=0");
    CHECK(nv_rs_hwmon_register_dev(&mock_dev, 77) == 0, "disabled register_dev succeeds as no-op");
    CHECK(nv_rs_hwmon_register_dev_poll(&mock_dev, 77, NULL, NULL) == 0,
          "disabled register_dev_poll succeeds as no-op");
    nv_rs_hwmon_update(77, 50, 10000, 900000, 1200, 1600, 50, 20);
    nv_rs_hwmon_update_fan(77, NV_RS_HWMON_FAN_VALID_PWM | NV_RS_HWMON_FAN_VALID_RPM, 64, 1200);
    nv_rs_hwmon_update_sample(77, &m);
    nv_rs_hwmon_mark_polled(77);
    nv_rs_hwmon_invalidate_volt(77);
    nv_rs_hwmon_set_limits(77, 15000, 85, 95);
    nv_rs_hwmon_unregister_dev(&mock_dev);
    CHECK(nv_rs_hwmon_register(NULL) == 0, "disabled pci register succeeds as no-op");
    nv_rs_hwmon_unregister(NULL);
}

#endif /* IS_ENABLED(CONFIG_HWMON) */

int main(void)
{
    failures = 0;
#if IS_ENABLED(CONFIG_HWMON)
    test_successful_equal_temperatures();
    test_first_read_error_and_recovery();
    test_repeated_read_errors();
    test_partial_sample_without_temperature();
    test_invalidated_voltage_is_gone_at_once();
    test_invalidated_memory_clock_is_gone_at_once();
    test_poll_does_not_restore_an_invalidated_voltage();
    test_passive_mirror_expiry();
    test_cold_retry_throttling();
    test_concurrent_mirror_beats_failed_poll();
    test_static_limits_survive_failures();
    test_limits_only_mirror_does_not_suppress_invalidation();
    test_temperature_age_is_independent_of_other_telemetry();
    test_unsupported_polling_keeps_bounded_mirror_and_recovers();
    test_mark_polled_never_claims_temperature_freshness();
    test_failed_poll_ignores_untrusted_sample_bits();
    test_mirror_is_incremental();
    test_non_temp_mirror_does_not_block_poll_temperature();
    test_poll_stale_temp_does_not_overwrite_newer_mirror_temp();
    test_static_limits_arrive_via_successful_polls();
    test_long_poll_interval_honors_request_and_exposes_expiry();
    test_intermediate_poll_interval_returns_enodata_then_recovers();
    test_default_interval_never_starves_a_healthy_provider();
    test_cold_start_acquires_immediately();
    test_stale_and_dormant_channels_never_serve_beyond_the_bound();
    test_live_limits_expire_and_are_dropped_without_a_provider();
    test_static_limits_on_a_live_limits_slot_keep_no_age_bound();
    test_live_limits_provider_is_observed_between_reads();
    test_source_dated_values_expire_from_their_measurement();
    test_source_dated_values_of_an_earlier_session_are_dropped();
    test_source_dated_values_expire_despite_a_delayed_handoff();
    test_an_expired_live_limit_keeps_the_static_cap();
    test_expired_live_limits_keep_the_provider_observed();
    test_unregister_drain_skips_poll_and_keeps_gpu_id();
    test_removal_during_failing_poll_returns_enodata();
    test_custom_poll_callback_live_gpc_clock();
    test_temp1_label_selection();
    test_hotspot_and_vram_temp_channels();
    test_12vhpwr_pin_and_pmgr_rail_channels();
    test_reregister_does_not_reinit_sample_lock();
    test_preempted_direct_publishers_recheck_slot_under_lock();
    test_fan_pwm_and_rpm_channels();
#else
    test_disabled_hwmon_stubs();
#endif
    printf("%s\n", failures ? "FAILED" : "ALL PASSED");
    return failures ? 1 : 0;
}
