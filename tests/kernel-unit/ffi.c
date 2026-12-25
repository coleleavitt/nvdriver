#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

#include <string.h>
#include "linux/types.h"
#include <string.h>

/* Minimal no-op adapters for the first-open stage fixture. */
u32 nv_rs_pci_upstream_max_gen(void *pci) { (void)pci; return 3; }
u32 nv_rs_pci_upstream_get_target_gen(void *pci) { (void)pci; return 0; }
int nv_rs_pci_upstream_set_target_gen(void *pci, u32 gen) { (void)pci; (void)gen; return 0; }
bool nv_rs_pci_bdf(void *pci, uint16_t *domain, uint8_t *bus, uint8_t *dev, uint8_t *func)
{
    (void)pci; *domain = 0; *bus = 0; *dev = 0; *func = 0; return true;
}
u32 nv_rs_force_pcie_gen(void) { return 0; }
size_t nv_rs_force_pcie_gen_map_copy(uint8_t *out, size_t cap) { (void)out; (void)cap; return 0; }
bool nv_rs_bringup_bar1(void) { return false; }
bool nv_rs_runtime_engines(void) { return false; }
bool nv_rs_nvlink_enabled(void) { return false; }
bool nv_rs_disable_ecc(void) { return false; }
void nv_rs_hardware_inventory_log(void *pci, u32 off, u32 value)
{ (void)pci; (void)off; (void)value; }
void nv_rs_hardware_inventory_firmware(void *pci, int error, u32 records, u32 bytes)
{ (void)pci; (void)error; (void)records; (void)bytes; }
void nv_rs_clock_system_time(u32 *seconds, u32 *microseconds)
{ *seconds = 7; *microseconds = 8; }
int nv_rs_software_manager_lock(void) { return 0; }
void nv_rs_software_manager_unlock(void) {}
static const uint8_t *fixture_firmware_data;
static size_t fixture_firmware_size;
void fixture_firmware_set(const uint8_t *data, size_t size)
{ fixture_firmware_data = data; fixture_firmware_size = size; }
int nv_rs_firmware_request(void *pci, const uint8_t *name, const uint8_t **data, size_t *size, void **handle)
{ (void)pci; (void)name; if (!fixture_firmware_data) return -2; *data = fixture_firmware_data; *size = fixture_firmware_size; *handle = (void *)fixture_firmware_data; return 0; }
void nv_rs_firmware_release(void *handle) { (void)handle; }
int nv_rs_registry_close(void *context) { (void)context; return 0; }
bool nv_rs_hardware_inventory(void) { return false; }
void fixture_gpu_owner_destroy(void *owner) { (void)owner; }
void fixture_gpu_owner_retry(void *owner) { (void)owner; }
int fixture_gpu_owner_lock(void *owner) { (void)owner; return 0; }
void fixture_gpu_owner_unlock(void *owner) { (void)owner; }

struct nv_rs_irq_ops;
struct nv_rs_extent;

static pthread_mutex_t registry_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t live_fan_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t vbios_pool_lock = PTHREAD_MUTEX_INITIALIZER;

void nv_rs_vbios_pool_lock(void)
{
    if (pthread_mutex_lock(&vbios_pool_lock))
        abort();
}

void nv_rs_vbios_pool_unlock(void)
{
    if (pthread_mutex_unlock(&vbios_pool_lock))
        abort();
}

void nv_rs_live_fan_lock_acquire(void)
{
    if (pthread_mutex_lock(&live_fan_lock))
        abort();
}

void nv_rs_live_fan_lock_release(void)
{
    if (pthread_mutex_unlock(&live_fan_lock))
        abort();
}

size_t nv_rs_gpu_registry_lock(void)
{
    if (pthread_mutex_lock(&registry_lock))
        abort();
    return 0;
}

void nv_rs_gpu_registry_unlock(size_t flags)
{
    if (flags || pthread_mutex_unlock(&registry_lock))
        abort();
}

/* The waits of the code under test do not sleep; the clock counts them as if they had. */
static u64 fixture_waited_ns;
void fixture_clock_advance(u64 ns) { fixture_waited_ns += ns; }
static u64 fixture_host_ns(void)
{
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now))
        abort();
    return (u64)now.tv_sec * 1000000000 + (u64)now.tv_nsec;
}
/* For a test that measures its waits: while host time is stopped, a pause of the host does not count. */
static u64 fixture_host_stopped_at;
void fixture_clock_stop_host_time(bool stop) { fixture_host_stopped_at = stop ? fixture_host_ns() : 0; }
u64 nv_rs_clock_monotonic_ns(void)
{
    return (fixture_host_stopped_at ? fixture_host_stopped_at : fixture_host_ns()) + fixture_waited_ns;
}
/* Host stand-in for clock_adapter.c: one 4 ms tick (HZ=250), the same order as a kernel jiffy. */
u64 nv_rs_clock_tick_resolution_ns(void) { return 4000000; }

int nv_rs_uvm_alloc_pt_page(uint64_t *phys, void **cpu)
{
    *cpu = calloc(1, 4096);
    *phys = (uintptr_t)*cpu;
    return *cpu ? 0 : -ENOMEM;
}
int nv_rs_uvm_alloc_pt_page_for_dev(void *dev, uint64_t *dma, void **cpu, bool *coherent)
{
    if (dev)
        abort();
    *coherent = false;
    return nv_rs_uvm_alloc_pt_page(dma, cpu);
}
/* The pages freed since nv_rs_test_uvm_mmap_reset(), as far as they fit. */
static void *test_uvm_freed_pages[64];
static u32 test_uvm_freed_count;

void nv_rs_uvm_free_pt_page(void *cpu)
{
    if (test_uvm_freed_count < 64)
        test_uvm_freed_pages[test_uvm_freed_count] = cpu;
    test_uvm_freed_count++;
    free(cpu);
}

/* How often `cpu` was freed. Aborts when the log overflowed. */
u32 nv_rs_test_uvm_frees_of(const void *cpu)
{
    u32 found = 0;

    if (test_uvm_freed_count > 64)
        abort();
    for (u32 i = 0; i < test_uvm_freed_count; ++i)
        found += test_uvm_freed_pages[i] == cpu;
    return found;
}
bool nv_rs_uvm_pt_location_vid(void) { return true; }
void nv_rs_uvm_write64_for_dev(void *dev, void *cpu, u64 dma, bool coherent, u32 offset, u64 val)
{
    if (dev || dma != (uintptr_t)cpu || coherent || offset > 4096 - sizeof(val))
        abort();
    *(u64 *)((unsigned char *)cpu + offset) = val;
}
static void nv_rs_uvm_store64_batch_for_dev(void *dev, void *cpu, u64 dma, bool coherent,
                                            u32 first_offset, const u64 *vals, u32 count)
{
    size_t bytes;
    u64 *dst;
    u32 i;
    if (dev || !cpu || dma != (uintptr_t)cpu || coherent ||
        count == 0 || count > 4096 / sizeof(u64))
        abort();
    bytes = (size_t)count * sizeof(u64);
    if (first_offset > 4096 - bytes || (first_offset & (sizeof(u64) - 1)) != 0)
        abort();
    dst = (u64 *)((unsigned char *)cpu + first_offset);
    for (i = 0; i < count; i++)
        dst[i] = vals ? vals[i] : 0;
}
void nv_rs_uvm_write64_batch_for_dev(void *dev, void *cpu, u64 dma, bool coherent,
                                     u32 first_offset, const u64 *vals, u32 count)
{
    if (!vals)
        abort();
    nv_rs_uvm_store64_batch_for_dev(dev, cpu, dma, coherent, first_offset, vals, count);
}
void nv_rs_uvm_zero64_batch_for_dev(void *dev, void *cpu, u64 dma, bool coherent,
                                    u32 first_offset, u32 count)
{
    nv_rs_uvm_store64_batch_for_dev(dev, cpu, dma, coherent, first_offset, NULL, count);
}
void nv_rs_uvm_free_pt_page_for_dev(void *dev, void *cpu, uint64_t dma, bool coherent)
{
    (void)dev;
    (void)dma;
    (void)coherent;
    nv_rs_uvm_free_pt_page(cpu);
}
/* While set, every allocation of the RM tables fails, as kvzalloc does without memory. */
static bool rmapi_alloc_fails;
void nv_rs_test_rmapi_alloc_fails(bool fails) { rmapi_alloc_fails = fails; }
void *nv_rs_rmapi_kvzalloc(size_t bytes) { return rmapi_alloc_fails ? NULL : calloc(1, bytes); }
void nv_rs_rmapi_kvfree(void *ptr) { free(ptr); }

void nv_rs_acpi_invalidate_gpu(u32) {}
void nv_rs_uvm_vid_area_ending(u32) {}
bool nv_rs_gsp_sleep_selftest(void) { return false; }
void *nv_rs_uvm_dev_get(u32) { return NULL; }
void nv_rs_uvm_write32(void *cpu, u32 offset, u32 value)
{
    if (cpu) {
        u32 *p = (u32 *)((uint8_t *)cpu + offset);
        *p = value;
    }
}
/* Errors reported through nv_rs_ga10x_error, counted for the release tests. */
static unsigned long ga10x_errors;
static u64 ga10x_error_code;
void nv_rs_ga10x_error(void *pci, const uint8_t *what, u64 a, u64 b, u64 c, u64 d)
{
    (void)pci;
    (void)what;
    (void)b;
    (void)c;
    (void)d;
    ga10x_errors++;
    ga10x_error_code = a;
}
unsigned long fixture_ga10x_errors(void);
unsigned long fixture_ga10x_errors(void)
{
    return ga10x_errors;
}
u64 fixture_ga10x_error_code(void);
u64 fixture_ga10x_error_code(void)
{
    return ga10x_error_code;
}
bool nv_rs_ga10x_gsp_enabled(void) { return true; }
bool nv_rs_ga10x_events_enabled(void) { return false; }
bool nv_rs_uvm_kchan_enabled(void) { return false; }
static pthread_mutex_t uvm_kchan_lock = PTHREAD_MUTEX_INITIALIZER;
void nv_rs_uvm_kchan_lock(void)
{
    if (pthread_mutex_lock(&uvm_kchan_lock))
        abort();
}
void nv_rs_uvm_kchan_unlock(void)
{
    if (pthread_mutex_unlock(&uvm_kchan_lock))
        abort();
}
u32 nv_rs_uvm_r620_faults_param(void) { return 0; }
static pthread_mutex_t uvm_r620_fault_lock = PTHREAD_MUTEX_INITIALIZER;
void nv_rs_uvm_r620_fault_lock(void)
{
    if (pthread_mutex_lock(&uvm_r620_fault_lock))
        abort();
}
void nv_rs_uvm_r620_fault_unlock(void)
{
    if (pthread_mutex_unlock(&uvm_r620_fault_lock))
        abort();
}
void nv_rs_ga10x_note(void *, const uint8_t *, u64, u64, u64, u64) {}
bool nv_rs_ga10x_route_trace(void) { return false; }
/* Copies a recorded line out and forgets it. */
static u32 take_line(const uint8_t *line, u32 *line_len, uint8_t *out, u32 len)
{
    u32 n = *line_len < len ? *line_len : len;
    for (u32 i = 0; i < n; i++)
        out[i] = line[i];
    *line_len = 0;
    return n;
}
/* The ga10x_adapter.c dev_err text without the device prefix. */
static char last_text_line[512];
static u32 last_text_len;
void nv_rs_ga10x_text(void *, const uint8_t *what, u32 a, u32 b, u32 c, const uint8_t *text, u32 len)
{
    int n = snprintf(last_text_line, sizeof(last_text_line), "ga10x: %s %u %u %u: %.*s",
                     what ? (const char *)what : "", a, b, c, (int)(len < 256 ? len : 256),
                     text ? (const char *)text : "");
    last_text_len = n < 0 ? 0 : (u32)n < sizeof(last_text_line) ? (u32)n : (u32)sizeof(last_text_line) - 1;
}
u32 nv_rs_test_last_text_line(uint8_t *out, u32 len)
{
    return take_line((const uint8_t *)last_text_line, &last_text_len, out, len);
}
static uint8_t last_xid_line[384];
static u32 last_xid_len;
void nv_rs_ga10x_xid(const uint8_t *line, u32 len)
{
    last_xid_len = len < sizeof(last_xid_line) ? len : (u32)sizeof(last_xid_line);
    for (u32 i = 0; i < last_xid_len; i++)
        last_xid_line[i] = line[i];
}
u32 nv_rs_test_last_xid_line(uint8_t *out, u32 len)
{
    return take_line(last_xid_line, &last_xid_len, out, len);
}
/* An error-notifier write answers what the test set. */
static u32 kernel_write_status;
void nv_rs_test_kernel_write_status(u32 status) { kernel_write_status = status; }
/* While the log is on, the writes into the memory of client allocations: `token << 32 | offset` and the bytes. */
static bool kernel_write_log_on;
static u32 kernel_write_count;
static u64 kernel_write_at[16];
static uint8_t kernel_write_bytes[16][16];
void fixture_kernel_write_log(bool on)
{
    kernel_write_log_on = on;
    kernel_write_count = 0;
    memset(kernel_write_bytes, 0, sizeof(kernel_write_bytes));
}
u32 fixture_kernel_write_take(u32 i, u64 *at, uint8_t *bytes)
{
    if (i < kernel_write_count) {
        *at = kernel_write_at[i];
        memcpy(bytes, kernel_write_bytes[i], 16);
    }
    return kernel_write_count;
}
/* Semaphore memory of the deferred event pass: one value for every read on this thread, writes accepted. */
static _Thread_local bool fake_sem_on;
static _Thread_local u64 fake_sem_value;
void nv_rs_test_fake_sem_memory(bool on, u64 value)
{
    fake_sem_on = on;
    fake_sem_value = value;
}
static void need_fake_sem(const char *name)
{
    if (!fake_sem_on) {
        fprintf(stderr, "unexpected kernel call: %s\n", name);
        abort();
    }
}
u32 nv_rs_rmapi_os_kernel_read_u32_status(u32 gpu, u64 token, u64 offset, u32 *value)
{
    (void)gpu;
    (void)token;
    (void)offset;
    need_fake_sem("nv_rs_rmapi_os_kernel_read_u32_status");
    *value = (u32)fake_sem_value;
    return 0;
}
u32 nv_rs_rmapi_os_kernel_read_u64_status(u32 gpu, u64 token, u64 offset, u64 *value)
{
    (void)gpu;
    (void)token;
    (void)offset;
    need_fake_sem("nv_rs_rmapi_os_kernel_read_u64_status");
    *value = fake_sem_value;
    return 0;
}
u32 nv_rs_rmapi_os_kernel_write(u32, u64 token, u64 offset, const uint8_t *bytes, size_t length)
{
    if (kernel_write_log_on) {
        if (kernel_write_count == 16 || length > 16) {
            fputs("kernel write log: too many or too long writes\n", stderr);
            abort();
        }
        kernel_write_at[kernel_write_count] = token << 32 | offset;
        memcpy(kernel_write_bytes[kernel_write_count++], bytes, length);
    }
    return kernel_write_status;
}
static _Thread_local u32 test_pci_gpu_id = UINT32_MAX;
void nv_rs_test_pci_gpu_id_set(u32 gpu_id) { test_pci_gpu_id = gpu_id; }
u32 nv_rs_pci_gpu_id(void *) { return test_pci_gpu_id; }
void nv_rs_rmapi_revoke_runtime_userd(u32, bool) {}
void nv_rs_gsp_falcon_stop_error(void *, u32) {}
void nv_rs_nvlink_hshub_log(u32, u32, u32, u32, u32, u32) {}
bool nv_rs_os_capable_admin(void) { return false; }
bool nv_rs_os_capable_nice(void) { return false; }
void nv_rs_os_sleep_us(u32) {}
u32 nv_rs_os_tgid(void) { return (u32)getpid(); }
static int nv_rs_test_tgid_sentinel;
void *nv_rs_rmapi_current_tgid(bool retain)
{
    (void)retain;
    return &nv_rs_test_tgid_sentinel;
}
int nv_rs_rmapi_engine_events(u32, u32) { return 0; }
void nv_rs_rmapi_engine_events_later(void) {}
bool nv_rs_rmapi_lock_is_contended(void) { return false; }
void nv_rs_rusd_schedule(u32 ms) { (void)ms; }
static _Thread_local struct {
    int rc;
    u32 status;
    uint8_t fill;
    const uint8_t *image;
    size_t image_len;
    u32 calls;
    u32 last_offset;
    u32 last_bytes;
    void *last_pci;
    u32 fail_once; /* the next read at this offset fails; 0: none */
    u32 fail_call; /* the read with this number fails, the first is 1; 0: none */
} test_rom_acpi = {
    .status = 0x56, /* NV_ERR_NOT_SUPPORTED */
};

void nv_rs_test_rom_acpi_set(int rc, u32 status, uint8_t fill)
{
    test_rom_acpi.rc = rc;
    test_rom_acpi.status = status;
    test_rom_acpi.fill = fill;
    test_rom_acpi.image = NULL;
    test_rom_acpi.image_len = 0;
    test_rom_acpi.calls = 0;
    test_rom_acpi.last_offset = 0;
    test_rom_acpi.last_bytes = 0;
    test_rom_acpi.last_pci = NULL;
    test_rom_acpi.fail_once = 0;
    test_rom_acpi.fail_call = 0;
}

void nv_rs_test_rom_acpi_fail_once(u32 offset)
{
    test_rom_acpi.fail_once = offset;
}

void nv_rs_test_rom_acpi_fail_call(u32 call)
{
    test_rom_acpi.fail_call = call;
}

void nv_rs_test_rom_acpi_set_image(const uint8_t *image, size_t image_len)
{
    nv_rs_test_rom_acpi_set(0, 0, 0);
    test_rom_acpi.image = image;
    test_rom_acpi.image_len = image_len;
}

void nv_rs_test_rom_acpi_reset(void)
{
    nv_rs_test_rom_acpi_set(0, 0x56, 0);
}

/* Campaign shim: one full-page `_ROM` image, or none (unsupported status). */
void nv_rs_test_rom_acpi_image_set(const uint8_t *img)
{
    if (img)
        nv_rs_test_rom_acpi_set_image(img, 4096);
    else
        nv_rs_test_rom_acpi_reset();
}

void nv_rs_test_rom_acpi_stats(u32 *calls, u32 *last_offset, u32 *last_bytes, void **last_pci)
{
    if (calls)
        *calls = test_rom_acpi.calls;
    if (last_offset)
        *last_offset = test_rom_acpi.last_offset;
    if (last_bytes)
        *last_bytes = test_rom_acpi.last_bytes;
    if (last_pci)
        *last_pci = test_rom_acpi.last_pci;
}

int nv_rs_rom_acpi_read(void *pci, u32 offset, u32 bytes, void *destination, u32 *nv_status)
{
    test_rom_acpi.calls++;
    test_rom_acpi.last_pci = pci;
    test_rom_acpi.last_offset = offset;
    test_rom_acpi.last_bytes = bytes;
    if (!nv_status)
        return -EINVAL;
    *nv_status = test_rom_acpi.status;
    if (test_rom_acpi.rc != 0)
        return test_rom_acpi.rc;
    if (offset && offset == test_rom_acpi.fail_once) {
        test_rom_acpi.fail_once = 0;
        *nv_status = 0xffff; /* NV_ERR_GENERIC */
        return 0;
    }
    if (test_rom_acpi.calls == test_rom_acpi.fail_call) {
        *nv_status = 0xffff; /* NV_ERR_GENERIC */
        return 0;
    }
    if (test_rom_acpi.status == 0 && destination) {
        unsigned char *out = (unsigned char *)destination;
        if (test_rom_acpi.image) {
            if ((size_t)offset > test_rom_acpi.image_len ||
                (size_t)bytes > test_rom_acpi.image_len - (size_t)offset) {
                *nv_status = 0xffff; /* NV_ERR_GENERIC */
                return 0;
            }
            for (u32 i = 0; i < bytes; i++)
                out[i] = test_rom_acpi.image[(size_t)offset + i];
        } else {
            for (u32 i = 0; i < bytes; i++)
                out[i] = (unsigned char)(test_rom_acpi.fill + (i & 0xff));
        }
    }
    return 0;
}
void nv_rs_hwmon_set_limits(u32 gpu_id, u32 power_cap_mw, u32 temp_max_c, u32 temp_crit_c)
{
    (void)gpu_id; (void)power_cap_mw; (void)temp_max_c; (void)temp_crit_c;
}
static u32 last_power_cap_mw;
void nv_rs_rmapi_set_power_cap_mw(u32 gpu_id, u32 power_cap_mw)
{
    (void)gpu_id;
    last_power_cap_mw = power_cap_mw;
}
u32 nv_rs_test_last_power_cap_mw(void) { return last_power_cap_mw; }
void nv_rs_rmapi_set_gcx_support(u32 gpu_id, bool gc6, bool gcoff)
{
    (void)gpu_id; (void)gc6; (void)gcoff;
}

struct nv_rs_fast_nonstall_entry {
    u32 gpu_id;
    u32 slot_mask;
    u64 owner;
};

struct nv_rs_fast_nonstall_gpu {
    u32 gpu_id;
    u32 fallback_mask;
};

struct nv_rs_fast_nonstall_unposted {
    u32 gpu_id;
    u32 mask;
};

#define NV_RS_TEST_FAST_NONSTALL_MAX 64u
#define NV_RS_TEST_FAST_NONSTALL_MAX_GPUS 32u
#define NV_RS_TEST_POST_LOG_MAX 128u

static pthread_mutex_t fast_nonstall_lock = PTHREAD_MUTEX_INITIALIZER;
static struct nv_rs_fast_nonstall_entry fast_nonstall_entries[NV_RS_TEST_FAST_NONSTALL_MAX];
static struct nv_rs_fast_nonstall_gpu fast_nonstall_gpus[NV_RS_TEST_FAST_NONSTALL_MAX_GPUS];
static u32 fast_nonstall_count;
static u32 fast_nonstall_gpu_count;
static bool fast_nonstall_has_async;
static bool fast_nonstall_overflow;
static bool fast_nonstall_ready;
static struct nv_rs_fast_nonstall_unposted fast_nonstall_unposted[NV_RS_TEST_FAST_NONSTALL_MAX_GPUS];
static u32 fast_nonstall_unposted_count;
static u32 fast_nonstall_unposted_all;
static u64 fast_nonstall_posts[NV_RS_TEST_POST_LOG_MAX];
static u32 fast_nonstall_post_count;

static void fast_nonstall_mark_unposted_locked(u32 gpu_id, u32 mask)
{
    if (!mask)
        return;
    for (u32 i = 0; i < fast_nonstall_unposted_count; i++) {
        if (fast_nonstall_unposted[i].gpu_id == gpu_id) {
            fast_nonstall_unposted[i].mask |= mask;
            return;
        }
    }
    if (fast_nonstall_unposted_count < NV_RS_TEST_FAST_NONSTALL_MAX_GPUS) {
        fast_nonstall_unposted[fast_nonstall_unposted_count].gpu_id = gpu_id;
        fast_nonstall_unposted[fast_nonstall_unposted_count].mask = mask;
        fast_nonstall_unposted_count++;
    } else {
        fast_nonstall_unposted_all |= mask;
    }
}

void nv_rs_rmapi_file_post(u64 owner)
{
    if (fast_nonstall_post_count < NV_RS_TEST_POST_LOG_MAX)
        fast_nonstall_posts[fast_nonstall_post_count++] = owner;
}

bool nv_rs_rmapi_file_post_data(u64 owner, u32 h_object, u32 notify_index, u32 info32, uint16_t info16)
{
    (void)owner;
    (void)h_object;
    (void)notify_index;
    (void)info32;
    (void)info16;
    return true;
}

void nv_rs_rmapi_nonstall_fast_sync(const struct nv_rs_fast_nonstall_entry *entries,
                                    u32 count,
                                    const struct nv_rs_fast_nonstall_gpu *gpus,
                                    u32 gpu_count,
                                    bool has_async,
                                    bool overflow)
{
    u32 n_ent = count > NV_RS_TEST_FAST_NONSTALL_MAX ? NV_RS_TEST_FAST_NONSTALL_MAX : count;
    u32 n_gpu = gpu_count > NV_RS_TEST_FAST_NONSTALL_MAX_GPUS
                    ? NV_RS_TEST_FAST_NONSTALL_MAX_GPUS
                    : gpu_count;

    if (pthread_mutex_lock(&fast_nonstall_lock))
        abort();
    fast_nonstall_has_async = has_async;
    if (overflow || count > NV_RS_TEST_FAST_NONSTALL_MAX ||
        gpu_count > NV_RS_TEST_FAST_NONSTALL_MAX_GPUS) {
        fast_nonstall_overflow = true;
        fast_nonstall_count = 0;
        fast_nonstall_gpu_count = 0;
    } else {
        fast_nonstall_overflow = false;
        for (u32 i = 0; i < n_ent; i++)
            fast_nonstall_entries[i] = entries[i];
        for (u32 i = 0; i < n_gpu; i++)
            fast_nonstall_gpus[i] = gpus[i];
        fast_nonstall_count = n_ent;
        fast_nonstall_gpu_count = n_gpu;
    }
    fast_nonstall_ready = true;
    if (pthread_mutex_unlock(&fast_nonstall_lock))
        abort();
}

void nv_rs_rmapi_nonstall_fast_invalidate(void)
{
    if (pthread_mutex_lock(&fast_nonstall_lock))
        abort();
    fast_nonstall_ready = false;
    if (pthread_mutex_unlock(&fast_nonstall_lock))
        abort();
}

u32 nv_rs_rmapi_fast_post_nonstall(u32 gpu_id, u32 mask)
{
    u32 remaining = 0;

    if (!mask)
        return 0;
    if (pthread_mutex_lock(&fast_nonstall_lock))
        abort();
    if (!fast_nonstall_ready || fast_nonstall_overflow) {
        fast_nonstall_mark_unposted_locked(gpu_id, mask);
        if (pthread_mutex_unlock(&fast_nonstall_lock))
            abort();
        return mask;
    }
    for (u32 i = 0; i < fast_nonstall_count; i++) {
        if (fast_nonstall_entries[i].gpu_id == gpu_id &&
            (fast_nonstall_entries[i].slot_mask & mask) != 0) {
            nv_rs_rmapi_file_post(fast_nonstall_entries[i].owner);
        }
    }
    if (fast_nonstall_has_async) {
        remaining = mask;
    } else {
        for (u32 i = 0; i < fast_nonstall_gpu_count; i++) {
            if (fast_nonstall_gpus[i].gpu_id == gpu_id) {
                remaining = mask & fast_nonstall_gpus[i].fallback_mask;
                break;
            }
        }
    }
    if (pthread_mutex_unlock(&fast_nonstall_lock))
        abort();
    return remaining;
}

u32 nv_rs_rmapi_nonstall_fast_take_unposted(u32 gpu_id, u32 mask)
{
    u32 unposted = 0;

    if (!mask)
        return 0;
    if (pthread_mutex_lock(&fast_nonstall_lock))
        abort();
    if (fast_nonstall_unposted_all != 0) {
        unposted |= fast_nonstall_unposted_all & mask;
        fast_nonstall_unposted_all &= ~mask;
    }
    for (u32 i = 0; i < fast_nonstall_unposted_count; i++) {
        if (fast_nonstall_unposted[i].gpu_id == gpu_id) {
            unposted |= fast_nonstall_unposted[i].mask & mask;
            fast_nonstall_unposted[i].mask &= ~mask;
            if (fast_nonstall_unposted[i].mask == 0) {
                fast_nonstall_unposted[i] =
                    fast_nonstall_unposted[--fast_nonstall_unposted_count];
            }
            break;
        }
    }
    if (pthread_mutex_unlock(&fast_nonstall_lock))
        abort();
    return unposted;
}

void nv_rs_test_fast_nonstall_reset(void)
{
    if (pthread_mutex_lock(&fast_nonstall_lock))
        abort();
    fast_nonstall_count = 0;
    fast_nonstall_gpu_count = 0;
    fast_nonstall_has_async = false;
    fast_nonstall_overflow = false;
    fast_nonstall_ready = false;
    fast_nonstall_unposted_count = 0;
    fast_nonstall_unposted_all = 0;
    fast_nonstall_post_count = 0;
    if (pthread_mutex_unlock(&fast_nonstall_lock))
        abort();
}

void nv_rs_test_fast_nonstall_clear_posts(void)
{
    if (pthread_mutex_lock(&fast_nonstall_lock))
        abort();
    fast_nonstall_post_count = 0;
    if (pthread_mutex_unlock(&fast_nonstall_lock))
        abort();
}

bool nv_rs_test_fast_nonstall_is_ready(void)
{
    bool ready;
    if (pthread_mutex_lock(&fast_nonstall_lock))
        abort();
    ready = fast_nonstall_ready;
    if (pthread_mutex_unlock(&fast_nonstall_lock))
        abort();
    return ready;
}

u32 nv_rs_test_fast_nonstall_posted_count(u64 owner)
{
    u32 count = 0;
    if (pthread_mutex_lock(&fast_nonstall_lock))
        abort();
    for (u32 i = 0; i < fast_nonstall_post_count; i++) {
        if (fast_nonstall_posts[i] == owner)
            count++;
    }
    if (pthread_mutex_unlock(&fast_nonstall_lock))
        abort();
    return count;
}

u32 nv_rs_test_fast_nonstall_total_posts(void)
{
    u32 total;
    if (pthread_mutex_lock(&fast_nonstall_lock))
        abort();
    total = fast_nonstall_post_count;
    if (pthread_mutex_unlock(&fast_nonstall_lock))
        abort();
    return total;
}
bool nv_rs_rmapi_gp104_ce_config(u32, u32 *) { return false; }
u64 nv_rs_rmapi_os_ctl_fd_owner(int) { return 0; }
u64 nv_rs_rmapi_os_file_owner(void *filp) { (void)filp; return 0; }
u32 nv_rs_rmapi_os_ns_pid(u32 pid) { return pid; }
void nv_rs_rmapi_os_sleep_us(u32) {}
bool nv_rs_rmapi_userd_block_available(u32, u32, u64) { return false; }
void nv_rs_uvm_fault_poll_start(void) {}
void nv_rs_uvm_fault_poll_r620(bool on) { (void)on; }
static _Thread_local bool fail_next_uvm_procfs_add;
static _Thread_local bool skip_uvm_procfs_add;
static _Thread_local u32 uvm_procfs_add_calls;
static _Thread_local u32 uvm_procfs_remove_calls;
static _Thread_local u32 uvm_procfs_last_gpu_id;
static _Thread_local u64 uvm_procfs_added_retained[32];

void nv_rs_test_fail_next_uvm_procfs_add(void)
{
    fail_next_uvm_procfs_add = true;
}

/* A foreign tree owns the path: add_gpu publishes nothing and returns nonzero. */
void nv_rs_test_skip_uvm_procfs_add(bool skip)
{
    skip_uvm_procfs_add = skip;
}

void nv_rs_test_uvm_procfs_calls(u32 *add, u32 *remove)
{
    *add = uvm_procfs_add_calls;
    *remove = uvm_procfs_remove_calls;
}

/* The gpu_id the last add_gpu was asked to resolve the device of. */
u32 nv_rs_test_uvm_procfs_last_gpu_id(void)
{
    return uvm_procfs_last_gpu_id;
}

/* The retained_count the last add_gpu of `slot` was given. */
u64 nv_rs_test_uvm_procfs_added_retained(u32 slot)
{
    return slot < 32 ? uvm_procfs_added_retained[slot] : 0;
}

int nv_rs_uvm_procfs_add_gpu(u32 slot, u32, u32 gpu_id, const uint8_t *, u64 retained, const void *)
{
    uvm_procfs_add_calls++;
    uvm_procfs_last_gpu_id = gpu_id;
    if (slot < 32)
        uvm_procfs_added_retained[slot] = retained;
    if (fail_next_uvm_procfs_add) {
        fail_next_uvm_procfs_add = false;
        return -ENOMEM;
    }
    return skip_uvm_procfs_add ? 1 : 0;
}

void nv_rs_uvm_procfs_set_retained(u32, u64) {}
void nv_rs_uvm_procfs_remove_gpu(u32)
{
    uvm_procfs_remove_calls++;
}
void nv_rs_uvm_fault_poll_r620_abandon(void) { }
void nv_rs_uvm_hmm_tree_gone(u32 gpu_id, u64 va_space) { (void)gpu_id; (void)va_space; }
void nv_rs_uvm_hmm_tree_held(u32 gpu_id, u64 va_space) { (void)gpu_id; (void)va_space; }
static _Thread_local bool fail_uvm_hmm_range_taken;
static _Thread_local u32 uvm_hmm_ranges_taken;
/* While set, no retirement of the pageable pages under a new range is confirmed. */
void nv_rs_test_fail_uvm_hmm_range_taken(bool fail) { fail_uvm_hmm_range_taken = fail; }
u32 nv_rs_test_uvm_hmm_ranges_taken(void) { return uvm_hmm_ranges_taken; }
bool nv_rs_uvm_hmm_range_taken(u32 gpu_id, u64 va_space, u64 start, u64 end)
{
    (void)gpu_id;
    (void)va_space;
    (void)start;
    (void)end;
    uvm_hmm_ranges_taken++;
    return !fail_uvm_hmm_range_taken;
}
void nv_rs_uvm_hmm_tree_lost(u32 gpu_id, u64 va_space) { (void)gpu_id; (void)va_space; }
void nv_rs_uvm_hmm_gpu_quiesced(u32 gpu_id) { (void)gpu_id; }
void nv_rs_uvm_gpu_unpublished(u32 gpu_id) { (void)gpu_id; }
static u32 uvm_drains_scheduled;
void nv_rs_uvm_schedule_deferred_drain(void) { uvm_drains_scheduled++; }
u32 nv_rs_test_uvm_drains_scheduled(void) { return uvm_drains_scheduled; }

#define UNEXPECTED_KERNEL_CALL(result, name, ...) \
    result name(__VA_ARGS__) \
    { \
        fputs("unexpected kernel call: " #name "\n", stderr); \
        abort(); \
    }

static _Thread_local struct {
    bool active;
    u32 tgid;
    u64 start_time;
    u32 uid;
    int nice;
    bool has_desktop_cap;
} test_current_task;

void nv_rs_test_set_current_task(
    bool active, u32 tgid, u64 start_time, u32 uid, int nice, bool has_desktop_cap)
{
    test_current_task.active = active;
    test_current_task.tgid = tgid;
    test_current_task.start_time = start_time;
    test_current_task.uid = uid;
    test_current_task.nice = nice;
    test_current_task.has_desktop_cap = has_desktop_cap;
}

#define CURRENT_TASK_STUB(result, name, field) \
    result name(void) \
    { \
        if (test_current_task.active) \
            return test_current_task.field; \
        fputs("unexpected kernel call: " #name "\n", stderr); \
        abort(); \
    }

UNEXPECTED_KERNEL_CALL(void, nv_rs_uvm_dev_put, void *)
CURRENT_TASK_STUB(u32, nv_rs_current_tgid, tgid)
UNEXPECTED_KERNEL_CALL(void, nv_rs_ga10x_bug_check, void *, u32, const uint8_t *, u32)
CURRENT_TASK_STUB(u64, nv_rs_current_start_time, start_time)
CURRENT_TASK_STUB(u32, nv_rs_current_uid, uid)
/* no task set up: a client gets no OS security token (NO_EUID) */
u32 nv_rs_current_euid(void) { return test_current_task.active ? test_current_task.uid : (u32)-1; }
CURRENT_TASK_STUB(int, nv_rs_current_nice, nice)
CURRENT_TASK_STUB(bool, nv_rs_current_has_desktop_cap, has_desktop_cap)
void nv_rs_current_comm(uint8_t *out, size_t len) { if (len) out[0] = 0; }
UNEXPECTED_KERNEL_CALL(void, nv_rs_gsp_radix3_abandon_pci, void *)
UNEXPECTED_KERNEL_CALL(void, nv_rs_gsp_radix3_free, void *)
UNEXPECTED_KERNEL_CALL(u64, nv_rs_gsp_radix3_page, const void *, size_t)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_pause_user_mappings, u32, bool)
UNEXPECTED_KERNEL_CALL(int, nv_rs_sleep_buffer_alloc, void *, u64, void **)
UNEXPECTED_KERNEL_CALL(void, nv_rs_sleep_buffer_free, void *)
UNEXPECTED_KERNEL_CALL(void, nv_rs_sleep_buffer_abandon, void *, u32)
void nv_rs_sleep_buffer_free_abandoned(u32 gpu_id) { (void)gpu_id; }
void nv_rs_sleep_buffer_retain_abandoned(u32 gpu_id) { (void)gpu_id; }
UNEXPECTED_KERNEL_CALL(u64, nv_rs_sleep_buffer_chunk, const void *, size_t, u64 *)
UNEXPECTED_KERNEL_CALL(void, nv_rs_sleep_buffer_sync, void *, bool)
UNEXPECTED_KERNEL_CALL(void *, nv_rs_sleep_buffer_at, const void *, u64)
UNEXPECTED_KERNEL_CALL(void, nv_rs_sleep_buffer_fill, void *, u64)
UNEXPECTED_KERNEL_CALL(u64, nv_rs_sleep_buffer_mismatches, const void *, u64)
UNEXPECTED_KERNEL_CALL(int, nv_rs_gsp_radix3_alloc, void *, const uint8_t *, size_t, u64 *, void **)
UNEXPECTED_KERNEL_CALL(int, nv_rs_gsp_queue_alloc, void *, u32, u32, u64 *, uint8_t **, size_t *, u32 *, void **)
UNEXPECTED_KERNEL_CALL(void, nv_rs_gsp_queue_sync_write, void *)
UNEXPECTED_KERNEL_CALL(void, nv_rs_gsp_queue_sync_write_range, void *, size_t, size_t)
UNEXPECTED_KERNEL_CALL(void, nv_rs_gsp_queue_sync_page, void *, size_t)
UNEXPECTED_KERNEL_CALL(void, nv_rs_gsp_queue_sync_read, void *)
UNEXPECTED_KERNEL_CALL(void, nv_rs_gsp_queue_sync_read_range, void *, size_t, size_t)
UNEXPECTED_KERNEL_CALL(void, nv_rs_gsp_queue_free, void *)
UNEXPECTED_KERNEL_CALL(void, nv_rs_gsp_queue_abandon_pci, void *)
UNEXPECTED_KERNEL_CALL(int, nv_rs_gsp_pci_info, void *, void *)
UNEXPECTED_KERNEL_CALL(int, nv_rs_gsp_read_vbios, void *, uint8_t *, size_t, size_t *)
void nv_rs_gsp_log(void *, u32, u32, u32) {}
static bool test_gr_reset_armed = false;
static int test_gr_reset_rc = 0;
static u32 test_gr_reset_calls = 0;
static bool test_gr_reset_in_flight = false;
void nv_rs_test_gr_reset_arm(bool armed, int rc)
{
    test_gr_reset_armed = armed;
    test_gr_reset_rc = rc;
    test_gr_reset_calls = 0;
}
void nv_rs_test_gr_reset_set_in_flight(bool in_flight)
{
    test_gr_reset_in_flight = in_flight;
}
u32 nv_rs_test_gr_reset_calls(void) { return test_gr_reset_calls; }
int nv_rs_runtime_request_gr_reset(void *pci)
{
    (void)pci;
    if (!test_gr_reset_armed) {
        fprintf(stderr, "unexpected kernel call: nv_rs_runtime_request_gr_reset\n");
        abort();
    }
    test_gr_reset_calls++;
    return test_gr_reset_rc;
}
UNEXPECTED_KERNEL_CALL(int, nv_rs_ga10x_bar0_write_sysmem_ptes, void *, u64, const u64 *, u64, u32)
UNEXPECTED_KERNEL_CALL(int, nv_rs_ga10x_bar0_write_vram_ptes, void *, u64, u64, u64, u64, u32)
/* Armed: a port without PCIe link registers. Every word reads 0, which the callers take as "not known". */
static bool test_link_caps_armed = false;
void nv_rs_test_link_caps_arm(bool armed) { test_link_caps_armed = armed; }
void nv_rs_ga10x_link_caps(void *pci, u32 *gpu, u32 *root, u32 *gpu_ctrl_status, u32 *root_ctrl_status, u32 *irq)
{
    (void)pci;
    if (!test_link_caps_armed) {
        fputs("unexpected kernel call: nv_rs_ga10x_link_caps\n", stderr);
        abort();
    }
    *gpu = *root = *gpu_ctrl_status = *root_ctrl_status = *irq = 0;
}
UNEXPECTED_KERNEL_CALL(int, nv_rs_irq_arm, void *)
UNEXPECTED_KERNEL_CALL(int, nv_rs_irq_bind, void *, const struct nv_rs_irq_ops *, void *)
UNEXPECTED_KERNEL_CALL(int, nv_rs_irq_close, void *)
UNEXPECTED_KERNEL_CALL(int, nv_rs_irq_close_lost, void *)
UNEXPECTED_KERNEL_CALL(int, nv_rs_irq_quiesce, void *)
UNEXPECTED_KERNEL_CALL(u64, nv_rs_os_cpu_clock, u32)
UNEXPECTED_KERNEL_CALL(int, nv_rs_pci_bar1_map, void *, u64, u64)
UNEXPECTED_KERNEL_CALL(int, nv_rs_pci_bar1_read32, void *, u64, u32 *)
UNEXPECTED_KERNEL_CALL(void, nv_rs_pci_bar1_unmap, void *)
/* A BAR1 window whose word at window offset `o` reads `0x5 << 60 | o / 8`: a test of the block read sees the offset,
 * the count and the order of the words it gets. */
int nv_rs_pci_bar1_wc_read_block(void *pci, u64 rel_off, u64 *vals, u32 count)
{
    (void)pci;
    for (u32 i = 0; i < count; i++)
        vals[i] = 0x5000000000000000ULL | (rel_off / 8 + i);
    return 0;
}

UNEXPECTED_KERNEL_CALL(int, nv_rs_pci_bar1_wc_fill32, void *, u64, u32, u32)
UNEXPECTED_KERNEL_CALL(int, nv_rs_pci_bar1_wc_write_words, void *, u64, const u32 *, u32)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_put_tgid, void *)
/* The BAR1 window read (`drain_bar1_wc`): reads zero, or fails with the code `fixture_bar1_read_fails` set. */
static int bar1_read_rc;
void fixture_bar1_read_fails(int rc)
{
    bar1_read_rc = rc;
}
int nv_rs_pci_bar1_wc_read64(void *pci, u64 offset, u64 *value)
{
    (void)pci;
    (void)offset;
    if (bar1_read_rc)
        return bar1_read_rc;
    *value = 0;
    return 0;
}
UNEXPECTED_KERNEL_CALL(void, nv_rs_pci_bar1_wc_unmap, void *)
UNEXPECTED_KERNEL_CALL(int, nv_rs_pci_bar1_wc_write64, void *, u64, u64)
UNEXPECTED_KERNEL_CALL(int, nv_rs_pci_bar1_wc_write64_batch, void *, u64, const u64 *, u32)
UNEXPECTED_KERNEL_CALL(int, nv_rs_pci_bar1_wc_zero64_batch, void *, u64, u32)
UNEXPECTED_KERNEL_CALL(int, nv_rs_pci_bar1_wc_write_sysmem_ptes, void *, u64, const u64 *, u64, u32)
UNEXPECTED_KERNEL_CALL(int, nv_rs_pci_bar1_wc_write_vram_ptes, void *, u64, u64, u64, u64, u32)
UNEXPECTED_KERNEL_CALL(int, nv_rs_pci_bar1_write32, void *, u64, u32)
UNEXPECTED_KERNEL_CALL(int, nv_rs_pci_bar1_zero, void *, u64, u64)
// GSP registers of the 615 status queue fixture (`fixture_gsp_regs(true)`): written values read back, unwritten
// ones read as zero. Off, no register is read and the 580 GSP queue fixture only rings the command doorbell.
#define NV_RS_TEST_GSP_REGS 64u
static bool gsp_regs_on;
/* A PCI handle of the DMA fixture that reaches these registers too; access through any other one aborts. */
static void *gsp_regs_pci;
/* One failing register read (`fixture_gsp_read_fails_once`): the next read of that offset returns the code. */
static u64 gsp_read_fail_offset;
static int gsp_read_fail_rc;
void fixture_gsp_read_fails_once(u64 offset, int rc)
{
    gsp_read_fail_offset = offset;
    gsp_read_fail_rc = rc;
}
static bool tlb_inv_stuck;
static unsigned gsp_reg_count;
static u64 gsp_reg_offsets[NV_RS_TEST_GSP_REGS];
static u32 gsp_reg_values[NV_RS_TEST_GSP_REGS];
void fixture_gsp_regs(bool on)
{
    gsp_regs_on = on;
    tlb_inv_stuck = false;
    gsp_reg_count = 0;
    gsp_regs_pci = NULL;
}
void fixture_gsp_regs_of(void *pci) { gsp_regs_pci = pci; }
static bool gsp_regs_refuse(void *pci) { return pci && pci != gsp_regs_pci; }
struct nv_rs_pci;
bool nv_rs_pci_is_removed(struct nv_rs_pci *pci);
/* As nv_rs_pci_irq_access of the adapter, which reaches no register of a removed GPU. */
static bool gsp_regs_removed(void *pci) { return pci && nv_rs_pci_is_removed(pci); }
void fixture_tlb_invalidate_stuck(bool stuck)
{
    tlb_inv_stuck = stuck;
    if (!stuck && gsp_regs_on) {
        for (unsigned i = 0; i < gsp_reg_count; i++) {
            if (gsp_reg_offsets[i] == 0x00b830b0u)
                gsp_reg_values[i] &= ~(1u << 31);
        }
    }
}
/* Whether the register at `offset` was read or written since the window was last switched on. */
bool fixture_gsp_reg_touched(u64 offset);
bool fixture_gsp_reg_touched(u64 offset)
{
    for (unsigned i = 0; i < gsp_reg_count; i++)
        if (gsp_reg_offsets[i] == offset)
            return true;
    return false;
}
static u32 *gsp_reg(u64 offset)
{
    for (unsigned i = 0; i < gsp_reg_count; i++)
        if (gsp_reg_offsets[i] == offset)
            return &gsp_reg_values[i];
    if (gsp_reg_count == NV_RS_TEST_GSP_REGS)
        abort();
    gsp_reg_offsets[gsp_reg_count] = offset;
    gsp_reg_values[gsp_reg_count] = 0;
    return &gsp_reg_values[gsp_reg_count++];
}
int nv_rs_ga10x_bar0_fill32(void *pci, u64 offset, u32 value, u32 count)
{
    (void)offset;
    (void)value;
    (void)count;
    if (pci || !gsp_regs_on) {
        fputs("unexpected kernel call: nv_rs_ga10x_bar0_fill32\n", stderr);
        abort();
    }
    return 0;
}
int nv_rs_pci_read32_irq(void *pci, u64 offset, u32 *value)
{
    if (gsp_regs_refuse(pci) || !gsp_regs_on) {
        fputs("unexpected kernel call: nv_rs_pci_read32_irq\n", stderr);
        abort();
    }
    if (gsp_regs_removed(pci))
        return -ENODEV;
    if (gsp_read_fail_rc && offset == gsp_read_fail_offset) {
        int rc = gsp_read_fail_rc;
        gsp_read_fail_rc = 0;
        return rc;
    }
    *value = *gsp_reg(offset);
    return 0;
}
/* The VF invalidate lock (pci_adapter.c): the unit tests run one thread on a fake adapter. */
void nv_rs_pci_mmu_invalidate_lock(void *pci)
{
    (void)pci;
}
void nv_rs_pci_mmu_invalidate_unlock(void *pci)
{
    (void)pci;
}
int nv_rs_pci_write32_irq(void *pci, u64 offset, u32 value)
{
    if (gsp_regs_refuse(pci))
        abort();
    if (gsp_regs_removed(pci))
        return -ENODEV;
    if (gsp_regs_on) {
        if (offset == 0x00070000u)
            value = 0;
        else if (offset == 0x00b830b0u && !tlb_inv_stuck)
            value &= ~(1u << 31);
        *gsp_reg(offset) = value;
        return 0;
    }
    if (offset != 0x110c00 || value)
        abort();
    return 0;
}
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_os_abandon_pages, u64)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_acquire_cap, u32, int, u64 *)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_engine_events_now, void)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_add_context, int, u32, u64, u64, u32, u64)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_alloc_pages, u64, u64, bool, u32, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_alloc_gtt, u32, u64, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_alloc_rusd, u32, u64, u64 *, u64 *)
/* Pages given back through nv_rs_rmapi_os_free_pages, counted for the release tests. */
static unsigned long freed_page_calls;
void nv_rs_rmapi_os_free_pages(u64 pages)
{
    (void)pages;
    freed_page_calls++;
}
unsigned long fixture_freed_pages(void);
unsigned long fixture_freed_pages(void)
{
    return freed_page_calls;
}
UNEXPECTED_KERNEL_CALL(u64, nv_rs_rmapi_os_kernel_address, u64)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_kernel_cmpxchg_u32, u32, u64, u64, u32, u32, u32 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_kernel_cmpxchg_u64, u32, u64, u64, u64, u64, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_kernel_map, u64, u64)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_kernel_map_register, u32, u64, u64, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_kernel_map_va, u64, u64, u64, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_kernel_map_video, u32, u64, u64, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_kernel_read, u32, u64, u64, uint8_t *, size_t)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_kernel_read_u64, u64, u64, u64 *)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_os_kernel_unmap, u64)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_os_kernel_unmap_io, u64)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_os_kernel_unmap_video, u64)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_kernel_video_phys, u32, u64, u64, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_lock_user_pages, u64, u64, bool, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_map_doorbell, u32, u64, u64, int, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_map_pascal_userd, u32, u64, u64, int, u64, u32, u64 *, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_map_register, u32, u64, u64, bool, int, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_map_video, u32, u64, u64, int, u64 *, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_map_video_dyn, u32, const struct nv_rs_extent *, size_t, bool, u64, int, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_map_video_scatter, u32, u64, const struct nv_rs_extent *, size_t, int, u64 *, u64 *)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_os_revoke_bar1_cookie, u32, u64)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_dyn_bar1_ready, u32, u64)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_bar1_static_ready, u32, u64)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_bar1_static_clear, u32)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_note_kernel_status, u32, u32, u32)
UNEXPECTED_KERNEL_CALL(bool, nv_rs_rmapi_dyn_bar1_is_live, u32)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_drop_revoked_dmabuf_pins, u32)
UNEXPECTED_KERNEL_CALL(int, nv_rs_rmapi_os_acquire_kms_pages, u64, u64, void **, u32 *, u32 *, u64 *)
static _Thread_local bool test_page_dma_batch;
void nv_rs_test_page_dma_batch(bool on) { test_page_dma_batch = on; }
u32 nv_rs_rmapi_os_page_dma_batch(u32, u64 token, u64 start, u64 count, u64 *out)
{
    if (!test_page_dma_batch) {
        fputs("unexpected kernel call: nv_rs_rmapi_os_page_dma_batch\n", stderr);
        abort();
    }
    for (u64 i = 0; i < count; i++)
        out[i] = token + (start + i) * 0x1000;
    return 0;
}
/* The same contiguous addresses as the batch above, in one answer. */
u32 nv_rs_rmapi_os_dma_single_seg(u32 gpu, u64 token, u64 start, u64 count, u64 *base)
{
    (void)count;
    return nv_rs_rmapi_os_page_dma_batch(gpu, token, start, 1, base);
}
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_page_dma_peek_batch, u32, u64, u64, u64, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_page_structs, u64, void **, u32 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_match_offset, u64, u64, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_mem_check_atomic, u32, u64, u64, u64)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_mem_pin_atomic, u32, u64, u64, u64)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_os_mem_unpin_atomic, u64)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_os_release_cap, u64)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_os_release_retained, u64)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_retain_pages, u64)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_os_unlock_user_pages, u64)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_os_unmap_pascal_userd, u64)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_user_map, u64, u64, u32, u64 *)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_retire_pci_dma, void *)
UNEXPECTED_KERNEL_CALL(int, nv_rs_runtime_request_hshub_update, void *, u32, u32, u32, u32)
bool nv_rs_runtime_gr_reset_in_flight(void *pci) { (void)pci; return test_gr_reset_in_flight; }
UNEXPECTED_KERNEL_CALL(void, nv_rs_uvm_free_fault_ring, void *, void *, u64)
/* managed mmap: identity DMA; chunk allocation with an injectable failure after half of one chunk */
u64 nv_rs_uvm_cpu_to_dma(u32 gpu_id, void *cpu) { (void)gpu_id; return (uintptr_t)cpu; }
static _Thread_local u32 test_uvm_cached_dma_prefix_cap;
void nv_rs_test_uvm_cached_dma_prefix_cap(u32 cap) { test_uvm_cached_dma_prefix_cap = cap; }
int nv_rs_uvm_cached_dma_prefix(u32 gpu_id, void *const *cpu_pages, u64 first_dma, u32 count)
{
    if (!cpu_pages || !count || count > 32 || !first_dma)
        return -1;
    u32 limit = (test_uvm_cached_dma_prefix_cap && test_uvm_cached_dma_prefix_cap < count)
                    ? test_uvm_cached_dma_prefix_cap
                    : count;
    for (u32 i = 0; i < limit; i++) {
        if (!cpu_pages[i])
            return -1;
        u64 off = (u64)i * 4096ULL;
        if (first_dma > (~(u64)0) - off)
            return -1;
        if (nv_rs_uvm_cpu_to_dma(gpu_id, cpu_pages[i]) != first_dma + off)
            return -1;
    }
    return (int)limit;
}
static u32 test_uvm_inserted_pages;
static int test_uvm_insert_page_rc;
static u64 test_uvm_eager_budget = 16ULL * 1024 * 1024;
u32 test_uvm_insert_calls;
u32 test_uvm_insert_fail_call; /* 1-based, 0 never */

void nv_rs_test_uvm_mmap_reset(int insert_rc, u64 budget_bytes)
{
    test_uvm_inserted_pages = 0;
    test_uvm_insert_page_rc = insert_rc;
    test_uvm_eager_budget = budget_bytes;
    test_uvm_freed_count = 0;
}

u32 nv_rs_test_uvm_inserted_pages(void)
{
    return test_uvm_inserted_pages;
}

int nv_rs_uvm_alloc_insert_pages(void *vma, u64 addr, void **cpu_out, u32 count)
{
    bool fail = ++test_uvm_insert_calls == test_uvm_insert_fail_call;
    u32 i, n = fail ? count / 2 : count;

    if (!vma || (addr & 0xfffULL) || !count || count > 64)
        abort();
    for (i = 0; i < n; i++) {
        if (cpu_out[i] || !(cpu_out[i] = aligned_alloc(4096, 4096)))
            abort();
        memset(cpu_out[i], 0, 4096);
    }
    if (fail)
        return -ENOMEM;
    test_uvm_inserted_pages += count;
    return 0;
}

int nv_rs_uvm_insert_page(void *vma, u64 va, void *cpu)
{
    if (!vma || !cpu || (va & 0xfffULL))
        return -22;
    test_uvm_inserted_pages++;
    return test_uvm_insert_page_rc;
}

void nv_rs_uvm_cond_resched(void) {}

u64 nv_rs_uvm_eager_budget_bytes(void)
{
    return test_uvm_eager_budget;
}

static u32 test_os_pages_uc_calls;
static u32 test_os_pages_wc_calls;
static u32 test_os_pages_wb_calls;
static bool test_os_pages_uc_ok = true;
static bool test_os_pages_wc_ok = true;
static bool test_os_pages_wb_ok = true;

void nv_rs_test_os_pages_reset(bool uc_ok, bool wc_ok, bool wb_ok)
{
    test_os_pages_uc_calls = 0;
    test_os_pages_wc_calls = 0;
    test_os_pages_wb_calls = 0;
    test_os_pages_uc_ok = uc_ok;
    test_os_pages_wc_ok = wc_ok;
    test_os_pages_wb_ok = wb_ok;
}

void nv_rs_test_os_pages_counts(u32 *uc, u32 *wc, u32 *wb)
{
    if (uc)
        *uc = test_os_pages_uc_calls;
    if (wc)
        *wc = test_os_pages_wc_calls;
    if (wb)
        *wb = test_os_pages_wb_calls;
}

bool nv_rs_rmapi_os_pages_uc(void *pages, u64 count)
{
    (void)pages;
    (void)count;
    test_os_pages_uc_calls++;
    return test_os_pages_uc_ok;
}

bool nv_rs_rmapi_os_pages_wc(void *pages, u64 count)
{
    (void)pages;
    (void)count;
    test_os_pages_wc_calls++;
    return test_os_pages_wc_ok;
}

bool nv_rs_rmapi_os_pages_wb(void *pages, u64 count)
{
    (void)pages;
    (void)count;
    test_os_pages_wb_calls++;
    return test_os_pages_wb_ok;
}
bool nv_rs_acpi_nvpcf_present(void) { return false; }

int nv_rs_acpi_eval_nvpcf_dsm(u32 subfunc,
                              const uint8_t *in_buf,
                              uint16_t in_len,
                              uint8_t *out_buf,
                              uint16_t *inout_len)
{
    (void)subfunc;
    (void)in_buf;
    (void)in_len;
    (void)out_buf;
    (void)inout_len;
    return -95;
}
u32 nv_rs_pci_relaxed_ordering_mode(void)
{
    return 0;
}

bool nv_rs_pci_relaxed_ordering_active(void *pci)
{
    (void)pci;
    return false;
}

void nv_rs_hmm_lock(void) {}
void nv_rs_hmm_unlock(void) {}
