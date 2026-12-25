"""Compiled-C end-to-end tests for DP 1.4a DSC link training, teardown, rollback, Core EVO3/EVO4 pushbuffer emission, and DRM 31-bit clock validation."""

from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
MODESET_SOURCE = ROOT / "kernel-open/nvidia-modeset/nvidia_rs_modeset.c"
DRM_SOURCE = ROOT / "kernel-open/nvidia-drm/nvidia_rs_drm.c"
MODESET_FFI_SOURCE = ROOT / "src/nvidia/kernel/modeset_ffi.rs"
DP_DSC_SOURCE = ROOT / "src/nvidia/src/gpu/dp_dsc.rs"
LE_SOURCE = ROOT / "src/nvidia/src/le.rs"

MOCK_HEADER = r"""
#include <assert.h>
#include <errno.h>
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>

typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
typedef int32_t s32;
typedef int64_t s64;

#define ARRAY_SIZE(x) (sizeof(x) / sizeof((x)[0]))
#define NV_RS_KMS_MAX_HEADS 4U
#define NV_KMS_H_DISP_COMMON 0x00000073U
#define NV_KMS_H_NVDISPLAY   0x0000c770U
static void pr_info(const char *fmt, ...) { (void)fmt; }
static void pr_warn(const char *fmt, ...) { (void)fmt; }
#define pr_warn_ratelimited pr_info
#define msleep(ms) (sleep_calls++, last_sleep_ms = (ms))
#define ktime_get_boottime_ns() 0ULL
#define NV_RS_KMS_ABI_FLAG_GMC (1U << 0)
struct mutex { bool held; };
static void mutex_lock(struct mutex *m) { assert(!m->held); m->held = true; }
static void mutex_unlock(struct mutex *m) { assert(m->held); m->held = false; }
#define lockdep_assert_held(m) assert((m)->held)
#define __ffs(x) ((u32)__builtin_ctz(x))
static struct mutex nv_rs_kms_lock;
static struct mutex nv_rs_dp_sink_lock;
static bool dp_notify_lt;
static bool dp_manual_at_init;

#include "dp_sink_caps.h"

extern int nv_rs_modeset_calc_dp_sst_watermark(const u8 *dp_caps_raw, u32 dp_caps_len,
                                               u32 link_bw, u32 lanes, u64 pclk_hz,
                                               u32 hactive, u32 htotal, u32 bpc,
                                               u32 *out_tu_size, u32 *out_watermark,
                                               u32 *out_hblank_sym, u32 *out_vblank_sym);

static inline u64 div_u64(u64 dividend, u32 divisor) {
    return dividend / divisor;
}

struct nv_rs_kms_mode_timings {
    u32 pixel_clock_khz;
    u32 hdisplay;
    u32 hsync_start;
    u32 hsync_end;
    u32 htotal;
    u32 vdisplay;
    u32 vsync_start;
    u32 vsync_end;
    u32 vtotal;
    u32 flags;
};

struct nv_rs_modeset_dma_buf {
    void *cpu_va;
};

struct nv_rs_kms_device {
    u32 h_client;
    bool dp_manual_enabled;
    bool dp_uhbr_capable;
    struct {
        u32 core_channel_class;
        u32 rm_abi_flags;
    } caps;
    struct nv_rs_kms_dp_sink dp_sink[32];
    u32 dp_sink_gen[32];
    struct mutex conn_probe_lock, commit_lock, dp_aux_lock[32];
    struct nv_rs_modeset_dma_buf core_pb;
    u32 core_put;
    u32 dsc_teardown_sink_mask;
    u32 dsc_teardown_fec_mask;
    u32 dsc_teardown_fec_ready_mask;
    u32 dsc_disconnected_mask;
    u64 dsc_teardown_gen;
};

struct rm_event {
    u32 h_object;
    u32 cmd;
    u32 size;
    u32 arg0;
    u32 arg1;
    u32 arg2;
    u32 arg3;
    u8  payload[84];
};

static struct rm_event log_ev[128];
static u32 log_n;
static u32 sleep_calls, last_sleep_ms;

/* Configurable mock hardware / GSP-RM behavior. */
static bool mock_caps_620_ok = true;
static bool mock_caps_580_ok = true;
static u32  mock_max_link_rate = 4; /* HBR3 */
static u32  mock_dp_vers = 0x3;     /* DP 1.2 + DP 1.4 */
static u32  mock_uhbr_mask = 0;
static bool mock_fec_supported = true;
static bool mock_dsc_supported = true;
static u32  mock_aux_defer_once = 0;
static u32  mock_aux_defer_addr = 0x00060U;
static u32  mock_aux_retry_st = 0;
static u32  mock_aux_retry_ms = 5;
static u32  mock_aux_hard_err = 0;
static u32  mock_aux_short_read_max = 0;
static u32  mock_aux_short_write_max = 0;
static bool mock_aux_ret_zero_sz = false;
static bool mock_aux_clamp_oversize = false;
static u8   mock_aux_write_buf[16];
static bool mock_aux_sink_enable_lost_reply = false;
static bool mock_aux_sink_disable_fail = false;
static bool mock_aux_fec_ready_clear_fail = false;
static bool mock_aux_0e_fail = false;
static bool mock_aux_ext_caps_fail = false;
static bool mock_flush_enter_fail = false;
static bool mock_flush_exit_fail = false;
static u32  mock_dp_ctrl_err = 0;
static u32  mock_dp_ctrl_st = 0;
static u32  mock_dp_ctrl_override_data = 0; /* 0 = echo requested data */
static u32  mock_dp_ctrl_retry_ms = 0;
static u32  mock_dp_ctrl_fail_n = 0;
static u32  mock_downspread = 1; /* GET_CAPS byte 0x1d; 0 disables downspread */
static u32  mock_phy_repeater = 0; /* GET_CAPS byte 0x1a */
static u8   mock_dpcd_coding = 0x01; /* 0x2206 / 0x0006; bit 1 = 128b/132b */
static u8   mock_dpcd_uhbr_rates = 0x00;
static u8   mock_lttpr_byte = 0x00;
static u32  mock_manual_dp_st = 0;
static u32  mock_dfp_phy = 0;
static bool mock_dp_manual_enabled = false;
static bool mock_config_stream_fail = false;
static bool mock_fec_cfg_fail = false;
static bool mock_fec_disable_fail = false;
static bool mock_uhbr_fail = false;
/* Exact valid AW3225QF DPCD 0x60..0x6f bytes verified by Rust DpSinkDscCaps::parse_dpcd. */
static u8   mock_dpcd_60[16] = {
    0x01, 0x21, 0x02, 0x03, 0x2b, 0x04, 0x01, 0x00,
    0x00, 0x03, 0x0e, 0x06, 0x08, 0x00, 0x00, 0x00,
};
static u8   mock_dpcd_0e = 0x00;            /* TRAINING_AUX_RD_INTERVAL: bit 7 = EXTENDED_RX_CAP */
static u8   mock_dpcd_01[2] = { 0x1e, 0x84 }; /* Base HBR3 (0x1e), 4 lanes + EF */
static u8   mock_dpcd_2201[2] = { 0x1e, 0x84 }; /* Extended HBR3 (0x1e), 4 lanes + EF */
static u8   mock_dpcd_90 = 0x01;
static u8   mock_sink_dsc_enable = 0x00;
static u8   mock_sink_fec_ready = 0x00;
static bool mock_gpu_fec_enabled = false;

static void reset_mock(void) {
    memset(log_ev, 0, sizeof(log_ev));
    log_n = 0;
    sleep_calls = 0;
    last_sleep_ms = 0;
    mock_caps_620_ok = true;
    mock_caps_580_ok = true;
    mock_max_link_rate = 4;
    mock_dp_vers = 0x3;
    mock_uhbr_mask = 0;
    mock_fec_supported = true;
    mock_dsc_supported = true;
    mock_aux_defer_once = 0;
    mock_aux_defer_addr = 0x00060U;
    mock_aux_retry_st = 0;
    mock_aux_retry_ms = 5;
    mock_aux_hard_err = 0;
    mock_aux_short_read_max = 0;
    mock_aux_short_write_max = 0;
    mock_aux_ret_zero_sz = false;
    mock_aux_clamp_oversize = false;
    memset(mock_aux_write_buf, 0, sizeof(mock_aux_write_buf));
    mock_aux_sink_enable_lost_reply = false;
    mock_aux_sink_disable_fail = false;
    mock_aux_fec_ready_clear_fail = false;
    mock_aux_0e_fail = false;
    mock_aux_ext_caps_fail = false;
    mock_flush_enter_fail = false;
    mock_flush_exit_fail = false;
    mock_dp_ctrl_err = 0;
    mock_dp_ctrl_st = 0;
    mock_dp_ctrl_override_data = 0;
    mock_dp_ctrl_retry_ms = 0;
    mock_dp_ctrl_fail_n = 0;
    mock_downspread = 1;
    mock_phy_repeater = 0;
    mock_dpcd_coding = 0x01;
    mock_dpcd_uhbr_rates = 0x00;
    mock_lttpr_byte = 0x00;
    mock_manual_dp_st = 0;
    mock_dfp_phy = 0;
    mock_dp_manual_enabled = false;
    mock_config_stream_fail = false;
    mock_fec_cfg_fail = false;
    mock_fec_disable_fail = false;
    mock_uhbr_fail = false;
    mock_dpcd_0e = 0x00;
    mock_dpcd_01[0] = 0x1e;
    mock_dpcd_01[1] = 0x84;
    mock_dpcd_2201[0] = 0x1e;
    mock_dpcd_2201[1] = 0x84;
    mock_dpcd_90 = 0x01;
    mock_sink_dsc_enable = 0x00;
    mock_sink_fec_ready = 0x00;
    mock_gpu_fec_enabled = false;
}

static void reset_dev_masks(struct nv_rs_kms_device *dev) {
    dev->dp_manual_enabled = false;
    dev->dp_uhbr_capable = false;
    dev->caps.rm_abi_flags = 0;
    dev->dsc_teardown_sink_mask = 0;
    dev->dsc_teardown_fec_mask = 0;
    dev->dsc_teardown_fec_ready_mask = 0;
    memset(dev->dp_sink, 0, sizeof(dev->dp_sink));
    dp_notify_lt = false;
}

static u32 kms_rm_control(u32 h_client, u32 h_object, u32 cmd, void *params, u32 size) {
    u8 *p = (u8 *)params;
    assert(h_client != 0);
    assert(log_n < ARRAY_SIZE(log_ev));
    struct rm_event *ev = &log_ev[log_n++];
    ev->h_object = h_object;
    ev->cmd = cmd;
    ev->size = size;
    if (size <= sizeof(ev->payload))
        memcpy(ev->payload, p, size);

    if (cmd == 0x00731369U) { /* DP_GET_CAPS */
        if (size == 64U && !mock_caps_620_ok)
            return 0x2cU; /* NV_ERR_INVALID_PARAM_STRUCT */
        if (size == 60U && !mock_caps_580_ok)
            return 0x2cU;
        u32 dsc_off = (size >= 64U) ? 0x24U : 0x20U;
        u32 fmt = 0x3U, lbuf = 5U, rbuf = 6U, prec = 1U, slices = 4U, ldepth = 13U;
        memcpy(p + 0x08, &mock_max_link_rate, 4);
        memcpy(p + 0x0c, &mock_dp_vers, 4);
        memcpy(p + 0x10, &mock_uhbr_mask, 4);
        p[0x19] = mock_fec_supported ? 1U : 0U;
        p[0x1a] = mock_phy_repeater ? 1U : 0U;
        p[0x1d] = mock_downspread ? 1U : 0U;
        p[dsc_off] = mock_dsc_supported ? 1U : 0U;
        memcpy(p + dsc_off + 0x04, &fmt, 4);
        memcpy(p + dsc_off + 0x08, &lbuf, 4);
        memcpy(p + dsc_off + 0x0c, &rbuf, 4);
        memcpy(p + dsc_off + 0x10, &prec, 4);
        memcpy(p + dsc_off + 0x14, &slices, 4);
        memcpy(p + dsc_off + 0x18, &ldepth, 4);
        return 0U;
    }
    if (cmd == 0x00731341U) { /* DP_AUXCH_CTRL */
        u32 aux_cmd = 0, addr = 0, sz_in = 0;
        assert(size == 48U);
        memcpy(&aux_cmd, p + 0x0c, 4);
        memcpy(&addr, p + 0x10, 4);
        memcpy(&sz_in, p + 0x24, 4);
        ev->arg0 = aux_cmd;
        ev->arg1 = addr;
        ev->arg2 = sz_in;
        if (mock_aux_hard_err != 0U)
            return mock_aux_hard_err;
        if (mock_aux_defer_once > 0 && addr == mock_aux_defer_addr) {
            u32 reply = 0x2U, retry = mock_aux_retry_ms, sz_out = 0U;
            u32 st = mock_aux_retry_st;
            mock_aux_defer_once--;
            memcpy(p + 0x24, &sz_out, 4);
            memcpy(p + 0x28, &reply, 4);
            memcpy(p + 0x2c, &retry, 4);
            return st;
        }
        u32 nbytes = sz_in + 1U;
        u32 reply = 0U;
        if (mock_aux_ret_zero_sz) {
            u32 sz_out = 0U;
            memcpy(p + 0x24, &sz_out, 4);
            memcpy(p + 0x28, &reply, 4);
            return 0U;
        }
        if (aux_cmd == 0x09U) { /* Native READ */
            if (addr == 0x0000eU) {
                assert(nbytes == 1U);
                if (mock_aux_0e_fail)
                    return 0x1fU;
                p[0x14] = mock_dpcd_0e;
            } else if (addr == 0x00000U) {
                assert(nbytes == 16U);
                memset(p + 0x14, 0, 16);
                p[0x15] = mock_dpcd_01[0];
                p[0x16] = mock_dpcd_01[1];
            } else if (addr == 0x00001U) {
                assert(nbytes == 2U);
                memcpy(p + 0x14, mock_dpcd_01, 2);
            } else if (addr == 0x02200U) {
                assert(nbytes == 16U);
                if (mock_aux_ext_caps_fail)
                    return 0x1fU;
                memset(p + 0x14, 0, 16);
                p[0x15] = mock_dpcd_2201[0];
                p[0x16] = mock_dpcd_2201[1];
            } else if (addr == 0x02201U) {
                assert(nbytes == 2U);
                if (mock_aux_ext_caps_fail)
                    return 0x1fU;
                memcpy(p + 0x14, mock_dpcd_2201, 2);
            } else if (addr == 0x02206U || addr == 0x00006U) {
                assert(nbytes == 1U);
                p[0x14] = mock_dpcd_coding;
            } else if (addr == 0x02215U) {
                assert(nbytes == 1U);
                p[0x14] = mock_dpcd_uhbr_rates;
            } else if (addr == 0xf0000U) {
                assert(nbytes == 3U);
                memset(p + 0x14, 0, 3);
                p[0x16] = mock_lttpr_byte;
            } else if (addr >= 0x00060U && addr < 0x00070U) {
                u32 off = addr - 0x00060U;
                assert(off + nbytes <= 16U);
                if (mock_aux_short_read_max > 0U && nbytes > mock_aux_short_read_max)
                    nbytes = mock_aux_short_read_max;
                memcpy(p + 0x14, mock_dpcd_60 + off, nbytes);
            } else if (addr == 0x00090U) {
                assert(nbytes == 1U);
                p[0x14] = mock_dpcd_90;
            } else {
                return 0x1fU;
            }
        } else if (aux_cmd == 0x08U) { /* Native WRITE */
            ev->arg3 = p[0x14];
            if (addr >= 0x00300U && addr < 0x00310U) {
                u32 off = addr - 0x00300U;
                assert(off + nbytes <= 16U);
                if (mock_aux_short_write_max > 0U && nbytes > mock_aux_short_write_max)
                    nbytes = mock_aux_short_write_max;
                memcpy(mock_aux_write_buf + off, p + 0x14, nbytes);
            } else if (addr == 0x00160U) {
                assert(nbytes == 1U);
                if (p[0x14] == 0x01U && mock_aux_sink_enable_lost_reply) {
                    /* Sink received DSC_ENABLE=1, but RM reply was lost! */
                    mock_sink_dsc_enable = 0x01U;
                    return 0x1fU;
                }
                if (p[0x14] == 0x00U && mock_aux_sink_disable_fail) {
                    u32 fail_reply = 0x3U, sz_out = 0U;
                    memcpy(p + 0x24, &sz_out, 4);
                    memcpy(p + 0x28, &fail_reply, 4);
                    return 0U;
                }
                mock_sink_dsc_enable = p[0x14];
            } else if (addr == 0x00120U) {
                assert(nbytes == 1U);
                if (p[0x14] == 0x00U && mock_aux_fec_ready_clear_fail) {
                    u32 fail_reply = 0x3U, sz_out = 0U;
                    memcpy(p + 0x24, &sz_out, 4);
                    memcpy(p + 0x28, &fail_reply, 4);
                    return 0U;
                }
                mock_sink_fec_ready = p[0x14];
            } else {
                return 0x1fU;
            }
        } else {
            return 0x1fU;
        }
        if (mock_aux_clamp_oversize)
            nbytes += 4U;
        memcpy(p + 0x24, &nbytes, 4);
        memcpy(p + 0x28, &reply, 4);
        return 0U;
    }
    if (cmd == 0x00731343U) { /* DP_CTRL */
        u32 dp_cmd = 0, dp_data = 0;
        assert(size == 28U);
        memcpy(&dp_cmd, p + 0x08, 4);
        memcpy(&dp_data, p + 0x0c, 4);
        ev->arg0 = dp_cmd;
        ev->arg1 = dp_data;
        if ((dp_cmd & (1U << 15)) != 0U)
            mock_sink_fec_ready = 0x01U; /* RM writes DPCD 0x120 FEC_READY before LT */
        if (mock_dp_ctrl_override_data != 0U)
            memcpy(p + 0x0c, &mock_dp_ctrl_override_data, 4);
        memcpy(p + 0x10, &mock_dp_ctrl_err, 4);
        {
            u32 st = mock_dp_ctrl_st;
            u32 retry = 0U;
            if (mock_dp_ctrl_fail_n > 0U) {
                mock_dp_ctrl_fail_n--;
                st = mock_dp_ctrl_st != 0U ? mock_dp_ctrl_st : 0x66U;
                retry = mock_dp_ctrl_retry_ms;
            }
            memcpy(p + 0x14, &retry, 4);
            return st;
        }
    }
    if (cmd == 0x0073137aU) { /* DP_CONFIGURE_FEC */
        u32 fec_dpy = 0U;
        assert(h_object == NV_KMS_H_DISP_COMMON);
        assert(size == 12U);
        memcpy(&fec_dpy, p + 0x04, 4);
        assert(fec_dpy == 0x2000U);
        ev->arg0 = p[0x08];
        ev->arg1 = fec_dpy;
        if (p[0x08] != 0U && mock_fec_cfg_fail) {
            /* Simulate lost RM reply after GPU FEC was enabled! */
            mock_gpu_fec_enabled = true;
            return 0x1fU;
        }
        if (p[0x08] == 0U && mock_fec_disable_fail)
            return 0x1fU;
        mock_gpu_fec_enabled = (p[0x08] != 0U);
        return 0U;
    }
    if (cmd == 0x00731365U) { /* DP_SET_MANUAL_DISPLAYPORT */
        assert(size == 4U);
        memcpy(&ev->arg0, p, 4);
        if (mock_manual_dp_st == 0U)
            mock_dp_manual_enabled = true;
        return mock_manual_dp_st;
    }
    if (cmd == 0x00731362U) { /* DP_CONFIG_STREAM */
        assert(size == 84U);
        if (!mock_dp_manual_enabled)
            return 0x16U; /* NV_ERR_ILLEGAL_ACTION when DP_SET_MANUAL_DISPLAYPORT was not called */
        memcpy(&ev->arg0, p + 0x0c, 4); /* dpLink */
        memcpy(&ev->arg1, p + 0x48, 4); /* tuSize */
        memcpy(&ev->arg2, p + 0x4c, 4); /* waterMark */
        memcpy(&ev->arg3, p + 0x1c, 4); /* vBlankSym */
        return mock_config_stream_fail ? 0x1fU : 0U;
    }
    if (cmd == 0x00731140U) { /* DFP_GET_INFO */
        u32 flags = (mock_dfp_phy & 0xfU) << 26;

        memcpy(p + 0x08, &flags, 4);
        return 0U;
    }
    if (cmd == 0x00731383U) { /* DP2X_LINK_TRAINING_CTRL */
        u32 lt_cmd = 0U, lt_data = 0U;
        assert(size == 24U);
        memcpy(&lt_cmd, p + 0x08, 4);
        memcpy(&lt_data, p + 0x0c, 4);
        ev->arg0 = lt_cmd;
        ev->arg1 = lt_data;
        if (mock_uhbr_fail) {
            u32 err = 1U;
            memcpy(p + 0x14, &err, 4);
            return 0x1fU;
        }
        memset(p + 0x14, 0, 4); /* err = 0 */
        return 0U;
    }
    if (cmd == 0x50700457U) { /* SET_SOR_FLUSH_MODE */
        assert(size == 20U);
        ev->arg0 = p[0x08]; /* enable */
        ev->arg1 = p[0x09]; /* bImmediate */
        if (p[0x08] != 0U && mock_flush_enter_fail)
            return 0x1fU;
        if (p[0x08] == 0U && mock_flush_exit_fail)
            return 0x1fU;
        return 0U;
    }
    return 0U;
}

static struct {
    u32 method;
    u32 data;
} pb_log[64];
static u32 pb_n;

static void nvdisp_pb_push1(struct nv_rs_modeset_dma_buf *pb, u32 *put,
                            u32 method_byte_off, u32 data) {
    (void)pb;
    assert(pb_n < ARRAY_SIZE(pb_log));
    pb_log[pb_n].method = method_byte_off;
    pb_log[pb_n].data = data;
    pb_n++;
    *put += 8U;
}
"""

MOCK_PLANNER = r"""
static int mock_plan_calls;
static u8  mock_last_plan_bw;
static u8  mock_last_plan_lanes;

/* Deterministic stub mirroring Rust nv_rs_modeset_plan_dp_dsc() link-limit & budget checks
 * with distinct HBR3 (0x50500000|i) vs HBR2 (0x52500000|i) PPS payloads so fallback tests
 * verify Core receives the replanned PPS as well as the replanned watermark. */
int nv_rs_modeset_plan_dp_dsc(const u8 *dp_caps_raw, u32 dp_caps_len,
                              const u8 *sink_dpcd_60, u32 sink_dpcd_60_len,
                              const void *mode_ptr, void *out_plan_ptr) {
    const struct nv_rs_dp_dsc_mode *m = (const struct nv_rs_dp_dsc_mode *)mode_ptr;
    struct nv_rs_dp_dsc_plan *out = (struct nv_rs_dp_dsc_plan *)out_plan_ptr;
    u32 dsc_off = (dp_caps_len >= 64U) ? 0x24U : 0x20U;
    u32 gpu_rate_enum = 0U, gpu_bw = 0U, eff_bw, lanes;
    u64 fec_cap_mbps, min_dsc_mbps;

    mock_plan_calls++;
    if (!dp_caps_raw || !sink_dpcd_60 || !m || !out || sink_dpcd_60_len < 16U)
        return -22;
    mock_last_plan_bw = m->sink_max_link_bw;
    mock_last_plan_lanes = m->sink_max_lanes;
    if (dp_caps_len < 60U || dp_caps_raw[dsc_off] == 0 || dp_caps_raw[0x19] == 0)
        return -95;
    if ((sink_dpcd_60[0] & 1U) == 0 || (m->sink_fec_cap & 1U) == 0)
        return -95;
    if (m->core_class < 0xc57dU)
        return -95;

    memcpy(&gpu_rate_enum, dp_caps_raw + 0x08, 4);
    switch (gpu_rate_enum & 0x7U) {
    case 1U: gpu_bw = 0x06U; break;
    case 2U: gpu_bw = 0x0aU; break;
    case 3U: gpu_bw = 0x14U; break;
    case 4U: gpu_bw = 0x1eU; break;
    default: return -95;
    }
    if (m->sink_max_link_bw != 0x06U && m->sink_max_link_bw != 0x0aU &&
        m->sink_max_link_bw != 0x14U && m->sink_max_link_bw != 0x1eU)
        return -95;
    lanes = m->sink_max_lanes & 0x1fU;
    if (lanes == 8U)
        lanes = 4U;
    if (lanes != 1U && lanes != 2U && lanes != 4U)
        return -95;

    eff_bw = (m->sink_max_link_bw < gpu_bw) ? m->sink_max_link_bw : gpu_bw;
    /* Check minimum 8 bpp DSC bandwidth fits within ~97% FEC link capacity. */
    fec_cap_mbps = ((u64)eff_bw * 216ULL * (u64)lanes * 97ULL) / 100ULL;
    min_dsc_mbps = (m->pclk_hz * 8ULL + 999999ULL) / 1000000ULL;
    if (min_dsc_mbps > fec_cap_mbps)
        return -34;

    memset(out, 0, sizeof(*out));
    out->dsc_enabled = 1U;
    out->dual_mode = m->dual_mode ? 1U : 0U;
    out->bpp_x16 = (m->pclk_hz > 2000000000ULL) ? 170U :
                   ((eff_bw == 0x14U && lanes == 4U) ? 208U : 288U);
    out->slice_count = 4U;
    out->slice_width = m->hactive / 4U;
    out->slice_height = m->vactive;
    out->slice_count_mask = (1U << 3);
    out->link_bw = eff_bw;
    out->lane_count = lanes;
    out->tu_size = 64U;
    out->watermark = (eff_bw == 0x14U) ? 26U : 20U;
    out->hblank_sym = 24U;
    out->vblank_sym = (lanes == 2U) ? 600U : 1208U;
    out->dsc_ctrl_val = (m->bpc == 10U) ? 0x00000231U : 0x000000b1U;
    out->dsc_pps_ctrl_val = (m->core_class >= 0xc97dU) ? 0x000000fbU : 0x0000007dU;
    out->dsc_pps_head_val = 0x007f1000U;
    for (u32 i = 0; i < 32U; i++)
        out->pps[i] = ((eff_bw == 0x14U) ? 0x52500000U : 0x50500000U) | i;
    return 0;
}
"""

TEST_MAIN = r"""
static void clear_rm_log(void) {
    memset(log_ev, 0, sizeof(log_ev));
    log_n = 0;
    sleep_calls = 0;
    last_sleep_ms = 0;
}

/* Probe/hotplug fill the cache. Training and atomic_check only read it. */
static void seed_dp_sink(struct nv_rs_kms_device *dev, u32 dpy) {
    u32 gen = kms_dp_sink_begin_obs(dev, dpy);

    kms_dp_refresh_sink_caps_gsp(dev, dpy, true, gen);
    clear_rm_log();
}

int c_test_main(void) {
    /* 0. Verify C/Rust FFI struct ABI sizes & offsets. */
    assert(sizeof(struct nv_rs_dp_dsc_mode) == 40U);
    assert(sizeof(struct nv_rs_dp_dsc_plan) == 192U);
    assert(offsetof(struct nv_rs_dp_dsc_mode, pclk_hz) == 0U);
    assert(offsetof(struct nv_rs_dp_dsc_mode, core_class) == 8U);
    assert(offsetof(struct nv_rs_dp_dsc_mode, hactive) == 12U);
    assert(offsetof(struct nv_rs_dp_dsc_mode, htotal) == 16U);
    assert(offsetof(struct nv_rs_dp_dsc_mode, vactive) == 20U);
    assert(offsetof(struct nv_rs_dp_dsc_mode, bpc) == 24U);
    assert(offsetof(struct nv_rs_dp_dsc_mode, override_bpp_x16) == 28U);
    assert(offsetof(struct nv_rs_dp_dsc_mode, sink_fec_cap) == 32U);
    assert(offsetof(struct nv_rs_dp_dsc_mode, dual_mode) == 33U);
    assert(offsetof(struct nv_rs_dp_dsc_mode, sink_max_link_bw) == 34U);
    assert(offsetof(struct nv_rs_dp_dsc_mode, sink_max_lanes) == 35U);
    assert(offsetof(struct nv_rs_dp_dsc_plan, pps) == 64U);

    struct nv_rs_kms_device dev;
    struct nv_rs_dp_dsc_plan plan;
    struct nv_rs_kms_mode_timings m_27gl850 = {
        .pixel_clock_khz = 568720U, .hdisplay = 2560U, .htotal = 2640U, .vdisplay = 1440U, .vtotal = 1496U
    };
    struct nv_rs_kms_mode_timings m_4k60 = {
        .pixel_clock_khz = 533250U, .hdisplay = 3840U, .htotal = 4000U, .vdisplay = 2160U, .vtotal = 2222U
    };
    struct nv_rs_kms_mode_timings m_1ghz = {
        .pixel_clock_khz = 1000000U, .hdisplay = 3840U, .htotal = 4000U, .vdisplay = 2160U, .vtotal = 2222U
    };
    struct nv_rs_kms_mode_timings m_4k240 = {
        .pixel_clock_khz = 2331750U, .hdisplay = 3840U, .htotal = 4000U, .vdisplay = 2160U, .vtotal = 2429U
    };
    struct nv_rs_kms_mode_timings m_4k144 = {
        .pixel_clock_khz = 1269000U, .hdisplay = 3840U, .htotal = 4000U, .vdisplay = 2160U, .vtotal = 2222U
    };

    memset(&dev, 0, sizeof(dev));
    dev.h_client = 0xc1d00000U;
    dev.caps.core_channel_class = 0xc77dU;
    dev.commit_lock.held = true; /* training runs inside kms_commit_head() */

    /* 1. Pure uncompressed bypass (<= 25,764 Mbps on 4L HBR3 with 0.6% downspread):
     * 27GL850 1440p144 leaves dp_manual_enabled=false and uses RM automatic watermarks. */
    reset_mock();
    reset_dev_masks(&dev);
    mock_plan_calls = 0;
    assert(kms_train_dp_link_gsp(&dev, 0x0800U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                 &m_27gl850, 568720000ULL, false, false, &plan));
    assert(plan.dsc_enabled == 0U);
    assert(mock_plan_calls == 0);
    assert(!dev.dp_manual_enabled && !mock_dp_manual_enabled);
    /* Empty cache is fake HBR3. Training reads it and issues no AUX:
     * DP_GET_CAPS(64B) -> FLUSH(1) -> DP_CTRL(HBR2) -> FLUSH(0). */
    assert(log_n == 4U);
    assert(log_ev[0].cmd == NV0073_CMD_DP_GET_CAPS && log_ev[0].size == 64U);
    assert(log_ev[1].cmd == NV5070_CMD_SET_SOR_FLUSH_MODE && log_ev[1].arg0 == 1U);
    assert(log_ev[2].cmd == NV0073_CMD_DP_CTRL && log_ev[2].arg0 == 0x83U && log_ev[2].arg1 == 0x1404U);
    assert(log_ev[3].cmd == NV5070_CMD_SET_SOR_FLUSH_MODE && log_ev[3].arg0 == 0U && log_ev[3].arg1 == 1U);

    /* Uncompressed Core DSC push on Ada (C77D): emits only CONTROL=0 & PPS_CTRL=0. */
    pb_n = 0;
    dev.core_put = 0;
    kms_hw_push_dsc_core(&dev, 0x2000U, &plan);
    assert(pb_n == 2U);
    assert(pb_log[0].method == 0x22d4U && pb_log[0].data == 0U);
    assert(pb_log[1].method == 0x22d8U && pb_log[1].data == 0U);

    /* 2. Dell AW3225QF 4K@240Hz 10bpc on Ada C77D (DP_B). The AUX BUSY_RETRY is on the
     * probe-time 0x60 read; training itself issues no AUX until DSC_ENABLE. */
    reset_mock();
    reset_dev_masks(&dev);
    mock_aux_defer_once = 1;
    mock_aux_retry_st = NV_ERR_BUSY_RETRY;
    mock_aux_retry_ms = 7U;
    mock_plan_calls = 0;
    {
        u32 gen = kms_dp_sink_begin_obs(&dev, 0x2000U);

        kms_dp_refresh_sink_caps_gsp(&dev, 0x2000U, true, gen);
    }
    assert(sleep_calls == 1U && last_sleep_ms == 7U);
    clear_rm_log();
    assert(kms_train_dp_link_gsp(&dev, 0x2000U, 1U, 1U, NVDISP_SOR_PROTO_DP_B,
                                 &m_4k240, 2331750000ULL, true, false, &plan));
    assert(plan.dsc_enabled == 1U);
    assert(plan.bpp_x16 == 170U);
    assert(plan.slice_count == 4U);
    assert(plan.link_bw == 0x1eU && plan.lane_count == 4U);
    assert(plan.tu_size == 64U && plan.watermark == 20U);
    assert(plan.dsc_ctrl_val == 0x00000231U);
    assert(plan.dsc_pps_ctrl_val == 0x0000007dU);
    assert(plan.dsc_pps_head_val == 0x007f1000U);
    assert(mock_sink_dsc_enable == 0x01U && mock_sink_fec_ready == 0x01U);
    assert(dev.dp_manual_enabled && mock_dp_manual_enabled);
    assert(dev.dsc_teardown_sink_mask == 0x2000U);
    assert(dev.dsc_teardown_fec_mask == 0x2000U);
    assert(dev.dsc_teardown_fec_ready_mask == 0x2000U);
    assert(mock_plan_calls == 1);
    assert(sleep_calls == 0U);
    /* 0:CAPS, 1:MANUAL, 2:FLUSH(1), 3:DP_CTRL(0x8083, 0x1e04), 4:FEC(1),
     * 5:FLUSH(0), 6:AUX WRITE 0x160=1, 7:DP_CONFIG_STREAM(DP_B). */
    assert(log_n == 8U);
    assert(log_ev[0].cmd == NV0073_CMD_DP_GET_CAPS && log_ev[0].size == 64U);
    assert(log_ev[1].cmd == NV0073_CMD_DP_SET_MANUAL_DISPLAYPORT && log_ev[1].size == 4U);
    assert(log_ev[2].cmd == NV5070_CMD_SET_SOR_FLUSH_MODE && log_ev[2].arg0 == 1U);
    assert(log_ev[3].cmd == NV0073_CMD_DP_CTRL && log_ev[3].arg0 == 0x8083U && log_ev[3].arg1 == 0x1e04U);
    assert(log_ev[4].cmd == NV0073_CMD_DP_CONFIGURE_FEC && log_ev[4].arg0 == 1U);
    assert(log_ev[5].cmd == NV5070_CMD_SET_SOR_FLUSH_MODE && log_ev[5].arg0 == 0U && log_ev[5].arg1 == 1U);
    assert(log_ev[6].cmd == NV0073_CMD_DP_AUXCH_CTRL && log_ev[6].arg0 == 0x08U && log_ev[6].arg1 == 0x160U && log_ev[6].arg3 == 1U);
    assert(log_ev[7].cmd == NV0073_CMD_DP_CONFIG_STREAM && log_ev[7].arg0 == 1U && log_ev[7].arg1 == 64U && log_ev[7].arg2 == 20U && log_ev[7].arg3 == 1208U);
    assert(log_ev[7].payload[0x10] == 1U && log_ev[7].payload[0x11] == 0U && log_ev[7].payload[0x44] == 1U);

    /* AUX retries & short-read/write chunk loop (ctrl0073dp.h:113):
     * NV_ERR_TIMEOUT_RETRY (0x66) honors retryTimeMs=9; plain NV_ERR_TIMEOUT (0x65)
     * retries (stock dp_evoadapter.cpp:1152-1164); terminal error 0x1f stops on attempt 1. */
    reset_mock();
    reset_dev_masks(&dev);
    mock_aux_defer_once = 1;
    mock_aux_retry_st = NV_ERR_TIMEOUT_RETRY;
    mock_aux_retry_ms = 9U;
    u8 aux_buf[16];
    mutex_lock(&dev.dp_aux_lock[13]); /* the transfers below run inside one sequence */
    assert(kms_dp_aux_transfer_gsp(&dev, 0x2000U, 0x00060U, aux_buf, 16U, false));
    assert(sleep_calls == 1U && last_sleep_ms == 9U && log_n == 2U);

    reset_mock();
    mock_aux_defer_once = 1;
    mock_aux_retry_st = NV_ERR_TIMEOUT;
    mock_aux_retry_ms = 0U;
    assert(kms_dp_aux_transfer_gsp(&dev, 0x2000U, 0x00060U, aux_buf, 16U, false));
    assert(log_n == 2U && sleep_calls == 0U);

    reset_mock();
    mock_aux_hard_err = 0x1fU;
    assert(!kms_dp_aux_transfer_gsp(&dev, 0x2000U, 0x00060U, aux_buf, 16U, false));
    assert(log_n == 2U && sleep_calls == 0U);
    assert(log_ev[0].cmd == NV0073_CMD_DP_AUXCH_CTRL);
    assert(log_ev[1].cmd == NV0073_CMD_SYSTEM_GET_CONNECT_STATE);

    /* Short-read chunking: 16B read split into 4+4+4+4 bytes advances cur_addr & reassembles. */
    reset_mock();
    memset(aux_buf, 0, sizeof(aux_buf));
    mock_aux_short_read_max = 4U;
    assert(kms_dp_aux_transfer_gsp(&dev, 0x2000U, 0x00060U, aux_buf, 16U, false));
    assert(log_n == 4U);
    assert(log_ev[0].arg1 == 0x60U && log_ev[0].arg2 == 15U);
    assert(log_ev[1].arg1 == 0x64U && log_ev[1].arg2 == 11U);
    assert(log_ev[2].arg1 == 0x68U && log_ev[2].arg2 == 7U);
    assert(log_ev[3].arg1 == 0x6cU && log_ev[3].arg2 == 3U);
    assert(memcmp(aux_buf, mock_dpcd_60, 16U) == 0);

    /* Short-read 5B chunks + mid-chunk NV_ERR_BUSY_RETRY on 0x65. */
    reset_mock();
    memset(aux_buf, 0, sizeof(aux_buf));
    mock_aux_short_read_max = 5U;
    mock_aux_defer_once = 1U;
    mock_aux_defer_addr = 0x00065U;
    mock_aux_retry_st = NV_ERR_BUSY_RETRY;
    mock_aux_retry_ms = 4U;
    assert(kms_dp_aux_transfer_gsp(&dev, 0x2000U, 0x00060U, aux_buf, 16U, false));
    assert(log_n == 5U && sleep_calls == 1U && last_sleep_ms == 4U);
    assert(log_ev[0].arg1 == 0x60U && log_ev[1].arg1 == 0x65U && log_ev[2].arg1 == 0x65U);
    assert(log_ev[3].arg1 == 0x6aU && log_ev[4].arg1 == 0x6fU);
    assert(memcmp(aux_buf, mock_dpcd_60, 16U) == 0);

    /* Oversized sz_out is clamped to chunk without overwriting trailing caller bytes. */
    reset_mock();
    {
        u8 guarded[6] = { 0, 0, 0, 0, 0xa5U, 0x5aU };
        mock_aux_clamp_oversize = true;
        assert(kms_dp_aux_transfer_gsp(&dev, 0x2000U, 0x00060U, guarded, 4U, false));
        assert(memcmp(guarded, mock_dpcd_60, 4U) == 0);
        assert(guarded[4] == 0xa5U && guarded[5] == 0x5aU);
    }

    /* Zero-byte ACK (sz_out == 0) exhausts 5 retries and returns false. */
    reset_mock();
    mock_aux_ret_zero_sz = true;
    assert(!kms_dp_aux_transfer_gsp(&dev, 0x2000U, 0x00060U, aux_buf, 4U, false));
    assert(log_n == 6U);
    assert(log_ev[5].cmd == NV0073_CMD_SYSTEM_GET_CONNECT_STATE);

    /* Short-write chunking: 4-byte write split into 2+2 bytes advances cur_addr & payload. */
    reset_mock();
    {
        u8 wr_data[4] = { 0x11U, 0x22U, 0x33U, 0x44U };
        mock_aux_short_write_max = 2U;
        assert(kms_dp_aux_transfer_gsp(&dev, 0x2000U, 0x00300U, wr_data, 4U, true));
        assert(log_n == 2U);
        assert(log_ev[0].arg1 == 0x300U && log_ev[0].arg2 == 3U);
        assert(log_ev[1].arg1 == 0x302U && log_ev[1].arg2 == 1U);
        assert(memcmp(mock_aux_write_buf, wr_data, 4U) == 0);
    }
    mutex_unlock(&dev.dp_aux_lock[13]);

    /* Verify Core DSC push on Ada head 1 (hbase=0x2400): 35 push1 calls = 280 bytes. */
    pb_n = 0;
    dev.core_put = 0;
    kms_hw_push_dsc_core(&dev, 0x2400U, &plan);
    assert(pb_n == 35U && dev.core_put == 280U);
    assert(pb_log[0].method == 0x26d4U && pb_log[0].data == 0x00000231U);
    assert(pb_log[1].method == 0x26d8U && pb_log[1].data == 0x0000007dU);
    for (u32 i = 0; i < 32U; i++) {
        assert(pb_log[2U + i].method == 0x26e0U + i * 4U);
        assert(pb_log[2U + i].data == (0x50500000U | i));
    }
    assert(pb_log[34].method == 0x26dcU && pb_log[34].data == 0x007f1000U);

    /* 3. R580 60-byte DP_GET_CAPS fallback when 64-byte fails (4K@144Hz 8bpc). */
    reset_mock();
    reset_dev_masks(&dev);
    mock_caps_620_ok = false;
    seed_dp_sink(&dev, 0x2000U);
    assert(kms_train_dp_link_gsp(&dev, 0x2000U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                 &m_4k144, 1269000000ULL, false, false, &plan));
    assert(plan.dsc_enabled == 1U && plan.dsc_ctrl_val == 0x000000b1U);
    assert(log_ev[0].cmd == NV0073_CMD_DP_GET_CAPS && log_ev[0].size == 64U);
    assert(log_ev[1].cmd == NV0073_CMD_DP_GET_CAPS && log_ev[1].size == 60U);
    assert(dev.dp_manual_enabled);

    /* 4. Switch from DSC -> uncompressed (4K@60Hz): tears down DPCD 0x160, GPU FEC, and DPCD 0x120 first,
     * reuses cached dp_manual_enabled without re-sending 0x00731365, and issues uncompressed DP_CONFIG_STREAM. */
    reset_mock();
    mock_dp_manual_enabled = dev.dp_manual_enabled;
    mock_sink_dsc_enable = 0x01U;
    mock_sink_fec_ready = 0x01U;
    kms_dp_mark_dsc_cleanup(&dev, 0x2000U, 0x2000U, 0x2000U);
    assert(kms_train_dp_link_gsp(&dev, 0x2000U, 1U, 1U, NVDISP_SOR_PROTO_DP_B,
                                 &m_4k60, 533250000ULL, false, true /* prev_dsc */, &plan));
    assert(plan.dsc_enabled == 0U);
    assert(mock_sink_dsc_enable == 0x00U && mock_sink_fec_ready == 0x00U);
    assert(kms_dp_pending_dsc_mask(&dev) == 0U);
    /* 0:CAPS, 1:AUX W 0x160=0, 2:FEC(0), 3:AUX W 0x120=0, 4:FLUSH(1), 5:DP_CTRL, 6:FLUSH(0), 7:DP_CONFIG_STREAM */
    assert(log_n == 8U);
    assert(log_ev[1].cmd == NV0073_CMD_DP_AUXCH_CTRL && log_ev[1].arg0 == 0x08U && log_ev[1].arg1 == 0x160U && log_ev[1].arg3 == 0U);
    assert(log_ev[2].cmd == NV0073_CMD_DP_CONFIGURE_FEC && log_ev[2].arg0 == 0U);
    assert(log_ev[3].cmd == NV0073_CMD_DP_AUXCH_CTRL && log_ev[3].arg0 == 0x08U && log_ev[3].arg1 == 0x120U && log_ev[3].arg3 == 0U);
    assert(log_ev[4].cmd == NV5070_CMD_SET_SOR_FLUSH_MODE && log_ev[4].arg0 == 1U);
    assert(log_ev[5].cmd == NV0073_CMD_DP_CTRL && log_ev[5].arg0 == 0x83U);
    assert(log_ev[6].cmd == NV5070_CMD_SET_SOR_FLUSH_MODE && log_ev[6].arg0 == 0U);
    assert(log_ev[7].cmd == NV0073_CMD_DP_CONFIG_STREAM && log_ev[7].arg0 == 1U && log_ev[7].arg1 == 64U);

    /* 5. Abort DSC setup immediately when SOR flush entry fails (no DP_CTRL or flush exit). */
    reset_mock();
    reset_dev_masks(&dev);
    seed_dp_sink(&dev, 0x2000U);
    mock_flush_enter_fail = true;
    assert(!kms_train_dp_link_gsp(&dev, 0x2000U, 1U, 1U, NVDISP_SOR_PROTO_DP_B,
                                  &m_4k240, 2331750000ULL, false, false, &plan));
    assert(plan.dsc_enabled == 0U && kms_dp_pending_dsc_mask(&dev) == 0U);
    /* 0:CAPS, 1:DP_SET_MANUAL_DISPLAYPORT, 2:FLUSH(1 -> fail). */
    assert(log_n == 3U);
    assert(log_ev[1].cmd == NV0073_CMD_DP_SET_MANUAL_DISPLAYPORT);
    assert(log_ev[2].cmd == NV5070_CMD_SET_SOR_FLUSH_MODE && log_ev[2].arg0 == 1U);

    /* 6. Rollback when DP_CTRL returns ERR_ENABLE_FEC (0x80): flush exits and DPCD 0x120 cleared. */
    reset_mock();
    reset_dev_masks(&dev);
    seed_dp_sink(&dev, 0x2000U);
    mock_dp_ctrl_err = NV0073_DP_ERR_ENABLE_FEC;
    assert(!kms_train_dp_link_gsp(&dev, 0x2000U, 1U, 1U, NVDISP_SOR_PROTO_DP_B,
                                  &m_4k240, 2331750000ULL, false, false, &plan));
    assert(plan.dsc_enabled == 0U);
    assert(mock_sink_dsc_enable == 0x00U && mock_sink_fec_ready == 0x00U);
    assert(kms_dp_pending_dsc_mask(&dev) == 0U);
    /* 0:CAPS, 1:MANUAL, 2:FLUSH(1), 3:DP_CTRL, 4:DP_CTRL(fb), 5:FLUSH(0), 6:AUX W 0x120=0 */
    assert(log_n == 7U);
    assert(log_ev[5].cmd == NV5070_CMD_SET_SOR_FLUSH_MODE && log_ev[5].arg0 == 0U);
    assert(log_ev[6].cmd == NV0073_CMD_DP_AUXCH_CTRL && log_ev[6].arg0 == 0x08U && log_ev[6].arg1 == 0x120U && log_ev[6].arg3 == 0U);

    /* 7. Failed rollback on DP_CONFIG_STREAM preserves pending sink teardown bit & retries cleanly. */
    reset_mock();
    reset_dev_masks(&dev);
    seed_dp_sink(&dev, 0x2000U);
    mock_config_stream_fail = true;
    mock_aux_sink_disable_fail = true;
    assert(!kms_train_dp_link_gsp(&dev, 0x2000U, 1U, 1U, NVDISP_SOR_PROTO_DP_B,
                                  &m_4k240, 2331750000ULL, false, false, &plan));
    assert(plan.dsc_enabled == 0U);
    assert(mock_sink_dsc_enable == 0x01U && mock_sink_fec_ready == 0x00U);
    assert(dev.dsc_teardown_sink_mask == 0x2000U);
    assert(dev.dsc_teardown_fec_mask == 0U && dev.dsc_teardown_fec_ready_mask == 0U);

    reset_mock();
    mock_dp_manual_enabled = dev.dp_manual_enabled;
    mock_sink_dsc_enable = 0x01U;
    mock_aux_sink_disable_fail = true;
    assert(!kms_train_dp_link_gsp(&dev, 0x2000U, 1U, 1U, NVDISP_SOR_PROTO_DP_B,
                                  &m_4k60, 533250000ULL, false, false, &plan));
    assert(dev.dsc_teardown_sink_mask == 0x2000U);

    reset_mock();
    mock_dp_manual_enabled = dev.dp_manual_enabled;
    mock_sink_dsc_enable = 0x01U;
    assert(kms_train_dp_link_gsp(&dev, 0x2000U, 1U, 1U, NVDISP_SOR_PROTO_DP_B,
                                 &m_4k60, 533250000ULL, false, false, &plan));
    assert(mock_sink_dsc_enable == 0x00U && kms_dp_pending_dsc_mask(&dev) == 0U);
    /* 0:CAPS, 1:AUX W 0x160=0, 2:FLUSH(1), 3:DP_CTRL, 4:FLUSH(0), 5:DP_CONFIG_STREAM */
    assert(log_n == 6U);
    assert(log_ev[1].cmd == NV0073_CMD_DP_AUXCH_CTRL && log_ev[1].arg0 == 0x08U && log_ev[1].arg1 == 0x160U && log_ev[1].arg3 == 0U);
    assert(log_ev[2].cmd == NV5070_CMD_SET_SOR_FLUSH_MODE && log_ev[2].arg0 == 1U);
    assert(log_ev[5].cmd == NV0073_CMD_DP_CONFIG_STREAM);

    /* 8. Extended Receiver Caps (DPCD 0x0000E bit 7 -> 0x02201..0x02202) vs base block.
     * Sink advertises HBR2 in base 0x00001 and HBR3 in extended 0x02201: 1 GHz 8bpc (24 Gbps)
     * must use extended HBR3 uncompressed (25.764 Gbps), NOT force HBR2 DSC! */
    reset_mock();
    reset_dev_masks(&dev);
    mock_dpcd_0e = 0x80U;         /* EXTENDED_RECEIVER_CAPABILITY_FIELD_PRESENT */
    mock_dpcd_01[0] = 0x14U;      /* Base block: HBR2 */
    mock_dpcd_01[1] = 0x84U;
    mock_dpcd_2201[0] = 0x1eU;    /* Extended block: HBR3 */
    mock_dpcd_2201[1] = 0x84U;
    mock_plan_calls = 0;
    {
        u32 gen = kms_dp_sink_begin_obs(&dev, 0x2000U);

        kms_dp_refresh_sink_caps_gsp(&dev, 0x2000U, true, gen);
    }
    {
        bool saw_ext = false;
        for (u32 i = 0U; i < log_n; i++) {
            if (log_ev[i].cmd == NV0073_CMD_DP_AUXCH_CTRL && log_ev[i].arg1 == 0x2200U)
                saw_ext = true;
        }
        assert(saw_ext);
        for (u32 i = 0U; i < log_n; i++) {
            if (log_ev[i].cmd != NV0073_CMD_DP_AUXCH_CTRL)
                continue;
            assert(log_ev[i].arg1 != 0x00000U && log_ev[i].arg1 != 0x00001U);
            assert(log_ev[i].arg1 != 0x02201U);
        }
        assert(dev.dp_sink[13].state == KMS_DP_SINK_LIVE);
        assert(dev.dp_sink[13].bw == 0x1eU && dev.dp_sink[13].lanes == 4U);
    }
    clear_rm_log();
    assert(kms_train_dp_link_gsp(&dev, 0x2000U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                 &m_1ghz, 1000000000ULL, false, false, &plan));
    assert(plan.dsc_enabled == 0U && mock_plan_calls == 0);
    assert(!dev.dp_manual_enabled);
    assert(log_n == 4U);
    assert(log_ev[0].cmd == NV0073_CMD_DP_GET_CAPS);
    assert(log_ev[2].cmd == NV0073_CMD_DP_CTRL && log_ev[2].arg1 == 0x1e04U);
    for (u32 i = 0U; i < log_n; i++)
        assert(log_ev[i].cmd != NV0073_CMD_DP_AUXCH_CTRL);

    /* 8b. Extended block failure installs fake HBR3 x4. It must not keep the base
     * 2-lane caps. 4K60 10bpc fits HBR2 x4, so training is uncompressed 0x1404. */
    reset_mock();
    reset_dev_masks(&dev);
    mock_dpcd_0e = 0x80U;
    mock_dpcd_01[0] = 0x1eU;
    mock_dpcd_01[1] = 0x82U; /* base would be 2-lane HBR3 */
    mock_aux_ext_caps_fail = true;
    seed_dp_sink(&dev, 0x2000U);
    assert(dev.dp_sink[13].state == KMS_DP_SINK_FAKE);
    assert(dev.dp_sink[13].bw == 0x1eU && dev.dp_sink[13].lanes == 4U);
    assert(kms_train_dp_link_gsp(&dev, 0x2000U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                 &m_4k60, 533250000ULL, true, false, &plan));
    assert(plan.dsc_enabled == 0U);
    assert(log_ev[2].cmd == NV0073_CMD_DP_CTRL && log_ev[2].arg1 == 0x1404U);

    /* Sink that does NOT advertise extended caps (0x0000E[7]==0) still uses base-only path cleanly. */
    reset_mock();
    reset_dev_masks(&dev);
    mock_dpcd_0e = 0x00U;
    mock_dpcd_01[0] = 0x1eU;
    mock_dpcd_01[1] = 0x82U;
    mock_aux_ext_caps_fail = true;
    seed_dp_sink(&dev, 0x2000U);
    assert(kms_train_dp_link_gsp(&dev, 0x2000U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                 &m_4k60, 533250000ULL, true, false, &plan));
    assert(plan.dsc_enabled == 1U && plan.link_bw == 0x1eU && plan.lane_count == 2U);

    /* 8c. Sink DSC enable write with lost RM reply still arms & rolls back DPCD 0x160=0! */
    reset_mock();
    reset_dev_masks(&dev);
    seed_dp_sink(&dev, 0x2000U);
    mock_aux_sink_enable_lost_reply = true;
    assert(!kms_train_dp_link_gsp(&dev, 0x2000U, 1U, 1U, NVDISP_SOR_PROTO_DP_B,
                                  &m_4k240, 2331750000ULL, false, false, &plan));
    assert(plan.dsc_enabled == 0U);
    assert(!mock_gpu_fec_enabled && mock_sink_dsc_enable == 0x00U && mock_sink_fec_ready == 0x00U);
    assert(kms_dp_pending_dsc_mask(&dev) == 0U);

    /* 8d. Failed GPU FEC enable (lost RM reply) still rolls back DP_CONFIGURE_FEC(0) & DPCD 0x120=0! */
    reset_mock();
    reset_dev_masks(&dev);
    seed_dp_sink(&dev, 0x2000U);
    mock_fec_cfg_fail = true;
    assert(!kms_train_dp_link_gsp(&dev, 0x2000U, 1U, 1U, NVDISP_SOR_PROTO_DP_B,
                                  &m_4k240, 2331750000ULL, false, false, &plan));
    assert(plan.dsc_enabled == 0U);
    assert(!mock_gpu_fec_enabled && mock_sink_dsc_enable == 0x00U && mock_sink_fec_ready == 0x00U);
    assert(kms_dp_pending_dsc_mask(&dev) == 0U);
    /* 0:CAPS, 1:MANUAL, 2:FLUSH(1), 3:DP_CTRL, 4:FEC(1 -> fail),
     * 5:FLUSH(0), 6:FEC(0 rollback), 7:AUX W 0x120=0 */
    assert(log_n == 8U);
    assert(log_ev[4].cmd == NV0073_CMD_DP_CONFIGURE_FEC && log_ev[4].arg0 == 1U);
    assert(log_ev[5].cmd == NV5070_CMD_SET_SOR_FLUSH_MODE && log_ev[5].arg0 == 0U);
    assert(log_ev[6].cmd == NV0073_CMD_DP_CONFIGURE_FEC && log_ev[6].arg0 == 0U);
    assert(log_ev[7].cmd == NV0073_CMD_DP_AUXCH_CTRL && log_ev[7].arg0 == 0x08U &&
           log_ev[7].arg1 == 0x120U && log_ev[7].arg3 == 0U);

    /* 8e. Failed DPCD 0x0000E at refresh installs fake DPCD. The AUX hard fail
     * queries GET_CONNECT_STATE. Training then uses the fake HBR3 ceiling, not
     * the unread base HBR2 bytes. */
    reset_mock();
    reset_dev_masks(&dev);
    mock_dsc_supported = false;
    mock_dpcd_01[0] = 0x14U; /* Base block: HBR2 */
    mock_dpcd_01[1] = 0x84U;
    mock_dpcd_2201[0] = 0x1eU;
    mock_dpcd_2201[1] = 0x84U;
    mock_aux_0e_fail = true;
    {
        u32 gen = kms_dp_sink_begin_obs(&dev, 0x2000U);

        kms_dp_refresh_sink_caps_gsp(&dev, 0x2000U, true, gen);
    }
    assert(dev.dp_sink[13].state == KMS_DP_SINK_FAKE);
    assert(log_n == 2U && log_ev[0].arg1 == 0x0eU);
    assert(log_ev[1].cmd == NV0073_CMD_SYSTEM_GET_CONNECT_STATE);
    reset_mock();
    reset_dev_masks(&dev);
    mock_dsc_supported = false;
    mock_dpcd_01[0] = 0x14U;
    mock_dpcd_01[1] = 0x84U;
    mock_aux_0e_fail = true;
    mock_plan_calls = 0;
    seed_dp_sink(&dev, 0x2000U);
    assert(dev.dp_sink[13].state == KMS_DP_SINK_FAKE);
    assert(kms_train_dp_link_gsp(&dev, 0x2000U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                 &m_1ghz, 1000000000ULL, false, false, &plan));
    assert(plan.dsc_enabled == 0U && mock_plan_calls == 0);
    /* Fake HBR3, no AUX during train: CAPS, FLUSH(1), DP_CTRL(0x1e04), FLUSH(0). */
    assert(log_n == 4U);
    assert(log_ev[1].cmd == NV5070_CMD_SET_SOR_FLUSH_MODE && log_ev[1].arg0 == 1U);
    assert(log_ev[2].cmd == NV0073_CMD_DP_CTRL && log_ev[2].arg1 == 0x1e04U);

    /* 8f. A failed caps read installs fake HBR3 and still trains 4K60 uncompressed.
     * A successful read of rate/lanes 0x00/0x00 is live HBR x 0 lanes (stock's unknown
     * rate is HBR; lane 0 is valid) and does not fit 4K60. */
    reset_mock();
    reset_dev_masks(&dev);
    mock_aux_hard_err = 0x1fU;
    seed_dp_sink(&dev, 0x2000U);
    assert(kms_train_dp_link_gsp(&dev, 0x2000U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                 &m_4k60, 533250000ULL, false, false, &plan));
    assert(plan.dsc_enabled == 0U);
    assert(log_ev[2].cmd == NV0073_CMD_DP_CTRL && log_ev[2].arg1 == 0x1404U);
    reset_mock();
    reset_dev_masks(&dev);
    mock_aux_hard_err = 0x1fU;
    seed_dp_sink(&dev, 0x2000U);
    assert(!kms_train_dp_link_gsp(&dev, 0x2000U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                  &m_4k240, 2331750000ULL, false, false, &plan));
    reset_mock();
    reset_dev_masks(&dev);
    mock_dpcd_01[0] = 0x00U;
    mock_dpcd_01[1] = 0x00U;
    seed_dp_sink(&dev, 0x2000U);
    assert(dev.dp_sink[13].state == KMS_DP_SINK_LIVE);
    assert(dev.dp_sink[13].bw == 0x0aU && dev.dp_sink[13].lanes == 0U);
    assert(!kms_train_dp_link_gsp(&dev, 0x2000U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                  &m_4k60, 533250000ULL, false, false, &plan));
    reset_mock();
    reset_dev_masks(&dev);
    mock_dpcd_01[0] = 0x00U;
    mock_dpcd_01[1] = 0x00U;
    seed_dp_sink(&dev, 0x2000U);
    assert(!kms_train_dp_link_gsp(&dev, 0x2000U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                  &m_4k240, 2331750000ULL, false, false, &plan));

    /* With 0x0000E bit 7 clear (or GPU capped to HBR2), 1 GHz 8bpc selects HBR2 DSC. */
    reset_mock();
    reset_dev_masks(&dev);
    mock_max_link_rate = 3U; /* HBR2 GPU */
    mock_plan_calls = 0;
    seed_dp_sink(&dev, 0x2000U);
    assert(kms_train_dp_link_gsp(&dev, 0x2000U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                 &m_1ghz, 1000000000ULL, false, false, &plan));
    assert(plan.dsc_enabled == 1U && plan.link_bw == 0x14U && plan.lane_count == 4U);
    assert(mock_plan_calls == 1);

    /* 9. 2-lane HBR3 sink triggers 2-lane DSC for 4K@60Hz 10bpc (15,998 > 12,882 Mbps). */
    reset_mock();
    reset_dev_masks(&dev);
    mock_dpcd_01[0] = 0x1e;
    mock_dpcd_01[1] = 0x82; /* 2 lanes */
    mock_plan_calls = 0;
    seed_dp_sink(&dev, 0x2000U);
    assert(kms_train_dp_link_gsp(&dev, 0x2000U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                 &m_4k60, 533250000ULL, true, false, &plan));
    assert(plan.dsc_enabled == 1U && plan.link_bw == 0x1eU && plan.lane_count == 2U);
    assert(mock_last_plan_lanes == 2U);
    assert(log_ev[3].cmd == NV0073_CMD_DP_CTRL && log_ev[3].arg1 == 0x1e02U);

    /* 10. DP_CTRL fallback to HBR2 replans BOTH PPS and watermark (verify Core receives HBR2 PPS!). */
    reset_mock();
    reset_dev_masks(&dev);
    mock_dp_ctrl_override_data = 0x1404U; /* RM trained 4L HBR2 instead of requested 4L HBR3 */
    mock_plan_calls = 0;
    seed_dp_sink(&dev, 0x2000U);
    assert(kms_train_dp_link_gsp(&dev, 0x2000U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                 &m_4k144, 1269000000ULL, false, false, &plan));
    assert(mock_plan_calls == 2); /* Initial HBR3 plan + replan for trained HBR2 */
    assert(mock_last_plan_bw == 0x14U && mock_last_plan_lanes == 4U);
    assert(plan.dsc_enabled == 1U && plan.link_bw == 0x14U && plan.lane_count == 4U);
    assert(plan.watermark == 26U);
    assert(plan.pps[0] == 0x52500000U && plan.pps[31] == 0x5250001fU);
    assert(log_ev[7].cmd == NV0073_CMD_DP_CONFIG_STREAM && log_ev[7].arg2 == 26U);
    pb_n = 0;
    dev.core_put = 0;
    kms_hw_push_dsc_core(&dev, 0x2000U, &plan);
    assert(pb_n == 35U);
    for (u32 i = 0; i < 32U; i++) {
        assert(pb_log[2U + i].method == 0x22e0U + i * 4U);
        assert(pb_log[2U + i].data == (0x52500000U | i)); /* HBR2 PPS, NOT HBR3 0x50500000! */
    }

    /* 11. DP_CTRL fallback to unfeasible HBR2 for 4K@240Hz aborts AND clears Sink DPCD 0x120 FEC_READY;
     * if 0x120 clear fails, dsc_teardown_fec_ready_mask stays pending and retries before link reuse! */
    reset_mock();
    reset_dev_masks(&dev);
    mock_dp_ctrl_override_data = 0x1404U;
    mock_plan_calls = 0;
    seed_dp_sink(&dev, 0x2000U);
    assert(!kms_train_dp_link_gsp(&dev, 0x2000U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                  &m_4k240, 2331750000ULL, false, false, &plan));
    assert(mock_plan_calls == 2);
    assert(plan.dsc_enabled == 0U && mock_sink_dsc_enable == 0U && mock_sink_fec_ready == 0U);
    assert(kms_dp_pending_dsc_mask(&dev) == 0U);
    /* 0:CAPS, 1:MANUAL, 2:FLUSH(1), 3:DP_CTRL, 4:FLUSH(0), 5:AUX W 0x120=0 */
    assert(log_n == 6U);
    assert(log_ev[4].cmd == NV5070_CMD_SET_SOR_FLUSH_MODE && log_ev[4].arg0 == 0U);
    assert(log_ev[5].cmd == NV0073_CMD_DP_AUXCH_CTRL && log_ev[5].arg0 == 0x08U && log_ev[5].arg1 == 0x120U && log_ev[5].arg3 == 0U);

    reset_mock();
    reset_dev_masks(&dev);
    mock_dp_ctrl_override_data = 0x1404U;
    mock_aux_fec_ready_clear_fail = true;
    seed_dp_sink(&dev, 0x2000U);
    assert(!kms_train_dp_link_gsp(&dev, 0x2000U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                  &m_4k240, 2331750000ULL, false, false, &plan));
    assert(mock_sink_fec_ready == 0x01U);
    assert(dev.dsc_teardown_fec_ready_mask == 0x2000U);
    assert(dev.dsc_teardown_sink_mask == 0U && dev.dsc_teardown_fec_mask == 0U);

    /* Uncompressed commit refuses to reuse link until 0x120 clear succeeds, then succeeds cleanly. */
    reset_mock();
    mock_dp_manual_enabled = dev.dp_manual_enabled;
    mock_sink_fec_ready = 0x01U;
    mock_aux_fec_ready_clear_fail = true;
    assert(!kms_train_dp_link_gsp(&dev, 0x2000U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                  &m_4k60, 533250000ULL, false, false, &plan));
    assert(dev.dsc_teardown_fec_ready_mask == 0x2000U);

    reset_mock();
    mock_dp_manual_enabled = dev.dp_manual_enabled;
    mock_sink_fec_ready = 0x01U;
    assert(kms_train_dp_link_gsp(&dev, 0x2000U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                 &m_4k60, 533250000ULL, false, false, &plan));
    assert(mock_sink_fec_ready == 0x00U && kms_dp_pending_dsc_mask(&dev) == 0U);
    assert(log_ev[1].cmd == NV0073_CMD_DP_AUXCH_CTRL && log_ev[1].arg0 == 0x08U && log_ev[1].arg1 == 0x120U && log_ev[1].arg3 == 0U);
    assert(log_ev[5].cmd == NV0073_CMD_DP_CONFIG_STREAM);

    /* 12. Blackwell C97D Core DSC push (head 1 -> hbase=0x2800, PPS_CTRL=0xfb). */
    reset_mock();
    reset_dev_masks(&dev);
    dev.caps.core_channel_class = 0xc97dU;
    seed_dp_sink(&dev, 0x2000U);
    assert(kms_train_dp_link_gsp(&dev, 0x2000U, 0U, 1U, NVDISP_SOR_PROTO_DP_A,
                                 &m_4k240, 2331750000ULL, true, false, &plan));
    assert(plan.dsc_pps_ctrl_val == 0x000000fbU);
    pb_n = 0;
    dev.core_put = 0;
    kms_hw_push_dsc_core(&dev, 0x2800U, &plan);
    assert(pb_n == 35U);
    assert(pb_log[0].method == 0x2ad4U);
    assert(pb_log[1].method == 0x2ad8U && pb_log[1].data == 0x000000fbU);
    assert(pb_log[34].method == 0x2adcU && pb_log[34].data == 0x007f1000U);

    /* 13. Volta C37D: rejects DP 1.4a DSC and emits 0 Core DSC methods. */
    reset_mock();
    reset_dev_masks(&dev);
    dev.caps.core_channel_class = 0xc37dU;
    assert(!kms_train_dp_link_gsp(&dev, 0x2000U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                  &m_4k240, 2331750000ULL, false, false, &plan));
    pb_n = 0;
    kms_hw_push_dsc_core(&dev, 0x2000U, &plan);
    assert(pb_n == 0U);

    /* 14. DP_SET_MANUAL_DISPLAYPORT failure aborts DSC before FLUSH(1) or DP_CTRL. */
    dev.caps.core_channel_class = 0xc77dU;
    reset_mock();
    reset_dev_masks(&dev);
    seed_dp_sink(&dev, 0x2000U);
    mock_manual_dp_st = 0x16U;
    assert(!kms_train_dp_link_gsp(&dev, 0x2000U, 1U, 1U, NVDISP_SOR_PROTO_DP_B,
                                  &m_4k240, 2331750000ULL, true, false, &plan));
    assert(!dev.dp_manual_enabled && plan.dsc_enabled == 0U && log_n == 2U);
    assert(log_ev[1].cmd == NV0073_CMD_DP_SET_MANUAL_DISPLAYPORT);

    /* 15. Pure uncompressed sessions leave dp_manual_enabled=false and skip 0x00731365 /
     * 0x00731362; once manual mode is latched by DSC, narrow/NULL SST modes fail cleanly
     * instead of returning true without configuring DP_CONFIG_STREAM. */
    reset_mock();
    reset_dev_masks(&dev);
    assert(kms_train_dp_link_gsp(&dev, 0x0800U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                 &m_27gl850, 568720000ULL, false, false, &plan));
    assert(!dev.dp_manual_enabled && !mock_dp_manual_enabled && log_n == 4U);

    /* Arm manual mode (as after a DSC modeset) and verify narrow/NULL SST modes are rejected. */
    reset_mock();
    dev.dp_manual_enabled = true;
    mock_dp_manual_enabled = true;
    {
        struct nv_rs_kms_mode_timings m_narrow = {
            .pixel_clock_khz = 148500U, .hdisplay = 32U, .htotal = 64U, .vdisplay = 480U, .vtotal = 500U
        };
        assert(!kms_train_dp_link_gsp(&dev, 0x0800U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                      &m_narrow, 148500000ULL, false, false, &plan));
        assert(log_n == 1U); /* CAPS only: aborted before FLUSH / DP_CTRL / DP_CONFIG_STREAM */
        reset_mock();
        mock_dp_manual_enabled = true;
        assert(!kms_train_dp_link_gsp(&dev, 0x0800U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                      NULL, 148500000ULL, false, false, &plan));
        assert(log_n == 1U);
    }

    /* 16. Uncompressed DP_CONFIG_STREAM failure when manual mode is active fails link training. */
    reset_mock();
    dev.dp_manual_enabled = true;
    mock_dp_manual_enabled = true;
    mock_config_stream_fail = true;
    assert(!kms_train_dp_link_gsp(&dev, 0x0800U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                  &m_27gl850, 568720000ULL, false, false, &plan));
    assert(dev.dp_manual_enabled && log_n == 5U);
    assert(log_ev[4].cmd == NV0073_CMD_DP_CONFIG_STREAM);

    /* 17. Uncompressed DP_CTRL fallback to insufficient 2L HBR (0x0a02) fails watermark calc (-34)
     * without issuing DP_CONFIG_STREAM! */
    reset_mock();
    dev.dp_manual_enabled = true;
    mock_dp_manual_enabled = true;
    mock_dp_ctrl_override_data = 0x0a02U;
    assert(!kms_train_dp_link_gsp(&dev, 0x0800U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                  &m_27gl850, 568720000ULL, false, false, &plan));
    assert(log_n == 4U && log_ev[3].cmd == NV5070_CMD_SET_SOR_FLUSH_MODE);

    /* 18. Uncompressed DP_CTRL trained rate override (HBR2 -> HBR3) passes exact trained
     * watermarks (incl. hBlankSym at +0x18) from nv_rs_modeset_calc_dp_sst_watermark to DP_CONFIG_STREAM. */
    reset_mock();
    dev.dp_manual_enabled = true;
    mock_dp_manual_enabled = true;
    mock_dp_ctrl_override_data = 0x1e04U;
    {
        u32 exp_tu = 0U, exp_wm = 0U, exp_hb = 0U, exp_vb = 0U, logged_hb = 0U;
        assert(nv_rs_modeset_calc_dp_sst_watermark(NULL, 0U, 0x1eU, 4U, 533250000ULL,
                                                   3840U, 4000U, 8U,
                                                   &exp_tu, &exp_wm, &exp_hb, &exp_vb) == 0);
        assert(kms_train_dp_link_gsp(&dev, 0x0800U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                     &m_4k60, 533250000ULL, false, false, &plan));
        assert(log_n == 5U);
        assert(log_ev[4].cmd == NV0073_CMD_DP_CONFIG_STREAM);
        memcpy(&logged_hb, log_ev[4].payload + 0x18, sizeof(logged_hb));
        assert(log_ev[4].arg1 == exp_tu && log_ev[4].arg2 == exp_wm &&
               logged_hb == exp_hb && log_ev[4].arg3 == exp_vb);
    }

    /* 19. 0.6% downspread margin: 716.667 MHz 8bpc (17,201 Mbps) exceeds 4L HBR2*0.994 (17,176 Mbps)
     * and therefore enables DSC on a 4L HBR2 GPU/sink instead of marginal uncompressed HBR2. */
    reset_mock();
    reset_dev_masks(&dev);
        mock_max_link_rate = 3U; /* HBR2 */
        mock_dpcd_01[0] = 0x14U;
        seed_dp_sink(&dev, 0x2000U);
        {
        struct nv_rs_kms_mode_timings m_edge = {
            .pixel_clock_khz = 716667U, .hdisplay = 3840U, .htotal = 4000U, .vdisplay = 2160U, .vtotal = 2222U
        };
        assert(kms_train_dp_link_gsp(&dev, 0x2000U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                     &m_edge, 716667000ULL, false, false, &plan));
        assert(plan.dsc_enabled == 1U && plan.link_bw == 0x14U);
    }

    /* 20. DSC FLUSH(0) failure skips sink 0x160=1 & DP_CONFIG_STREAM, and rolls back FEC & 0x120. */
    reset_mock();
    reset_dev_masks(&dev);
    seed_dp_sink(&dev, 0x2000U);
    mock_flush_exit_fail = true;
    assert(!kms_train_dp_link_gsp(&dev, 0x2000U, 1U, 1U, NVDISP_SOR_PROTO_DP_B,
                                  &m_4k240, 2331750000ULL, true, false, &plan));
    assert(plan.dsc_enabled == 0U && !mock_gpu_fec_enabled);
    assert(mock_sink_dsc_enable == 0x00U && mock_sink_fec_ready == 0x00U);
    assert(kms_dp_pending_dsc_mask(&dev) == 0U);
    for (u32 i = 0U; i < log_n; i++) {
        assert(log_ev[i].cmd != NV0073_CMD_DP_CONFIG_STREAM);
        if (log_ev[i].cmd == NV0073_CMD_DP_AUXCH_CTRL &&
            log_ev[i].arg0 == 0x08U && log_ev[i].arg1 == 0x00160U)
            assert(log_ev[i].arg3 != 1U);
    }

    /* 20b. Margin-band mode (25,800 Mbps, between 25,764 and 25,920) on DP 2.1 UHBR link
     * tries UHBR10 x4 through all four ordered stages instead of skipping to DSC, while
     * once dp_manual_enabled is latched, UHBR is skipped so DP_CONFIG_STREAM is programmed. */
    reset_mock();
    reset_dev_masks(&dev);
    mock_dp_vers = 0x7U;
    mock_uhbr_mask = 0x1U;
    mock_dpcd_coding = 0x02U;
    mock_dpcd_uhbr_rates = 0x01U;
    seed_dp_sink(&dev, 0x2000U);
    mock_plan_calls = 0;
    {
        static const u32 exp_stages[4] = { 0x3U, 0x5U, 0x7U, 0x9U };
        struct nv_rs_kms_mode_timings m_uhbr_margin = {
            .pixel_clock_khz = 1075000U, .hdisplay = 3840U, .htotal = 4000U, .vdisplay = 2160U, .vtotal = 2222U
        };
        assert(kms_train_dp_link_gsp(&dev, 0x2000U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                     &m_uhbr_margin, 1075000000ULL, false, false, &plan));
        assert(plan.dsc_enabled == 0U && mock_plan_calls == 0);
        {
            u32 uhbr_n = 0U;
            for (u32 i = 0U; i < log_n; i++) {
                if (log_ev[i].cmd == NV0073_CMD_DP2X_LINK_TRAINING_CTRL) {
                    assert(uhbr_n < 4U);
                    assert(log_ev[i].arg0 == exp_stages[uhbr_n]);
                    assert(log_ev[i].arg1 == ((0x0aU << 4) | 4U)); /* UHBR10 x4 */
                    uhbr_n++;
                }
            }
            assert(uhbr_n == 4U);
        }

        /* Major C3Z5Q: When output A fails UHBR on a DP 2.1 UHBR-capable GPU, DSC MUST
         * refuse latching device-wide manual mode (0x00731365) so output B (1,269 MHz RGB8,
         * 30.456 Gbps, no DP 1.4 FEC) still trains UHBR10 x4 independently of A's history! */
        reset_mock();
        reset_dev_masks(&dev);
        mock_dp_vers = 0x7U;
        mock_uhbr_mask = 0x1U;
        mock_uhbr_fail = true;
        mock_dpcd_coding = 0x02U;
        mock_dpcd_uhbr_rates = 0x01U;
        seed_dp_sink(&dev, 0x2000U);
        mock_plan_calls = 0;
        /* Above nominal HBR3 (30.456 Gbps > 25.92 Gbps): UHBR fails, refuses latching manual mode! */
        assert(!kms_train_dp_link_gsp(&dev, 0x2000U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                      &m_4k144, 1269000000ULL, false, false, &plan));
        assert(!dev.dp_manual_enabled && !mock_dp_manual_enabled && dev.dp_uhbr_capable);
        assert(plan.dsc_enabled == 0U && mock_plan_calls == 0);
        for (u32 i = 0U; i < log_n; i++)
            assert(log_ev[i].cmd != NV0073_CMD_DP_SET_MANUAL_DISPLAYPORT);

        /* Margin-band mode (25.8 Gbps <= nominal 25.92 Gbps) when UHBR fails falls through to
         * RM-managed uncompressed HBR3 x4 without latching manual DP mode! */
        reset_mock();
        reset_dev_masks(&dev);
        mock_dp_vers = 0x7U;
        mock_uhbr_mask = 0x1U;
        mock_uhbr_fail = true;
        mock_dpcd_coding = 0x02U;
        mock_dpcd_uhbr_rates = 0x01U;
        seed_dp_sink(&dev, 0x2000U);
        mock_plan_calls = 0;
        assert(kms_train_dp_link_gsp(&dev, 0x2000U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                     &m_uhbr_margin, 1075000000ULL, false, false, &plan));
        assert(!dev.dp_manual_enabled && !mock_dp_manual_enabled && plan.dsc_enabled == 0U);
        for (u32 i = 0U; i < log_n; i++)
            assert(log_ev[i].cmd != NV0073_CMD_DP_SET_MANUAL_DISPLAYPORT);

        /* Output B (0x0800, no DP 1.4 FEC) now trains 1,269 MHz RGB8 via UHBR10 x4 cleanly! */
        reset_mock();
        mock_dp_vers = 0x7U;
        mock_uhbr_mask = 0x1U;
        mock_fec_supported = false;
        mock_dpcd_90 = 0x00U;
        mock_dpcd_coding = 0x02U;
        mock_dpcd_uhbr_rates = 0x01U;
        seed_dp_sink(&dev, 0x0800U);
        mock_plan_calls = 0;
        assert(kms_train_dp_link_gsp(&dev, 0x0800U, 1U, 1U, NVDISP_SOR_PROTO_DP_A,
                                     &m_4k144, 1269000000ULL, false, false, &plan));
        assert(plan.dsc_enabled == 0U && !dev.dp_manual_enabled && mock_plan_calls == 0);
        {
            u32 uhbr_n = 0U;
            for (u32 i = 0U; i < log_n; i++) {
                if (log_ev[i].cmd == NV0073_CMD_DP2X_LINK_TRAINING_CTRL)
                    uhbr_n++;
            }
            assert(uhbr_n == 4U);
        }

        /* Defense-in-depth: if manual mode were already latched, UHBR is still bypassed. */
        reset_mock();
        dev.dp_manual_enabled = true;
        mock_dp_manual_enabled = true;
        mock_dp_vers = 0x7U;
        mock_uhbr_mask = 0x1U;
        mock_plan_calls = 0;
        assert(kms_train_dp_link_gsp(&dev, 0x2000U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                     &m_uhbr_margin, 1075000000ULL, false, false, &plan));
        assert(plan.dsc_enabled == 1U && mock_plan_calls > 0);
        {
            bool saw_stream = false;
            for (u32 i = 0U; i < log_n; i++) {
                assert(log_ev[i].cmd != NV0073_CMD_DP2X_LINK_TRAINING_CTRL);
                if (log_ev[i].cmd == NV0073_CMD_DP_CONFIG_STREAM)
                    saw_stream = true;
            }
            assert(saw_stream);
        }

        /* Major C5Pjk: 2-lane UHBR sink encodes 2 lanes (0x0a<<4 | 2 = 0xa2) in DP2X training
         * and rejects 30.456 Gbps (> 19.34 Gbps 2L UHBR10) while accepting 19.2 Gbps! */
        reset_mock();
        reset_dev_masks(&dev);
        mock_dp_vers = 0x7U;
        mock_uhbr_mask = 0x1U;
        mock_dpcd_01[0] = 0x1eU;
        mock_dpcd_01[1] = 0x82U; /* 2 lanes */
        mock_dpcd_coding = 0x02U;
        mock_dpcd_uhbr_rates = 0x01U;
        seed_dp_sink(&dev, 0x0800U);
        assert(!kms_train_dp_link_gsp(&dev, 0x0800U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                      &m_4k144, 1269000000ULL, false, false, &plan));
        {
            struct nv_rs_kms_mode_timings m_2l_uhbr10 = {
                .pixel_clock_khz = 800000U, .hdisplay = 3840U, .htotal = 4000U, .vdisplay = 2160U, .vtotal = 2222U
            };
            reset_mock();
            reset_dev_masks(&dev);
            mock_dp_vers = 0x7U;
            mock_uhbr_mask = 0x1U;
            mock_dpcd_01[0] = 0x1eU;
            mock_dpcd_01[1] = 0x82U; /* 2 lanes */
            mock_dpcd_coding = 0x02U;
            mock_dpcd_uhbr_rates = 0x01U;
            seed_dp_sink(&dev, 0x0800U);
            assert(kms_train_dp_link_gsp(&dev, 0x0800U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                         &m_2l_uhbr10, 800000000ULL, false, false, &plan));
            u32 uhbr_2l = 0U;
            for (u32 i = 0U; i < log_n; i++) {
                if (log_ev[i].cmd == NV0073_CMD_DP2X_LINK_TRAINING_CTRL) {
                    u32 dp2x_data = 0U;
                    memcpy(&dp2x_data, log_ev[i].payload + 0x0c, 4);
                    assert(dp2x_data == 0xa2U);
                    uhbr_2l++;
                }
            }
            assert(uhbr_2l == 4U);
        }
    }

    /* 20c. In manual mode, when RBR fits raw bitrate but fails HBlank watermark precheck
     * (1920/1928 @ 148.5 MHz needs 11 HBlank px at RBR, 8 at HBR), step up to HBR (0x0a04). */
    reset_mock();
    reset_dev_masks(&dev);
    dev.dp_manual_enabled = true;
    mock_dp_manual_enabled = true;
    {
        struct nv_rs_kms_mode_timings m_tight_hb = {
            .pixel_clock_khz = 148500U, .hdisplay = 1920U, .htotal = 1928U, .vdisplay = 1080U, .vtotal = 1125U
        };
        u32 exp_tu = 0U, exp_wm = 0U, exp_hb = 0U, exp_vb = 0U;
        assert(nv_rs_modeset_calc_dp_sst_watermark(NULL, 0U, 0x06U, 4U, 148500000ULL,
                                                   1920U, 1928U, 8U,
                                                   &exp_tu, &exp_wm, &exp_hb, &exp_vb) == -34);
        assert(nv_rs_modeset_calc_dp_sst_watermark(NULL, 0U, 0x0aU, 4U, 148500000ULL,
                                                   1920U, 1928U, 8U,
                                                   &exp_tu, &exp_wm, &exp_hb, &exp_vb) == 0);
        assert(kms_train_dp_link_gsp(&dev, 0x0800U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                     &m_tight_hb, 148500000ULL, false, false, &plan));
        assert(log_n == 5U);
        assert(log_ev[2].cmd == NV0073_CMD_DP_CTRL && (log_ev[2].arg1 & 0xff1fU) == 0x0a04U);
        assert(log_ev[4].cmd == NV0073_CMD_DP_CONFIG_STREAM &&
               log_ev[4].arg1 == exp_tu && log_ev[4].arg2 == exp_wm);
    }

    /* 20d. Bit-exact bps comparison (0.6% margin): 214.700 MHz RGB8 (5,152,800,000 bps)
     * fits 4L RBR*0.994 (5,152,896,000 bps) uncompressed even without DSC, while 214.705 MHz
     * (5,152,920,000 bps) exceeds 4L RBR capacity and is rejected when DSC is unsupported. */
    reset_mock();
    reset_dev_masks(&dev);
        mock_dsc_supported = false;
        mock_max_link_rate = 1U; /* RBR */
        mock_dpcd_01[0] = 0x06U;
        mock_dpcd_01[1] = 0x84U;
        seed_dp_sink(&dev, 0x0800U);
    {
        struct nv_rs_kms_mode_timings m_rbr_fit = {
            .pixel_clock_khz = 214700U, .hdisplay = 1920U, .htotal = 2200U, .vdisplay = 1080U, .vtotal = 1125U
        };
        struct nv_rs_kms_mode_timings m_rbr_over = {
            .pixel_clock_khz = 214705U, .hdisplay = 1920U, .htotal = 2200U, .vdisplay = 1080U, .vtotal = 1125U
        };
        assert(kms_train_dp_link_gsp(&dev, 0x0800U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                     &m_rbr_fit, 214700000ULL, false, false, &plan));
        assert(plan.dsc_enabled == 0U && log_ev[2].cmd == NV0073_CMD_DP_CTRL &&
               (log_ev[2].arg1 & 0xff1fU) == 0x0604U);

        /* In auto mode (!dp_manual_enabled), 214.705 MHz (<= nominal 5.184 Gbps) falls through
         * to RM-managed uncompressed RBR x4 when DSC is unsupported, while 216.001 MHz (> nominal)
         * and manual-mode 214.705 MHz are rejected cleanly! */
        reset_mock();
        mock_dsc_supported = false;
        mock_max_link_rate = 1U;
        mock_dpcd_01[0] = 0x06U;
        mock_dpcd_01[1] = 0x84U;
        assert(kms_train_dp_link_gsp(&dev, 0x0800U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                     &m_rbr_over, 214705000ULL, false, false, &plan));
        assert(plan.dsc_enabled == 0U && !dev.dp_manual_enabled);

        reset_mock();
        mock_dsc_supported = false;
        mock_max_link_rate = 1U;
        mock_dpcd_01[0] = 0x06U;
        mock_dpcd_01[1] = 0x84U;
        {
            struct nv_rs_kms_mode_timings m_rbr_above_nom = {
                .pixel_clock_khz = 216001U, .hdisplay = 1920U, .htotal = 2200U, .vdisplay = 1080U, .vtotal = 1125U
            };
            assert(!kms_train_dp_link_gsp(&dev, 0x0800U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                          &m_rbr_above_nom, 216001000ULL, false, false, &plan));
        }

        reset_mock();
        dev.dp_manual_enabled = true;
        mock_dp_manual_enabled = true;
        mock_dsc_supported = false;
        mock_max_link_rate = 1U;
        mock_dpcd_01[0] = 0x06U;
        mock_dpcd_01[1] = 0x84U;
        assert(!kms_train_dp_link_gsp(&dev, 0x0800U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                      &m_rbr_over, 214705000ULL, false, false, &plan));

        /* Exact RBR*0.994 boundary (214.704 MHz = 5,152,896,000 bps): matches dp_dsc.rs
         * strict `<` limit (214.703 MHz fits RBR in manual mode, whereas 214.704 MHz steps
         * up to HBR on HBR-capable links and uses DSC on RBR-max DSC links). */
        struct nv_rs_kms_mode_timings m_rbr_exact_below = {
            .pixel_clock_khz = 214703U, .hdisplay = 1920U, .htotal = 2400U, .vdisplay = 1080U, .vtotal = 1125U
        };
        struct nv_rs_kms_mode_timings m_rbr_exact_eq = {
            .pixel_clock_khz = 214704U, .hdisplay = 1920U, .htotal = 2400U, .vdisplay = 1080U, .vtotal = 1125U
        };
        reset_mock();
        reset_dev_masks(&dev);
        dev.dp_manual_enabled = true;
        mock_dp_manual_enabled = true;
        mock_max_link_rate = 2U; /* HBR */
        mock_dpcd_01[0] = 0x0aU;
        mock_dpcd_01[1] = 0x84U;
        assert(kms_train_dp_link_gsp(&dev, 0x0800U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                     &m_rbr_exact_below, 214703000ULL, false, false, &plan));
        assert(plan.dsc_enabled == 0U && log_ev[2].cmd == NV0073_CMD_DP_CTRL &&
               (log_ev[2].arg1 & 0xff1fU) == 0x0604U);

        reset_mock();
        dev.dp_manual_enabled = true;
        mock_dp_manual_enabled = true;
        mock_max_link_rate = 2U; /* HBR */
        mock_dpcd_01[0] = 0x0aU;
        mock_dpcd_01[1] = 0x84U;
        assert(kms_train_dp_link_gsp(&dev, 0x0800U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                     &m_rbr_exact_eq, 214704000ULL, false, false, &plan));
        assert(plan.dsc_enabled == 0U && log_ev[2].cmd == NV0073_CMD_DP_CTRL &&
               (log_ev[2].arg1 & 0xff1fU) == 0x0a04U);

        reset_mock();
        reset_dev_masks(&dev);
        mock_dsc_supported = true;
        mock_max_link_rate = 1U; /* RBR max (auto mode) */
        mock_dpcd_01[0] = 0x06U;
        mock_dpcd_01[1] = 0x84U;
        seed_dp_sink(&dev, 0x2000U);
        assert(kms_train_dp_link_gsp(&dev, 0x2000U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                     &m_rbr_exact_eq, 214704000ULL, false, false, &plan));
        assert(plan.dsc_enabled == 1U && plan.link_bw == 0x06U);

        /* Matching RBR-only exact-capacity case with manual mode already latched:
         * must still route to DSC and submit DP_CONFIG_STREAM instead of failing in SST loop. */
        reset_mock();
        reset_dev_masks(&dev);
        dev.dp_manual_enabled = true;
        mock_dp_manual_enabled = true;
        mock_dsc_supported = true;
        mock_max_link_rate = 1U; /* RBR max (manual mode) */
        mock_dpcd_01[0] = 0x06U;
        mock_dpcd_01[1] = 0x84U;
        seed_dp_sink(&dev, 0x2000U);
        assert(kms_train_dp_link_gsp(&dev, 0x2000U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                     &m_rbr_exact_eq, 214704000ULL, false, false, &plan));
        assert(plan.dsc_enabled == 1U && plan.link_bw == 0x06U);
        {
            bool saw_stream = false;
            for (u32 i = 0U; i < log_n; i++) {
                if (log_ev[i].cmd == NV0073_CMD_DP_CONFIG_STREAM)
                    saw_stream = true;
            }
            assert(saw_stream);
        }
    }

    /* 20f. Legacy RM-managed uncompressed fallback when AUX DPCD 0x0000e is unreadable and
     * dp_manual_enabled=false: 1,078,000 kHz RGB8 (25,872 Mbps <= nominal 25,920 Mbps) still
     * issues DP_CTRL HBR3 x4 instead of being diverted into DSC with unverified sink caps. */
    reset_mock();
    reset_dev_masks(&dev);
    mock_max_link_rate = 4U; /* HBR3 */
    mock_uhbr_mask = 0U;
    mock_aux_0e_fail = true;
    {
        struct nv_rs_kms_mode_timings m_hbr3_legacy = {
            .pixel_clock_khz = 1078000U, .hdisplay = 3840U, .htotal = 4000U, .vdisplay = 2160U, .vtotal = 2222U
        };
        seed_dp_sink(&dev, 0x0800U);
        assert(dev.dp_sink[11].state == KMS_DP_SINK_FAKE);
        assert(kms_train_dp_link_gsp(&dev, 0x0800U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                     &m_hbr3_legacy, 1078000000ULL, false, false, &plan));
        assert(plan.dsc_enabled == 0U && log_ev[2].cmd == NV0073_CMD_DP_CTRL &&
               (log_ev[2].arg1 & 0xff1fU) == 0x1e04U);
        assert(dev.dp_sink[11].state == KMS_DP_SINK_FAKE);
        assert(dev.dp_sink[11].bw == KMS_DP_FAKE_LINK_BW &&
               dev.dp_sink[11].lanes == KMS_DP_FAKE_LANES);
    }

    /* 20e. In manual DP mode, SET_SOR_FLUSH_MODE(true) failure MUST abort before DP_CTRL
     * or SET_SOR_FLUSH_MODE(false). */
    reset_mock();
    reset_dev_masks(&dev);
    dev.dp_manual_enabled = true;
    mock_dp_manual_enabled = true;
    mock_flush_enter_fail = true;
    assert(!kms_train_dp_link_gsp(&dev, 0x0800U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                  &m_27gl850, 568720000ULL, false, false, &plan));
    assert(log_n == 2U && log_ev[1].cmd == NV5070_CMD_SET_SOR_FLUSH_MODE && log_ev[1].arg0 == 1U);
    for (u32 i = 0U; i < log_n; i++)
        assert(log_ev[i].cmd != NV0073_CMD_DP_CTRL);

    /* 22. GET_CAPS byte 0x1d == 0 sets DISABLE_DOWNSPREAD and USE_DOWNSPREAD_FORCE. */
    reset_mock();
    reset_dev_masks(&dev);
    mock_downspread = 0U;
    assert(kms_train_dp_link_gsp(&dev, 0x0800U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                 &m_27gl850, 568720000ULL, false, false, &plan));
    assert(log_ev[2].cmd == NV0073_CMD_DP_CTRL && log_ev[2].arg0 == 0x187U &&
           log_ev[2].arg1 == 0x1404U);

    /* 23. TRAIN_PHY_REPEATER when the GPU flag is set and both counts are 0. */
    reset_mock();
    reset_dev_masks(&dev);
    seed_dp_sink(&dev, 0x0800U);
    assert(dev.dp_sink[11].phy_dpcd_ok && dev.dp_sink[11].phy_rm_ok &&
           dev.dp_sink[11].phy_dpcd == 0U && dev.dp_sink[11].phy_rm == 0U);
    mock_phy_repeater = 1U;
    assert(kms_train_dp_link_gsp(&dev, 0x0800U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                 &m_27gl850, 568720000ULL, false, false, &plan));
    assert(log_ev[2].cmd == NV0073_CMD_DP_CTRL && log_ev[2].arg0 == 0x2083U &&
           (log_ev[2].arg1 & 0x00780000U) == 0U && log_ev[2].arg1 == 0x1404U);

    /* 23b. One repeater: a successful FALLBACK_CONFIG at target 1 continues to target 0. */
    reset_mock();
    reset_dev_masks(&dev);
    mock_phy_repeater = 1U;
    mock_lttpr_byte = 0x80U;
    mock_dfp_phy = 1U;
    seed_dp_sink(&dev, 0x0800U);
    assert(dev.dp_sink[11].phy_dpcd == 1U && dev.dp_sink[11].phy_rm == 1U);
    mock_dp_ctrl_fail_n = 1U;
    mock_dp_ctrl_retry_ms = 0U;
    assert(kms_train_dp_link_gsp(&dev, 0x0800U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                 &m_27gl850, 568720000ULL, false, false, &plan));
    {
        u32 ctrl_n = 0U;
        bool saw_fb_t1 = false, saw_t0 = false;
        for (u32 i = 0U; i < log_n; i++) {
            if (log_ev[i].cmd != NV0073_CMD_DP_CTRL)
                continue;
            ctrl_n++;
            if ((log_ev[i].arg0 & NV0073_DP_CMD_FALLBACK_CONFIG) != 0U &&
                (log_ev[i].arg1 & 0x00780000U) == 0x00080000U)
                saw_fb_t1 = true;
            if ((log_ev[i].arg0 & NV0073_DP_CMD_FALLBACK_CONFIG) == 0U &&
                (log_ev[i].arg1 & 0x00780000U) == 0U)
                saw_t0 = true;
        }
        assert(ctrl_n == 3U && saw_fb_t1 && saw_t0);
    }

    /* 24. retryTimeMs: two refused DP_CTRL calls, two sleeps, then success. No fallback. */
    reset_mock();
    reset_dev_masks(&dev);
    mock_dp_ctrl_fail_n = 2U;
    mock_dp_ctrl_retry_ms = 5U;
    assert(kms_train_dp_link_gsp(&dev, 0x0800U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                 &m_27gl850, 568720000ULL, false, false, &plan));
    {
        u32 ctrl_n = 0U, conn_n = 0U;
        for (u32 i = 0U; i < log_n; i++) {
            if (log_ev[i].cmd == NV0073_CMD_DP_CTRL)
                ctrl_n++;
            if (log_ev[i].cmd == NV0073_CMD_SYSTEM_GET_CONNECT_STATE)
                conn_n++;
            assert((log_ev[i].arg0 & NV0073_DP_CMD_FALLBACK_CONFIG) == 0U ||
                   log_ev[i].cmd != NV0073_CMD_DP_CTRL);
        }
        assert(ctrl_n == 3U && conn_n == 2U);
        assert(sleep_calls == 2U && last_sleep_ms == 5U);
    }

    /* 25. NOTIFY_LT stays off unless the param and the GMC ABI are both set. */
    reset_mock();
    reset_dev_masks(&dev);
    dp_notify_lt = true;
    assert(kms_train_dp_link_gsp(&dev, 0x0800U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                 &m_27gl850, 568720000ULL, false, false, &plan));
    for (u32 i = 0U; i < log_n; i++)
        assert(log_ev[i].cmd != NV0073_CMD_DP_NOTIFY_LT);
    reset_mock();
    reset_dev_masks(&dev);
    dp_notify_lt = true;
    dev.caps.rm_abi_flags |= NV_RS_KMS_ABI_FLAG_GMC;
    assert(kms_train_dp_link_gsp(&dev, 0x0800U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                 &m_27gl850, 568720000ULL, false, false, &plan));
    {
        u32 note_n = 0U;
        bool saw_ctrl = false;
        for (u32 i = 0U; i < log_n; i++) {
            if (log_ev[i].cmd == NV0073_CMD_DP_CTRL)
                saw_ctrl = true;
            if (log_ev[i].cmd == NV0073_CMD_DP_NOTIFY_LT) {
                assert(log_ev[i].size == 12U);
                assert(log_ev[i].payload[8] == (saw_ctrl ? 0U : 1U));
                note_n++;
            }
        }
        assert(note_n == 2U && saw_ctrl);
    }

    /* 26. SET_MANUAL_DISPLAYPORT helper is idempotent. The probe gate is dp_manual_at_init. */
    reset_mock();
    reset_dev_masks(&dev);
    assert(!dp_manual_at_init);
    assert(!dev.dp_manual_enabled);
    assert(kms_enable_dp_manual_mode_gsp(&dev));
    assert(dev.dp_manual_enabled && mock_dp_manual_enabled);
    assert(log_n == 1U && log_ev[0].cmd == NV0073_CMD_DP_SET_MANUAL_DISPLAYPORT);
    assert(kms_enable_dp_manual_mode_gsp(&dev));
    assert(log_n == 1U);

    /* 21. Direct Rust FFI edge-case coverage for nv_rs_modeset_calc_dp_sst_watermark(). */
    {
        u32 tu = 0U, wm = 0U, hb = 0U, vb = 0U;
        u8 caps60[60], caps64[64];
        memset(caps60, 0, sizeof(caps60));
        memset(caps64, 0, sizeof(caps64));

        assert(nv_rs_modeset_calc_dp_sst_watermark(NULL, 0U, 0x14U, 4U, 148500000ULL, 1920U, 2200U, 8U,
                                                   NULL, &wm, &hb, &vb) == -22);
        assert(nv_rs_modeset_calc_dp_sst_watermark(NULL, 0U, 0x14U, 4U, 148500000ULL, 1920U, 2200U, 8U,
                                                   &tu, NULL, &hb, &vb) == -22);
        assert(nv_rs_modeset_calc_dp_sst_watermark(NULL, 0U, 0x14U, 4U, 148500000ULL, 1920U, 2200U, 8U,
                                                   &tu, &wm, NULL, &vb) == -22);
        assert(nv_rs_modeset_calc_dp_sst_watermark(NULL, 0U, 0x14U, 4U, 148500000ULL, 1920U, 2200U, 8U,
                                                   &tu, &wm, &hb, NULL) == -22);
        assert(nv_rs_modeset_calc_dp_sst_watermark(NULL, 0U, 0x14U, 4U, 148500000ULL, 1920U, 2200U, 7U,
                                                   &tu, &wm, &hb, &vb) == -22);
        assert(nv_rs_modeset_calc_dp_sst_watermark(NULL, 0U, 0x05U, 4U, 148500000ULL, 1920U, 2200U, 8U,
                                                   &tu, &wm, &hb, &vb) == -22);
        assert(nv_rs_modeset_calc_dp_sst_watermark(NULL, 0U, 0x14U, 3U, 148500000ULL, 1920U, 2200U, 8U,
                                                   &tu, &wm, &hb, &vb) == -22);
        assert(nv_rs_modeset_calc_dp_sst_watermark(NULL, 0U, 0x14U, 4U, 0ULL, 1920U, 2200U, 8U,
                                                   &tu, &wm, &hb, &vb) == -22);
        assert(nv_rs_modeset_calc_dp_sst_watermark(NULL, 0U, 0x14U, 4U, 148500000ULL, 60U, 2200U, 8U,
                                                   &tu, &wm, &hb, &vb) == -22);
        assert(nv_rs_modeset_calc_dp_sst_watermark(NULL, 0U, 0x14U, 4U, 148500000ULL, 1920U, 1920U, 8U,
                                                   &tu, &wm, &hb, &vb) == -22);

        /* 60B and 64B DP_GET_CAPS: caps[0x16] toggles increased watermark floor (20 -> 22). */
        assert(nv_rs_modeset_calc_dp_sst_watermark(caps60, sizeof(caps60), 0x1eU, 4U, 148500000ULL,
                                                   1920U, 2200U, 8U, &tu, &wm, &hb, &vb) == 0);
        assert(tu == 64U && wm == 20U);
        caps60[0x16] = 1U;
        assert(nv_rs_modeset_calc_dp_sst_watermark(caps60, sizeof(caps60), 0x1eU, 4U, 148500000ULL,
                                                   1920U, 2200U, 8U, &tu, &wm, &hb, &vb) == 0);
        assert(tu == 64U && wm == 22U);
        caps64[0x16] = 1U;
        assert(nv_rs_modeset_calc_dp_sst_watermark(caps64, sizeof(caps64), 0x1eU, 4U, 148500000ULL,
                                                   1920U, 2200U, 8U, &tu, &wm, &hb, &vb) == 0);
        assert(tu == 64U && wm == 22U);
        /* Short caps (< 60B) safely ignore caps[0x16] and fall back to floor 20. */
        assert(nv_rs_modeset_calc_dp_sst_watermark(caps60, 16U, 0x1eU, 4U, 148500000ULL,
                                                   1920U, 2200U, 8U, &tu, &wm, &hb, &vb) == 0);
        assert(tu == 64U && wm == 20U);

        /* 6, 10, 12 bpc valid calls and -34 (-ERANGE) bandwidth failure. */
        assert(nv_rs_modeset_calc_dp_sst_watermark(NULL, 0U, 0x06U, 4U, 148500000ULL, 1920U, 2200U, 6U,
                                                   &tu, &wm, &hb, &vb) == 0 && tu == 64U);
        assert(nv_rs_modeset_calc_dp_sst_watermark(NULL, 0U, 0x14U, 4U, 148500000ULL, 1920U, 2200U, 10U,
                                                   &tu, &wm, &hb, &vb) == 0 && tu == 64U);
        assert(nv_rs_modeset_calc_dp_sst_watermark(NULL, 0U, 0x1eU, 4U, 148500000ULL, 1920U, 2200U, 12U,
                                                   &tu, &wm, &hb, &vb) == 0 && tu == 64U);
        assert(nv_rs_modeset_calc_dp_sst_watermark(NULL, 0U, 0x1eU, 4U, 1188000000ULL, 3840U, 4000U, 8U,
                                                   &tu, &wm, &hb, &vb) == -34);
    }

    return 0;
}
"""

DRM_CLOCK_TEST_HEADER = r"""
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>

typedef uint8_t u8;
typedef uint32_t u32;
typedef uint64_t u64;

struct drm_device { int dummy; };
struct drm_format_info { u32 format; };
struct drm_framebuffer { const struct drm_format_info *format; };
struct drm_plane_state { struct drm_framebuffer *fb; };
struct drm_plane { struct drm_plane_state *state; };
struct drm_crtc { struct drm_device *dev; struct drm_plane *primary; };
struct drm_connector_state { struct drm_crtc *crtc; };
struct drm_connector { struct drm_device *dev; struct drm_connector_state *state; };
struct drm_display_mode {
    int hdisplay, hsync_start, hsync_end, htotal;
    int vdisplay, vsync_start, vsync_end, vtotal;
    int clock;
    u32 flags;
};
enum drm_mode_status { MODE_OK = 0, MODE_CLOCK_HIGH = 1, MODE_CLOCK_LOW = 2 };
#define NV_RS_HAVE_DRM_CONN_MODE_VALID_CONST 1
struct drm_crtc_state {
    bool enable;
    bool active;
    bool async_flip;
    bool needs_modeset;
    struct drm_display_mode adjusted_mode;
};
typedef struct drm_crtc_state nv_rs_drm_atomic_state_t;

struct nv_rs_kms_device { int dummy; };
struct nv_rs_kms_mode_timings {
    u32 pixel_clock_khz;
    u32 hdisplay, hsync_start, hsync_end, htotal;
    u32 vdisplay, vsync_start, vsync_end, vtotal;
    u32 flags;
};
struct nv_rs_kms_gpu_caps {
    u8  display_present;
    u32 core_channel_class;
};
struct nv_rs_kms_connector_info {
    u32 dpy_id, type, sor_index;
};
struct nv_rs_drm_connector {
    struct drm_connector base;
    struct nv_rs_kms_connector_info info;
};
struct nv_rs_drm_device {
    struct nv_rs_kms_gpu_caps caps;
    struct nv_rs_kms_device *kms_dev;
    u32 num_connectors;
    struct nv_rs_drm_connector connectors[2];
};
struct nv_rs_kms_ops {
    int (*validate_mode)(struct nv_rs_kms_device *dev, u32 dpy_id,
                         u32 connector_type, u32 sor_index,
                         const struct nv_rs_kms_mode_timings *mode,
                         u32 fb_format);
};

static struct nv_rs_kms_ops nv_kms;
static struct nv_rs_drm_device mock_nv_dev;
static struct drm_plane_state *mock_new_ps;
static struct drm_plane_state *mock_old_ps;
static u32 mock_validate_calls;
static u32 mock_validate_last_dpy;
static u32 mock_validate_last_fmt;
static u32 mock_validate_last_clk;
static int mock_validate_rc;

static int mock_validate_mode(struct nv_rs_kms_device *dev, u32 dpy_id,
                              u32 connector_type, u32 sor_index,
                              const struct nv_rs_kms_mode_timings *mode,
                              u32 fb_format) {
    (void)dev; (void)connector_type; (void)sor_index;
    mock_validate_calls++;
    mock_validate_last_dpy = dpy_id;
    mock_validate_last_fmt = fb_format;
    mock_validate_last_clk = mode ? mode->pixel_clock_khz : 0U;
    return mock_validate_rc;
}

static struct nv_rs_drm_device *to_nv_drm_dev(struct drm_device *dev) {
    (void)dev;
    return &mock_nv_dev;
}
static struct nv_rs_kms_device *nv_rs_kms_enter(struct nv_rs_drm_device *nv_dev, int *idx) {
    *idx = 0;
    return nv_dev->kms_dev;
}
static void nv_rs_kms_exit(int idx) { (void)idx; }
static struct nv_rs_drm_connector *to_nv_conn(struct drm_connector *c) {
    return (struct nv_rs_drm_connector *)((char *)c - offsetof(struct nv_rs_drm_connector, base));
}
static struct drm_crtc_state *drm_atomic_get_new_crtc_state(nv_rs_drm_atomic_state_t *s,
                                                            struct drm_crtc *c) {
    (void)c;
    return s;
}
static struct drm_connector_state *drm_atomic_get_new_connector_state(nv_rs_drm_atomic_state_t *s,
                                                                      struct drm_connector *c) {
    (void)s;
    return c->state;
}
static struct drm_plane_state *drm_atomic_get_new_plane_state(nv_rs_drm_atomic_state_t *s,
                                                              struct drm_plane *p) {
    (void)s; (void)p;
    return mock_new_ps;
}
static bool nv_rs_async_flip_fb_programmable(struct nv_rs_drm_device *nv_dev,
                                             struct drm_plane_state *ps) {
    (void)nv_dev; (void)ps;
    return true;
}
static struct drm_plane_state *drm_atomic_get_old_plane_state(nv_rs_drm_atomic_state_t *s,
                                                              struct drm_plane *p) {
    (void)s; (void)p;
    return mock_old_ps;
}
static bool drm_atomic_crtc_needs_modeset(const struct drm_crtc_state *s) {
    return s->needs_modeset;
}
"""

DRM_CLOCK_TEST_MAIN = r"""
int main(void) {
    struct drm_device ddev = {0};
    struct drm_crtc crtc = { .dev = &ddev };
    struct drm_crtc_state st = {
        .enable = true,
        .active = true,
        .adjusted_mode = { .hdisplay = 3840, .vdisplay = 2160, .clock = 2331750 },
    };

    /* Ada (C77D < C97D): 2,331,750 kHz exceeds 31-bit single-head limit -> -EINVAL. */
    mock_nv_dev.caps.display_present = 1;
    mock_nv_dev.caps.core_channel_class = 0xc77dU;
    assert(nv_rs_crtc_atomic_check(&crtc, &st) == -EINVAL);

    /* Exact 31-bit boundary: 2,147,483 kHz passes, 2,147,484 kHz fails. */
    st.adjusted_mode.clock = 2147483;
    assert(nv_rs_crtc_atomic_check(&crtc, &st) == 0);
    st.adjusted_mode.clock = 2147484;
    assert(nv_rs_crtc_atomic_check(&crtc, &st) == -EINVAL);

    /* 4K@144Hz (1,269,000 kHz) passes on Ada C77D. */
    st.adjusted_mode.clock = 1269000;
    assert(nv_rs_crtc_atomic_check(&crtc, &st) == 0);

    /* Blackwell C97D & CA7D program high clock bits -> 2,331,750 kHz passes. */
    st.adjusted_mode.clock = 2331750;
    mock_nv_dev.caps.core_channel_class = 0xc97dU;
    assert(nv_rs_crtc_atomic_check(&crtc, &st) == 0);
    mock_nv_dev.caps.core_channel_class = 0xca7dU;
    assert(nv_rs_crtc_atomic_check(&crtc, &st) == 0);

    /* Headless (display_present == 0) does not reject high clock. */
    mock_nv_dev.caps.display_present = 0;
    mock_nv_dev.caps.core_channel_class = 0xc77dU;
    assert(nv_rs_crtc_atomic_check(&crtc, &st) == 0);

    /* Negative or zero clock rejected cleanly. */
    mock_nv_dev.caps.display_present = 1;
    st.adjusted_mode.clock = 0;
    assert(nv_rs_crtc_atomic_check(&crtc, &st) == -EINVAL);
    st.adjusted_mode.clock = -1;
    assert(nv_rs_crtc_atomic_check(&crtc, &st) == -EINVAL);

    /* Connector mode_valid mirrors pre-C97D 31-bit filter so 4K@240Hz is pruned
     * before atomic modeset, letting userspace auto-select 4K@120Hz DSC. */
    struct nv_rs_drm_connector nv_conn;
    memset(&nv_conn, 0, sizeof(nv_conn));
    nv_conn.base.dev = &ddev;
    nv_conn.info.dpy_id = 0x2000U;
    nv_conn.info.type = 3U;
    nv_conn.info.sor_index = 1U;
    struct drm_display_mode m = { .hdisplay = 3840, .htotal = 4000, .vdisplay = 2160, .vtotal = 2222, .clock = 2331750 };
    mock_nv_dev.caps.display_present = 1;
    mock_nv_dev.caps.core_channel_class = 0xc77dU;
    assert(nv_rs_conn_mode_valid(&nv_conn.base, &m) == MODE_CLOCK_HIGH);
    m.clock = 2147484;
    assert(nv_rs_conn_mode_valid(&nv_conn.base, &m) == MODE_CLOCK_HIGH);
    m.clock = 2147483;
    assert(nv_rs_conn_mode_valid(&nv_conn.base, &m) == MODE_OK);
    m.clock = 1188000; /* 4K@120Hz DSC */
    assert(nv_rs_conn_mode_valid(&nv_conn.base, &m) == MODE_OK);
    m.clock = 2331750;
    mock_nv_dev.caps.core_channel_class = 0xc97dU;
    assert(nv_rs_conn_mode_valid(&nv_conn.base, &m) == MODE_OK);
    mock_nv_dev.caps.display_present = 0;
    mock_nv_dev.caps.core_channel_class = 0xc77dU;
    assert(nv_rs_conn_mode_valid(&nv_conn.base, &m) == MODE_OK);
    mock_nv_dev.caps.display_present = 1;
    assert(nv_rs_conn_mode_valid(&nv_conn.base, NULL) == MODE_CLOCK_LOW);
    m.clock = 0;
    assert(nv_rs_conn_mode_valid(&nv_conn.base, &m) == MODE_CLOCK_LOW);

    /* Major C4IM5: Both mode_valid and atomic_check delegate link/DSC feasibility to
     * nv_kms.validate_mode, while steady-state page flips skip RM/AUX round-trips! */
    struct nv_rs_kms_device dummy_kms = {0};
    struct drm_connector_state cs = { .crtc = &crtc };
    struct drm_format_info fmt8 = { .format = 0x34325258U };
    struct drm_format_info fmt10 = { .format = 0x30335258U };
    struct drm_framebuffer fb8 = { .format = &fmt8 };
    struct drm_framebuffer fb10 = { .format = &fmt10 };
    struct drm_plane_state ps8 = { .fb = &fb8 };
    struct drm_plane_state ps10 = { .fb = &fb10 };
    struct drm_plane prim = { .state = &ps8 };
    crtc.primary = &prim;
    mock_nv_dev.kms_dev = &dummy_kms;
    mock_nv_dev.num_connectors = 1U;
    mock_nv_dev.connectors[0] = nv_conn;
    mock_nv_dev.connectors[0].base.state = &cs;
    nv_kms.validate_mode = mock_validate_mode;

    /* mode_valid rejects unavailable DSC with MODE_CLOCK_HIGH */
    mock_validate_calls = 0U;
    mock_validate_rc = -EINVAL;
    m.clock = 1188000;
    assert(nv_rs_conn_mode_valid(&nv_conn.base, &m) == MODE_CLOCK_HIGH);
    assert(mock_validate_calls == 1U && mock_validate_last_dpy == 0x2000U && mock_validate_last_clk == 1188000U);

    /* atomic_check rejects on modeset with -EINVAL */
    mock_validate_calls = 0U;
    mock_old_ps = &ps8;
    mock_new_ps = &ps8;
    st.needs_modeset = true;
    st.adjusted_mode = m;
    assert(nv_rs_crtc_atomic_check(&crtc, &st) == -EINVAL);
    assert(mock_validate_calls == 1U && mock_validate_last_dpy == 0x2000U && mock_validate_last_fmt == 0x34325258U);

    /* Steady-state page flip (needs_modeset=false, same format) skips validate_mode */
    mock_validate_calls = 0U;
    st.needs_modeset = false;
    assert(nv_rs_crtc_atomic_check(&crtc, &st) == 0);
    assert(mock_validate_calls == 0U);

    /* 8bpc -> 10bpc format switch triggers validate_mode even without needs_modeset! */
    mock_new_ps = &ps10;
    assert(nv_rs_crtc_atomic_check(&crtc, &st) == -EINVAL);
    assert(mock_validate_calls == 1U && mock_validate_last_fmt == 0x30335258U);
    return 0;
}
"""

DISABLE_ORDER_HEADER = r"""
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

typedef uint8_t u8;
typedef uint32_t u32;
typedef uint64_t u64;

#define __iomem
#define NV_RS_KMS_MAX_HEADS 4U
static int nv_rs_kms_lock;
#define mutex_lock(m) ((void)(m))
#define mutex_unlock(m) ((void)(m))
#define NVDISP_CORE_HEAD_BASE 0x2000U
struct nv_rs_kms_mode_timings { u32 hdisplay; };
struct nv_rs_dp_dsc_plan { u32 dsc_enabled; };
struct nv_rs_modeset_dma_buf { void *cpu_va; };
struct nv_rs_kms_head_state {
    bool hw_active;
    bool hw_detach_pending;
    bool hw_disable_cleanup_pending;
    u32  hw_pending_cleanup_dpy_mask;
    u32  hw_dpy_id, hw_sor;
    bool hw_dsc_enabled;
    struct nv_rs_dp_dsc_plan hw_dsc_plan;
    u64  hw_cursor_handle_id;
    u32  hw_cursor_w;
    u32  hw_fb_format;
    struct nv_rs_kms_mode_timings hw_mode;
    bool hw_win_off;
    bool crc_notifier_ready;
};
struct nv_rs_kms_device {
    bool hw_channels_ready, dp_manual_enabled;
    u32 ca_boot_dpy, ca_boot_head;
    struct { u32 core_channel_class; } caps;
    void __iomem *disp_bar0;
    struct nv_rs_modeset_dma_buf core_pb;
    u32 core_put;
    u32 dsc_teardown_sink_mask;
    u32 dsc_teardown_fec_mask;
    u32 dsc_teardown_fec_ready_mask;
    u32 dsc_disconnected_mask;
    u64 dsc_teardown_gen;
    struct nv_rs_kms_head_state heads[NV_RS_KMS_MAX_HEADS];
};
struct nv_rs_kms_head_commit {
    u32 head;
    u32 enable;
    u32 dpy_id;
    u32 fb_format;
    struct nv_rs_kms_mode_timings mode;
};

#define NVDISP_CORE_WIN_SET_CTRL_BASE 0x1000U
#define NVDISP_HEAD_SET_CTRL_CURSOR   0x009cU
#define NVDISP_HEAD_SET_CRC_CONTROL   0x0184U
#define NVDISP_HEAD_SET_CONTEXT_DMA_CRC 0x0180U
#define NVDISP_HEAD_SET_DISPLAY_ID0   0x0020U
#define NVDISP_CORE_UPDATE            0x0200U

static bool mock_make_room_ok = true;
static bool mock_idle_ok = false;
static bool mock_teardown_ok = true;
static u32  make_room_calls = 0;
static u32  teardown_calls = 0;
static u32  kickoff_calls = 0;
static bool saw_cursor_disable_push = false;
static bool cursor_disable_before_kickoff = false;

static bool nvdisp_fourcc_is_10bpc(u32 f) { return f == 10U; }
static bool nvdisp_pb_make_room(void *c, struct nv_rs_modeset_dma_buf *pb, u32 *put, u32 n) {
    (void)c; (void)pb; (void)put; (void)n;
    make_room_calls++;
    return mock_make_room_ok;
}
static void nvdisp_pb_push1(struct nv_rs_modeset_dma_buf *pb, u32 *put, u32 m, u32 d) {
    (void)pb; *put += 8U;
    if ((m & 0x3ffU) == NVDISP_HEAD_SET_CTRL_CURSOR && d == 0xcfU)
        saw_cursor_disable_push = true;
}
static u32 nvdisp_cursor_ctrl_disabled(struct nv_rs_kms_device *dev) { (void)dev; return 0xcfU; }
static void kms_audio_disable_head(struct nv_rs_kms_device *dev, struct nv_rs_kms_head_state *hs, bool pre_modeset) {
    (void)dev; (void)hs; (void)pre_modeset;
}
static void nvdisp_pb_kickoff(void *c, u32 put) {
    (void)c; (void)put;
    if (saw_cursor_disable_push)
        cursor_disable_before_kickoff = true;
    kickoff_calls++;
}
static bool nvdisp_pb_wait_idle(void *c, u32 put) { (void)c; (void)put; return mock_idle_ok; }
static bool kms_dp_teardown_dsc_gsp(struct nv_rs_kms_device *dev, u32 dpy_id) {
    teardown_calls++;
    if (!mock_teardown_ok && (dev->dsc_teardown_sink_mask & dpy_id) != 0U) {
        /* Simulate GPU FEC & 0x120 succeeding while sink 0x160 stays pending. */
        dev->dsc_teardown_fec_mask &= ~dpy_id;
        dev->dsc_teardown_fec_ready_mask &= ~dpy_id;
        return false;
    }
    dev->dsc_teardown_sink_mask &= ~dpy_id;
    dev->dsc_teardown_fec_mask &= ~dpy_id;
    dev->dsc_teardown_fec_ready_mask &= ~dpy_id;
    return true;
}
"""


def extract_block(source: str, start_marker: str, end_marker: str) -> str:
    start = source.index(start_marker)
    end = source.index(end_marker, start) + len(end_marker)
    return source[start:end]


def extract_function(source: str, signature: str) -> str:
    start = 0
    while True:
        start = source.index(signature, start)
        brace = source.find("{", start)
        semi = source.find(";", start)
        if brace < 0:
            raise ValueError(f"no body for {signature!r}")
        if 0 <= semi < brace:
            start = semi + 1
            continue
        end = source.index("\n}", start)
        return source[start:end + 2]


def kms_fail_macro(source):
    start = source.index("#define kms_fail(")
    line_end = source.index("\n", start)
    line = source[start:line_end]
    if line.rstrip().endswith("\\"):
        return extract_block(source, "#define kms_fail(", "\t})\n")
    return (
        "#ifndef pr_warn_ratelimited\n"
        "#define pr_warn_ratelimited(...) ((void)0)\n"
        "#endif\n"
        "#ifndef NV_RS_FAIL\n"
        "#define NV_RS_FAIL(module, rc, fmt, ...) \\\n"
        "\t({ pr_warn_ratelimited(module \": %s: \" fmt \"\\n\", __func__, ##__VA_ARGS__); (rc); })\n"
        "#endif\n"
        + line
        + "\n"
    )



# For probes that check only the order of the core detach and the DSC teardown.
DETACH_WINDOW_STUB = "static void kms_hw_detach_window(struct nv_rs_kms_device *dev, u32 head) { (void)dev; (void)head; }"


def detach_head_core(source, detach_window=DETACH_WINDOW_STUB):
    return "\n".join((
        "#define NVDISP_CORE_SOR_SET_CTRL_BASE 0x0300U\n#define NVDISP_SOR_NONE 0xffffffffU",
        detach_window,
        extract_function(source, "static void ca_independent_core_update("),
        extract_function(source, "static bool ca_firmware_head("),
        extract_function(source, "static bool kms_hw_detach_head_core("),
    ))


def detach_window(source):
    return "\n".join((
        extract_block(source, "#define NVDISP_WIN_COMMIT_BYTES", "\n"),
        *(extract_function(source, signature) for signature in (
            "static bool nvdisp_poll_eq(", "static bool nvdisp_win_wait_off(",
            "static bool kms_hw_window_usable(", "static void kms_hw_push_window_off(",
            "static void kms_hw_kick_window_update(", "static void kms_hw_detach_window(")),
    ))


CLOSE_CHANNEL_FIELDS = r"""
#define NV_KMS_H_CORE_CH 0x00080020U
#define NV_KMS_H_WIN_CH_BASE 0x00080030U
#define NV_KMS_H_CURSOR_CH_BASE 0x00080040U
    void __iomem *disp_bar0, *disp_fe;
    struct nv_rs_modeset_dma_buf core_pb, notify_pb, win_pb[NV_RS_KMS_MAX_HEADS];
    u32 core_put, win_put[NV_RS_KMS_MAX_HEADS];
    bool rm_disp_ready, core_ch_ready;
    bool win_ready[NV_RS_KMS_MAX_HEADS], cursor_ready[NV_RS_KMS_MAX_HEADS];
"""


def close_device(source):
    signature = "static void kms_put_device_locked(struct nv_rs_kms_device *dev)\n{"
    return extract_function(source, signature) + "\n" + extract_function(source, "static void kms_close_device(")


def close_dependencies(source):
    # Both probes run without an FE mapping. Unexpected MMIO writes or
    # DMA parking must fail. The open probe models individual channel frees.
    return r"""
#define NV_UDISP_CHANNEL_STRIDE 0x1000U
#define detach_pushbuf true
#define atomic_read(p) (*(p))
#define atomic64_read(p) (*(p))
#define nv_rs_irq_stats_dump() ((void)0)
#define nv_rs_modeset_dma_park(...) abort()
#define nv_rs_modeset_gsp_detach_pushbuf(...) (abort(), 0U)
#define writel(...) abort()
#define udelay(us) ((void)(us))
#define usleep_range(lo, hi) ((void)(lo), (void)(hi))
#define pr_warn_ratelimited pr_info
static void pr_info(const char *fmt, ...) { (void)fmt; }
static u32 readl(const void *p) { return *(const u32 *)p; }
/* Kept only from the FE block, which these probes never reach without an FE mapping. */
static void kms_save_disp_instmem(u32 gpu_id, u32 cfg, u32 addr) {
    (void)gpu_id; (void)cfg; (void)addr;
    abort();
}
static void list_splice_init(struct list_head *from, struct list_head *to) {
    if (!list_empty(from)) {
        struct list_head *first = from->next, *last = from->prev;
        first->prev = to;
        last->next = to->next;
        to->next->prev = last;
        to->next = first;
        INIT_LIST_HEAD(from);
    }
}
/* These close fixtures allocate no scanout memory. */
static void kms_release_retained_mem_list(struct list_head *list, u32 gpu_id) {
    assert(list_empty(list) && gpu_id != 0U);
}
static u32 released_client;
static void nv_rs_modeset_dma_release_client(u32 gpu, u32 client) {
    assert(gpu == 0x10U);
    released_client = client;
}
""" + "\n".join((
        extract_function(source, "static void kms_dma_release("),
        extract_function(source, "static void kms_retained_session_release("),
        extract_function(source, "static void kms_retire_retained_sessions("),
    ))


class ModesetDpDscTests(unittest.TestCase):
    def _run_probe(self, probe: Path, case_name: str, *, cwd: str | Path | None = None, timeout: float = 15) -> None:
        try:
            subprocess.run([str(probe)], cwd=cwd, check=True, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            raise self.failureException(f"{case_name} probe timed out after {timeout}s") from exc

    def test_run_probe_timeout_names_case(self) -> None:
        with mock.patch.object(subprocess, "run", side_effect=subprocess.TimeoutExpired(["probe"], 15)):
            with self.assertRaisesRegex(AssertionError, "demo_case probe timed out after 15s"):
                self._run_probe(Path("probe"), "demo_case")

    def test_dp14_dsc_link_training_teardown_rollback_and_core_push(self):
        source = MODESET_SOURCE.read_text()
        self.assertIn("if (dp_manual_at_init)", source)

        defines = "\n".join(
            line for line in source.splitlines()
            if line.startswith((
                "#define NV0073_CMD_DP",
                "#define NV0073_DP_",
                "#define NV_ERR_BUSY_RETRY",
                "#define NV_ERR_TIMEOUT",
                "#define NV_DPCD_REV",
                "#define NV_DPCD_MAX_",
                "#define NV_DPCD_MAIN_",
                "#define NV_DPCD14_",
                "#define NV_DPCD20_",
                "#define NV0073_CMD_DFP",
                "#define NV0073_CMD_SYSTEM_GET_CONNECT",
                "#define KMS_DP_RX_CAPS_",
                "#define NV5070_CMD_SET_SOR_FLUSH_MODE",
                "#define NVDISP_HEAD_SET_DSC_",
                "#define NVDISP_HEAD_DSC_",
                "#define NVDISP_SOR_PROTO_",
            ))
        )
        structs = extract_block(
            source,
            "struct nv_rs_dp_dsc_mode {",
            "\tu32 pps[32];\n};",
        )
        funcs = [
            kms_fail_macro(source),
            extract_function(source, "static struct mutex *kms_dp_aux_mutex("),
            extract_function(source, "static bool kms_set_sor_flush_mode_gsp("),
            extract_function(source, "static bool kms_train_dp2x_uhbr_gsp("),
            extract_function(source, "static bool kms_query_dp_caps_gsp("),
            extract_function(source, "static void kms_dp_log_connect_state("),
            extract_function(source, "static void kms_dp_log_caps("),
            extract_function(source, "static int kms_dp_sink_index("),
            extract_function(source, "static void kms_dp_sink_make_fake("),
            extract_function(source, "static u32 kms_dp_sink_bump_obs_locked("),
            extract_function(source, "static u32 kms_dp_sink_begin_obs("),
            extract_function(source, "static void kms_dp_sink_store("),
            extract_function(source, "static void kms_dp_sink_load("),
            extract_function(source, "static bool kms_dp_aux_transfer_gsp("),
            extract_function(source, "static bool kms_dp_configure_fec_gsp("),
            extract_function(source, "static bool kms_dp_set_sink_dsc_enable_gsp("),
            extract_function(source, "static bool kms_dp_clear_sink_fec_ready_gsp("),
            extract_function(source, "static bool kms_enable_dp_manual_mode_gsp("),
            extract_function(source, "static bool kms_dp_config_stream_sst_gsp("),
            extract_function(source, "static u32 kms_dp14_norm_link_bw("),
            extract_function(source, "static u64 kms_dp14_uncomp_cap_mbps("),
            extract_function(source, "static u64 kms_dp14_uncomp_cap_bps_margin("),
            extract_function(source, "static void kms_dp_mark_dsc_cleanup(struct nv_rs_kms_device *dev, u32 sink_bits,\n\t\t\t\t    u32 fec_bits, u32 fec_ready_bits)\n{"),
            extract_function(source, "static u32 kms_dp_pending_dsc_mask_locked("),
            extract_function(source, "static u32 kms_dp_pending_dsc_mask(const struct nv_rs_kms_device *dev)\n{"),
            extract_function(source, "static void kms_dp_clear_disconnected("),
            extract_function(source, "static bool kms_dp_teardown_dsc_locked("),
            extract_function(source, "static bool kms_dp_select_sst_rate("),
            extract_function(source, "static u32 kms_dp_ctrl_gsp("),
            extract_function(source, "static bool kms_dp_notify_lt_send("),
            extract_function(source, "static u32 kms_dp_ornament_cmd("),
            extract_function(source, "static u32 kms_dp_ctrl_train("),
            extract_function(source, "static int kms_dp_read_rx_uhbr_mask_gsp("),
            extract_function(source, "static void kms_dp_refresh_sink_caps_locked("),
            extract_function(source, "static void kms_dp_refresh_sink_caps_gsp("),
            extract_function(source, "static bool kms_train_dp_link_locked("),
            extract_function(source, "static bool kms_train_dp_link_gsp("),
            extract_function(source, "static void kms_hw_push_dsc_core("),
        ]

        ffi_source = MODESET_FFI_SOURCE.read_text()
        calc_wm_fn = extract_block(
            ffi_source,
            "#[unsafe(no_mangle)]\n#[inline(never)]\npub unsafe extern \"C\" fn nv_rs_modeset_calc_dp_sst_watermark(",
            "Err(_) => -34, // -ERANGE\n    }\n}",
        )
        rust_probe = f"""#![allow(dead_code)]
mod le;
pub mod gpu {{
    pub mod dp_dsc;
}}
mod nv_rs_core {{
    pub use crate::gpu;
}}
use core::slice;

unsafe extern "C" {{
    fn c_test_main() -> i32;
}}

{calc_wm_fn}

fn main() {{
    std::process::exit(unsafe {{ c_test_main() }});
}}
"""
        program = "\n\n".join([MOCK_HEADER, defines, structs, MOCK_PLANNER, *funcs, TEST_MAIN])
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "le.rs").symlink_to(LE_SOURCE)
            (tmp_path / "gpu").mkdir()
            (tmp_path / "gpu/dp_dsc.rs").symlink_to(DP_DSC_SOURCE)
            (tmp_path / "probe.rs").write_text(rust_probe)
            probe_obj = tmp_path / "probe.o"
            probe = tmp_path / "dp_dsc_probe"
            subprocess.run(
                ["cc", "-std=c11", "-Wall", "-Werror", "-fPIC", "-c", "-x", "c",
                 f"-I{ROOT / 'kernel-open/nvidia-modeset'}", "-", "-o", probe_obj],
                input=program,
                text=True,
                check=True,
            )
            subprocess.run(
                [
                    "rustc",
                    "--edition=2024",
                    tmp_path / "probe.rs",
                    "-C",
                    f"link-arg={probe_obj}",
                    "-o",
                    probe,
                ],
                cwd=ROOT,
                check=True,
            )
            self._run_probe(probe, "dp14_dsc_link_training", cwd=tmp)

    def test_drm_atomic_check_31bit_single_head_pclk_limit(self):
        drm_source = DRM_SOURCE.read_text()
        timings_helper = extract_function(drm_source, "static void nv_rs_drm_mode_to_kms_timings(")
        pclk_helper = extract_function(drm_source, "static bool nv_rs_drm_pclk_exceeds_31bit_limit(")
        atomic_check = (extract_function(drm_source, "static int nv_rs_crtc_atomic_check_kms(") + "\n\n" +
                        extract_function(drm_source, "static int nv_rs_crtc_atomic_check("))
        mode_valid_typedef = extract_block(
            drm_source,
            "#ifdef NV_RS_HAVE_DRM_CONN_MODE_VALID_CONST",
            "#endif\n#else\ntypedef struct drm_display_mode nv_rs_drm_mode_valid_t;\n#endif",
        )
        conn_mode_valid = (extract_function(drm_source, "static enum drm_mode_status nv_rs_conn_mode_valid_kms(") +
                           "\n\n" +
                           extract_function(drm_source, "static enum drm_mode_status nv_rs_conn_mode_valid("))
        program = "\n\n".join(
            [
                DRM_CLOCK_TEST_HEADER,
                timings_helper,
                pclk_helper,
                atomic_check,
                mode_valid_typedef,
                conn_mode_valid,
                DRM_CLOCK_TEST_MAIN,
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            probe = Path(tmp) / "drm_clock_probe"
            subprocess.run(
                ["cc", "-std=c11", "-Wall", "-Werror", "-x", "c", "-", "-o", probe],
                input=program,
                text=True,
                check=True,
            )
            self._run_probe(probe, "drm_atomic_check_31bit_pclk_limit", cwd=tmp)

    def test_head_disable_preserves_detach_before_dsc_teardown_and_forces_reattach(self):
        source = MODESET_SOURCE.read_text()
        mark_fn = extract_function(
            source, "static void kms_dp_mark_dsc_cleanup(struct nv_rs_kms_device *dev, u32 sink_bits,\n\t\t\t\t    u32 fec_bits, u32 fec_ready_bits)\n{"
        )
        pending_locked = extract_function(
            source, "static u32 kms_dp_pending_dsc_mask_locked(const struct nv_rs_kms_device *dev)\n{"
        )
        pending_fn = extract_function(
            source, "static u32 kms_dp_pending_dsc_mask(const struct nv_rs_kms_device *dev)\n{"
        )
        needs_quiesce_fn = extract_function(
            source, "static bool kms_head_needs_quiesce(const struct nv_rs_kms_head_state *hs)\n{"
        )
        drain_fn = extract_function(source, "static void kms_dp_update_head_cleanup(") + "\n" + extract_function(
            source, "static bool kms_dp_drain_head_pending_mask("
        )
        quiesce_enable_fn = extract_function(
            source, "static bool kms_hw_quiesce_heads_for_enable(struct nv_rs_kms_device *dev,\n\t\t\t\t\t    u32 head, u32 new_dpy_id)\n{"
        )
        commit_fn = extract_function(source, "static int kms_hw_commit_head(")
        disable_block = extract_block(commit_fn, "\tif (!commit->enable) {", "\t\treturn kms_dp_drain_head_pending_mask(dev, hs, prev_dpy) ? 0 : -EBUSY;\n\t}")
        needs_modeset_stmt = extract_block(
            commit_fn,
            "\tneeds_modeset = !hs->hw_active ||",
            "nvdisp_fourcc_is_10bpc(hs->hw_fb_format));",
        )
        harness = f"""
{DISABLE_ORDER_HEADER}
{kms_fail_macro(source)}
{pending_locked}
{mark_fn}
{pending_fn}
{needs_quiesce_fn}
{detach_head_core(source)}
{drain_fn}
{quiesce_enable_fn}
static int run_disable(struct nv_rs_kms_device *dev, struct nv_rs_kms_head_state *hs,
                       const struct nv_rs_kms_head_commit *commit) {{
    u32 head = commit->head;
{disable_block}
    return 0;
}}
static bool eval_needs_modeset(const struct nv_rs_kms_head_state *hs,
                               const struct nv_rs_kms_head_commit *commit, bool have_surface) {{
    bool needs_modeset;
{needs_modeset_stmt}
    return needs_modeset;
}}
int main(void) {{
    struct nv_rs_kms_device dev;
    u32 dummy_bar0 = 0, dummy_pb = 0;
    struct nv_rs_kms_head_commit dis_commit = {{ .head = 0U, .enable = 0 }};
    struct nv_rs_kms_head_commit re_commit = {{
        .head = 0U, .enable = 1, .dpy_id = 0x2000U, .fb_format = 10U, .mode = {{ .hdisplay = 42U }}
    }};
    memset(&dev, 0, sizeof(dev));
    dev.hw_channels_ready = true;
    dev.caps.core_channel_class = 0xc77dU;
    dev.disp_bar0 = &dummy_bar0;
    dev.core_pb.cpu_va = &dummy_pb;
    dev.heads[0].hw_active = true;
    dev.heads[0].hw_dpy_id = 0x2000U;
    dev.heads[0].hw_fb_format = 10U;
    dev.heads[0].hw_mode.hdisplay = 42U;
    dev.heads[0].hw_dsc_enabled = true;
    dev.heads[0].hw_dsc_plan.dsc_enabled = 1U;
    kms_dp_mark_dsc_cleanup(&dev, 0x2000U, 0x2000U, 0x2000U);

    /* Before disable timeout, identical enable skips full modeset. */
    assert(!eval_needs_modeset(&dev.heads[0], &re_commit, true));
    /* A changed depth is a modeset, but a commit without a surface has no depth. */
    re_commit.fb_format = 0U;
    assert(eval_needs_modeset(&dev.heads[0], &re_commit, true));
    assert(!eval_needs_modeset(&dev.heads[0], &re_commit, false));
    re_commit.fb_format = 10U;

    /* 1. Core idle wait times out on DSC head: return -EBUSY without tearing down DSC/FEC
     * or powering off monitor, preserve link identity for disable retry, and set hw_detach_pending. */
    mock_make_room_ok = true;
    mock_idle_ok = false;
    assert(run_disable(&dev, &dev.heads[0], &dis_commit) == -EBUSY);
    assert(kickoff_calls == 1U && make_room_calls == 1U);
    assert(teardown_calls == 0U);
    assert(dev.heads[0].hw_detach_pending && !dev.heads[0].hw_disable_cleanup_pending);
    assert(dev.heads[0].hw_dsc_enabled && dev.heads[0].hw_dpy_id == 0x2000U);
    assert(eval_needs_modeset(&dev.heads[0], &re_commit, true));

    /* 2. Core detach succeeds, but DSC teardown fails: return -EBUSY, mark confirmed-detach
     * cleanup pending, keep hw_dpy_id & pending sink mask intact. */
    mock_idle_ok = true;
    mock_teardown_ok = false;
    assert(run_disable(&dev, &dev.heads[0], &dis_commit) == -EBUSY);
    assert(kickoff_calls == 2U && make_room_calls == 2U && teardown_calls == 1U);
    assert(!dev.heads[0].hw_active && !dev.heads[0].hw_detach_pending && dev.heads[0].hw_disable_cleanup_pending);
    assert(!dev.heads[0].hw_dsc_enabled && dev.heads[0].hw_dpy_id == 0x2000U);
    assert(dev.dsc_teardown_sink_mask == 0x2000U);
    assert(dev.dsc_teardown_fec_mask == 0U && dev.dsc_teardown_fec_ready_mask == 0U);
    assert(eval_needs_modeset(&dev.heads[0], &re_commit, true));

    /* 3. Cleanup-only retry resumes sink teardown WITHOUT reserving Core
     * ring space or submitting another Core detach (even when Core ring is full!). */
    mock_make_room_ok = false;
    mock_teardown_ok = true;
    assert(run_disable(&dev, &dev.heads[0], &dis_commit) == 0);
    assert(kickoff_calls == 2U && make_room_calls == 2U && teardown_calls == 2U);
    assert(!dev.heads[0].hw_active && !dev.heads[0].hw_detach_pending && !dev.heads[0].hw_disable_cleanup_pending);
    assert(!dev.heads[0].hw_dsc_enabled && dev.heads[0].hw_dpy_id == 0U);
    assert(kms_dp_pending_dsc_mask(&dev) == 0U);

    /* 4. Uncompressed head whose Core detach times out sets hw_detach_pending and returns -EBUSY. */
    mock_make_room_ok = true;
    mock_idle_ok = false;
    dev.heads[0].hw_active = true;
    dev.heads[0].hw_dpy_id = 0x0800U;
    dev.heads[0].hw_dsc_enabled = false;
    dev.heads[0].hw_detach_pending = false;
    dev.heads[0].hw_disable_cleanup_pending = false;
    dev.heads[0].hw_fb_format = 10U;
    dev.heads[0].hw_mode.hdisplay = 42U;
    assert(run_disable(&dev, &dev.heads[0], &dis_commit) == -EBUSY);
    assert(kickoff_calls == 3U && teardown_calls == 2U);
    assert(dev.heads[0].hw_detach_pending && !dev.heads[0].hw_disable_cleanup_pending);

    /* 4b. Uncompressed head (Core never started compressed scanout) with leftover pending DSC
     * cleanup from a failed DSC setup attempt: disable timeout STILL finishes leftover cleanup. */
    dev.heads[0].hw_active = false;
    dev.heads[0].hw_dpy_id = 0x2000U;
    dev.heads[0].hw_dsc_enabled = false;
    dev.heads[0].hw_detach_pending = false;
    dev.heads[0].hw_disable_cleanup_pending = false;
    dev.dsc_teardown_sink_mask = 0x2000U;
    mock_idle_ok = false;
    mock_teardown_ok = true;
    assert(run_disable(&dev, &dev.heads[0], &dis_commit) == -EBUSY);
    assert(kickoff_calls == 4U && teardown_calls == 3U);
    assert(kms_dp_pending_dsc_mask(&dev) == 0U && dev.heads[0].hw_detach_pending);

    /* 5. Enable takeover (different display) & uncompressed switch (same display) require Core
     * detach confirmation first before any link control mutation. */
    dev.heads[0].hw_active = true;
    dev.heads[0].hw_dpy_id = 0x2000U;
    dev.heads[0].hw_dsc_enabled = true;
    dev.heads[0].hw_detach_pending = true;
    dev.dsc_teardown_sink_mask = 0U;
    dev.dsc_teardown_fec_mask = 0U;
    dev.dsc_teardown_fec_ready_mask = 0U;
    mock_idle_ok = false;
    assert(!kms_hw_quiesce_heads_for_enable(&dev, 0U, 0x0800U));
    assert(kickoff_calls == 5U && dev.heads[0].hw_detach_pending && dev.heads[0].hw_dsc_enabled);
    mock_idle_ok = true;
    assert(kms_hw_quiesce_heads_for_enable(&dev, 0U, 0x0800U));
    assert(kickoff_calls == 6U && !dev.heads[0].hw_active && !dev.heads[0].hw_detach_pending);
    assert(!dev.heads[0].hw_dsc_enabled && (kms_dp_pending_dsc_mask(&dev) & 0x2000U) == 0x2000U);

    /* Active compressed scanout switching to uncompressed on the SAME display detaches first too. */
    dev.heads[0].hw_active = true;
    dev.heads[0].hw_dpy_id = 0x2000U;
    dev.heads[0].hw_dsc_enabled = true;
    dev.heads[0].hw_detach_pending = false;
    dev.dsc_teardown_sink_mask = 0U;
    dev.dsc_teardown_fec_mask = 0U;
    dev.dsc_teardown_fec_ready_mask = 0U;
    mock_idle_ok = false;
    assert(!kms_hw_quiesce_heads_for_enable(&dev, 0U, 0x2000U));
    assert(kickoff_calls == 7U && dev.heads[0].hw_detach_pending && dev.heads[0].hw_dsc_enabled);
    mock_idle_ok = true;
    assert(kms_hw_quiesce_heads_for_enable(&dev, 0U, 0x2000U));
    assert(kickoff_calls == 8U && !dev.heads[0].hw_active && !dev.heads[0].hw_detach_pending);
    assert(!dev.heads[0].hw_dsc_enabled && (kms_dp_pending_dsc_mask(&dev) & 0x2000U) == 0x2000U);

    /* Another head still holding hw_detach_pending on commit->dpy_id is also quiesced before enable,
     * while retaining hw_dpy_id + hw_disable_cleanup_pending until the enabling head completes
     * link cleanup or takes Core ownership! */
    dev.heads[1].hw_active = true;
    dev.heads[1].hw_dpy_id = 0x2000U;
    dev.heads[1].hw_dsc_enabled = true;
    dev.heads[1].hw_detach_pending = true;
    assert(kms_hw_quiesce_heads_for_enable(&dev, 0U, 0x2000U));
    assert(kickoff_calls == 9U && !dev.heads[1].hw_active && !dev.heads[1].hw_detach_pending);
    assert(!dev.heads[1].hw_dsc_enabled && dev.heads[1].hw_dpy_id == 0x2000U &&
           dev.heads[1].hw_disable_cleanup_pending);
    /* If head 0 fails before cleanup or taking ownership, head 1's disable STILL retries cleanup-only! */
    {{
        struct nv_rs_kms_head_commit dis1 = {{ .head = 1U, .enable = 0 }};
        u32 ko1 = kickoff_calls, td1 = teardown_calls;
        dev.dsc_teardown_sink_mask = 0x2000U;
        mock_teardown_ok = true;
        assert(run_disable(&dev, &dev.heads[1], &dis1) == 0);
        assert(kickoff_calls == ko1 && teardown_calls == td1 + 1U);
        assert(dev.heads[1].hw_dpy_id == 0U && !dev.heads[1].hw_disable_cleanup_pending);
    }}

    /* Failed first DSC enable (hw_active=false, hw_dpy_id=0) whose rollback failed leaves
     * 0x2000 in hw_pending_cleanup_dpy_mask; even if another display (0x0800) later runs
     * on the same head, head disable still retains and retries 0x2000 without touching Core! */
    memset(&dev.heads[0], 0, sizeof(dev.heads[0]));
    dev.heads[0].hw_pending_cleanup_dpy_mask = 0x2000U;
    dev.dsc_teardown_sink_mask = 0x2000U;
    u32 ko_before = kickoff_calls, td_before = teardown_calls;
    mock_teardown_ok = false;
    assert(run_disable(&dev, &dev.heads[0], &dis_commit) == -EBUSY);
    assert(kickoff_calls == ko_before && teardown_calls == td_before + 1U);
    assert(dev.heads[0].hw_pending_cleanup_dpy_mask == 0x2000U && !dev.heads[0].hw_active);
    mock_teardown_ok = true;
    assert(run_disable(&dev, &dev.heads[0], &dis_commit) == 0);
    assert(kickoff_calls == ko_before && teardown_calls == td_before + 2U);
    assert(dev.heads[0].hw_pending_cleanup_dpy_mask == 0U && kms_dp_pending_dsc_mask(&dev) == 0U);

    /* Confirmed disconnect before DSC head disable skips absent-sink AUX writes while still
     * marking/clearing source-side FEC and letting head disable finish without -EBUSY.
     * Also verifies NVDISP_HEAD_SET_CTRL_CURSOR disable is emitted before kickoff with CRC off. */
    memset(&dev.heads[0], 0, sizeof(dev.heads[0]));
    dev.dsc_teardown_sink_mask = 0U;
    dev.dsc_teardown_fec_mask = 0U;
    dev.dsc_teardown_fec_ready_mask = 0U;
    dev.dsc_disconnected_mask = 0x2000U;
    dev.heads[0].hw_active = true;
    dev.heads[0].hw_dpy_id = 0x2000U;
    dev.heads[0].hw_dsc_enabled = true;
    dev.heads[0].crc_notifier_ready = false;
    saw_cursor_disable_push = false;
    cursor_disable_before_kickoff = false;
    mock_idle_ok = true;
    mock_teardown_ok = false; /* sink=0 and fec_ready=0 so FEC succeeds even when sink would fail! */
    assert(run_disable(&dev, &dev.heads[0], &dis_commit) == 0);
    assert(cursor_disable_before_kickoff);
    assert(dev.dsc_teardown_sink_mask == 0U && dev.dsc_teardown_fec_ready_mask == 0U);
    assert(kms_dp_pending_dsc_mask(&dev) == 0U && !dev.heads[0].hw_active);

    /* Display A (0x2000) in hw_pending_cleanup_dpy_mask survives Display B (0x0800) running
     * on the same head; disabling Display B detaches it even if A's AUX
     * teardown still fails (-EBUSY), and a retry drains A. */
    memset(&dev.heads[0], 0, sizeof(dev.heads[0]));
    dev.dsc_disconnected_mask = 0U;
    dev.heads[0].hw_active = true;
    dev.heads[0].hw_dpy_id = 0x0800U;
    dev.heads[0].hw_pending_cleanup_dpy_mask = 0x2000U;
    dev.dsc_teardown_sink_mask = 0x2000U;
    mock_teardown_ok = false;
    assert(run_disable(&dev, &dev.heads[0], &dis_commit) == -EBUSY);
    assert(dev.heads[0].hw_dpy_id == 0U && dev.heads[0].hw_pending_cleanup_dpy_mask == 0x2000U);
    mock_teardown_ok = true;
    assert(run_disable(&dev, &dev.heads[0], &dis_commit) == 0);
    assert(dev.heads[0].hw_pending_cleanup_dpy_mask == 0U && kms_dp_pending_dsc_mask(&dev) == 0U);
    return 0;
}}
"""
        with tempfile.TemporaryDirectory() as tmp:
            probe = Path(tmp) / "disable_order_probe"
            subprocess.run(
                ["cc", "-std=c11", "-Wall", "-Werror", "-x", "c", "-", "-o", probe],
                input=harness,
                text=True,
                check=True,
            )
            self._run_probe(probe, "head_disable_detach_before_dsc_teardown", cwd=tmp)

    def test_close_device_quiesces_core_before_dsc_teardown(self):
        source = MODESET_SOURCE.read_text()
        mark_fn = extract_function(
            source, "static void kms_dp_mark_dsc_cleanup(struct nv_rs_kms_device *dev, u32 sink_bits,\n\t\t\t\t    u32 fec_bits, u32 fec_ready_bits)\n{"
        )
        pending_fn = extract_function(source, "static u32 kms_dp_pending_dsc_mask_locked(const struct nv_rs_kms_device *dev)\n{") + "\n" + extract_function(
            source, "static u32 kms_dp_pending_dsc_mask(const struct nv_rs_kms_device *dev)\n{"
        )
        needs_quiesce_fn = extract_function(
            source, "static bool kms_head_needs_quiesce(const struct nv_rs_kms_head_state *hs)\n{"
        )
        retain_block = extract_block(
            source,
            "#define NV_RS_KMS_MAX_RETAINED_DSC 32U",
            "nv_rs_retained_dsc_cleanups[NV_RS_KMS_MAX_RETAINED_DSC];",
        )
        retain_masks_fn = extract_function(source, "static void kms_dp_retain_masks_locked(")
        retain_fn = extract_function(source, "static void kms_dp_retain_pending_cleanups(")
        close_fn = close_device(source)
        harness = f"""
#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef uint8_t u8;
typedef uint32_t u32;
typedef uint64_t u64;
typedef int64_t s64;

#define __iomem
#define __user
#define U64_MAX (~0ULL)
#define pr_warn(...) ((void)0)
#define NV_RS_KMS_MAX_HEADS   4U
#define NV_KMS_H_DEVICE       0x00080001U
#define NV_KMS_H_NVDISPLAY    0x00080004U
#define NVDISP_CORE_HEAD_BASE 0x2000U
#define NVDISP_CORE_SOR_SET_CTRL_BASE 0x0300U
#define NVDISP_CORE_WIN_SET_CTRL_BASE 0x1000U
#define NVDISP_HEAD_SET_CTRL_CURSOR   0x009cU
#define NVDISP_HEAD_SET_CRC_CONTROL   0x0184U
#define NVDISP_HEAD_SET_CONTEXT_DMA_CRC 0x0180U
#define NVDISP_HEAD_SET_DISPLAY_ID0   0x0020U
#define NVDISP_CORE_UPDATE            0x0200U

struct list_head {{ struct list_head *next, *prev; }};
#define LIST_HEAD(name) struct list_head name = {{ &(name), &(name) }}
static inline void INIT_LIST_HEAD(struct list_head *l) {{ l->next = l; l->prev = l; }}
static inline bool list_empty(const struct list_head *l) {{ return l->next == l; }}
static inline void list_add_tail(struct list_head *n, struct list_head *h) {{
    struct list_head *p = h->prev;
    n->next = h; n->prev = p; p->next = n; h->prev = n;
}}
static inline void list_del_init(struct list_head *e) {{
    if (e->next && e->prev) {{ e->next->prev = e->prev; e->prev->next = e->next; }}
    INIT_LIST_HEAD(e);
}}
static inline void list_del(struct list_head *e) {{ list_del_init(e); }}
#define container_of(ptr, type, member) ((type *)((char *)(ptr) - offsetof(type, member)))
#define list_for_each_entry(pos, head, member) \\
    for (pos = container_of((head)->next, __typeof__(*pos), member); \\
         &pos->member != (head); \\
         pos = container_of(pos->member.next, __typeof__(*pos), member))
#define list_for_each_entry_safe(pos, n, head, member) \\
    for (pos = container_of((head)->next, __typeof__(*pos), member), \\
         n = container_of(pos->member.next, __typeof__(*pos), member); \\
         &pos->member != (head); \\
         pos = n, n = container_of(n->member.next, __typeof__(*n), member))

struct nv_rs_kms_mem_entry {{ struct list_head link; }};
struct nv_rs_modeset_dma_buf {{ void *cpu_va; void *os_handle; }};
struct nv_rs_kms_retained_session {{
    struct list_head link;
    struct list_head retiring_link;
    bool retiring;
    u64 seq;
    u32 gpu_id;
    u32 h_client;
    u32 unquiesced_sink_mask;
    u32 unquiesced_fec_mask;
    u32 unquiesced_fec_ready_mask;
    struct nv_rs_modeset_dma_buf core_pb;
    struct nv_rs_modeset_dma_buf win_pb[NV_RS_KMS_MAX_HEADS];
    struct nv_rs_modeset_dma_buf crc_notifier_buf[NV_RS_KMS_MAX_HEADS];
    struct list_head retained_mem_list;
}};
struct nv_rs_kms_head_state {{
    int vblank_enabled, hw_vblank_seq;
    u32 vblank_seq;
    int vblank_irq_slot;
    int vblank_work;
    bool hw_active;
    bool hw_detach_pending;
    bool hw_disable_cleanup_pending;
    u32  hw_pending_cleanup_dpy_mask;
    u32  hw_dpy_id, hw_sor;
    bool hw_dsc_enabled;
    bool hw_win_off;
    struct {{ u32 hdisplay; }} hw_mode;
    bool crc_notifier_ready;
    u32  crc_notifier_ctxdma;
    struct nv_rs_modeset_dma_buf crc_notifier_buf;
}};
struct nv_rs_kms_device {{
    struct list_head link;
    struct list_head closing_link;
    u32 refcount;
    u32 gpu_id;
    u32 h_client;
    bool rm_open;
    bool hw_channels_ready, dp_manual_enabled;
    u32 ca_boot_dpy, ca_boot_head;
    struct {{ u32 core_channel_class, window_channel_class, cursor_channel_class, disp_class; }} caps;
{CLOSE_CHANNEL_FIELDS}
    u32 dsc_teardown_sink_mask;
    u32 dsc_teardown_fec_mask;
    u32 dsc_teardown_fec_ready_mask;
    u32 dsc_disconnected_mask;
    u64 dsc_teardown_gen;
    struct nv_rs_kms_retained_session *session_retention;
    int hotplug_irq_slot, hotplug_work;
    struct nv_rs_kms_head_state heads[NV_RS_KMS_MAX_HEADS];
    struct list_head mem_list;
    int fb_slot_ida;
    int scanout_bind_lock, commit_lock, retained_mem_lock, dp_aux_lock[32];
    struct list_head retained_mem_list;
}};
static void kms_audio_disable_head(struct nv_rs_kms_device *dev, struct nv_rs_kms_head_state *hs, bool pre_modeset) {{
    (void)dev; (void)hs; (void)pre_modeset;
}}

enum close_ev {{
    EV_CORE_DETACH = 1,
    EV_IOUNMAP,
    EV_RM_FREE_NVDISP,
    EV_DSC_TEARDOWN,
    EV_PWR_OFF,
    EV_RM_FREE_CLIENT,
}};

static enum close_ev ev_log[32];
static u32 ev_arg[32];
static u32 ev_n;
static bool mock_idle_ok = true;
static u32 mock_free_nvdisp_st = 0U;
static u32 mock_free_root_st = 0U;
static bool mock_teardown_ok = true;
static u32 dma_free_calls = 0U;

static void log_ev_push(enum close_ev e, u32 arg) {{
    assert(ev_n < 32U);
    ev_log[ev_n] = e;
    ev_arg[ev_n] = arg;
    ev_n++;
}}

static int nv_rs_kms_open_lock;
static int nv_rs_kms_lock;
static int nv_rs_kms_closing_lock;
static LIST_HEAD(nv_rs_kms_devices);
static LIST_HEAD(nv_rs_kms_closing_devices);
static LIST_HEAD(nv_rs_retained_session_list);
static LIST_HEAD(nv_rs_kms_retiring_sessions);
static int nv_rs_kms_close_wq;
static u64 nv_rs_retire_seq_gen = 0ULL;
static u64 atomic64_inc_return(u64 *v) {{ return ++(*v); }}
static void mutex_lock(int *m) {{ (void)m; }}
static void mutex_unlock(int *m) {{ (void)m; }}
static void mutex_destroy(int *m) {{ (void)m; }}
#define ARRAY_SIZE(x) (sizeof(x) / sizeof((x)[0]))
static void ida_destroy(int *i) {{ (void)i; }}
#define spin_lock_irqsave(l, f) do {{ (void)(l); (f) = 0; }} while (0)
#define spin_unlock_irqrestore(l, f) do {{ (void)(l); (void)(f); }} while (0)
static void wake_up_all(int *wq) {{ (void)wq; }}
static void atomic_set(int *v, int val) {{ *v = val; }}
static void nv_rs_modeset_unregister_irq_callback(u32 slot) {{ (void)slot; }}
static void cancel_delayed_work_sync(int *w) {{ (void)w; }}
static void cancel_work_sync(int *w) {{ (void)w; }}
#define kms_virtual_timer_fini(hs) ((void)(hs))
static void kms_cancel_vblank_waiters(struct nv_rs_kms_device *d, void *f, u32 h, bool a) {{
    (void)d; (void)f; (void)h; (void)a;
}}
static void kms_free_memory_entry(struct nv_rs_kms_device *d, struct nv_rs_kms_mem_entry *e) {{
    (void)d; (void)e;
}}
static void iounmap(void __iomem *p) {{ (void)p; log_ev_push(EV_IOUNMAP, 0U); }}
static void nv_rs_modeset_dma_free(struct nv_rs_modeset_dma_buf *b) {{
    assert(b && b->os_handle != NULL);
    dma_free_calls++;
    memset(b, 0, sizeof(*b));
}}
static void nv_rs_modeset_close_gpu(u32 g, void *p) {{ (void)g; (void)p; }}
static void kfree(void *p) {{ free(p); }}
static bool nvdisp_pb_make_room(void *c, struct nv_rs_modeset_dma_buf *pb, u32 *put, u32 n) {{
    (void)c; (void)pb; (void)put; (void)n; return true;
}}
static void nvdisp_pb_push1(struct nv_rs_modeset_dma_buf *pb, u32 *put, u32 m, u32 d) {{
    (void)pb; (void)m; (void)d; *put += 8U;
}}
static u32 nvdisp_cursor_ctrl_disabled(struct nv_rs_kms_device *d) {{ (void)d; return 0xcfU; }}
static void nvdisp_pb_kickoff(void *c, u32 put) {{ (void)c; (void)put; }}
static bool nvdisp_pb_wait_idle(void *c, u32 put) {{
    (void)c; (void)put;
    log_ev_push(EV_CORE_DETACH, mock_idle_ok ? 1U : 0U);
    return mock_idle_ok;
}}
static u32 kms_rm_free_status(u32 root, u32 parent, u32 old) {{
    (void)root; (void)parent;
    if (old == NV_KMS_H_NVDISPLAY) {{
        log_ev_push(EV_RM_FREE_NVDISP, old);
        return mock_free_nvdisp_st;
    }}
    log_ev_push(EV_RM_FREE_CLIENT, old);
    return mock_free_root_st;
}}
static bool kms_dp_teardown_dsc_gsp(struct nv_rs_kms_device *dev, u32 dpy_id) {{
    log_ev_push(EV_DSC_TEARDOWN, dpy_id);
    if (!mock_teardown_ok)
        return false;
    dev->dsc_teardown_sink_mask &= ~dpy_id;
    dev->dsc_teardown_fec_mask &= ~dpy_id;
    dev->dsc_teardown_fec_ready_mask &= ~dpy_id;
    return true;
}}

{mark_fn}
{pending_fn}
{needs_quiesce_fn}
{detach_head_core(source)}
{retain_block}
{retain_masks_fn}
{retain_fn}
{close_dependencies(source)}
{close_fn}

static struct nv_rs_kms_device *make_dev(u32 *bar0, u32 *pb) {{
    struct nv_rs_kms_device *d = calloc(1, sizeof(*d));
    assert(d != NULL);
    INIT_LIST_HEAD(&d->link);
    INIT_LIST_HEAD(&d->closing_link);
    INIT_LIST_HEAD(&d->mem_list);
    INIT_LIST_HEAD(&d->retained_mem_list);
    d->session_retention = calloc(1, sizeof(*d->session_retention));
    assert(d->session_retention != NULL);
    d->refcount = 1U;
    d->gpu_id = 0x10U;
    d->h_client = 0xc1d00000U;
    d->hw_channels_ready = true;
    d->caps.core_channel_class = 0xc77dU;
    d->caps.disp_class = 0xc770U;
    d->disp_bar0 = bar0;
    d->core_pb.cpu_va = pb;
    d->hotplug_irq_slot = -1;
    for (u32 i = 0; i < NV_RS_KMS_MAX_HEADS; i++)
        d->heads[i].vblank_irq_slot = -1;
    return d;
}}

int main(void) {{
    static u32 bar0[0x60000 / sizeof(u32)];
    u32 pb = 0;

    /* Case 1: Active DSC head on final close detaches Core -> iounmap -> frees NvDisplay ->
     * tears down DSC/FEC via NV_KMS_H_DISP_COMMON -> frees h_client. */
    ev_n = 0;
    mock_idle_ok = true;
    mock_free_nvdisp_st = 0U;
    mock_free_root_st = 0U;
    mock_teardown_ok = true;
    struct nv_rs_kms_device *d1 = make_dev(bar0, &pb);
    d1->heads[0].hw_active = true;
    d1->heads[0].hw_dsc_enabled = true;
    d1->heads[0].hw_dpy_id = 0x2000U;
    kms_close_device(d1);
    assert(ev_n == 5U);
    assert(ev_log[0] == EV_CORE_DETACH && ev_arg[0] == 1U);
    assert(ev_log[1] == EV_IOUNMAP);
    assert(ev_log[2] == EV_RM_FREE_NVDISP);
    assert(ev_log[3] == EV_DSC_TEARDOWN && ev_arg[3] == 0x2000U);
    assert(ev_log[4] == EV_RM_FREE_CLIENT);

    /* Case 2: Stalled Core (wait_idle fails) STILL frees NvDisplay to quiesce Core/Window
     * channels inside RM before running DSC/FEC teardown! */
    ev_n = 0;
    mock_idle_ok = false;
    mock_free_nvdisp_st = 0U;
    mock_free_root_st = 0U;
    struct nv_rs_kms_device *d2 = make_dev(bar0, &pb);
    d2->heads[0].hw_active = true;
    d2->heads[0].hw_detach_pending = true;
    d2->heads[0].hw_dsc_enabled = true;
    d2->heads[0].hw_dpy_id = 0x2000U;
    kms_close_device(d2);
    assert(ev_n == 5U);
    assert(ev_log[0] == EV_CORE_DETACH && ev_arg[0] == 0U);
    assert(ev_log[1] == EV_IOUNMAP);
    assert(ev_log[2] == EV_RM_FREE_NVDISP);
    assert(ev_log[3] == EV_DSC_TEARDOWN && ev_arg[3] == 0x2000U);
    assert(ev_log[4] == EV_RM_FREE_CLIENT);

    /* Case 3: Stalled Core AND failed NvDisplay free must SKIP DSC/FEC teardown for the
     * unquiesced display (0x2000) while still tearing down any already-detached display (0x0800);
     * when root FREE succeeds, 0x2000 becomes safe and is published to nv_rs_retained_dsc_cleanups. */
    ev_n = 0;
    mock_idle_ok = false;
    mock_free_nvdisp_st = 0x1fU;
    mock_free_root_st = 0U;
    memset(nv_rs_retained_dsc_cleanups, 0, sizeof(nv_rs_retained_dsc_cleanups));
    struct nv_rs_kms_device *d3 = make_dev(bar0, &pb);
    d3->heads[0].hw_active = true;
    d3->heads[0].hw_detach_pending = true;
    d3->heads[0].hw_dsc_enabled = true;
    d3->heads[0].hw_dpy_id = 0x2000U;
    d3->dsc_teardown_sink_mask = 0x0800U;
    kms_close_device(d3);
    assert(ev_n == 5U);
    assert(ev_log[0] == EV_CORE_DETACH && ev_arg[0] == 0U);
    assert(ev_log[1] == EV_IOUNMAP);
    assert(ev_log[2] == EV_RM_FREE_NVDISP);
    assert(ev_log[3] == EV_DSC_TEARDOWN && ev_arg[3] == 0x0800U);
    assert(ev_log[4] == EV_RM_FREE_CLIENT);
    assert(nv_rs_retained_dsc_cleanups[0].active &&
           nv_rs_retained_dsc_cleanups[0].sink_mask == 0x2000U);

    /* Case 4 (Major C3Z44 + Minor C4IMv): Stalled Core + failed NvDisplay free + FAILED root FREE (0x56):
     * - Already-quiesced display 0x0800 (failed teardown) IS published to retained DSC.
     * - Unquiesced display 0x2000 is NOT published yet, and core_pb stays pinned!
     * - Once RM later confirms root FREE (0x57), kms_retire_retained_sessions() frees core_pb
     *   AND promotes 0x2000 DSC to retained cleanups! */
    ev_n = 0;
    dma_free_calls = 0U;
    mock_idle_ok = false;
    mock_free_nvdisp_st = 0x1fU;
    mock_free_root_st = 0x56U;
    mock_teardown_ok = false;
    memset(nv_rs_retained_dsc_cleanups, 0, sizeof(nv_rs_retained_dsc_cleanups));
    struct nv_rs_kms_device *d4 = make_dev(bar0, &pb);
    d4->core_pb.os_handle = (void *)0xdead0001ULL;
    d4->heads[0].hw_active = true;
    d4->heads[0].hw_detach_pending = true;
    d4->heads[0].hw_dsc_enabled = true;
    d4->heads[0].hw_dpy_id = 0x2000U;
    d4->dsc_teardown_sink_mask = 0x0800U;
    kms_close_device(d4);
    assert(dma_free_calls == 0U && released_client == 0U);
    assert(!list_empty(&nv_rs_retained_session_list));
    assert(nv_rs_retained_dsc_cleanups[0].active &&
           nv_rs_retained_dsc_cleanups[0].sink_mask == 0x0800U); /* 0x2000 NOT published yet! */

    /* Retry while root FREE still fails: DMA stays pinned and 0x2000 stays gated. */
    kms_retire_retained_sessions(0x10U, true);
    assert(dma_free_calls == 0U && released_client == 0U && !list_empty(&nv_rs_retained_session_list));
    assert(nv_rs_retained_dsc_cleanups[0].sink_mask == 0x0800U);

    /* Once RM confirms teardown (0x57), core_pb frees and 0x2000 DSC becomes eligible! */
    mock_free_root_st = 0x57U;
    kms_retire_retained_sessions(0x10U, true);
    assert(dma_free_calls == 1U && list_empty(&nv_rs_retained_session_list));
    assert(released_client == 0xc1d00000U);
    assert(nv_rs_retained_dsc_cleanups[0].sink_mask == (0x0800U | 0x2000U));

    return 0;
}}
"""
        with tempfile.TemporaryDirectory() as tmp:
            probe = Path(tmp) / "close_quiesce_probe"
            subprocess.run(
                ["cc", "-std=gnu11", "-Wall", "-Werror", "-x", "c", "-", "-o", probe],
                input=harness,
                text=True,
                check=True,
            )
            self._run_probe(probe, "close_device_quiesces_core_before_dsc_teardown", cwd=tmp)

    def test_disconnect_probe_generation_guards_new_dsc_cleanup(self):
        source = MODESET_SOURCE.read_text()
        nv0073_macros = "\n".join(
            line
            for line in source.splitlines()
            if line.startswith("#define NV0073_CMD_SYSTEM_GET_")
            or line.startswith("#define NV0073_CMD_SPECIFIC_GET_")
            or line.startswith("#define NV_KMS_H_DISP_COMMON ")
        )
        bump_fn = extract_function(
            source, "static u32 kms_dp_sink_bump_obs_locked("
        )
        mark_fn = extract_function(
            source, "static void kms_dp_mark_dsc_cleanup(struct nv_rs_kms_device *dev, u32 sink_bits,\n\t\t\t\t    u32 fec_bits, u32 fec_ready_bits)\n{"
        )
        pending_locked_fn = extract_function(
            source, "static u32 kms_dp_pending_dsc_mask_locked("
        )
        pending_fn = extract_function(
            source, "static u32 kms_dp_pending_dsc_mask(const struct nv_rs_kms_device *dev)\n{"
        )
        query_fn = extract_function(source, "static int kms_query_connectors(")
        harness = f"""
#include <assert.h>
#include <errno.h>
#include <pthread.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <time.h>

typedef uint8_t u8;
typedef uint32_t u32;
typedef uint64_t u64;

#define U32_MAX 0xffffffffU
#define BIT(n) (1U << (n))
#define min(a, b) ((a) < (b) ? (a) : (b))
#define min_t(t, a, b) ((t)(a) < (t)(b) ? (t)(a) : (t)(b))
#define msleep(ms) ((void)(ms))
#define NV_RS_KMS_MAX_HEADS 4U
#define pr_warn(...) ((void)0)

{nv0073_macros}
#define NV_RS_KMS_CONN_DP                   1U
#define NV_RS_KMS_CONN_EDP                  3U

struct nv0073_get_supported_params {{ u32 sub_device_instance, display_mask, display_mask_ddc; }};
struct nv0073_get_connect_state_params {{ u32 sub_device_instance, flags, display_mask, retry_time_ms; }};
struct nv0073_specific_get_type_params {{ u32 sub_device_instance, display_id, display_type; }};
struct nv0073_connector_entry {{ u32 index, type, location; }};
struct nv0073_specific_get_connector_data_params {{
    u32 sub_device_instance, display_id, flags, ddc_partners, count;
    struct nv0073_connector_entry data[4];
    u32 platform;
}};
struct nv_rs_kms_connector_info {{
    u32 dpy_id, physical_index, sor_index, possible_heads, type;
    u8 display_type, connected, internal;
    u32 physical_location, or_type, or_protocol, or_location;
}};
struct nv_rs_kms_device {{
    u32 h_client;
    bool rm_disp_ready, hw_channels_ready;
    bool has_physical_connectors;
    bool connector_probe_ok;
    u32 num_heads;
    struct {{ u32 max_sors; }} caps;
    u32 dsc_teardown_sink_mask;
    u32 dsc_teardown_fec_mask;
    u32 dsc_teardown_fec_ready_mask;
    u32 dsc_disconnected_mask;
    u32 dp_dpy_mask;
    u64 dsc_teardown_gen;
    u32 dp_sink_gen[32];
    pthread_mutex_t conn_probe_lock;
    pthread_mutex_t commit_lock;
    struct {{
        bool hw_active;
        bool hw_detach_pending;
        bool hw_disable_cleanup_pending;
    }} heads[4];
}};

static pthread_mutex_t nv_rs_kms_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t *tracked_probe_lock = NULL;
static pthread_mutex_t bar_mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t bar_cv = PTHREAD_COND_INITIALIZER;
static u32 conn_probe_waiters = 0U;
static void test_mutex_lock(pthread_mutex_t *m) {{
    if (m == tracked_probe_lock) {{
        if (pthread_mutex_trylock(m) == 0)
            return;
        pthread_mutex_lock(&bar_mtx);
        conn_probe_waiters++;
        pthread_cond_broadcast(&bar_cv);
        pthread_mutex_unlock(&bar_mtx);
        pthread_mutex_lock(m);
        pthread_mutex_lock(&bar_mtx);
        conn_probe_waiters--;
        pthread_mutex_unlock(&bar_mtx);
        return;
    }}
    pthread_mutex_lock(m);
}}
#define mutex_lock(m) test_mutex_lock(m)
#define mutex_unlock(m) pthread_mutex_unlock(m)
/* as the default virtual_display=1 */
static u32 kms_virtual_connector_count(const struct nv_rs_kms_device *dev) {{ return dev->has_physical_connectors ? 0U : 1U; }}
static u32 kms_map_nv0073_connector_type(u32 t, u32 dt, u8 *internal) {{
    (void)t; (void)dt; *internal = 0U; return NV_RS_KMS_CONN_DP;
}}
static void kms_query_connector_or_info(struct nv_rs_kms_device *dev,
                                        struct nv_rs_kms_connector_info *c) {{
    (void)dev; c->or_type = 0U; c->or_protocol = 0xffffffffU; c->or_location = 0U;
}}

{bump_fn}
{mark_fn}
{pending_locked_fn}
{pending_fn}

/* Probe refreshes sink caps and, when dp_manual_at_init is set, sends
 * SET_MANUAL_DISPLAYPORT. This fixture keeps the parameter off and stubs both
 * helpers so the disconnect-generation assertions do not depend on AUX. */
static bool dp_manual_at_init;
static bool kms_enable_dp_manual_mode_gsp(struct nv_rs_kms_device *dev)
{{
    (void)dev;
    return true;
}}
static void kms_dp_refresh_sink_caps_gsp(struct nv_rs_kms_device *dev, u32 dpy_id,
					 bool connected, u32 gen)
{{
    (void)dev;
    (void)dpy_id;
    (void)connected;
    (void)gen;
}}

static struct nv_rs_kms_device *active_dev;
static u32 mock_supported_mask = 0x2000U;
static u32 mock_connected_mask = 0x0000U;
static bool mock_interleave_arm_cleanup = false;

/* Pthread barriers for both reversed completion order and reversed sample order (C3Z5C). */
static int bar_mode = 0; /* 1 = pause first GET_CONNECT_STATE, 2 = pause first GET_SUPPORTED */
static bool first_paused = false;
static bool allow_first = false;
static u32 conn_sample_seq = 0U;
static u32 first_sample_val = 0U;
static u32 second_sample_val = 0U;

static u32 kms_rm_control(u32 h_client, u32 h_object, u32 cmd, void *params, u32 size) {{
    (void)h_client; (void)h_object; (void)size;
    /* Independently verify production wire opcodes (0x00730107 GET_SUPPORTED, 0x00730108 GET_CONNECT_STATE). */
    if (cmd == 0x00730107U) {{
        ((struct nv0073_get_supported_params *)params)->display_mask = mock_supported_mask;
        pthread_mutex_lock(&bar_mtx);
        if (bar_mode == 2 && !first_paused) {{
            first_paused = true;
            pthread_cond_broadcast(&bar_cv);
            while (!allow_first)
                pthread_cond_wait(&bar_cv, &bar_mtx);
        }}
        pthread_mutex_unlock(&bar_mtx);
        return 0U;
    }}
    if (cmd == 0x00730108U) {{
        u32 sampled;
        pthread_mutex_lock(&bar_mtx);
        if (bar_mode == 1 && !first_paused) {{
            sampled = first_sample_val;
            conn_sample_seq++;
            first_paused = true;
            pthread_cond_broadcast(&bar_cv);
            while (!allow_first)
                pthread_cond_wait(&bar_cv, &bar_mtx);
        }} else if (bar_mode == 1 || bar_mode == 2) {{
            sampled = (conn_sample_seq == 0U) ? first_sample_val : second_sample_val;
            conn_sample_seq++;
        }} else {{
            sampled = mock_connected_mask;
        }}
        pthread_mutex_unlock(&bar_mtx);
        ((struct nv0073_get_connect_state_params *)params)->display_mask = sampled;
        if (mock_interleave_arm_cleanup && active_dev) {{
            mock_interleave_arm_cleanup = false;
            active_dev->dsc_disconnected_mask &= ~0x2000U;
            kms_dp_mark_dsc_cleanup(active_dev, 0x2000U, 0U, 0x2000U);
        }}
        return 0U;
    }}
    assert(cmd != NV0073_CMD_SYSTEM_GET_SUPPORTED && cmd != NV0073_CMD_SYSTEM_GET_CONNECT_STATE);
    return 0U;
}}

{query_fn}

static void *probe_thread_fn(void *arg) {{
    struct nv_rs_kms_connector_info conns[4];
    u32 count = 0U;
    assert(kms_query_connectors((struct nv_rs_kms_device *)arg, conns, 4U, &count) == 0 && count == 1U);
    return NULL;
}}

int main(void) {{
    struct nv_rs_kms_device dev;
    struct nv_rs_kms_connector_info conns[4];
    u32 count = 0U;

    memset(&dev, 0, sizeof(dev));
    pthread_mutex_init(&dev.conn_probe_lock, NULL);
    pthread_mutex_init(&dev.commit_lock, NULL);
    dev.h_client = 0xc1d00000U;
    dev.rm_disp_ready = true;
    dev.hw_channels_ready = true;
    dev.num_heads = 4U;
    dev.caps.max_sors = 4U;
    active_dev = &dev;

    /* 1. Minor C3Z5J + Arch Trivial: Disconnect retires absent-sink DPCD bits (sink + fec_ready)
     * while PRESERVING source-side dsc_teardown_fec_mask! */
    kms_dp_mark_dsc_cleanup(&dev, 0x2000U, 0x2000U, 0x2000U);
    mock_connected_mask = 0x0000U;
    mock_interleave_arm_cleanup = false;
    assert(kms_query_connectors(&dev, conns, 4U, &count) == 0 && count == 1U);
    assert(dev.dsc_teardown_sink_mask == 0U && dev.dsc_teardown_fec_ready_mask == 0U);
    assert(dev.dsc_teardown_fec_mask == 0x2000U && kms_dp_pending_dsc_mask(&dev) == 0x2000U);
    assert(dev.dsc_disconnected_mask == 0x2000U);

    /* 2. Concurrent DSC cleanup armed AFTER probe_gen snapshot (during GET_CONNECT_STATE) must survive! */
    mock_connected_mask = 0x0000U;
    mock_interleave_arm_cleanup = true;
    assert(kms_query_connectors(&dev, conns, 4U, &count) == 0 && count == 1U);
    assert(dev.dsc_teardown_sink_mask == 0x2000U);
    assert(dev.dsc_teardown_fec_ready_mask == 0x2000U);
    assert(dev.dsc_teardown_fec_mask == 0x2000U);

    /* 3. Next non-interleaved disconnect probe retires sink + fec_ready while keeping GPU FEC bit. */
    mock_interleave_arm_cleanup = false;
    assert(kms_query_connectors(&dev, conns, 4U, &count) == 0 && count == 1U);
    assert(dev.dsc_teardown_sink_mask == 0U && dev.dsc_teardown_fec_ready_mask == 0U);
    assert(dev.dsc_teardown_fec_mask == 0x2000U && dev.dsc_disconnected_mask == 0x2000U);

    /* 3b. Displays but no display channels (#2301): no connector, real or virtual. */
    dev.hw_channels_ready = false;
    dev.has_physical_connectors = dev.connector_probe_ok = false;
    mock_connected_mask = 0x2000U;
    count = 9U;
    assert(kms_query_connectors(&dev, conns, 4U, &count) == 0 && count == 0U);
    assert(dev.has_physical_connectors && dev.connector_probe_ok);
    mock_supported_mask = 0U; /* a GPU without displays keeps its virtual connector */
    assert(kms_query_connectors(&dev, conns, 4U, &count) == 0 && count == 1U && conns[0].connected);
    assert(!dev.has_physical_connectors);
    mock_supported_mask = 0x2000U;
    mock_connected_mask = 0U;
    dev.hw_channels_ready = true;

    /* 4. Minor C3Z5C + C4INL (reversed completion attempt with deterministic contention proof):
     * Thread A holds conn_probe_lock and pauses inside GET_CONNECT_STATE (disconnected=0x0000);
     * Thread B enters concurrently and visibly blocks on conn_probe_lock (conn_probe_waiters >= 1)
     * BEFORE Thread A is released, proving serialization under contention! */
    pthread_t ta, tb;
    tracked_probe_lock = &dev.conn_probe_lock;
    bar_mode = 1; first_paused = false; allow_first = false; conn_sample_seq = 0U;
    conn_probe_waiters = 0U;
    first_sample_val = 0x0000U; second_sample_val = 0x2000U;
    assert(pthread_create(&ta, NULL, probe_thread_fn, &dev) == 0);
    pthread_mutex_lock(&bar_mtx);
    while (!first_paused)
        pthread_cond_wait(&bar_cv, &bar_mtx);
    pthread_mutex_unlock(&bar_mtx);
    assert(pthread_create(&tb, NULL, probe_thread_fn, &dev) == 0);
    {{
        struct timespec dl;
        clock_gettime(CLOCK_REALTIME, &dl);
        dl.tv_sec += 2;
        pthread_mutex_lock(&bar_mtx);
        while (conn_probe_waiters == 0U) {{
            int wr = pthread_cond_timedwait(&bar_cv, &bar_mtx, &dl);
            assert(wr == 0 || conn_probe_waiters > 0U);
        }}
        assert(conn_probe_waiters >= 1U && conn_sample_seq == 1U);
        allow_first = true;
        pthread_cond_broadcast(&bar_cv);
        pthread_mutex_unlock(&bar_mtx);
    }}
    assert(pthread_join(ta, NULL) == 0 && pthread_join(tb, NULL) == 0);
    assert(conn_sample_seq == 2U && dev.dsc_disconnected_mask == 0U);
    tracked_probe_lock = NULL;

    /* 5. Minor C3Z5C (reversed sample order): Thread A enters kms_query_connectors FIRST and pauses
     * BEFORE conn_probe_lock (after GET_SUPPORTED); Thread B runs to completion and samples connected (0x2000);
     * monitor unplugs before A enters RM -> A samples disconnected (0x0000) and MUST publish the newer RM sample! */
    bar_mode = 2; first_paused = false; allow_first = false; conn_sample_seq = 0U;
    first_sample_val = 0x2000U; second_sample_val = 0x0000U;
    assert(pthread_create(&ta, NULL, probe_thread_fn, &dev) == 0);
    pthread_mutex_lock(&bar_mtx);
    while (!first_paused)
        pthread_cond_wait(&bar_cv, &bar_mtx);
    pthread_mutex_unlock(&bar_mtx);
    assert(pthread_create(&tb, NULL, probe_thread_fn, &dev) == 0);
    assert(pthread_join(tb, NULL) == 0);
    assert(conn_sample_seq == 1U && dev.dsc_disconnected_mask == 0U); /* B sampled connected first */
    pthread_mutex_lock(&bar_mtx);
    allow_first = true;
    pthread_cond_broadcast(&bar_cv);
    pthread_mutex_unlock(&bar_mtx);
    assert(pthread_join(ta, NULL) == 0);
    assert(conn_sample_seq == 2U && dev.dsc_disconnected_mask == 0x2000U); /* A's newer RM disconnect wins! */
    return 0;
}}
"""
        with tempfile.TemporaryDirectory() as tmp:
            probe = Path(tmp) / "disconnect_gen_probe"
            subprocess.run(
                ["cc", "-std=gnu11", "-Wall", "-Werror", "-pthread", "-x", "c", "-", "-o", probe],
                input=harness,
                text=True,
                check=True,
            )
            self._run_probe(probe, "disconnect_probe_generation_guards_new_dsc_cleanup", cwd=tmp)

    def test_open_device_waits_for_final_close_dsc_teardown(self):
        source = MODESET_SOURCE.read_text()
        retain_block = extract_block(
            source,
            "#define NV_RS_KMS_MAX_RETAINED_DSC 32U",
            "nv_rs_retained_dsc_cleanups[NV_RS_KMS_MAX_RETAINED_DSC];",
        )
        retain_masks_fn = extract_function(source, "static void kms_dp_retain_masks_locked(")
        retain_fn = extract_function(source, "static void kms_dp_retain_pending_cleanups(")
        has_retiring_locked_fn = extract_function(source, "static bool kms_has_retiring_session_locked(")
        has_retiring_fn = extract_function(source, "static bool kms_has_retiring_session(")
        has_unquiesced_fn = extract_function(source, "static bool kms_has_unquiesced_retained_session_locked(")
        adopt_fn = extract_function(source, "static void kms_dp_adopt_retained_cleanups_locked(")
        has_closing_fn = extract_function(source, "static bool kms_has_closing_device(")
        open_fn = extract_function(source, "static int kms_open_device(")
        close_fn = close_device(source)
        perm_has_dpy_fn = extract_function(source, "static bool nv_rs_modeset_perm_has_dpy_locked(")
        set_dpy_attr_fn = extract_function(source, "static long nv_rs_modeset_set_dpy_attribute(")
        # the removal table and the in-creation mark kms_open_device consults (nv_rs_ms_cb_remove sets them), up to
        # kms_gpu_removing_locked: kms_dev_removing_locked after it has no caller here (-Wunused-function)
        removal_state = extract_block(
            source,
            "static u32 nv_rs_kms_removing_gpus[NV_RS_KMS_MAX_GPUS];",
            "static bool kms_dev_removing_locked(",
        ).removesuffix("static bool kms_dev_removing_locked(")
        harness = f"""
#include <assert.h>
#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

typedef uint8_t u8;
typedef uint32_t u32;
typedef uint64_t u64;
typedef int64_t s64;

#define __iomem
#define __user
#define U64_MAX (~0ULL)
#define pr_warn(...) ((void)0)
#define GFP_KERNEL 0
#define NV_RS_KMS_MAX_HEADS 4U
#define NV_KMS_H_DEVICE 0x00080001U
#define NV_KMS_H_NVDISPLAY 0x00080004U
#define NV_UDISP_NVDISP_CORE_BASE 0x680000ULL

struct list_head {{ struct list_head *next, *prev; }};
#define LIST_HEAD(name) struct list_head name = {{ &(name), &(name) }}
static inline bool list_empty(const struct list_head *l) {{ return l->next == l; }}
static inline void INIT_LIST_HEAD(struct list_head *l) {{ l->next = l; l->prev = l; }}
static inline void list_add_tail(struct list_head *n, struct list_head *h) {{
    struct list_head *p = h->prev;
    n->next = h; n->prev = p; p->next = n; h->prev = n;
}}
static inline void list_del_init(struct list_head *e) {{
    if (e->next && e->prev) {{ e->next->prev = e->prev; e->prev->next = e->next; }}
    INIT_LIST_HEAD(e);
}}
static inline void list_del(struct list_head *e) {{ list_del_init(e); }}
#define container_of_var(ptr, var, member) ((typeof(var))((char *)(ptr) - ((char *)&(var)->member - (char *)(var))))
#define list_for_each_entry(pos, head, member) \\
    for (pos = (typeof(pos))((char *)((head)->next) - ((char *)&((typeof(pos))0)->member - (char *)0)); \\
         &pos->member != (head); \\
         pos = (typeof(pos))((char *)(pos->member.next) - ((char *)&((typeof(pos))0)->member - (char *)0)))
#define list_for_each_entry_safe(pos, n, head, member) \\
    for (pos = (typeof(pos))((char *)((head)->next) - ((char *)&((typeof(pos))0)->member - (char *)0)), \\
         n = (typeof(pos))((char *)(pos->member.next) - ((char *)&((typeof(pos))0)->member - (char *)0)); \\
         &pos->member != (head); \\
         pos = n, n = (typeof(pos))((char *)(pos->member.next) - ((char *)&((typeof(pos))0)->member - (char *)0)))

#define ARRAY_SIZE(x) (sizeof(x) / sizeof((x)[0]))
typedef pthread_mutex_t mutex_t;
typedef pthread_mutex_t spinlock_t;
typedef struct {{ pthread_mutex_t m; pthread_cond_t c; }} wq_t;
#define mutex_lock(m) pthread_mutex_lock(m)
#define mutex_unlock(m) pthread_mutex_unlock(m)
#define mutex_init(m) pthread_mutex_init(m, NULL)
#define mutex_destroy(m) pthread_mutex_destroy(m)
#define ida_init(i) ((void)(i))
#define ida_destroy(i) ((void)(i))
#define spin_lock_init(l) pthread_mutex_init(l, NULL)
#define spin_lock_irqsave(l, f) do {{ (void)(f); pthread_mutex_lock(l); }} while (0)
#define spin_unlock_irqrestore(l, f) do {{ (void)(f); pthread_mutex_unlock(l); }} while (0)
static bool open_wait_entered = false;
static bool mock_teardown_return = true;
#define wait_event(wq, cond) do {{ \\
    pthread_mutex_lock(&(wq).m); \\
    while (!(cond)) {{ \\
        open_wait_entered = true; \\
        pthread_cond_broadcast(&(wq).c); \\
        pthread_cond_wait(&(wq).c, &(wq).m); \\
    }} \\
    pthread_mutex_unlock(&(wq).m); \\
}} while (0)
#define wake_up_all(wq) do {{ \\
    pthread_mutex_lock(&(wq)->m); \\
    pthread_cond_broadcast(&(wq)->c); \\
    pthread_mutex_unlock(&(wq)->m); \\
}} while (0)

struct nv_rs_kms_mem_entry {{ struct list_head link; }};
struct nv_rs_modeset_dma_buf {{ void *cpu_va; void *os_handle; }};
struct nv_rs_kms_retained_session {{
    struct list_head link;
    struct list_head retiring_link;
    bool retiring;
    u64 seq;
    u32 gpu_id;
    u32 h_client;
    u32 unquiesced_sink_mask;
    u32 unquiesced_fec_mask;
    u32 unquiesced_fec_ready_mask;
    struct nv_rs_modeset_dma_buf core_pb;
    struct nv_rs_modeset_dma_buf win_pb[NV_RS_KMS_MAX_HEADS];
    struct nv_rs_modeset_dma_buf crc_notifier_buf[NV_RS_KMS_MAX_HEADS];
    struct list_head retained_mem_list;
}};
struct nv_rs_kms_gpu_caps {{
    u32 gpu_id, max_heads, max_sors, max_windows, generic_page_kind, page_kind_generation, sector_layout;
    u32 core_channel_class, window_channel_class, cursor_channel_class, disp_class;
    u8 display_present;
    u64 bar0_phys, bar0_size;
}};
struct nv_rs_kms_head_state {{
    struct nv_rs_kms_device *dev;
    u32 head;
    int vblank_enabled, vblank_waiters_count, hw_vblank_seq, vblank_irq_slot;
    bool vblank_irq_armed;
    u32 vblank_seq;
    u64 virt_vblank_seq, sem_hw_seq;
    spinlock_t vblank_work_lock;
    mutex_t vblank_deliver_lock;
    int vblank_work;
    struct list_head vblank_waiters;
    bool hw_active, hw_detach_pending, hw_disable_cleanup_pending, hw_dsc_enabled, crc_notifier_ready;
    u32 hw_dpy_id, hw_pending_cleanup_dpy_mask, crc_notifier_ctxdma;
    struct nv_rs_modeset_dma_buf crc_notifier_buf;
}};
struct nv_rs_kms_device {{
    struct list_head link;
    struct list_head closing_link;
    u32 refcount, gpu_id, h_client, num_heads;
    bool rm_open, hw_channels_ready, is_placeholder, removing;
    struct nv_rs_kms_gpu_caps caps;
{CLOSE_CHANNEL_FIELDS}
    u32 dsc_teardown_sink_mask, dsc_teardown_fec_mask, dsc_teardown_fec_ready_mask;
    u32 dsc_disconnected_mask;
    u32 dp_dpy_mask;
    u64 dsc_teardown_gen;
    mutex_t conn_probe_lock;
    struct nv_rs_kms_retained_session *session_retention;
    int hotplug_irq_slot, hotplug_work;
    struct nv_rs_kms_head_state heads[NV_RS_KMS_MAX_HEADS];
    struct list_head mem_list;
    int fb_slot_ida;
    mutex_t scanout_bind_lock, commit_lock, dp_aux_lock[32];
    spinlock_t retained_mem_lock;
    struct list_head retained_mem_list;
    struct list_head vblank_sem_list;
}};

static mutex_t nv_rs_kms_open_lock = PTHREAD_MUTEX_INITIALIZER;
static mutex_t nv_rs_kms_lock = PTHREAD_MUTEX_INITIALIZER;
static spinlock_t nv_rs_kms_closing_lock = PTHREAD_MUTEX_INITIALIZER;
static LIST_HEAD(nv_rs_kms_devices);
static LIST_HEAD(nv_rs_kms_closing_devices);
static LIST_HEAD(nv_rs_retained_session_list);
static LIST_HEAD(nv_rs_kms_retiring_sessions);
static wq_t nv_rs_kms_close_wq = {{ PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER }};
static atomic_uint_fast64_t nv_rs_retire_seq_gen = 0;
static int virtual_heads = 2;
#define NV_RS_KMS_MAX_GPUS 32U
#define lockdep_assert_held(l) ((void)(l))
{removal_state}

static void *kzalloc(size_t sz, int gfp) {{ (void)gfp; return calloc(1, sz); }}
static void kfree(void *p) {{ free(p); }}
static void atomic_set(int *v, int x) {{ *v = x; }}
static void atomic64_set(int *v, int x) {{ *v = x; }}
static u64 atomic64_inc_return(atomic_uint_fast64_t *v) {{ return (u64)atomic_fetch_add(v, 1) + 1ULL; }}
#define INIT_DELAYED_WORK(w, fn) ((void)(w), (void)(fn))
#define kms_virtual_timer_init(hs) ((void)(hs))
#define kms_vblank_work_fn NULL
#define INIT_WORK(w, fn) ((void)(w), (void)(fn))
#define kms_hotplug_work_fn NULL
#define kms_hotplug_irq_trampoline NULL
#define kms_vblank_irq_trampoline NULL
static bool rm_open_fails;
static u32 maps, unmaps;
static char bar0_window;
static void *ioremap(u64 a, unsigned long s) {{ (void)a; (void)s; ++maps; return &bar0_window; }}
static void iounmap(void *p) {{ assert(p == &bar0_window); ++unmaps; }}
static int nv_rs_modeset_query_gpu_caps(u32 g, struct nv_rs_kms_gpu_caps *c) {{
    (void)g;
    memset(c, 0, sizeof(*c));
    c->max_heads = 2;
    if (rm_open_fails) {{
        c->display_present = 1;
        c->bar0_phys = c->bar0_size = 0x1000000U;
    }}
    return 0;
}}
static int nv_rs_modeset_open_gpu(u32 g, void *p) {{ (void)g; (void)p; return rm_open_fails ? -EAGAIN : 0; }}
static bool probe_channels;
static u32 fail_head, irq_calls, gpu_closes, client_frees, dma_frees;
static u32 detached_windows, freed_windows, core_frees;
static void nv_rs_modeset_close_gpu(u32 g, void *p) {{
    (void)g; (void)p;
    if (probe_channels)
        ++gpu_closes;
}}
static bool mock_init_rm_ok = true;
static void kms_init_rm_display_session(struct nv_rs_kms_device *d) {{
    if (mock_init_rm_ok)
        d->h_client = 0xc1d00001U;
    if (!probe_channels)
        return;
    d->caps.core_channel_class = 0xc67dU;
    d->caps.window_channel_class = 0xc67eU;
    d->num_heads = NV_RS_KMS_MAX_HEADS;
    d->core_ch_ready = d->rm_disp_ready = d->hw_channels_ready = true;
    d->core_pb.os_handle = &d->core_pb;
    for (u32 h = 0; h < d->num_heads; ++h) {{
        d->win_pb[h].os_handle = &d->win_pb[h];
        if (h == fail_head)
            break; /* RM allocation failed with this push buffer already registered. */
        d->win_ready[h] = true;
    }}
}}
static int nv_rs_modeset_register_irq_callback(int t, u32 g, u32 h, int z, unsigned long f, unsigned long a, bool *armed) {{ (void)t;(void)g;(void)z;(void)f;(void)a;
    if (probe_channels)
        ++irq_calls;
    if (armed)
        *armed = h == 1U;
    return -1;
}}
static void nv_rs_modeset_unregister_irq_callback(u32 s) {{ (void)s; }}
static void cancel_delayed_work_sync(int *w) {{ (void)w; }}
static void cancel_work_sync(int *w) {{ (void)w; }}
#define kms_virtual_timer_fini(hs) ((void)(hs))
static void kms_cancel_vblank_waiters(struct nv_rs_kms_device *d, void *f, u32 h, bool a) {{ (void)d;(void)f;(void)h;(void)a; }}
static void kms_free_memory_entry(struct nv_rs_kms_device *d, struct nv_rs_kms_mem_entry *e) {{ (void)d;(void)e; }}
static void nv_rs_modeset_dma_free(struct nv_rs_modeset_dma_buf *b) {{
    if (probe_channels) {{
        assert(b->os_handle && client_frees);
        ++dma_frees;
    }}
    b->os_handle = NULL;
}}
static int mock_pwr_set_rc = 0;
static u32 pwr_set_calls = 0U;
static u32 pwr_set_last_dpy = 0U;
static bool pwr_set_last_on = false;
static int kms_set_monitor_power_gsp(struct nv_rs_kms_device *d, u32 dpy, bool on) {{
    (void)d;
    pwr_set_calls++;
    pwr_set_last_dpy = dpy;
    pwr_set_last_on = on;
    return mock_pwr_set_rc;
}}
static mutex_t nv_rs_modeset_owner_lock = PTHREAD_MUTEX_INITIALIZER;
struct nv_rs_kms_ioctl_params {{ u64 address; u32 size; }};
struct nv_rs_nvkms_attr_valid_values {{ u32 flags; s64 min_or_mask; s64 max_val; }};
struct nv_rs_kms_device_slot {{ u32 gpu_id, rm_device_id, num_disps, num_heads; struct nv_rs_kms_device *kms_dev; }};
struct nv_rs_modeset_file {{ mutex_t lock; bool is_owner; u32 perm_head_mask; u32 perm_dpy_mask; struct nv_rs_kms_device_slot slot; }};
static unsigned long copy_from_user(void *dst, const void *src, unsigned long n) {{ memcpy(dst, src, n); return 0UL; }}
static unsigned long copy_to_user(void *dst, const void *src, unsigned long n) {{ memcpy(dst, src, n); return 0UL; }}
static int nv_rs_nvkms_validate_set_dpy_attribute(u64 a, u32 s, u32 d, u32 h, u32 dpy) {{ (void)a;(void)s;(void)d;(void)h;(void)dpy; return 0; }}
static bool nv_rs_modeset_find_conn_type(struct nv_rs_modeset_file *f, u32 d, u32 h, u32 dpy, u32 *rm, u32 *ct) {{ (void)f;(void)d;(void)h;(void)dpy; if (rm) *rm = 0U; if (ct) *ct = 1U; return true; }}
static int nv_rs_nvkms_dpy_attr_valid(u32 attr, struct nv_rs_nvkms_attr_valid_values *vv) {{ (void)attr; vv->flags = 2U; vv->min_or_mask = 0; vv->max_val = 3; return 0; }}
static struct nv_rs_kms_device_slot *nv_rs_modeset_find_device_locked(struct nv_rs_modeset_file *f, u32 h) {{ (void)h; return &f->slot; }}
static bool nv_rs_modeset_is_owner_locked(struct nv_rs_modeset_file *f, struct nv_rs_kms_device_slot *s) {{ (void)s; return f->is_owner; }}
static u8 nv_rs_nvkms_perm_has_head(u64 file_id, u32 r, u32 disp_idx, u32 head, u32 dpy_mask, u8 req_layers) {{
    const struct nv_rs_modeset_file *mf = (const struct nv_rs_modeset_file *)(uintptr_t)file_id;
    (void)r;
    assert(head < NV_RS_KMS_MAX_HEADS);
    if (disp_idx != 0U || req_layers != 0U) return 0U;
    if ((mf->perm_head_mask & (1U << head)) == 0U) return 0U;
    return (dpy_mask != 0U && (mf->perm_dpy_mask & dpy_mask) != 0U) ? 1U : 0U;
}}
static int nv_rs_nvkms_dpy_attr_set(u32 r, u32 dpy, u32 attr, s64 val) {{ (void)r;(void)dpy;(void)attr;(void)val; return 0; }}
static u32 kms_dp_pending_dsc_mask_locked(const struct nv_rs_kms_device *d) {{ return d->dsc_teardown_sink_mask; }}
static u32 kms_dp_pending_dsc_mask(const struct nv_rs_kms_device *d) {{ return kms_dp_pending_dsc_mask_locked(d); }}
static void kms_dp_mark_dsc_cleanup(struct nv_rs_kms_device *d, u32 s, u32 f, u32 r) {{ d->dsc_teardown_sink_mask |= s | f | r; }}
static bool kms_head_needs_quiesce(const struct nv_rs_kms_head_state *h) {{ return h->hw_dsc_enabled || h->hw_detach_pending; }}
static void kms_audio_disable_head(struct nv_rs_kms_device *dev, struct nv_rs_kms_head_state *hs, bool pre_modeset) {{
    (void)dev; (void)hs; (void)pre_modeset;
}}
static bool kms_hw_detach_head_core(struct nv_rs_kms_device *d, u32 h) {{ (void)d; (void)h; return true; }}
static u32 mock_free_client_st = 0U;
static u32 mock_pause_free_client = 0U;
static bool entered_retire_free = false;
static bool allow_retire_free_finish = false;
static pthread_mutex_t sync_m = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t sync_c = PTHREAD_COND_INITIALIZER;

static u32 kms_rm_free_status(u32 r, u32 p, u32 o) {{
    (void)r; (void)p;
    if (probe_channels) {{
        if (o == r) {{
            assert(!p && core_frees);
            ++client_frees;
            return mock_free_client_st;
        }}
        assert(p == NV_KMS_H_NVDISPLAY && !client_frees);
        if (o == NV_KMS_H_CORE_CH)
            ++core_frees;
        else {{
            u32 h = o - NV_KMS_H_WIN_CH_BASE;
            assert(h < NV_RS_KMS_MAX_HEADS && (detached_windows & (1U << h)));
            assert(!(freed_windows & (1U << h)));
            freed_windows |= 1U << h;
        }}
        return 0;
    }}
    if (mock_pause_free_client != 0U && o == mock_pause_free_client) {{
        pthread_mutex_lock(&sync_m);
        entered_retire_free = true;
        pthread_cond_broadcast(&sync_c);
        while (!allow_retire_free_finish)
            pthread_cond_wait(&sync_c, &sync_m);
        pthread_mutex_unlock(&sync_m);
    }}
    return mock_free_client_st;
}}

static bool entered_teardown = false;
static bool allow_teardown_finish = false;
static bool teardown_finished = false;
static bool new_open_finished = false;

static bool kms_dp_teardown_dsc_gsp(struct nv_rs_kms_device *dev, u32 dpy_id) {{
    pthread_mutex_lock(&sync_m);
    entered_teardown = true;
    pthread_cond_broadcast(&sync_c);
    while (!allow_teardown_finish)
        pthread_cond_wait(&sync_c, &sync_m);
    teardown_finished = true;
    pthread_mutex_unlock(&sync_m);
    if (!mock_teardown_return)
        return false;
    dev->dsc_teardown_sink_mask &= ~dpy_id;
    dev->dsc_teardown_fec_mask &= ~dpy_id;
    dev->dsc_teardown_fec_ready_mask &= ~dpy_id;
    return true;
}}

{retain_block}
{retain_masks_fn}
{retain_fn}
{close_dependencies(source)}
{has_retiring_locked_fn}
{has_retiring_fn}
{has_unquiesced_fn}
{adopt_fn}
{has_closing_fn}
#define nv_rs_modeset_dma_gpu_stop_confirmed(gpu) false
#define nv_rs_modeset_dma_reclaim(gpu) ((void)(gpu))
{extract_function(source, "static bool kms_release_stopped_retained_sessions(")}
{extract_function(source, "static void kms_map_disp_bar0(")}
{extract_function(source, "static void kms_unmap_disp_bar0(")}
#undef nv_rs_modeset_gsp_detach_pushbuf
static u32 nv_rs_modeset_gsp_detach_pushbuf(u32 gpu, u32 client, u32 cls, u32 head) {{
    assert(probe_channels && gpu == 0x10U && client == 0xc1d00001U);
    if (cls == 0xc67eU)
        detached_windows |= 1U << head;
    else
        assert(cls == 0xc67dU);
    return 0;
}}
{close_fn}
{open_fn}
{perm_has_dpy_fn}
{set_dpy_attr_fn}

static void *closer_thread(void *arg) {{
    kms_close_device((struct nv_rs_kms_device *)arg);
    return NULL;
}}

struct opener_arg {{
    u32 gpu;
    struct nv_rs_kms_device *out;
    int rc;
    atomic_bool done;
}};

static void *opener_fn(void *p) {{
    struct opener_arg *a = (struct opener_arg *)p;
    a->rc = kms_open_device(a->gpu, &a->out);
    pthread_mutex_lock(&sync_m);
    assert(teardown_finished); /* New open MUST NOT complete before old DSC teardown! */
    new_open_finished = true;
    pthread_mutex_unlock(&sync_m);
    atomic_store(&a->done, true);
    return NULL;
}}

static void test_partial_window_open(void) {{
    probe_channels = true;
    for (u32 missing = 0; missing < NV_RS_KMS_MAX_HEADS; ++missing) {{
        struct nv_rs_kms_device *dev = NULL;
        fail_head = missing;
        irq_calls = gpu_closes = client_frees = dma_frees = 0;
        detached_windows = freed_windows = core_frees = 0;
        assert(kms_open_device(0x10U, &dev) == -EIO && !dev);
        assert(list_empty(&nv_rs_kms_devices) && list_empty(&nv_rs_kms_closing_devices));
        assert(!irq_calls && gpu_closes == 1 && client_frees == 1 && core_frees == 1);
        assert(detached_windows == (1U << missing) - 1 && freed_windows == detached_windows);
        assert(dma_frees == missing + 2); /* Core and all attempted Windows. */

        fail_head = NV_RS_KMS_MAX_HEADS;
        detached_windows = freed_windows = core_frees = client_frees = 0;
        assert(kms_open_device(0x10U, &dev) == 0 && dev && dev->win_ready[missing]);
        assert(irq_calls == 1 + dev->num_heads);
        /* A head whose vblank IRQ cannot be armed is recorded and does not fail the open. */
        assert(!dev->heads[0].vblank_irq_armed && dev->heads[1].vblank_irq_armed);
        kms_close_device(dev);
        assert(gpu_closes == 2 && core_frees == 1 && client_frees == 1);
        assert(freed_windows == (1U << NV_RS_KMS_MAX_HEADS) - 1);
    }}
    /* The window buffer stays DMA-owned until the RM client free succeeds. */
    struct nv_rs_kms_device *dev = NULL;
    fail_head = 1;
    irq_calls = gpu_closes = client_frees = dma_frees = 0;
    detached_windows = freed_windows = core_frees = 0;
    mock_free_client_st = 0x56U;
    assert(kms_open_device(0x10U, &dev) == -EIO && !dev);
    assert(!dma_frees && client_frees && !list_empty(&nv_rs_retained_session_list));
    assert(!irq_calls && gpu_closes == 1);
    mock_free_client_st = 0U;
    fail_head = NV_RS_KMS_MAX_HEADS;
    assert(kms_open_device(0x10U, &dev) == 0 && dev);
    assert(list_empty(&nv_rs_retained_session_list) && released_client == 0xc1d00001U);
    assert(dma_frees == 3 && dev->win_ready[1]);
    detached_windows = freed_windows = core_frees = client_frees = 0;
    kms_close_device(dev);
    released_client = 0;
    probe_channels = false;
}}

/* nvidia_rs_drm publishes its node whether or not the RM open works. Without it the device holds no power reference,
 * so no register may stay mapped: the close would read a GPU that can be powered down. */
static void test_failed_rm_open(void) {{
    struct nv_rs_kms_device *dev = NULL;

    rm_open_fails = true;
    assert(kms_open_device(0x10U, &dev) == 0 && dev);
    assert(!dev->rm_open && dev->h_client == 0U && !dev->disp_bar0 && !dev->disp_fe);
    assert(maps == 2 && unmaps == 2);
    kms_close_device(dev);
    assert(maps == 2 && unmaps == 2);
    rm_open_fails = false;
}}

int main(void) {{
    test_partial_window_open();
    test_failed_rm_open();
    struct nv_rs_kms_device *old_dev = NULL, *new_dev = NULL;
    pthread_t th;

    struct nv_rs_kms_device *other_dev = NULL, *other_ref = NULL;
    assert(kms_open_device(0x20U, &other_dev) == 0 && other_dev != NULL);
    assert(kms_open_device(0x10U, &old_dev) == 0 && old_dev != NULL);
    old_dev->h_client = 0xc1d00001U;
    old_dev->dsc_teardown_sink_mask = 0x2000U;

    assert(pthread_create(&th, NULL, closer_thread, old_dev) == 0);
    pthread_mutex_lock(&sync_m);
    while (!entered_teardown)
        pthread_cond_wait(&sync_c, &sync_m);
    pthread_mutex_unlock(&sync_m);

    /* Wait for the same-GPU opener to block inside wait_event during teardown. */
    pthread_t open_th;
    struct opener_arg oa = {{ .gpu = 0x10U, .out = NULL, .rc = -1, .done = false }};
    pthread_mutex_lock(&nv_rs_kms_close_wq.m);
    open_wait_entered = false;
    pthread_mutex_unlock(&nv_rs_kms_close_wq.m);
    mock_teardown_return = false; /* Simulate failed sink teardown preserved across close! */
    assert(pthread_create(&open_th, NULL, opener_fn, &oa) == 0);

    struct timespec dl;
    clock_gettime(CLOCK_REALTIME, &dl);
    dl.tv_sec += 5;
    pthread_mutex_lock(&nv_rs_kms_close_wq.m);
    while (!open_wait_entered) {{
        int wr = pthread_cond_timedwait(&nv_rs_kms_close_wq.c, &nv_rs_kms_close_wq.m, &dl);
        assert(wr == 0 || open_wait_entered);
    }}
    pthread_mutex_unlock(&nv_rs_kms_close_wq.m);
    assert(!atomic_load(&oa.done));

    /* Final close serializes fresh opens with nv_rs_kms_open_lock. Taking
     * another reference to a live, unrelated GPU must still make progress. */
    assert(pthread_mutex_trylock(&nv_rs_kms_open_lock) == EBUSY);
    assert(kms_open_device(0x20U, &other_ref) == 0);
    assert(other_ref == other_dev && other_dev->refcount == 2U);
    assert(!atomic_load(&oa.done));

    pthread_mutex_lock(&sync_m);
    assert(!new_open_finished);
    allow_teardown_finish = true;
    pthread_cond_broadcast(&sync_c);
    pthread_mutex_unlock(&sync_m);

    assert(pthread_join(th, NULL) == 0);
    assert(pthread_join(open_th, NULL) == 0);
    assert(oa.rc == 0 && oa.out != NULL && new_open_finished && atomic_load(&oa.done));
    new_dev = oa.out;
    /* Major C1i8b: failed DSC sink teardown across final close MUST remain pending on reopen! */
    assert(new_dev->dsc_teardown_sink_mask == 0x2000U);
    /* Major C21bc: if a subsequent reopen fails RM root alloc (h_client == 0) and closes,
     * the retained sink-disable cleanup MUST NOT be lost before the next healthy open! */
    mock_teardown_return = false;
    kms_close_device(new_dev);
    mock_init_rm_ok = false;
    struct nv_rs_kms_device *no_rm_dev = NULL;
    assert(kms_open_device(0x10U, &no_rm_dev) == 0 && no_rm_dev != NULL && no_rm_dev->h_client == 0U);
    assert(no_rm_dev->dsc_teardown_sink_mask == 0U);
    kms_close_device(no_rm_dev);
    mock_init_rm_ok = true;
    struct nv_rs_kms_device *healthy_dev = NULL;
    assert(kms_open_device(0x10U, &healthy_dev) == 0 && healthy_dev != NULL && healthy_dev->h_client != 0U);
    assert(healthy_dev->dsc_teardown_sink_mask == 0x2000U);
    healthy_dev->dsc_teardown_sink_mask = 0U;
    mock_teardown_return = true;
    kms_close_device(healthy_dev);
    kms_close_device(other_ref);
    kms_close_device(other_dev);

    /* Major C4IMm + Minor C4IMm + Minor C4IMv:
     * 1) Unretired unquiesced session for GPU 0x10 causes kms_open_device(0x10) to return -EBUSY
     *    instead of publishing a new device before RM confirms root teardown.
     * 2) While GPU 0x10's retirement is blocked inside kms_rm_free_status, opening unrelated GPU 0x20
     *    AND fast-path opening already-live GPU 0x30 complete IMMEDIATELY without blocking!
     * 3) Once root FREE succeeds, GPU 0x10 opens cleanly and adopts BOTH DSC!
     * 4) Late mask delivery while a live device exists delivers directly into the live device! */
    {{
        struct nv_rs_kms_device *live30 = NULL, *live30_b = NULL, *dev20 = NULL, *dev10 = NULL;
        assert(kms_open_device(0x30U, &live30) == 0 && live30 != NULL);

        struct nv_rs_kms_retained_session *rs = calloc(1, sizeof(*rs));
        assert(rs != NULL);
        INIT_LIST_HEAD(&rs->link);
        INIT_LIST_HEAD(&rs->retained_mem_list);
        rs->gpu_id = 0x10U;
        rs->h_client = 0xc1d09999U;
        rs->unquiesced_sink_mask = 0x2000U;
        mutex_lock(&nv_rs_kms_lock);
        list_add_tail(&rs->link, &nv_rs_retained_session_list);
        mutex_unlock(&nv_rs_kms_lock);

        /* Root FREE still failing -> kms_open_device(0x10) returns -EBUSY! */
        mock_free_client_st = 0x56U;
        mock_pause_free_client = 0U;
        assert(kms_open_device(0x10U, &dev10) == -EBUSY && dev10 == NULL);

        /* Now pause GPU 0x10 inside kms_rm_free_status during kms_open_device(0x10):
         * unrelated GPU 0x20 AND already-live GPU 0x30 fast-path MUST NOT block! */
        mock_free_client_st = 0U;
        mock_pause_free_client = 0xc1d09999U;
        entered_retire_free = false;
        allow_retire_free_finish = false;
        teardown_finished = true;
        struct opener_arg oa10 = {{ .gpu = 0x10U, .out = NULL, .rc = -1, .done = false }};
        pthread_t th10;
        assert(pthread_create(&th10, NULL, opener_fn, &oa10) == 0);
        pthread_mutex_lock(&sync_m);
        while (!entered_retire_free)
            pthread_cond_wait(&sync_c, &sync_m);
        pthread_mutex_unlock(&sync_m);
        assert(!atomic_load(&oa10.done));

        /* Unrelated GPU 0x20 first-open + live GPU 0x30 fast-path open succeed immediately! */
        assert(kms_open_device(0x20U, &dev20) == 0 && dev20 != NULL);
        assert(kms_open_device(0x30U, &live30_b) == 0 && live30_b == live30 && live30->refcount == 2U);
        assert(!atomic_load(&oa10.done));

        /* Release GPU 0x10 retirement -> opens cleanly and adopts the DSC masks! */
        pthread_mutex_lock(&sync_m);
        allow_retire_free_finish = true;
        pthread_cond_broadcast(&sync_c);
        pthread_mutex_unlock(&sync_m);
        assert(pthread_join(th10, NULL) == 0);
        assert(oa10.rc == 0 && oa10.out != NULL);
        assert(released_client == 0xc1d09999U);
        dev10 = oa10.out;
        assert(dev10->dsc_teardown_sink_mask == 0x2000U);
        assert(dev10->heads[0].hw_pending_cleanup_dpy_mask == 0x2000U);

        /* Direct delivery into an already-live device (e.g. retirement completing while live)! */
        mutex_lock(&nv_rs_kms_lock);
        kms_dp_retain_masks_locked(0x30U, 0x0800U, 0x0800U, 0x0800U);
        mutex_unlock(&nv_rs_kms_lock);
        assert(live30->dsc_teardown_sink_mask == 0x0800U);
        assert(live30->heads[0].hw_pending_cleanup_dpy_mask == 0x0800U);

        /* Minor C5Pi8 + C5tMj: Exercise authorized DPMS ON through nv_rs_modeset_set_dpy_attribute()!
         * a failed RM ON is reported, and neither result touches pending DSC cleanup. */
        {{
            struct nv_rs_modeset_file mf;
            struct {{ u32 dev_h, disp_h, dpy_id, attr; s64 val; u32 out_pad[2]; }} dpms_req;
            struct nv_rs_kms_ioctl_params ip;

            memset(&mf, 0, sizeof(mf));
            pthread_mutex_init(&mf.lock, NULL);
            mf.is_owner = true;
            mf.slot.rm_device_id = 0U;
            mf.slot.num_disps = 1U;
            mf.slot.num_heads = 2U;
            mf.slot.kms_dev = live30;
            memset(&dpms_req, 0, sizeof(dpms_req));
            dpms_req.dev_h = 1U;
            dpms_req.disp_h = 1U;
            dpms_req.dpy_id = 0x0800U;
            dpms_req.attr = 29U; /* NV_KMS_DPY_ATTRIBUTE_DPMS */
            dpms_req.val = 0;    /* DPMS ON */
            ip.address = (u64)(uintptr_t)&dpms_req;
            ip.size = 32U;

            pwr_set_calls = 0U;
            pwr_set_last_dpy = 0U;
            pwr_set_last_on = false;
            mock_pwr_set_rc = -EIO;
            assert(nv_rs_modeset_set_dpy_attribute(&mf, &ip) == -EIO);
            assert(pwr_set_calls == 1U && pwr_set_last_dpy == 0x0800U && pwr_set_last_on);
            assert(live30->dsc_teardown_sink_mask == 0x0800U);
            assert(live30->heads[0].hw_pending_cleanup_dpy_mask == 0x0800U);

            mock_pwr_set_rc = 0;
            assert(nv_rs_modeset_set_dpy_attribute(&mf, &ip) == 0);
            assert(pwr_set_calls == 2U && pwr_set_last_dpy == 0x0800U && pwr_set_last_on);
            assert(live30->dsc_teardown_sink_mask == 0x0800U);
            assert(live30->heads[0].hw_pending_cleanup_dpy_mask == 0x0800U); /* DSC still pending! */

            live30->dsc_teardown_sink_mask = 0U;
            live30->dsc_teardown_fec_mask = 0U;
            live30->dsc_teardown_fec_ready_mask = 0U;
            live30->heads[0].hw_pending_cleanup_dpy_mask = 0x0800U;
            assert(nv_rs_modeset_set_dpy_attribute(&mf, &ip) == 0);
            assert(pwr_set_calls == 3U && pwr_set_last_dpy == 0x0800U && pwr_set_last_on);

            /* Explicit DPMS on a DP sink is unsupported. */
            live30->dp_dpy_mask = 0x0800U;
            live30->heads[0].hw_pending_cleanup_dpy_mask = 0x0800U;
            pwr_set_calls = 0U;
            assert(nv_rs_modeset_set_dpy_attribute(&mf, &ip) == -EOPNOTSUPP);
            assert(pwr_set_calls == 0U);
            assert(live30->heads[0].hw_pending_cleanup_dpy_mask == 0x0800U);
            live30->dp_dpy_mask = 0U;

            /* Delegated DPMS checks display scope and bounds heads to min(num_heads, MAX_HEADS):
             * on a 2-head device, a MODESET grant for nonexistent head 3 cannot authorize DPMS,
             * revoked display 0x0800 returns -EPERM, and an existing head with display 0x0400 succeeds. */
            mf.is_owner = false;
            mf.slot.num_heads = 2U;
            mf.perm_head_mask = 1U << 3;
            mf.perm_dpy_mask = 0x0400U;
            dpms_req.dpy_id = 0x0400U;
            pwr_set_calls = 0U;
            assert(nv_rs_modeset_set_dpy_attribute(&mf, &ip) == -EPERM);
            assert(pwr_set_calls == 0U);

            mf.perm_head_mask = 1U << 1;
            dpms_req.dpy_id = 0x0800U;
            assert(nv_rs_modeset_set_dpy_attribute(&mf, &ip) == -EPERM);
            assert(pwr_set_calls == 0U);
            dpms_req.dpy_id = 0x0400U;
            assert(nv_rs_modeset_set_dpy_attribute(&mf, &ip) == 0);
            assert(pwr_set_calls == 1U && pwr_set_last_dpy == 0x0400U && pwr_set_last_on);

            /* num_heads above NV_RS_KMS_MAX_HEADS clamps cleanly (stub asserts head < MAX_HEADS). */
            mf.slot.num_heads = NV_RS_KMS_MAX_HEADS + 2U;
            mf.perm_head_mask = 0U;
            pwr_set_calls = 0U;
            assert(nv_rs_modeset_set_dpy_attribute(&mf, &ip) == -EPERM);
            assert(pwr_set_calls == 0U);
        }}

        mock_pause_free_client = 0U;
        dev10->dsc_teardown_sink_mask = 0U;
        kms_close_device(dev10);
        kms_close_device(dev20);
        kms_close_device(live30_b);
        kms_close_device(live30);
    }}
    return 0;
}}
"""
        with tempfile.TemporaryDirectory() as tmp:
            probe = Path(tmp) / "open_close_sync_probe"
            subprocess.run(
                ["cc", "-std=gnu11", "-Wall", "-Werror", "-pthread", "-x", "c", "-", "-o", probe],
                input=harness,
                text=True,
                check=True,
            )
            self._run_probe(probe, "open_device_waits_for_final_close_dsc_teardown", cwd=tmp)

    def test_head_cleanup_update_keeps_bits_set_by_a_closing_device(self):
        source = MODESET_SOURCE.read_text()
        update_fn = extract_function(source, "static void kms_dp_update_head_cleanup(")
        for name in (
            "static bool kms_dp_drain_head_pending_mask(",
            "static void kms_dp_record_rollback_cleanup(",
            "static int kms_hw_commit_head(",
        ):
            self.assertNotRegex(extract_function(source, name), r"hw_pending_cleanup_dpy_mask\s*(\||&)?=[^=]")
        harness = f"""
#include <assert.h>
#include <stdint.h>
typedef uint32_t u32;
struct nv_rs_kms_head_state {{ u32 hw_pending_cleanup_dpy_mask; }};
static struct nv_rs_kms_head_state head;
static int nv_rs_kms_lock, held;
/* The closing device adds 0x2000 while the commit waits for the lock. */
static void mutex_lock(int *m) {{ (void)m; assert(!held++); head.hw_pending_cleanup_dpy_mask |= 0x2000U; }}
static void mutex_unlock(int *m) {{ (void)m; assert(held-- == 1); }}
{update_fn}
int main(void)
{{
    head.hw_pending_cleanup_dpy_mask = 0x0800U;
    kms_dp_update_head_cleanup(&head, 0U, 0x0800U);
    assert(head.hw_pending_cleanup_dpy_mask == 0x2000U && !held);
    kms_dp_update_head_cleanup(&head, 0x0400U, 0U);
    assert(head.hw_pending_cleanup_dpy_mask == 0x2400U && !held);
    return 0;
}}
"""
        with tempfile.TemporaryDirectory() as tmp:
            probe = Path(tmp) / "probe"
            subprocess.run(
                ["cc", "-std=c11", "-Wall", "-Werror", "-x", "c", "-", "-o", probe],
                input=harness,
                text=True,
                check=True,
            )
            self._run_probe(probe, "head_cleanup_update_keeps_closing_bits", cwd=tmp)

    def test_rebind_preserves_old_head_cleanup_until_handoff(self):
        source = MODESET_SOURCE.read_text()
        mark_fn = extract_function(
            source, "static void kms_dp_mark_dsc_cleanup(struct nv_rs_kms_device *dev, u32 sink_bits,\n\t\t\t\t    u32 fec_bits, u32 fec_ready_bits)\n{"
        )
        pending_fn = extract_function(source, "static u32 kms_dp_pending_dsc_mask_locked(const struct nv_rs_kms_device *dev)\n{") + "\n" + extract_function(
            source, "static u32 kms_dp_pending_dsc_mask(const struct nv_rs_kms_device *dev)\n{"
        )
        needs_quiesce_fn = extract_function(
            source, "static bool kms_head_needs_quiesce(const struct nv_rs_kms_head_state *hs)\n{"
        )
        drain_fn = extract_function(source, "static void kms_dp_update_head_cleanup(") + "\n" + extract_function(
            source, "static bool kms_dp_drain_head_pending_mask("
        )
        rollback_fn = extract_function(source, "static void kms_dp_record_rollback_cleanup(")
        quiesce_enable_fn = extract_function(
            source, "static bool kms_hw_quiesce_heads_for_enable(struct nv_rs_kms_device *dev,\n\t\t\t\t\t    u32 head, u32 new_dpy_id)\n{"
        )
        commit_fn = extract_function(source, "static int kms_hw_commit_head(")
        unresolved_fn = extract_function(source, "static bool kms_scanout_vram_unresolved(")
        harness = f"""
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef uint8_t u8;
typedef uint32_t u32;
typedef uint64_t u64;
typedef int32_t s32;

#define __KERNEL__
#define __iomem
#define NV_RS_KMS_MAX_HEADS 4U
#define NV_RS_KMS_CONN_DP   1U
#define NV_RS_KMS_CONN_HDMI 2U
#define NV_RS_KMS_CONN_EDP  3U
#define NVDISP_SOR_PROTO_HDMI_FRL 5U
#define NVDISP_SOR_PROTO_DP_A 8U
#define NVDISP_SOR_PROTO_DP_B 9U
#define NV_UDISP_CHANNEL_STRIDE 0x1000U
#define NVDISP_CORE_HEAD_BASE 0x2000U
#define NVDISP_CORE_SOR_SET_CTRL_BASE 0x0300U
#define NVDISP_CORE_WIN_SET_CTRL_BASE 0x1000U
#define NVDISP_CORE_WIN_FMT_BOUNDS_OFF 0x04U
#define NVDISP_CORE_WIN_MAX_SCALE_OFF 0x0cU
#define NVDISP_CORE_WIN_USAGE_BOUNDS_OFF 0x10U
#define NVDISP_CORE_UPDATE 0x0200U
#define NVDISP_SCALE_FACTOR_1X_XY 0x00100010U
#define NVDISP_HEAD_SET_CONTROL_OR 0x0000U
#define NVDISP_HEAD_SET_CONTROL 0x0004U
#define NVDISP_HEAD_SET_OUTPUT_SCALER 0x0008U
#define NVDISP_HEAD_SET_PCLK_CFG 0x000cU
#define NVDISP_HEAD_SET_DISPLAY_ID0 0x0020U
#define NVDISP_HEAD_SET_PCLK_FREQ 0x0024U
#define NVDISP_HEAD_SET_PCLK_FREQ_HI 0x0028U
#define NVDISP_HEAD_SET_PCLK_MAX 0x002cU
#define NVDISP_HEAD_SET_PCLK_MAX_HI 0x0030U
#define NVDISP_HEAD_SET_MAX_OUT_SCALE 0x0034U
#define NVDISP_HEAD_SET_USAGE_BOUNDS 0x0038U
#define NVDISP_HEAD_SET_RASTER_SIZE 0x003cU
#define NVDISP_HEAD_SET_RASTER_SYNC 0x0040U
#define NVDISP_HEAD_SET_RASTER_BLK_END 0x0044U
#define NVDISP_HEAD_SET_RASTER_BLK_ST 0x0048U
#define NVDISP_HEAD_SET_MIN_FRAME_IDLE 0x004cU
#define NVDISP_HEAD_SET_HBLANK_DELAY 0x0050U
#define NVDISP_HEAD_SET_VP_POINT_IN 0x0054U
#define NVDISP_HEAD_SET_VP_SIZE_IN 0x0058U
#define NVDISP_HEAD_SET_VP_OUT_ADJUST 0x005cU
#define NVDISP_HEAD_SET_VP_SIZE_OUT 0x0060U
#define NVDISP_HEAD_SET_CONTEXT_DMA_CRC 0x0180U
#define NVDISP_HEAD_SET_CRC_CONTROL 0x0184U
#define NVDISP_HEAD_SET_CTRL_CURSOR 0x009cU
#define NVDISP_WIN_SET_SIZE 0x0100U
#define NVDISP_WIN_SET_STORAGE 0x0104U
#define NVDISP_WIN_SET_PARAMS 0x0108U
#define NVDISP_WIN_SET_PLANAR_STRG0 0x010cU
#define NVDISP_WIN_SET_SURF_HI_ISO0 0x0110U
#define NVDISP_WIN_SET_SURF_LO_ISO0 0x0114U
#define NVDISP_WIN_SET_CTX_DMA_ISO0 0x0118U
#define NVDISP_WIN_SET_OFFSET_ISO0 0x011cU
#define NVDISP_WIN_ARMED 0x0800U
#define NVDISP_WIN_SET_POINT_IN0 0x0290U
#define NVDISP_WIN_SET_CROPPED_SIZE_IN 0x0120U
#define NVDISP_WIN_SET_SIZE_OUT 0x0124U
#define NVDISP_WIN_SET_CONTROL 0x0128U
#define NVDISP_WIN_PRESENT_CTRL_NON_TEARING 0x00000001U
#define NVDISP_WIN_PRESENT_CTRL_IMMEDIATE   (1U << 4)
#define NVDISP_WIN_UPDATE 0x0200U
#ifndef ETIMEDOUT
#define ETIMEDOUT 110
#endif
#define pr_warn(...) ((void)0)
static u32 warnings;
#define pr_warn_ratelimited(...) ((void)warnings++)
static int nv_rs_kms_lock;
#define mutex_lock(m) ((void)(m))
#define mutex_unlock(m) ((void)(m))
static inline u64 div_u64(u64 n, u32 d) {{ return n / d; }}
/* One register, the armed surface of a window: it reads as non-zero until poll_sleeps reaches armed_until. */
static const void *armed_reg;
static u32 armed_until, poll_sleeps;
static inline u32 readl(const void *p) {{ return p == armed_reg && poll_sleeps < armed_until ? 0x1234U : 0U; }}
#define usleep_range(a, b) (poll_sleeps++)
#define writel(v, p) ((void)(v), (void)(p))

struct nv_rs_kms_mode_timings {{
    u32 pixel_clock_khz, hdisplay, hsync_start, hsync_end, htotal;
    u32 vdisplay, vsync_start, vsync_end, vtotal, flags;
}};
struct nv_rs_kms_memory {{ u64 handle_id; u8 block_linear, is_vidmem; u64 vram_offset; u32 rm_ctxdma_handle; }};
struct nv_rs_dp_dsc_plan {{ u32 dsc_enabled; }};
struct nv_rs_modeset_dma_buf {{ void *cpu_va; }};
#define NV_RS_KMS_ELD_MAX_BYTES 96U
#define min_t(type, a, b) ((type)(a) < (type)(b) ? (type)(a) : (type)(b))
struct nv_rs_kms_head_state {{
    u8 active; u32 dpy_id, flip_seq; bool hw_win_off, hw_win_off_unconfirmed;
    bool hw_active, hw_detach_pending, hw_disable_cleanup_pending, hw_dsc_enabled, crc_notifier_ready, hw_audio_active;
    u32 hw_dpy_id, hw_pending_cleanup_dpy_mask, hw_sor, hw_sor_proto, hw_cursor_w, hw_fb_format, crc_notifier_ctxdma;
    u32 hw_audio_dpy_id, hw_audio_cleanup_mask, hw_audio_cleanup_dpy_id;
    u8 hw_audio_eld[NV_RS_KMS_ELD_MAX_BYTES], hw_audio_eld_len, hw_audio_max_freq;
    u64 hw_cursor_handle_id;
    struct nv_rs_kms_mode_timings mode, hw_mode;
    struct nv_rs_dp_dsc_plan hw_dsc_plan, pending_dsc_plan;
}};
struct nv_rs_kms_device {{
    bool rm_disp_ready, connector_probe_ok, has_physical_connectors, hw_channels_ready;
    bool dp_manual_enabled;
    int commit_lock; u32 h_client;
    u32 ca_boot_dpy, ca_boot_head, ca_boot_sor, num_heads;
    struct {{ u32 core_channel_class, window_channel_class, cursor_channel_class, max_sors; bool is_gsp_rm; }} caps;
    void __iomem *disp_bar0;
    struct nv_rs_modeset_dma_buf core_pb, win_pb[NV_RS_KMS_MAX_HEADS];
    u32 core_put, win_put[NV_RS_KMS_MAX_HEADS];
    bool win_ready[NV_RS_KMS_MAX_HEADS], cursor_ready[NV_RS_KMS_MAX_HEADS];
    u32 dsc_teardown_sink_mask, dsc_teardown_fec_mask, dsc_teardown_fec_ready_mask, dsc_disconnected_mask;
    u64 dsc_teardown_gen;
    struct nv_rs_kms_head_state heads[NV_RS_KMS_MAX_HEADS];
}};
struct nv_rs_kms_head_commit {{
    u32 src_x, src_y, src_w, src_h;
    u32 head, enable, dpy_id, connector_type, sor_index, fb_width, fb_height, fb_pitch, fb_format, fb_offset;
    u64 fb_modifier, primary_dma_addr;
    u8 tearing;
    struct nv_rs_kms_mode_timings mode;
    struct nv_rs_kms_memory *primary_mem, *cursor_mem;
    s32 cursor_x, cursor_y;
    u32 cursor_w, cursor_h;
    u8 audio_eld[NV_RS_KMS_ELD_MAX_BYTES], audio_eld_len, audio_max_freq;
}};

struct nv_rs_kms_mem_entry {{ u32 pad; struct nv_rs_kms_memory mem; u8 scanout_vram_valid; }};
#define container_of(ptr, type, member) ((type *)((char *)(ptr) - offsetof(type, member)))
{unresolved_fn}
static bool mock_make_room_ok = true;
static bool mock_win_room_ok = true;
static bool mock_core_room_ok = true;
static bool mock_idle_ok = true;
static bool mock_link_train_ok = true;
static bool mock_link_train_dsc = false;
static bool mock_teardown_ok = true;
static int mock_validate_mode_rc = 0;
static u32 core_idle_waits, hdmi_packet_calls, audio_enable_calls, audio_enable_idle_waits;
static u32 detach_kickoff_calls = 0, link_train_calls = 0, pwr_on_calls = 0, pwr_off_calls = 0, teardown_calls = 0;
static struct nv_rs_modeset_dma_buf *win_pb_watch;
static struct {{ u32 m, d, put; }} win_log[32]; /* put: the PUT that covers the method */
static u32 win_log_n = 0;
static u32 win_room; /* what is left of the last reservation in the window ring */
static struct nv_rs_modeset_dma_buf *core_pb_watch;
static struct {{ u32 n, d; }} core_log[0x8000 / 4]; /* by method: how often it was sent, and the last value */
static const void *kick_log[8];
static u32 kick_log_n;
static const void *win_ctrl_watch;
static u32 win_kick_put; /* the last PUT sent to the window */
static void clear_logs(void) {{
    win_log_n = kick_log_n = win_kick_put = poll_sleeps = warnings = 0U;
    memset(core_log, 0, sizeof(core_log));
}}
/* The window was sent exactly a window-off, up to its UPDATE. */
static bool win_log_is_off(bool addr) {{
    return win_log_n == 3U &&
           win_log[0].m == (addr ? NVDISP_WIN_SET_SURF_HI_ISO0 : NVDISP_WIN_SET_CTX_DMA_ISO0) && win_log[0].d == 0U &&
           win_log[1].m == (addr ? NVDISP_WIN_SET_SURF_LO_ISO0 : NVDISP_WIN_SET_OFFSET_ISO0) && win_log[1].d == 0U &&
           win_log[2].m == NVDISP_WIN_UPDATE && win_log[2].d == 1U && win_kick_put == win_log[2].put;
}}

struct nv_rs_kms_dp_sink {{ u32 unused; }};
static void kms_dp_sink_load(struct nv_rs_kms_device *dev, u32 dpy_id,
                             struct nv_rs_kms_dp_sink *out) {{
    (void)dev; (void)dpy_id;
    if (out)
        memset(out, 0, sizeof(*out));
}}
static int kms_validate_mode_locked(struct nv_rs_kms_device *dev, u32 dpy_id,
                                    u32 connector_type, u32 sor_index,
                                        const struct nv_rs_kms_mode_timings *mode,
                                        const struct nv_rs_kms_dp_sink *sink,
                                        bool is_10bpc) {{
        u64 pclk_hz;
        (void)dpy_id; (void)connector_type; (void)sor_index; (void)sink; (void)is_10bpc;
    if (!dev || !mode || mode->pixel_clock_khz == 0U ||
        mode->hdisplay == 0U || mode->vdisplay == 0U)
        return -EINVAL;
    pclk_hz = (u64)mode->pixel_clock_khz * 1000ULL;
    if (dev->caps.core_channel_class != 0U &&
        dev->caps.core_channel_class < 0xc97dU && pclk_hz > 0x7fffffffULL)
        return -EINVAL;
    return mock_validate_mode_rc;
}}

    static bool nvdisp_fourcc_is_10bpc(u32 f) {{ return f == 10U; }}
    static u32 nvdisp_fourcc_to_hw_fmt(u32 c, u32 f) {{ (void)c; (void)f; return 0xcfU; }}
static u32 nvdisp_cursor_ctrl_disabled(struct nv_rs_kms_device *d) {{ (void)d; return 0xcfU; }}
static bool nvdisp_pb_make_room(void *c, struct nv_rs_modeset_dma_buf *pb, u32 *put, u32 n) {{
    (void)c; (void)put;
    if (pb == win_pb_watch)
        win_room = n;
    return mock_make_room_ok && (pb == win_pb_watch ? mock_win_room_ok : mock_core_room_ok);
}}
static void nvdisp_pb_push1(struct nv_rs_modeset_dma_buf *pb, u32 *put, u32 m, u32 d) {{
    if (pb == win_pb_watch) {{
        assert(win_room >= 8U);
        win_room -= 8U;
        if (win_log_n < 32U) {{
            win_log[win_log_n].m = m;
            win_log[win_log_n].put = *put + 8U;
            win_log[win_log_n++].d = d;
        }}
    }} else if (pb == core_pb_watch) {{
        core_log[m / 4U].n++;
        core_log[m / 4U].d = d;
    }}
    *put += 8U;
}}
static void nvdisp_pb_kickoff(void *c, u32 put) {{
    detach_kickoff_calls++;
    if (c == win_ctrl_watch)
        win_kick_put = put;
    if (kick_log_n < 8U)
        kick_log[kick_log_n++] = c;
}}
static u32 *newer_put; /* another commit sends to this window during the wait */
static bool nvdisp_pb_wait_idle(void *c, u32 put) {{ (void)c; (void)put; if (newer_put) (*newer_put)++; return mock_idle_ok; }}
static u32 kms_assign_sor_gsp(struct nv_rs_kms_device *d, u32 dpy, u32 fb) {{ (void)d; (void)dpy; return fb; }}
static u32 kms_query_or_protocol_gsp(struct nv_rs_kms_device *d, u32 dpy, u32 ct, u64 hz) {{
    (void)d; (void)dpy; (void)ct; (void)hz; return NVDISP_SOR_PROTO_DP_A;
}}
static void kms_enable_hdmi_gsp(struct nv_rs_kms_device *d, u32 dpy, bool on) {{ (void)d; (void)dpy; (void)on; }}
static bool kms_train_hdmi_frl_gsp(struct nv_rs_kms_device *d, u32 dpy, u64 hz) {{ (void)d; (void)dpy; (void)hz; return true; }}
static void kms_hw_push_dsc_core(struct nv_rs_kms_device *d, u32 hbase, const struct nv_rs_dp_dsc_plan *p) {{ (void)d; (void)hbase; (void)p; }}
static void kms_hw_push_cursor_core(struct nv_rs_kms_device *d, u32 hbase, const struct nv_rs_kms_head_commit *c) {{ (void)d; (void)hbase; (void)c; }}
static void kms_hw_cursor_imm_move(struct nv_rs_kms_device *d, u32 h, s32 x, s32 y) {{ (void)d; (void)h; (void)x; (void)y; }}
static void kms_audio_disable_head(struct nv_rs_kms_device *d, struct nv_rs_kms_head_state *hs, bool pre_modeset) {{ (void)d; (void)hs; (void)pre_modeset; }}
static bool kms_wait_core_idle_gsp(struct nv_rs_kms_device *d) {{ (void)d; core_idle_waits++; return true; }}
static void kms_send_hdmi_packets_gsp(struct nv_rs_kms_device *d, u32 dpy, u32 head) {{
    (void)d; (void)dpy; (void)head;
    assert(core_idle_waits == ++hdmi_packet_calls);
}}
static void kms_audio_enable_head(struct nv_rs_kms_device *d, u32 head, struct nv_rs_kms_head_state *hs, const struct nv_rs_kms_head_commit *c) {{
    (void)d; (void)head; (void)hs; (void)c;
    audio_enable_calls++;
    audio_enable_idle_waits = core_idle_waits;
}}
static int __attribute__((unused)) kms_set_monitor_power_gsp(struct nv_rs_kms_device *d, u32 dpy, bool on) {{
    (void)d; (void)dpy;
    if (on)
        pwr_on_calls++;
    else
        pwr_off_calls++;
    return 0;
}}
static bool kms_dp_teardown_dsc_gsp(struct nv_rs_kms_device *dev, u32 dpy_id) {{
    teardown_calls++;
    if (!mock_teardown_ok &&
        ((dev->dsc_teardown_sink_mask | dev->dsc_teardown_fec_mask) & dpy_id) != 0U)
        return false;
    dev->dsc_teardown_sink_mask &= ~dpy_id;
    dev->dsc_teardown_fec_mask &= ~dpy_id;
    dev->dsc_teardown_fec_ready_mask &= ~dpy_id;
    return true;
}}
static bool kms_train_dp_link_gsp(struct nv_rs_kms_device *dev, u32 dpy_id, u32 sor, u32 head,
                                  u32 proto, const struct nv_rs_kms_mode_timings *m, u64 pclk_hz,
                                  bool is_10bpc, bool prev_dsc, struct nv_rs_dp_dsc_plan *out_plan) {{
    (void)sor; (void)head; (void)proto; (void)m; (void)pclk_hz; (void)is_10bpc; (void)prev_dsc;
    link_train_calls++;
    memset(out_plan, 0, sizeof(*out_plan));
    if (!mock_link_train_ok)
        return false;
    if (mock_link_train_dsc) {{
        out_plan->dsc_enabled = 1U;
        dev->dsc_teardown_sink_mask |= dpy_id;
    }} else {{
        dev->dsc_teardown_sink_mask &= ~dpy_id;
    }}
    return true;
}}

#define BIT(n) (1U << (n))
#define msleep(ms) ((void)(ms))
static bool ca_multi, ca_rgb8;
{extract_function(source, "static bool ca_use_rgb8(")}
{extract_function(source, "static int kms_validate_output_bpc_locked(")}
{kms_fail_macro(source)}
{extract_function(source, "static bool kms_dp_is_disconnected(")}
{extract_function(source, "static void kms_dp_clear_disconnected(")}
{mark_fn}
{pending_fn}
{needs_quiesce_fn}
{detach_head_core(source, detach_window(source))}
{drain_fn}
{rollback_fn}
{quiesce_enable_fn}
{extract_function(source, "static inline bool nvdisp_core_is_c9_plus(")}
{extract_function(source, "static bool ca_dp_route_matches(")}
{extract_function(source, "static u32 ca_possible_heads(")}
{extract_function(source, "static int ca_check_route(")}
{extract_function(source, "static int ca_secondary_tile(")}
{extract_block(source, "struct ca_boot_state {", "};")}
{extract_function(source, "static void ca_restore_boot(")}
{extract_function(source, "static int nvdisp_win_resolve_src_rect(")}
{commit_fn}
static void kms_dp_adopt_retained_cleanups_locked(struct nv_rs_kms_device *d) {{ (void)d; }}
static void kms_virtual_set_period(struct nv_rs_kms_head_state *hs) {{ (void)hs; }}
static void kms_vblank_sem_start(struct nv_rs_kms_head_state *hs) {{ (void)hs; }}
{extract_function(source, "static int kms_commit_head(")}

int main(void) {{
    struct nv_rs_kms_device dev;
    u8 bar0[0x70000];
    u32 pb = 0;
    struct nv_rs_kms_head_commit c;

    memset(&dev, 0, sizeof(dev));
    memset(bar0, 0, sizeof(bar0));
    dev.rm_disp_ready = true;
    dev.connector_probe_ok = true;
    dev.has_physical_connectors = true;
    dev.hw_channels_ready = true;
    dev.caps.core_channel_class = 0xc77dU;
    dev.caps.window_channel_class = 0xc67eU;
    dev.caps.max_sors = 4U;
    dev.disp_bar0 = bar0;
    dev.core_pb.cpu_va = &pb;

    /* 1. C21bw: Live C77D DSC head rejects 2,147,484 kHz with -EINVAL BEFORE detaching
     * active head or calling link training; 2,147,483 kHz passes cleanly! */
    dev.heads[0].hw_active = true;
    dev.heads[0].hw_dsc_enabled = true;
    dev.heads[0].hw_dpy_id = 0x2000U;
    memset(&c, 0, sizeof(c));
    c.head = 0U; c.enable = 1U; c.dpy_id = 0x2000U; c.connector_type = NV_RS_KMS_CONN_DP;
    c.mode.pixel_clock_khz = 2147484U; c.mode.hdisplay = 3840U; c.mode.htotal = 4000U;
    c.mode.vdisplay = 2160U; c.mode.vtotal = 2222U;
    assert(kms_hw_commit_head(&dev, &c, NULL, NULL) == -EINVAL);
    assert(dev.heads[0].hw_active && dev.heads[0].hw_dsc_enabled && dev.heads[0].hw_dpy_id == 0x2000U);
    assert(detach_kickoff_calls == 0U && link_train_calls == 0U);
    assert(pwr_on_calls == 0U && pwr_off_calls == 0U);

    c.mode.pixel_clock_khz = 2147483U;
    mock_link_train_dsc = true;
    assert(kms_hw_commit_head(&dev, &c, NULL, NULL) == 0);
    assert(dev.heads[0].hw_active && dev.heads[0].hw_dsc_enabled && link_train_calls == 1U);

    /* 2. C21bn: Core pushbuffer reservation failure (-EBUSY) MUST NOT power on monitor! */
    memset(&dev.heads[1], 0, sizeof(dev.heads[1]));
    u32 pwr_on_before = pwr_on_calls;
    mock_make_room_ok = false;
    c.head = 1U; c.dpy_id = 0x0800U; c.mode.pixel_clock_khz = 148500U;
    mock_link_train_dsc = false;
    assert(kms_hw_commit_head(&dev, &c, NULL, NULL) == -EBUSY);
    assert(pwr_on_calls == pwr_on_before);
    mock_make_room_ok = true;

    /* 3. C21b0: Rebind from inactive Head 0 (holding pending cleanup on 0x2000 and 0x4000) to Head 1:
     * failed link training preserves Head 0's cleanup ownership; successful rebind retires ONLY 0x2000! */
    memset(&dev.heads[0], 0, sizeof(dev.heads[0]));
    memset(&dev.heads[1], 0, sizeof(dev.heads[1]));
    dev.heads[0].hw_dpy_id = 0x2000U;
    dev.heads[0].hw_disable_cleanup_pending = true;
    dev.heads[0].hw_pending_cleanup_dpy_mask = 0x2000U | 0x4000U;
    dev.dsc_teardown_sink_mask = 0x2000U | 0x4000U;
    mock_link_train_ok = false;
    mock_teardown_ok = false;
    c.head = 1U; c.enable = 1U; c.dpy_id = 0x2000U;
    assert(kms_hw_commit_head(&dev, &c, NULL, NULL) == -EIO);
    assert(dev.heads[0].hw_dpy_id == 0x2000U && dev.heads[0].hw_disable_cleanup_pending);
    assert(dev.heads[0].hw_pending_cleanup_dpy_mask == (0x2000U | 0x4000U));

    mock_link_train_ok = true;
    mock_teardown_ok = true;
    assert(kms_hw_commit_head(&dev, &c, NULL, NULL) == 0);
    assert(dev.heads[0].hw_dpy_id == 0U && !dev.heads[0].hw_disable_cleanup_pending);
    assert(dev.heads[0].hw_pending_cleanup_dpy_mask == 0x4000U); /* ONLY handed-off 0x2000 retired! */

    /* 4. Arch Minor: Active Head 0 on B (0x0800) holding stale retry bit for A (0x2000);
     * Head 1 starts DSC on A (0x2000) -> clears Head 0's retry bit A WITHOUT detaching B,
     * and disabling Head 0 NEVER tears down Head 1's live DSC on A! */
    memset(&dev.heads[0], 0, sizeof(dev.heads[0]));
    memset(&dev.heads[1], 0, sizeof(dev.heads[1]));
    dev.heads[0].hw_active = true;
    dev.heads[0].hw_dpy_id = 0x0800U;
    dev.heads[0].hw_pending_cleanup_dpy_mask = 0x2000U;
    dev.dsc_teardown_sink_mask = 0x2000U;
    mock_link_train_ok = true;
    mock_link_train_dsc = true;
    c.head = 1U; c.enable = 1U; c.dpy_id = 0x2000U;
    assert(kms_hw_commit_head(&dev, &c, NULL, NULL) == 0);
    assert(dev.heads[0].hw_active && dev.heads[0].hw_dpy_id == 0x0800U);
    assert(dev.heads[0].hw_pending_cleanup_dpy_mask == 0U);
    assert(dev.heads[1].hw_active && dev.heads[1].hw_dsc_enabled && dev.heads[1].hw_dpy_id == 0x2000U);

    /* Even if a stale bit were present on Head 0, disabling Head 0 skips tearing down Head 1's live A! */
    dev.heads[0].hw_pending_cleanup_dpy_mask = 0x2000U;
    u32 td_before = teardown_calls;
    c.head = 0U; c.enable = 0U;
    assert(kms_hw_commit_head(&dev, &c, NULL, NULL) == 0);
    assert(teardown_calls == td_before && (dev.dsc_teardown_sink_mask & 0x2000U) != 0U);
    assert(dev.heads[0].hw_pending_cleanup_dpy_mask == 0U);

    /* 5. Head 0 moves from A to B while A's DSC cleanup still fails: B is not blocked, and
     * disabling B finishes A's cleanup once it can succeed. */
    memset(&dev.heads[0], 0, sizeof(dev.heads[0]));
    memset(&dev.heads[1], 0, sizeof(dev.heads[1]));
    dev.dsc_teardown_sink_mask = 0x2000U;
    dev.heads[0].hw_active = true;
    dev.heads[0].hw_dsc_enabled = true;
    dev.heads[0].hw_dpy_id = 0x2000U;
    mock_teardown_ok = false;
    c.head = 0U; c.enable = 0U;
    assert(kms_hw_commit_head(&dev, &c, NULL, NULL) == -EBUSY);
    mock_link_train_ok = true;
    mock_link_train_dsc = false;
    c.head = 0U; c.enable = 1U; c.dpy_id = 0x0800U; c.mode.pixel_clock_khz = 148500U;
    assert(kms_hw_commit_head(&dev, &c, NULL, NULL) == 0);
    assert(dev.heads[0].hw_active && dev.heads[0].hw_dpy_id == 0x0800U);
    assert((dev.heads[0].hw_pending_cleanup_dpy_mask & 0x2000U) != 0U);
    mock_teardown_ok = true;
    c.head = 0U; c.enable = 0U;
    assert(kms_hw_commit_head(&dev, &c, NULL, NULL) == 0);
    assert(dev.heads[0].hw_pending_cleanup_dpy_mask == 0U && dev.dsc_teardown_sink_mask == 0U);

    /* 6. A modeset never sends SET_MONITOR_POWER, as stock: an OFF at detach would outlive it. */
    assert(pwr_on_calls == 0U && pwr_off_calls == 0U);
    u32 ko_before;

    /* 7. Major C4IM5: kms_validate_mode_locked rejecting unavailable DSC aborts
     * kms_hw_commit_head BEFORE quiescing/detaching an active head! */
    memset(&dev.heads[0], 0, sizeof(dev.heads[0]));
    dev.heads[0].hw_active = true;
    dev.heads[0].hw_dsc_enabled = true;
    dev.heads[0].hw_dpy_id = 0x2000U;
    ko_before = detach_kickoff_calls;
    u32 lt_before = link_train_calls;
    mock_validate_mode_rc = -EINVAL;
    c.head = 0U; c.enable = 1U; c.dpy_id = 0x2000U; c.mode.pixel_clock_khz = 1188000U;
    assert(kms_hw_commit_head(&dev, &c, NULL, NULL) == -EINVAL);
    assert(detach_kickoff_calls == ko_before && link_train_calls == lt_before);
    assert(dev.heads[0].hw_active && dev.heads[0].hw_dsc_enabled && dev.heads[0].hw_dpy_id == 0x2000U);
    mock_validate_mode_rc = 0;

    /* An active head that loses its primary framebuffer turns its window off (stock EvoFlipC3Common),
     * on a modeset and on the fast path, through a ContextDma or (C97E+) a surface address. */
    {{
        static const u32 win_class[] = {{ 0xc37eU, 0xc67eU, 0xc97eU, 0xca7eU }};
        /* offset 0 is a valid video memory address */
        struct nv_rs_kms_mem_entry fb_entry = {{
            .mem = {{ .is_vidmem = 1U, .vram_offset = 0U, .rm_ctxdma_handle = 0x1234U }},
            .scanout_vram_valid = 1U,
        }};
        struct nv_rs_kms_memory *fb = &fb_entry.mem;
        u32 i, trained;

        for (i = 0; i < sizeof(win_class) / sizeof(win_class[0]); i++) {{
            bool addr = win_class[i] >= 0xc97eU;
            u32 step;

            memset(&dev.heads[0], 0, sizeof(dev.heads[0]));
            dev.caps.window_channel_class = win_class[i];
            dev.win_ready[0] = true;
            dev.win_pb[0].cpu_va = &pb;
            win_pb_watch = &dev.win_pb[0];
            win_ctrl_watch = bar0 + 0x10000U;
            c.head = 0U; c.enable = 1U;
            /* modeset without, 8 bpc flip, without, 10 bpc flip (a modeset, the depth changes), without,
             * 10 bpc flip, without: losing the framebuffer or getting it back is no modeset of its own */
            for (step = 0; step < 7U; step++) {{
                bool shown = (step & 1U) != 0U;

                c.primary_mem = shown ? fb : NULL;
                c.fb_width = shown ? 1920U : 0U;
                c.fb_height = shown ? 1080U : 0U;
                c.fb_format = !shown ? 0U : step == 1U ? 8U : 10U;
                win_log_n = 0U;
                trained = link_train_calls;
                assert(kms_hw_commit_head(&dev, &c, NULL, NULL) == 0);
                assert(link_train_calls - trained == (step == 0U || step == 3U));
                assert(win_log_n != 0U && win_log[win_log_n - 1U].m == NVDISP_WIN_UPDATE &&
                       win_log[win_log_n - 1U].d == 1U && win_kick_put == win_log[win_log_n - 1U].put);
                if (shown)
                    continue;
                assert(win_log_is_off(addr));
            }}
            /* The window is off: a cursor change goes to the core alone, even when the window ring is full. */
            {{
                struct nv_rs_kms_memory cur = {{ .handle_id = 7U }};
                void *wait_ctrl = NULL;
                u32 wait_put = 0U;

                win_log_n = 0U;
                mock_win_room_ok = false;
                dev.heads[0].hw_win_off_unconfirmed = false; /* as kms_commit_head() after its wait */
                c.cursor_mem = &cur;
                assert(kms_hw_commit_head(&dev, &c, &wait_ctrl, &wait_put) == 0);
                assert(dev.heads[0].hw_cursor_handle_id == 7U);
                c.cursor_mem = NULL;
                assert(kms_hw_commit_head(&dev, &c, &wait_ctrl, &wait_put) == 0);
                assert(dev.heads[0].hw_cursor_handle_id == 0U);
                assert(win_log_n == 0U && !wait_ctrl);
                mock_win_room_ok = true;
            }}
            /* Video memory without a resolved address is refused before anything is sent. */
            if (addr) {{
                u32 kicks = kick_log_n = 0U, core_put = dev.core_put;

                c.primary_mem = fb;
                c.fb_width = 1920U;
                c.fb_height = 1080U;
                fb_entry.scanout_vram_valid = 0U;
                win_log_n = 0U;
                assert(kms_hw_commit_head(&dev, &c, NULL, NULL) == -EIO);
                assert(win_log_n == 0U && kick_log_n == kicks && dev.core_put == core_put);
                fb_entry.scanout_vram_valid = 1U;
                c.primary_mem = NULL;
                c.fb_width = c.fb_height = 0U;
            }}
            /* So does a disable and a modeset without a framebuffer: neither gives the window a surface. */
            c.enable = 0U;
            assert(kms_hw_commit_head(&dev, &c, NULL, NULL) == 0);
            c.enable = 1U;
            assert(kms_hw_commit_head(&dev, &c, NULL, NULL) == 0 && win_log_n == 0U);

            /* No room when the window has to go off: the commit fails before anything is sent, and the next one
             * sends it. kms_commit_head() then waits until the armed surface is gone, for a bounded time. */
            for (step = 0; step < 3U; step++) {{
                u32 iso0 = addr ? NVDISP_WIN_SET_SURF_LO_ISO0 : NVDISP_WIN_SET_CTX_DMA_ISO0;

                armed_reg = bar0 + 0x10000U + NVDISP_WIN_ARMED + iso0;
                armed_until = 0xffffffffU;
                poll_sleeps = 0U;
                dev.num_heads = 4U;
                c.primary_mem = fb; c.fb_width = 1920U; c.fb_height = 1080U; c.fb_format = 10U;
                assert(kms_commit_head(&dev, &c) == 0 && poll_sleeps == 0U); /* a flip does not wait */
                c.primary_mem = NULL; c.fb_width = 0U; c.fb_height = 0U; c.fb_format = 0U;
                win_log_n = 0U;
                mock_win_room_ok = false;
                assert(kms_commit_head(&dev, &c) == -EBUSY && win_log_n == 0U && poll_sleeps == 0U);
                mock_win_room_ok = true;
                if (step == 0U) {{ /* latches after three polls */
                    armed_until = 3U;
                    assert(kms_commit_head(&dev, &c) == 0 && poll_sleeps == 3U);
                }} else if (step == 1U) {{ /* consumed, but never latches */
                    assert(kms_commit_head(&dev, &c) == -ETIMEDOUT && poll_sleeps == 500U);
                }} else {{ /* the ring is stuck: not even consumed */
                    mock_idle_ok = false;
                    assert(kms_commit_head(&dev, &c) == -ETIMEDOUT && poll_sleeps == 0U);
                    mock_idle_ok = true;
                }}
                assert(win_log_n == 3U);
                /* The methods stay in the ring after a timeout, so they are not sent again. But the next commit waits
                 * for them again, and succeeds only once the surface is gone. */
                if (step != 0U) {{
                    poll_sleeps = 0U;
                    assert(kms_commit_head(&dev, &c) == -ETIMEDOUT && win_log_n == 3U && poll_sleeps == 500U);
                    poll_sleeps = 0U;
                    armed_until = 2U;
                    assert(kms_commit_head(&dev, &c) == 0 && win_log_n == 3U && poll_sleeps == 2U);
                }}
                armed_until = 0xffffffffU;
                poll_sleeps = 0U;
                assert(kms_commit_head(&dev, &c) == 0 && win_log_n == 3U && poll_sleeps == 0U);
            }}
            /* The wait runs without the commit lock: it confirms nothing about what was sent meanwhile. */
            armed_until = 0U;
            dev.heads[0].hw_win_off = false;
            newer_put = &dev.win_put[0];
            assert(kms_commit_head(&dev, &c) == 0 && dev.heads[0].hw_win_off_unconfirmed);
            newer_put = NULL;
            assert(kms_commit_head(&dev, &c) == 0 && !dev.heads[0].hw_win_off_unconfirmed);

            /* A disable turns the window off before the core detaches the head, and leaves the window its owner. */
            for (step = 0; step < 5U; step++) {{
                const u32 win_owner = NVDISP_CORE_WIN_SET_CTRL_BASE / 4U;
                const u32 display_id = (NVDISP_CORE_HEAD_BASE + NVDISP_HEAD_SET_DISPLAY_ID0) / 4U;
                struct nv_rs_kms_head_state *hs = &dev.heads[0];

                core_pb_watch = &dev.core_pb;
                c.enable = 1U; c.primary_mem = fb; c.fb_width = 1920U; c.fb_height = 1080U; c.fb_format = 10U;
                assert(kms_commit_head(&dev, &c) == 0 && !hs->hw_win_off && !hs->hw_win_off_unconfirmed);
                c.enable = 0U;
                clear_logs();
                if (step == 0U) {{ /* latches after three polls */
                    armed_until = 3U;
                    assert(kms_commit_head(&dev, &c) == 0 && poll_sleeps == 3U && warnings == 0U);
                }} else if (step == 1U) {{ /* never latches: a warning, and the head is detached all the same */
                    armed_until = 0xffffffffU;
                    assert(kms_commit_head(&dev, &c) == 0 && poll_sleeps == 500U && warnings == 1U);
                    assert(hs->hw_win_off_unconfirmed);
                }} else if (step == 2U) {{ /* both rings are stuck: the core decides the result */
                    mock_idle_ok = false;
                    assert(kms_commit_head(&dev, &c) == -EBUSY && warnings == 1U);
                    mock_idle_ok = true;
                }} else if (step == 3U) {{ /* a full core ring does not keep the window on */
                    armed_until = 0U;
                    mock_core_room_ok = false;
                    assert(kms_commit_head(&dev, &c) == -EBUSY && win_log_is_off(addr));
                    assert(kick_log_n == 1U && core_log[display_id].n == 0U);
                    mock_core_room_ok = true;
                }} else {{ /* no room in the window ring */
                    mock_win_room_ok = false;
                    assert(kms_commit_head(&dev, &c) == 0 && win_log_n == 0U && warnings == 1U);
                    assert(!hs->hw_win_off && core_log[display_id].n == 1U);
                    mock_win_room_ok = true;
                }}
                if (step < 3U) {{
                    assert(win_log_is_off(addr));
                    assert(kick_log_n == 2U && kick_log[0] == bar0 + 0x10000U && kick_log[1] == bar0);
                    assert(core_log[display_id].n == 1U && core_log[display_id].d == 0U);
                }}
                assert(core_log[win_owner].n == 0U);
                /* The next disable sends what is missing, and waits for the window until it is off. */
                armed_until = 2U;
                poll_sleeps = 0U;
                assert(kms_commit_head(&dev, &c) == 0 && win_log_is_off(addr));
                assert(poll_sleeps == (step == 0U || step == 3U ? 0U : 2U));
                assert(hs->hw_win_off && !hs->hw_win_off_unconfirmed && core_log[win_owner].n == 0U);
            }}
            /* A head whose first enable failed has no display yet, but its window can hold an older surface. */
            memset(&dev.heads[0], 0, sizeof(dev.heads[0]));
            c.enable = 1U;
            mock_link_train_ok = false;
            clear_logs();
            assert(kms_commit_head(&dev, &c) == -EIO && win_log_n == 0U && dev.heads[0].hw_dpy_id == 0U);
            mock_link_train_ok = true;
            c.enable = 0U;
            assert(kms_commit_head(&dev, &c) == 0 && win_log_is_off(addr));
            assert(core_log[NVDISP_CORE_WIN_SET_CTRL_BASE / 4U].n == 0U);
            /* A modeset that detaches a DSC head first: with a surface the reserved space is enough for the window-off
             * and the flip, without one the window is not turned off twice. */
            for (step = 0; step < 2U; step++) {{
                c.enable = 1U; c.primary_mem = fb; c.fb_width = 1920U; c.fb_height = 1080U; c.fb_format = 10U;
                assert(kms_commit_head(&dev, &c) == 0);
                dev.heads[0].hw_dsc_enabled = true;
                dev.heads[0].hw_mode.hdisplay++;
                if (step != 0U) {{
                    c.primary_mem = NULL; c.fb_width = 0U; c.fb_height = 0U; c.fb_format = 0U;
                }}
                clear_logs();
                assert(kms_commit_head(&dev, &c) == 0 && !dev.heads[0].hw_win_off_unconfirmed);
                assert(dev.heads[0].hw_win_off == (step != 0U));
                assert(step != 0U ? win_log_is_off(addr) : win_log_n == 3U + 11U);
            }}
            /* The takeover of a firmware head leaves the firmware's surface alone and takes the window's owner. */
            memset(&dev.heads[0], 0, sizeof(dev.heads[0]));
            dev.ca_boot_dpy = 0x2000U;
            c.enable = 0U;
            clear_logs();
            assert(kms_commit_head(&dev, &c) == 0 && win_log_n == 0U && !dev.heads[0].hw_win_off);
            assert(core_log[NVDISP_CORE_WIN_SET_CTRL_BASE / 4U].n == 1U &&
                   core_log[NVDISP_CORE_WIN_SET_CTRL_BASE / 4U].d == 0x0fU);
            /* After a mode of this driver its window shows our surface, even if the next link training fails. */
            memset(&dev.heads[0], 0, sizeof(dev.heads[0]));
            c.enable = 1U; c.primary_mem = fb; c.fb_width = 1920U; c.fb_height = 1080U; c.fb_format = 10U;
            assert(kms_commit_head(&dev, &c) == 0);
            c.fb_format = 8U;
            mock_link_train_ok = false;
            assert(kms_commit_head(&dev, &c) == -EIO);
            mock_link_train_ok = true;
            for (step = 0; step < 2U; step++) {{ /* and once it is off, it stays ours */
                c.enable = 0U;
                clear_logs();
                assert(kms_commit_head(&dev, &c) == 0 && dev.heads[0].hw_win_off);
                assert(step != 0U ? win_log_n == 0U : win_log_is_off(addr));
                assert(core_log[NVDISP_CORE_WIN_SET_CTRL_BASE / 4U].n == 0U);
            }}
            dev.ca_boot_dpy = 0U;
            c.enable = 1U; c.primary_mem = NULL; c.fb_width = 0U; c.fb_height = 0U; c.fb_format = 0U;
            armed_reg = NULL;
        }}
        /* a head without a window channel has nothing to turn off */
        dev.win_ready[0] = false;
        dev.heads[0].hw_win_off = false;
        win_log_n = 0U;
        assert(kms_hw_commit_head(&dev, &c, NULL, NULL) == 0 && win_log_n == 0U);
    }}

    /* Head 0 on SOR 2 is left with its display by a timed-out disable or a failed link training. Its later detach
     * clears the SOR (stock nvEvoDetachConnector), also when head 1 has another SOR, but not when it has taken this
     * one. */
    for (u32 step = 0; step < 6U; step++) {{
        const u32 sor = (NVDISP_CORE_SOR_SET_CTRL_BASE + 2U * 0x20U) / 4U;
        const u32 display_id = (NVDISP_CORE_HEAD_BASE + NVDISP_HEAD_SET_DISPLAY_ID0) / 4U;
        bool training = (step & 1U) != 0U, successor = step >= 2U && step < 4U;

        memset(&dev.heads[0], 0, 2U * sizeof(dev.heads[0]));
        c.head = 0U; c.enable = 1U; c.dpy_id = 0x2000U; c.sor_index = 2U;
        assert(kms_commit_head(&dev, &c) == 0 && dev.heads[0].hw_sor == 2U);
        if (training) {{
            dev.heads[0].hw_mode.hdisplay++;
            mock_link_train_ok = false;
            assert(kms_commit_head(&dev, &c) == -EIO);
            mock_link_train_ok = true;
        }} else {{
            c.enable = 0U;
            mock_idle_ok = false;
            assert(kms_commit_head(&dev, &c) == -EBUSY);
            mock_idle_ok = true;
        }}
        assert(dev.heads[0].hw_dpy_id == 0x2000U);
        if (step >= 2U) {{
            c.head = 1U; c.enable = 1U; c.dpy_id = 0x0800U; c.sor_index = successor ? 2U : 1U;
            assert(kms_commit_head(&dev, &c) == 0 && dev.heads[1].hw_sor == c.sor_index);
        }}
        clear_logs();
        c.head = 0U; c.enable = 0U;
        assert(kms_commit_head(&dev, &c) == 0);
        assert(core_log[display_id].n == 1U && core_log[sor].n == (successor ? 0U : 1U));
        assert(core_log[(NVDISP_CORE_SOR_SET_CTRL_BASE - 0x20U) / 4U].n == 0U); /* no SOR is not SOR -1 */
        if (successor) {{
            c.head = 1U;
            assert(kms_commit_head(&dev, &c) == 0);
        }}
        assert(core_log[sor].n == 1U && core_log[sor].d == 0U);
    }}

    /* HDMI packets follow the Core update of each modeset; a flip sends none. */
    assert(!hdmi_packet_calls);
    dev.caps.is_gsp_rm = true;
    c.connector_type = NV_RS_KMS_CONN_HDMI;
    c.audio_eld_len = 0U;
    memset(&dev.heads[0], 0, sizeof(dev.heads[0]));
    c.enable = 1U;
    assert(!kms_hw_commit_head(&dev, &c, NULL, NULL) && hdmi_packet_calls == 1U && core_idle_waits == 1U);
    assert(!kms_hw_commit_head(&dev, &c, NULL, NULL) && hdmi_packet_calls == 1U && core_idle_waits == 1U);

    /* DP modeset with audio on GSP-RM waits for Core idle before enabling audio (no HDMI packets);
     * DP modeset without audio, fast flips, and pre-GSP commits skip the Core-idle wait. */
    c.connector_type = NV_RS_KMS_CONN_DP;
    c.audio_eld_len = 0U;
    memset(&dev.heads[0], 0, sizeof(dev.heads[0]));
    assert(!kms_hw_commit_head(&dev, &c, NULL, NULL) && core_idle_waits == 1U && hdmi_packet_calls == 1U);

    c.audio_eld_len = 20U;
    memset(&dev.heads[0], 0, sizeof(dev.heads[0]));
    audio_enable_calls = 0U;
    audio_enable_idle_waits = 0U;
    assert(!kms_hw_commit_head(&dev, &c, NULL, NULL));
    assert(core_idle_waits == 2U && hdmi_packet_calls == 1U);
    assert(audio_enable_calls == 1U && audio_enable_idle_waits == 2U);

    /* Fast flip on the same DP head with unchanged ELD does not re-wait for Core idle. */
    dev.heads[0].hw_audio_active = true;
    dev.heads[0].hw_audio_dpy_id = c.dpy_id;
    dev.heads[0].hw_audio_eld_len = c.audio_eld_len;
    assert(!kms_hw_commit_head(&dev, &c, NULL, NULL) && core_idle_waits == 2U);

    /* Pre-GSP DP modeset with audio does not issue GSP Core-idle RPCs. */
    dev.caps.is_gsp_rm = false;
    memset(&dev.heads[0], 0, sizeof(dev.heads[0]));
    assert(!kms_hw_commit_head(&dev, &c, NULL, NULL) && core_idle_waits == 2U);
    return 0;
}}
"""
        with tempfile.TemporaryDirectory() as tmp:
            probe = Path(tmp) / "commit_rebind_probe"
            subprocess.run(
                ["cc", "-std=c11", "-Wall", "-Werror", "-x", "c", "-", "-o", probe],
                input=harness,
                text=True,
                check=True,
            )
            self._run_probe(probe, "rebind_preserves_old_head_cleanup_until_handoff", cwd=tmp)

    def test_validate_mode_rejects_unavailable_dsc_before_commit(self):
        source = MODESET_SOURCE.read_text()
        defines = "\n".join(
            line for line in source.splitlines()
            if line.startswith((
                "#define NV_KMS_H_DISP_COMMON ",
                "#define NV0073_CMD_DP",
                "#define NV0073_DP_",
                "#define NV_ERR_BUSY_RETRY",
                "#define NV_ERR_TIMEOUT",
                "#define NV_DPCD_REV",
                "#define NV_DPCD_MAX_",
                "#define NV_DPCD_MAIN_",
                "#define NV_DPCD14_",
                "#define NV_DPCD20_",
                "#define NV0073_CMD_DFP",
                "#define NV0073_CMD_SYSTEM_GET_CONNECT",
                "#define KMS_DP_RX_CAPS_",
                "#define NVDISP_SOR_PROTO_",
            ))
        )
        structs = extract_block(
            source,
            "struct nv_rs_dp_dsc_mode {",
            "\tu32 pps[32];\n};",
        )
        funcs = [
            kms_fail_macro(source),
            extract_function(source, "static struct mutex *kms_dp_aux_mutex("),
            extract_function(source, "static void kms_dp_log_connect_state("),
            extract_function(source, "static void kms_dp_log_caps("),
            extract_function(source, "static int kms_dp_sink_index("),
            extract_function(source, "static void kms_dp_sink_make_fake("),
            extract_function(source, "static u32 kms_dp_sink_bump_obs_locked("),
            extract_function(source, "static u32 kms_dp_sink_begin_obs("),
            extract_function(source, "static void kms_dp_sink_store("),
            extract_function(source, "static void kms_dp_sink_load("),
            extract_function(source, "static bool kms_dp_aux_transfer_gsp("),
            extract_function(source, "static int kms_dp_read_rx_uhbr_mask_gsp("),
            extract_function(source, "static void kms_dp_refresh_sink_caps_locked("),
            extract_function(source, "static void kms_dp_refresh_sink_caps_gsp("),
            extract_function(source, "static bool kms_dp2x_uhbr_has_rate("),
            extract_function(source, "static bool kms_query_dp_caps_gsp("),
            extract_function(source, "static u64 kms_dp14_uncomp_cap_mbps("),
            extract_function(source, "static u64 kms_dp14_uncomp_cap_bps_margin("),
            extract_function(source, "static bool kms_dp_select_sst_rate("),
            extract_function(source, "static int kms_validate_mode_locked("),
        ]
        funcs_code = "\n\n".join(funcs)
        harness = f"""
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef uint8_t u8;
typedef uint32_t u32;
typedef uint64_t u64;

#define ARRAY_SIZE(a) (sizeof(a) / sizeof((a)[0]))
#define U32_MAX 0xffffffffU
static void pr_info(const char *fmt, ...) {{ (void)fmt; }}
static void pr_warn(const char *fmt, ...) {{ (void)fmt; }}
#define pr_warn_ratelimited pr_info
#define ktime_get_boottime_ns() 0ULL
struct mutex {{ bool held; }};
static void mutex_lock(struct mutex *m) {{ assert(!m->held); m->held = true; }}
static void mutex_unlock(struct mutex *m) {{ assert(m->held); m->held = false; }}
#define lockdep_assert_held(m) assert((m)->held)
#define __ffs(x) ((u32)__builtin_ctz(x))
static struct mutex nv_rs_dp_sink_lock;
#define GFP_KERNEL 0
/* Production KAPI connector values from nv_rs_kms_abi.h (DP=1, eDP=3). */
#define NV_RS_KMS_CONN_DP    1U
#define NV_RS_KMS_CONN_EDP   3U
#define msleep(ms) ((void)(ms))
#include "dp_sink_caps.h"
static inline u64 div_u64(u64 n, u32 d) {{ return n / d; }}
static inline void *kzalloc(size_t sz, int gfp) {{ (void)gfp; return calloc(1, sz); }}
static inline void kfree(void *p) {{ free(p); }}

{defines}
{structs}

struct nv_rs_kms_mode_timings {{
    u32 pixel_clock_khz, hdisplay, hsync_start, hsync_end, htotal;
    u32 vdisplay, vsync_start, vsync_end, vtotal, flags;
}};
struct nv_rs_kms_device {{
    u32 h_client;
    bool rm_disp_ready, has_physical_connectors, dp_manual_enabled, dp_uhbr_capable;
    struct {{ u32 core_channel_class, max_sors; }} caps;
    struct nv_rs_kms_dp_sink dp_sink[32];
    u32 dp_sink_gen[32];
    struct mutex conn_probe_lock, dp_aux_lock[32];
}};

static u32 mock_cap_rate = 4U; /* HBR3 */
static u32 mock_sor_cap_rate[4] = {{ 0U, 0U, 0U, 0U }}; /* non-zero overrides mock_cap_rate per SOR */
static bool mock_sor_caps_fail[4] = {{ false, false, false, false }};
static u32 mock_sor_caps_calls[4] = {{ 0U, 0U, 0U, 0U }};
static bool mock_sor0_fail_after_first = false;
static u32 mock_dp_vers = 0U;
static u32 mock_uhbr_mask = 0U;
static u8  mock_dpcd_0e = 0x00U;
static u8  mock_dpcd_01[2] = {{ 0x1eU, 0x84U }};
static u8  mock_dpcd_2201[2] = {{ 0x1eU, 0x84U }};
static u8  mock_dpcd_90 = 0x01U;
static u8  mock_dpcd_2206 = 0x01U;
static u8  mock_dpcd_0006 = 0x01U;
static u8  mock_dpcd_2215 = 0x00U;
static bool mock_uhbr_rates_aux_fail = false;
static bool mock_uhbr_ext_coding_aux_fail = false;
static bool mock_uhbr_base_coding_aux_fail = false;
static bool mock_dsc_plan_ok = true;
static u32 mock_caps_calls = 0U;
static u32 mock_aux_calls = 0U;

static u32 kms_query_or_protocol_gsp(struct nv_rs_kms_device *d, u32 dpy, u32 ct, u64 hz) {{
    (void)d; (void)dpy; (void)ct; (void)hz; return NVDISP_SOR_PROTO_DP_A;
}}
static int nv_rs_modeset_calc_dp_sst_watermark(const u8 *caps, u32 caps_len,
                                               u32 link_bw, u32 lane_count, u64 pclk_hz,
                                               u32 hactive, u32 htotal, u32 bpc,
                                               u32 *tu, u32 *wm, u32 *hb, u32 *vb) {{
    (void)caps; (void)caps_len; (void)lane_count; (void)pclk_hz; (void)bpc;
    if (hactive <= 60U || htotal <= hactive)
        return -EINVAL;
    /* Mirror tight-HBlank RBR failure / HBR pass from dp_dsc.rs for 1920/1928 @ 148.5 MHz. */
    if (link_bw == 0x06U && (htotal - hactive) < 12U)
        return -ERANGE;
    if (tu) *tu = 64U;
    if (wm) *wm = 20U;
    if (hb) *hb = 10U;
    if (vb) *vb = 10U;
    return 0;
}}
static int nv_rs_modeset_plan_dp_dsc(const u8 *c, u32 cl, const u8 *d, u32 dl,
                                     const struct nv_rs_dp_dsc_mode *m,
                                     struct nv_rs_dp_dsc_plan *out) {{
    (void)c; (void)cl; (void)d; (void)dl;
    memset(out, 0, sizeof(*out));
    if (!mock_dsc_plan_ok || (m->sink_fec_cap & 0x1U) == 0U)
        return -EINVAL;
    out->dsc_enabled = 1U;
    out->link_bw = 0x1eU;
    out->lane_count = 4U;
    return 0;
}}
static u32 kms_rm_control(u32 hc, u32 ho, u32 cmd, void *params, u32 size) {{
    u8 *p = (u8 *)params;
    (void)hc;
    if (cmd == NV0073_CMD_DP_GET_CAPS) {{
        u32 sor_in = 0U, rate;
        /* Minor C5Pjv: independently verify production targets DispCommon (0x00080003). */
        assert(ho == 0x00080003U);
        memcpy(&sor_in, p + 0x04, 4);
        if (sor_in < 4U) {{
            mock_sor_caps_calls[sor_in]++;
            if (mock_sor_caps_fail[sor_in])
                return 0x1fU;
            if (sor_in == 0U && mock_sor0_fail_after_first && mock_sor_caps_calls[0] > 1U)
                return 0x1fU;
        }}
        rate = (sor_in < 4U && mock_sor_cap_rate[sor_in] != 0U)
            ? mock_sor_cap_rate[sor_in] : mock_cap_rate;
        mock_caps_calls++;
        memset(p, 0, size);
        memcpy(p + 0x08, &rate, 4);
        memcpy(p + 0x0c, &mock_dp_vers, 4);
        memcpy(p + 0x10, &mock_uhbr_mask, 4);
        return 0U;
    }}
    if (cmd == NV0073_CMD_DP_AUXCH_CTRL) {{
        u32 addr = 0U, sz_m1 = 0U;
        assert(ho == 0x00080003U);
        mock_aux_calls++;
        memcpy(&addr, p + 0x10, 4);
        memcpy(&sz_m1, p + 0x24, 4);
        if (mock_uhbr_ext_coding_aux_fail && addr == NV_DPCD20_MAIN_LINK_CODING_CAP)
            return 0x1fU;
        if (mock_uhbr_base_coding_aux_fail && addr == NV_DPCD_MAIN_LINK_CODING_CAP)
            return 0x1fU;
        if (mock_uhbr_rates_aux_fail && addr == NV_DPCD20_128B_132B_LINK_RATES)
            return 0x1fU;
        u32 len = sz_m1 + 1U;
        u32 reply = 0U;
        memset(p + 0x14, 0, 16);
        if (addr == NV_DPCD14_TRAINING_AUX_RD_INTERVAL) {{
            p[0x14] = mock_dpcd_0e;
        }} else if (addr == NV_DPCD_REV) {{
            p[0x15] = mock_dpcd_01[0];
            p[0x16] = mock_dpcd_01[1];
        }} else if (addr == NV_DPCD14_EXTENDED_REV) {{
            p[0x15] = mock_dpcd_2201[0];
            p[0x16] = mock_dpcd_2201[1];
        }} else if (addr == NV_DPCD_MAX_LINK_RATE || addr == NV_DPCD14_EXTENDED_MAX_LINK_RATE) {{
            p[0x14] = (addr == NV_DPCD_MAX_LINK_RATE) ? mock_dpcd_01[0] : mock_dpcd_2201[0];
            if (len > 1U)
                p[0x15] = (addr == NV_DPCD_MAX_LINK_RATE) ? mock_dpcd_01[1] : mock_dpcd_2201[1];
        }} else if (addr == NV_DPCD14_FEC_CAPABILITY) {{
            p[0x14] = mock_dpcd_90;
        }} else if (addr == NV_DPCD20_MAIN_LINK_CODING_CAP) {{
            p[0x14] = mock_dpcd_2206;
        }} else if (addr == NV_DPCD_MAIN_LINK_CODING_CAP) {{
            p[0x14] = mock_dpcd_0006;
        }} else if (addr == NV_DPCD20_128B_132B_LINK_RATES) {{
            p[0x14] = mock_dpcd_2215;
        }} else if (addr == NV_DPCD14_DSC_CAPS_BASE) {{
            p[0x14] = 0x01U;
        }}
        memcpy(p + 0x24, &len, 4);
        memcpy(p + 0x28, &reply, 4);
        return 0U;
    }}
    return 0U;
}}

{funcs_code}

static void seed_sink(struct nv_rs_kms_device *dev) {{
    u32 gen = kms_dp_sink_begin_obs(dev, 0x2000U);

    kms_dp_refresh_sink_caps_gsp(dev, 0x2000U, true, gen);
}}
static int validate_cached(struct nv_rs_kms_device *dev, u32 dpy, u32 ct, u32 sor,
                           const struct nv_rs_kms_mode_timings *mode, bool bpc) {{
    struct nv_rs_kms_dp_sink sink;
    u32 before = mock_aux_calls;
    int rc;

    kms_dp_sink_load(dev, dpy, &sink);
    rc = kms_validate_mode_locked(dev, dpy, ct, sor, mode, &sink, bpc);
    assert(mock_aux_calls == before);
    return rc;
}}

int main(void) {{
    struct nv_rs_kms_device dev;
    struct nv_rs_kms_mode_timings m_4k120 = {{
        .pixel_clock_khz = 1188000U, .hdisplay = 3840U, .htotal = 4000U, .vdisplay = 2160U, .vtotal = 2222U
    }};
    struct nv_rs_kms_mode_timings m_margin = {{
        .pixel_clock_khz = 1075000U, .hdisplay = 3840U, .htotal = 4000U, .vdisplay = 2160U, .vtotal = 2222U
    }};
    struct nv_rs_kms_mode_timings m_4k144 = {{
        .pixel_clock_khz = 1269000U, .hdisplay = 3840U, .htotal = 4000U, .vdisplay = 2160U, .vtotal = 2222U
    }};
    struct nv_rs_kms_mode_timings m_2l_uhbr10 = {{
        .pixel_clock_khz = 800000U, .hdisplay = 3840U, .htotal = 4000U, .vdisplay = 2160U, .vtotal = 2222U
    }};
    struct nv_rs_kms_mode_timings m_uhbr135 = {{
        .pixel_clock_khz = 1650000U, .hdisplay = 3840U, .htotal = 4000U, .vdisplay = 2160U, .vtotal = 2222U
    }};
    struct nv_rs_kms_mode_timings m_narrow = {{
        .pixel_clock_khz = 148500U, .hdisplay = 32U, .htotal = 100U, .vdisplay = 480U, .vtotal = 525U
    }};
    struct nv_rs_kms_mode_timings m_tight_hb = {{
        .pixel_clock_khz = 148500U, .hdisplay = 1920U, .htotal = 1928U, .vdisplay = 1080U, .vtotal = 1125U
    }};

    /* 1. C97D UHBR GPU + HBR3-only DSC monitor at 4K@120Hz (28.512 Gbps > 25.92 Gbps):
     * MUST be rejected (-EINVAL) because manual DP DSC is refused on UHBR-capable GPUs! */
    memset(&dev, 0, sizeof(dev));
    dev.h_client = 0xc1d00001U;
    dev.rm_disp_ready = true;
    dev.has_physical_connectors = true;
    dev.caps.core_channel_class = 0xc97dU;
    dev.caps.max_sors = 4U;
    mock_dp_vers = 0x7U;
    mock_uhbr_mask = 0x1U;
    mock_dpcd_01[0] = 0x1eU;
    mock_dpcd_01[1] = 0x84U; /* 4 lanes */
    mock_dpcd_2206 = 0x01U; /* 8b/10b only */
    mock_dpcd_2215 = 0x00U;
    /* Empty cache is the fake ceiling and issues no AUX. */
    assert(mock_aux_calls == 0U);
    assert(validate_cached(&dev, 0x2000U, NV_RS_KMS_CONN_DP, 0U, &m_4k120, 0U) == -EINVAL);
    seed_sink(&dev);
    assert(mock_aux_calls > 0U);
    assert(validate_cached(&dev, 0x2000U, NV_RS_KMS_CONN_DP, 0U, &m_4k120, 0U) == -EINVAL);
    assert(mock_caps_calls > 0U);

    /* 2. Same C97D UHBR GPU + HBR3-only monitor in the 0.6% margin band (25.8 Gbps <= 25.92 Gbps):
     * allowed to fall through to RM-managed uncompressed HBR3 x4! */
    assert(validate_cached(&dev, 0x2000U, NV_RS_KMS_CONN_DP, 0U, &m_margin, 0U) == 0);

    /* 3. Same C97D GPU + 4-lane UHBR10 monitor (DPCD 0x2206 bit1 + 0x2215 bit0):
     * 4K@144Hz (30.456 Gbps <= 38.68 Gbps) passes, while 39.6 Gbps (> 38.68 Gbps) fails! */
    mock_dpcd_2206 = 0x03U;
    mock_dpcd_2215 = 0x01U; /* UHBR10 */
    seed_sink(&dev);
    assert(validate_cached(&dev, 0x2000U, NV_RS_KMS_CONN_DP, 0U, &m_4k144, 0U) == 0);
    assert(validate_cached(&dev, 0x2000U, NV_RS_KMS_CONN_DP, 0U, &m_uhbr135, 0U) == -EINVAL);

    /* 3b. Major C5Pjk: 2-lane UHBR10 monitor carries 19.34 Gbps -> 30.456 Gbps MUST reject,
     * 19.2 Gbps passes on 2L UHBR10, and 30.456 Gbps passes on 2L UHBR20 (38.685 Gbps)! */
    mock_dpcd_01[1] = 0x82U; /* 2 lanes */
    seed_sink(&dev);
    assert(validate_cached(&dev, 0x2000U, NV_RS_KMS_CONN_DP, 0U, &m_4k144, 0U) == -EINVAL);
    assert(validate_cached(&dev, 0x2000U, NV_RS_KMS_CONN_DP, 0U, &m_2l_uhbr10, 0U) == 0);
    mock_uhbr_mask = 0x7U;
    mock_dpcd_2215 = 0x02U; /* UHBR20 */
    seed_sink(&dev);
    assert(validate_cached(&dev, 0x2000U, NV_RS_KMS_CONN_DP, 0U, &m_4k144, 0U) == 0);
    mock_dpcd_01[1] = 0x84U; /* restore 4 lanes */

    /* 3c. An unreadable or zero sink UHBR mask is not the GPU mask. 4K144 does not
     * fit HBR3, so every unknown-UHBR case rejects. */
    mock_uhbr_mask = 0x1U;
    mock_dpcd_2206 = 0x03U;
    mock_dpcd_0006 = 0x01U;
    mock_dpcd_2215 = 0x00U;
    seed_sink(&dev);
    assert(validate_cached(&dev, 0x2000U, NV_RS_KMS_CONN_DP, 0U, &m_4k144, 0U) == -EINVAL);
    mock_uhbr_rates_aux_fail = true;
    seed_sink(&dev);
    assert(validate_cached(&dev, 0x2000U, NV_RS_KMS_CONN_DP, 0U, &m_4k144, 0U) == -EINVAL);
    mock_dpcd_01[1] = 0x82U; /* 2 lanes: UHBR10 x2 cannot carry 30.456 Gbps either */
    seed_sink(&dev);
    assert(validate_cached(&dev, 0x2000U, NV_RS_KMS_CONN_DP, 0U, &m_4k144, 0U) == -EINVAL);
    mock_uhbr_rates_aux_fail = false;
    mock_dpcd_01[1] = 0x84U;

    /* Only extended 0x02206 fails, base 0x00006 reads 0x01 (8b/10b only) -> rejected! */
    mock_uhbr_ext_coding_aux_fail = true;
    mock_uhbr_base_coding_aux_fail = false;
    mock_dpcd_0006 = 0x01U;
    seed_sink(&dev);
    assert(validate_cached(&dev, 0x2000U, NV_RS_KMS_CONN_DP, 0U, &m_4k144, 0U) == -EINVAL);

    /* Extended 0x02206 reads 0x00 and base 0x00006 fails: UHBR stays unknown, rejected. */
    mock_uhbr_ext_coding_aux_fail = false;
    mock_dpcd_2206 = 0x00U;
    mock_uhbr_base_coding_aux_fail = true;
    seed_sink(&dev);
    assert(validate_cached(&dev, 0x2000U, NV_RS_KMS_CONN_DP, 0U, &m_4k144, 0U) == -EINVAL);

    /* Both 0x02206 and 0x00006 fail: UHBR stays unknown, rejected. */
    mock_uhbr_ext_coding_aux_fail = true;
    mock_uhbr_base_coding_aux_fail = true;
    seed_sink(&dev);
    assert(validate_cached(&dev, 0x2000U, NV_RS_KMS_CONN_DP, 0U, &m_4k144, 0U) == -EINVAL);
    mock_uhbr_ext_coding_aux_fail = false;
    mock_uhbr_base_coding_aux_fail = false;
    mock_dpcd_2206 = 0x03U;

    /* 4. DPCD 0x2215 bit 2 (0x04 = UHBR13.5) maps to NVIDIA uhbr_mask bit 1 (0x2): passes 39.6 Gbps! */
    mock_uhbr_mask = 0x3U; /* UHBR10 | UHBR13.5 */
    mock_dpcd_2215 = 0x04U; /* UHBR13.5 */
    seed_sink(&dev);
    assert(validate_cached(&dev, 0x2000U, NV_RS_KMS_CONN_DP, 0U, &m_uhbr135, 0U) == 0);

    /* 5. Ada C77D (non-UHBR) + DSC monitor: 4K@120Hz passes with FEC on both DP & eDP,
     * and MUST reject without FEC on BOTH DP & eDP (Minor C5tMs)! */
    memset(&dev, 0, sizeof(dev));
    dev.h_client = 0xc1d00001U;
    dev.rm_disp_ready = true;
    dev.has_physical_connectors = true;
    dev.caps.core_channel_class = 0xc77dU;
    dev.caps.max_sors = 4U;
    mock_dp_vers = 0U;
    mock_uhbr_mask = 0U;
    mock_dpcd_01[0] = 0x1eU;
    mock_dpcd_01[1] = 0x84U;
    mock_dpcd_90 = 0x01U;
    seed_sink(&dev);
    assert(validate_cached(&dev, 0x2000U, NV_RS_KMS_CONN_DP, 0U, &m_4k120, 0U) == 0);
    assert(validate_cached(&dev, 0x2000U, NV_RS_KMS_CONN_EDP, 0U, &m_4k120, 0U) == 0);
    mock_dpcd_90 = 0x00U;
    seed_sink(&dev);
    assert(validate_cached(&dev, 0x2000U, NV_RS_KMS_CONN_DP, 0U, &m_4k120, 0U) == -EINVAL);
    assert(validate_cached(&dev, 0x2000U, NV_RS_KMS_CONN_EDP, 0U, &m_4k120, 0U) == -EINVAL);

    /* 5b. Arch Minor: Fallback sor_index=0 reporting HBR2 (rate=3) MUST NOT reject a 24 Gbps
     * uncompressed HBR3 mode when eligible SOR 1 supports HBR3 (rate=4); rejects only if ALL SORs are HBR2! */
    {{
        struct nv_rs_kms_mode_timings m_24g = {{
            .pixel_clock_khz = 1000000U, .hdisplay = 3840U, .htotal = 4000U, .vdisplay = 2160U, .vtotal = 2222U
        }};
        mock_dpcd_01[0] = 0x1eU;
        mock_dpcd_01[1] = 0x84U;
        mock_dpcd_90 = 0x00U; /* no DSC */
        mock_sor_cap_rate[0] = 3U; /* HBR2 */
        mock_sor_cap_rate[1] = 4U; /* HBR3 */
        mock_sor_cap_rate[2] = 3U;
        mock_sor_cap_rate[3] = 3U;
        assert(validate_cached(&dev, 0x2000U, NV_RS_KMS_CONN_DP, 0U, &m_24g, 0U) == 0);
        mock_sor_cap_rate[1] = 3U; /* All SORs HBR2 -> 24 Gbps cannot fit any eligible SOR! */
        assert(validate_cached(&dev, 0x2000U, NV_RS_KMS_CONN_DP, 0U, &m_24g, 0U) == -EINVAL);

        /* Minor C6Kkr: Failed DP_GET_CAPS on alternate SORs MUST NOT override verified HBR2 pref_sor! */
        mock_sor_cap_rate[0] = 3U; /* HBR2 verified */
        mock_sor_caps_fail[1] = true;
        mock_sor_caps_fail[2] = true;
        mock_sor_caps_fail[3] = true;
        assert(validate_cached(&dev, 0x2000U, NV_RS_KMS_CONN_DP, 0U, &m_24g, 0U) == -EINVAL);
        memset(mock_sor_cap_rate, 0, sizeof(mock_sor_cap_rate));

        /* Minor C6Kkz: DSC planning reuses SOR 0's first successful DP_GET_CAPS reply without
         * re-querying (even if a second query on SOR 0 would fail and alternates fail)! */
        mock_dpcd_90 = 0x01U;
        seed_sink(&dev);
        memset(mock_sor_caps_calls, 0, sizeof(mock_sor_caps_calls));
        mock_sor0_fail_after_first = true;
        assert(validate_cached(&dev, 0x2000U, NV_RS_KMS_CONN_DP, 0U, &m_4k120, 0U) == 0);
        assert(mock_sor_caps_calls[0] == 1U);
        mock_sor0_fail_after_first = false;
        memset(mock_sor_caps_fail, 0, sizeof(mock_sor_caps_fail));
    }}

    /* 6. Manual SST watermark check (Additional Minor): narrow hdisplay=32 passes RM-managed SST
     * (!dp_manual_enabled) unchanged, rejects when dp_manual_enabled=true; tight HBlank steps up
     * to HBR when available and rejects on RBR-only links! */
    dev.dp_manual_enabled = false;
    assert(validate_cached(&dev, 0x2000U, NV_RS_KMS_CONN_DP, 0U, &m_narrow, 0U) == 0);
    dev.dp_manual_enabled = true;
    assert(validate_cached(&dev, 0x2000U, NV_RS_KMS_CONN_DP, 0U, &m_narrow, 0U) == -EINVAL);
    mock_dpcd_01[0] = 0x0aU; /* HBR -> RBR fails tight HBlank, HBR passes */
    seed_sink(&dev);
    assert(validate_cached(&dev, 0x2000U, NV_RS_KMS_CONN_DP, 0U, &m_tight_hb, 0U) == 0);
    mock_dpcd_01[0] = 0x06U; /* RBR-only -> no candidate passes */
    seed_sink(&dev);
    assert(validate_cached(&dev, 0x2000U, NV_RS_KMS_CONN_DP, 0U, &m_tight_hb, 0U) == -EINVAL);
    return 0;
}}
"""
        with tempfile.TemporaryDirectory() as tmp:
            probe = Path(tmp) / "validate_mode_probe"
            subprocess.run(
                ["cc", "-std=c11", "-Wall", "-Werror", "-x", "c",
                 f"-I{ROOT / 'kernel-open/nvidia-modeset'}", "-", "-o", probe],
                input=harness,
                text=True,
                check=True,
            )
            self._run_probe(probe, "validate_mode_rejects_unavailable_dsc", cwd=tmp)

    def test_alloc_device_propagates_open_error_and_retiring_predicate_lockfree(self):
        """CodeRabbit PRRT_kwDOV-kH5s7DBS6I + PRRT_kwDOV-kH5s7DBS6L:
        1) kms_has_retiring_session() must use nv_rs_kms_closing_lock spinlock,
           never mutex_lock(&nv_rs_kms_lock) inside wait_event().
        2) nv_rs_modeset_alloc_device() must propagate kms_open_device() errors
           (e.g. -EBUSY from an unretired retained session) for enumerated GPUs
           instead of publishing STATUS_SUCCESS with num_disps=0, while keeping
           virtual fallback only for rm_device_id >= count."""
        src = MODESET_SOURCE.read_text(encoding="utf-8")
        has_retiring = extract_function(src, "static bool kms_has_retiring_session(u32 gpu_id)")
        self.assertNotIn("mutex_lock", has_retiring)
        self.assertIn("nv_rs_kms_closing_lock", has_retiring)

        open_for_rm = extract_function(src, "static int kms_open_for_rm_device(")
        reply_failed = extract_function(src, "static void kms_alloc_reply_failed_locked(")
        broadcast = extract_function(src, "static void nv_rs_modeset_broadcast_hotplug_event(")
        alloc_dev = extract_function(src, "static long nv_rs_modeset_alloc_device(")
        alloc_abi = "\n".join(
            line for line in src.splitlines()
            if line.startswith((
                "#define NV_RS_KMS_VERSION_LEN ",
                "#define NV_RS_KMS_ALLOC_DEVICE_REPLY_OFFSET ",
                "#define NV_RS_KMS_ALLOC_DEVICE_STATUS_SUCCESS ",
            ))
        ) + "\n" + extract_block(
            src, "struct nv_rs_kms_alloc_device_req_head {", "\tu32 disp_handles[8];\n};"
        )

        harness = f"""
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
#define __user
#define GFP_KERNEL 0
#define U64_MAX (~0ULL)
#define NV_RS_KMS_MAX_GPUS 32U
#define NV_RS_KMS_MAX_HEADS 4U
#define NV_RS_KMS_MAX_CONNECTORS 16U
#define NV_RS_KMS_MAX_DEVICES_PER_FILE 8U
{alloc_abi}
#define WRITE_ONCE(x, v) ((x) = (v))

static void *kcalloc(size_t n, size_t sz, int gfp) {{ (void)gfp; return calloc(n, sz); }}
static void *kzalloc(size_t sz, int gfp) {{ (void)gfp; return calloc(1, sz); }}
static void kfree(void *p) {{ free(p); }}
static int copy_from_user(void *dst, const void *src, size_t n) {{ memcpy(dst, src, n); return 0; }}
static int fail_copy_to_user;
static void (*during_copy_to_user)(void);
static int copy_to_user(void *dst, const void *src, size_t n) {{
    void (*hook)(void) = during_copy_to_user;
    during_copy_to_user = NULL;
    if (hook) hook();
    if (fail_copy_to_user) return 1;
    memcpy(dst, src, n); return 0;
}}
static int nv_rs_modeset_owner_lock, nv_rs_modeset_files_lock, nv_rs_kms_lock;
#define mutex_lock(m) ((void)(m))
#define mutex_unlock(m) ((void)(m))
#define spin_lock_irqsave(l, f) do {{ (void)(l); (f) = 0; }} while (0)
#define spin_unlock_irqrestore(l, f) do {{ (void)(l); (void)(f); }} while (0)

struct nv_rs_kms_ioctl_params {{ u64 address; u32 size; u32 cmd; }};
struct nv_rs_kms_connector_info {{ u32 dpy_id; }};
struct nv_rs_kms_gpu_caps {{ u8 display_present; }};
struct nv_rs_kms_device {{
    u32 gpu_id; u32 num_heads; struct nv_rs_kms_gpu_caps caps;
}};
struct nv_rs_kms_device_slot {{
    bool in_use; bool has_ownership; bool conns_valid;
    u32 handle; u32 rm_device_id; u32 gpu_id; u32 mig_device;
    u32 num_disps; u32 num_heads; u32 num_conns;
    u32 dynamic_dpy_interest_mask;
    struct nv_rs_kms_device *kms_dev;
    struct nv_rs_kms_connector_info conns[NV_RS_KMS_MAX_CONNECTORS];
}};
#define NV_RS_KMS_EVENT_QUEUE_CAP 8U
struct nv_rs_kms_event_item {{ u32 type, device_handle, disp_handle, head; u64 seq, reserved; }};
struct nv_rs_modeset_file {{
    int lock;
    u32 next_handle;
    bool abi_620;
    bool abi_committed;
    u32 abi_replies;
    struct nv_rs_modeset_file *open_link;
    int event_wq;
    u32 event_interest_mask, ev_head, ev_tail;
    struct nv_rs_kms_event_item events[NV_RS_KMS_EVENT_QUEUE_CAP];
    struct nv_rs_kms_device_slot devices[NV_RS_KMS_MAX_DEVICES_PER_FILE];
}};
static struct nv_rs_modeset_file *nv_rs_modeset_open_files;
#define READ_ONCE(x) (x)
#define smp_store_release(p, v) (*(p) = (v))
#define wake_up_interruptible(q) ((void)(q))
#define list_for_each_entry(f, head, m) for (f = *(head); f; f = f->m)

static bool virtual_display = true;
static u32 mock_gpu_count = 1U;
static u32 mock_gpu_ids[4] = {{ 0x10U, 0, 0, 0 }};
static int mock_open_rc = 0;
static struct nv_rs_kms_device mock_dev_phys = {{ .gpu_id = 0x10U, .num_heads = 2U, .caps = {{ .display_present = 1 }} }};
static struct nv_rs_kms_device mock_dev_virt = {{ .gpu_id = 0x0U, .num_heads = 1U, .caps = {{ .display_present = 1 }} }};

static u32 kms_enumerate_gpus(u32 *out, u32 max) {{
    u32 n = mock_gpu_count < max ? mock_gpu_count : max;
    memcpy(out, mock_gpu_ids, n * sizeof(u32));
    return n;
}}
static int kms_open_device(u32 gpu_id, struct nv_rs_kms_device **out_dev) {{
    if (gpu_id == 0x10U) {{
        if (mock_open_rc != 0) return mock_open_rc;
        *out_dev = &mock_dev_phys;
        return 0;
    }}
    *out_dev = &mock_dev_virt;
    return 0;
}}
static void kms_close_device(struct nv_rs_kms_device *d) {{ (void)d; }}
static bool mock_removing = false;
static bool kms_dev_removing_locked(const struct nv_rs_kms_device *d) {{ (void)d; return mock_removing; }}
static int kms_query_connectors(struct nv_rs_kms_device *d, struct nv_rs_kms_connector_info *c, u32 max, u32 *out_n) {{
    (void)d; (void)c; (void)max; *out_n = 1U; return 0;
}}
static int nv_rs_nvkms_validate_alloc_device(u64 a, u32 sz, u32 rm_id, u32 mig) {{
    (void)a; (void)sz; (void)rm_id; (void)mig; return 0;
}}
static void nv_rs_modeset_release_owner_locked(struct nv_rs_modeset_file *f, u32 h, bool b) {{
    (void)f; (void)h; (void)b;
}}
static void kms_cancel_vblank_waiters(struct nv_rs_kms_device *d, struct nv_rs_modeset_file *f, u32 h, bool a) {{
    (void)d; (void)f; (void)h; (void)a;
}}

{open_for_rm}
{reply_failed}
{alloc_dev}
{broadcast}

static struct nv_rs_modeset_file *race_file;
static const char *race_version;
static bool race_copy_fails;
static long race_rc;
/* While an ALLOC_DEVICE copies its reply: FREE_DEVICE of its device, then a second ALLOC_DEVICE. */
static void race_free_and_alloc(void) {{
    u8 buf[1024] = {{0}};
    struct nv_rs_kms_ioctl_params p = {{ .address = (u64)(uintptr_t)buf, .size = sizeof(buf) }};
    struct nv_rs_kms_alloc_device_req_head *req = (void *)buf;
    int outer = fail_copy_to_user;

    race_file->devices[0].in_use = false;
    race_file->devices[0].kms_dev = NULL;
    memcpy(req->version_string, race_version, strlen(race_version));
    fail_copy_to_user = race_copy_fails;
    race_rc = nv_rs_modeset_alloc_device(race_file, &p);
    fail_copy_to_user = outer;
}}
/* A failed 620 call, then a 580 one, while the first 620 reply is still being copied. */
static void race_failed_620_then_580(void) {{
    race_version = "620.73.04";
    race_copy_fails = true;
    race_free_and_alloc();
    assert(race_rc == -EFAULT);
    race_version = "580.178.04";
    race_copy_fails = false;
    race_free_and_alloc();
}}

int main(void) {{
    struct nv_rs_modeset_file f;
    u8 buf[1024];
    struct nv_rs_kms_ioctl_params p = {{ .address = (u64)(uintptr_t)buf, .size = sizeof(buf) }};
    struct nv_rs_kms_alloc_device_req_head *req = (void *)buf;
    struct nv_rs_kms_alloc_device_reply_head *rep = (void *)(buf + NV_RS_KMS_ALLOC_DEVICE_REPLY_OFFSET);

    /* 1. Enumerated GPU 0 with unretired retained session (-EBUSY): MUST fail -EBUSY,
     * NOT publish slot->in_use or write STATUS_SUCCESS / num_disps=0! */
    memset(&f, 0, sizeof(f));
    f.next_handle = 1U;
    memset(buf, 0xaa, sizeof(buf));
    req->rm_device_id = 0U;
    req->mig_device = 0U;
    mock_open_rc = -EBUSY;
    assert(nv_rs_modeset_alloc_device(&f, &p) == -EBUSY);
    assert(!f.devices[0].in_use);
    assert(rep->status == 0xaaaaaaaaU);

    /* 1b. The GPU's removal began after the open: the device is not published (-ENODEV), no reply is written. */
    mock_open_rc = 0;
    mock_removing = true;
    assert(nv_rs_modeset_alloc_device(&f, &p) == -ENODEV);
    assert(!f.devices[0].in_use);
    assert(rep->status == 0xaaaaaaaaU);
    mock_removing = false;

    /* 2. Once retained session retires (mock_open_rc=0), ALLOC_DEVICE succeeds with real GPU! */
    mock_open_rc = 0;
    assert(nv_rs_modeset_alloc_device(&f, &p) == 0);
    assert(f.devices[0].in_use && f.devices[0].kms_dev == &mock_dev_phys);
    assert(rep->status == NV_RS_KMS_ALLOC_DEVICE_STATUS_SUCCESS && rep->num_disps == 1U);

    /* 3. Out-of-range rm_device_id >= count keeps virtual_display fallback intact! */
    memset(buf, 0, sizeof(buf));
    req->rm_device_id = 1U;
    assert(nv_rs_modeset_alloc_device(&f, &p) == 0);
    assert(f.devices[1].in_use && f.devices[1].kms_dev == &mock_dev_virt);
    assert(rep->status == NV_RS_KMS_ALLOC_DEVICE_STATUS_SUCCESS && rep->num_disps == 1U);

    virtual_display = false;
    memset(buf, 0, sizeof(buf));
    req->rm_device_id = 2U;
    assert(nv_rs_modeset_alloc_device(&f, &p) == 0);
    assert(f.devices[2].in_use && f.devices[2].kms_dev == NULL && rep->num_disps == 0U);

    /* Failed first 620 allocation unlatches; a later 580 allocation may proceed. */
    memset(&f, 0, sizeof(f));
    f.next_handle = 1U;
    memset(buf, 0, sizeof(buf));
    memcpy(req->version_string, "620.73.04", 9);
    req->rm_device_id = 0U;
    fail_copy_to_user = 1;
    assert(nv_rs_modeset_alloc_device(&f, &p) == -EFAULT);
    fail_copy_to_user = 0;
    assert(!f.devices[0].in_use);
    assert(!f.abi_replies && !f.abi_620);
    memset(buf, 0, sizeof(buf));
    req->rm_device_id = 0U;
    assert(nv_rs_modeset_alloc_device(&f, &p) == 0);
    assert(!f.abi_replies && f.abi_committed && !f.abi_620);

    /* A committed 620 latch survives last FREE_DEVICE and a later failed allocation. */
    memset(&f, 0, sizeof(f));
    f.next_handle = 1U;
    memset(buf, 0, sizeof(buf));
    memcpy(req->version_string, "620.73.04", 9);
    req->rm_device_id = 0U;
    assert(nv_rs_modeset_alloc_device(&f, &p) == 0);
    assert(!f.abi_replies && f.abi_committed && f.abi_620);
    f.devices[0].in_use = false;
    f.devices[0].kms_dev = NULL;
    fail_copy_to_user = 1;
    assert(nv_rs_modeset_alloc_device(&f, &p) == -EFAULT);
    fail_copy_to_user = 0;
    assert(!f.devices[0].in_use);
    assert(!f.abi_replies && f.abi_committed && f.abi_620);
    memset(buf, 0, sizeof(buf));
    req->rm_device_id = 0U;
    assert(nv_rs_modeset_alloc_device(&f, &p) == -EINVAL);

    /* A reply being copied holds its ABI, whatever happens to its device meanwhile: a failed
     * allocation does not drop it and one of the other ABI is refused. */
    race_file = &f;
    memset(&f, 0, sizeof(f));
    f.next_handle = 1U;
    memset(buf, 0, sizeof(buf));
    memcpy(req->version_string, "620.73.04", 9);
    during_copy_to_user = race_failed_620_then_580;
    assert(nv_rs_modeset_alloc_device(&f, &p) == 0);
    assert(race_rc == -EINVAL);
    assert(!f.abi_replies && f.abi_committed && f.abi_620);

    /* The first call fails, the one inside it succeeded: the ABI stays. */
    memset(&f, 0, sizeof(f));
    f.next_handle = 1U;
    race_version = "620.73.04";
    race_copy_fails = false;
    during_copy_to_user = race_free_and_alloc;
    fail_copy_to_user = 1;
    assert(nv_rs_modeset_alloc_device(&f, &p) == -EFAULT && race_rc == 0);
    assert(!f.abi_replies && f.abi_committed && f.abi_620);

    /* Both fail: the last one out drops it. */
    memset(&f, 0, sizeof(f));
    f.next_handle = 1U;
    race_copy_fails = true;
    during_copy_to_user = race_free_and_alloc;
    assert(nv_rs_modeset_alloc_device(&f, &p) == -EFAULT && race_rc == -EFAULT);
    assert(!f.abi_replies && !f.abi_committed && !f.abi_620);
    fail_copy_to_user = 0;

    /* Event interest declared before the first ALLOC_DEVICE: a hotplug is queued for a 580
     * client, and never for a 620 one, which could not drain it. Leftovers are dropped. */
    nv_rs_modeset_open_files = &f;
    memset(&f, 0, sizeof(f));
    f.next_handle = 1U;
    f.event_interest_mask = 1U;
    memset(buf, 0, sizeof(buf));
    assert(nv_rs_modeset_alloc_device(&f, &p) == 0);
    nv_rs_modeset_broadcast_hotplug_event(0x10U, 1U);
    assert(f.ev_head != f.ev_tail);
    f.devices[0].in_use = false;
    f.abi_committed = false; /* as after a 580 allocation whose reply failed */
    memcpy(req->version_string, "620.73.04", 9);
    assert(nv_rs_modeset_alloc_device(&f, &p) == 0);
    assert(f.ev_head == f.ev_tail);
    f.devices[0].dynamic_dpy_interest_mask = 1U;
    nv_rs_modeset_broadcast_hotplug_event(0x10U, 1U);
    assert(f.ev_head == f.ev_tail);
    return 0;
}}
"""
        with tempfile.TemporaryDirectory() as tmp:
            probe = Path(tmp) / "alloc_dev_probe"
            subprocess.run(
                ["cc", "-std=c11", "-Wall", "-Werror", "-x", "c", "-", "-o", probe],
                input=harness,
                text=True,
                check=True,
            )
            self._run_probe(probe, "alloc_device_propagates_open_error", cwd=tmp)

    def test_cursor_off_invalidates_hw_cursor_cache_and_enforces_ownership(self) -> None:
        source = MODESET_SOURCE.read_text(encoding="utf-8")
        commit_fn = extract_function(source, "static int kms_hw_commit_head(")
        find_disp_head_fn = extract_function(
            source, "static struct nv_rs_kms_device_slot *nv_rs_modeset_find_disp_head_locked("
        )
        auth_fn = extract_function(source, "static int nv_rs_modeset_authorize_disp_head_locked(")
        set_cursor_fn = extract_function(source, "static long nv_rs_modeset_set_cursor_image(")
        set_lut_fn = extract_function(source, "static long nv_rs_modeset_set_lut(")
        harness = f"""
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef uint8_t u8;
typedef uint32_t u32;
typedef uint64_t u64;
typedef int32_t s32;

#define __KERNEL__
#define __iomem
#define __user
#define NV_RS_KMS_MAX_HEADS 4U
#define NV_RS_KMS_MAX_DEVICES_PER_FILE 8U
#define NV_RS_KMS_CONN_HDMI 2U
#define NV_RS_KMS_CONN_DP   3U
#define NV_RS_KMS_CONN_EDP  4U
{extract_block(source, "#define NV_UDISP_CHANNEL_STRIDE", "#define NVDISP_WIN_SET_SURF_LO_ISO0    0x0670U")}
{extract_block(source, "#define NVDISP_HEAD_SET_CONTEXT_DMA_CRC", "#define NVDISP_HEAD_SET_CRC_CONTROL     0x0184U")}
#ifndef ETIMEDOUT
#define ETIMEDOUT 110
#endif
#define pr_warn(...) ((void)0)
#define pr_warn_ratelimited pr_warn
static int nv_rs_modeset_owner_lock, nv_rs_kms_lock;
static int *tracked_commit_lock = NULL;
static u32 commit_lock_acquires = 0U;
static int *commit_lock_hook_target = NULL;
static u32 *commit_lock_hook_dpy_ptr = NULL;
static u32 commit_lock_hook_dpy_val = 0U;
static bool *commit_lock_hook_removing_ptr = NULL;
static void mutex_lock(int *m) {{
    assert(*m == 0);
    *m = 1;
    if (m == tracked_commit_lock)
        commit_lock_acquires++;
    if (m == commit_lock_hook_target) {{
        if (commit_lock_hook_dpy_ptr) {{
            *commit_lock_hook_dpy_ptr = commit_lock_hook_dpy_val;
            commit_lock_hook_dpy_ptr = NULL;
        }}
        if (commit_lock_hook_removing_ptr) {{
            *commit_lock_hook_removing_ptr = true;
            commit_lock_hook_removing_ptr = NULL;
        }}
        commit_lock_hook_target = NULL;
    }}
}}
static void mutex_unlock(int *m) {{ assert(*m == 1); *m = 0; }}
static inline u64 div_u64(u64 n, u32 d) {{ return n / d; }}
static inline u32 readl(const void *p) {{ (void)p; return 0U; }}
static int copy_from_user(void *dst, const void *src, size_t n) {{ memcpy(dst, src, n); return 0; }}
static int copy_to_user(void *dst, const void *src, size_t n);

struct nv_rs_kms_ioctl_params {{ u64 address; u32 size; u32 cmd; }};
struct nv_rs_kms_mode_timings {{
    u32 pixel_clock_khz, hdisplay, hsync_start, hsync_end, htotal;
    u32 vdisplay, vsync_start, vsync_end, vtotal, flags;
}};
struct nv_rs_kms_memory {{ u64 handle_id; u8 block_linear, is_vidmem; u64 vram_offset; u32 rm_ctxdma_handle; }};
struct nv_rs_dp_dsc_plan {{ u32 dsc_enabled; }};
struct nv_rs_modeset_dma_buf {{ void *cpu_va; }};
#define NV_RS_KMS_ELD_MAX_BYTES 96U
#define min_t(type, a, b) ((type)(a) < (type)(b) ? (type)(a) : (type)(b))
struct nv_rs_kms_head_state {{
    bool hw_active, hw_win_off, hw_win_off_unconfirmed, hw_detach_pending, hw_disable_cleanup_pending, hw_dsc_enabled, crc_notifier_ready, hw_audio_active;
    u32 dpy_id, hw_dpy_id, hw_pending_cleanup_dpy_mask, hw_sor, hw_sor_proto, hw_cursor_w, hw_fb_format, crc_notifier_ctxdma;
    u32 hw_audio_dpy_id, hw_audio_cleanup_mask, hw_audio_cleanup_dpy_id;
    u32 cursor_surface_handle, lut_seq;
    u8 hw_audio_eld[NV_RS_KMS_ELD_MAX_BYTES], hw_audio_eld_len, hw_audio_max_freq;
    u64 hw_cursor_handle_id;
    struct nv_rs_kms_mode_timings hw_mode;
    struct nv_rs_dp_dsc_plan hw_dsc_plan, pending_dsc_plan;
}};
struct nv_rs_kms_device {{
    int commit_lock;
    bool removing;
    bool rm_disp_ready, connector_probe_ok, has_physical_connectors, hw_channels_ready;
    bool dp_manual_enabled;
    u32 ca_boot_dpy, ca_boot_head, ca_boot_sor, num_heads;
    struct {{ u32 core_channel_class, window_channel_class, cursor_channel_class, max_sors; bool is_gsp_rm; }} caps;
    void __iomem *disp_bar0;
    struct nv_rs_modeset_dma_buf core_pb, win_pb[NV_RS_KMS_MAX_HEADS];
    u32 core_put, win_put[NV_RS_KMS_MAX_HEADS];
    bool win_ready[NV_RS_KMS_MAX_HEADS], cursor_ready[NV_RS_KMS_MAX_HEADS];
    u32 dsc_teardown_sink_mask, dsc_teardown_fec_mask, dsc_teardown_fec_ready_mask, dsc_disconnected_mask;
    u64 dsc_teardown_gen;
    struct nv_rs_kms_head_state heads[NV_RS_KMS_MAX_HEADS];
}};
struct nv_rs_kms_head_commit {{
    u32 src_x, src_y, src_w, src_h;
    u32 head, enable, dpy_id, connector_type, sor_index, fb_width, fb_height, fb_pitch, fb_format, fb_offset;
    u64 fb_modifier, primary_dma_addr;
    u8 tearing;
    struct nv_rs_kms_mode_timings mode;
    struct nv_rs_kms_memory *primary_mem, *cursor_mem;
    s32 cursor_x, cursor_y;
    u32 cursor_w, cursor_h;
    u8 audio_eld[NV_RS_KMS_ELD_MAX_BYTES], audio_eld_len, audio_max_freq;
}};
struct nv_rs_kms_device_slot {{
    bool in_use;
    u32 handle, rm_device_id, num_disps, num_heads;
    struct nv_rs_kms_device *kms_dev;
}};
struct nv_rs_modeset_file {{
    int lock;
    bool is_owner;
    u32 perm_head_mask;
    u32 perm_dpy_mask;
    u8 perm_layer_mask;
    struct nv_rs_kms_device_slot dev;
}};

static u32 cursor_push_calls = 0, core_kickoff_calls = 0;
static u32 nvkms_kickoff_lock_checks = 0, nvkms_cursor_push_lock_checks = 0;
static u32 nvkms_copy_to_user_lock_checks = 0;
static const struct nv_rs_kms_device *active_nvkms_dev = NULL;
static const struct nv_rs_modeset_file *active_nvkms_file = NULL;
static u64 last_cursor_push_handle = 0;
static u32 last_cursor_push_w = 0;

static int copy_to_user(void *dst, const void *src, size_t n) {{
    if (active_nvkms_dev) {{
        assert(nv_rs_modeset_owner_lock == 0);
        assert(nv_rs_kms_lock == 0);
        assert(active_nvkms_dev->commit_lock == 0);
        if (active_nvkms_file)
            assert(active_nvkms_file->lock == 0);
        nvkms_copy_to_user_lock_checks++;
    }}
    memcpy(dst, src, n);
    return 0;
}}

static void assert_nvkms_push_locks_held(const struct nv_rs_kms_device *d) {{
    if (!active_nvkms_dev)
        return;
    if (d)
        assert(d == active_nvkms_dev);
    assert(nv_rs_modeset_owner_lock == 1);
    assert(active_nvkms_dev->commit_lock == 1);
    assert(nv_rs_kms_lock == 0);
    if (active_nvkms_file)
        assert(active_nvkms_file->lock == 1);
}}

static struct nv_rs_kms_device_slot *nv_rs_modeset_find_device_locked(struct nv_rs_modeset_file *f, u32 h) {{
    return (f->dev.in_use && f->dev.handle == h) ? &f->dev : NULL;
}}
static bool kms_dev_removing_locked(const struct nv_rs_kms_device *d) {{
    assert(nv_rs_kms_lock == 1);
    return d->removing;
}}
static bool nv_rs_modeset_is_owner_locked(const struct nv_rs_modeset_file *f,
                                          const struct nv_rs_kms_device_slot *d) {{
    (void)d;
    assert(nv_rs_modeset_owner_lock == 1);
    assert(f->lock == 1);
    return f->is_owner;
}}
static u8 nv_rs_nvkms_perm_has_head(u64 file_id, u32 rm_id, u32 disp_idx, u32 head,
                                    u32 head_dpy_mask, u8 required_layers) {{
    const struct nv_rs_modeset_file *f = (const struct nv_rs_modeset_file *)(uintptr_t)file_id;
    (void)rm_id;
    assert(nv_rs_modeset_owner_lock == 1);
    assert(f->lock == 1);
    if (disp_idx != 0U || head >= NV_RS_KMS_MAX_HEADS)
        return 0U;
    if ((f->perm_head_mask & (1U << head)) == 0U)
        return 0U;
    if (head_dpy_mask == 0U || (f->perm_dpy_mask & head_dpy_mask) == 0U)
        return 0U;
    if (required_layers != 0U && (f->perm_layer_mask & required_layers) != required_layers)
        return 0U;
    return 1U;
}}
static int nv_rs_nvkms_validate_set_cursor_image(u64 a, u32 sz, u32 d, u32 disp, u32 head) {{
    (void)a; (void)sz; (void)d; (void)disp; (void)head; return 0;
}}
static int nv_rs_nvkms_validate_set_lut(u64 a, u32 sz, u32 d, u32 disp, u32 head) {{
    (void)a; (void)sz; (void)d; (void)disp; (void)head; return 0;
}}
static int nv_rs_nvkms_surface_exists(u64 f, u32 d, u32 s) {{ (void)f; (void)d; (void)s; return 1; }}
static int kms_validate_output_bpc_locked(struct nv_rs_kms_device *d, u32 dpy, u32 ct, u32 sor,
                                          const struct nv_rs_kms_mode_timings *m, u32 fmt,
                                          bool *out_10bpc) {{
    (void)d; (void)dpy; (void)ct; (void)sor; (void)m; (void)fmt;
    if (out_10bpc)
        *out_10bpc = false;
    return 0;
}}
static bool nvdisp_win_resolve_src_rect(const struct nv_rs_kms_head_commit *c, u32 *xy, u32 *wh) {{
    (void)c; (void)xy; (void)wh; return false;
}}
/* no test here shows a framebuffer */
static bool kms_scanout_vram_unresolved(const struct nv_rs_kms_memory *mem) {{ assert(!mem); return false; }}
static bool nvdisp_fourcc_is_10bpc(u32 f) {{ (void)f; return false; }}
static u32 nvdisp_fourcc_to_hw_fmt(u32 c, u32 f) {{ (void)c; (void)f; return 0xcfU; }}
static bool nvdisp_pb_make_room(void *c, struct nv_rs_modeset_dma_buf *pb, u32 *put, u32 n) {{
    (void)c; (void)pb; (void)put; (void)n;
    assert_nvkms_push_locks_held(NULL);
    return true;
}}
static void nvdisp_pb_push1(struct nv_rs_modeset_dma_buf *pb, u32 *put, u32 m, u32 d) {{
    (void)pb; (void)m; (void)d;
    assert_nvkms_push_locks_held(NULL);
    *put += 8U;
}}
static void nvdisp_pb_kickoff(void *c, u32 put) {{
    (void)c; (void)put;
    if (active_nvkms_dev) {{
        assert_nvkms_push_locks_held(NULL);
        nvkms_kickoff_lock_checks++;
    }}
    core_kickoff_calls++;
}}
static bool nvdisp_pb_wait_idle(void *c, u32 put) {{ (void)c; (void)put; return true; }}
static u32 kms_assign_sor_gsp(struct nv_rs_kms_device *d, u32 dpy, u32 fb) {{ (void)d; (void)dpy; return fb; }}
static u32 kms_query_or_protocol_gsp(struct nv_rs_kms_device *d, u32 dpy, u32 ct, u64 hz) {{
    (void)d; (void)dpy; (void)ct; (void)hz; return NVDISP_SOR_PROTO_DP_A;
}}
static void kms_enable_hdmi_gsp(struct nv_rs_kms_device *d, u32 dpy, bool on) {{ (void)d; (void)dpy; (void)on; }}
static bool kms_train_hdmi_frl_gsp(struct nv_rs_kms_device *d, u32 dpy, u64 hz) {{ (void)d; (void)dpy; (void)hz; return true; }}
static void kms_hw_push_dsc_core(struct nv_rs_kms_device *d, u32 hbase, const struct nv_rs_dp_dsc_plan *p) {{ (void)d; (void)hbase; (void)p; }}
static void kms_hw_push_cursor_core(struct nv_rs_kms_device *d, u32 hbase, const struct nv_rs_kms_head_commit *c) {{
    (void)hbase;
    if (active_nvkms_dev) {{
        assert_nvkms_push_locks_held(d);
        nvkms_cursor_push_lock_checks++;
    }}
    cursor_push_calls++;
    last_cursor_push_handle = c->cursor_mem ? c->cursor_mem->handle_id : 0ULL;
    last_cursor_push_w = c->cursor_w;
}}
static void kms_hw_cursor_imm_move(struct nv_rs_kms_device *d, u32 h, s32 x, s32 y) {{ (void)d; (void)h; (void)x; (void)y; }}
static void kms_audio_disable_head(struct nv_rs_kms_device *d, struct nv_rs_kms_head_state *hs, bool pre) {{ (void)d; (void)hs; (void)pre; }}
static bool kms_wait_core_idle_gsp(struct nv_rs_kms_device *d) {{ (void)d; return true; }}
static void kms_send_hdmi_packets_gsp(struct nv_rs_kms_device *d, u32 dpy, u32 head) {{ (void)d; (void)dpy; (void)head; }}
static void kms_audio_enable_head(struct nv_rs_kms_device *d, u32 h, struct nv_rs_kms_head_state *hs, const struct nv_rs_kms_head_commit *c) {{ (void)d; (void)h; (void)hs; (void)c; }}
static bool kms_dp_teardown_dsc_gsp(struct nv_rs_kms_device *d, u32 dpy) {{ (void)d; (void)dpy; return true; }}
static bool kms_train_dp_link_gsp(struct nv_rs_kms_device *d, u32 dpy, u32 sor, u32 head,
                                  u32 proto, const struct nv_rs_kms_mode_timings *m, u64 pclk_hz,
                                  bool is_10bpc, bool prev_dsc, struct nv_rs_dp_dsc_plan *out_plan) {{
    (void)d; (void)dpy; (void)sor; (void)head; (void)proto; (void)m; (void)pclk_hz; (void)is_10bpc; (void)prev_dsc;
    memset(out_plan, 0, sizeof(*out_plan));
    return true;
}}
static void kms_dp_mark_dsc_cleanup(struct nv_rs_kms_device *d, u32 a, u32 b, u32 c) {{ (void)d; (void)a; (void)b; (void)c; }}
static u32 kms_dp_pending_dsc_mask(const struct nv_rs_kms_device *d) {{ (void)d; return 0U; }}
static bool kms_dp_is_disconnected(const struct nv_rs_kms_device *d, u32 dpy) {{ (void)d; (void)dpy; return false; }}
static void kms_dp_clear_disconnected(struct nv_rs_kms_device *d, u32 dpy) {{ (void)d; (void)dpy; }}
{extract_function(source, "static void kms_dp_update_head_cleanup(")}
static bool kms_dp_drain_head_pending_mask(struct nv_rs_kms_device *d, struct nv_rs_kms_head_state *hs, u32 skip) {{
    (void)d; (void)hs; (void)skip; return true;
}}
static void kms_dp_record_rollback_cleanup(struct nv_rs_kms_device *d, struct nv_rs_kms_head_state *hs, u32 dpy) {{ (void)d; (void)hs; (void)dpy; }}
static bool kms_hw_detach_head_core(struct nv_rs_kms_device *d, u32 h) {{ (void)d; (void)h; return true; }}
static bool kms_hw_quiesce_heads_for_enable(struct nv_rs_kms_device *d, u32 h, u32 dpy) {{ (void)d; (void)h; (void)dpy; return true; }}

#define BIT(n) (1U << (n))
#define msleep(ms) ((void)(ms))
static bool ca_multi, ca_rgb8;
{extract_block(source, "#define NVDISP_WIN_COMMIT_BYTES", "\n")}
{extract_function(source, "static bool kms_hw_window_usable(")}
{extract_function(source, "static void kms_hw_push_window_off(")}
{extract_function(source, "static void kms_hw_kick_window_update(")}
{extract_function(source, "static bool ca_firmware_head(")}
{extract_function(source, "static inline bool nvdisp_core_is_c9_plus(")}
{extract_function(source, "static bool ca_dp_route_matches(")}
{extract_function(source, "static u32 ca_possible_heads(")}
{extract_function(source, "static int ca_check_route(")}
{extract_function(source, "static bool ca_use_rgb8(")}
{extract_function(source, "static int ca_secondary_tile(")}
{extract_block(source, "struct ca_boot_state {", "};")}
{extract_function(source, "static void ca_independent_core_update(")}
{extract_function(source, "static void ca_restore_boot(")}
{commit_fn}
{find_disp_head_fn}
{auth_fn}
{set_cursor_fn}
{set_lut_fn}

static void assert_no_locks_held(const struct nv_rs_modeset_file *f,
                                 const struct nv_rs_kms_device *d) {{
    assert(nv_rs_modeset_owner_lock == 0);
    assert(nv_rs_kms_lock == 0);
    assert(f->lock == 0);
    assert(d->commit_lock == 0);
}}

static long call_set_cursor_image(struct nv_rs_modeset_file *f,
                                  const struct nv_rs_kms_device *d,
                                  const struct nv_rs_kms_ioctl_params *p) {{
    active_nvkms_dev = d;
    active_nvkms_file = f;
    long rc = nv_rs_modeset_set_cursor_image(f, p);
    active_nvkms_dev = NULL;
    active_nvkms_file = NULL;
    assert_no_locks_held(f, d);
    return rc;
}}

static long call_set_lut(struct nv_rs_modeset_file *f,
                         const struct nv_rs_kms_device *d,
                         const struct nv_rs_kms_ioctl_params *p) {{
    active_nvkms_dev = d;
    active_nvkms_file = f;
    long rc = nv_rs_modeset_set_lut(f, p);
    active_nvkms_dev = NULL;
    active_nvkms_file = NULL;
    assert_no_locks_held(f, d);
    return rc;
}}

int main(void) {{
    struct nv_rs_kms_device dev;
    struct nv_rs_modeset_file f_owner, f_other, f_perm;
    struct nv_rs_kms_memory cur_mem;
    struct nv_rs_kms_head_commit commit;
    u8 bar0[0x70000];
    u32 pb = 0;

    memset(&dev, 0, sizeof(dev));
    memset(&f_owner, 0, sizeof(f_owner));
    memset(&f_other, 0, sizeof(f_other));
    memset(&f_perm, 0, sizeof(f_perm));
    memset(&cur_mem, 0, sizeof(cur_mem));
    memset(&commit, 0, sizeof(commit));
    memset(bar0, 0, sizeof(bar0));

    dev.rm_disp_ready = true;
    dev.connector_probe_ok = true;
    dev.has_physical_connectors = true;
    dev.hw_channels_ready = true;
    dev.caps.core_channel_class = 0xc77dU;
    dev.caps.window_channel_class = 0xc67eU;
    dev.caps.max_sors = 4U;
    dev.disp_bar0 = bar0;
    dev.core_pb.cpu_va = &pb;
    dev.cursor_ready[0] = true;

    f_owner.is_owner = true;
    f_owner.dev = (struct nv_rs_kms_device_slot){{ .in_use = true, .handle = 1U, .rm_device_id = 0U, .num_disps = 1U, .num_heads = 2U, .kms_dev = &dev }};
    f_other.is_owner = false;
    f_other.dev = f_owner.dev;
    f_perm.is_owner = false;
    f_perm.perm_head_mask = 1U << 0;
    f_perm.perm_dpy_mask = 1U;
    f_perm.perm_layer_mask = 1U;
    f_perm.dev = f_owner.dev;

    /* 1. Initial DRM commit with a cursor. */
    cur_mem.handle_id = 0x42ULL;
    commit.head = 0U;
    commit.enable = 1U;
    commit.dpy_id = 1U;
    commit.connector_type = NV_RS_KMS_CONN_DP;
    commit.mode = (struct nv_rs_kms_mode_timings){{
        .pixel_clock_khz = 148500U, .hdisplay = 1920U, .hsync_start = 2008U, .hsync_end = 2052U, .htotal = 2200U,
        .vdisplay = 1080U, .vsync_start = 1084U, .vsync_end = 1089U, .vtotal = 1125U,
    }};
    commit.cursor_mem = &cur_mem;
    commit.cursor_w = 64U;
    commit.cursor_h = 64U;
    assert(kms_hw_commit_head(&dev, &commit, NULL, NULL) == 0);
    assert(cursor_push_calls == 1U);
    assert(last_cursor_push_handle == 0x42ULL && last_cursor_push_w == 64U);
    assert(dev.heads[0].hw_cursor_handle_id == 0x42ULL && dev.heads[0].hw_cursor_w == 64U);

    /* 2. Second file without ownership MUST be refused (-EPERM) on cursor-off and SET_LUT,
     * pushing nothing to the Core channel, never waiting on commit_lock, and leaving cached
     * cursor/LUT state untouched. */
    tracked_commit_lock = &dev.commit_lock;
    u8 cur_buf[52];
    memset(cur_buf, 0, sizeof(cur_buf));
    u32 cur_req[4] = {{ 1U, 1U, 0U, 0U }};
    memcpy(cur_buf, cur_req, sizeof(cur_req));
    struct nv_rs_kms_ioctl_params cur_p = {{ .address = (u64)(uintptr_t)cur_buf, .size = sizeof(cur_buf) }};
    u32 put_before = dev.core_put;
    u32 kicks_before = core_kickoff_calls;
    u32 commit_locks_before = commit_lock_acquires;
    assert(call_set_cursor_image(&f_other, &dev, &cur_p) == -EPERM);
    assert(dev.core_put == put_before);
    assert(core_kickoff_calls == kicks_before);
    assert(commit_lock_acquires == commit_locks_before);
    assert(cursor_push_calls == 1U);
    assert(dev.heads[0].hw_cursor_handle_id == 0x42ULL && dev.heads[0].hw_cursor_w == 64U);

    u8 lut_buf[72];
    memset(lut_buf, 0, sizeof(lut_buf));
    u32 lut_req[3] = {{ 1U, 1U, 0U }};
    memcpy(lut_buf, lut_req, sizeof(lut_req));
    struct nv_rs_kms_ioctl_params lut_p = {{ .address = (u64)(uintptr_t)lut_buf, .size = sizeof(lut_buf) }};
    assert(call_set_lut(&f_other, &dev, &lut_p) == -EPERM);
    assert(dev.core_put == put_before);
    assert(core_kickoff_calls == kicks_before);
    assert(commit_lock_acquires == commit_locks_before);
    assert(dev.heads[0].lut_seq == 0U);

    /* 3. Owner turns cursor off via NVKMS SET_CURSOR_IMAGE(surface=0): Core cursor-off runs and
     * cached DRM cursor state (hw_cursor_handle_id, hw_cursor_w) is invalidated. */
    dev.heads[0].cursor_surface_handle = 7U;
    assert(call_set_cursor_image(&f_owner, &dev, &cur_p) == 0);
    assert(cursor_push_calls == 2U);
    assert(last_cursor_push_handle == 0ULL && last_cursor_push_w == 0U);
    assert(dev.heads[0].cursor_surface_handle == 0U);
    assert(dev.heads[0].hw_cursor_handle_id == 0ULL && dev.heads[0].hw_cursor_w == 0U);

    /* 4. Next DRM commit with the exact same cursor buffer & width MUST re-program the cursor. */
    assert(kms_hw_commit_head(&dev, &commit, NULL, NULL) == 0);
    assert(cursor_push_calls == 3U);
    assert(last_cursor_push_handle == 0x42ULL && last_cursor_push_w == 64U);
    assert(dev.heads[0].hw_cursor_handle_id == 0x42ULL && dev.heads[0].hw_cursor_w == 64U);

    /* 5. Owner and a file with head/display-scoped permission can issue disabled SET_LUT
     * on the granted head/display, while ungranted head, ungranted display, and cursor-off fail -EPERM. */
    assert(call_set_lut(&f_owner, &dev, &lut_p) == 0);
    assert(dev.heads[0].lut_seq == 1U);
    assert(call_set_lut(&f_perm, &dev, &lut_p) == 0);
    assert(dev.heads[0].lut_seq == 2U);
    assert(call_set_cursor_image(&f_perm, &dev, &cur_p) == -EPERM);

    u8 lut_head1_buf[72];
    memset(lut_head1_buf, 0, sizeof(lut_head1_buf));
    u32 lut_head1_req[3] = {{ 1U, 1U, 1U }};
    memcpy(lut_head1_buf, lut_head1_req, sizeof(lut_head1_req));
    struct nv_rs_kms_ioctl_params lut_head1_p = {{ .address = (u64)(uintptr_t)lut_head1_buf, .size = sizeof(lut_head1_buf) }};
    commit_locks_before = commit_lock_acquires;
    assert(call_set_lut(&f_perm, &dev, &lut_head1_p) == -EPERM);
    assert(commit_lock_acquires == commit_locks_before);
    assert(dev.heads[1].lut_seq == 0U);

    dev.heads[0].hw_dpy_id = 0U;
    dev.heads[0].dpy_id = 0U;
    assert(call_set_lut(&f_perm, &dev, &lut_p) == -EPERM);
    assert(dev.heads[0].lut_seq == 2U);

    dev.heads[0].hw_dpy_id = 2U;
    assert(call_set_lut(&f_perm, &dev, &lut_p) == -EPERM);
    assert(dev.heads[0].lut_seq == 2U);

    /* 6. Concurrent DRM commit handoff: head 0 starts on ungranted display 2U and transitions
     * to granted display 1U before commit_lock is acquired. SET_LUT must wait for commit_lock
     * and judge the delegated caller against the post-commit binding rather than rejecting early. */
    commit_lock_hook_target = &dev.commit_lock;
    commit_lock_hook_dpy_ptr = &dev.heads[0].hw_dpy_id;
    commit_lock_hook_dpy_val = 1U;
    assert(call_set_lut(&f_perm, &dev, &lut_p) == 0);
    assert(dev.heads[0].lut_seq == 3U);

    /* 7. GPU-removal cutoff:
     * (a) Removal racing between authorization and commit_lock acquisition in SET_CURSOR_IMAGE
     *     must be caught by the post-commit_lock recheck (-ENODEV, no Core push/kickoff).
     * (b) Once dev.removing is already set (before slot revocation), authorized cursor-off and
     *     SET_LUT calls must return -ENODEV without polling/kicking Core. */
    put_before = dev.core_put;
    kicks_before = core_kickoff_calls;
    u32 cursor_pushes_before = cursor_push_calls;
    dev.removing = false;
    commit_lock_hook_target = &dev.commit_lock;
    commit_lock_hook_removing_ptr = &dev.removing;
    assert(call_set_cursor_image(&f_owner, &dev, &cur_p) == -ENODEV);
    assert(dev.removing == true);
    assert(dev.core_put == put_before);
    assert(core_kickoff_calls == kicks_before);
    assert(cursor_push_calls == cursor_pushes_before);
    assert(call_set_cursor_image(&f_owner, &dev, &cur_p) == -ENODEV);
    assert(call_set_lut(&f_owner, &dev, &lut_p) == -ENODEV);
    assert(call_set_lut(&f_perm, &dev, &lut_p) == -ENODEV);
    assert(dev.core_put == put_before);
    assert(core_kickoff_calls == kicks_before);
    assert(cursor_push_calls == cursor_pushes_before);
    assert(dev.heads[0].lut_seq == 3U);
    assert(nvkms_cursor_push_lock_checks == 1U);
    assert(nvkms_kickoff_lock_checks == 4U);
    assert(nvkms_copy_to_user_lock_checks == 4U);
    dev.removing = false;
    return 0;
}}
"""
        with tempfile.TemporaryDirectory() as tmp:
            probe = Path(tmp) / "cursor_off_owner_probe"
            subprocess.run(
                ["cc", "-std=c11", "-Wall", "-Werror", "-x", "c", "-", "-o", probe],
                input=harness,
                text=True,
                check=True,
            )
            self._run_probe(probe, "cursor_off_invalidates_hw_cursor_cache", cwd=tmp)


    def test_side_modeset_waits_for_boot_hardware(self):
        source = DRM_SOURCE.read_text()
        helper = (extract_function(source, 'static bool nv_rs_drm_boot_route(') + '\n' +
                  extract_function(source, 'static int nv_rs_wait_boot_commit('))
        harness = r'''
#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <errno.h>
typedef unsigned u32;
#define BIT(i) (1U << (i))
#define HZ 100
struct completion { bool done; };
struct commit { struct completion hw_done; };
struct drm_crtc_state { bool active, modeset; struct commit *commit; };
struct crtc { int mutex; struct drm_crtc_state *state; };
struct nv_rs_drm_device { void *kms_dev; unsigned num_heads; struct { struct crtc base; } crtcs[2]; };
typedef struct { struct drm_crtc_state *states[2]; void *acquire_ctx; } nv_rs_drm_atomic_state_t;
static struct nv_rs_drm_device dev;
static int waits, locks, lock_error;
static long wait_result = 1;
static void nv_rs_kms_boot_route(void *d, u32 *b, u32 *p, u32 *s) { (void)d; *b=0; *p=1; *s=2; }
struct nv_rs_kms_device;
static struct nv_rs_kms_device *nv_rs_kms_enter(struct nv_rs_drm_device *d, int *idx) { *idx = 0; return d->kms_dev; }
static void nv_rs_kms_exit(int idx) { (void)idx; }
static struct drm_crtc_state *drm_atomic_get_new_crtc_state(nv_rs_drm_atomic_state_t *s, struct crtc *c) { return s->states[c == &dev.crtcs[1].base]; }
static bool drm_atomic_crtc_needs_modeset(struct drm_crtc_state *s) { return s->modeset; }
static int drm_modeset_lock(int *m, void *ctx) { (void)m; (void)ctx; locks++; return lock_error; }
static bool completion_done(struct completion *c) { return c->done; }
static long wait_for_completion_interruptible_timeout(struct completion *c, long t) { (void)c; (void)t; waits++; return wait_result; }
#define NV_RS_WAIT_TIMEOUT(module, expired, budget_ms, ...) ({ (void)(budget_ms); (expired); })
'''
        main = r'''
int main(void) {
 struct commit commit = {0};
 struct drm_crtc_state boot = {true, true, &commit}, side = {true, true, 0};
 nv_rs_drm_atomic_state_t state = {{0, &side}, 0};
 dev.kms_dev=&dev; dev.num_heads=2; dev.crtcs[0].base.state=&boot;
 assert(nv_rs_wait_boot_commit(&dev,&state,true)==-EBUSY);
 assert(waits==0 && locks==1 && state.states[0]==0);
 commit.hw_done.done=true;
 assert(nv_rs_wait_boot_commit(&dev,&state,true)==0);
 assert(nv_rs_wait_boot_commit(&dev,&state,false)==0 && waits==1);
 wait_result=0;
 assert(nv_rs_wait_boot_commit(&dev,&state,false)==-ETIMEDOUT);
 wait_result=-EINTR;
 assert(nv_rs_wait_boot_commit(&dev,&state,false)==-EINTR);
 lock_error=-EDEADLK;
 assert(nv_rs_wait_boot_commit(&dev,&state,false)==-EDEADLK);
 state.states[0]=&boot;
 assert(nv_rs_wait_boot_commit(&dev,&state,true)==0);
 state.states[0]=0; side.modeset=false;
 assert(nv_rs_wait_boot_commit(&dev,&state,true)==0);
 return 0;
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / 'probe'
            subprocess.run(['cc', '-std=c11', '-Wall', '-Werror', '-x', 'c', '-', '-o', str(exe)], input=harness+helper+main, text=True, check=True)
            self._run_probe(exe, "side_modeset_waits_for_boot_hardware", cwd=tmp)


if __name__ == "__main__":
    unittest.main()
