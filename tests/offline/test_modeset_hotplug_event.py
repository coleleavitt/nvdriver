#!/usr/bin/env python3
"""Compiled-C regression test: the display session asks GSP-RM for hotplug events (#2088).

GSP-RM posts a hotplug only to a registered NV2080_NOTIFIERS_HOTPLUG event whose notification is
enabled. nvkms-rm.c does both in AllocDisplays: an NV01_EVENT_KERNEL_CALLBACK_EX below the subdevice
(nvRmRegisterCallback) and NV2080_CTRL_CMD_EVENT_SET_NOTIFICATION with ACTION_REPEAT. Without them a
monitor plugged in after the modules load is never reported.

The real kms_register_hotplug_event() is compiled against stand-ins for the two RM helpers, which
record what it sends.
"""

from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

_VM_TESTS = str(Path(__file__).resolve().parents[1] / "vm")
if _VM_TESTS not in sys.path:
    sys.path.insert(0, _VM_TESTS)
from cc_helper import cc_cmd  # noqa: E402


MODESET_SOURCE = Path(__file__).resolve().parents[2] / "kernel-open/nvidia-modeset/nvidia_rs_modeset.c"


def block(source: str, start: str, end: str = "\n}\n") -> str:
    """The text of `source` from `start` through the first `end` after it."""
    at = source.index(start)
    return source[at:source.index(end, at) + len(end)]


def defines(source: str, names: tuple[str, ...]) -> str:
    out = []
    for name in names:
        m = re.search(rf"^#define {name}\s+\S+$", source, re.M)
        assert m is not None, name
        out.append(m.group(0))
    return "\n".join(out) + "\n"


HARNESS_PREFIX = r"""
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef uint32_t u32;
typedef uint64_t u64;
#define BUILD_BUG_ON(c) _Static_assert(!(c), "BUILD_BUG_ON")
#define pr_warn(...) (g_warnings++)

static int g_warnings;
static u32 g_alloc_status, g_control_status;
static int g_alloc_calls, g_control_calls;
static u32 g_alloc[5], g_control[4];
static unsigned char g_alloc_params[64], g_control_params[64];

static u32 kms_rm_alloc_sized(u32 h_root, u32 h_parent, u32 h_new, u32 h_class,
                              void *params, u32 params_size)
{
    g_alloc_calls++;
    g_alloc[0] = h_root; g_alloc[1] = h_parent; g_alloc[2] = h_new; g_alloc[3] = h_class;
    g_alloc[4] = params_size;
    assert(params_size <= sizeof(g_alloc_params));
    memcpy(g_alloc_params, params, params_size);
    return g_alloc_status;
}

static u32 kms_rm_control(u32 h_client, u32 h_object, u32 ctrl_cmd, void *params, u32 params_size)
{
    assert(g_alloc_calls == 1); /* the event exists before its notification is enabled */
    g_control_calls++;
    g_control[0] = h_client; g_control[1] = h_object; g_control[2] = ctrl_cmd; g_control[3] = params_size;
    assert(params_size <= sizeof(g_control_params));
    memcpy(g_control_params, params, params_size);
    return g_control_status;
}
"""

HARNESS_MAIN = r"""
static u32 word(const unsigned char *p, int index)
{
    u32 v;

    memcpy(&v, p + 4 * index, sizeof(v));
    return v;
}

int main(int argc, char **argv)
{
    const u32 client = 0xc1d00007U;
    u64 data;

    assert(argc == 2);
    if (!strcmp(argv[1], "alloc-fails"))
        g_alloc_status = 0x51;
    if (!strcmp(argv[1], "control-fails"))
        g_control_status = 0x56;
    kms_register_hotplug_event(client);

    /* NV0005_ALLOC_PARAMETERS: hParentClient, hSrcResource, hClass, notifyIndex, data. */
    assert(g_alloc_calls == 1);
    assert(g_alloc[0] == client && g_alloc[1] == NV_KMS_H_SUBDEVICE);
    assert(g_alloc[2] == NV_KMS_H_HOTPLUG_EVENT && g_alloc[3] == 0x7e && g_alloc[4] == 24);
    assert(word(g_alloc_params, 0) == client && word(g_alloc_params, 1) == 0);
    assert(word(g_alloc_params, 2) == 0x7e && word(g_alloc_params, 3) == 1);
    memcpy(&data, g_alloc_params + 16, sizeof(data));
    assert(data == (u64)(uintptr_t)&kms_rm_hotplug_kcb);
    assert(kms_rm_hotplug_kcb.func == kms_rm_hotplug_event && kms_rm_hotplug_kcb.arg == NULL);

    if (!strcmp(argv[1], "alloc-fails")) {
        assert(g_control_calls == 0 && g_warnings == 1);
        return 0;
    }
    /* NV2080_CTRL_EVENT_SET_NOTIFICATION_PARAMS: event, action, bNotifyState, info32, info16. */
    assert(g_control_calls == 1);
    assert(g_control[0] == client && g_control[1] == NV_KMS_H_SUBDEVICE);
    assert(g_control[2] == 0x20800301U && g_control[3] == 20);
    assert(word(g_control_params, 0) == 1 && word(g_control_params, 1) == 2);
    assert(word(g_control_params, 2) == 0 && word(g_control_params, 3) == 0 && word(g_control_params, 4) == 0);
    assert(g_warnings == (strcmp(argv[1], "control-fails") ? 0 : 1));
    kms_rm_hotplug_event(NULL, NULL, NV_KMS_H_HOTPLUG_EVENT, 0, 0); /* nothing to do, must not fault */
    return 0;
}
"""


class ModesetHotplugEventTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        source = MODESET_SOURCE.read_text()
        cls.source = source
        parts = [
            HARNESS_PREFIX,
            defines(source, ("NV_KMS_H_SUBDEVICE", "NV_KMS_H_HOTPLUG_EVENT", "NV01_EVENT_KERNEL_CALLBACK_EX",
                             "NV2080_NOTIFIERS_HOTPLUG", "NV2080_CMD_EVENT_SET_NOTIFICATION",
                             "NV2080_EVENT_SET_NOTIFICATION_REPEAT")),
            block(source, "struct nv_rs_rm_kernel_cb_ex {", "\n};\n"),
            block(source, "static void kms_rm_hotplug_event("),
            block(source, "static struct nv_rs_rm_kernel_cb_ex kms_rm_hotplug_kcb", ";\n"),
            block(source, "struct nv_rs_kms_event_alloc_params {", "\n};\n"),
            block(source, "static void kms_register_hotplug_event("),
            HARNESS_MAIN,
        ]
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        src = Path(cls.tmp.name) / "hotplug_event.c"
        src.write_text("\n".join(parts))
        cls.binary = Path(cls.tmp.name) / "hotplug_event"
        subprocess.run([*cc_cmd(), "-std=gnu11", "-Wall", "-Werror", "-Wno-unused-parameter", "-o", str(cls.binary),
                        str(src)], check=True)

    def run_case(self, name: str) -> None:
        try:
            done = subprocess.run([str(self.binary), name], capture_output=True, text=True, timeout=30)
        except subprocess.TimeoutExpired as exc:
            raise AssertionError(f"modeset_hotplug_event ({name}) probe timed out after 30s") from exc
        self.assertEqual(done.returncode, 0, done.stderr)

    def test_event_is_allocated_below_the_subdevice_and_its_notification_enabled(self) -> None:
        self.run_case("ok")

    def test_refused_event_enables_no_notification(self) -> None:
        self.run_case("alloc-fails")

    def test_refused_notification_is_only_logged(self) -> None:
        self.run_case("control-fails")

    def test_session_setup_registers_the_event_once_the_subdevice_exists(self) -> None:
        init = block(self.source, "static void kms_init_rm_display_session(")
        subdevice = init.index("NV_KMS_H_SUBDEVICE,")
        call = init.index("kms_register_hotplug_event(h_client);")
        self.assertLess(subdevice, call)
        self.assertEqual(init.count("kms_register_hotplug_event("), 1)

    def test_run_case_timeout_names_case_and_budget(self) -> None:
        with mock.patch.object(subprocess, "run", side_effect=subprocess.TimeoutExpired(["probe"], 30)):
            with self.assertRaisesRegex(AssertionError, r"modeset_hotplug_event \(ok\) probe timed out after 30s"):
                self.run_case("ok")


if __name__ == "__main__":
    unittest.main()
