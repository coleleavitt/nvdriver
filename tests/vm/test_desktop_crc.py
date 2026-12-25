"""Exercise the desktop smoke test's CRC ioctl checks without a DRM device."""

import errno
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

if __package__:
    from .cc_helper import cc_cmd, run_probe
else:
    from cc_helper import cc_cmd, run_probe


ROOT = Path(__file__).resolve().parents[2]
FIXTURE = r"""
#include <stdarg.h>
#include <sys/ioctl.h>
static int mock_ioctl(int fd, unsigned long request, ...);
#define ioctl mock_ioctl
#define main desktop_smoke_main
#include "tools/desktop_drm_smoke.c"
#undef main

enum { CRTC_ID = 40 };
static int valid_errors[2], missing_errors[2];

static int mock_ioctl(int fd, unsigned long request, ...)
{
    struct drm_nvidia_get_crtc_crc32_v2_params *reply = NULL;
    va_list args;
    unsigned int id;
    int v2 = request == DRM_IOCTL_NVIDIA_GET_CRTC_CRC32_V2;

    (void)fd;
    va_start(args, request);
    if (v2) {
        reply = va_arg(args, struct drm_nvidia_get_crtc_crc32_v2_params *);
        id = reply->crtc_id;
    } else if (request == DRM_IOCTL_NVIDIA_GET_CRTC_CRC32) {
        id = va_arg(args, struct drm_nvidia_get_crtc_crc32_params *)->crtc_id;
    } else if (request == DRM_IOCTL_MODE_GETCRTC) {
        struct drm_mode_crtc *crtc = va_arg(args, struct drm_mode_crtc *);
        if (crtc->crtc_id != CRTC_ID)
            abort();
        crtc->mode_valid = 0;
        va_end(args);
        return 0;
    } else {
        abort();
    }
    va_end(args);
    if (id != 0 && id != CRTC_ID)
        abort();
    errno = id ? valid_errors[v2] : missing_errors[v2];
    if (errno)
        return -1;
    if (reply)
        memset(&reply->crc32, 0, sizeof(reply->crc32));
    return 0;
}

int main(int argc, char **argv)
{
    struct smoke_result result = { .dev_info = 1, .gpu_id_known = 1, .first_crtc_id = CRTC_ID };
    if (argc != 6)
        return 2;
    result.gpu_id = atoi(argv[1]);
    for (int i = 0; i < 2; i++) {
        valid_errors[i] = atoi(argv[2 + i]);
        missing_errors[i] = atoi(argv[4 + i]);
    }
    return check_crtc_crc32(-1, &result) ? 0 : 1;
}
"""


def _run_probe_unchecked(
    probe: Path,
    args: tuple[str, ...],
    case_name: str,
    *,
    cwd: str,
    timeout: float = 15,
    capture_output: bool = False,
    text: bool = False,
) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(
            [str(probe), *args],
            cwd=cwd,
            timeout=timeout,
            capture_output=capture_output,
            text=text,
        )
    except subprocess.TimeoutExpired as exc:
        raise AssertionError(f"{case_name} probe timed out after {timeout}s") from exc


class DesktopCrcTests(unittest.TestCase):
    def test_unchecked_probe_timeout_names_case_and_budget(self):
        with mock.patch.object(
            subprocess, "run", side_effect=subprocess.TimeoutExpired(["probe"], 15)
        ):
            with self.assertRaisesRegex(AssertionError, r"desktop_crc\[demo\] probe timed out after 15s"):
                _run_probe_unchecked(Path("probe"), ("1",), "desktop_crc[demo]", cwd=".")

    def test_crc_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "crc-test"
            subprocess.run(
                [*cc_cmd(), "-x", "c", "-", "-o", str(binary)],
                cwd=ROOT, input=FIXTURE, text=True, check=True,
            )
            unavailable = (errno.ENODEV, errno.ENODEV)
            missing = (errno.ENOENT, errno.ENOENT)
            cases = [
                ("virtual CRTC without notifier", 0, unavailable, missing, 0),
                ("v1 returns CRC on virtual CRTC", 0, (0, errno.ENODEV), missing, 1),
                ("v2 returns CRC on virtual CRTC", 0, (errno.ENODEV, 0), missing, 1),
                ("v1 ignores missing CRTC", 0, unavailable, (errno.ENODEV, errno.ENOENT), 1),
                ("v2 ignores missing CRTC", 0, unavailable, (errno.ENOENT, errno.ENODEV), 1),
                ("nonzero GPU ID", 1, unavailable, missing, 0),
                ("existing unsupported response", 1, (errno.EOPNOTSUPP, 0), missing, 1),
            ]
            for name, gpu, valid_errors, missing_errors, expected in cases:
                with self.subTest(name=name):
                    args = tuple(map(str, (gpu, *valid_errors, *missing_errors)))
                    result = _run_probe_unchecked(binary, args, f"desktop_crc[{name}]", cwd=tmp)
                    self.assertEqual(result.returncode, expected)

    def test_c_contract_fixtures(self):
        """Compile and run tests/desktop_drm_crc_contract.c and tests/vm/desktop_drm_flip_event.c."""
        with tempfile.TemporaryDirectory() as tmp:
            for rel in ("tests/desktop_drm_crc_contract.c", "tests/vm/desktop_drm_flip_event.c"):
                with self.subTest(fixture=rel):
                    exe = Path(tmp) / Path(rel).stem
                    subprocess.run(
                        [*cc_cmd(), "-Wall", "-Wextra", "-Werror", str(ROOT / rel), "-o", str(exe)],
                        cwd=ROOT, check=True,
                    )
                    run_probe(exe, Path(rel).stem, cwd=tmp)

    def test_non_drm_device_refused_and_smoke_evaluate(self):
        """Non-DRM char/regular files are refused before open() with JSON output, and smoke_evaluate() handles all outcomes."""
        with tempfile.TemporaryDirectory() as tmp:
            smoke_exe = Path(tmp) / "desktop-drm-smoke"
            subprocess.run(
                [*cc_cmd(), "-O0", "-Wall", "-Wextra", "-Werror",
                 str(ROOT / "tools/desktop_drm_smoke.c"), "-o", str(smoke_exe)],
                cwd=ROOT, check=True,
            )
            # /dev/null is char major 1, not DRM major 226 -> refused before open() with JSON
            cp = _run_probe_unchecked(
                smoke_exe,
                ("--card", "/dev/null"),
                "desktop_drm_smoke[/dev/null]",
                cwd=tmp,
                capture_output=True,
                text=True,
            )
            self.assertEqual(cp.returncode, 1)
            self.assertIn("not a DRM character device", cp.stderr)
            self.assertIn('"nvkms_skipped": false', cp.stdout)
            self.assertIn('"driver_name": "unknown"', cp.stdout)

            # Evaluate all combinations via smoke_evaluate()
            eval_src = r"""
#define main desktop_smoke_main
#include "tools/desktop_drm_smoke.c"
#undef main
#include <assert.h>
int main(void) {
    struct smoke_result r;
    int passed = -1, drm_passed = -1;
    memset(&r, 0, sizeof(r));
    r.open_drm = r.version = r.client_caps = r.resources = r.connector = 1;
    r.dumb_fb = r.dev_info = r.dmabuf_fence_supported = r.gem_nvkms = 1;
    r.prime_dmabuf = r.gem_usermem = r.semsurf_sync = r.dpy_conn_roundtrip = 1;
    r.crtc_crc32 = r.unique_id = r.gem_export_dmabuf = r.atomic_modeset_vblank = 1;
    /* All DRM passed + NVKMS skipped -> exit 3 */
    r.nvkms_skipped = 1;
    assert(smoke_evaluate(&r, &passed, &drm_passed) == SMOKE_EXIT_DRM_ONLY);
    assert(drm_passed == 1 && passed == 0);
    /* All DRM + NVKMS passed -> exit 0 */
    r.nvkms_skipped = 0;
    r.drm_permissions = 1;
    r.modeset_ioctl = 1;
    assert(smoke_evaluate(&r, &passed, &drm_passed) == 0);
    assert(drm_passed == 1 && passed == 1);
    /* Any DRM failure -> exit 1 even when nvkms_skipped == 1 */
    r.nvkms_skipped = 1;
    r.crtc_crc32 = 0;
    assert(smoke_evaluate(&r, &passed, &drm_passed) == 1);
    assert(drm_passed == 0 && passed == 0);
    return 0;
}
"""
            eval_exe = Path(tmp) / "eval-test"
            subprocess.run([*cc_cmd(), "-x", "c", "-", "-o", str(eval_exe)], cwd=ROOT, input=eval_src, text=True, check=True)
            run_probe(eval_exe, "smoke_evaluate", cwd=tmp)


if __name__ == "__main__":
    unittest.main()
