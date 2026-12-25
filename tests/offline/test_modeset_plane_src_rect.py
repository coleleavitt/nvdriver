#!/usr/bin/env python3
"""Compiled-C regression tests for primary-plane source crop programming (#1742).

Verifies:
1. nvdisp_win_resolve_src_rect() resolves a cropped sub-rectangle (e.g. right half
   of a 3840x1080 shared framebuffer: src_x=1920, src_y=0, src_w=1920, src_h=1080)
   to exact NVC37E..NVCC7E SET_POINT_IN(0) and SET_CROPPED_SIZE_IN / SET_SIZE_OUT words.
2. Zeroed src_w/src_h falls back to the full framebuffer dimensions.
3. Out-of-bounds or oversized source rectangles are rejected with -EINVAL.
4. nv_rs_plane_atomic_check() rejects fractional 16.16 primary-plane source rects
   and out-of-range coordinates, while accepting integer cropped rects.
5. kms_hw_commit_head() pushes NVDISP_WIN_SET_POINT_IN0, NVDISP_WIN_SET_CROPPED_SIZE_IN,
   and NVDISP_WIN_SET_SIZE_OUT with crop_xy / crop_wh rather than full fb_width/fb_height.
"""

from pathlib import Path
import os
import shlex
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
MODESET_SOURCE = ROOT / "kernel-open/nvidia-modeset/nvidia_rs_modeset.c"
DRM_SOURCE = ROOT / "kernel-open/nvidia-drm/nvidia_rs_drm.c"


def extract_function(source: str, signature_prefix: str) -> str:
    """Extract a complete C function definition starting with signature_prefix."""
    pos = 0
    while True:
        start = source.index(signature_prefix, pos)
        open_paren = source.index("(", start)
        depth = 0
        close_paren = -1
        for i in range(open_paren, len(source)):
            ch = source[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    close_paren = i
                    break
        if close_paren < 0:
            raise ValueError(f"Unmatched '(' in {signature_prefix}")
        after = source[close_paren + 1 :].lstrip()
        if after.startswith("{"):
            end = source.index("\n}\n", close_paren) + 3
            return source[start:end]
        pos = close_paren + 1


def cc_cmd() -> list[str]:
    return shlex.split(os.environ.get("CC", "cc")) or ["cc"]


HARNESS_PREFIX = r"""
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

typedef uint32_t u32;
typedef int32_t s32;
typedef uint64_t u64;

struct nv_rs_kms_head_commit {
    u32 fb_width;
    u32 fb_height;
    u32 src_x;
    u32 src_y;
    u32 src_w;
    u32 src_h;
};

enum drm_plane_type {
    DRM_PLANE_TYPE_OVERLAY = 0,
    DRM_PLANE_TYPE_PRIMARY = 1,
    DRM_PLANE_TYPE_CURSOR = 2,
};

#define DRM_PLANE_NO_SCALING (1 << 16)

struct drm_framebuffer { u32 width, height; };
enum nv_rs_gem_kind { NV_RS_GEM_NVKMS = 0 };
struct nv_rs_gem_object { enum nv_rs_gem_kind kind; };
struct nv_rs_drm_fb { struct drm_framebuffer base; struct nv_rs_gem_object *nv_gem; bool has_unscannable_import; };
static inline struct nv_rs_drm_fb *to_nv_fb(struct drm_framebuffer *fb) {
    return (struct nv_rs_drm_fb *)fb;
}
struct drm_crtc { int id; };
struct drm_crtc_state { int dummy; };
struct drm_device;
struct drm_plane { enum drm_plane_type type; struct drm_device *dev; };
#define to_nv_drm_dev(dev) (dev)
#define nv_rs_has_window(nv_dev) ((void)(nv_dev), true)
struct drm_plane_state {
    struct drm_crtc *crtc;
    struct drm_framebuffer *fb;
    u32 src_x, src_y, src_w, src_h;
    s32 crtc_x, crtc_y;
    u32 crtc_w, crtc_h;
};
typedef struct drm_atomic_state {
    struct drm_plane_state *ps;
    struct drm_crtc_state *cs;
} nv_rs_drm_atomic_state_t;

static struct drm_plane_state *drm_atomic_get_new_plane_state(
    nv_rs_drm_atomic_state_t *s, struct drm_plane *p) {
    (void)p;
    return s->ps;
}
static struct drm_crtc_state *drm_atomic_get_new_crtc_state(
    nv_rs_drm_atomic_state_t *s, struct drm_crtc *c) {
    (void)c;
    return s->cs;
}
static int drm_atomic_helper_check_plane_state(struct drm_plane_state *ps,
                                               const struct drm_crtc_state *cs,
                                               int min_scale, int max_scale,
                                               bool can_position,
                                               bool can_update_disabled) {
    (void)ps; (void)cs; (void)min_scale; (void)max_scale;
    (void)can_position; (void)can_update_disabled;
    return 0;
}
"""

HARNESS_MAIN = r"""
int main(void) {
    u32 point_in = 0, crop_wh = 0;

    /* 1. Dual-monitor shared 3840x1080 FB: right half (1920, 0, 1920, 1080). */
    struct nv_rs_kms_head_commit c = {
        .fb_width = 3840, .fb_height = 1080,
        .src_x = 1920, .src_y = 0, .src_w = 1920, .src_h = 1080,
    };
    assert(nvdisp_win_resolve_src_rect(&c, &point_in, &crop_wh) == 0);
    assert(point_in == ((0U << 16) | 1920U));
    assert(crop_wh == ((1080U << 16) | 1920U));

    /* 2. Non-zero Y crop (e.g. vertical dual-monitor). */
    c = (struct nv_rs_kms_head_commit){
        .fb_width = 1920, .fb_height = 2160,
        .src_x = 0, .src_y = 1080, .src_w = 1920, .src_h = 1080,
    };
    assert(nvdisp_win_resolve_src_rect(&c, &point_in, &crop_wh) == 0);
    assert(point_in == ((1080U << 16) | 0U));
    assert(crop_wh == ((1080U << 16) | 1920U));

    /* 3. Zeroed src_w/src_h falls back to full framebuffer. */
    c = (struct nv_rs_kms_head_commit){ .fb_width = 2560, .fb_height = 1440 };
    assert(nvdisp_win_resolve_src_rect(&c, &point_in, &crop_wh) == 0);
    assert(point_in == 0U);
    assert(crop_wh == ((1440U << 16) | 2560U));

    /* 4. Out-of-bounds crop is rejected with -EINVAL. */
    c = (struct nv_rs_kms_head_commit){
        .fb_width = 3840, .fb_height = 1080,
        .src_x = 1921, .src_y = 0, .src_w = 1920, .src_h = 1080,
    };
    assert(nvdisp_win_resolve_src_rect(&c, &point_in, &crop_wh) == -EINVAL);

    c = (struct nv_rs_kms_head_commit){
        .fb_width = 1920, .fb_height = 1080,
        .src_x = 0, .src_y = 1, .src_w = 1920, .src_h = 1080,
    };
    assert(nvdisp_win_resolve_src_rect(&c, &point_in, &crop_wh) == -EINVAL);

    /* 5. nv_rs_plane_atomic_check: integer cropped primary plane passes. */
    struct drm_crtc crtc = { 0 };
    struct drm_crtc_state cs = { 0 };
    struct nv_rs_drm_fb fb = { .base = { 3840, 1080 }, .has_unscannable_import = false };
    struct drm_plane primary = { .type = DRM_PLANE_TYPE_PRIMARY };
    struct drm_plane_state ps = {
        .crtc = &crtc, .fb = &fb.base,
        .src_x = 1920U << 16, .src_y = 0U,
        .src_w = 1920U << 16, .src_h = 1080U << 16,
        .crtc_w = 1920U, .crtc_h = 1080U,
    };
    nv_rs_drm_atomic_state_t st = { .ps = &ps, .cs = &cs };
    assert(nv_rs_plane_atomic_check(&primary, &st) == 0);

    /* Fractional src_x is rejected. */
    ps.src_x = (1920U << 16) | 0x8000U;
    assert(nv_rs_plane_atomic_check(&primary, &st) == -EINVAL);

    /* Width > 0x7fff is rejected. */
    ps.src_x = 0;
    ps.src_w = 0x8000U << 16;
    assert(nv_rs_plane_atomic_check(&primary, &st) == -EINVAL);
    return 0;
}
"""


class TestModesetPlaneSrcRect(unittest.TestCase):
    def test_compiled_src_rect_resolution_and_atomic_check(self) -> None:
        modeset_src = MODESET_SOURCE.read_text(encoding="utf-8")
        drm_src = DRM_SOURCE.read_text(encoding="utf-8")
        funcs = "\n".join(
            [
                extract_function(modeset_src, "static int nvdisp_win_resolve_src_rect("),
                extract_function(drm_src, "static int nv_rs_plane_atomic_check("),
            ]
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            src_path = Path(tmpdir) / "test_src_rect.c"
            bin_path = Path(tmpdir) / "test_src_rect"
            src_path.write_text(
                HARNESS_PREFIX + "\n" + funcs + "\n" + HARNESS_MAIN,
                encoding="utf-8",
            )
            compile_res = subprocess.run(
                [*cc_cmd(), "-Wall", "-Wextra", "-Werror", str(src_path), "-o", str(bin_path)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                compile_res.returncode,
                0,
                f"compile failed:\nSTDOUT:\n{compile_res.stdout}\nSTDERR:\n{compile_res.stderr}",
            )
            run_res = subprocess.run([str(bin_path)], capture_output=True, text=True)
            self.assertEqual(
                run_res.returncode,
                0,
                f"test binary failed:\nSTDOUT:\n{run_res.stdout}\nSTDERR:\n{run_res.stderr}",
            )

    def test_window_channel_programs_point_in_and_cropped_size(self) -> None:
        modeset_src = MODESET_SOURCE.read_text(encoding="utf-8")
        self.assertRegex(modeset_src, r"#define\s+NVDISP_WIN_SET_POINT_IN0\s+0x0290U")
        body = extract_function(modeset_src, "static int kms_hw_commit_head(")
        self.assertIn("NVDISP_WIN_SET_POINT_IN0, crop_xy", body)
        self.assertIn("NVDISP_WIN_SET_CROPPED_SIZE_IN, crop_wh", body)
        self.assertIn("NVDISP_WIN_SET_SIZE_OUT, crop_wh", body)
        self.assertNotIn("NVDISP_WIN_SET_CROPPED_SIZE_IN, wh", body)
        self.assertNotIn("NVDISP_WIN_SET_SIZE_OUT, wh", body)

        drm_src = DRM_SOURCE.read_text(encoding="utf-8")
        self.assertIn("commit.src_x = ps->src_x >> 16;", drm_src)
        self.assertIn("commit.src_y = ps->src_y >> 16;", drm_src)
        self.assertIn("commit.src_w = ps->src_w >> 16;", drm_src)
        self.assertIn("commit.src_h = ps->src_h >> 16;", drm_src)


if __name__ == "__main__":
    unittest.main()
