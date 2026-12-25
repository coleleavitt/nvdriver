#!/usr/bin/env python3
"""Compiled-C tests of the 620 explicit-sync ioctls of nvidia_rs_drm.c (0x1d and 0x1e).

The helper and both handlers are taken from the driver source and run against stubs that count references. The
validators only record their arguments: the order of the checks is tested in src/nvidia/src/drm/mod.rs.
"""

import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(Path(__file__).resolve().parent)]
from check_drm_ioctl_abi import extract_rs_drm_uapi_section, rs_drm_table_suffixes  # noqa: E402
from test_drm_master_lifecycle import DRM_SOURCE, cc_cmd, extract_function, run_probe  # noqa: E402

FUNCTIONS = (
    "static int nv_rs_create_sync_file_fd(",
    "static int nv_rs_ioctl_semsurf_export_to_syncobj_point(",
    "static int nv_rs_ioctl_syncobj_get_syncfd(",
)

STUBS = r"""
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <sys/ioctl.h>

typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
typedef int32_t s32;

#define DRM_COMMAND_BASE 0x40
#define DRM_IO(nr) _IO('d', nr)
#define DRM_IOW(nr, type) _IOW('d', nr, type)
#define DRM_IOWR(nr, type) _IOWR('d', nr, type)
"""

HARNESS = r"""
_Static_assert(DRM_IOCTL_NVIDIA_SEMSURF_EXPORT_TO_SYNCOBJ_POINT == 0x4018645d, "0x1d");
_Static_assert(DRM_IOCTL_NVIDIA_SYNCOBJ_GET_SYNCFD == 0xc010645e, "0x1e");
#define AT(s, field, off) _Static_assert(offsetof(struct s, field) == (off), #field)
AT(drm_nvidia_semsurf_export_to_syncobj_point_params, fence_context_handle, 0);
AT(drm_nvidia_semsurf_export_to_syncobj_point_params, syncobj_handle, 4);
AT(drm_nvidia_semsurf_export_to_syncobj_point_params, wait_value, 8);
AT(drm_nvidia_semsurf_export_to_syncobj_point_params, syncobj_point, 16);
AT(drm_nvidia_syncobj_get_syncfd_params, syncobj_handle, 0);
AT(drm_nvidia_syncobj_get_syncfd_params, fd, 4);
AT(drm_nvidia_syncobj_get_syncfd_params, syncobj_point, 8);
_Static_assert((__typeof__(((struct drm_nvidia_syncobj_get_syncfd_params *)0)->fd))-1 < 0, "fd is signed");

struct drm_device { int unused; };
struct drm_file { int unused; };
struct drm_gem_object { int refs; };
struct drm_syncobj { int refs; };
struct dma_fence { int refs; };
struct dma_fence_chain { int unused; };
struct file { int unused; };
struct sync_file { struct file *file; };
struct nv_rs_drm_device { struct drm_device drm; void *kms_dev; };
struct nv_rs_gem_object { struct drm_gem_object base; int kind; };

#define IS_ERR(p) ((uintptr_t)(p) >= (uintptr_t)-4095)
#define PTR_ERR(p) ((int)(intptr_t)(p))
#define ERR_PTR(e) ((void *)(intptr_t)(e))
#define to_nv_drm_dev(d) ((struct nv_rs_drm_device *)(d))
#define to_nv_gem(o) ((struct nv_rs_gem_object *)(o))
enum { CTX_HANDLE = 11, SYNCOBJ_HANDLE = 22, FREE_FD = 33, NO_FD = -7 };

static struct nv_rs_drm_device dev;
static struct drm_file filp;
static struct nv_rs_gem_object ctx;
static struct drm_syncobj syncobj;
static struct dma_fence fence, stub;
static struct dma_fence_chain chain;
static struct file file;
static bool modeset;

/* What the stubs return. */
static struct {
	bool gone, no_ctx, no_syncobj, no_chain, no_fd, no_sync_file, null_fence;
	int validate, fence_err, find_err;
} in;

/* What the handlers did. */
static struct {
	int entered, chains, validated, fences, points, fds_open, installed;
	u8 kms, found;
	u32 type, timeout_ms;
	u64 wait_value, point, find_point;
	struct dma_fence *in_file;
} seen;

static bool drm_dev_enter(struct drm_device *d, int *idx)
{
	assert(d == &dev.drm);
	*idx = 5;
	seen.entered += !in.gone;
	return !in.gone;
}
static void drm_dev_exit(int idx) { assert(idx == 5); seen.entered--; }

static struct drm_gem_object *drm_gem_object_lookup(struct drm_file *f, u32 handle)
{
	assert(f == &filp && handle == CTX_HANDLE);
	if (in.no_ctx)
		return NULL;
	ctx.base.refs++;
	return &ctx.base;
}
static void drm_gem_object_put(struct drm_gem_object *o) { assert(o == &ctx.base); o->refs--; }

static struct drm_syncobj *drm_syncobj_find(struct drm_file *f, u32 handle)
{
	assert(f == &filp && handle == SYNCOBJ_HANDLE);
	if (in.no_syncobj)
		return NULL;
	syncobj.refs++;
	return &syncobj;
}
static void drm_syncobj_put(struct drm_syncobj *s) { assert(s == &syncobj); s->refs--; }

static int nv_rs_drm_validate_semsurf_export_to_syncobj_point(u8 kms, u32 type, u8 found)
{
	seen.validated++;
	seen.kms = kms;
	seen.type = type;
	seen.found = found;
	return in.validate;
}
static int nv_rs_drm_validate_syncobj_get_syncfd(u8 kms, u8 found)
{
	return nv_rs_drm_validate_semsurf_export_to_syncobj_point(kms, 0, found);
}

static struct dma_fence_chain *dma_fence_chain_alloc(void)
{
	if (in.no_chain)
		return NULL;
	seen.chains++;
	return &chain;
}
static void dma_fence_chain_free(struct dma_fence_chain *c) { assert(c == &chain); seen.chains--; }

static struct dma_fence *nv_rs_create_semsurf_fence(struct nv_rs_gem_object *c, u64 wait_value, u32 timeout_ms)
{
	assert(c == &ctx);
	seen.fences++;
	seen.wait_value = wait_value;
	seen.timeout_ms = timeout_ms;
	if (in.fence_err)
		return ERR_PTR(in.fence_err);
	fence.refs++;
	return &fence;
}
static void dma_fence_put(struct dma_fence *f) { assert(f == &fence || f == &stub); f->refs--; }
static struct dma_fence *dma_fence_get_stub(void) { stub.refs++; return &stub; }

/* The kernel takes over the chain and its own reference to the fence. */
static void drm_syncobj_add_point(struct drm_syncobj *s, struct dma_fence_chain *c, struct dma_fence *f, u64 point)
{
	assert(s == &syncobj && c == &chain && f == &fence);
	seen.chains--;
	seen.points++;
	seen.point = point;
}
static int drm_syncobj_find_fence(struct drm_file *f, u32 handle, u64 point, u64 flags, struct dma_fence **out)
{
	assert(f == &filp && handle == SYNCOBJ_HANDLE && flags == 0);
	seen.find_point = point;
	if (in.find_err)
		return in.find_err;
	*out = NULL;
	if (!in.null_fence) {
		fence.refs++;
		*out = &fence;
	}
	return 0;
}

static int get_unused_fd_flags(int flags)
{
	assert(flags == O_CLOEXEC);
	if (in.no_fd)
		return -EMFILE;
	seen.fds_open++;
	return FREE_FD;
}
static void put_unused_fd(int fd) { assert(fd == FREE_FD); seen.fds_open--; }
static struct sync_file *sync_file_create(struct dma_fence *f)
{
	static struct sync_file sf = { &file };

	assert(f && f->refs == 1);
	if (in.no_sync_file)
		return NULL;
	seen.in_file = f;
	return &sf;
}
static void fd_install(int fd, struct file *f)
{
	assert(fd == FREE_FD && f == &file);
	seen.fds_open--;
	seen.installed++;
}

@DRIVER@

static void reset(void)
{
	memset(&in, 0, sizeof(in));
	memset(&seen, 0, sizeof(seen));
	modeset = true;
	dev.kms_dev = &dev;
	ctx.kind = 3;
}
static void balanced(void)
{
	assert(seen.entered == 0 && seen.chains == 0 && seen.fds_open == 0);
	assert(ctx.base.refs == 0 && syncobj.refs == 0 && fence.refs == 0 && stub.refs == 0);
}

static int export(u64 point)
{
	struct drm_nvidia_semsurf_export_to_syncobj_point_params p = {
		CTX_HANDLE, SYNCOBJ_HANDLE, 0x123456789abcULL, point,
	};
	int ret = nv_rs_ioctl_semsurf_export_to_syncobj_point(&dev.drm, &p, &filp);

	balanced();
	return ret;
}

static void test_export(void)
{
	static const struct { bool no_ctx, no_syncobj, modeset_off, no_kms; int kind; u32 type; } args[] = {
		{ .kind = 3, .type = 3 },
		{ .kind = 0, .type = 0 },
		{ .kind = 4, .type = 4 },
		{ .no_ctx = true, .type = NV_GEM_OBJECT_UNKNOWN },
		{ .no_syncobj = true, .kind = 3, .type = 3 },
		{ .no_ctx = true, .no_syncobj = true, .type = NV_GEM_OBJECT_UNKNOWN },
		{ .modeset_off = true, .kind = 3, .type = 3 },
		{ .no_kms = true, .kind = 3, .type = 3 },
	};

	reset();
	in.gone = true;
	assert(export(7) == -ENODEV && seen.validated == 0);

	for (size_t i = 0; i < sizeof(args) / sizeof(args[0]); i++) {
		reset();
		in.no_ctx = args[i].no_ctx;
		in.no_syncobj = args[i].no_syncobj;
		in.validate = -ERANGE;
		modeset = !args[i].modeset_off;
		if (args[i].no_kms)
			dev.kms_dev = NULL;
		ctx.kind = args[i].kind;
		assert(export(7) == -ERANGE && seen.validated == 1);
		assert(seen.kms == !(args[i].modeset_off || args[i].no_kms));
		assert(seen.type == args[i].type && seen.found == !args[i].no_syncobj);
		assert(seen.fences == 0 && seen.points == 0);
	}

	reset();
	in.no_chain = true;
	assert(export(7) == -ENOMEM && seen.fences == 0 && seen.points == 0);

	reset();
	in.fence_err = -EAGAIN;
	assert(export(7) == -EAGAIN && seen.fences == 1 && seen.points == 0);

	for (u64 point = 0; point <= 7; point += 7) {
		reset();
		assert(export(point) == 0 && seen.points == 1 && seen.point == point);
		assert(seen.wait_value == 0x123456789abcULL && seen.timeout_ms == 5000);
	}
}

/* The fd is written on success only. */
static int get_syncfd(void)
{
	struct drm_nvidia_syncobj_get_syncfd_params p = { SYNCOBJ_HANDLE, NO_FD, 9 };
	int ret = nv_rs_ioctl_syncobj_get_syncfd(&dev.drm, &p, &filp);

	balanced();
	assert(p.fd == (ret ? NO_FD : FREE_FD) && seen.installed == !ret);
	return ret;
}

static void test_get_syncfd(void)
{
	reset();
	in.gone = true;
	assert(get_syncfd() == -ENODEV && seen.validated == 0);

	for (int i = 0; i < 3; i++) {
		reset();
		in.no_syncobj = i == 0;
		modeset = i != 1;
		if (i == 2)
			dev.kms_dev = NULL;
		in.validate = -ERANGE;
		assert(get_syncfd() == -ERANGE && seen.validated == 1);
		assert(seen.kms == (i == 0) && seen.found == (i != 0) && seen.find_point == 0);
	}

	reset();
	in.find_err = -EINVAL;
	assert(get_syncfd() == -EINVAL && seen.find_point == 9);

	reset();
	in.no_fd = true;
	assert(get_syncfd() == -EMFILE);

	reset();
	in.no_sync_file = true;
	assert(get_syncfd() == -ENOMEM);

	reset();
	assert(get_syncfd() == 0 && seen.in_file == &fence);

	reset();
	in.null_fence = true;
	assert(get_syncfd() == 0 && seen.in_file == &stub);
}

int main(void)
{
	test_export();
	test_get_syncfd();
	return 0;
}
"""


class DrmSyncobjIoctlTest(unittest.TestCase):
    def test_abi_check_counts_only_compiled_registrations(self) -> None:
        source = DRM_SOURCE.read_text(encoding="utf-8")
        entry = re.search(r"DRM_IOCTL_DEF_DRV\(\s*NVIDIA_SYNCOBJ_GET_SYNCFD,[^)]*\)", source)
        registered = rs_drm_table_suffixes(source, tuple(cc_cmd()))
        self.assertIn("SYNCOBJ_GET_SYNCFD", registered)
        for template in ("/* {} */", "\n#if 0\n{}\n#endif\n", "\n#ifdef NV_RS_NOT_SET\n{}\n#endif\n"):
            off = source.replace(entry[0], template.format(entry[0]))
            with self.subTest(template=template):
                self.assertEqual(registered - rs_drm_table_suffixes(off, tuple(cc_cmd())), {"SYNCOBJ_GET_SYNCFD"})

    def test_handlers(self) -> None:
        source = DRM_SOURCE.read_text(encoding="utf-8")
        timeout = re.search(r"^#define NV_RS_SEMSURF_FENCE_MAX_TIMEOUT_MS .*$", source, re.M).group(0)
        driver = "\n".join([timeout] + [extract_function(source, name) for name in FUNCTIONS])
        code = STUBS + extract_rs_drm_uapi_section(source) + HARNESS.replace("@DRIVER@", driver)
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "syncobj_ioctls"
            Path(tmp, "test.c").write_text(code, encoding="utf-8")
            build = [*cc_cmd(), "-std=gnu11", "-Wall", "-Wextra", "-Werror", "-Wno-unused-parameter"]
            subprocess.run([*build, str(Path(tmp, "test.c")), "-o", str(binary)], check=True, timeout=60)
            run_probe(binary, "drm_syncobj_ioctls", timeout=60)


if __name__ == "__main__":
    unittest.main()
