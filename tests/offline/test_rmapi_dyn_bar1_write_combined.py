"""Runs the driver's own functions that register a dynamic BAR1 mapping as write-combined and free it again."""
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


SOURCE = Path(__file__).resolve().parents[2] / "kernel-open/nvidia/rmapi_node.c"

FIXTURE = r"""
#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
typedef uint32_t u32;
typedef uint64_t u64;
struct kref { int refs; };
struct nv_rs_io_scatter_seg { u64 io_phys, io_bytes, end_off; };
struct nv_rs_io_scatter { u32 count, pad; struct nv_rs_io_scatter_seg segs[3]; };
struct nv_rs_dyn_bar1_map { struct kref refcount; bool wc_registered; struct nv_rs_io_scatter *sc; };
#define container_of(ptr, type, member) ((type *)((char *)(ptr) - offsetof(type, member)))
#define pr_warn_ratelimited(...) (warnings++)
#define kvfree free
#define kfree free

static unsigned int warnings, live, calls, fail_at;
static u64 ranges[3][2];

static int arch_io_reserve_memtype_wc(u64 start, u64 size)
{
    if (++calls == fail_at)
        return -16;
    ranges[live][0] = start;
    ranges[live++][1] = size;
    return 0;
}
/* Like the kernel, this frees only an exact start and size. */
static void arch_io_free_memtype_wc(u64 start, u64 size)
{
    for (unsigned int i = 0; i < live; i++)
        if (ranges[i][0] == start && ranges[i][1] == size) {
            live--;
            ranges[i][0] = ranges[live][0];
            ranges[i][1] = ranges[live][1];
            return;
        }
    assert(!"freed a range that is not registered");
}
@FUNCTIONS@
static struct nv_rs_dyn_bar1_map *map_of_three(void)
{
    struct nv_rs_dyn_bar1_map *map = calloc(1, sizeof(*map));

    map->sc = calloc(1, sizeof(*map->sc));
    *map->sc = (struct nv_rs_io_scatter){ .count = 3, .segs = {
        { 0xfcc0000000, 0x1000, 0x1000 }, { 0xfcc0200000, 0x200000, 0x201000 }, { 0xfcc0010000, 0x10000, 0x211000 } } };
    return map;
}
int main(void)
{
    struct nv_rs_dyn_bar1_map *map = map_of_three();

    /* Every segment is registered with its own start and size, and freed with the mapping. */
    map->wc_registered = nv_rs_dyn_bar1_register_wc(map->sc);
    assert(map->wc_registered && live == 3 && warnings == 0);
    assert(ranges[1][0] == 0xfcc0200000 && ranges[1][1] == 0x200000);
    nv_rs_dyn_bar1_free(&map->refcount);
    assert(live == 0);

    /* A refused segment leaves nothing registered, is reported, and is not freed later. */
    for (unsigned int n = 1; n <= 3; n++) {
        map = map_of_three();
        warnings = calls = 0;
        fail_at = n;
        map->wc_registered = nv_rs_dyn_bar1_register_wc(map->sc);
        assert(!map->wc_registered && live == 0 && warnings == 1);
        nv_rs_dyn_bar1_free(&map->refcount);
    }
    return 0;
}
"""


def function(name):
    return re.search(rf"(?m)^static (?:bool|void) {name}\([^;\n]*\)\n\{{[\s\S]*?\n\}}", SOURCE.read_text()).group()


class DynBar1WriteCombined(unittest.TestCase):
    def test_registration_follows_the_mapping(self):
        code = "\n".join(map(function, ("nv_rs_dyn_bar1_register_wc", "nv_rs_dyn_bar1_free")))
        with tempfile.TemporaryDirectory() as directory:
            program = Path(directory) / "fixture"
            source = program.with_suffix(".c")
            source.write_text(FIXTURE.replace("@FUNCTIONS@", code))
            subprocess.run([*cc_cmd(), "-std=c11", "-Wall", "-Wextra", "-Werror",
                            "-fsanitize=address,undefined", source, "-o", program], check=True)
            run_probe(program, "rmapi_dyn_bar1_write_combined", timeout=60)

    def test_a_new_mapping_is_registered(self):
        body = SOURCE.read_text().split("u32 nv_rs_rmapi_os_map_video_dyn(u32 gpu_id", 2)[-1].split("\n}\n", 1)[0]
        self.assertIn("map->wc_registered = nv_rs_dyn_bar1_register_wc(sc);", body)


if __name__ == "__main__":
    unittest.main()
