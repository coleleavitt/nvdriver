"""nv_rs_rmapi_pause_user_mappings (rmapi_node.c): user BAR mappings wait during a pause and come back after it."""
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_drm_master_lifecycle import cc_cmd  # noqa: E402

SOURCE = Path(__file__).resolve().parents[2] / "kernel-open/nvidia/rmapi_node.c"
PRELUDE = r"""
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>
typedef uint8_t u8; typedef uint32_t u32; typedef uint64_t u64; typedef long long loff_t; typedef int vm_fault_t;
#define PAGE_SHIFT 12
#define NV_RS_RMAPI_MAX_GPUS 2
#define VM_FAULT_SIGBUS 2
#define VM_FAULT_NOPAGE 256
#define READ_ONCE(x) (x)
#define WRITE_ONCE(x, v) ((x) = (v))
#define mutex_lock(l) assert((*(l))++ == 0)
#define mutex_unlock(l) assert(--(*(l)) == 0)
#define spin_lock_irqsave(l, f) ((void)((f) = 0), mutex_lock(l))
#define spin_unlock_irqrestore(l, f) ((void)(f), mutex_unlock(l))
#define list_for_each_entry(p, head, member) for ((p) = *(head); (p); (p) = (p)->next)
struct address_space { int id; };
struct file { void *private_data; struct address_space *f_mapping; int refs; };
struct vm_area_struct { struct file *vm_file; void *vm_private_data; int vm_page_prot; };
struct vm_fault { struct vm_area_struct *vma; unsigned long pgoff, address; };
struct nv_rs_io_scatter { u32 count; struct { u64 io_phys, io_bytes, end_off; } segs[2]; };
struct nv_rs_file_map_record { bool is_io; u64 io_phys, io_bytes; void *alloc_ptr; };
struct nv_rs_rmapi_file { struct nv_rs_rmapi_file *next; u64 owner; int gpu; unsigned generation;
    unsigned long io_pgoff; struct file *file; };
struct nv_rs_dyn_bar1_map { struct nv_rs_dyn_bar1_map *next; struct file *file; int minor; unsigned generation;
    unsigned long pgoff; u64 total_bytes; bool revoked; struct nv_rs_io_scatter *sc; };
static int nv_rs_rmapi_io_lock, nv_rs_rmapi_alloc_lock, nv_rs_rmapi_gpu_dev_lock, nv_rs_dyn_bar1_lock,
    nv_rs_dyn_bar1_revoke_lock;
static struct nv_rs_rmapi_file *nv_rs_rmapi_io_files;
static struct nv_rs_dyn_bar1_map *nv_rs_dyn_bar1_maps;
static u8 nv_rs_rmapi_io_paused[NV_RS_RMAPI_MAX_GPUS];
#define NV_RS_IO_PAUSED 1
#define NV_RS_IO_GONE 2
static struct { bool live; u32 gpu_id; } nv_rs_rmapi_gpu_nodes[NV_RS_RMAPI_MAX_GPUS] = {{true, 0x100}, {true, 0x200}};
static struct nv_rs_file_map_record record;
static u64 inserted; static int zaps; static loff_t zapped_at[4], zapped_len[4];
static bool nv_rs_file_map_get(u64 owner, struct nv_rs_file_map_record *out) { (void)owner; *out = record; return true; }
static bool nv_rs_gpu_slot_is_live_gen(u32 gpu, u32 generation) { (void)gpu; return generation == 7; }
static bool nv_rs_rmapi_dyn_bar1_admitted(int gpu, unsigned generation) { (void)gpu; return generation == 7; }
static vm_fault_t vmf_insert_pfn_prot(struct vm_area_struct *v, unsigned long a, u64 pfn, int prot)
{ (void)v; (void)a; (void)prot; inserted = pfn; return VM_FAULT_NOPAGE; }
static void unmap_mapping_range(struct address_space *m, loff_t start, loff_t len, int even_cows)
{ assert(m && even_cows); zapped_at[zaps] = start; zapped_len[zaps++] = len; }
static struct file *nv_rs_plat_io_try_get_file(struct file *f) { ++f->refs; return f; }
static void fput(struct file *f) { --f->refs; }
"""
MAIN = r"""
int main(void) {
    struct address_space inode = {1};
    struct nv_rs_io_scatter sc = {2, {{0x10000, 0x1000, 0x1000}, {0x90000, 0x2000, 0x3000}}};
    struct nv_rs_rmapi_file context = {NULL, 1, 0, 7, 1000, NULL}, other = {NULL, 2, 1, 7, 2000, NULL};
    struct file file = {&context, &inode, 0}, other_file = {&other, &inode, 0};
    struct nv_rs_dyn_bar1_map map = {NULL, &file, 0, 7, 5000, 0x3000, false, &sc};
    struct vm_area_struct io = {&file, NULL, 0}, dyn = {&file, &map, 0}, second = {&other_file, NULL, 0};
    struct vm_fault doorbell = {&io, 1000, 0}, memory = {&dyn, 5002, 0}, second_gpu = {&second, 2000, 0};
    context.file = &file; other.file = &other_file; context.next = &other;
    nv_rs_rmapi_io_files = &context; nv_rs_dyn_bar1_maps = &map;
    record = (struct nv_rs_file_map_record){true, 0xabc000, 0x1000, NULL};

    nv_rs_rmapi_pause_user_mappings(0x100, true);
    assert(zaps == 2 && file.refs == 0);
    assert(zapped_at[0] == 1000LL << 12 && zapped_len[0] == 0x1000);
    assert(zapped_at[1] == 5000LL << 12 && zapped_len[1] == 0x3000);
    /* no page and no signal: the access is tried again */
    assert(nv_rs_rmapi_io_fault(&doorbell) == VM_FAULT_NOPAGE && inserted == 0);
    assert(nv_rs_dyn_bar1_fault(&memory) == VM_FAULT_NOPAGE && inserted == 0);
    /* the other GPU goes on */
    assert(nv_rs_rmapi_io_fault(&second_gpu) == VM_FAULT_NOPAGE && inserted == 0xabc);

    /* the GPU stays off: a signal instead of an endless wait, for this GPU only */
    nv_rs_rmapi_fail_user_mappings(0x100); inserted = 0;
    assert(nv_rs_rmapi_io_fault(&doorbell) == VM_FAULT_SIGBUS && nv_rs_dyn_bar1_fault(&memory) == VM_FAULT_SIGBUS);
    assert(inserted == 0 && nv_rs_rmapi_io_fault(&second_gpu) == VM_FAULT_NOPAGE && inserted == 0xabc);

    nv_rs_rmapi_pause_user_mappings(0x100, false);
    assert(zaps == 2); inserted = 0;
    assert(nv_rs_rmapi_io_fault(&doorbell) == VM_FAULT_NOPAGE && inserted == 0xabc);
    assert(nv_rs_dyn_bar1_fault(&memory) == VM_FAULT_NOPAGE && inserted == 0x91);
    record.alloc_ptr = &sc; record.io_bytes = 0x3000; doorbell.pgoff = 1001;
    assert(nv_rs_rmapi_io_fault(&doorbell) == VM_FAULT_NOPAGE && inserted == 0x90);

    inserted = 0; doorbell.pgoff = 1003;
    assert(nv_rs_rmapi_io_fault(&doorbell) == VM_FAULT_SIGBUS); /* past the mapping */
    doorbell.pgoff = 1000; context.generation = 6;
    assert(nv_rs_rmapi_io_fault(&doorbell) == VM_FAULT_SIGBUS); /* the GPU is gone */
    map.revoked = true; nv_rs_rmapi_io_paused[0] = true;
    assert(nv_rs_dyn_bar1_fault(&memory) == VM_FAULT_SIGBUS && inserted == 0);
    nv_rs_rmapi_pause_user_mappings(0x999, true); /* no such GPU */
    assert(zaps == 2);
    return 0;
}
"""


class PauseUserMappings(unittest.TestCase):
    def test_accesses_wait_until_the_resume(self) -> None:
        source = SOURCE.read_text()
        functions = [
            re.search(rf"^(static )?\w+ {name}\([^;{{]*\)\n\{{.*?^}}\n", source, re.S | re.M).group(0)
            for name in ("nv_rs_io_scatter_phys", "nv_rs_dyn_bar1_fault", "nv_rs_rmapi_io_fault",
                         "nv_rs_rmapi_minor_of", "nv_rs_rmapi_fail_user_mappings", "nv_rs_rmapi_pause_user_mappings")
        ]
        with tempfile.TemporaryDirectory() as directory:
            program = Path(directory, "test")
            Path(directory, "test.c").write_text(PRELUDE + "\n".join(functions) + MAIN)
            subprocess.run([*cc_cmd(), "-std=c2x", "-Wall", "-Wextra", "-Werror", f"{directory}/test.c", "-o", program],
                           check=True)
            subprocess.run([program], check=True)


if __name__ == "__main__":
    unittest.main()
