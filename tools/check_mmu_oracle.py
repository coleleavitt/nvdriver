#!/usr/bin/env python3
"""Compile the actual shipped C encoders against shipped hwref headers; emit differential vectors."""
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

R = Path(__file__).resolve().parents[1]
D = R / "abi/mmu"


def verify_provenance(mmu_dir=D):
    for rec in json.loads((mmu_dir / "provenance.json").read_text()):
        actual = hashlib.sha256((mmu_dir / rec["copy"]).read_bytes()).hexdigest()
        if actual != rec["sha256"]:
            raise SystemExit(
                f"provenance SHA-256 mismatch for {rec['copy']}: {actual} != {rec['sha256']}"
            )


def function(text, name):
    start = text.rfind("static ", 0, text.index(name + "("))
    pos = text.index("{", start)
    level = 1
    end = pos + 1
    while level:
        level += (text[end] == "{") - (text[end] == "}")
        end += 1
    return text[start:end]


PREFIX = r'''
#include <stdint.h>
#include <stdio.h>
#include <stdbool.h>
#include <assert.h>
typedef uint64_t NvU64;typedef uint8_t NvU8;typedef int uvm_aperture_t;typedef int uvm_prot_t;
#define UVM_PAGE_SIZE_4K 4096ULL
#define UVM_PAGE_SIZE_64K 65536ULL
#define UVM_PROT_NONE 0
#define UVM_PROT_READ_ONLY 1
#define UVM_PROT_READ_WRITE 2
#define UVM_PROT_READ_WRITE_ATOMIC 3
#define UVM_APERTURE_VID 0
#define UVM_APERTURE_SYS 1
#define UVM_APERTURE_PEER_0 2
#define UVM_APERTURE_PEER_7 9
#define UVM_APERTURE_SYS_NON_COHERENT 10
#define UVM_APERTURE_PEER_ID(a) ((a)-2)
#define UVM_MMU_PTE_FLAGS_CACHED 1
#define UVM_MMU_PTE_FLAGS_ACCESS_COUNTERS_DISABLED 2
#define UVM_MMU_PTE_FLAGS_MASK 3
#define UVM_ASSERT(x) assert(x)
#define UVM_ASSERT_MSG(x,...) assert(x)
#define NV_FALSE 0
#define CAT_(a,b) a##b
#define CAT(a,b) CAT_(a,b)
#define FIELD(p,t,f) NV##p##_##t##_##f
#define SIZE_(f) ((1?f)-(0?f)+1)
#define HWSIZE(p,t,f) SIZE_(FIELD(p,t,f))
#define HWMASK64(p,t,f) ((UINT64_C(1)<<HWSIZE(p,t,f))-1)
#define HWVALUE64(p,t,f,v) (((uint64_t)(v)&HWMASK64(p,t,f))<<((0?FIELD(p,t,f))%64))
#define HWCONST64(p,t,f,c) HWVALUE64(p,t,f,NV##p##_##t##_##f##_##c)
'''


def main():
    verify_provenance(D)
    vectors = []
    for idx, arch in enumerate(["maxwell", "pascal", "volta", "turing", "hopper"]):
        source = (D / f"{arch}_mmu.c").read_text()
        body = function(source, "make_pte_" + arch)
        unmapped_arch = "pascal" if arch in ("volta", "turing") else arch
        unmapped_source = (D / f"{unmapped_arch}_mmu.c").read_text()
        body += "\n" + function(unmapped_source, "unmapped_pte_" + unmapped_arch)
        if arch == "hopper":
            body = (
                "\n".join(line for line in source.splitlines() if line.startswith("#define NV_MMU_VER3_PTE_ADDRESS_"))
                + "\n"
                + function(source, "pte_pcf")
                + "\n"
                + body
            )
        main_src = (
            'int main(void){uint64_t addrs[]={0,0x12345000ULL,0x1bad000000ULL,0x400000000000ULL};'
            'for(int a=0;a<%d;a++)for(int p=1;p<=3;p++)for(int flags=0;flags<%d;flags++)'
            'for(int n=0;n<3;n++)printf("%%d %%d %%d %%llu %%llu\\n",a,p,flags,'
            '(unsigned long long)addrs[n],(unsigned long long)make_pte_%s(a,addrs[n],p,flags));}'
            % (11 if arch == "hopper" else 10, 4 if arch == "hopper" else 2, arch)
        )
        if arch in ("volta", "turing", "hopper"):
            main_src = main_src.replace("n<3", "n<4")
            if arch == "hopper":
                main_src = main_src.replace("printf(", "if(!(a==0 && n==3))printf(", 1)
        main_src = (
            main_src[:-1]
            + 'for(int n=0;n<2;n++)printf("255 0 0 %llu %llu\\n",n?65536ULL:4096ULL,'
            + f'(unsigned long long)unmapped_pte_{unmapped_arch}(n?65536:4096));}}'
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "oracle.c").write_text(PREFIX + f'\n#include "{D}/{arch}_dev_mmu.h"\n' + body + "\n" + main_src)
            subprocess.run(
                ["cc", "-std=c11", "-Wall", "-Werror", "-O2", str(p / "oracle.c"), "-o", str(p / "oracle")],
                check=True,
            )
            out = subprocess.check_output([str(p / "oracle")], text=True)
        for line in out.splitlines():
            ap, prot, flags, addr, bits = map(int, line.split())
            vectors.append((idx, ap, prot, flags, addr, bits))

    lines = [
        "// Actual shipped C encoder outputs; tools/check_mmu_oracle.py",
        "pub const VECTORS:&[(u8,u8,u8,u8,u64,u64)]=&[",
    ] + [str(v).replace(" ", "") + "," for v in vectors] + ["];"]
    (R / "src/nvidia/src/mmu/oracle_vectors.rs").write_text("\n".join(lines) + "\n")
    report_path = R / "reports/mmu-oracle.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "passed": True,
        "actual_C_vectors": len(vectors),
        "source_hashes_verified": True,
        "compiler": "cc -std=c11 -Wall -Werror -O2",
        "execution": "Own extracted pure C encoder functions only; no target driver code executed",
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(len(vectors), "actual C vectors")

    # Compile actual Volta PDE helpers as well, including the depth2 ATS condition.
    source = (D / "volta_mmu.c").read_text()
    body = "\n".join(
        function(source, n) for n in ["single_pde_volta", "big_half_pde_volta", "small_half_pde_volta"]
    )
    pde_prefix = (
        "\ntypedef uint32_t NvU32;"
        "typedef struct {struct{uint64_t address;int aperture;} addr;} uvm_mmu_page_table_alloc_t;"
        "static struct {struct{bool enabled;} ats;} g_uvm_global;\n"
    )
    pde_main = (
        'int main(void){for(int a=0;a<2;a++)for(int d=0;d<3;d++)for(int ats=0;ats<2;ats++)'
        '{uvm_mmu_page_table_alloc_t alloc={{0x12345000,a}};g_uvm_global.ats.enabled=ats;'
        'printf("0 %d %d %d %llu\\n",a,d,ats,(unsigned long long)single_pde_volta(&alloc,d));}'
        'for(int a=0;a<2;a++){uvm_mmu_page_table_alloc_t alloc={{0x12345000,a}};'
        'printf("1 %d 0 0 %llu\\n",a,(unsigned long long)big_half_pde_volta(&alloc));'
        'printf("2 %d 0 0 %llu\\n",a,(unsigned long long)small_half_pde_volta(&alloc));}}'
    )
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)
        (p / "pde.c").write_text(PREFIX + f'\n#include "{D}/volta_dev_mmu.h"\n' + pde_prefix + body + pde_main)
        subprocess.run(
            ["cc", "-std=c11", "-Wall", "-Werror", "-O2", str(p / "pde.c"), "-o", str(p / "pde")],
            check=True,
        )
        out = subprocess.check_output([str(p / "pde")], text=True)
    pdes = [tuple(map(int, line.split())) for line in out.splitlines()]
    (R / "src/nvidia/src/mmu/pde_oracle_vectors.rs").write_text(
        "// Actual shipped Volta C PDE helpers\npub const PDE_VECTORS:&[(u8,u8,u8,u8,u64)]=&[\n"
        + "\n".join(str(v).replace(" ", "") + "," for v in pdes)
        + "\n];\n"
    )
    print(len(pdes), "actual C PDE vectors")
    report["actual_C_PDE_vectors"] = len(pdes)
    report_path.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
