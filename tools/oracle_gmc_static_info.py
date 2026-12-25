#!/usr/bin/env python3
"""Run NVIDIA's own 615.71.09 static-info key handler on scripted GSP_INIT responses; record the results.

The handler that turns GSP-RM's NVKV answer to GMCAPI GSP_INIT into `GspStaticConfigInfo`
(`_kgspStaticInfoKeyHandler`, `kernel_gsp.c`) is compiled from the source text of NVIDIA's open kernel modules at
tag 615.71.09, together with the engine-type translation it calls (`gpuGetRmEngineTypeFromGMCEngineId_IMPL`,
`gpuGetRmEngineTypeCapsFromGMCEngineIdMasks_IMPL` and their mapping table from `gpu_engine_type.c`), the real
`nvkvDecode` (`nvkv.c`) and the real `portStringCopy` / `portStringLengthSafe` (`string_generic.c`). Only the RM
context is stubbed: `OBJGPU` is a struct with the one field the handler writes (`vmmuSegmentSize`) plus the
version `rpcSetIpVersion` receives, and `NV_PRINTF` prints nothing.

Each case below is encoded with the real NVKV encoder and decoded as `_kgspDecodeGspStaticInfo` does; the encoded
words, the returned status and every field the handler can set are written to
`src/nvidia/src/gpu/gsp_615_static_vectors.rs`. `gsp_615.rs` decodes the same words and must produce the same
fields and status.

    OPEN_GPU_ROOT=/path/to/open-gpu-kernel-modules@<release> python3 tools/oracle_gmc_static_info.py [--check]
"""
import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gmc_facts import DEFINES, makefile_flags, tree_version  # noqa: E402
from oracle_gmc_nvkv import c_call  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
# the release whose tree is being read (set by main; the generated header names it)
TREE = {"version": ""}


def default_out(version: str) -> Path:
    """`src/nvidia/src/profile/v<release>/vectors/static_info.rs`, where `tools/driver_profile.py add` puts it."""
    return ROOT / "src/nvidia/src/profile" / ("v" + re.sub(r"\W", "_", version)) / "vectors" / "static_info.rs"


def s(text: bytes, max_len: int):
    """A string8 argument: the C array is NUL-padded to `max_len`, which nvkvSetString8 may read up to."""
    return (text.ljust(max_len, b"\0"), max_len)


# (case name, [(op, index, NVGMC_SC key name or int, values)])
CASES = [
    ("typical", [
        ("string8", 0, "GPU_NAME_STRING", s(b"NVIDIA GeForce RTX 4090", 64)),
        ("string8", 0, "GPU_SHORT_NAME_STRING", s(b"AD102", 64)),
        ("array8", 0, "GPU_GID_SHA1", bytes(range(0x40, 0x50))),
        ("seq32", 0, "SKU_BOARD_ID", [0x1234, 2, 3]),
        ("imm32", 0, "CHIP_SUB_REV", [1]),
        ("imm32", 0, "EMULATION_REV1", [0]),
        ("array8", 0, "CHIP_SKU", b"G002\0"),
        ("array8", 0, "CHIP_SKU_MODIFIER", b"A1\0"),
        ("array8", 0, "PROJECT", b"2684"),
        ("array8", 0, "PROJECT_SKU", b"0010"),
        ("array8", 0, "PROJECT_SKU_MODIFIER", b""),
        ("array8", 0, "CDP", b"N/A\0"),
        ("seq32", 0, "INTERNAL_CLIENT_HANDLE", [0xC2000006, 0xABCD0080, 0xABCD2080]),
        ("imm32", 0, "FB_REGION_COUNT", [2]),
        ("seq64", 0, "FB_REGION_BASE", [0x0, 0x56CFFFFFF, 0x2000000]),
        ("seq32", 0, "FB_REGION_PERFORMANCE", [100, 0x3, 0]),
        ("seq64", 1, "FB_REGION_BASE", [0x56D000000, 0x59F3FFFFF, 0]),
        ("seq32", 1, "FB_REGION_PERFORMANCE", [0, 0x4, 4]),
        ("seq32", 0, "GC6_RTD3_TOTAL_BOARD_POWER", [450, 100]),
        ("seq64", 0, "FB_LENGTH", [0x59F400000]),
        ("imm32", 0, "SRIOV_MAX_GFID", [0]),
        ("seq64", 0, "SRIOV_BAR0_SIZE", [0x1000000, 0x800000000, 0x2000000]),
        ("seq64", 0, "BAR1_PDE_BASE", [0x59240E000, 0x59240F000]),
        ("array64", 0, "ECID_INFO", [0x1122334455667788, 0x99AABBCCDDEEFF00]),
        ("seq64", 0, "VMMU_SEGMENT_SIZE", [0x2000000]),
        ("seq64", 0, "PDI", [0xFEEDFACECAFEBEEF]),
        ("seq32", 0, "VBIOS_SUB_VENDOR", [0x1043, 0x8890, 0x95021400, 0x2]),
        ("seq64", 0, "WPR_LAYOUT_NON_WPR_HEAP_OFFSET", [0x592800000, 0x59F200000]),
        ("seq64", 0, "BRANDING", [1 << 8, (1 << 7) | (1 << 6) | (1 << 3), 0x5]),
        ("array64", 1, "ENGINE_MASK", [0x1, 0x7]),
        ("array64", 3, "ENGINE_MASK", [0x1]),
        ("imm32", 0, "VGX_VERSION", [0x230000]),
        ("imm32", 0, 0x7777, [5]),                                 # unknown key: ignored
    ]),
    ("too_many_regions", [
        ("seq64", 0, "FB_LENGTH", [0x100000]),
        ("imm32", 0, "FB_REGION_COUNT", [17]),
        ("seq64", 0, "BAR1_PDE_BASE", [0x1000, 0x2000]),          # not reached
    ]),
    ("region_index_out_of_range", [
        ("imm32", 0, "FB_REGION_COUNT", [1]),
        ("seq64", 0, "FB_REGION_BASE", [0x1000, 0x1FFF, 0]),
        ("seq64", 1, "FB_REGION_BASE", [0x2000, 0x2FFF, 0]),
    ]),
    ("wrong_type", [
        ("imm32", 0, "INTERNAL_CLIENT_HANDLE", [7]),
        ("imm32", 0, "FB_LENGTH", [0x1000]),                      # FB_LENGTH must be a u64
    ]),
    ("long_strings", [
        ("string8", 0, "GPU_NAME_STRING", s(b"X" * 100, 100)),     # truncated to 63 + NUL
        ("array8", 0, "CHIP_SKU", b"123456789"),                  # exactly sizeof(chipSKU)
        ("array8", 0, "GPU_GID_SHA1", bytes(257)),                # longer than gidInfo.data
    ]),
    ("truncation", [
        ("imm32", 0, "CHIP_SUB_REV", [0x1FF]),                    # NvU8 field
        ("seq32", 0, "GC6_RTD3_TOTAL_BOARD_POWER", [0x12345, 0xFFFFF]),  # NvU16 fields
        ("array8", 0, "PROJECT_SKU_MODIFIER", b"ab"),             # exactly sizeof(projectSKUMod) = 2
        ("array64", 0, "ENGINE_MASK", [0x1, 0x1]),                # starts at engine type NONE: NONE0 maps to NULL
        ("seq64", 2, "ENGINE_MASK", [0x3]),                       # SEQ64 also carries U64: COPY0, COPY1
        ("seq32", 0, "FB_REGION_COUNT", [1]),                     # a SEQ32 single value is fine too
        ("seq32", 0, "FB_REGION_PERFORMANCE", [7, 0xFFFFFFFF, 0x12]),  # flags: only bits 0..2 are read
        ("array8", 0, "PROJECT_SKU_MODIFIER", b"abc"),            # one byte too many: error
    ]),
    ("indexed_scalar", [
        ("seq64", 0, "FB_LENGTH", [0x200000]),
        ("seq64", 2, "BAR1_PDE_BASE", [0x1000]),                  # a scalar key with a nonzero index
    ]),
]

SCALARS = (
    ["SKUInfo.BoardID", "SKUInfo.skuConfigVersion", "SKUInfo.businessCycle", "chipSubRev", "emulationRev1",
     "hInternalClient", "hInternalDevice", "hInternalSubdevice", "fbRegionInfoParams.numFBRegions",
     "RTD3GC6TotalBoardPower", "RTD3GC6PerstDelay", "fb_length", "sriovMaxGfid", "sriovCaps.bar0Size",
     "sriovCaps.bar1Size", "sriovCaps.bar2Size", "bar1PdeBase", "bar2PdeBase", "ecidInfo.info[0]",
     "ecidInfo.info[1]", "pdi", "bPdiValid", "vbiosSubVendor", "vbiosSubDevice", "vbiosRevision",
     "vbiosOemRevision", "bVbiosValid", "fwWprLayoutOffset.nonWprHeapOffset", "fwWprLayoutOffset.frtsOffset",
     "bIsQuadroGeneric", "bIsQuadroAd", "bIsNvidiaNvs", "bIsVgx", "bIsTitan", "bIsTesla", "bIsMobile",
     "bGeforceSmb", "bIsCmpSku", "bIsGc6Rtd3Allowed", "bIsGc8Rtd3Allowed", "bIsGcOffRtd3Allowed",
     "bIsGcoffLegacyAllowed", "bIsMigSupported", "bSelfHostedMode", "bAtsSupported", "bIsGpuUefi", "bIsEfiInit",
     "bBusResetRequired", "bPageRetirementSupported", "bSplitVasBetweenServerClientRm",
     "bClRootportNeedsNosnoopWAR", "bSysL2CacheCoherentMode", "poisonFuseEnabled", "engineCaps[0]",
     "engineCaps[1]", "engineCaps[2]"]
    + [f"fbRegionInfoParams.fbRegion[{i}].{f}" for i in range(16)
       for f in ("base", "limit", "reserved", "performance", "regionTag", "supportCompressed", "supportISO",
                 "bProtected")]
)
ARRAYS = ["gpuNameString", "gpuShortNameString", "gidInfo.data", "SKUInfo.chipSKU", "SKUInfo.chipSKUMod",
          "SKUInfo.project", "SKUInfo.projectSKU", "SKUInfo.projectSKUMod", "SKUInfo.CDP"]


def sc_keys(root: Path):
    """The `NVGMC_SC_*` key numbers. The whole replacement text is read (comments removed): a plain integer is a
    key, a `hi:lo` bit range is a field (no key) and is skipped, anything else is refused, as `gmc_keys.collect`
    does, rather than taking the number it starts with."""
    keys = {}
    for name in ("gmcapi_gsp_config.h", "gmcapi_gsp_config_unstable.h"):
        for line in (root / "src/nvidia/interface/gmcapi" / name).read_text().splitlines():
            m = re.match(r"#define\s+NVGMC_SC_(\w+)\s+(.*)$", line)
            if not m:
                continue
            value = re.sub(r"/\*.*?\*/|//.*$", " ", m.group(2)).strip()
            if re.fullmatch(r"0x[0-9a-fA-F]+|\d+", value):
                keys[m.group(1)] = int(value, 0)
            elif not re.fullmatch(r"\d+:\d+", value):
                raise SystemExit(f"{name}: NVGMC_SC_{m.group(1)} is `{value}`: not a key number or a bit range")
    return keys


def extract(text: str, start_pat: str, end_pat: str) -> str:
    a = re.search(start_pat, text, re.MULTILINE)
    b = re.search(end_pat, text[a.start():], re.MULTILINE)
    if not a or not b:
        raise SystemExit(f"cannot extract {start_pat!r}")
    return text[a.start():a.start() + b.start()]


def function(text: str, name: str) -> str:
    """The definition of `name` (its parameter list followed by `{`, not a declaration's `;`), including a return
    type written on the line(s) before its name."""
    for m in re.finditer(r"^[^\n]*\b" + re.escape(name) + r"\s*\(", text, re.MULTILINE):
        # the parameter list's closing parenthesis, then the first `{` or `;` after it
        depth, k = 0, m.end() - 1
        while k < len(text):
            depth += {"(": 1, ")": -1}.get(text[k], 0)
            if depth == 0:
                break
            k += 1
        after = re.search(r"[{;]", text[k:])
        if after and after.group(0) == "{":
            break
    else:
        raise SystemExit(f"{name}: no definition found")
    start = m.start()
    while start > 0:
        prev = text.rfind("\n", 0, start - 1) + 1
        line = text[prev:start - 1].strip()
        if not line or line.endswith((";", "}", "*/")) or line.startswith(("#", "//", "*")):
            break
        start = prev
    m = re.compile(r"[\s\S]*?\b" + re.escape(name) + r"\s*\(").match(text, start)
    i = text.index("{", m.end())
    depth = 0
    for j in range(i, len(text)):
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        if depth == 0:
            return text[start:j + 1]
    raise SystemExit(name)


def harness(root: Path) -> str:
    rm = root / "src/nvidia"
    gsp = (rm / "src/kernel/gpu/gsp/kernel_gsp.c").read_text()
    eng = (rm / "src/kernel/gpu/gpu_engine_type.c").read_text()
    handler = extract(gsp, r"^typedef struct _kgspStaticInfoKeyHandlerContext",
                      r"^static NV_STATUS _kgspDecodeGspStaticInfo\(OBJGPU \*pGpu, NvU64 \*pKVData, NvU64 kvLimit\)\s*\{")
    mapping = extract(eng, r"^#define _NV_ENGINE_MAPPINGS", r"^/\*!")
    out = [
        "#include <stdatomic.h>", "#include <stdio.h>", "#include <string.h>",
        '#include "nvtypes.h"', '#include "nvport/nvport.h"', '#include "nvkv/nvkv.h"',
        '#include "ctrl/ctrl2080/ctrl2080gpu.h"', '#include "kernel/gpu/gpu_engine_type.h"',
        '#include "kernel/gpu/nvbitmask.h"', '#include "gmcapi/gmcapi_engine_types.h"',
        '#include "gmcapi/gmcapi_gsp_config.h"', '#include "gmcapi/gmcapi_gsp_config_unstable.h"',
        '#include "gpu/gsp/gsp_static_config.h"',
        "static NvU32 ipVersion, ipVersionSet;",
        "#undef GPU_GET_RPC",
        "#define GPU_GET_RPC(pGpu) ((void *)0)",
        "#define rpcSetIpVersion(pGpu, pRpc, v) (ipVersion = (v), ipVersionSet = 1)",
        "#undef NV_PRINTF", "#define NV_PRINTF(...) do { } while (0)",
        "#define gpuGetRmEngineTypeFromGMCEngineId gpuGetRmEngineTypeFromGMCEngineId_IMPL",
        "#define gpuGetRmEngineTypeCapsFromGMCEngineIdMasks gpuGetRmEngineTypeCapsFromGMCEngineIdMasks_IMPL",
        mapping,
        function(eng, "gpuGetRmEngineTypeFromGMCEngineId_IMPL"),
        function(eng, "gpuGetRmEngineTypeCapsFromGMCEngineIdMasks_IMPL"),
        handler,
        "static void dump(const char *name, NV_STATUS st, OBJGPU *g, GspStaticConfigInfo *p, const NvU64 *kv, NvU64 n)",
        "{",
        "    NvU64 i; unsigned j;",
        '    printf("case %s\\n", name);',
        '    for (i = 0; i < n; i++) printf("w %llu\\n", (unsigned long long)kv[i]);',
        '    printf("status %u\\n", (unsigned)st);',
        '    printf("f vmmuSegmentSize %llu\\n", (unsigned long long)g->vmmuSegmentSize);',
        '    printf("f ipVersion %u\\n", ipVersionSet ? ipVersion : 0xffffffffu);',
    ]
    for f in SCALARS:
        out.append(f'    printf("f {f} %llu\\n", (unsigned long long)p->{f});')
    for f in ARRAYS:
        out.append(f'    printf("a {f} "); for (j = 0; j < sizeof(p->{f}); j++) printf("%02x", '
                   f'((const unsigned char *)p->{f})[j]); printf("\\n");')
    out += ["}", "int main(void)", "{", "    static NvU64 buf[512]; NVKVContext c; NvU64 n;",
            "    static GspStaticConfigInfo sci; static OBJGPU gpu;"]
    keys = sc_keys(root)
    for name, ops in CASES:
        out.append("    memset(buf, 0, sizeof(buf)); c = nvkvBegin(buf, 0, 512);")
        for op, index, key, values in ops:
            k = key if isinstance(key, int) else keys[key]
            out.append("    " + c_call(op, index, k, values))
        out += [
            "    n = nvkvEnd(&c);",
            "    memset(&sci, 0, sizeof(sci)); memset(&gpu, 0, sizeof(gpu)); ipVersion = ipVersionSet = 0;",
            # _kgspDecodeGspStaticInfo
            "    { kgspStaticInfoKeyHandlerContext ctx; NV_STATUS st;",
            "      ctx.pGpu = &gpu; ctx.pSCI = &sci; ctx.status = NV_OK;",
            "      st = nvkvDecode(_kgspStaticInfoKeyHandler, buf, (NvU32)n, &ctx);",
            "      if (ctx.status != NV_OK) st = ctx.status;",
            f'      dump("{name}", st, &gpu, &sci, buf, n); }}',
        ]
    out += ["    return 0;", "}"]
    return "\n".join(out) + "\n"


STUBS = r"""
#include <string.h>
#include <stddef.h>
typedef unsigned long long NvLength_;
void *portMemCopy(void *d, size_t dl, const void *s, size_t sl) { (void)dl; return memcpy(d, s, sl); }
void *portMemSet(void *d, unsigned char v, size_t l) { return memset(d, v, l); }
/* nvkv.c's error print and assert hooks (no output) */
void nvDbg_Printf(const char *f, int l, const char *fn, int lvl, const char *fmt, ...) { (void)f; (void)l; (void)fn; (void)lvl; (void)fmt; }
void nvAssertFailedNoLog(void) {}
"""


def run(root: Path) -> str:
    rm = root / "src/nvidia"
    strings = (rm / "src/libraries/nvport/string/string_generic.c").read_text()
    with tempfile.TemporaryDirectory() as tmp:
        main_c, str_c, stub_c = (Path(tmp) / n for n in ("static_ref.c", "strings.c", "stubs.c"))
        main_c.write_text(harness(root))
        str_c.write_text('#include <stdatomic.h>\n#include "nvtypes.h"\n#include "nvport/nvport.h"\n'
                         + function(strings, "portStringLengthSafe") + "\n" + function(strings, "portStringCopy")
                         + "\n")
        stub_c.write_text(STUBS)
        flags = ["-std=gnu11", "-w", *DEFINES, *makefile_flags(rm)]
        objs = []
        for i, src in enumerate([main_c, rm / "src/libraries/nvkv/nvkv.c", str_c]):
            obj = Path(tmp) / f"o{i}.o"
            r = subprocess.run(["gcc", *flags, "-include", "stdatomic.h", "-c", str(src), "-o", str(obj)],
                               cwd=rm, capture_output=True, text=True)
            if r.returncode != 0:
                sys.stderr.write(r.stderr[-6000:])
                raise SystemExit(f"compile failed: {src}")
            objs.append(str(obj))
        exe = Path(tmp) / "static_ref"
        r = subprocess.run(["gcc", *objs, str(stub_c), "-o", str(exe)], capture_output=True, text=True)
        if r.returncode != 0:
            sys.stderr.write(r.stderr[-6000:])
            raise SystemExit("link failed")
        return subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout


def render(out: str) -> str:
    cases, cur = [], None
    for line in out.splitlines():
        parts = line.split(" ", 2)
        if parts[0] == "case":
            cur = {"name": parts[1], "words": [], "status": None, "fields": []}
            cases.append(cur)
        elif parts[0] == "w":
            cur["words"].append(int(parts[1]))
        elif parts[0] == "status":
            cur["status"] = int(parts[1])
        elif parts[0] == "f":
            cur["fields"].append((parts[1], parts[2]))
        elif parts[0] == "a":
            cur["fields"].append((parts[1], parts[2] if len(parts) > 2 else ""))
    lines = [
        f"// Generated by tools/oracle_gmc_static_info.py from NVIDIA open-gpu-kernel-modules {TREE['version']} "
        "(kernel_gsp.c _kgspStaticInfoKeyHandler, gpu_engine_type.c, nvkv.c, string_generic.c); do not edit.",
        "/// (case, NVKV words, NV_STATUS, fields as (name, decimal value or hex bytes))",
        "pub(super) type Case = (&'static str, &'static [u64], u32, &'static [(&'static str, &'static str)]);",
        "#[rustfmt::skip]",
        "pub(super) const CASES: &[Case] = &[",
    ]
    for c in cases:
        words = ", ".join(f"{w:#x}" for w in c["words"])
        fields = ", ".join(f'("{k}", "{v}")' for k, v in c["fields"])
        lines.append(f'    ("{c["name"]}", &[{words}], {c["status"]:#x}, &[{fields}]),')
    lines.append("];")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.environ.get("OPEN_GPU_ROOT", ""))
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--out", help="vectors file (default: the release\'s profile vectors directory)")
    args = ap.parse_args()
    root = Path(args.root).resolve() if args.root else None
    if root is None or not (root / "version.mk").is_file():
        print("need --root or OPEN_GPU_ROOT pointing at an open-gpu-kernel-modules checkout")
        return 2
    TREE["version"] = tree_version(root)
    out = Path(args.out) if args.out else default_out(TREE["version"])
    text = render(run(root))
    if args.check:
        same = out.is_file() and out.read_text() == text
        print("static info vectors: " + ("up to date" if same else "DIFFER"))
        return 0 if same else 1
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
