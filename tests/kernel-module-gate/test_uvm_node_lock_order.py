"""Check node lock ordering in the UVM interface entry points."""

import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


def run_c_harness(name: str, source: str, extra_cflags: tuple[str, ...] = ()) -> None:
    cc = os.environ.get("CC", "cc")
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / f"{name}.c"
        exe = Path(tmp) / name
        src.write_text(source, encoding="utf-8")
        subprocess.run(
            [cc, "-Wall", "-Wextra", "-Werror", *extra_cflags, str(src), "-o", str(exe)],
            check=True,
        )
        subprocess.run([str(exe)], check=True)


ROOT = Path(os.environ.get("NV_RS_TEST_ROOT", Path(__file__).resolve().parents[2])).resolve()
SOURCE = ROOT / "src/nvidia/kernel/uvm_interface_ffi.rs"
DISPATCH = ROOT / "src/nvidia/src/uvm/interface_dispatch.rs"
RMAPI_C = ROOT / "kernel-open/nvidia/rmapi_node.c"
PIN = "nv_rs_rmapi_os_lock_user_pages"
PIN_CALL = re.compile(rf"\b{PIN}\s*\(")
NODE_MUTEX = re.compile(
    r"\b(?:mutex_lock_interruptible\s*\(\s*&nv_rs_rmapi_lock\s*\)"
    r"|nv_rs_rmapi_lock_acquire_interruptible\s*\(\s*\))"
)
NODE_UNLOCK = re.compile(r"\bmutex_unlock\s*\(\s*&nv_rs_rmapi_lock\s*\)")
CALLER_HOLDS_NODE = ("uvm_bind_channel_resources", "uvm_hw_set_page_directory")
NATIVE_CALL = re.compile(
    r"\b(?:uvm_hw_(?!set_page_directory\b)\w+|(?:setup|teardown)_p2p_mailbox_pair)\s*\("
)
NODE_UNLOCK = re.compile(r"\bmutex_unlock\s*\(\s*&nv_rs_rmapi_lock\s*\)\s*;")
UNPIN_TOKEN = r"\bnv_rs_rmapi_os_unlock_user_pages\s*\(\s*pp\s*\.\s*token\s*\)\s*;"
SIGNATURE = re.compile(
    r'\bpub\s+unsafe\s+extern\s+"C"\s+fn\s+nv_rs_uvm_iface_(\w+)\s*'
    r'\([^{}]*\)\s*(?:->\s*[^{}]+)?\{'
)
RM_READ = re.compile("|".join(map(re.escape, (
    "rmapi_node::uvm_bridge_", "retained_channel_checked(", "duped_handle_checked(",
    "rmapi_node::set_vaspace_page_directory_full(", "rmapi_node::bind_channel_context(",
    "rmapi_node::stop_channel_context(", "rmapi_node::lookup_memory(",
    "rmapi_node::uvm_check_pin_backing(",
))))
BUSY_GUARD = re.compile(
    r"NodeTryGuard::(acquire|try_once)\(\)\s*else\s*\{\s*"
    r"return\s+nv_rs_core::uvm::status::BUSY_RETRY\.0;?\s*\}"
)
SETUP = {
    "dup_address_space": ".dup_address_space(",
    "set_page_directory": "iface.set_page_directory(",
    "bind_channel_resources": "iface.bind_channel_resources(",
}
RM_STEP = {
    "unset_page_directory": "set_vaspace_page_directory_full",
    "stop_channel": "stop_channel_context",
}


_LITERAL_TOKEN = re.compile(
    r"""(?<![A-Za-z0-9_])[bc]?r(#*)".*?"\1"""
    r"""|(?<![A-Za-z0-9_])(?:[bLuU]|u8)?'(?:\\(?:x[0-9a-fA-F]+|u\{[0-9a-fA-F_]+\}|u[0-9a-fA-F]{4}|U[0-9a-fA-F]{8}|[0-7]{1,3}|.)|[^'\\\n])'"""
    r"""|"(?:\\.|[^"\\])*\"""" ,
    flags=re.S,
)
_OUTSIDE_COMMENT_TOKEN = re.compile(
    _LITERAL_TOKEN.pattern + r"|(?P<line>//[^\n]*)|(?P<open>/\*)",
    flags=re.S,
)
_INSIDE_NESTED_COMMENT = re.compile(r"/\*|\*/")
_BLOCK_TOKEN = re.compile(_LITERAL_TOKEN.pattern + r"|[{}]", flags=re.S)


def without_comments(source, *, nested_block_comments=True):
    """Strip C/Rust comments while preserving string, raw-string, and char literals verbatim.

    Rust block comments nest (`/* /* ... */ */`), whereas C block comments close at the first
    `*/`; pass `nested_block_comments=False` for C sources.
    """
    out = []
    pos = 0
    n = len(source)
    while pos < n:
        m = _OUTSIDE_COMMENT_TOKEN.search(source, pos)
        if m is None:
            out.append(source[pos:])
            break
        out.append(source[pos:m.start()])
        if m.group("line") is not None:
            out.append(" ")
            pos = m.end()
        elif m.group("open") is not None:
            pos = m.end()
            if nested_block_comments:
                depth = 1
                while depth > 0:
                    cm = _INSIDE_NESTED_COMMENT.search(source, pos)
                    if cm is None:
                        pos = n
                        break
                    depth += 1 if cm.group(0) == "/*" else -1
                    pos = cm.end()
            else:
                end = source.find("*/", pos)
                pos = n if end == -1 else end + 2
            out.append(" ")
        else:
            out.append(m.group(0))
            pos = m.end()
    return "".join(out)


def strip_string_literals(code):
    """Offset-preserving Rust/C literal scrubber sharing `_LITERAL_TOKEN` with `block_body`."""
    return _LITERAL_TOKEN.sub(lambda m: re.sub(r"[^\n]", " ", m.group(0)), code)


def block_body(source, start):
    """Read a brace-delimited block starting just after its opening brace."""
    depth = 1
    for token in _BLOCK_TOKEN.finditer(source, start):
        if token[0] == "{":
            depth += 1
        elif token[0] == "}":
            depth -= 1
            if depth == 0:
                return source[start:token.start()]
    raise AssertionError("Unclosed block")


def function_bodies(source):
    return {m[1]: block_body(source, m.end()) for m in SIGNATURE.finditer(source)}


def guard_covers(body, binding, call):
    """An unused named guard lives until the end of its enclosing block."""
    for guard in re.finditer(binding, body):
        if guard[1] == "_" or guard.end() > call.start():
            continue
        scope = block_body(body + "}", guard.end())
        before_call = body[guard.end():call.start()]
        if (call.end() <= guard.end() + len(scope)
                and not re.search(rf"\b{re.escape(guard[1])}\b", before_call)):
            return True
    return False


def top_level_c_code(body, ignore_pp=True):
    """Return depth-0 C text of a function/block body, replacing nested `{...}` with `{}`."""
    out = []
    depth = 0
    pp_depth = 0
    i = 0
    n = len(body)
    at_line_start = True
    while i < n:
        ch = body[i]
        if at_line_start and ch in (" ", "\t"):
            if depth == 0 and (not ignore_pp or pp_depth == 0):
                out.append(ch)
            i += 1
            continue
        if at_line_start and ch == "#":
            end = body.find("\n", i)
            if end == -1:
                end = n
            line = body[i:end]
            while line.endswith("\\") and end < n:
                nxt = body.find("\n", end + 1)
                if nxt == -1:
                    nxt = n
                line = body[i:nxt]
                end = nxt
            directive = line.lstrip()[1:].lstrip().split(None, 1)
            kw = directive[0] if directive else ""
            if kw in ("if", "ifdef", "ifndef"):
                pp_depth += 1
            elif kw == "endif" and pp_depth > 0:
                pp_depth -= 1
            if depth == 0 and not ignore_pp:
                out.append(body[i:end])
            if end < n:
                out.append("\n")
            i = end + 1
            at_line_start = True
            continue
        at_line_start = ch == "\n"
        if ch in ('"', "'"):
            quote = ch
            j = i + 1
            while j < n:
                if body[j] == "\\":
                    j += 2
                    continue
                if body[j] == quote:
                    j += 1
                    break
                j += 1
            if depth == 0 and (not ignore_pp or pp_depth == 0):
                out.append(body[i:j])
            i = j
            continue
        if ch == "{":
            if depth == 0 and (not ignore_pp or pp_depth == 0):
                out.append("{}")
            depth += 1
            i += 1
            continue
        if ch == "}":
            if depth > 0:
                depth -= 1
            i += 1
            continue
        if depth == 0 and (not ignore_pp or pp_depth == 0):
            out.append(ch)
        i += 1
    return "".join(out)


def _is_unconditional_in_top(top, start):
    sep = max(top.rfind(";", 0, start), top.rfind("}", 0, start), top.rfind(":", 0, start))
    prefix = top[sep + 1:start]
    return re.search(r"\b(?:if|else|while|for|switch)\b", prefix) is None


def first_unconditional_c_exit_pos(body, ignore_pp=True):
    """Return the earliest unconditional depth-0 return/goto offset, or None."""
    top = top_level_c_code(body, ignore_pp=ignore_pp)
    for ex in re.finditer(r"\b(?:return\b[^;]*|goto\s+\w+\s*);", top):
        if _is_unconditional_in_top(top, ex.start()):
            return ex.start()
    return None


def unconditional_c_statement_pos(body, pattern, ignore_pp=True):
    """Return the offset in depth-0 text if `pattern` runs unconditionally, else None."""
    top = top_level_c_code(body, ignore_pp=ignore_pp)
    first_exit = first_unconditional_c_exit_pos(body, ignore_pp=ignore_pp)
    for m in re.finditer(pattern, top):
        if first_exit is not None and m.start() > first_exit:
            return None
        if not _is_unconditional_in_top(top, m.start()):
            continue
        return m.start()
    return None


def c_if_block(body, cond_pattern, start=0):
    """Find `if (<cond_pattern>) { ... }` and return `(if_start, block_end, inner_body)`."""
    m = re.search(rf"\bif\s*\(\s*{cond_pattern}\s*\)\s*\{{", body[start:])
    if not m:
        return None
    open_end = start + m.end()
    inner = block_body(body, open_end)
    return start + m.start(), open_end + len(inner) + 1, inner


def c_preproc_if_branches(body, cond_pattern):
    """Collect the `#if <cond_pattern>` positive branches (before `#else`/`#elif`/`#endif`)."""
    branches = []
    lines = body.splitlines(keepends=True)
    i = 0
    while i < len(lines):
        stripped = lines[i].lstrip()
        if re.match(rf"#\s*if\s+{cond_pattern}(?:\s|$)", stripped):
            depth = 1
            buf = []
            capturing = True
            i += 1
            while i < len(lines) and depth > 0:
                s = lines[i].lstrip()
                if re.match(r"#\s*if(?:n?def)?\b", s):
                    depth += 1
                    if capturing:
                        buf.append(lines[i])
                elif re.match(r"#\s*endif\b", s):
                    depth -= 1
                    if depth > 0 and capturing:
                        buf.append(lines[i])
                elif depth == 1 and re.match(r"#\s*(?:else|elif)\b", s):
                    capturing = False
                elif capturing:
                    buf.append(lines[i])
                i += 1
            branches.append("".join(buf))
            continue
        i += 1
    return branches


def _c_macro_defines(source, name):
    """Return list of `(pp_depth, rhs)` for every `#define <name>` in comment-stripped C source."""
    defs = []
    pp_depth = 0
    lines = source.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        while line.endswith("\\") and i + 1 < len(lines):
            i += 1
            line = line[:-1] + lines[i]
        s = line.lstrip()
        if s.startswith("#"):
            directive = s[1:].lstrip().split(None, 1)
            kw = directive[0] if directive else ""
            if kw in ("if", "ifdef", "ifndef"):
                pp_depth += 1
            elif kw == "endif" and pp_depth > 0:
                pp_depth -= 1
            elif kw == "define" and len(directive) > 1:
                m = re.match(rf"{re.escape(name)}(?:\s+(.*))?$", directive[1])
                if m:
                    defs.append((pp_depth, (m.group(1) or "").strip()))
            elif kw == "undef" and len(directive) > 1:
                if re.match(rf"{re.escape(name)}(?:\s|$)", directive[1]):
                    defs.append((pp_depth, None))
        i += 1
    return defs


def uvm_mmap_kind_abi_errors(uvm_c, uvm_rs, va_space_rs):
    """Validate C/Rust mapping-kind FFI constants and signature for nv_rs_uvm_file_mmap."""
    errors = []
    if not re.search(r"\bextern\s+int\s+nv_rs_uvm_file_mmap\s*\([^;]*\bu8\s*\*\s*kind_out\s*\)\s*;", uvm_c):
        errors.append("uvm_node.c must declare nv_rs_uvm_file_mmap(..., u8 *kind_out)")
    if not re.search(r"\bfn\s+nv_rs_uvm_file_mmap\s*\([^{]*\bkind_out\s*:\s*\*mut\s+u8\b", uvm_rs):
        errors.append("uvm_node.rs must define nv_rs_uvm_file_mmap(..., kind_out: *mut u8)")
    if _c_macro_defines(uvm_c, "NV_RS_UVM_VMA_SEMAPHORE") != [(0, "0u")]:
        errors.append("uvm_node.c must have a single unconditional #define NV_RS_UVM_VMA_SEMAPHORE 0u")
    if _c_macro_defines(uvm_c, "NV_RS_UVM_VMA_EAGER") != [(0, "2u")]:
        errors.append("uvm_node.c must have a single unconditional #define NV_RS_UVM_VMA_EAGER 2u")
    rust_fns = dict(rust_functions(uvm_rs))
    mmap_rs = rust_fns.get("nv_rs_uvm_file_mmap", "")
    if not re.search(r"\bptr::write\s*\(\s*kind_out\s*,\s*\(&\*file\)\.managed_range_kind_at\s*\(\s*start\s*\)\s*\)", mmap_rs):
        errors.append("nv_rs_uvm_file_mmap must populate kind_out via managed_range_kind_at(start)")
    va_fns = dict(rust_functions(va_space_rs))
    kind_fn = va_fns.get("managed_range_kind_at", "")
    if not kind_fn:
        errors.append("va_space.rs missing managed_range_kind_at")
    else:
        if not re.search(r"RangeKind::Managed\s*\{[^}]*\}(?:(?!=>).)*=>\s*2\s*(?:,|\})", kind_fn, re.S):
            errors.append("managed_range_kind_at must return exact literal 2 for RangeKind::Managed")
        if not re.search(r"\b_\s*=>\s*0\s*(?:,|\})", kind_fn):
            errors.append("managed_range_kind_at must return exact literal 0 for non-managed ranges")
    return errors


def uvm_insert_page_errors(uvm_c):
    """Validate that nv_rs_uvm_insert_page holds prot_lock across every vm_insert_page() without leaking it."""
    errors = []
    ins_page_body = c_body(uvm_c, "nv_rs_uvm_insert_page")
    if re.search(r"vm_page_prot|_PAGE_DIRTY", ins_page_body):
        errors.append("nv_rs_uvm_insert_page must not mutate vma->vm_page_prot directly or set _PAGE_DIRTY")
    lock_pat = r"(?<![\w.>])prot_lock\s*=\s*nv_rs_uvm_vma_prot_read_lock\s*\(\s*vma\s*\)\s*;"
    unlock_pat = r"\bif\s*\(\s*prot_lock\s*\)\s*(?:\{\s*)?up_read\s*\(\s*prot_lock\s*\)\s*;"
    lock_pos = unconditional_c_statement_pos(ins_page_body, lock_pat)
    insert_pos = unconditional_c_statement_pos(ins_page_body, r"\brc\s*=\s*vm_insert_page\s*\(")
    top = top_level_c_code(ins_page_body)
    first_exit = first_unconditional_c_exit_pos(ins_page_body)
    unlock_top_m = None
    for m in re.finditer(unlock_pat, top):
        if first_exit is not None and m.start() > first_exit:
            break
        if _is_unconditional_in_top(top, m.start()):
            unlock_top_m = m
            break
    if lock_pos is None or insert_pos is None or unlock_top_m is None:
        errors.append("nv_rs_uvm_insert_page must acquire prot_lock, call vm_insert_page, and release prot_lock")
        return errors
    if not (lock_pos < insert_pos < unlock_top_m.start()):
        errors.append("nv_rs_uvm_insert_page must call vm_insert_page strictly between prot_lock acquire and up_read(prot_lock)")
        return errors
    # Verify in the full function body that there is a single lock acquire and a single
    # up_read(prot_lock) release (so no nested decoy can narrow `crit`), every vm_insert_page()
    # call lies strictly within [lock, unlock), and no conditional return/goto or prot_lock
    # reassignment can bypass the verified top-level up_read(prot_lock).
    raw = strip_string_literals(ins_page_body)
    lock_raws = list(re.finditer(lock_pat, raw))
    all_lock_calls = list(re.finditer(r"\bnv_rs_uvm_vma_prot_read_lock\s*\(", raw))
    unlock_raws = list(re.finditer(unlock_pat, raw))
    all_up_reads = list(re.finditer(r"\bup_read\s*\(", raw))
    if len(lock_raws) != 1 or len(all_lock_calls) != 1:
        errors.append("nv_rs_uvm_insert_page must contain exactly one prot_lock acquire")
        return errors
    if len(unlock_raws) != 1 or len(all_up_reads) != 1:
        errors.append("nv_rs_uvm_insert_page must contain exactly one up_read(prot_lock) release")
        return errors
    lock_raw = lock_raws[0]
    unlock_raw = unlock_raws[0]
    stmt_sep = max(
        raw.rfind(";", 0, lock_raw.start()),
        raw.rfind("{", 0, lock_raw.start()),
        raw.rfind("}", 0, lock_raw.start()),
        raw.rfind(":", 0, lock_raw.start()),
    )
    lock_lhs_prefix = raw[stmt_sep + 1:lock_raw.start()].strip()
    if lock_lhs_prefix and not re.fullmatch(r"struct\s+rw_semaphore\s*\*", lock_lhs_prefix):
        errors.append("nv_rs_uvm_insert_page must assign local prot_lock directly (not a member/expression)")
        return errors
    if lock_raw.end() >= unlock_raw.start():
        errors.append("nv_rs_uvm_insert_page must keep lock acquire before release in function body")
        return errors
    all_inserts = list(re.finditer(r"\bvm_insert_page\s*\(", raw))
    if not all_inserts or any(not (lock_raw.end() <= m.start() < unlock_raw.start()) for m in all_inserts):
        errors.append("every vm_insert_page() call in nv_rs_uvm_insert_page must lie strictly between prot_lock acquire and release")
    crit = raw[lock_raw.end():unlock_raw.start()]
    if re.search(r"\b(?:return|goto)\b", crit):
        errors.append("nv_rs_uvm_insert_page must not return or goto between prot_lock acquire and up_read(prot_lock)")
    if re.search(r"\bup_read\s*\(\s*prot_lock\s*\)", crit):
        errors.append("nv_rs_uvm_insert_page must not release prot_lock early inside the insert critical section")
    if re.search(
        r"(?:\(\s*)*\bprot_lock\b(?:\s*\))*\s*(?:(?:[-+*/%&|^]|<<|>>)?=(?!=)|\+\+|--)"
        r"|(?:\+\+|--)\s*(?:\(\s*)*\bprot_lock\b"
        r"|(?<!&)&(?!&)\s*(?:\(\s*)*\bprot_lock\b",
        crit,
    ):
        errors.append("nv_rs_uvm_insert_page must not reassign prot_lock between acquire and up_read(prot_lock)")
    return errors


def uvm_vma_ops_hardening_errors(uvm_c):
    """Validate control-flow and ordering invariants of UVM open/mmap/fork/split/close paths."""
    errors = []

    # Open-path unconditional initialization of vma_prot_lock and per-file address_space.
    open_body = c_body(uvm_c, "nv_rs_uvm_open")
    if unconditional_c_statement_pos(open_body, r"\binit_rwsem\s*\(\s*&handle->vma_prot_lock\s*\)\s*;") is None:
        errors.append("nv_rs_uvm_open must unconditionally execute init_rwsem(&handle->vma_prot_lock)")
    if unconditional_c_statement_pos(open_body, r"\bfile->f_mapping\s*=\s*handle->mapping\s*;") is None:
        errors.append("nv_rs_uvm_open must unconditionally execute file->f_mapping = handle->mapping")

    # mmap must unconditionally set VM_DONTCOPY and VM_WIPEONFORK before nv_rs_uvm_file_mmap.
    mmap_body = c_body(uvm_c, "nv_rs_uvm_mmap")
    mmap_flags_pos = unconditional_c_statement_pos(
        mmap_body,
        r"\bnv_rs_vm_flags_set\s*\(\s*vma\s*,(?=[^;]*\bVM_DONTCOPY\b)(?=[^;]*\bVM_WIPEONFORK\b)[^;]*\)\s*;",
    )
    mmap_call_pos = unconditional_c_statement_pos(mmap_body, r"\bnv_rs_uvm_file_mmap\s*\(")
    if mmap_flags_pos is None or mmap_call_pos is None or mmap_flags_pos >= mmap_call_pos:
        errors.append("nv_rs_uvm_mmap must unconditionally set VM_DONTCOPY | VM_WIPEONFORK before nv_rs_uvm_file_mmap")

    # Detach helper must unconditionally disable vm_ops and clear vm_private_data without zapping.
    detach_body = c_body(uvm_c, "nv_rs_uvm_detach_vma")
    for label, pat in (
        ("disabled vm_ops", r"\bvma->vm_ops\s*=\s*&nv_rs_uvm_vm_ops_disabled\s*;"),
        ("NULL vm_private_data", r"\bvma->vm_private_data\s*=\s*NULL\s*;"),
    ):
        if unconditional_c_statement_pos(detach_body, pat) is None:
            errors.append(f"nv_rs_uvm_detach_vma must unconditionally set {label}")
    if re.search(r"\b(?:nv_rs_uvm_zap_vma_file_range|nv_rs_uvm_zap_file_va_span|unmap_mapping_range)\s*\(", detach_body):
        errors.append("nv_rs_uvm_detach_vma must never zap file-offset mappings")

    # Fork helper must unconditionally mark VM_WIPEONFORK and detach child VMA,
    # never unconditionally zap the parent on Linux >= 6.9, and provide the < 6.9 zap+remap fallback.
    fork_body = c_body(uvm_c, "nv_rs_uvm_disable_forked_vma")
    for label, pat in (
        ("VM_WIPEONFORK flag", r"\bnv_rs_vm_flags_set\s*\(\s*vma\s*,[^;]*\bVM_WIPEONFORK\b[^;]*\)\s*;"),
        ("detach helper", r"\bnv_rs_uvm_detach_vma\s*\(\s*vma\s*\)\s*;"),
    ):
        if unconditional_c_statement_pos(fork_body, pat) is None:
            errors.append(f"nv_rs_uvm_disable_forked_vma must unconditionally set {label}")
    top_fork = top_level_c_code(fork_body, ignore_pp=True)
    if re.search(r"\b(?:nv_rs_uvm_zap_vma_file_range|nv_rs_uvm_zap_file_va_span|unmap_mapping_range)\s*\(", top_fork):
        errors.append("nv_rs_uvm_disable_forked_vma must not zap parent mapping on Linux >= 6.9")
    pre69_branches = c_preproc_if_branches(
        fork_body, r"LINUX_VERSION_CODE\s*<\s*KERNEL_VERSION\s*\(\s*6\s*,\s*9\s*,\s*0\s*\)"
    )
    pre69_combined = "\n".join(pre69_branches)
    legacy_guard = (
        r"!had_wipeonfork\s*&&\s*vma->vm_file\s*&&\s*vma->vm_file->f_mapping\s*&&\s*vma->vm_start\s*<\s*vma->vm_end"
    )
    legacy_guard_pos = unconditional_c_statement_pos(
        pre69_combined, rf"\bif\s*\(\s*{legacy_guard}\s*\)", ignore_pp=False
    )
    legacy_if = c_if_block(pre69_combined, legacy_guard)
    if legacy_guard_pos is None or legacy_if is None:
        errors.append("nv_rs_uvm_disable_forked_vma missing unconditional pre-6.9 !had_wipeonfork fallback block")
    else:
        legacy_body = legacy_if[2]
        zap_pos = unconditional_c_statement_pos(
            legacy_body, r"\bnv_rs_uvm_zap_vma_file_range\s*\(\s*vma\s*\)\s*;", ignore_pp=False
        )
        remap_guard = (
            r"handle\s*&&\s*original\s*&&\s*original->vm_mm\s*&&\s*"
            r"original->vm_ops\s*!=\s*&nv_rs_uvm_vm_ops_disabled"
        )
        remap_guard_pos = unconditional_c_statement_pos(
            legacy_body, rf"\bif\s*\(\s*{remap_guard}\s*\)", ignore_pp=False
        )
        remap_if = c_if_block(legacy_body, remap_guard)
        if zap_pos is None or (remap_guard_pos is not None and zap_pos >= remap_guard_pos):
            errors.append("pre-6.9 fork fallback must unconditionally zap child range before parent remap guard")
        elif remap_guard_pos is None or remap_if is None:
            errors.append("pre-6.9 fork fallback must remap whenever the parent VMA is still enabled")
        else:
            remap_body = remap_if[2]
            remap_pos = unconditional_c_statement_pos(
                remap_body, r"\brc\s*=\s*nv_rs_uvm_file_vma_remap_cpu\s*\(", ignore_pp=False
            )
            remap_m = re.search(r"\brc\s*=\s*nv_rs_uvm_file_vma_remap_cpu\s*\(", remap_body)
            remap_err_pos = unconditional_c_statement_pos(
                remap_body, r"\bif\s*\(\s*rc\s*\)", ignore_pp=False
            )
            remap_err_if = c_if_block(remap_body, r"rc", start=remap_m.end()) if remap_m is not None else None
            if (
                remap_pos is None
                or remap_m is None
                or remap_err_pos is None
                or remap_err_if is None
                or remap_pos >= remap_err_pos
            ):
                errors.append("pre-6.9 fork fallback must unconditionally remap parent CPU PTEs and handle remap error")
            else:
                dis_orig = unconditional_c_statement_pos(
                    remap_err_if[2], r"\bnv_rs_uvm_disable_vma\s*\(\s*original\s*\)\s*;", ignore_pp=False
                )
                closed = unconditional_c_statement_pos(
                    remap_err_if[2],
                    r"\bnv_rs_uvm_close_vma_range_locked\s*\(\s*handle\s*,\s*original\s*,\s*false\s*\)\s*;",
                    ignore_pp=False,
                )
                if dis_orig is None or closed is None or dis_orig >= closed:
                    errors.append("pre-6.9 remap error must disable original VMA before nv_rs_uvm_close_vma_range_locked")

    # Shared close helper must zap the enclosing file span before the infallible whole-span close on
    # OOM fallback, and never walk/mutate other VMAs under a potentially downgraded read mmap_lock.
    close_helper = c_body(uvm_c, "nv_rs_uvm_close_vma_range_locked")
    if re.search(r"\bfind_vma\s*\(", close_helper):
        errors.append("nv_rs_uvm_close_vma_range_locked must not walk/mutate sibling VMAs under close")
    fallback_if = c_if_block(close_helper, r"!closed\s*&&\s*full_start\s*<\s*full_end")
    if fallback_if is None:
        errors.append("nv_rs_uvm_close_vma_range_locked missing OOM enclosing-span fallback block")
    else:
        zap_enc = unconditional_c_statement_pos(
            fallback_if[2], r"\bnv_rs_uvm_zap_file_va_span\s*\(\s*vma\s*,\s*full_start\s*,\s*full_end\s*\)\s*;"
        )
        retry_close = unconditional_c_statement_pos(
            fallback_if[2],
            r"\bnv_rs_uvm_file_vma_closed\s*\(\s*handle->state\s*,\s*full_start\s*,\s*full_end\s*,\s*false\s*,\s*NULL\s*,\s*NULL\s*\)\s*;",
        )
        if zap_enc is None or retry_close is None or zap_enc >= retry_close:
            errors.append("nv_rs_uvm_close_vma_range_locked fallback must zap enclosing span before whole-span close")

    # Shared .open prepare helper must handle fork via nv_rs_uvm_disable_forked_vma.
    prep_body = c_body(uvm_c, "nv_rs_uvm_vma_open_prepare")
    prep_fork = c_if_block(prep_body, r"is_fork")
    if prep_fork is None or (
        unconditional_c_statement_pos(prep_fork[2], r"\bnv_rs_uvm_disable_forked_vma\s*\(") is None
        or unconditional_c_statement_pos(prep_fork[2], r"\breturn\s+false\s*;") is None
    ):
        errors.append("nv_rs_uvm_vma_open_prepare must dispatch fork to nv_rs_uvm_disable_forked_vma and return false")

    # Semaphore VMA .open: calls shared open_prepare; same-mm path revokes BOTH
    # vma and original unconditionally before notifying Rust via nv_rs_uvm_close_vma_range_locked.
    sem_open = c_body(uvm_c, "nv_rs_uvm_vma_open_semaphore")
    sem_prep = re.search(
        r"\bif\s*\(\s*!nv_rs_uvm_vma_open_prepare\s*\(\s*vma\s*,\s*&original\s*,\s*&handle\s*\)\s*\)\s*return\s*;",
        sem_open,
    )
    if sem_prep is None or first_unconditional_c_exit_pos(sem_open[:sem_prep.start()]) is not None:
        errors.append("nv_rs_uvm_vma_open_semaphore must start with nv_rs_uvm_vma_open_prepare")
    else:
        sem_tail = sem_open[sem_prep.end():]
        dis_vma = unconditional_c_statement_pos(sem_tail, r"\bnv_rs_uvm_disable_vma\s*\(\s*vma\s*\)\s*;")
        dis_orig = unconditional_c_statement_pos(sem_tail, r"\bnv_rs_uvm_disable_vma\s*\(\s*original\s*\)\s*;")
        closed_pos = unconditional_c_statement_pos(
            sem_tail, r"\bnv_rs_uvm_close_vma_range_locked\s*\(\s*handle\s*,\s*original\s*,\s*false\s*\)\s*;"
        )
        if dis_vma is None or dis_orig is None or closed_pos is None:
            errors.append("nv_rs_uvm_vma_open_semaphore must revoke both vma and original before nv_rs_uvm_close_vma_range_locked")
        elif max(dis_vma, dis_orig) >= closed_pos:
            errors.append("nv_rs_uvm_vma_open_semaphore must revoke both split pieces before notifying Rust")

    # Eager VMA .open: calls shared open_prepare; non-split move detaches vma WITHOUT zapping
    # original; split failure revokes BOTH original and vma before
    # nv_rs_uvm_close_vma_range_locked and returns; success publishes new_ctx strictly AFTER split.
    eager_open = c_body(uvm_c, "nv_rs_uvm_vma_open_eager")
    eager_prep = re.search(
        r"\bif\s*\(\s*!nv_rs_uvm_vma_open_prepare\s*\(\s*vma\s*,\s*&original\s*,\s*&handle\s*\)\s*\)\s*return\s*;",
        eager_open,
    )
    if eager_prep is None or first_unconditional_c_exit_pos(eager_open[:eager_prep.start()]) is not None:
        errors.append("nv_rs_uvm_vma_open_eager must start with nv_rs_uvm_vma_open_prepare")
    else:
        eager_tail = eager_open[eager_prep.end():]
        non_split_if = c_if_block(eager_tail, r"!handle\s*\|\|[\s\S]*?vma->vm_end\s*!=\s*original->vm_end\)")
        if non_split_if is None:
            errors.append("nv_rs_uvm_vma_open_eager missing non-split move guard")
        else:
            ns_body = non_split_if[2]
            if (
                unconditional_c_statement_pos(ns_body, r"\bnv_rs_uvm_detach_vma\s*\(\s*vma\s*\)\s*;") is None
                or unconditional_c_statement_pos(ns_body, r"\breturn\s*;") is None
                or re.search(r"\b(?:nv_rs_uvm_disable_vma|nv_rs_uvm_zap_vma_file_range|unmap_mapping_range)\s*\(", ns_body)
            ):
                errors.append("nv_rs_uvm_vma_open_eager non-split branch must detach vma without zapping original")
        split_m = re.search(r"\brc\s*=\s*nv_rs_uvm_file_vma_split\s*\(", eager_tail)
        alloc_if = c_if_block(eager_tail, r"!new_ctx")
        split_reachable = False
        if split_m is not None and alloc_if is not None:
            else_m = re.match(r"\s*else\s*\{", eager_tail[alloc_if[1]:])
            if else_m is not None and first_unconditional_c_exit_pos(eager_tail[:alloc_if[0]]) is None:
                else_body = block_body(eager_tail, alloc_if[1] + else_m.end())
                split_reachable = (
                    unconditional_c_statement_pos(else_body, r"\brc\s*=\s*nv_rs_uvm_file_vma_split\s*\(") is not None
                )
        if split_m is None or not split_reachable:
            errors.append("nv_rs_uvm_vma_open_eager must call nv_rs_uvm_file_vma_split")
        else:
            err_if = c_if_block(eager_tail, r"rc", start=split_m.end())
            if err_if is None:
                errors.append("nv_rs_uvm_vma_open_eager missing if (rc) error block after split")
            else:
                _, err_end, err_body = err_if
                dis_orig = unconditional_c_statement_pos(err_body, r"\bnv_rs_uvm_disable_vma\s*\(\s*original\s*\)\s*;")
                dis_vma = unconditional_c_statement_pos(err_body, r"\bnv_rs_uvm_disable_vma\s*\(\s*vma\s*\)\s*;")
                closed = unconditional_c_statement_pos(
                    err_body, r"\bnv_rs_uvm_close_vma_range_locked\s*\(\s*handle\s*,\s*original\s*,\s*false\s*\)\s*;"
                )
                ret = unconditional_c_statement_pos(err_body, r"\breturn\s*;")
                if (dis_orig is None or dis_vma is None or closed is None or ret is None
                        or max(dis_orig, dis_vma) >= closed or closed >= ret):
                    errors.append("nv_rs_uvm_vma_open_eager split error must revoke both original and vma before nv_rs_uvm_close_vma_range_locked and return")
                after_err = eager_tail[err_end:]
                if unconditional_c_statement_pos(after_err, r"\bvma->vm_private_data\s*=\s*new_ctx\s*;") is None:
                    errors.append("nv_rs_uvm_vma_open_eager must unconditionally publish vma->vm_private_data = new_ctx after split succeeds")

    # Eager VMA .mremap must unconditionally zap transferred PTEs at new_vma's file-offset span
    # so committed partial moves whose source unmap hits OOM leave zero accessible destination PTEs.
    eager_mremap = c_body(uvm_c, "nv_rs_uvm_vma_mremap_eager")
    if unconditional_c_statement_pos(eager_mremap, r"\bnv_rs_uvm_zap_vma_file_range\s*\(\s*new_vma\s*\)\s*;") is None:
        errors.append("nv_rs_uvm_vma_mremap_eager must unconditionally zap new_vma file range")
    if re.search(r"\bif\b", eager_mremap):
        errors.append("nv_rs_uvm_vma_mremap_eager must zap every moved VMA, without a condition")

    # Empty-VMA close must not pass length 0 to unmap_mapping_range() (which zaps to EOF).
    zap_span_body = c_body(uvm_c, "nv_rs_uvm_zap_file_va_span")
    zap_guard = r"!vma\s*\|\|\s*!vma->vm_file\s*\|\|\s*!vma->vm_file->f_mapping\s*\|\|\s*full_start\s*>=\s*full_end"
    if (
        unconditional_c_statement_pos(
            zap_span_body, rf"\bif\s*\(\s*{zap_guard}\s*\)\s*return\s*;"
        )
        is None
    ):
        errors.append(
            "nv_rs_uvm_zap_file_va_span must unconditionally return early when full_start >= full_end"
        )
    zap_body = c_body(uvm_c, "nv_rs_uvm_zap_vma_file_range")
    if (
        unconditional_c_statement_pos(
            zap_body,
            r"\bif\s*\(\s*vma\s*\)\s*nv_rs_uvm_zap_file_va_span\s*\(\s*vma\s*,\s*\(u64\)vma->vm_start\s*,\s*\(u64\)vma->vm_end\s*\)\s*;",
        )
        is None
    ):
        errors.append("nv_rs_uvm_zap_vma_file_range must delegate to nv_rs_uvm_zap_file_va_span")

    return errors


def c_body(source, name):
    definition = re.search(rf"\b{name}\s*\([^();{{}}]*\)\s*\{{", source)
    if not definition:
        raise AssertionError(f"Missing C function {name}")
    return block_body(source, definition.end())


RUST_FN_SIGNATURE = (
    r"\bfn\s+(\w+)\s*(?:<[^;{}]*?>\s*)?\((?:\[[^{}\]]*\]|[^;{}\[])*?\)"
    r"\s*(?:->\s*[^;{}]+)?\s*\{"
)


def rust_functions(source):
    # Array types in the parameter list can contain a semicolon.
    for match in re.finditer(RUST_FN_SIGNATURE, source):
        yield match[1], block_body(source, match.end())


def pin_calls(source):
    # Omit the helper's prototype and definition when counting actual calls.
    return PIN_CALL.findall(re.sub(rf"\bu32\s+{PIN}\s*\(", "", source))


def c_pin_calls(source):
    return pin_calls(without_comments(source, nested_block_comments=False))


def pin_window(body):
    prepares = list(re.finditer(r"\bnv_rs_rmapi_prepare\s*\(", body))
    if prepares:
        release = NODE_UNLOCK.search(body, prepares[-1].end())
        if release:
            lock = NODE_MUTEX.search(body, release.end())
            if lock:
                return release.end(), lock
    raise AssertionError("Missing prepare unlock or execute lock in nv_rs_rmapi_ioctl")


def pin_call_error(source):
    body = c_body(source, "nv_rs_rmapi_ioctl")
    if len(pin_calls(source)) != 1 or len(PIN_CALL.findall(body)) != 1:
        return f"Expected exactly one call to {PIN}, in nv_rs_rmapi_ioctl"
    start, lock = pin_window(body)
    if not start <= PIN_CALL.search(body).start() < lock.start():
        return "The page pin must follow the prepare unlock and precede the execute lock"


def pin_sources(files):
    name = re.compile(rb"\b" + PIN.encode() + rb"\b")
    return [str(path.relative_to(ROOT)) for path, data in files if name.search(data)]


def cleanup_error(body):
    label = re.search(r"^\s*out\s*:", body, re.M)
    if not label:
        return "Missing out label"
    cleanup = re.split(r"\breturn\b|^\s*\w+\s*:(?!:)", body[label.end():], maxsplit=1, flags=re.M)[0]
    guard = r"\bif\s*\(\s*pp\s*\.\s*token\s*&&\s*!\s*pp\s*\.\s*taken\s*\)\s*"
    if len(re.findall(UNPIN_TOKEN, body)) != 1 or not re.search(guard + r"(?:\{\s*)?" + UNPIN_TOKEN, cleanup):
        return "Missing guarded unpin of pp.token under out"


def has_skip_condition(body):
    return any(re.search(r"\b(node|can_revoke|is_some)\b", cond)
               for cond in re.findall(r"\b(?:if|match)\s+([^{}]+)\{", body))


def check_read_order(source):
    checked, offenders = set(), []
    for name, body in function_bodies(source).items():
        if name in RM_STEP:
            continue  # The RM closure has its own locking checks.
        read = RM_READ.search(body)
        if read:
            checked.add(name)
            if not 0 <= body.find("NodeTryGuard::") < read.start():
                offenders.append(name)
    return checked, offenders


NODE_GUARDS = (
    r"\blet\s+Some\((\w+)\)\s*=\s*" + BUSY_GUARD.pattern + r"\s*;",
    r"\blet\s+(\w+)\s*=\s*(?:unsafe\s*\{\s*)?(?:crate::rmapi_node::)?RmapiNodeLockGuard::acquire\(\)\s*\}?\s*;",
)


def node_locked_functions(source):
    """Functions whose every call site runs under the node mutex: a live node guard in the caller,
    the RM closure of a teardown entry point, or a caller that is itself locked at every site."""
    functions = dict(rust_functions(source))
    rm_closures = {}
    for name, body in function_bodies(source).items():
        if name in RM_STEP:
            args = teardown_arguments(body)
            if len(args) == 4 and body.find(args[2]) >= 0:
                start = body.find(args[2])
                rm_closures[f"nv_rs_uvm_iface_{name}"] = (start, start + len(args[2]))
    locked = set()
    while True:
        added = False
        for helper in set(functions) - locked:
            sites = [(caller, site) for caller, body in functions.items() if caller != helper
                     for site in re.finditer(rf"\b{helper}\s*\(", body)]
            if not sites:
                continue
            if all(caller in locked
                   or any(guard_covers(functions[caller], guard, site) for guard in NODE_GUARDS)
                   or (caller in rm_closures and rm_closures[caller][0] <= site.start() < rm_closures[caller][1])
                   for caller, site in sites):
                locked.add(helper)
                added = True
        if not added:
            return {name: functions[name] for name in locked}


def teardown_arguments(body):
    """Split the helper arguments at commas outside nested calls, blocks and closure parameters."""
    calls = list(re.finditer(r"\brun_teardown\s*\(", body))
    if len(calls) != 1:
        return []
    args = []
    start = calls[0].end()
    stack = []
    parameters = False
    for match in re.compile(r'"(?:\\.|[^"\\])*"|[()\[\]{},|]').finditer(body, start):
        char = match[0]
        if char in ("(", "{", "["):
            stack.append({"(": ")", "{": "}", "[": "]"}[char])
        elif stack and char == stack[-1]:
            stack.pop()
        elif not stack:
            if char == "|" and (parameters or body[start:match.start()].strip() in ("", "move")):
                parameters = not parameters
            elif not parameters and char in (",", ")"):
                arg = body[start:match.start()].strip()
                if arg:
                    args.append(arg)
                if char == ")":
                    return args
                start = match.end()
    return []


def teardown_errors(name, body):
    errors = []
    for pattern, message in (
        (r"\bLockGuard\s*::\s*acquire\b", "API guard in teardown"),
        (r"\bNodeTryGuard\b", "Node try guard in teardown"),
        (r"\bdrain_pending_unpins\b", "Pending unpin drain in teardown"),
    ):
        if re.search(pattern, body):
            errors.append(message)
    if has_skip_condition(body):
        errors.append("Conditional node skip")
    args = teardown_arguments(body)
    if len(args) != 4 or not all(re.match(r"(?:move\s+)?\|[^|]*\|", arg) for arg in args[1:]):
        errors.append("Expected snapshot, RM and bridge closures in run_teardown")
        return errors
    call = re.compile(rf"\b{RM_STEP[name]}\s*\(")
    if not call.search(args[2]) or len(call.findall(body)) != len(call.findall(args[2])):
        errors.append("RM operation must be inside the RM closure")
    if len(RM_READ.findall(body)) != len(RM_READ.findall(args[2])):
        errors.append("RM access outside the RM closure")
    bridge = re.compile(rf"\.\s*{name}\s*\(")
    if not bridge.search(args[3]) or len(bridge.findall(body)) != len(bridge.findall(args[3])):
        errors.append("Bridge operation must be inside the bridge closure")
    return errors


def snapshot_error(snapshot):
    """The snapshot must hand the captured handles to the RM step, not None."""
    names = re.findall(r"\b(\w+)\s*=\s*Some\s*\(\s*\(\s*owner\s*,\s*client\s*,\s*handle\s*,\s*gpu\s*\)\s*\)",
                       snapshot)
    if len(names) != 1:
        return "Snapshot must capture Some((owner, client, handle, gpu)) once"
    name = names[0]
    if re.search(r"\breturn\b", snapshot):
        return "Return in snapshot"
    if not re.search(rf"\b{name}\s*\}}\s*$", snapshot):
        return f"Snapshot must end with {name}"
    if len(re.findall(r"\bNone\b", snapshot)) != len(re.findall(rf"\blet\s+mut\s+{name}\s*=\s*None\b", snapshot)):
        return "None outside the snapshot initializer"


def identity_error(name, rm):
    """The RM step runs only when the identity check under the node mutex is OK."""
    check = re.search(
        r"\bif\s+crate::rmapi_node::uvm_bridge_same_object\s*\(\s*owner\s*,\s*client\s*,\s*handle\s*,\s*gpu\s*\)"
        r"\s*==\s*NvStatus::OK\s*\{", rm)
    if not check:
        return "Missing identity check"
    call = re.compile(rf"\b{RM_STEP[name]}\s*\(")
    if not call.search(block_body(rm, check.end())) or len(call.findall(rm)) != 1:
        return "RM operation outside the identity check"


def pin_status_error(body):
    if not re.search(rf"\bpp\s*\.\s*status\s*=\s*{PIN}\s*\(", body):
        return "The pin result must go to pp.status"


def lockdep_guard_error(body):
    guarded = (r"#\s*if(?:def\s+lockdep_assert_not_held|\s+defined\s*\(?\s*lockdep_assert_not_held\b)[^\n]*\n"
               r"\s*lockdep_assert_not_held\s*\(\s*&nv_rs_rmapi_lock\s*\)\s*;\s*#\s*endif")
    if not re.search(guarded, body):
        return "lockdep_assert_not_held must be guarded by its own macro"


def teardown_impl(source):
    definition = re.search(r"\bimpl\s+(?:\w+\s*::\s*)*TeardownLocks\s+for\s+(\w+)\s*\{", source)
    if definition:
        return definition[1], block_body(source, definition.end())


def blocking_lock_errors(source):
    implementation = teardown_impl(source)
    if not implementation:
        return ["Missing TeardownLocks implementation"]
    lock_type, impl = implementation
    node = dict(rust_functions(impl)).get("node_lock", "")
    errors = []
    if not re.search(r"\bnv_rs_rmapi_node_lock\s*\(", node):
        errors.append("Missing blocking node acquisition")
    if re.search(r"\bdrain_pending_unpins\s*\(", node):
        errors.append("Pending unpin drain in node_lock")

    use = re.compile(rf"\b{lock_type}\b|\b(?:node_lock|run_teardown)\s*\(")
    allowed = {f"nv_rs_uvm_iface_{name}" for name in RM_STEP}
    for name, body in rust_functions(source):
        if name in allowed:
            if not re.search(rf"\b{lock_type}\b", body):
                errors.append(f"Missing blocking teardown lock in {name}")
        elif use.search(body):
            errors.append(f"Blocking teardown lock used in {name}")
    return errors


class TestNodeLockOrder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = without_comments(SOURCE.read_text(encoding="utf-8"))
        cls.bodies = function_bodies(cls.source)
        cls.rmapi = without_comments(
            RMAPI_C.read_text(encoding="utf-8"), nested_block_comments=False
        )

    def test_modeset_irq_dispatch_does_not_block_on_rm_api(self):
        kernel = ROOT / "src/nvidia/kernel"
        functions = {}
        for path in ("ga10x_events.rs", "modeset_ffi.rs"):
            functions.update(rust_functions(without_comments((kernel / path).read_text(encoding="utf-8"))))
        reached = set()
        pending = ["ga10x_thread"]
        while pending:
            name = pending.pop()
            if name in reached:
                continue
            reached.add(name)
            body = functions[name]
            blocking = re.search(r"\b(?:LockGuard::acquire|nv_rs_rm_api_lock)\s*\(", body)
            self.assertIsNone(blocking, f"IRQ-thread modeset dispatch must not block on rm_api ({name})")
            pending.extend(call for call in re.findall(r"\b(\w+)\s*\(", body) if call in functions)
        self.assertIn("dispatch_modeset_pending", reached)

    def test_modeset_stop_clears_pending_masks_after_irq_close(self):
        path = ROOT / "src/nvidia/kernel/ga10x_events.rs"
        source = without_comments(path.read_text(encoding="utf-8"))
        stop = dict(rust_functions(source))["stop"]
        # The close may sit in an `if hardware_live` choice with nv_rs_irq_close_lost (upstream #777).
        close = re.search(r"\bnv_rs_irq_close\(irq\)", stop)
        self.assertIsNotNone(close, "stop() must close the IRQ")
        closed = re.search(r"\bif\s+closed\s*\{", stop[close.end():])
        self.assertIsNotNone(closed, "stop() must check that IRQ teardown succeeded")
        cleanup = block_body(stop, close.end() + closed.end())
        masks = ("vblank_pending", "hotplug_plug_pending", "hotplug_unplug_pending")
        missing = [mask for mask in masks if not re.search(
            rf"\be\.{mask}\s*\.store\(\s*0\s*,\s*Ordering::\w+\s*\)\s*;", cleanup
        )]
        self.assertFalse(missing, "stop() must clear after successful nv_rs_irq_close: " + ", ".join(missing))

    def test_bridge_rpc_holds_node_mutex(self):
        paths = {"set_page_directory": RM_STEP["unset_page_directory"], **RM_STEP}
        covered = 0
        for name, operation in paths.items():
            with self.subTest(path=name):
                body = self.bodies[name]
                call = re.compile(rf"\b{operation}\s*\(")
                calls = list(call.finditer(body))
                covered += len(calls)
                self.assertTrue(calls, f"Missing {operation} in {name}")
                if name == "set_page_directory":
                    binding = r"\blet\s+Some\((\w+)\)\s*=\s*" + BUSY_GUARD.pattern + r"\s*;"
                    for site in calls:
                        self.assertTrue(guard_covers(body, binding, site),
                                        f"{name} calls {operation} without a live node guard")
                else:
                    args = teardown_arguments(body)
                    self.assertTrue(len(args) == 4 and len(call.findall(args[2])) == len(calls),
                                    f"{name} must call {operation} in the node-locked RM closure")
        operation = re.compile(r"\b(?:" + "|".join(RM_STEP.values()) + r")\s*\(")
        # Helpers that make the RM call for callers holding the node mutex at every call site.
        locked = node_locked_functions(self.source)
        covered += sum(len(operation.findall(body)) for name, body in locked.items() if name not in self.bodies)
        self.assertEqual(covered, len(operation.findall(self.source)), "Unchecked bridge call site")

    def test_unguarded_helper_call_is_detected(self):
        helper = "set_duplicated_page_directory"
        self.assertIn(helper, node_locked_functions(self.source))
        body = self.bodies["set_page_directory"]
        statement = r"let\s+Some\(\w+\)\s*=\s*NodeTryGuard::acquire\(\)\s*else\s*\{[^{}]*\};"
        mutated, count = re.subn(statement, "", body, count=1)
        self.assertEqual(count, 1)
        self.assertNotIn(helper, node_locked_functions(self.source.replace(body, mutated, 1)))

    def test_access_bits_buffer_holds_node_mutex(self):
        source = without_comments((ROOT / "src/nvidia/kernel/gsp_bringup.rs").read_text(encoding="utf-8"))
        names = {"access_bits_buf_alloc", "access_bits_buf_free_for_session", "access_bits_buf_dump"}
        checked = set()
        for name, body in rust_functions(source):
            if name not in names:
                continue
            # The free sends its RPC through `session.free_access_bits(.., send_access_bits_free)`.
            call = re.search(r"\bengine\s*\.\s*rm_\w+\s*\("
                             r"|\bsession\s*\.\s*free_access_bits\s*\([^()]*\bsend_access_bits_free\s*\)", body)
            if call:
                checked.add(name)
                binding = r"\blet\s+(\w+)\s*=\s*NodeLockGuard::acquire\(\)\s*;"
                self.assertTrue(guard_covers(body, binding, call),
                                f"{name} needs a live node guard at its first engine RM call")
        self.assertEqual(checked, names)

    def test_release_holds_node_mutex(self):
        body = c_body(self.rmapi, "nv_rs_rmapi_release")
        events = re.findall(
            r"\b(?:(mutex_lock|mutex_unlock)\s*\(\s*&nv_rs_rmapi_lock\s*\)"
            r"|nv_rs_rmapi_lock_(acquire)\s*\(\s*\))"
            r"|\bnv_rs_rmapi_(close|gpu_release)\s*\(",
            body,
        )
        self.assertEqual(
            [("mutex_lock" if acq else lock) or call for lock, acq, call in events],
            ["mutex_lock", "close", "gpu_release", "mutex_unlock"],
        )

    def test_a_guard_before_rm_read(self):
        checked, offenders = check_read_order(self.source)
        required = set(SETUP) | {
            "dup_memory", "retain_channel_instance", "get_external_alloc_ptes",
            "get_external_alloc_phys_addrs",
        }
        self.assertFalse(required - checked, f"Missing RM reads in {sorted(required - checked)}")
        self.assertFalse(offenders, f"RM read before node guard in {', '.join(offenders)}")

    def test_b_setup_retries_before_mutation(self):
        offenders = []
        for name, mutation in SETUP.items():
            body = self.bodies.get(name, "")
            guard = BUSY_GUARD.search(body)
            if not guard or guard.end() > body.find(mutation):
                offenders.append(name)
        self.assertFalse(offenders, f"Missing retry guard before mutation in {', '.join(offenders)}")

    def test_c_teardown_reaches_bridge(self):
        offenders = []
        for name in RM_STEP:
            body = self.bodies.get(name, "")
            early_return = re.search(r"NodeTryGuard::\w+\([^()]*\)\s*else\s*\{\s*return\b", body)
            if "BUSY_RETRY" in body or early_return or not re.search(rf"\.\s*{name}\s*\(", body):
                offenders.append(name)
        self.assertFalse(offenders, f"Teardown can skip bridge in {', '.join(offenders)}")

    def test_d_no_blocking_locks(self):
        blocking = re.compile(r"\bnv_rs_rmapi_(?:node_)?lock\s*\(|\bRmapiNodeLockGuard\b")
        offenders = [name for name, body in self.bodies.items() if blocking.search(body)]
        self.assertFalse(offenders, f"Blocking lock in {', '.join(offenders)}")

    def test_e_removing_dup_memory_guard_is_detected(self):
        self.assertIn("dup_memory", self.bodies)
        body = self.bodies["dup_memory"]
        statement = r"let\s+Some\(\w+\)\s*=\s*NodeTryGuard::acquire\(\)\s*else\s*\{[^{}]*\};"
        mutated, count = re.subn(statement, "", body, count=1)
        self.assertEqual(count, 1)
        _, offenders = check_read_order(self.source.replace(body, mutated, 1))
        self.assertIn("dup_memory", offenders)

    def test_ioctl_pins_before_first_node_lock(self):
        self.assertIsNone(pin_call_error(self.rmapi))
        exempt = ROOT / "tests/vm/edu_adapter_test.c"
        for directory in (ROOT / "kernel-open", ROOT / "tests"):
            for path in directory.rglob("*"):
                if path.suffix in (".c", ".h") and path not in (RMAPI_C, exempt):
                    source = path.read_text(encoding="utf-8", errors="replace")
                    if PIN in source:
                        self.assertFalse(c_pin_calls(source), str(path.relative_to(ROOT)))
        # Wide and Unicode C char literals containing `"` (e.g. `L'"'`, `u'"'`, `U'"'`, `u8'"'`)
        # must not desync string scanning in `without_comments` / `strip_string_literals` and
        # mask a following pin call.
        for prefix in ("L", "u", "U", "u8"):
            rogue_comment = (
                f'void rogue(void) {{ int q = {prefix}\'"\'; const char *a = "/*"; '
                f'{PIN}(NULL, 0, NULL); const char *b = "*/"; }}\n'
            )
            self.assertEqual(
                len(c_pin_calls(rogue_comment)),
                1,
                f"C char literal {prefix}'\"' must not desync comment stripping and hide {PIN}",
            )
            rogue_strip = (
                f'void rogue(void) {{ int q = {prefix}\'"\'; '
                f'{PIN}(NULL, 0, NULL); const char *s = "x"; }}\n'
            )
            self.assertEqual(
                len(pin_calls(strip_string_literals(rogue_strip))),
                1,
                f"C char literal {prefix}'\"' must not open a bogus string that strips {PIN}",
            )

    def test_c_nested_opener_comment_does_not_hide_pin_call(self):
        rogue = f"/* outer /* inner */\nvoid rogue(void) {{ {PIN}(NULL, 0, NULL); }}\n"
        self.assertEqual(len(c_pin_calls(rogue)), 1)
        raw_rmapi = RMAPI_C.read_text(encoding="utf-8") + "\n" + rogue
        self.assertIn(
            "Expected exactly one call",
            pin_call_error(without_comments(raw_rmapi, nested_block_comments=False)) or "",
        )

    def test_pin_helper_checks_node_lock(self):
        body = c_body(self.rmapi, PIN)
        self.assertRegex(body, r"\blockdep_assert_not_held\s*\(\s*&nv_rs_rmapi_lock\s*\)")

    def test_no_pin_entry_in_src(self):
        offenders = pin_sources((p, p.read_bytes()) for p in (ROOT / "src").rglob("*") if p.is_file())
        self.assertFalse(offenders, f"Page pin entry under src: {', '.join(offenders)}")

    def test_ioctl_unpins_unclaimed_token_at_exit(self):
        self.assertIsNone(cleanup_error(c_body(self.rmapi, "nv_rs_rmapi_ioctl")))

    def test_moving_pin_after_mutex_is_detected(self):
        self.assertIsNone(pin_call_error(self.rmapi))
        body = c_body(self.rmapi, "nv_rs_rmapi_ioctl")
        call = re.search(rf"\b{PIN}\s*\([^;]*?\);", body)
        self.assertIsNotNone(call, "Missing ioctl pre-pin")
        moved = body[:call.start()] + "0;" + body[call.end():]
        _, lock = pin_window(moved)
        start = moved.index("{", lock.end()) + 1
        end = start + len(block_body(moved, start)) + 1
        mutated = moved[:end] + "\n" + call[0] + moved[end:]
        self.assertIn("precede the execute lock", pin_call_error(self.rmapi.replace(body, mutated, 1)) or "")

    def test_reintroducing_pin_extern_is_detected(self):
        path = ROOT / "src/nvidia/kernel/rmapi_memory.rs"
        memory = path.read_bytes()
        self.assertEqual(pin_sources([(path, memory)]), [])
        mutated = memory + f'\nunsafe extern "C" {{ fn {PIN}(); }}\n'.encode()
        self.assertEqual(pin_sources([(path, mutated)]), [str(path.relative_to(ROOT))])

    def test_removing_exit_unpin_is_detected(self):
        body = c_body(self.rmapi, "nv_rs_rmapi_ioctl")
        self.assertIsNone(cleanup_error(body))
        mutated, count = re.subn(UNPIN_TOKEN, ";", body)
        self.assertEqual(count, 1)
        self.assertEqual(cleanup_error(mutated), "Missing guarded unpin of pp.token under out")

    def test_s2_teardown_uses_rm_and_bridge_closures(self):
        for name in RM_STEP:
            with self.subTest(name=name):
                self.assertEqual(teardown_errors(name, self.bodies[name]), [])

    def test_s2_blocking_lock_is_private_to_teardown(self):
        self.assertEqual(blocking_lock_errors(self.source), [])

    def test_s2_snapshot_returns_handles(self):
        for name in RM_STEP:
            with self.subTest(name=name):
                args = teardown_arguments(self.bodies[name])
                self.assertEqual(len(args), 4)
                self.assertIsNone(snapshot_error(args[1]))

    def test_s2_rm_step_needs_identity_ok(self):
        for name in RM_STEP:
            with self.subTest(name=name):
                args = teardown_arguments(self.bodies[name])
                self.assertEqual(len(args), 4)
                self.assertIsNone(identity_error(name, args[2]))

    def test_ioctl_keeps_pin_status(self):
        self.assertIsNone(pin_status_error(c_body(self.rmapi, "nv_rs_rmapi_ioctl")))

    def test_pin_helper_assert_builds_without_macro(self):
        self.assertIsNone(lockdep_guard_error(c_body(self.rmapi, PIN)))

    def test_s2_teardown_helper_splits_locks(self):
        dispatch = without_comments(DISPATCH.read_text(encoding="utf-8"))
        helper = dict(rust_functions(dispatch)).get("run_teardown", "")
        self.assertRegex(helper, r"\bl\.node_lock\(\);\s*rm\(handles\);\s*l\.node_unlock\(\);")
        self.assertNotRegex(helper, r"\bnode_try_lock\b")
        operations = re.findall(r"\b(api_lock|api_unlock|node_lock|node_unlock)\s*\(", helper)
        self.assertEqual(operations, ["api_lock", "api_unlock", "node_lock", "node_unlock",
                                      "api_lock", "api_unlock"])

    def test_s2_conditional_stop_is_detected(self):
        name = "stop_channel"
        body = self.bodies[name]
        self.assertEqual(teardown_errors(name, body), [])
        rm = teardown_arguments(body)[2]
        # Keep the original closure parameters and put its whole operation under the guard.
        params = re.match(r"(?:move\s+)?\|[^|]*\|", rm)
        guarded = rm[:params.end()] + " { let node = Some(()); if node.is_some() { " + rm[params.end():] + " } }"
        self.assertEqual(teardown_errors(name, body.replace(rm, guarded, 1)), ["Conditional node skip"])

    def test_s2_acquiring_api_in_stop_is_detected(self):
        name = "stop_channel"
        body = self.bodies[name]
        self.assertEqual(teardown_errors(name, body), [])
        mutated = "let _guard = unsafe { LockGuard::acquire() };\n" + body
        self.assertEqual(teardown_errors(name, mutated), ["API guard in teardown"])

    def test_s2_draining_unpins_in_node_lock_is_detected(self):
        self.assertEqual(blocking_lock_errors(self.source), [])
        _, impl = teardown_impl(self.source)
        node = dict(rust_functions(impl))["node_lock"]
        mutated = impl.replace(node, node + "\nunsafe { drain_pending_unpins() };", 1)
        self.assertEqual(blocking_lock_errors(self.source.replace(impl, mutated, 1)),
                         ["Pending unpin drain in node_lock"])

    def test_s2_blocking_lock_in_dup_memory_is_detected(self):
        self.assertEqual(blocking_lock_errors(self.source), [])
        lock_type, _ = teardown_impl(self.source)
        body = self.bodies["dup_memory"]
        mutated = f"{lock_type}.node_lock();\n" + body
        self.assertEqual(blocking_lock_errors(self.source.replace(body, mutated, 1)),
                         ["Blocking teardown lock used in nv_rs_uvm_iface_dup_memory"])

    def test_gsprace_rm_ioctl_holds_node_mutex_during_dispatch(self):
        body = c_body(self.rmapi, "nv_rs_rmapi_ioctl")
        _, lock = pin_window(body)
        execute = re.search(r"\bnv_rs_rmapi_execute\s*\(", body)
        release = NODE_UNLOCK.search(body, lock.end())
        self.assertTrue(
            lock.end() < execute.start() < release.start(),
            "RM dispatch must use the same node mutex as the bridge RPCs",
        )

    def test_isrlock_pending_query_uses_atomic_device_snapshot(self):
        body = self.bodies["has_pending_non_replayable_faults"]
        self.assertNotRegex(
            body,
            r"\b(?:LockGuard|NodeTryGuard|iface_mut)\b",
            "Pending-fault query must not lock or borrow the registry in IRQ context",
        )
        self.assertIn("FAULT_DEVICE_HANDLES.contains(device)", body)
        for name in ("device_create", "device_destroy", "session_destroy"):
            self.assertIn(
                "FAULT_DEVICE_HANDLES.refresh(",
                self.bodies[name],
                f"{name} must publish the device table change",
            )

    def test_nativepramin_bridge_calls_hold_node_mutex(self):
        rmapi = without_comments((ROOT / "src/nvidia/kernel/rmapi_node.rs").read_text(encoding="utf-8"))
        helper = re.compile(r"uvm_hw_\w+|(?:setup|teardown)_p2p_mailbox_pair|with_uvm_backing")
        engine = re.compile(r"\bLIVE_ENGINES\b")
        node_guard = re.compile(r"\blet\s+_\w+\s*=\s*RmapiNodeLockGuard::acquire\(\)\s*;")
        helpers, missing = set(), set()
        for name, body in rust_functions(rmapi):
            use = engine.search(body)
            if not use or not (helper.fullmatch(name) or name in CALLER_HOLDS_NODE):
                continue
            helpers.add(name)
            lock = node_guard.search(body)
            if name in CALLER_HOLDS_NODE:
                if lock:
                    missing.add(f"{name} (second acquisition)")
            elif not lock or lock.end() > use.start():
                missing.add(name)
        self.assertGreater(len(helpers), 8, "Missing engine helpers")
        self.assertFalse(missing, f"Engine access without the node mutex: {', '.join(sorted(missing))}")
        try_guard = r"\blet\s+Some\((\w+)\)\s*=\s*" + BUSY_GUARD.pattern + r"\s*;"
        caller_holds = re.compile(r"\b(?:" + "|".join(CALLER_HOLDS_NODE) + r")\s*\(")
        checked, held = 0, set()
        for name, body in rust_functions(self.source):
            self.assertNotRegex(body, r"\bNativeEngineLocks\b", f"{name}: the bridge holds rm_api only")
            for call in NATIVE_CALL.finditer(body):
                checked += 1
                if guard_covers(body, try_guard, call):
                    missing.add(f"{name}: {call[0]}")
            for call in caller_holds.finditer(body):
                held.add(name)
                if not guard_covers(body, try_guard, call):
                    missing.add(f"{name}: {call[0]} without the node try guard")
        self.assertGreater(checked, 0, "Missing native engine call sites")
        self.assertEqual(
            held,
            {"nv_rs_uvm_iface_bind_channel_resources", "nv_rs_uvm_iface_set_page_directory"},
        )
        self.assertFalse(missing, f"Node mutex taken twice: {', '.join(sorted(missing))}")

    def test_x3_rm_ioctl_keeps_user_access_outside_node_mutex(self):
        body = c_body(self.rmapi, "nv_rs_rmapi_ioctl")
        user_access = re.compile(
            rf"\b(?:copy_(?:from|to)_user|mmap_\w+_lock\w*|vm_mmap|"
            rf"(?:nv_rs_)?(?:get|pin)_user_pages\w*|{PIN})\s*\("
        )
        for lock in NODE_MUTEX.finditer(body):
            release = NODE_UNLOCK.search(body, lock.end())
            self.assertIsNotNone(release, "Missing node mutex release")
            self.assertIsNone(
                user_access.search(body, lock.end(), release.start()),
                "User memory access may take mmap_lock under the node mutex",
            )

    def test_uvm_mmap_ffi_pgprot_and_vma_ops_hardening(self):
        # Regression: Rust lifetimes (`&'static`, `'a`) must not be scanned as char literals
        # while C char literals (`'}'`) still do not terminate blocks early.
        rust_lifetimes = dict(
            rust_functions(
                "fn first(a: &'static str) { let x = 1; }\n"
                "fn second<'a>(b: &'a str, c: &'static str) { let y = '}'; }\n"
            )
        )
        self.assertEqual(rust_lifetimes["first"].strip(), "let x = 1;")
        self.assertEqual(rust_lifetimes["second"].strip(), "let y = '}';")
        self.assertEqual(
            c_body("void f(void) { char ch = '}'; int z = 2; }\n", "f").strip(),
            "char ch = '}'; int z = 2;",
        )

        uvm_c = without_comments(
            (ROOT / "kernel-open/nvidia/uvm_node.c").read_text(encoding="utf-8"),
            nested_block_comments=False,
        )
        uvm_rs = without_comments((ROOT / "src/nvidia/kernel/uvm_node.rs").read_text(encoding="utf-8"))
        va_space_rs = without_comments((ROOT / "src/nvidia/src/uvm/va_space.rs").read_text(encoding="utf-8"))

        # 1. C/Rust FFI ABI & mapping-kind contract for nv_rs_uvm_file_mmap kind_out (0u / 2u).
        self.assertEqual(uvm_mmap_kind_abi_errors(uvm_c, uvm_rs, va_space_rs), [])

        # 2. Page inserts must take vma->vm_page_prot from nv_rs_uvm_page_prot(vma->vm_flags) and
        #    serialize its update through nv_rs_uvm_vma_prot_read_lock() held strictly across
        #    vm_insert_page(). The harness below covers which protections get _PAGE_DIRTY.
        prot_helper = c_body(uvm_c, "nv_rs_uvm_vma_prot_read_lock")
        self.assertNotRegex(prot_helper, r"_PAGE_DIRTY", "nv_rs_uvm_page_prot decides on _PAGE_DIRTY")
        self.assertRegex(
            prot_helper,
            r"(?s)nv_rs_uvm_page_prot\s*\(\s*vma->vm_flags\s*\).*down_read\s*\(\s*lock\s*\).*"
            r"up_read\s*\(\s*lock\s*\).*down_write\s*\(\s*lock\s*\).*"
            r"vma->vm_page_prot\s*=\s*target_prot\s*;.*downgrade_write\s*\(\s*lock\s*\)",
            "nv_rs_uvm_vma_prot_read_lock must serialize vm_page_prot updates under down_write/downgrade_write",
        )
        self.assertEqual(uvm_insert_page_errors(uvm_c), [])

        # 3. Every active UVM vm_operations_struct must handle .open, .close, and .fault,
        #    and eager ops must define .mremap to revoke transferred PTEs before source unmap.
        for ops_name, required_hooks in (
            ("nv_rs_uvm_vm_ops", (".open", ".close", ".fault")),
            ("nv_rs_uvm_vm_ops_eager", (".open", ".close", ".mremap", ".fault")),
        ):
            m = re.search(rf"\b{ops_name}\s*=\s*\{{", uvm_c)
            self.assertIsNotNone(m, f"Missing {ops_name}")
            ops_body = block_body(uvm_c, m.end())
            for hook in required_hooks:
                self.assertIn(hook, ops_body, f"{ops_name} must define {hook}")

        # 4 & 5. Open-path unconditional initialization, fork PTE preservation (VM_WIPEONFORK +
        #    < 6.9 fallback), semaphore/eager split revocation of both pieces before notifying Rust,
        #    and post-split vma->vm_private_data restoration on success.
        self.assertEqual(uvm_vma_ops_hardening_errors(uvm_c), [])

        # 6. Empty-VMA close must not pass length 0 to unmap_mapping_range() (which zaps to EOF).
        zap_span_body = c_body(uvm_c, "nv_rs_uvm_zap_file_va_span")
        self.assertRegex(
            zap_span_body,
            r"(?s)full_start\s*>=\s*full_end\s*\)\s*return\s*;.*unmap_mapping_range\s*\(",
            "nv_rs_uvm_zap_file_va_span must guard unmap_mapping_range against empty spans",
        )
        zap_body = c_body(uvm_c, "nv_rs_uvm_zap_vma_file_range")
        self.assertIn("nv_rs_uvm_zap_file_va_span", zap_body)
        self.assertNotIn("unmap_mapping_range", zap_body)
        close_body = c_body(uvm_c, "nv_rs_uvm_vma_close")
        self.assertIn("nv_rs_uvm_zap_vma_file_range", close_body)
        self.assertNotIn("unmap_mapping_range", close_body)

        # 7. FFI ABI match for nv_rs_uvm_file_vma_unsplit, nv_rs_uvm_file_vma_remap_cpu and
        #    nv_rs_uvm_file_vma_closed.
        self.assertRegex(
            uvm_c,
            r"\bextern\s+void\s+nv_rs_uvm_file_vma_unsplit\s*\(\s*void\s*\*\s*file\s*,\s*u64\s+boundary\s*\)\s*;",
        )
        self.assertRegex(
            uvm_rs,
            r"\bfn\s+nv_rs_uvm_file_vma_unsplit\s*\(\s*file\s*:\s*\*mut\s+UvmFile\s*,\s*boundary\s*:\s*u64\s*\)\s*\{",
        )
        self.assertRegex(
            uvm_c,
            r"\bextern\s+int\s+nv_rs_uvm_file_vma_remap_cpu\s*\(\s*void\s*\*\s*file\s*,\s*void\s*\*\s*vma\s*,\s*u64\s+start\s*,\s*u64\s+end\s*\)\s*;",
        )
        self.assertRegex(
            uvm_rs,
            r"\bfn\s+nv_rs_uvm_file_vma_remap_cpu\s*\(\s*file\s*:\s*\*mut\s+UvmFile\s*,\s*vma\s*:\s*\*mut\s+c_void\s*,\s*start\s*:\s*u64\s*,\s*end\s*:\s*u64\s*,?\s*\)\s*->\s*i32",
        )
        self.assertRegex(
            uvm_c,
            r"\bextern\s+bool\s+nv_rs_uvm_file_vma_closed\s*\(\s*void\s*\*\s*file\s*,\s*u64\s+start\s*,\s*u64\s+end\s*,\s*bool\s+exiting\s*,\s*u64\s*\*\s*enclosing_start\s*,\s*u64\s*\*\s*enclosing_end\s*\)\s*;",
        )
        self.assertRegex(
            uvm_rs,
            r"\bfn\s+nv_rs_uvm_file_vma_closed\s*\(\s*file\s*:\s*\*mut\s+UvmFile\s*,\s*start\s*:\s*u64\s*,\s*end\s*:\s*u64\s*,\s*exiting\s*:\s*bool\s*,\s*enclosing_start\s*:\s*\*mut\s+u64\s*,\s*enclosing_end\s*:\s*\*mut\s+u64\s*,?\s*\)\s*->\s*bool",
        )

    def test_uvm_vma_ops_hardening_mutations_are_detected(self):
        uvm_c = without_comments(
            (ROOT / "kernel-open/nvidia/uvm_node.c").read_text(encoding="utf-8"),
            nested_block_comments=False,
        )
        uvm_rs = without_comments((ROOT / "src/nvidia/kernel/uvm_node.rs").read_text(encoding="utf-8"))
        va_space_rs = without_comments((ROOT / "src/nvidia/src/uvm/va_space.rs").read_text(encoding="utf-8"))
        self.assertEqual(uvm_mmap_kind_abi_errors(uvm_c, uvm_rs, va_space_rs), [])
        self.assertEqual(uvm_insert_page_errors(uvm_c), [])
        self.assertEqual(uvm_vma_ops_hardening_errors(uvm_c), [])

        def mutate_once(src, old, new):
            self.assertIn(old, src, f"Mutation anchor missing: {old!r}")
            return src.replace(old, new, 1)

        def assert_rejected(check, src, old, new, expected):
            """`check` must report exactly `expected` for the mutant, not some unrelated error."""
            self.assertEqual(check(mutate_once(src, old, new)), [expected], f"mutation {old!r} -> {new!r}")

        def kind_errors_c(src):
            return uvm_mmap_kind_abi_errors(src, uvm_rs, va_space_rs)

        def kind_errors_rs(src):
            return uvm_mmap_kind_abi_errors(uvm_c, uvm_rs, src)

        def reject_insert(old, new, expected):
            assert_rejected(uvm_insert_page_errors, uvm_c, old, new, f"nv_rs_uvm_insert_page must {expected}")

        def reject_vma_ops(old, new, expected):
            assert_rejected(uvm_vma_ops_hardening_errors, uvm_c, old, new, expected)

        # Mapping-kind constant drift (replacement, arithmetic suffix, or active mismatch with an
        # inactive `#if 0` decoy) on C or Rust side must fail.
        c_kind_err = "uvm_node.c must have a single unconditional #define "
        for bad_c_eager in (
            "#define NV_RS_UVM_VMA_EAGER     1u",
            "#define NV_RS_UVM_VMA_EAGER     2u + 1u",
            "#define NV_RS_UVM_VMA_EAGER     1u\n#if 0\n#define NV_RS_UVM_VMA_EAGER     2u\n#endif",
            "#if 0\n#define NV_RS_UVM_VMA_EAGER     2u\n#endif",
            "#define NV_RS_UVM_VMA_EAGER     2u\n#undef NV_RS_UVM_VMA_EAGER",
        ):
            assert_rejected(
                kind_errors_c, uvm_c, "#define NV_RS_UVM_VMA_EAGER     2u", bad_c_eager,
                c_kind_err + "NV_RS_UVM_VMA_EAGER 2u",
            )
        for bad_c_sem in (
            "#define NV_RS_UVM_VMA_SEMAPHORE 1u",
            "#define NV_RS_UVM_VMA_SEMAPHORE 0u + 1u",
            "#define NV_RS_UVM_VMA_SEMAPHORE 1u\n#if 0\n#define NV_RS_UVM_VMA_SEMAPHORE 0u\n#endif",
            "#define NV_RS_UVM_VMA_SEMAPHORE 0u\n#undef NV_RS_UVM_VMA_SEMAPHORE",
        ):
            assert_rejected(
                kind_errors_c, uvm_c, "#define NV_RS_UVM_VMA_SEMAPHORE 0u", bad_c_sem,
                c_kind_err + "NV_RS_UVM_VMA_SEMAPHORE 0u",
            )
        for bad_rs_managed in ("}) if s == start => 1,", "}) if s == start => 2 + 1,"):
            assert_rejected(
                kind_errors_rs, va_space_rs, "}) if s == start => 2,", bad_rs_managed,
                "managed_range_kind_at must return exact literal 2 for RangeKind::Managed",
            )
        assert_rejected(
            kind_errors_rs, va_space_rs, "_ => 0,", "_ => 0 + 1,",
            "managed_range_kind_at must return exact literal 0 for non-managed ranges",
        )

        # Moving up_read(prot_lock) before vm_insert_page() must fail.
        insert_call = "    rc = vm_insert_page(vma, (unsigned long)addr, page);\n"
        insert_unlock = "    if (prot_lock)\n        up_read(prot_lock);"
        insert_locked = insert_call + insert_unlock
        reject_insert(
            insert_locked,
            f"{insert_unlock}\n{insert_call}",
            "call vm_insert_page strictly between prot_lock acquire and up_read(prot_lock)",
        )
        # Conditional exit (return or goto) between vm_insert_page() and up_read(prot_lock) leaks
        # the read lock and must fail; an extra vm_insert_page() after up_read(prot_lock) must fail.
        exit_err = "not return or goto between prot_lock acquire and up_read(prot_lock)"
        reject_insert(insert_locked, f"{insert_call}    if (rc)\n        return rc;\n{insert_unlock}", exit_err)
        reject_insert(insert_locked, f"{insert_call}    if (rc)\n        goto out;\n{insert_unlock}\nout:", exit_err)
        assert_rejected(
            uvm_insert_page_errors, uvm_c, insert_locked, f"{insert_locked}\n{insert_call}",
            "every vm_insert_page() call in nv_rs_uvm_insert_page must lie strictly between"
            " prot_lock acquire and release",
        )
        for bad_stmt in (
            "prot_lock = NULL;",
            "prot_lock += 1;",
            "prot_lock++;",
            "(prot_lock) = NULL;",
            "((prot_lock) ) = NULL;",
            "( (prot_lock) ) += 1;",
            "++prot_lock;",
            "--prot_lock;",
            "(void)&prot_lock;",
            "(void)&(prot_lock);",
        ):
            reject_insert(
                insert_locked,
                f"{insert_call}    {bad_stmt}\n{insert_unlock}",
                "not reassign prot_lock between acquire and up_read(prot_lock)",
            )
        for ok_stmt in (
            "if (prot_lock == NULL) {}",
            "if (vma && prot_lock) {}",
        ):
            self.assertEqual(
                uvm_insert_page_errors(
                    mutate_once(uvm_c, insert_locked, f"{insert_call}    {ok_stmt}\n{insert_unlock}")
                ),
                [],
                f"expected uvm_insert_page_errors to allow: {ok_stmt}",
            )
        # Nested decoy unlock (or decoy acquire) must never narrow `crit` to hide an early exit.
        reject_insert(
            insert_locked,
            f"{insert_call}    if (0) {{ if (prot_lock) up_read(prot_lock); }}\n    if (rc) return rc;\n{insert_unlock}",
            "contain exactly one up_read(prot_lock) release",
        )
        acquire = "prot_lock = nv_rs_uvm_vma_prot_read_lock(vma);"
        reject_insert(
            acquire, f"if (0) {{ {acquire} }}\n    {acquire}", "contain exactly one prot_lock acquire"
        )
        # Member-access acquire (other->prot_lock / other.prot_lock) must not satisfy local lock_pat.
        acquire_err = "acquire prot_lock, call vm_insert_page, and release prot_lock"
        for member, expected in (
            ("other->", acquire_err),
            ("other -> ", "assign local prot_lock directly (not a member/expression)"),
            ("other.", acquire_err),
        ):
            reject_insert(acquire, member + acquire, expected)
        # Unconditional early exit before prot_lock acquire or before split must fail,
        # while guarded exits such as unbraced `if (!nv_rs_uvm_vma_open_prepare(...)) return;` pass.
        reject_insert(acquire, f"return 0;\n    {acquire}", acquire_err)
        for stmt in ("rc = nv_rs_uvm_file_vma_split(", "new_ctx = nv_rs_uvm_vma_ctx_alloc("):
            reject_vma_ops(
                stmt, f"return;\n        {stmt}", "nv_rs_uvm_vma_open_eager must call nv_rs_uvm_file_vma_split"
            )

        # Wrapping open-path init in braced or unbraced `if (0)` (including with single-quoted
        # char literals like `'}'` that must not perturb brace depth) must fail with the exact
        # error for that statement (not via premature block truncation).
        for stmt, expected_err in (
            (
                "init_rwsem(&handle->vma_prot_lock);",
                "nv_rs_uvm_open must unconditionally execute init_rwsem(&handle->vma_prot_lock)",
            ),
            (
                "file->f_mapping = handle->mapping;",
                "nv_rs_uvm_open must unconditionally execute file->f_mapping = handle->mapping",
            ),
        ):
            for wrapped in (f"if (0) {{ {stmt} }}", f"if (0) {stmt}", f"if (0) {{ char c = '}}'; {stmt} }}"):
                reject_vma_ops(stmt, wrapped, expected_err)

        # Disabling or detaching the empty-VMA guard in nv_rs_uvm_zap_file_va_span must fail.
        zap_guard_src = "if (!vma || !vma->vm_file || !vma->vm_file->f_mapping || full_start >= full_end)\n        return;"
        for bad_guard in (zap_guard_src.replace("full_start >= full_end", "0"), f"if (0) {{ {zap_guard_src} }}"):
            reject_vma_ops(
                zap_guard_src,
                bad_guard,
                "nv_rs_uvm_zap_file_va_span must unconditionally return early when full_start >= full_end",
            )

        # Conditionally skipping VM_WIPEONFORK in mmap or fork helper must fail.
        mmap_flags = "nv_rs_vm_flags_set(vma, VM_MIXEDMAP | VM_DONTEXPAND | VM_DONTCOPY | VM_WIPEONFORK);"
        reject_vma_ops(
            mmap_flags,
            f"if (0) {{ {mmap_flags} }}",
            "nv_rs_uvm_mmap must unconditionally set VM_DONTCOPY | VM_WIPEONFORK before nv_rs_uvm_file_mmap",
        )
        fork_flags = "nv_rs_vm_flags_set(vma, VM_WIPEONFORK);"
        reject_vma_ops(
            fork_flags,
            f"if (0) {{ {fork_flags} }}",
            "nv_rs_uvm_disable_forked_vma must unconditionally set VM_WIPEONFORK flag",
        )

        # Dropping or disabling legacy < 6.9 guards, zap, or remap fallback (or reordering error
        # disable/close) must fail.
        legacy_guard_src = "if (!had_wipeonfork && vma->vm_file && vma->vm_file->f_mapping && vma->vm_start < vma->vm_end)"
        for bad_guard in (legacy_guard_src.replace("&&", "&& 0 &&", 1), f"if (0) {legacy_guard_src}"):
            reject_vma_ops(
                legacy_guard_src,
                bad_guard,
                "nv_rs_uvm_disable_forked_vma missing unconditional pre-6.9 !had_wipeonfork fallback block",
            )
        legacy_zap = (
            f"{legacy_guard_src} {{\n"
            "        nv_rs_uvm_zap_vma_file_range(vma);"
        )
        reject_vma_ops(
            legacy_zap,
            f"{legacy_guard_src} {{",
            "pre-6.9 fork fallback must unconditionally zap child range before parent remap guard",
        )
        remap_guard_src = (
            "if (handle && original && original->vm_mm &&\n"
            "            original->vm_ops != &nv_rs_uvm_vm_ops_disabled)"
        )
        for bad_guard in (remap_guard_src.replace("&&", "&& 0 &&", 1), f"if (0) {remap_guard_src}"):
            reject_vma_ops(
                remap_guard_src,
                bad_guard,
                "pre-6.9 fork fallback must remap whenever the parent VMA is still enabled",
            )
        remap_call = "rc = nv_rs_uvm_file_vma_remap_cpu("
        remap_call_src = (
            f"            {remap_call}handle->state, original,\n"
            "                                              (u64)original->vm_start,\n"
            "                                              (u64)original->vm_end);"
        )
        for old, new in (
            (remap_call_src, f"            if (0) {{\n{remap_call_src}\n            }}"),
            (remap_call_src, f"            if (0)\n{remap_call_src}"),
            (remap_call, "rc = 0; (void)("),
        ):
            reject_vma_ops(
                old, new, "pre-6.9 fork fallback must unconditionally remap parent CPU PTEs and handle remap error"
            )
        legacy_err_disable = (
            "if (rc) {\n"
            "                nv_rs_uvm_disable_vma(original);"
        )
        reject_vma_ops(
            legacy_err_disable,
            "if (rc) {",
            "pre-6.9 remap error must disable original VMA before nv_rs_uvm_close_vma_range_locked",
        )

        # Semaphore split: removing nv_rs_uvm_disable_vma(vma) or moving revocations after Rust close must fail.
        sem_pair = "nv_rs_uvm_disable_vma(vma);\n    nv_rs_uvm_disable_vma(original);"
        for remaining in ("nv_rs_uvm_disable_vma(original);", ""):
            reject_vma_ops(
                sem_pair,
                remaining,
                "nv_rs_uvm_vma_open_semaphore must revoke both vma and original before"
                " nv_rs_uvm_close_vma_range_locked",
            )
        sem_close = "nv_rs_uvm_close_vma_range_locked(handle, original, false);"
        reject_vma_ops(
            f"{sem_pair}\n    {sem_close}",
            f"{sem_close}\n    {sem_pair}",
            "nv_rs_uvm_vma_open_semaphore must revoke both split pieces before notifying Rust",
        )

        # Eager non-split move: calling nv_rs_uvm_disable_vma(vma) (which zaps original) must fail,
        # and dropping .mremap zap must fail.
        reject_vma_ops(
            "        nv_rs_uvm_detach_vma(vma);\n        return;",
            "        nv_rs_uvm_disable_vma(vma);\n        return;",
            "nv_rs_uvm_vma_open_eager non-split branch must detach vma without zapping original",
        )
        reject_vma_ops(
            "    nv_rs_uvm_zap_vma_file_range(new_vma);\n    return 0;",
            "    return 0;",
            "nv_rs_uvm_vma_mremap_eager must unconditionally zap new_vma file range",
        )
        # So must any early exit in front of that zap.
        reject_vma_ops(
            "    nv_rs_uvm_zap_vma_file_range(new_vma);\n    return 0;",
            "    if (!new_vma->vm_private_data)\n        return 0;\n"
            "    nv_rs_uvm_zap_vma_file_range(new_vma);\n    return 0;",
            "nv_rs_uvm_vma_mremap_eager must zap every moved VMA, without a condition",
        )
        # Close fallback: skipping the enclosing-span zap or doing it after the whole-span close must fail.
        fallback_zap = "        nv_rs_uvm_zap_file_va_span(vma, full_start, full_end);\n"
        fallback_close = (
            "        mutex_lock(&nv_rs_uvm_lock);\n"
            "        nv_rs_uvm_file_vma_closed(handle->state, full_start, full_end, false, NULL, NULL);\n"
            "        mutex_unlock(&nv_rs_uvm_lock);\n"
        )
        for bad_fallback in (fallback_close, fallback_close + fallback_zap):
            reject_vma_ops(
                fallback_zap + fallback_close,
                bad_fallback,
                "nv_rs_uvm_close_vma_range_locked fallback must zap enclosing span before whole-span close",
            )

        # Eager split: moving vma->vm_private_data = new_ctx before split or wrapping in if (0) must fail,
        # and removing either disable_vma in the error path must fail.
        eager_restore = "    vma->vm_private_data = new_ctx;\n}"
        publish_err = (
            "nv_rs_uvm_vma_open_eager must unconditionally publish vma->vm_private_data = new_ctx after split succeeds"
        )
        reject_vma_ops(eager_restore, "    if (0) { vma->vm_private_data = new_ctx; }\n}", publish_err)
        assert_rejected(
            uvm_vma_ops_hardening_errors,
            mutate_once(uvm_c, eager_restore, "}"),
            "rc = nv_rs_uvm_file_vma_split(",
            "vma->vm_private_data = new_ctx;\n        rc = nv_rs_uvm_file_vma_split(",
            publish_err,
        )
        for remaining in ("nv_rs_uvm_disable_vma(original);", "nv_rs_uvm_disable_vma(vma);"):
            reject_vma_ops(
                "nv_rs_uvm_disable_vma(original);\n        nv_rs_uvm_disable_vma(vma);",
                remaining,
                "nv_rs_uvm_vma_open_eager split error must revoke both original and vma"
                " before nv_rs_uvm_close_vma_range_locked and return",
            )

    def test_uvm_vma_ops_behavioral_c_harness(self):
        cc = (
            shutil.which(os.environ.get("CC") or "cc")
            or shutil.which("cc")
            or shutil.which("gcc")
            or shutil.which("clang")
        )
        if not cc:
            self.skipTest("no host C compiler available")
        raw_c = (ROOT / "kernel-open/nvidia/uvm_node.c").read_text(encoding="utf-8")

        def slice_span(start_marker: str, end_marker: str) -> str:
            s = raw_c.index(start_marker)
            e = raw_c.index(end_marker, s)
            return raw_c[s:e]

        part_lock_with_node = slice_span(
            "static int nv_rs_uvm_take_node_lock(",
            "bool nv_rs_uvm_drain_deferred_work(",
        )
        part_vm_flags = "".join(
            line
            for line in (ROOT / "kernel-open/nvidia/nv_rs_vm_flags.h").read_text(encoding="utf-8").splitlines(True)
            if not line.startswith("#include")
        )
        part_open_insert = slice_span("struct nv_rs_uvm_handle {", "/* nvidia_rs extension")
        part_vma_ops = slice_span(
            "static vm_fault_t nv_rs_uvm_vm_fault_sigbus(",
            "static const struct file_operations nv_rs_uvm_fops =",
        )

        harness = r"""
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef uint8_t u8;
typedef uint32_t u32;
typedef uint64_t u64;
typedef int64_t loff_t;
typedef unsigned long vm_flags_t;
typedef unsigned int vm_fault_t;
typedef struct { unsigned long pgprot; } pgprot_t;
#define pgprot_val(x) ((x).pgprot)
#ifdef CONFIG_X86
#define __pgprot(x) ((pgprot_t) { (x) })
#define _PAGE_RW    0x002UL /* what vm_get_page_prot() below makes of VM_WRITE */
#define _PAGE_DIRTY 0x040UL
#define PRESET_DIRTY _PAGE_DIRTY
#else
#define PRESET_DIRTY 0UL
#endif

#define KERNEL_VERSION(a, b, c) (((a) << 16) + ((b) << 8) + (c))
#define PAGE_SHIFT 12
#define PAGE_SIZE (1UL << PAGE_SHIFT)
#define ilog2(n) (31 - __builtin_clz(n))
#define ARCH_KMALLOC_MINALIGN 64
#define GFP_KERNEL_ACCOUNT 0
#define __GFP_ZERO 1
#define __GFP_NOWARN 2
#define __GFP_DIRECT_RECLAIM 4
#define EINVAL 22
#define EAGAIN 11
#define ENOMEM 12
#define EBADFD 77
#define ESRCH 3
#define EFAULT 14
#define EBUSY 16
#define ERESTARTSYS 512
#define VM_READ       0x0001UL
#define VM_WRITE      0x0002UL
#define VM_SHARED     0x0008UL
#define VM_DONTEXPAND 0x0010UL
#define VM_MIXEDMAP   0x0020UL
#define VM_DONTCOPY   0x0040UL
#define VM_WIPEONFORK 0x0080UL
#define VM_FAULT_SIGBUS 2u
#define NV_RS_UVM_VMA_SEMAPHORE 0u
#define NV_RS_UVM_VMA_EAGER     2u
#define pr_info(...) do { } while (0)

struct page { int dummy; };
struct address_space_operations { int dummy; };
struct inode;
struct address_space {
    struct inode *host;
    const struct address_space_operations *a_ops;
    int inited;
};
struct inode { struct address_space *i_mapping; };
struct file_operations { int dummy; };
static const struct file_operations nv_rs_uvm_fops;
struct file {
    struct address_space *f_mapping;
    void *private_data;
    const struct file_operations *f_op;
    int f_count; /* counted only where a test sets it */
};
typedef struct { int v; } atomic_t;
struct mm_struct { int id; atomic_t mm_users; int mm_count; };
struct task_struct { struct mm_struct *mm; };
static struct task_struct g_task;
static struct task_struct *current = &g_task;
static void atomic_set(atomic_t *a, int v) { a->v = v; }
static int atomic_read(const atomic_t *a) { return a->v; }
struct vm_fault { int dummy; };
struct vm_area_struct;
struct vm_operations_struct {
    void (*open)(struct vm_area_struct *vma);
    void (*close)(struct vm_area_struct *vma);
    int (*mremap)(struct vm_area_struct *vma);
    vm_fault_t (*fault)(struct vm_fault *vmf);
};
struct vm_area_struct {
    unsigned long vm_start;
    unsigned long vm_end;
    unsigned long vm_pgoff;
    vm_flags_t vm_flags;
    pgprot_t vm_page_prot;
    struct mm_struct *vm_mm;
    struct file *vm_file;
    const struct vm_operations_struct *vm_ops;
    void *vm_private_data;
};
struct rw_semaphore {
    int inited;
    int readers;
    int writers;
    int down_read_calls;
    int down_write_calls;
    int downgrade_calls;
};
struct mutex { int locked; };
static struct mutex nv_rs_uvm_lock;
static int g_rmapi_lock;

static void init_rwsem(struct rw_semaphore *s) { memset(s, 0, sizeof(*s)); s->inited = 1; }
static void down_read(struct rw_semaphore *s) {
    assert(s->inited && s->writers == 0);
    s->readers++;
    s->down_read_calls++;
}
static void up_read(struct rw_semaphore *s) {
    assert(s->readers > 0);
    s->readers--;
}
static void down_write(struct rw_semaphore *s) {
    assert(s->inited && s->readers == 0 && s->writers == 0);
    s->writers++;
    s->down_write_calls++;
}
static void downgrade_write(struct rw_semaphore *s) {
    assert(s->writers == 1 && s->readers == 0);
    s->writers = 0;
    s->readers = 1;
    s->downgrade_calls++;
}

static int g_lock_interruptible_fail = 0;
static void mutex_lock(struct mutex *m) { assert(!m->locked); m->locked = 1; }
static int mutex_trylock(struct mutex *m) {
    if (m->locked) return 0;
    m->locked = 1;
    return 1;
}
static int mutex_lock_interruptible(struct mutex *m) {
    if (g_lock_interruptible_fail) return -4;
    mutex_lock(m);
    return 0;
}
static void mutex_unlock(struct mutex *m) { assert(m->locked); m->locked = 0; }
static void nv_rs_rmapi_node_lock(void) { assert(!g_rmapi_lock); g_rmapi_lock = 1; }
static int nv_rs_rmapi_node_lock_interruptible(void) { nv_rs_rmapi_node_lock(); return 0; }
static void nv_rs_rmapi_node_unlock(void) { assert(g_rmapi_lock); g_rmapi_lock = 0; }
static bool nv_rs_runtime_engines(void) { return false; }

/* The references a VA space's mm file holds. The last mmput() runs exit_mmap() and the last fput() runs
 * .release, both of which take nv_rs_uvm_lock themselves: neither may be called with a lock held. */
static void (*g_exit_mmap)(struct mm_struct *mm);
static int nv_rs_uvm_release_entry(struct inode *inode, struct file *file);
/* The entry gate (entry_gate.h): a task may sleep there, so it comes with no lock held. */
static int g_gate_depth;
static void nv_rs_gate_enter_release(void) { assert(!nv_rs_uvm_lock.locked && !g_rmapi_lock); g_gate_depth++; }
static void nv_rs_gate_exit(void) { assert(g_gate_depth > 0); g_gate_depth--; }
static void mmdrop(struct mm_struct *mm) {
    assert(!nv_rs_uvm_lock.locked && !g_rmapi_lock && mm->mm_count > 0);
    mm->mm_count--;
}
static void mmput(struct mm_struct *mm) {
    assert(!nv_rs_uvm_lock.locked && !g_rmapi_lock && atomic_read(&mm->mm_users) > 0);
    if (--mm->mm_users.v == 0 && g_exit_mmap)
        g_exit_mmap(mm);
}
static void fput(struct file *file) {
    assert(!nv_rs_uvm_lock.locked && !g_rmapi_lock && file->f_count > 0);
    if (--file->f_count == 0)
        assert(nv_rs_uvm_release_entry(NULL, file) == 0);
}

static int g_kalloc_live;
static int g_kalloc_fail_in; /* the allocation that fails from here, 1-based; 0 none */
static bool kalloc_fails(void) { return g_kalloc_fail_in && --g_kalloc_fail_in == 0; }
static void *kzalloc(size_t sz, int gfp) {
    (void)gfp;
    void *p = kalloc_fails() ? NULL : calloc(1, sz);
    if (p) g_kalloc_live++;
    return p;
}
static void *kvmalloc(size_t sz, int gfp) {
    (void)gfp;
    void *p = kalloc_fails() ? NULL : malloc(sz);
    if (p) g_kalloc_live++;
    return p;
}
static void kfree(void *p) {
    if (p) {
        assert(g_kalloc_live > 0);
        g_kalloc_live--;
    }
    free(p);
}
static void kvfree(void *p) {
    if (p) {
        assert(g_kalloc_live > 0);
        g_kalloc_live--;
    }
    free(p);
}
static void address_space_init_once(struct address_space *m) { m->inited = 1; }
static struct page *virt_to_page(void *p) { return (struct page *)p; }
static struct page g_pages[256];
static u32 g_pages_used, g_page_allocs;
static struct page *alloc_pages(int gfp, unsigned int order) {
    struct page *head = &g_pages[g_pages_used];
    (void)gfp;
    if (g_pages_used + (1u << order) > 256)
        return NULL;
    g_page_allocs++;
    g_pages_used += 1u << order;
    return head;
}
static struct page *alloc_page(int gfp) { return alloc_pages(gfp, 0); }
static void split_page(struct page *page, unsigned int order) { (void)page; (void)order; }
static void *page_address(struct page *page) { return page; }
static pgprot_t vm_get_page_prot(vm_flags_t f) {
    pgprot_t p = { (f & (VM_READ | VM_WRITE)) | 0x100UL };
    return p;
}
__attribute__((unused)) /* Linux < 6.3 has no vm_flags_set(). */
static void vm_flags_set(struct vm_area_struct *vma, vm_flags_t f) { vma->vm_flags |= f; }
__attribute__((unused))
static void vm_flags_clear(struct vm_area_struct *vma, vm_flags_t f) { vma->vm_flags &= ~f; }

/* Event trace & injectable stub state. */
static int g_zap_count;
static struct address_space *g_zap_mappings[16];
static loff_t g_zap_offs[16];
static loff_t g_zap_lens[16];
static int g_insert_count;
static int g_insert_fail_at; /* 1-based, 0 never */
static int g_insert_saw_reader_held;
static int g_split_rc;
static int g_split_calls;
static u64 g_last_split_boundary;
#define MAX_LIVE_SPLITS 4
static int g_live_splits;
static int g_unsplit_calls;
static u64 g_last_unsplit_boundary;
static int g_close_calls;
static int g_exiting_close_calls;
static u64 g_last_close_start;
static u64 g_last_close_end;
static int g_close_saw_zaps;
static int g_partial_close_calls;
static bool g_partial_close_expected; /* no .close may cut through a range, except in the forced case 9 */
static bool g_split_noop; /* a split reports success and does nothing: only to force a partial close */
static int g_remap_calls;
static int g_remap_rc;
static void *g_last_remap_vma;
static u64 g_last_remap_start, g_last_remap_end;
static bool g_remap_saw_live_ptes;
static u8 g_mmap_kind;
static int g_mmap_rc;
static int g_release_calls;
static int g_mm_shutdown_calls;
static bool g_mmap_same_mm;

/* File-offset-indexed per-VMA PTE model: detects accidental revocation of a
 * surviving source VMA when unmap_mapping_range() is called on a shared offset. */
struct pte_slot {
    struct vm_area_struct *vma;
    bool live;
};
static struct pte_slot g_ptes[32];
static int g_pte_count;
static int g_close_saw_live_ptes_for_vma_idx = -1;
static bool g_close_observed_target_pte_live;

static int pte_register(struct vm_area_struct *vma, bool live) {
    assert(g_pte_count < 32);
    int idx = g_pte_count++;
    g_ptes[idx].vma = vma;
    g_ptes[idx].live = live;
    return idx;
}

static bool pte_is_live(struct vm_area_struct *vma) {
    for (int i = 0; i < g_pte_count; ++i) {
        if (g_ptes[i].vma == vma)
            return g_ptes[i].live;
    }
    return false;
}

static void pte_set_live(struct vm_area_struct *vma, bool live) {
    for (int i = 0; i < g_pte_count; ++i) {
        if (g_ptes[i].vma == vma) {
            g_ptes[i].live = live;
            return;
        }
    }
    pte_register(vma, live);
}

static void reset_trace(void) {
    g_zap_count = 0;
    g_insert_count = 0;
    g_insert_fail_at = 0;
    g_insert_saw_reader_held = 0;
    g_split_rc = 0;
    g_split_calls = 0;
    g_last_split_boundary = 0;
    g_live_splits = 0;
    g_unsplit_calls = 0;
    g_last_unsplit_boundary = 0;
    g_close_calls = 0;
    g_exiting_close_calls = 0;
    g_last_close_start = 0;
    g_last_close_end = 0;
    g_close_saw_zaps = 0;
    g_partial_close_calls = 0;
    g_split_noop = false;
    g_remap_calls = 0;
    g_remap_rc = 0;
    g_last_remap_vma = NULL;
    g_last_remap_start = g_last_remap_end = 0;
    g_remap_saw_live_ptes = false;
    g_mmap_kind = NV_RS_UVM_VMA_EAGER;
    g_mmap_rc = 0;
    g_lock_interruptible_fail = 0;
    g_release_calls = 0;
    g_mm_shutdown_calls = 0;
    g_mmap_same_mm = false;
    g_pte_count = 0;
    g_close_saw_live_ptes_for_vma_idx = -1;
    g_close_observed_target_pte_live = false;
}

static void unmap_mapping_range(struct address_space *m, loff_t off, loff_t len, int even_cows) {
    (void)even_cows;
    assert(m != NULL);
    assert(len > 0);
    if (g_zap_count < 16) {
        g_zap_mappings[g_zap_count] = m;
        g_zap_offs[g_zap_count] = off;
        g_zap_lens[g_zap_count] = len;
    }
    g_zap_count++;
    loff_t zap_end = off + len;
    for (int i = 0; i < g_pte_count; ++i) {
        struct vm_area_struct *v = g_ptes[i].vma;
        if (!v || !v->vm_file || v->vm_file->f_mapping != m || v->vm_start >= v->vm_end)
            continue;
        loff_t v_off = (loff_t)v->vm_pgoff << PAGE_SHIFT;
        loff_t v_end = v_off + (loff_t)(v->vm_end - v->vm_start);
        if (v_off < zap_end && v_end > off)
            g_ptes[i].live = false;
    }
}

/* The managed ranges of the Rust tables. */
struct managed_range { void *file; u64 start, end; };
static struct managed_range g_ranges[32];
static void range_add(void *file, u64 start, u64 end) {
    struct managed_range *free_slot = NULL;
    for (int i = 0; i < 32; ++i) {
        struct managed_range *r = &g_ranges[i];
        if (!r->file)
            free_slot = r;
        assert(r->file != file || r->end <= start || end <= r->start);
    }
    assert(free_slot);
    *free_slot = (struct managed_range) { file, start, end };
}
static bool range_exists(void *file, u64 start, u64 end) {
    for (int i = 0; i < 32; ++i)
        if (g_ranges[i].file == file && g_ranges[i].start == start && g_ranges[i].end == end)
            return true;
    return false;
}

static const unsigned char g_uvm_file_template[64] = { 0 };
static size_t nv_rs_uvm_file_size(void) { return sizeof(g_uvm_file_template); }
static size_t nv_rs_uvm_file_align(void) { return 8; }
static const void *nv_rs_uvm_file_template(void) { assert(!g_rmapi_lock); return g_uvm_file_template; }
static int g_file_init_rc;
static int nv_rs_uvm_file_init(void *state) { assert(g_rmapi_lock && state); return g_file_init_rc; }
static void nv_rs_uvm_file_release(void *state) {
    assert(g_rmapi_lock && nv_rs_uvm_lock.locked && state);
    for (int i = 0; i < 32; ++i)
        if (g_ranges[i].file == state)
            g_ranges[i].file = NULL;
    g_release_calls++;
}
static void nv_rs_uvm_file_mm_shutdown(void *state) {
    assert(g_rmapi_lock && nv_rs_uvm_lock.locked && state);
    g_mm_shutdown_calls++;
}
static int nv_rs_uvm_file_mmap(void *file, void *vma, u64 start, u64 end, u64 off,
                               bool shared_rw, bool same_mm, u8 *kind_out) {
    (void)vma; (void)off; (void)shared_rw;
    assert(nv_rs_uvm_lock.locked);
    g_mmap_same_mm = same_mm;
    if (g_mmap_rc == 0 && g_mmap_kind == NV_RS_UVM_VMA_EAGER)
        range_add(file, start, end);
    if (g_mmap_rc == 0 && kind_out)
        *kind_out = g_mmap_kind;
    return g_mmap_rc;
}
/* As in Rust when it is out of memory: whole ranges close, a close that cuts through a range changes
 * nothing and answers the span around it. A close of a dying process frees nothing and completes. */
static bool nv_rs_uvm_file_vma_closed(void *file, u64 start, u64 end, bool exiting,
                                      u64 *enclosing_start, u64 *enclosing_end) {
    u64 full_start = start, full_end = end;
    assert(nv_rs_uvm_lock.locked);
    if (exiting) {
        assert(start < end && enclosing_start && enclosing_end);
        g_exiting_close_calls++;
        return true;
    }
    g_close_calls++;
    g_last_close_start = start;
    g_last_close_end = end;
    g_close_saw_zaps = g_zap_count;
    if (g_close_saw_live_ptes_for_vma_idx >= 0 && g_close_saw_live_ptes_for_vma_idx < g_pte_count)
        g_close_observed_target_pte_live = g_ptes[g_close_saw_live_ptes_for_vma_idx].live;
    for (int i = 0; i < 32; ++i) {
        struct managed_range *r = &g_ranges[i];
        if (r->file != file || r->end <= start || end <= r->start)
            continue;
        full_start = r->start < full_start ? r->start : full_start;
        full_end = r->end > full_end ? r->end : full_end;
    }
    if (full_start != start || full_end != end) {
        assert(g_partial_close_expected && enclosing_start && enclosing_end);
        g_partial_close_calls++;
        *enclosing_start = full_start;
        *enclosing_end = full_end;
        return false;
    }
    for (int i = 0; i < 32; ++i)
        if (g_ranges[i].file == file && g_ranges[i].start < end && g_ranges[i].end > start)
            g_ranges[i].file = NULL;
    return true;
}
/* A split takes one of the few free range slots until it is undone, as in the Rust table. */
static int nv_rs_uvm_file_vma_split(void *file, u64 boundary) {
    assert(nv_rs_uvm_lock.locked);
    g_split_calls++;
    g_last_split_boundary = boundary;
    if (g_split_rc == 0 && g_live_splits == MAX_LIVE_SPLITS)
        return -ENOMEM;
    if (g_split_rc || g_split_noop)
        return g_split_rc;
    g_live_splits++;
    for (int i = 0; i < 32; ++i) {
        struct managed_range *r = &g_ranges[i];
        if (r->file == file && r->start < boundary && boundary < r->end) {
            u64 end = r->end;
            r->end = boundary;
            range_add(file, boundary, end);
            break;
        }
    }
    return 0;
}
static void nv_rs_uvm_file_vma_unsplit(void *file, u64 boundary) {
    struct managed_range *lower = NULL, *upper = NULL;
    assert(nv_rs_uvm_lock.locked);
    g_unsplit_calls++;
    g_last_unsplit_boundary = boundary;
    if (!boundary)
        return;
    g_live_splits--;
    for (int i = 0; i < 32; ++i) {
        if (g_ranges[i].file == file && g_ranges[i].end == boundary)
            lower = &g_ranges[i];
        if (g_ranges[i].file == file && g_ranges[i].start == boundary)
            upper = &g_ranges[i];
    }
    assert(lower && upper);
    lower->end = upper->end;
    upper->file = NULL;
}
/* As in Rust: a success has inserted the pages of [start, end) into `vma`, and only there. */
__attribute__((unused))
static int nv_rs_uvm_file_vma_remap_cpu(void *file, void *vma, u64 start, u64 end) {
    const struct vm_area_struct *v = vma;
    (void)file;
    assert(nv_rs_uvm_lock.locked);
    g_remap_calls++;
    g_last_remap_vma = vma;
    g_last_remap_start = start;
    g_last_remap_end = end;
    g_remap_saw_live_ptes = pte_is_live(vma);
    if (g_remap_rc == 0 && start <= v->vm_start && v->vm_end <= end)
        pte_set_live(vma, true);
    return g_remap_rc;
}

/* H3 primitives used by the part of uvm_node.c this harness includes; the tests here
 * exercise the VMA/mm lifecycle, not the HMM retire or fault-worker paths. */
struct nv_rs_hmm_pte_slot;
struct nv_rs_hmm_notifier;
#ifndef IS_ENABLED
#define IS_ENABLED(x) 0
#endif
typedef struct { int locked; } spinlock_t;
typedef struct { int dummy; } wait_queue_head_t;
struct list_head { struct list_head *next, *prev; };
#define LIST_HEAD(name) struct list_head name = { &(name), &(name) }
#define list_entry(ptr, type, member) ((type *)((char *)(ptr) - __builtin_offsetof(type, member)))
static void INIT_LIST_HEAD(struct list_head *l) { l->next = l; l->prev = l; }
static void list_add(struct list_head *n, struct list_head *head) {
    n->next = head->next; n->prev = head; head->next->prev = n; head->next = n;
}
static void list_add_tail(struct list_head *n, struct list_head *head) {
    n->prev = head->prev; n->next = head; head->prev->next = n; head->prev = n;
}
static void list_del(struct list_head *e) {
    e->prev->next = e->next; e->next->prev = e->prev; e->next = e->prev = NULL;
}
static void list_splice_tail_init(struct list_head *list, struct list_head *head) {
    struct list_head *first, *last, *at;
    if (list->next == list)
        return;
    first = list->next; last = list->prev; at = head->prev;
    first->prev = at; at->next = first; last->next = head; head->prev = last;
    INIT_LIST_HEAD(list);
}
#define list_for_each_entry(pos, head, member) \
    for (pos = list_entry((head)->next, __typeof__(*pos), member); &pos->member != (head); \
         pos = list_entry(pos->member.next, __typeof__(*pos), member))
#define list_for_each_entry_safe(pos, n, head, member) \
    for (pos = list_entry((head)->next, __typeof__(*pos), member), \
         n = list_entry(pos->member.next, __typeof__(*pos), member); \
         &pos->member != (head); pos = n, n = list_entry(n->member.next, __typeof__(*n), member))
#define DECLARE_BITMAP(name, bits) unsigned long name[((bits) + 63) / 64]
static void bitmap_zero(unsigned long *dst, unsigned int nbits) {
    memset(dst, 0, ((nbits + 63) / 64) * sizeof(unsigned long));
}
static bool bitmap_empty(const unsigned long *src, unsigned int nbits) {
    unsigned int i;
    for (i = 0; i < (nbits + 63) / 64; i++)
        if (src[i])
            return false;
    return true;
}
static void set_bit(unsigned long nr, unsigned long *addr) { addr[nr / 64] |= 1UL << (nr % 64); }
static void clear_bit(unsigned long nr, unsigned long *addr) { addr[nr / 64] &= ~(1UL << (nr % 64)); }
static bool test_bit(unsigned long nr, const unsigned long *addr) {
    return (addr[nr / 64] & (1UL << (nr % 64))) != 0;
}
static int test_and_set_bit(unsigned long nr, unsigned long *addr) {
    int old = test_bit(nr, addr);
    set_bit(nr, addr);
    return old;
}
static int test_and_clear_bit(unsigned long nr, unsigned long *addr) {
    int old = test_bit(nr, addr);
    clear_bit(nr, addr);
    return old;
}
static void spin_lock_init(spinlock_t *l) { l->locked = 0; }
static void spin_lock(spinlock_t *l) { assert(!l->locked); l->locked = 1; }
static void spin_unlock(spinlock_t *l) { assert(l->locked); l->locked = 0; }
static void init_waitqueue_head(wait_queue_head_t *q) { (void)q; }
#define wait_event(wq, cond) do { (void)(wq); assert(cond); } while (0)
static void wake_up(wait_queue_head_t *q) { (void)q; }
#define WARN_ON(c) ((c) ? (fprintf(stderr, "WARN_ON\n"), 1) : 0)
#define READ_ONCE(x) (x)
#define WRITE_ONCE(x, v) ((x) = (v))
#define min(a, b) ((a) < (b) ? (a) : (b))
#define max(a, b) ((a) > (b) ? (a) : (b))
#define min_t(t, a, b) ((t)(a) < (t)(b) ? (t)(a) : (t)(b))
#define pr_err_ratelimited(...) do { } while (0)
static void *kvzalloc(unsigned long size, int gfp) { (void)gfp; return calloc(1, size); }
static void mmap_read_lock(struct mm_struct *mm) { (void)mm; }
static int mmap_read_trylock(struct mm_struct *mm) { (void)mm; return 1; }
static void mmap_read_unlock(struct mm_struct *mm) { (void)mm; }
static void cond_resched(void) { }
static void msleep(unsigned int ms) { (void)ms; }
static void nv_rs_hmm_lock(void) { }
static void nv_rs_hmm_unlock(void) { }
static u64 nv_rs_hmm_dma_map(u32 gpu, u64 pfn, void **dev) { (void)gpu; (void)pfn; (void)dev; return 0; }
static void nv_rs_hmm_dma_unmap(void *dev, u64 dma) { (void)dev; (void)dma; }
static void nv_rs_hmm_pfn_get(u64 pfn) { (void)pfn; }
static void nv_rs_hmm_pfn_put(u64 pfn) { (void)pfn; }
static bool nv_rs_hmm_pfn_writable(u64 pfn) { (void)pfn; return false; }
static int nv_rs_hmm_notifier_insert(struct mm_struct *mm, u64 start, u64 size, u64 cookie,
                                     struct nv_rs_hmm_notifier **out) {
    (void)mm; (void)start; (void)size; (void)cookie; (void)out; return 0;
}
static int nv_rs_hmm_notifier_remove(struct nv_rs_hmm_notifier *n) { (void)n; return 0; }
static bool nv_rs_hmm_register_mm(struct mm_struct *mm) { (void)mm; return false; }
static int nv_rs_hmm_register_mm_try(struct mm_struct *mm) { (void)mm; return -16; }
static int nv_rs_hmm_range_fault(struct nv_rs_hmm_notifier *n, u64 addr, u32 npages, bool write,
                                 u64 *pfn, unsigned long *seq) {
    (void)n; (void)addr; (void)npages; (void)write; (void)pfn; (void)seq; return -EFAULT;
}
static bool nv_rs_hmm_read_retry(struct nv_rs_hmm_notifier *n, unsigned long seq) {
    (void)n; (void)seq; return true;
}
static int nv_rs_hmm_vma_check(struct mm_struct *mm, u64 addr, u64 *start, u64 *end, bool *writable,
                               bool *io_pfnmap) {
    (void)mm; (void)addr; (void)start; (void)end; (void)writable; (void)io_pfnmap; return -EFAULT;
}
static int nv_rs_rmapi_node_trylock(void) { if (g_rmapi_lock) return 0; g_rmapi_lock = 1; return 1; }
bool nv_rs_uvm_hmm_clear_pte(const struct nv_rs_hmm_pte_slot *slot, u32 gpu_id) { (void)slot; (void)gpu_id; return false; }
bool nv_rs_uvm_hmm_tlb_invalidate(u32 gpu_id) { (void)gpu_id; return false; }
bool nv_rs_uvm_hmm_gpu_ending(u32 gpu_id) { (void)gpu_id; return false; }
void nv_rs_uvm_hmm_prepare(u32 gpu_id, u64 va_space, u64 address) {
    (void)gpu_id; (void)va_space; (void)address;
}
void nv_rs_uvm_file_refuse_pageable(void *file) { (void)file; }
bool nv_rs_uvm_hmm_next(void **state, u32 *gpu_id, u64 *va_space, u64 *address, bool *write,
                        bool *migrations) {
    (void)state; (void)gpu_id; (void)va_space; (void)address; (void)write; (void)migrations; return false;
}
u32 nv_rs_uvm_hmm_resolved(u32 gpu_id, u64 va_space, u64 address, bool write, u64 dma, bool video,
                           bool writable, bool requeue, struct nv_rs_hmm_pte_slot *slot) {
    (void)gpu_id; (void)va_space; (void)address; (void)write; (void)dma; (void)video;
    (void)writable; (void)requeue; (void)slot; return 0;
}
/* HMM H4 (migration to video memory): off in the harness (uvm_hmm_migration defaults to false), so no device memory
 * is ever set up; the stubs only let the slice compile */
#define DEFINE_MUTEX(name) struct mutex name
#define module_param_named(name, var, type, perm)
#define MODULE_PARM_DESC(name, desc)
#define pr_warn(...) do { } while (0)
static bool list_empty(const struct list_head *head) { return head->next == head; }
#define NV_RS_HMM_MIGRATE_NONE 0
#define NV_RS_HMM_MIGRATE_COPY 1
#define NV_RS_HMM_MIGRATE_SAME 2
#ifndef ENODEV
#define ENODEV 19
#endif
#ifndef ETIMEDOUT
#define ETIMEDOUT 110
#endif
struct nv_rs_hmm_devmem;
struct nv_rs_hmm_migration;
struct nv_rs_hmm_root;
static void nv_rs_hmm_devmem_set_dead(struct nv_rs_hmm_devmem *devmem) { (void)devmem; }
static bool nv_rs_hmm_devmem_dead(const struct nv_rs_hmm_devmem *devmem) { (void)devmem; return true; }
static bool nv_rs_hmm_devmem_has_roots(struct nv_rs_hmm_devmem *devmem) { (void)devmem; return false; }
static struct nv_rs_hmm_root *nv_rs_hmm_root_alloc(void) { return NULL; }
static void nv_rs_hmm_root_free(struct nv_rs_hmm_root *root) { (void)root; }
static void nv_rs_hmm_kept_release(u32 gpu_id) { (void)gpu_id; }
static int nv_rs_hmm_devmem_get(u32 gpu_id, u64 size, struct nv_rs_hmm_devmem **out) {
    (void)gpu_id; (void)size; (void)out; return -EFAULT;
}
static void nv_rs_hmm_devmem_put(struct nv_rs_hmm_devmem *devmem) { (void)devmem; }
static int nv_rs_hmm_devmem_add_root(struct nv_rs_hmm_devmem *devmem, struct nv_rs_hmm_root *root, u64 offset,
                                     u32 handle) {
    (void)devmem; (void)root; (void)offset; (void)handle; return -EFAULT;
}
static int nv_rs_hmm_devmem_alloc_page(struct nv_rs_hmm_devmem *devmem, u64 *offset) {
    (void)devmem; (void)offset; return -EFAULT;
}
static void nv_rs_hmm_devmem_free_page(struct nv_rs_hmm_devmem *devmem, u64 offset) { (void)devmem; (void)offset; }
static bool nv_rs_hmm_devmem_take_empty_root(struct nv_rs_hmm_devmem *devmem, u64 *offset, u32 *handle) {
    (void)devmem; (void)offset; (void)handle; return false;
}
static bool nv_rs_hmm_must_use_sysmem(struct mm_struct *mm, u64 addr) { (void)mm; (void)addr; return true; }
static struct nv_rs_hmm_migration *nv_rs_hmm_migration_alloc(void) { return NULL; }
static void nv_rs_hmm_migration_free(struct nv_rs_hmm_migration *m) { (void)m; }
static int nv_rs_hmm_migrate_setup(struct nv_rs_hmm_migration *m, const struct nv_rs_hmm_devmem *devmem,
                                   struct mm_struct *mm, u64 addr, const void *block) {
    (void)m; (void)devmem; (void)mm; (void)addr; (void)block; return -EFAULT;
}
static void nv_rs_hmm_migrate_keep(struct nv_rs_hmm_migration *m, u32 gpu_id, void *dev, u64 dma) {
    (void)m; (void)gpu_id; (void)dev; (void)dma;
}
static bool nv_rs_hmm_migrate_reserve_keep(struct nv_rs_hmm_migration *m) { (void)m; return false; }
static u64 nv_rs_hmm_migrate_src_dma(const struct nv_rs_hmm_migration *m, u32 gpu_id, void **dev_out) {
    (void)m; (void)gpu_id; (void)dev_out; return 0;
}
static void nv_rs_hmm_migrate_dst(struct nv_rs_hmm_migration *m, struct nv_rs_hmm_devmem *devmem, u64 offset) {
    (void)m; (void)devmem; (void)offset;
}
static bool nv_rs_hmm_migrate_commit(struct nv_rs_hmm_migration *m) { (void)m; return false; }
static void nv_rs_hmm_migrate_finalize(struct nv_rs_hmm_migration *m) { (void)m; }
static u64 nv_rs_hmm_migrate_same_offset(const struct nv_rs_hmm_migration *m, const struct nv_rs_hmm_devmem *devmem) {
    (void)m; (void)devmem; return 0;
}
static u64 nv_rs_hmm_devmem_hmm_pfn(const struct nv_rs_hmm_devmem *devmem, u64 offset) {
    (void)devmem; (void)offset; return 0;
}
static void nv_rs_hmm_devmem_set_block(struct nv_rs_hmm_devmem *devmem, u64 offset, void *block) {
    (void)devmem; (void)offset; (void)block;
}
static void nv_rs_hmm_pfn_unlink(u64 hmm_pfn, void *block) { (void)hmm_pfn; (void)block; }
static void nv_rs_hmm_migrate_drop_dst(struct nv_rs_hmm_migration *m) { (void)m; }
static u32 nv_rs_hmm_devmem_evict(struct nv_rs_hmm_devmem *devmem,
                                  bool (*evictable)(void *block, u64 hmm_pfn, void *ctx), void *ctx, bool rm_locked) {
    (void)devmem; (void)evictable; (void)ctx; (void)rm_locked; return 0;
}
static int nv_rs_uvm_hmm_vram_root_alloc(u32 gpu_id, u64 *offset, u32 *handle) {
    (void)gpu_id; (void)offset; (void)handle; return -EFAULT;
}
static void nv_rs_uvm_hmm_vram_root_free(u32 gpu_id, u32 handle) { (void)gpu_id; (void)handle; }
static bool nv_rs_uvm_hmm_vram_roots_held(u32 gpu_id) { (void)gpu_id; return false; }
static int nv_rs_uvm_hmm_copy(u32 gpu_id, u64 dst, bool dst_video, u64 src, bool src_video, u64 size) {
    (void)gpu_id; (void)dst; (void)dst_video; (void)src; (void)src_video; (void)size; return -EFAULT;
}
u64 nv_rs_uvm_hmm_vram_bytes(u32 gpu_id) { (void)gpu_id; return 0; }
void nv_rs_uvm_hmm_requeue_resolving(void) { }
bool nv_rs_uvm_hmm_pending(void) { return false; }
static int vm_insert_page(struct vm_area_struct *vma, unsigned long addr, struct page *page);
#ifdef NV_RS_HAVE_VM_INSERT_PAGES
static int vm_insert_pages(struct vm_area_struct *vma, unsigned long addr, struct page **pages,
                           unsigned long *num);
#endif
""" + part_vm_flags + "\n" + part_lock_with_node + "\n" + part_open_insert + "\n" + part_vma_ops + r"""
static int vm_insert_page(struct vm_area_struct *vma, unsigned long addr, struct page *page) {
    struct nv_rs_uvm_handle *h = vma->vm_file ? vma->vm_file->private_data : NULL;
    (void)addr; (void)page;
#ifdef CONFIG_X86
    /* as the warning in pfn_pte() */
    assert((pgprot_val(vma->vm_page_prot) & (_PAGE_DIRTY | _PAGE_RW)) != _PAGE_DIRTY);
#endif
    g_insert_count++;
    if (h && h->vma_prot_lock.readers == 1 && h->vma_prot_lock.writers == 0)
        g_insert_saw_reader_held++;
    pte_set_live(vma, true);
    return g_insert_count == g_insert_fail_at ? -EINVAL : 0;
}
#ifdef NV_RS_HAVE_VM_INSERT_PAGES
/* Leaves the pages it did not get to in *num, as in Linux. */
static int vm_insert_pages(struct vm_area_struct *vma, unsigned long addr, struct page **pages,
                           unsigned long *num) {
    for (; *num; (*num)--, addr += PAGE_SIZE, pages++) {
        int rc = vm_insert_page(vma, addr, *pages);
        if (rc)
            return rc;
    }
    return 0;
}
#endif

/* The VMAs exit_mmap() closes in section 12, in the mm it is called for. */
static struct vm_area_struct *g_exit_vmas[4];
static int g_exit_mmap_calls;
static void exit_mmap_closes_vmas(struct mm_struct *mm) {
    g_exit_mmap_calls++;
    for (int i = 0; i < 4; ++i) {
        struct vm_area_struct *vma = g_exit_vmas[i];
        if (!vma)
            continue;
        assert(vma->vm_mm == mm && vma->vm_file->private_data != NULL);
        pte_set_live(vma, false); /* unmap_vmas() */
        if (vma->vm_ops && vma->vm_ops->close)
            vma->vm_ops->close(vma);
        assert(vma->vm_private_data == NULL);
        fput(vma->vm_file);
        g_exit_vmas[i] = NULL;
    }
}

int main(void) {
    struct address_space_operations aops = { 0 };
    struct address_space inode_map = { .a_ops = &aops };
    struct inode inode = { .i_mapping = &inode_map };
    struct file f1 = { 0 }, f2 = { 0 };
    struct mm_struct mm_parent = { .id = 1, .mm_users = { 1 } }, mm_child = { .id = 2, .mm_users = { 1 } };
    struct mm_struct mm_dying = { .id = 3, .mm_users = { 1 } };
    struct page fake_page = { 0 };

    /* 1. Per-file address_space isolation at identical offsets. */
    assert(nv_rs_uvm_open(&inode, &f1) == 0);
    assert(nv_rs_uvm_open(&inode, &f2) == 0);
    assert(f1.f_mapping != NULL && f2.f_mapping != NULL && f1.f_mapping != f2.f_mapping);

    reset_trace();
    struct vm_area_struct v1 = {
        .vm_start = 0x10000, .vm_end = 0x14000, .vm_pgoff = 0x10,
        .vm_flags = VM_SHARED | VM_READ | VM_WRITE, .vm_mm = &mm_parent, .vm_file = &f1
    };
    struct vm_area_struct v2 = {
        .vm_start = 0x10000, .vm_end = 0x14000, .vm_pgoff = 0x10,
        .vm_flags = VM_SHARED | VM_READ | VM_WRITE, .vm_mm = &mm_parent, .vm_file = &f2
    };
    assert(nv_rs_uvm_mmap(&f1, &v1) == 0);
    assert(v1.vm_ops == &nv_rs_uvm_vm_ops_eager);
    assert((v1.vm_flags & (VM_MIXEDMAP | VM_DONTEXPAND | VM_DONTCOPY | VM_WIPEONFORK)) ==
           (VM_MIXEDMAP | VM_DONTEXPAND | VM_DONTCOPY | VM_WIPEONFORK));
    assert(nv_rs_uvm_mmap(&f2, &v2) == 0);

    /* Closing v1 zaps ONLY f1.f_mapping, leaving f2.f_mapping untouched. */
    v1.vm_ops->close(&v1);
    assert(g_zap_count == 1 && g_zap_mappings[0] == f1.f_mapping);
    assert(g_close_calls == 1 && g_close_saw_zaps == 1);

    /* 2. An empty VMA (vm_start == vm_end) never reaches unmap_mapping_range(len=0), neither
     *    through .close (rollback path, case 10) nor through the zap helper itself. */
    reset_trace();
    struct vm_area_struct v_empty = v2;
    v_empty.vm_end = v_empty.vm_start;
    v_empty.vm_private_data = nv_rs_uvm_vma_ctx_alloc(&v_empty);
    assert(v_empty.vm_private_data != NULL);
    v_empty.vm_ops->close(&v_empty);
    nv_rs_uvm_zap_vma_file_range(&v_empty);
    assert(g_zap_count == 0);
    assert(g_close_calls == 0 && g_unsplit_calls == 1 && g_last_unsplit_boundary == 0);
    assert(v_empty.vm_private_data == NULL);

    /* 3. nv_rs_uvm_insert_page rwsem upgrade + vm_page_prot from vm_flags + read lock held across insert. */
    reset_trace();
    struct nv_rs_uvm_handle *h2 = f2.private_data;
    v2.vm_page_prot.pgprot = 0xdeadUL;
    assert(nv_rs_uvm_insert_page(&v2, 0x10000, &fake_page) == 0);
    assert(g_insert_count == 1 && g_insert_saw_reader_held == 1);
    assert(v2.vm_page_prot.pgprot == (vm_get_page_prot(v2.vm_flags).pgprot | PRESET_DIRTY));
    assert(h2->vma_prot_lock.down_write_calls == 1 && h2->vma_prot_lock.downgrade_calls == 1);
    assert(h2->vma_prot_lock.readers == 0 && h2->vma_prot_lock.writers == 0);
    /* Second insert matches prot: fast read-lock path without write upgrade. */
    assert(nv_rs_uvm_insert_page(&v2, 0x11000, &fake_page) == 0);
    assert(h2->vma_prot_lock.down_write_calls == 1 && g_insert_saw_reader_held == 2);

    /* 3a. mprotect(PROT_READ) keeps the preset dirty bit in vm_page_prot (x86 pgprot_modify()).
     * The next insert must not use that value; writable again, the preset comes back. */
    for (int batch = 0; batch < 2; batch++) {
        struct vm_area_struct v = v2;
        void *cpu[1] = { NULL };

        g_pages_used = 0;
        v.vm_flags &= ~VM_WRITE;
        v.vm_page_prot.pgprot = vm_get_page_prot(v.vm_flags).pgprot | PRESET_DIRTY;
        assert((batch ? nv_rs_uvm_alloc_insert_pages(&v, v.vm_start, cpu, 1)
                      : nv_rs_uvm_insert_page(&v, v.vm_start, &fake_page)) == 0);
        assert(v.vm_page_prot.pgprot == vm_get_page_prot(v.vm_flags).pgprot);
        v.vm_flags |= VM_WRITE;
        assert((batch ? nv_rs_uvm_alloc_insert_pages(&v, v.vm_start, cpu, 1)
                      : nv_rs_uvm_insert_page(&v, v.vm_start, &fake_page)) == 0);
        assert(v.vm_page_prot.pgprot == (vm_get_page_prot(v.vm_flags).pgprot | PRESET_DIRTY));
    }

    /* 3b. The batch insert follows the same rule: one read lock over all its pages, also when an insert fails.
     * A mapping up to NV_RS_UVM_SINGLE_PAGES_MAX takes single pages, a larger one blocks. */
    for (int big = 0; big < 2; big++) {
        for (int fail_at = 0; fail_at <= 3; fail_at += 3) {
            struct vm_area_struct v = v2;
            void *cpu[9] = { NULL };

            reset_trace();
            v.vm_end = v.vm_start + NV_RS_UVM_SINGLE_PAGES_MAX + (big ? PAGE_SIZE : 0);
            v.vm_page_prot.pgprot = 0xdeadUL;
            g_insert_fail_at = fail_at;
            g_pages_used = g_page_allocs = 0;
            const int reads = h2->vma_prot_lock.down_read_calls;
            assert(nv_rs_uvm_alloc_insert_pages(&v, v.vm_start, cpu, 9) == (fail_at ? -EINVAL : 0));
            assert(g_page_allocs == (big ? 2u : 9u)); /* blocks of 8 and 1 */
            for (int i = 0; i < 9; i++)
                assert(cpu[i] == &g_pages[i]);
            assert(g_insert_count == (fail_at ? fail_at : 9) && g_insert_saw_reader_held == g_insert_count);
            assert(v.vm_page_prot.pgprot == (vm_get_page_prot(v.vm_flags).pgprot | PRESET_DIRTY));
            assert(h2->vma_prot_lock.down_read_calls == reads + 1);
            assert(h2->vma_prot_lock.readers == 0 && h2->vma_prot_lock.writers == 0);
        }
    }

    /* 4. Eager split success: calls Rust split at boundary and gives the split piece its own ctx. */
    reset_trace();
    struct nv_rs_uvm_vma_ctx *v2_ctx = v2.vm_private_data;
    assert(v2_ctx != NULL && v2_ctx->vma == &v2);
    struct vm_area_struct v_split_new = v2;
    v_split_new.vm_start = 0x12000;
    v_split_new.vm_end = 0x14000;
    v_split_new.vm_pgoff = 0x12;
    v_split_new.vm_ops->open(&v_split_new);
    v2.vm_end = 0x12000;
    assert(g_split_calls == 1 && g_last_split_boundary == 0x12000);
    assert(v_split_new.vm_ops == &nv_rs_uvm_vm_ops_eager);
    struct nv_rs_uvm_vma_ctx *split_ctx = v_split_new.vm_private_data;
    assert(split_ctx != NULL && split_ctx != v2_ctx);
    assert(split_ctx->vma == &v_split_new);
    assert(v2.vm_ops == &nv_rs_uvm_vm_ops_eager);

    /* 4b. Failing a LATER split of piece A (v2) disables and retires ONLY A; previously split
     *     sibling B (v_split_new) keeps its CPU PTEs and range, and cleanly runs Rust teardown when
     *     closed so its VA reservation can be re-mmap'd. */
    reset_trace();
    pte_register(&v2, true);
    pte_register(&v_split_new, true);
    g_split_rc = -ENOMEM;
    struct vm_area_struct v2_sub_fail = v2;
    v2_sub_fail.vm_start = 0x11000;
    v2_sub_fail.vm_pgoff = 0x11;
    v2_sub_fail.vm_ops->open(&v2_sub_fail);
    assert(v2.vm_ops == &nv_rs_uvm_vm_ops_disabled && v2.vm_private_data == NULL);
    assert(v2_sub_fail.vm_ops == &nv_rs_uvm_vm_ops_disabled && v2_sub_fail.vm_private_data == NULL);
    assert(g_close_calls == 1 && g_last_close_start == 0x10000 && g_last_close_end == 0x12000);
    assert(!pte_is_live(&v2) && pte_is_live(&v_split_new));
    assert(!range_exists(h2->state, 0x10000, 0x12000) && range_exists(h2->state, 0x12000, 0x14000));
    assert(v_split_new.vm_ops == &nv_rs_uvm_vm_ops_eager && v_split_new.vm_private_data == split_ctx);
    reset_trace();
    v_split_new.vm_ops->close(&v_split_new);
    assert(g_close_calls == 1 && g_last_close_start == 0x12000 && g_last_close_end == 0x14000);
    assert(g_zap_count == 1 && g_close_saw_zaps == 1);

    /* 5. Eager split failure (-ENOMEM): disables & zaps BOTH original and vma BEFORE Rust close. */
    reset_trace();
    g_split_rc = -ENOMEM;
    struct vm_area_struct v_orig = {
        .vm_start = 0x20000, .vm_end = 0x24000, .vm_pgoff = 0x20,
        .vm_flags = VM_SHARED | VM_READ | VM_WRITE, .vm_mm = &mm_parent, .vm_file = &f2
    };
    assert(nv_rs_uvm_mmap(&f2, &v_orig) == 0);
    struct vm_area_struct v_fail = v_orig;
    v_fail.vm_start = 0x22000;
    v_fail.vm_pgoff = 0x22;
    v_fail.vm_ops->open(&v_fail);
    assert(v_orig.vm_ops == &nv_rs_uvm_vm_ops_disabled && v_orig.vm_private_data == NULL);
    assert(v_fail.vm_ops == &nv_rs_uvm_vm_ops_disabled && v_fail.vm_private_data == NULL);
    assert(g_close_calls == 1 && g_close_saw_zaps == 2);
    assert(g_last_close_start == 0x20000 && g_last_close_end == 0x24000);

    /* 6. Semaphore pool same-mm split: disables & zaps BOTH vma and original BEFORE Rust close. */
    reset_trace();
    g_mmap_kind = NV_RS_UVM_VMA_SEMAPHORE;
    struct vm_area_struct v_sem = {
        .vm_start = 0x30000, .vm_end = 0x32000, .vm_pgoff = 0x30,
        .vm_flags = VM_SHARED | VM_READ | VM_WRITE, .vm_mm = &mm_parent, .vm_file = &f2
    };
    assert(nv_rs_uvm_mmap(&f2, &v_sem) == 0);
    assert(v_sem.vm_ops == &nv_rs_uvm_vm_ops);
    struct vm_area_struct v_sem_split = v_sem;
    v_sem_split.vm_start = 0x31000;
    v_sem_split.vm_pgoff = 0x31;
    v_sem_split.vm_ops->open(&v_sem_split);
    assert(v_sem_split.vm_ops == &nv_rs_uvm_vm_ops_disabled && v_sem_split.vm_private_data == NULL);
    assert(v_sem.vm_ops == &nv_rs_uvm_vm_ops_disabled && v_sem.vm_private_data == NULL);
    assert(g_close_calls == 1 && g_close_saw_zaps == 2);
    assert(g_last_close_start == 0x30000 && g_last_close_end == 0x32000);

    /* 7. Fork behavior (both Linux >= 6.9 and pre-6.9 MADV_KEEPONFORK fallback). */
    reset_trace();
    struct vm_area_struct v_parent = {
        .vm_start = 0x40000, .vm_end = 0x44000, .vm_pgoff = 0x40,
        .vm_flags = VM_SHARED | VM_READ | VM_WRITE, .vm_mm = &mm_parent, .vm_file = &f2
    };
    assert(nv_rs_uvm_mmap(&f2, &v_parent) == 0);
    /* 7a. Fork with VM_WIPEONFORK intact: parent untouched on BOTH >= 6.9 and < 6.9. */
    struct nv_rs_uvm_vma_ctx *parent_ctx = v_parent.vm_private_data;
    assert(parent_ctx != NULL && parent_ctx->vma == &v_parent);
    struct vm_area_struct v_child_wipe = v_parent;
    v_child_wipe.vm_mm = &mm_child;
    v_child_wipe.vm_ops->open(&v_child_wipe);
    assert(v_child_wipe.vm_ops == &nv_rs_uvm_vm_ops_disabled && v_child_wipe.vm_private_data == NULL);
    assert((v_child_wipe.vm_flags & VM_WIPEONFORK) != 0);
    assert(v_parent.vm_ops == &nv_rs_uvm_vm_ops_eager && v_parent.vm_private_data == parent_ctx);
    assert(g_zap_count == 0 && g_remap_calls == 0);

    /* 7b. Fork after MADV_KEEPONFORK (VM_WIPEONFORK cleared): */
    reset_trace();
    struct vm_area_struct v_child_keep = v_parent;
    v_child_keep.vm_mm = &mm_child;
    v_child_keep.vm_flags &= ~VM_WIPEONFORK;
    pte_register(&v_parent, true);
    /* Before 6.9 copy_page_range() has run by now, from 6.9 on it comes after .open. */
    pte_register(&v_child_keep, LINUX_VERSION_CODE < KERNEL_VERSION(6, 9, 0));
    v_child_keep.vm_ops->open(&v_child_keep);
    assert(v_child_keep.vm_ops == &nv_rs_uvm_vm_ops_disabled);
    assert((v_child_keep.vm_flags & VM_WIPEONFORK) != 0);
    assert(v_parent.vm_ops == &nv_rs_uvm_vm_ops_eager);
    assert(pte_is_live(&v_parent) && !pte_is_live(&v_child_keep));
#if LINUX_VERSION_CODE < KERNEL_VERSION(6, 9, 0)
    assert(g_zap_count == 1 && g_remap_calls == 1 && g_close_calls == 0);
    assert(g_last_remap_vma == &v_parent);
    assert(g_last_remap_start == 0x40000 && g_last_remap_end == 0x44000);
    assert(!g_remap_saw_live_ptes); /* the zap came first, so the live PTEs are the restored ones */
    /* 7c. Pre-6.9 remap failure disables parent BEFORE Rust close. */
    reset_trace();
    g_remap_rc = -ENOMEM;
    struct vm_area_struct v_child_fail = v_parent;
    v_child_fail.vm_mm = &mm_child;
    v_child_fail.vm_flags &= ~VM_WIPEONFORK;
    pte_register(&v_parent, true);
    pte_register(&v_child_fail, true);
    v_child_fail.vm_ops->open(&v_child_fail);
    assert(v_parent.vm_ops == &nv_rs_uvm_vm_ops_disabled && v_parent.vm_private_data == NULL);
    assert(g_remap_calls == 1 && g_close_calls == 1 && g_close_saw_zaps == 2);
    assert(!pte_is_live(&v_parent) && !pte_is_live(&v_child_fail));
#else
    assert(g_zap_count == 0 && g_remap_calls == 0 && g_close_calls == 0);
    v_parent.vm_ops->close(&v_parent);
#endif

    /* 8. Eager mremap move: failed-move rollback, committed move, AND committed partial move
     *    whose source unmap hits OOM (skipping source->vm_ops->close()). */
    reset_trace();
    struct vm_area_struct v_src = {
        .vm_start = 0x50000, .vm_end = 0x54000, .vm_pgoff = 0x50,
        .vm_flags = VM_SHARED | VM_READ | VM_WRITE, .vm_mm = &mm_parent, .vm_file = &f2
    };
    assert(nv_rs_uvm_mmap(&f2, &v_src) == 0);
    struct nv_rs_uvm_vma_ctx *src_ctx = v_src.vm_private_data;
    assert(nv_rs_uvm_insert_page(&v_src, 0x50000, &fake_page) == 0);
    assert(pte_is_live(&v_src));

    /* 8a. Failed mremap move rollback: copy_vma() invokes .open(&v_dst) BEFORE move_page_tables().
     * Detaching v_dst must NOT zap by file offset, and move_page_tables() failure skips .mremap(),
     * so surviving v_src retains live CPU PTEs. */
    struct vm_area_struct v_dst_fail = v_src;
    v_dst_fail.vm_start = 0x90000;
    v_dst_fail.vm_end = 0x94000;
    v_dst_fail.vm_pgoff = 0x50;
    pte_register(&v_dst_fail, false);
    v_dst_fail.vm_ops->open(&v_dst_fail);
    assert(v_dst_fail.vm_ops == &nv_rs_uvm_vm_ops_disabled && v_dst_fail.vm_private_data == NULL);
    assert(g_zap_count == 0 && g_close_calls == 0);
    assert(pte_is_live(&v_src));
    assert(v_src.vm_ops == &nv_rs_uvm_vm_ops_eager && v_src.vm_private_data == src_ctx);

    /* 8b. Committed mremap move: .open(&v_dst_ok) detaches destination without zapping source,
     * move_page_tables() transfers PTEs, then source->vm_ops->mremap(&v_dst_ok) revokes moved
     * PTEs BEFORE source->vm_ops->close(&v_src) even runs. */
    struct vm_area_struct v_dst_ok = v_src;
    v_dst_ok.vm_start = 0xa0000;
    v_dst_ok.vm_end = 0xa4000;
    v_dst_ok.vm_pgoff = 0x50;
    int dst_ok_idx = pte_register(&v_dst_ok, false);
    v_dst_ok.vm_ops->open(&v_dst_ok);
    assert(v_dst_ok.vm_ops == &nv_rs_uvm_vm_ops_disabled && g_zap_count == 0);
    assert(pte_is_live(&v_src));
    pte_set_live(&v_src, false);
    pte_set_live(&v_dst_ok, true);
    assert(v_src.vm_ops->mremap(&v_dst_ok) == 0);
    assert(g_zap_count == 1 && !pte_is_live(&v_dst_ok));
    g_close_saw_live_ptes_for_vma_idx = dst_ok_idx;
    v_src.vm_ops->close(&v_src);
    assert(g_close_calls == 1 && !pte_is_live(&v_dst_ok) && !g_close_observed_target_pte_live);
    struct vm_fault dummy_vmf = { 0 };
    assert(v_dst_ok.vm_ops->fault(&dummy_vmf) == VM_FAULT_SIGBUS);

    /* 8c. Committed PARTIAL mremap move whose source unmap (do_vmi_munmap) fails under OOM so
     * source->vm_ops->close() NEVER runs: source->vm_ops->mremap(&v_dst_part) MUST have already
     * revoked the transferred PTEs in v_dst_part while preserving unmoved prefix PTEs. */
    reset_trace();
    struct vm_area_struct v_src_part = {
        .vm_start = 0x58000, .vm_end = 0x5c000, .vm_pgoff = 0x58,
        .vm_flags = VM_SHARED | VM_READ | VM_WRITE, .vm_mm = &mm_parent, .vm_file = &f2
    };
    assert(nv_rs_uvm_mmap(&f2, &v_src_part) == 0);
    struct vm_area_struct v_src_unmoved_view = v_src_part;
    v_src_unmoved_view.vm_end = 0x5a000; /* represents unmoved prefix [0x58000, 0x5a000) */
    pte_register(&v_src_unmoved_view, true);
    struct vm_area_struct v_dst_part = v_src_part;
    v_dst_part.vm_start = 0xb0000;
    v_dst_part.vm_end = 0xb2000;
    v_dst_part.vm_pgoff = 0x5a; /* moved suffix [0x5a000, 0x5c000) */
    pte_register(&v_dst_part, false);
    v_dst_part.vm_ops->open(&v_dst_part);
    assert(v_dst_part.vm_ops == &nv_rs_uvm_vm_ops_disabled && g_zap_count == 0);
    /* move_page_tables() commits suffix PTEs into v_dst_part. */
    pte_set_live(&v_dst_part, true);
    /* Linux invokes source->vm_ops->mremap(&v_dst_part) BEFORE do_vmi_munmap(old). */
    assert(v_src_part.vm_ops->mremap(&v_dst_part) == 0);
    /* do_vmi_munmap(old) now fails under OOM and NEVER calls v_src_part->close()! */
    assert(!pte_is_live(&v_dst_part));
    assert(pte_is_live(&v_src_unmoved_view));
    assert(v_dst_part.vm_ops->fault(&dummy_vmf) == VM_FAULT_SIGBUS);
    assert(g_close_calls == 0);
    v_src_part.vm_ops->close(&v_src_part);

    /* 9. munmap() of the middle of a mapping, mmap_lock downgraded to read before .close, and Rust has no
     *    memory left (nv_rs_uvm_file_vma_closed above cannot split). The real .open made both edges of
     *    the middle VMA range edges, so its .close retires its own range and its siblings keep their
     *    CPU PTEs and ranges.
     *    forced: the ranges are not split although .open believes it, to reach the fallback of
     *    nv_rs_uvm_close_vma_range_locked(). The siblings then lose the CPU PTEs of the shared range
     *    before Rust frees it, are not changed under the read lock.
     *    In both, a new mapping of the hole survives a later split and .close of the siblings, and
     *    a mapping split off before stays whole. */
    for (int forced = 0; forced < 2; ++forced) {
        int munmap_kalloc_live = g_kalloc_live;
        reset_trace();
        struct vm_area_struct v_sib_l = {
            .vm_start = 0x5f000, .vm_end = 0x66000, .vm_pgoff = 0x5f,
            .vm_flags = VM_SHARED | VM_READ | VM_WRITE, .vm_mm = &mm_parent, .vm_file = &f2
        };
        assert(nv_rs_uvm_mmap(&f2, &v_sib_l) == 0);
        struct vm_area_struct v_indep = v_sib_l;
        v_indep.vm_start = 0x64000;
        v_indep.vm_pgoff = 0x64;
        v_indep.vm_ops->open(&v_indep);
        v_sib_l.vm_end = 0x64000;

        /* __split_vma() at both ends of [0x61000, 0x63000). */
        g_split_noop = forced;
        struct vm_area_struct v_mid = v_sib_l;
        v_mid.vm_start = 0x61000;
        v_mid.vm_pgoff = 0x61;
        v_mid.vm_ops->open(&v_mid);
        v_sib_l.vm_end = 0x61000;
        struct vm_area_struct v_sib_r = v_mid;
        v_sib_r.vm_start = 0x63000;
        v_sib_r.vm_pgoff = 0x63;
        v_sib_r.vm_ops->open(&v_sib_r);
        v_mid.vm_end = 0x63000;
        g_split_noop = false;
        assert(g_split_calls == 3 && range_exists(h2->state, 0x5f000, 0x64000) == forced);
        struct vm_area_struct *pieces[] = { &v_sib_l, &v_mid, &v_sib_r, &v_indep };
        for (int i = 0; i < 4; ++i) {
            assert(pieces[i]->vm_ops == &nv_rs_uvm_vm_ops_eager);
            assert(((struct nv_rs_uvm_vma_ctx *)pieces[i]->vm_private_data)->vma == pieces[i]);
        }
        assert(g_kalloc_live == munmap_kalloc_live + 4);

        reset_trace();
        g_close_saw_live_ptes_for_vma_idx = pte_register(&v_sib_l, true);
        pte_register(&v_mid, true);
        pte_register(&v_sib_r, true);
        pte_register(&v_indep, true);
        struct vm_area_struct sib_l_before = v_sib_l, sib_r_before = v_sib_r;
        g_partial_close_expected = forced;
        v_mid.vm_ops->close(&v_mid);
        g_partial_close_expected = false;
        assert(g_zap_offs[0] == 0x61000 && g_zap_lens[0] == 0x2000 && !pte_is_live(&v_mid));
        assert(memcmp(&v_sib_l, &sib_l_before, sizeof(v_sib_l)) == 0);
        assert(memcmp(&v_sib_r, &sib_r_before, sizeof(v_sib_r)) == 0);
        assert(pte_is_live(&v_indep) && range_exists(h2->state, 0x64000, 0x66000));
        if (forced) {
            assert(g_partial_close_calls == 1 && g_close_calls == 2 && g_zap_count == 2 && g_close_saw_zaps == 2);
            assert(g_zap_offs[1] == 0x5f000 && g_zap_lens[1] == 0x5000);
            assert(g_last_close_start == 0x5f000 && g_last_close_end == 0x64000);
            assert(!pte_is_live(&v_sib_l) && !pte_is_live(&v_sib_r) && !g_close_observed_target_pte_live);
            assert(!range_exists(h2->state, 0x5f000, 0x64000));
            assert(v_sib_l.vm_ops->fault(&dummy_vmf) == VM_FAULT_SIGBUS);
        } else {
            assert(g_partial_close_calls == 0 && g_close_calls == 1 && g_zap_count == 1);
            assert(g_last_close_start == 0x61000 && g_last_close_end == 0x63000);
            assert(pte_is_live(&v_sib_l) && pte_is_live(&v_sib_r));
            assert(range_exists(h2->state, 0x5f000, 0x61000) && range_exists(h2->state, 0x63000, 0x64000));
        }

        /* The hole can be mapped again, and the siblings leave that mapping alone. */
        struct vm_area_struct v_reused = {
            .vm_start = 0x61000, .vm_end = 0x63000, .vm_pgoff = 0x61,
            .vm_flags = VM_SHARED | VM_READ | VM_WRITE, .vm_mm = &mm_parent, .vm_file = &f2
        };
        assert(nv_rs_uvm_mmap(&f2, &v_reused) == 0);
        pte_register(&v_reused, true);
        g_zap_count = g_close_calls = 0;
        struct vm_area_struct v_sib_l_hi = v_sib_l;
        v_sib_l_hi.vm_start = 0x60000;
        v_sib_l_hi.vm_pgoff = 0x60;
        v_sib_l_hi.vm_ops->open(&v_sib_l_hi);
        v_sib_l.vm_end = 0x60000;
        assert(v_sib_l_hi.vm_ops == &nv_rs_uvm_vm_ops_eager && g_last_split_boundary == 0x60000);
        assert(g_zap_count == 0 && g_close_calls == 0);
        v_sib_l_hi.vm_ops->close(&v_sib_l_hi);
        v_sib_l.vm_ops->close(&v_sib_l);
        v_sib_r.vm_ops->close(&v_sib_r);
        assert(g_partial_close_calls == forced);
        assert(!range_exists(h2->state, 0x5f000, 0x60000) && !range_exists(h2->state, 0x60000, 0x61000));
        assert(!range_exists(h2->state, 0x63000, 0x64000));
        assert(pte_is_live(&v_reused) && range_exists(h2->state, 0x61000, 0x63000));
        assert(pte_is_live(&v_indep) && range_exists(h2->state, 0x64000, 0x66000));
        v_reused.vm_ops->close(&v_reused);
        v_indep.vm_ops->close(&v_indep);
        assert(g_last_close_start == 0x64000 && g_last_close_end == 0x66000 && !pte_is_live(&v_indep));
        assert(!range_exists(h2->state, 0x61000, 0x63000) && !range_exists(h2->state, 0x64000, 0x66000));
        assert(g_kalloc_live == munmap_kalloc_live);
    }

    /* 10. Linux 6.1/6.2 __split_vma() rollback: .open(new) succeeds, vma_adjust() fails, and the
     *     new VMA is emptied (vm_start = vm_end, vm_pgoff = 0) and closed while the original keeps
     *     its full extent. Every split must be undone at its own boundary, for both halves, so
     *     that more failures than there are range slots leave the original live and splittable. */
    reset_trace();
    struct vm_area_struct v_roll = {
        .vm_start = 0x80000, .vm_end = 0x90000, .vm_pgoff = 0x80,
        .vm_flags = VM_SHARED | VM_READ | VM_WRITE, .vm_mm = &mm_parent, .vm_file = &f2
    };
    assert(nv_rs_uvm_mmap(&f2, &v_roll) == 0);
    struct nv_rs_uvm_vma_ctx *roll_ctx = v_roll.vm_private_data;
    pte_register(&v_roll, true);
    int roll_kalloc_live = g_kalloc_live;
    for (int i = 1; i < 16; ++i) {
        for (int new_below = 0; new_below < 2; ++new_below) {
            unsigned long addr = 0x80000 + (unsigned long)i * 0x1000;
            struct vm_area_struct v_new = v_roll;
            if (new_below) {
                v_new.vm_end = addr;
            } else {
                v_new.vm_start = addr;
                v_new.vm_pgoff += (addr - v_roll.vm_start) >> PAGE_SHIFT;
            }
            v_new.vm_ops->open(&v_new);
            assert(g_last_split_boundary == addr && g_live_splits == 1);
            v_new.vm_start = v_new.vm_end;
            v_new.vm_pgoff = 0;
            v_new.vm_ops->close(&v_new);
            assert(v_new.vm_private_data == NULL);
            assert(g_last_unsplit_boundary == addr && g_live_splits == 0);
            assert(g_split_calls == g_unsplit_calls);
            assert(g_close_calls == 0 && g_zap_count == 0 && pte_is_live(&v_roll));
            assert(v_roll.vm_ops == &nv_rs_uvm_vm_ops_eager && v_roll.vm_private_data == roll_ctx);
            assert(g_kalloc_live == roll_kalloc_live);
        }
    }
    /* A split that Linux does commit is never undone, and each half closes its own extent. */
    struct vm_area_struct v_roll_hi = v_roll;
    v_roll_hi.vm_start = 0x88000;
    v_roll_hi.vm_pgoff = 0x88;
    v_roll_hi.vm_ops->open(&v_roll_hi);
    v_roll.vm_end = 0x88000;
    v_roll_hi.vm_ops->close(&v_roll_hi);
    assert(g_close_calls == 1 && g_last_close_start == 0x88000 && g_last_close_end == 0x90000);
    v_roll.vm_ops->close(&v_roll);
    assert(g_close_calls == 2 && g_last_close_start == 0x80000 && g_last_close_end == 0x88000);
    assert(g_unsplit_calls == 30 && g_live_splits == 1);

    /* 11. A process dies (exit_mmap(), mm_users == 0) while mm_child uses the same file: no .close
     *     zaps or frees a range, whatever kind of VMA it closes, and every ctx goes. */
    reset_trace();
    int dying_kalloc_live = g_kalloc_live;
    /* v_dying[0]: whole. [1] and [2]: split halves. [3]: the source a partly failed mremap() left.
     * [4]: a semaphore pool. */
    struct vm_area_struct v_dying[5];
    for (int i = 0; i < 5; ++i) {
        v_dying[i] = (struct vm_area_struct) {
            .vm_start = 0xc0000 + (unsigned long)i * 0x10000,
            .vm_end = 0xc4000 + (unsigned long)i * 0x10000,
            .vm_pgoff = 0xc0 + (unsigned long)i * 0x10,
            .vm_flags = VM_SHARED | VM_READ | VM_WRITE, .vm_mm = &mm_dying, .vm_file = &f2
        };
        if (i == 2)
            continue;
        g_mmap_kind = i == 4 ? NV_RS_UVM_VMA_SEMAPHORE : NV_RS_UVM_VMA_EAGER;
        assert(nv_rs_uvm_mmap(&f2, &v_dying[i]) == 0);
    }
    v_dying[2] = v_dying[1];
    v_dying[2].vm_start = 0xd2000;
    v_dying[2].vm_pgoff = 0xd2;
    v_dying[2].vm_ops->open(&v_dying[2]);
    v_dying[1].vm_end = 0xd2000;
    struct vm_area_struct v_dying_moved = v_dying[3];
    v_dying_moved.vm_start = 0x200000;
    v_dying_moved.vm_end = 0x204000;
    v_dying_moved.vm_ops->open(&v_dying_moved);
    assert(v_dying[3].vm_ops->mremap(&v_dying_moved) == 0);
    assert(v_dying_moved.vm_ops->close == NULL && v_dying_moved.vm_private_data == NULL);
    /* The other process has a mapping of its own. */
    g_mmap_kind = NV_RS_UVM_VMA_EAGER;
    int other_kalloc_live = g_kalloc_live;
    struct vm_area_struct v_own = v_dying[0];
    v_own.vm_mm = &mm_child;
    v_own.vm_start = 0x210000;
    v_own.vm_end = 0x214000;
    v_own.vm_pgoff = 0x210;
    assert(nv_rs_uvm_mmap(&f2, &v_own) == 0);
    other_kalloc_live = g_kalloc_live - other_kalloc_live;
    pte_register(&v_own, true);

    g_zap_count = 0;
    atomic_set(&mm_dying.mm_users, 0);
    for (int i = 0; i < 5; ++i) {
        v_dying[i].vm_ops->close(&v_dying[i]);
        assert(v_dying[i].vm_private_data == NULL);
    }
    assert(g_exiting_close_calls == 5);
    assert(g_close_calls == 0 && g_unsplit_calls == 0 && g_zap_count == 0);
    assert(pte_is_live(&v_own));
    assert(g_kalloc_live == dying_kalloc_live + other_kalloc_live);

    /* The pool may be mapped again, and a munmap() in the living process still closes its range. */
    struct vm_area_struct v_pool_again = v_dying[4];
    v_pool_again.vm_mm = &mm_child;
    g_mmap_kind = NV_RS_UVM_VMA_SEMAPHORE;
    assert(nv_rs_uvm_mmap(&f2, &v_pool_again) == 0);
    v_pool_again.vm_ops->close(&v_pool_again);
    v_own.vm_ops->close(&v_own);
    assert(g_close_calls == 2 && g_zap_count == 2 && g_exiting_close_calls == 5);
    assert(g_kalloc_live == dying_kalloc_live);

    /* 12. A VA space with an mm (UVM_INITIALIZE keeps it, UVM_MM_INITIALIZE binds it to a second file): the mm
     *     file's user reference keeps exit_mmap() away until that file closes, and .close must then see a
     *     dying mm although the closing process, which got the file by fork or SCM_RIGHTS, has a live one.
     *     way 0: another process closes the mm file after the owner died; its VA-space file is still open.
     *     way 1: the same, with the VA-space file closed before: the mm file holds its last references.
     *     way 2: the living owner closes the mm file; its mappings stay until it exits.
     *     way 3: the owner never bound the mm. */
    g_exit_mmap = exit_mmap_closes_vmas;
    for (int way = 0; way < 4; ++way) {
        bool bound = way != 3;
        struct mm_struct mm_owner = { .id = 4, .mm_users = { 1 }, .mm_count = 1 };
        struct file f_va = { .f_count = 1 }, f_mm = { .f_count = 1 };
        reset_trace();
        int assoc_kalloc_live = g_kalloc_live;
        g_exit_mmap_calls = 0;
        assert(nv_rs_uvm_open(&inode, &f_va) == 0 && nv_rs_uvm_open(&inode, &f_mm) == 0);
        struct nv_rs_uvm_handle *va = f_va.private_data, *mm_handle = f_mm.private_data;
        assert(va->mm == NULL && va->mm_uvm_file == NULL && va->vma_prot_lock.inited);
        /* What nv_rs_uvm_ioctl() leaves after UVM_INITIALIZE and UVM_MM_INITIALIZE. */
        va->mm = &mm_owner;
        mm_owner.mm_count++;
        if (bound) {
            mm_owner.mm_users.v++;
            mm_handle->mm_uvm_file = &f_va;
            f_va.f_count++;
        }

        /* Only the owner maps: [0] whole, [1] and [2] split halves, [3] a semaphore pool. */
        struct vm_area_struct v[4];
        for (int i = 0; i < 4; ++i) {
            v[i] = (struct vm_area_struct) {
                .vm_start = 0x300000 + (unsigned long)i * 0x10000, .vm_end = 0x304000 + (unsigned long)i * 0x10000,
                .vm_pgoff = 0x300 + (unsigned long)i * 0x10,
                .vm_flags = VM_SHARED | VM_READ | VM_WRITE, .vm_mm = &mm_owner, .vm_file = &f_va
            };
            if (i == 2)
                continue;
            g_mmap_kind = i == 3 ? NV_RS_UVM_VMA_SEMAPHORE : NV_RS_UVM_VMA_EAGER;
            current->mm = &mm_owner;
            assert(nv_rs_uvm_mmap(&f_va, &v[i]) == 0 && g_mmap_same_mm);
            pte_set_live(&v[i], true);
        }
        struct vm_area_struct v_other_mm = v[0];
        v_other_mm.vm_mm = &mm_child;
        v_other_mm.vm_ops = NULL;
        v_other_mm.vm_private_data = NULL;
        g_mmap_rc = -95; /* what Rust answers without same_mm */
        current->mm = &mm_child;
        int refused_kalloc_live = g_kalloc_live;
        assert(nv_rs_uvm_mmap(&f_va, &v_other_mm) == -95 && !g_mmap_same_mm);
        assert(v_other_mm.vm_ops == NULL && v_other_mm.vm_private_data == NULL);
        assert(g_kalloc_live == refused_kalloc_live);
        g_mmap_rc = 0;
        v[2] = v[1];
        v[2].vm_start += 0x2000;
        v[2].vm_pgoff += 2;
        v[2].vm_ops->open(&v[2]);
        v[1].vm_end = v[2].vm_start;
        pte_set_live(&v[2], true);
        assert(g_split_calls == 1);
        for (int i = 0; i < 4; ++i) {
            g_exit_vmas[i] = &v[i];
            f_va.f_count++;
        }

        /* A child forked after MADV_DOFORK is still told apart by its mm; it takes nothing from the owner. */
        struct vm_area_struct v_forked = v[0];
        v_forked.vm_mm = &mm_child;
        v_forked.vm_ops->open(&v_forked);
        assert(v_forked.vm_ops == &nv_rs_uvm_vm_ops_disabled && v_forked.vm_private_data == NULL);
        assert(pte_is_live(&v[0]) && g_zap_count == 0 && g_remap_calls == 0);

        if (way == 2) {
            /* The owner lives on: the VA space is shut down, nothing is closed, and no new mapping is taken. */
            current->mm = &mm_owner;
            fput(&f_mm);
            assert(g_mm_shutdown_calls == 1 && g_release_calls == 1 && g_exit_mmap_calls == 0);
            assert(va->mm == NULL && mm_owner.mm_count == 1 && atomic_read(&mm_owner.mm_users) == 1);
            assert(pte_is_live(&v[0]) && pte_is_live(&v[2]));
            g_mmap_rc = -95;
            v_other_mm.vm_mm = &mm_owner;
            assert(nv_rs_uvm_mmap(&f_va, &v_other_mm) == -95 && !g_mmap_same_mm);
            g_mmap_rc = 0;
            /* A split and a munmap() still work as before the shutdown. */
            struct vm_area_struct v_tail = v[0];
            v_tail.vm_start += 0x1000;
            v_tail.vm_pgoff++;
            v_tail.vm_ops->open(&v_tail);
            v[0].vm_end = v_tail.vm_start;
            assert(g_split_calls == 2 && g_last_split_boundary == v_tail.vm_start);
            v_tail.vm_ops->close(&v_tail);
            assert(g_close_calls == 1 && g_last_close_start == v_tail.vm_start && g_zap_count == 1);
            assert(g_exiting_close_calls == 0);
        }
        g_zap_count = 0;
        g_close_calls = 0;

        /* The owner exits: exit_mm() drops its user reference, then exit_files() closes its files. */
        current->mm = NULL;
        mmput(&mm_owner);
        if (way < 2) {
            assert(g_exit_mmap_calls == 0 && atomic_read(&mm_owner.mm_users) == 1);
            assert(pte_is_live(&v[0]) && v[0].vm_private_data != NULL);
            if (way == 1)
                fput(&f_va);
            assert(g_release_calls == 0 && g_mm_shutdown_calls == 0);
            current->mm = &mm_child;
            fput(&f_mm);
            assert(g_mm_shutdown_calls == 1);
        } else if (way == 3) {
            fput(&f_mm);
            assert(g_mm_shutdown_calls == 0);
        }
        /* The mm is gone: every range was closed as one of a dying process, once, and none was freed. */
        assert(g_exit_mmap_calls == 1 && atomic_read(&mm_owner.mm_users) == 0);
        assert(g_exiting_close_calls == 4 && g_close_calls == 0 && g_zap_count == 0);
        if (way != 1) {
            /* The VA-space file still holds them. Only a never bound mm is still grabbed. */
            assert(g_release_calls == 1 && f_va.f_count == 1 && va->mm == (bound ? NULL : &mm_owner));
            assert(mm_owner.mm_count == (bound ? 1 : 2));
            fput(&f_va);
        }
        assert(g_release_calls == 2 && f_va.f_count == 0 && mm_owner.mm_count == 1);
        assert(!nv_rs_uvm_lock.locked && !g_rmapi_lock);
        assert(g_kalloc_live == assoc_kalloc_live);
    }
    g_exit_mmap = NULL;
    current->mm = NULL;

    /* 13. Every failure of .open frees what it took and leaves the file without a handle. */
    for (int fail = 1; fail <= 4; ++fail) {
        struct file f_fail = { 0 };
        int open_kalloc_live = g_kalloc_live;
        g_kalloc_fail_in = fail < 4 ? fail : 0;
        g_file_init_rc = fail == 4 ? -EINVAL : 0;
        assert(nv_rs_uvm_open(&inode, &f_fail) == (fail < 4 ? -ENOMEM : -EINVAL));
        assert(g_kalloc_fail_in == 0 && g_kalloc_live == open_kalloc_live);
        assert(f_fail.private_data == NULL && f_fail.f_mapping == NULL && !g_rmapi_lock);
    }
    g_file_init_rc = 0;

    reset_trace();
    assert(nv_rs_uvm_release_entry(&inode, &f1) == 0);
    assert(nv_rs_uvm_release_entry(&inode, &f2) == 0);
    assert(g_release_calls == 2);
    assert(!nv_rs_uvm_lock.locked && !g_rmapi_lock && g_gate_depth == 0);
    assert(g_kalloc_live == 0);
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "vma_ops_harness.c"
            src.write_text(harness, encoding="utf-8")
            # the last one also builds the fallback without vm_insert_pages(); one is not x86
            for label, ver_hex, probes in (
                ("linux-6.12", "0x060c00", ["-DCONFIG_X86", "-DNV_RS_HAVE_VM_INSERT_PAGES"]),
                ("linux-6.6-pre69", "0x060600", ["-DNV_RS_HAVE_VM_INSERT_PAGES"]),
                ("linux-6.1-split-rollback", "0x060100", ["-DCONFIG_X86"]),
            ):
                exe = Path(tmp) / f"vma_ops_{label}"
                comp = subprocess.run(
                    [cc, "-Wall", "-Wextra", "-Werror", "-Wno-unused-function", "-Wno-unused-parameter", f"-DLINUX_VERSION_CODE={ver_hex}", *probes, str(src),
                     "-o", str(exe)],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(comp.returncode, 0, f"{label} compile failed:\n{comp.stderr}")
                run = subprocess.run([str(exe)], capture_output=True, text=True)
                self.assertEqual(run.returncode, 0, f"{label} harness failed:\n{run.stderr}")

    def test_uvm_ioctl_two_phase_drops_uvm_lock_before_rm_lock(self):
        uvm_c = without_comments(
            (ROOT / "kernel-open/nvidia/uvm_node.c").read_text(encoding="utf-8"),
            nested_block_comments=False,
        )
        body = c_body(uvm_c, "nv_rs_uvm_ioctl")
        # The order of the locks, of the first pass and of an escalation, and the interruptible waits are run in
        # the harness below.
        for fn_name in ("nv_rs_uvm_ioctl", "nv_rs_uvm_lock_ioctl_interruptible", "nv_rs_uvm_lock_with_node"):
            self.assertNotRegex(
                c_body(uvm_c, fn_name),
                r"\bnv_rs_rmapi_node_lock\s*\(",
                f"{fn_name} must not wait for the RM node lock uninterruptibly",
            )
        # Runtime diagnostic pr_info_ratelimited must run strictly after unlocking both locks.
        last_uvm_unlock = list(re.finditer(r"\bmutex_unlock\s*\(\s*&nv_rs_uvm_lock\s*\)", body))[-1]
        last_rm_unlock = list(re.finditer(r"\bnv_rs_rmapi_node_unlock\s*\(\s*\)", body))[-1]
        for log_call in re.finditer(r"\bpr_info_ratelimited\s*\(", body):
            self.assertGreater(log_call.start(), last_uvm_unlock.end())
            self.assertGreater(log_call.start(), last_rm_unlock.end())

        # Compiled-C fault-injection harness exercising the real `nv_rs_uvm_lock_with_node`,
        # `nv_rs_uvm_lock_ioctl_interruptible` and `nv_rs_uvm_ioctl` bodies under interruption at every
        # lock acquisition (initial and escalation, RM and UVM, with a free and a busy UVM lock) plus
        # successful two-phase escalation: verifies -ERESTARTSYS, balanced mutex ownership (0/0),
        # strict RM->UVM ordering, that a busy UVM lock is waited for without the RM lock until eight
        # races are lost, exactly-once fput/kvfree cleanup, and zero copy_to_user / state mutation on
        # interruption. The mm a VA space keeps is counted too, through `nv_rs_uvm_ioctl` and the real
        # `nv_rs_uvm_release`: mmput, mmdrop and fput run with no lock held, an escalated ioctl takes each
        # reference once, whatever other threads do between its two passes, and the shutdown of the VA space
        # runs under both locks.
        raw_uvm_c = (ROOT / "kernel-open/nvidia/uvm_node.c").read_text(encoding="utf-8")
        take_node_body = c_body(raw_uvm_c, "nv_rs_uvm_take_node_lock")
        with_node_body = c_body(raw_uvm_c, "nv_rs_uvm_lock_with_node")
        lock_helper_body = c_body(raw_uvm_c, "nv_rs_uvm_lock_ioctl_interruptible")
        ioctl_body = c_body(raw_uvm_c, "nv_rs_uvm_ioctl")
        release_body = c_body(raw_uvm_c, "nv_rs_uvm_release")
        unretained_body = c_body(raw_uvm_c, "nv_rs_uvm_mm_unretained")
        handle_struct = re.search(r"^struct nv_rs_uvm_handle \{.*?^\};", raw_uvm_c, flags=re.M | re.S).group(0)
        fn_cls = c_body(uvm_c, "nv_rs_uvm_cmd_needs_rm_lock")
        macro_defs = "\n".join(
            m.group(0)
            for m in re.finditer(
                r"^#define\s+NV_RS_UVM_(?:INITIALIZE|MM_INITIALIZE|REGISTER_GPU|MIGRATE|MAP_EXTERNAL_ALLOCATION"
                r"|EXPORT_DMABUF|PAGEABLE_MIGRATE_(?:CPU|GPU))\b[^\n]*",
                raw_uvm_c,
                flags=re.M,
            )
        )
        fi_harness = f"""
#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef uint8_t u8;
typedef uint32_t u32;
typedef int32_t s32;
typedef uint64_t u64;
#define __user
#define unlikely(x) (x)
#define GFP_KERNEL_ACCOUNT 0
#define EBADFD 77
#define ENOMEM 12
#define EFAULT 14
#define ERESTARTSYS 512
#define pr_info_ratelimited(...) ((void)0)
#define pr_warn_ratelimited(...) ((void)0)
#define WRITE_ONCE(x, value) ((x) = (value))
{macro_defs}

struct mutex {{ int held; }};
static struct mutex nv_rs_uvm_lock = {{ 0 }};
typedef struct {{ int held; }} spinlock_t;
typedef struct {{ int unused; }} wait_queue_head_t;
struct list_head {{ struct list_head *next, *prev; }};
struct file_operations {{ int tag; }};
static const struct file_operations nv_rs_uvm_fops = {{ 1 }};
struct inode;
struct address_space;
struct rw_semaphore {{ int unused; }};
struct file {{
    void *private_data;
    const struct file_operations *f_op;
    int refs;
    struct address_space *f_mapping;
}};
/* users: mm_users with the process's own; grabs: the mmgrab references */
struct mm_struct {{ int users; int grabs; }};
struct task_struct {{ struct mm_struct *mm; }};
static struct mm_struct mock_mm;
static struct task_struct mock_task = {{ &mock_mm }};
static struct task_struct *current = &mock_task;
{handle_struct}
/* What the Rust side keeps of a file here: its type (0 none, 1 VA space, 2 mm) and the VA space's mm state. */
struct mock_state {{ int kind; enum {{ MM_UNBOUND, MM_ALIVE, MM_RELEASED }} mm; int shutdowns; }};
struct nv_rs_external_map_diagnostic {{
    const char *stage;
    s32 gpu_minor;
    u64 mapped_bytes;
}};

static int rm_held = 0;
static int rm_lock_calls = 0;
static int uvm_lock_calls = 0;
static int fail_rm_on_call = 0;
static int fail_uvm_on_call = 0;
static int uvm_busy_tries = 0; /* trylocks that still find nv_rs_uvm_lock held by a managed mmap */
static int uvm_waits_with_rm = 0;
static int plain_lock_calls = 0;
static int fget_calls = 0;
static int fput_calls = 0;
static int kvmalloc_calls = 0;
static int kvfree_calls = 0;
static int copy_to_user_calls = 0;
static int file_ioctl_calls = 0;
static int escalate_once = 0;
static int ioctl_state_mutations = 0;
static int mm_gets = 0;
static bool pageable_access = false; /* nv_rs_uvm_file_pageable_access: the VA space takes pageable faults */
static int hmm_register_result = 0;
static int hmm_registers = 0;
static int hmm_refusals = 0;
static unsigned int nv_rs_uvm_proc_live = 0;
static unsigned int nv_rs_uvm_proc_gen = 0;
static bool nv_rs_uvm_proc_exists = false;
static int proc_lookups = 0;
static int proc_gen_changes = 0; /* lookups during which the built-in tree is created or removed */
static struct mock_state mock_state, mock_other_state;
static struct file mock_target_file;
static struct nv_rs_uvm_handle mock_other_handle;
/* Runs once, when an escalation has dropped nv_rs_uvm_lock and is about to take the RM lock: what another
 * thread does in that window. */
static void (*in_window)(void) = NULL;

static void reset_state(void) {{
    nv_rs_uvm_lock.held = 0;
    rm_held = 0;
    rm_lock_calls = 0;
    uvm_lock_calls = 0;
    fail_rm_on_call = 0;
    fail_uvm_on_call = 0;
    uvm_busy_tries = 0;
    uvm_waits_with_rm = 0;
    plain_lock_calls = 0;
    fget_calls = 0;
    fput_calls = 0;
    kvmalloc_calls = 0;
    kvfree_calls = 0;
    copy_to_user_calls = 0;
    file_ioctl_calls = 0;
    escalate_once = 0;
    ioctl_state_mutations = 0;
    mm_gets = 0;
    pageable_access = false;
    hmm_register_result = 0;
    hmm_registers = 0;
    hmm_refusals = 0;
    nv_rs_uvm_proc_live = 0;
    nv_rs_uvm_proc_gen = 0;
    nv_rs_uvm_proc_exists = false;
    proc_lookups = 0;
    proc_gen_changes = 0;
    in_window = NULL;
    mock_mm = (struct mm_struct){{ .users = 1, .grabs = 1 }};
    mock_state = (struct mock_state){{ 0 }};
    /* the VA space UVM_MM_INITIALIZE names: initialized, so it keeps the mm */
    mock_other_state = (struct mock_state){{ .kind = 1 }};
    mock_other_handle = (struct nv_rs_uvm_handle){{ .state = &mock_other_state, .mm = &mock_mm }};
    mock_target_file = (struct file){{ &mock_other_handle, &nv_rs_uvm_fops, 1, NULL }};
}}
static void no_lock_held(void) {{
    assert(rm_held == 0 && nv_rs_uvm_lock.held == 0);
}}
static bool mmget_not_zero(struct mm_struct *mm) {{
    assert(nv_rs_uvm_lock.held == 1 && mm->grabs > 0);
    if (!mm->users)
        return false;
    mm->users++;
    mm_gets++;
    return true;
}}
static void mmgrab(struct mm_struct *mm) {{
    assert(nv_rs_uvm_lock.held == 1);
    mm->grabs++;
}}
static void mmput(struct mm_struct *mm) {{
    no_lock_held();
    assert(mm->users-- > 0);
}}
static void mmdrop(struct mm_struct *mm) {{
    no_lock_held();
    assert(mm->grabs-- > 0);
}}

static int nv_rs_rmapi_node_lock_interruptible(void) {{
    no_lock_held();
    if (in_window && file_ioctl_calls) {{
        void (*other_thread)(void) = in_window;

        in_window = NULL;
        other_thread();
        no_lock_held();
    }}
    rm_lock_calls++;
    if (fail_rm_on_call && rm_lock_calls == fail_rm_on_call)
        return -4;
    rm_held = 1;
    return 0;
}}
static void nv_rs_rmapi_node_unlock(void) {{
    assert(rm_held == 1);
    rm_held = 0;
}}
static void nv_rs_rmapi_node_lock(void) {{
    plain_lock_calls++;
    assert(nv_rs_rmapi_node_lock_interruptible() == 0);
}}
static int mutex_trylock(struct mutex *m) {{
    assert(m->held == 0 && rm_held == 1);
    if (uvm_busy_tries) {{
        uvm_busy_tries--;
        return 0;
    }}
    m->held = 1;
    return 1;
}}
static int mutex_lock_interruptible(struct mutex *m) {{
    assert(m->held == 0);
    uvm_waits_with_rm += rm_held;
    uvm_lock_calls++;
    if (fail_uvm_on_call && uvm_lock_calls == fail_uvm_on_call)
        return -4;
    m->held = 1;
    return 0;
}}
static void mutex_lock(struct mutex *m) {{
    plain_lock_calls++;
    assert(mutex_lock_interruptible(m) == 0);
}}
static void mutex_unlock(struct mutex *m) {{
    assert(m->held == 1);
    m->held = 0;
}}
static void *kvmalloc(size_t sz, int flags) {{
    (void)flags;
    kvmalloc_calls++;
    return calloc(1, sz);
}}
static void kvfree(const void *p) {{
    assert(p != NULL);
    kvfree_calls++;
    free((void *)p);
}}
static struct file *fget(unsigned int fd) {{
    (void)fd;
    fget_calls++;
    mock_target_file.refs++;
    return &mock_target_file;
}}
static void fput(struct file *f) {{
    no_lock_held();
    assert(f == &mock_target_file && f->refs-- > 0);
    fput_calls++;
}}
static unsigned long copy_from_user(void *to, const void *from, unsigned long n) {{
    memcpy(to, from, n);
    return 0;
}}
static unsigned long copy_to_user(void *to, const void *from, unsigned long n) {{
    copy_to_user_calls++;
    memcpy(to, from, n);
    return 0;
}}
static long nv_rs_uvm_export_dmabuf(struct nv_rs_uvm_handle *h, unsigned long arg) {{
    (void)h; (void)arg; return 0;
}}
static int nv_rs_uvm_file_route_size(void *st, u32 cmd, size_t *sz) {{
    (void)st; (void)cmd;
    *sz = 256;
    return 0;
}}
static bool nv_rs_runtime_engines(void) {{ return false; }}
static int nv_rs_uvm_file_route_status_offset(void *st, u32 cmd, size_t *off) {{
    (void)st; (void)cmd; (void)off; return -1;
}}
static int nv_rs_uvm_file_tools_copy(void *st, u32 cmd, u8 *buf, size_t sz) {{
    (void)st; (void)cmd; (void)buf; (void)sz; return 0;
}}
/* only for a pageable UVM_MIGRATE, which the mock ioctl never defers */
static int nv_rs_uvm_hmm_migrate_api(struct nv_rs_uvm_handle *h, u8 *buf, size_t sz, bool to_gpu, u64 serial) {{
    (void)h; (void)buf; (void)sz; (void)to_gpu; (void)serial;
    abort();
}}
static u64 nv_rs_uvm_hmm_migrate_serial(struct nv_rs_uvm_handle *h, const u8 *buf, size_t sz) {{
    (void)h; (void)buf; (void)sz;
    abort();
}}
static bool nv_rs_uvm_file_is_mm(void *st) {{ return ((struct mock_state *)st)->kind == 2; }}
static bool nv_rs_uvm_file_mm_enabled(void *st) {{ return ((struct mock_state *)st)->kind == 1; }}
static void nv_rs_uvm_file_mm_shutdown(void *st) {{
    struct mock_state *va = st;

    assert(rm_held == 1 && nv_rs_uvm_lock.held == 1);
    assert(va->mm == MM_ALIVE && mock_mm.users > 0 && mock_mm.grabs > 0);
    va->mm = MM_RELEASED;
    va->shutdowns++;
}}
static void nv_rs_uvm_file_release(void *st) {{
    (void)st;
    assert(rm_held == 1 && nv_rs_uvm_lock.held == 1);
}}
static void kfree(const void *p) {{ free((void *)p); }}
static void spin_lock(spinlock_t *lock) {{
    assert(lock->held == 0);
    lock->held = 1;
}}
static void spin_unlock(spinlock_t *lock) {{
    assert(lock->held == 1);
    lock->held = 0;
}}
static void list_del(struct list_head *entry) {{
    (void)entry;
    assert(nv_rs_uvm_lock.held == 1);
}}
#define wait_event(queue, condition) do {{ (void)(queue); no_lock_held(); assert(condition); }} while (0)
static bool nv_rs_uvm_mm_unretained(struct nv_rs_uvm_handle *va)
{{{unretained_body}}}
static bool hmm_evicted;
static void nv_rs_uvm_hmm_evict(struct nv_rs_uvm_handle *va) {{
    no_lock_held(); /* it takes the device mutex, then nv_rs_uvm_lock */
    assert(!va->mm_alive); /* no new retainer, before the mm goes */
    assert(mock_mm.users > 0 && mock_mm.grabs > 0);
    hmm_evicted = true;
}}
static void nv_rs_uvm_hmm_blocks_free(struct nv_rs_uvm_handle *va) {{
    no_lock_held();
    assert(hmm_evicted); /* the device pages go back before their blocks go */
    hmm_evicted = false;
    assert(!va->mm_alive); /* no new retainer, before the mm goes */
    assert(mock_mm.users > 0 && mock_mm.grabs > 0);
}}
static bool nv_rs_uvm_file_pageable_access(void *st) {{
    (void)st;
    assert(nv_rs_uvm_lock.held == 1);
    return pageable_access;
}}
static int nv_rs_hmm_register_mm(struct mm_struct *mm) {{
    no_lock_held(); /* __mmu_notifier_register takes the mmap_lock */
    assert(mm == &mock_mm);
    hmm_registers++;
    return hmm_register_result;
}}
static bool nv_rs_uvm_proc_tree_exists(void) {{
    no_lock_held(); /* the path lookup can block */
    proc_lookups++;
    if (proc_gen_changes) {{
        proc_gen_changes--;
        nv_rs_uvm_proc_gen++;
        return false;
    }}
    return true;
}}
static void nv_rs_uvm_refuse_pageable(struct nv_rs_uvm_handle *va) {{
    no_lock_held(); /* takes nv_rs_uvm_lock itself */
    assert(!va->mm_notifier);
    hmm_refusals++;
}}
static int nv_rs_uvm_file_ioctl(void *st, u32 cmd, u8 *buf, size_t sz,
                                bool mm_same, void *mm_other, bool mm_live,
                                struct nv_rs_external_map_diagnostic *diag,
                                bool rm_lock_held) {{
    struct mock_state *file = st, *other = mm_other;

    (void)buf; (void)sz; (void)mm_same; (void)diag;
    assert(nv_rs_uvm_lock.held == 1);
    assert(rm_held == (rm_lock_held ? 1 : 0));
    file_ioctl_calls++;
    if (escalate_once && !rm_lock_held)
        return 1;
    ioctl_state_mutations++;
    /* KernelFile::ioctl: the status goes to the parameter block, the ioctl returns 0 */
    if (cmd == NV_RS_UVM_INITIALIZE && file->kind == 0)
        file->kind = 1;
    if (cmd == NV_RS_UVM_MM_INITIALIZE && other && other->kind == 1 && file->kind == 0 &&
        other->mm == MM_UNBOUND && mm_live) {{
        other->mm = MM_ALIVE;
        file->kind = 2;
    }}
    return 0;
}}

static bool nv_rs_uvm_cmd_needs_rm_lock(unsigned int cmd, const u8 *buf, size_t size)
{{{fn_cls}}}

static int nv_rs_uvm_take_node_lock(bool interruptible)
{{{take_node_body}}}

static int nv_rs_uvm_lock_with_node(bool interruptible)
{{{with_node_body}}}

static int nv_rs_uvm_lock_ioctl_interruptible(bool need_rm_lock)
{{{lock_helper_body}}}

static long nv_rs_uvm_ioctl(struct file *file, unsigned int cmd, unsigned long arg)
{{{ioctl_body}}}

static int nv_rs_uvm_release(struct inode *inode, struct file *file)
{{{release_body}}}

/* The files of the mm cases. UVM_MM_INITIALIZE always names mock_target_file (fget). */
static struct file mm_file, second_mm_file;
static u8 mm_buf[256];

static void open_file(struct file *f) {{
    struct nv_rs_uvm_handle *handle = calloc(1, sizeof(*handle));

    handle->state = calloc(1, sizeof(struct mock_state));
    *f = (struct file){{ handle, &nv_rs_uvm_fops, 1, NULL }};
}}
static struct nv_rs_uvm_handle *handle_of(struct file *f) {{ return f->private_data; }}
static struct mock_state *state_of(struct file *f) {{ return handle_of(f)->state; }}
static void uvm_ioctl(struct file *f, unsigned int cmd) {{
    assert(nv_rs_uvm_ioctl(f, cmd, (unsigned long)mm_buf) == 0);
    no_lock_held();
}}
static void close_file(struct file *f) {{
    nv_rs_uvm_release(NULL, f);
    no_lock_held();
}}
static void open_files(bool escalate) {{
    reset_state();
    escalate_once = escalate;
    open_file(&mock_target_file);
    open_file(&mm_file);
    open_file(&second_mm_file);
}}
static void check_references(int users, int grabs, int va_space_refs) {{
    assert(mock_mm.users == users && mock_mm.grabs == grabs && mock_target_file.refs == va_space_refs);
}}
static void initialize_va_space(void) {{ uvm_ioctl(&mock_target_file, NV_RS_UVM_INITIALIZE); }}
static void bind_mm_file(void) {{ uvm_ioctl(&mm_file, NV_RS_UVM_MM_INITIALIZE); }}
static void bind_second(void) {{ uvm_ioctl(&second_mm_file, NV_RS_UVM_MM_INITIALIZE); }}
static void bind_and_close_second(void) {{
    bind_second();
    assert(state_of(&second_mm_file)->kind == 2);
    close_file(&second_mm_file);
}}

static void mm_references(void) {{
    /* 6. Initialize, bind, close the mm file, close the VA space, with and without an escalation. */
    for (int escalate = 0; escalate < 2; escalate++) {{
        open_files(escalate);
        initialize_va_space();
        assert(rm_lock_calls == escalate);
        check_references(1, 2, 1);
        initialize_va_space(); /* a repeated one registers nothing */
        check_references(1, 2, 1);
        assert(!handle_of(&mock_target_file)->mm_alive);
        bind_mm_file();
        assert(handle_of(&mock_target_file)->mm_alive); /* retainers may come from here on */
        assert(rm_lock_calls == 3 * escalate && mm_gets == 1);
        check_references(2, 2, 2);
        bind_second(); /* refused: already bound */
        check_references(2, 2, 2);
        close_file(&mm_file);
        assert(state_of(&mock_target_file)->shutdowns == 1 && !handle_of(&mock_target_file)->mm_alive);
        check_references(1, 1, 1);
        bind_second(); /* refused: released */
        check_references(1, 1, 1);
        close_file(&second_mm_file);
        close_file(&mock_target_file);
        check_references(1, 1, 1);
    }}

    /* 7. A VA space whose mm was never bound, and one whose mm has no user left. */
    open_files(false);
    initialize_va_space();
    mock_mm.users = 0;
    bind_mm_file();
    assert(state_of(&mm_file)->kind == 0 && mm_gets == 0);
    check_references(0, 2, 1);
    close_file(&mm_file);
    close_file(&second_mm_file);
    close_file(&mock_target_file);
    check_references(0, 1, 1);

    /* 7a. Pageable access: the UVM_INITIALIZE that creates the VA space, and only that one, registers the mm's
     *     notifier, once and with no lock held, on either pass; a failed registration refuses pageable access. */
    for (int escalate = 0; escalate < 2; escalate++) {{
        for (int failed = 0; failed < 2; failed++) {{
            open_files(escalate);
            pageable_access = true;
            hmm_register_result = failed ? -12 : 0;
            initialize_va_space();
            initialize_va_space();
            assert(hmm_registers == 1 && hmm_refusals == failed);
            assert(handle_of(&mock_target_file)->mm_notifier == !failed);
            close_file(&mm_file);
            close_file(&second_mm_file);
            close_file(&mock_target_file);
            check_references(1, 1, 1);
        }}
    }}

    /* 8. Another thread between the two passes of an escalated ioctl: */
    /* the same file is bound */
    open_files(true);
    initialize_va_space();
    in_window = bind_mm_file;
    bind_mm_file();
    check_references(2, 2, 2);
    close_file(&mm_file);
    close_file(&second_mm_file);
    check_references(1, 1, 1);
    close_file(&mock_target_file);

    /* another file is bound, and closed again: its shutdown released the mm */
    for (int closed = 0; closed < 2; closed++) {{
        open_files(true);
        initialize_va_space();
        in_window = closed ? bind_and_close_second : bind_second;
        bind_mm_file();
        assert(state_of(&mm_file)->kind == 0);
        check_references(2 - closed, 2 - closed, 2 - closed);
        close_file(&mm_file);
        check_references(2 - closed, 2 - closed, 2 - closed);
        if (!closed)
            close_file(&second_mm_file);
        check_references(1, 1, 1);
        close_file(&mock_target_file);
        check_references(1, 1, 1);
    }}

    /* the VA space is initialized: the second pass finds its mm */
    open_files(true);
    in_window = initialize_va_space;
    bind_mm_file();
    assert(state_of(&mm_file)->kind == 2);
    check_references(2, 2, 2);
    close_file(&mm_file);
    close_file(&second_mm_file);
    close_file(&mock_target_file);
    check_references(1, 1, 1);

    /* two UVM_INITIALIZE of one file: one mmgrab */
    open_files(true);
    in_window = initialize_va_space;
    initialize_va_space();
    check_references(1, 2, 1);
    close_file(&mm_file);
    close_file(&second_mm_file);
    close_file(&mock_target_file);
    check_references(1, 1, 1);
}}

int main(void) {{
    struct nv_rs_uvm_handle h = {{ .state = &mock_state }};
    struct file f = {{ &h, &nv_rs_uvm_fops, 1, NULL }};
    u8 user_buf[256];
    memset(user_buf, 0xaa, sizeof(user_buf));

    /* 1. Interruption at initial RM acquisition (cmd 0x1b requires RM lock). */
    reset_state();
    fail_rm_on_call = 1;
    assert(nv_rs_uvm_ioctl(&f, 0x1b, (unsigned long)user_buf) == -ERESTARTSYS);
    assert(rm_held == 0 && nv_rs_uvm_lock.held == 0);
    assert(kvmalloc_calls == 1 && kvfree_calls == 1 && copy_to_user_calls == 0);
    assert(file_ioctl_calls == 0 && ioctl_state_mutations == 0);

    /* 2. Interruption while waiting for a busy UVM lock: the first eight waits do not hold the RM lock,
     *    the last one does and must drop it. */
    for (int lost = 1; lost <= 9; lost++) {{
        reset_state();
        uvm_busy_tries = lost;
        fail_uvm_on_call = lost;
        assert(nv_rs_uvm_ioctl(&f, 0x1b, (unsigned long)user_buf) == -ERESTARTSYS);
        assert(rm_held == 0 && nv_rs_uvm_lock.held == 0);
        assert(uvm_lock_calls == lost && rm_lock_calls == lost && uvm_waits_with_rm == (lost == 9));
        assert(kvmalloc_calls == 1 && kvfree_calls == 1 && copy_to_user_calls == 0);
        assert(file_ioctl_calls == 0 && ioctl_state_mutations == 0);
    }}

    /* 2a. Interruption at the RM lock after one lost race, and after all eight. */
    for (int lost = 1; lost <= 8; lost += 7) {{
        reset_state();
        uvm_busy_tries = lost;
        fail_rm_on_call = lost + 1;
        assert(nv_rs_uvm_ioctl(&f, 0x1b, (unsigned long)user_buf) == -ERESTARTSYS);
        assert(rm_held == 0 && nv_rs_uvm_lock.held == 0);
        assert(rm_lock_calls == lost + 1 && uvm_waits_with_rm == 0);
        assert(kvfree_calls == 1 && file_ioctl_calls == 0);
    }}

    /* 2b. Lost races without a signal: the caller gets both locks, for the release and the deferred
     *     drain (no interruptible wait) as for an ioctl. */
    for (int lost = 0; lost <= 8; lost++) {{
        for (int interruptible = 0; interruptible < 2; interruptible++) {{
            reset_state();
            uvm_busy_tries = lost;
            assert(nv_rs_uvm_lock_with_node(interruptible) == 0);
            assert(rm_held == 1 && nv_rs_uvm_lock.held == 1);
            assert(uvm_lock_calls == lost + (lost == 8) && uvm_waits_with_rm == (lost == 8));
            assert(plain_lock_calls == (interruptible ? 0 : rm_lock_calls + uvm_lock_calls));
        }}
    }}

    /* 3. Interruption at escalation RM acquisition (UVM_MM_INITIALIZE exercises fget/fput + kvmalloc/kvfree). */
    reset_state();
    escalate_once = 1;
    fail_rm_on_call = 1;
    assert(nv_rs_uvm_ioctl(&f, NV_RS_UVM_MM_INITIALIZE, (unsigned long)user_buf) == -ERESTARTSYS);
    assert(rm_held == 0 && nv_rs_uvm_lock.held == 0);
    assert(fget_calls == 1 && fput_calls == 1);
    assert(mm_gets == 1 && mock_mm.users == 1 && mock_mm.grabs == 1 && !h.mm_uvm_file);
    assert(kvmalloc_calls == 1 && kvfree_calls == 1 && copy_to_user_calls == 0);
    assert(file_ioctl_calls == 1 && ioctl_state_mutations == 0);

    /* 4. Interruption at escalation UVM reacquisition (must not hold the RM lock). */
    reset_state();
    escalate_once = 1;
    uvm_busy_tries = 1;
    fail_uvm_on_call = 2;
    assert(nv_rs_uvm_ioctl(&f, NV_RS_UVM_MM_INITIALIZE, (unsigned long)user_buf) == -ERESTARTSYS);
    assert(rm_held == 0 && nv_rs_uvm_lock.held == 0);
    assert(fget_calls == 1 && fput_calls == 1);
    assert(mm_gets == 1 && mock_mm.users == 1 && mock_mm.grabs == 1 && !h.mm_uvm_file);
    assert(kvmalloc_calls == 1 && kvfree_calls == 1 && copy_to_user_calls == 0);
    assert(file_ioctl_calls == 1 && ioctl_state_mutations == 0);

    /* 5. Successful escalation runs phase 2 with rm_lock_held=true and releases both locks cleanly; the bound
     *    file keeps the one user reference and the VA-space file. */
    reset_state();
    escalate_once = 1;
    assert(nv_rs_uvm_ioctl(&f, NV_RS_UVM_MM_INITIALIZE, (unsigned long)user_buf) == 0);
    assert(rm_held == 0 && nv_rs_uvm_lock.held == 0);
    assert(fget_calls == 1 && fput_calls == 0 && h.mm_uvm_file == &mock_target_file);
    assert(mm_gets == 1 && mock_mm.users == 2 && mock_mm.grabs == 1);
    assert(kvmalloc_calls == 1 && kvfree_calls == 1 && copy_to_user_calls == 1);
    assert(file_ioctl_calls == 2 && ioctl_state_mutations == 1);

    /* 6a. UVM_REGISTER_GPU looks for a foreign procfs tree with no lock held, again when the built-in tree changed
     *     meanwhile, and runs once, under both locks. Not needed while the built-in tree is live. */
    for (int changes = 0; changes < 3; changes++) {{
        reset_state();
        proc_gen_changes = changes;
        assert(nv_rs_uvm_ioctl(&f, NV_RS_UVM_REGISTER_GPU, (unsigned long)user_buf) == 0);
        no_lock_held();
        assert(proc_lookups == changes + 1 && nv_rs_uvm_proc_exists);
        assert(file_ioctl_calls == 1 && rm_lock_calls == changes + 2);
        assert(kvmalloc_calls == 1 && kvfree_calls == 1 && copy_to_user_calls == 1);
    }}
    reset_state();
    nv_rs_uvm_proc_live = 1;
    assert(nv_rs_uvm_ioctl(&f, NV_RS_UVM_REGISTER_GPU, (unsigned long)user_buf) == 0);
    assert(proc_lookups == 0 && !nv_rs_uvm_proc_exists && file_ioctl_calls == 1 && rm_lock_calls == 1);
    /* a signal while the locks are taken again after the lookup */
    reset_state();
    fail_rm_on_call = 2;
    assert(nv_rs_uvm_ioctl(&f, NV_RS_UVM_REGISTER_GPU, (unsigned long)user_buf) == -ERESTARTSYS);
    no_lock_held();
    assert(proc_lookups == 1 && file_ioctl_calls == 0 && kvfree_calls == 1 && copy_to_user_calls == 0);

    mm_references();
    return 0;
}}
"""
        run_c_harness("ioctl_fi", fi_harness)

    def test_uvm_cmd_needs_rm_lock_guards_rm_and_two_phase_opcodes(self):
        uvm_c_raw = (ROOT / "kernel-open/nvidia/uvm_node.c").read_text(encoding="utf-8")
        uvm_c = without_comments(uvm_c_raw)
        fn = c_body(uvm_c, "nv_rs_uvm_cmd_needs_rm_lock")
        # Two-phase opcodes in C must match KernelFile::try_ioctl_without_rm in Rust.
        va_space = (ROOT / "src/nvidia/src/uvm/va_space.rs").read_text(encoding="utf-8")
        try_fn = dict(rust_functions(without_comments(va_space))).get("try_ioctl_without_rm", "")
        for sym in ("UVM_FREE", "UVM_UNMAP_EXTERNAL", "UVM_SET_RANGE_GROUP"):
            self.assertIn(sym, try_fn, f"Missing two-phase handler for {sym}")

        # Compile and execute the real C `nv_rs_uvm_cmd_needs_rm_lock()` classifier to verify
        # exact payload offsets, both sides of every predicate, undersized buffers, two-phase
        # opcodes, and RM/GPU opcodes.
        macro_defs = "\n".join(
            m.group(0)
            for m in re.finditer(
                r"^#define\s+NV_RS_UVM_(?:INITIALIZE|MM_INITIALIZE|MIGRATE)\b[^\n]*",
                uvm_c_raw,
                flags=re.M,
            )
        )
        harness = f"""
#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

typedef uint8_t u8;
typedef uint64_t u64;

{macro_defs}

static bool nv_rs_uvm_cmd_needs_rm_lock(unsigned int cmd, const u8 *buf, size_t size)
{{{fn}}}

int main(void) {{
    u8 buf[64];
    memset(buf, 0, sizeof(buf));

    /* RM/GPU/page-table opcodes and unknown opcodes must always require RM lock. */
    const unsigned int rm_ops[] = {{
        0x19, 0x1a, 0x1b, 0x1c, 0x1d, 0x1e,
        0x21, 0x25, 0x26, 0x2e, 0x35, 0x41,
        0x44, 0x46, 0x4e, 0x52, 0x53, 0x54, 0x55, 0xdead
    }};
    for (size_t i = 0; i < sizeof(rm_ops) / sizeof(rm_ops[0]); i++) {{
        assert(nv_rs_uvm_cmd_needs_rm_lock(rm_ops[i], buf, sizeof(buf)));
    }}

    /* Three two-phase opcodes must enter the C lock-free fast path. */
    assert(!nv_rs_uvm_cmd_needs_rm_lock(0x1f, buf, sizeof(buf))); /* UVM_SET_RANGE_GROUP */
    assert(!nv_rs_uvm_cmd_needs_rm_lock(0x22, buf, sizeof(buf))); /* UVM_FREE */
    assert(!nv_rs_uvm_cmd_needs_rm_lock(0x42, buf, sizeof(buf))); /* UVM_UNMAP_EXTERNAL */

    /* UVM_MIGRATE (0x33): offset 8 = length (u64). len == 0 -> false; len > 0 -> true; size < 16 -> true. */
    memset(buf, 0, sizeof(buf));
    u64 base = 0x100000ULL;
    memcpy(buf + 0, &base, sizeof(base));
    assert(!nv_rs_uvm_cmd_needs_rm_lock(NV_RS_UVM_MIGRATE, buf, 16));
    assert(!nv_rs_uvm_cmd_needs_rm_lock(NV_RS_UVM_MIGRATE, buf, 64));
    u64 len = 4096ULL;
    memcpy(buf + 8, &len, sizeof(len));
    assert(nv_rs_uvm_cmd_needs_rm_lock(NV_RS_UVM_MIGRATE, buf, 16));
    assert(nv_rs_uvm_cmd_needs_rm_lock(NV_RS_UVM_MIGRATE, buf, 64));
    memset(buf, 0, sizeof(buf));
    assert(nv_rs_uvm_cmd_needs_rm_lock(NV_RS_UVM_MIGRATE, buf, 0));
    assert(nv_rs_uvm_cmd_needs_rm_lock(NV_RS_UVM_MIGRATE, buf, 15));

    /* UVM_DISCARD (0x50): offset 16 = flags (u64). flags == 1 -> true; flags == 0/2 -> false; size < 24 -> true. */
    memset(buf, 0, sizeof(buf));
    assert(!nv_rs_uvm_cmd_needs_rm_lock(0x50, buf, 24));
    u64 flags1 = 1ULL;
    memcpy(buf + 16, &flags1, sizeof(flags1));
    assert(nv_rs_uvm_cmd_needs_rm_lock(0x50, buf, 24));
    assert(nv_rs_uvm_cmd_needs_rm_lock(0x50, buf, 32));
    u64 flags2 = 2ULL;
    memcpy(buf + 16, &flags2, sizeof(flags2));
    assert(!nv_rs_uvm_cmd_needs_rm_lock(0x50, buf, 24));
    memset(buf, 0, sizeof(buf));
    assert(nv_rs_uvm_cmd_needs_rm_lock(0x50, buf, 0));
    assert(nv_rs_uvm_cmd_needs_rm_lock(0x50, buf, 23));

    /* Unconditional RM-free host metadata opcodes. */
    assert(!nv_rs_uvm_cmd_needs_rm_lock(NV_RS_UVM_INITIALIZE, buf, sizeof(buf)));
    assert(!nv_rs_uvm_cmd_needs_rm_lock(NV_RS_UVM_MM_INITIALIZE, buf, sizeof(buf)));
    assert(!nv_rs_uvm_cmd_needs_rm_lock(0x3e, buf, sizeof(buf)));
    assert(!nv_rs_uvm_cmd_needs_rm_lock(0x3f, buf, sizeof(buf)));
    assert(!nv_rs_uvm_cmd_needs_rm_lock(0x51, buf, sizeof(buf)));
    return 0;
}}
"""
        run_c_harness("classifier", harness)

    def test_release_drops_node_mutex_before_alloc_put(self):
        body = c_body(self.rmapi, "nv_rs_rmapi_release")
        take = re.search(r"\bnv_rs_file_map_take\s*\(", body)
        unlock = NODE_UNLOCK.search(body)
        put = re.search(r"\bnv_rs_rmapi_alloc_put\s*\(", body)
        self.assertIsNotNone(take)
        self.assertIsNotNone(unlock)
        self.assertIsNotNone(put)
        # Ownership of the file's map reference is detached under nv_rs_rmapi_alloc_lock
        # before nv_rs_rmapi_lock is released, and nv_rs_rmapi_alloc_put runs after unlock.
        self.assertLess(take.end(), unlock.start())
        self.assertGreater(
            put.start(),
            unlock.end(),
            "nv_rs_rmapi_alloc_put must run after unlocking nv_rs_rmapi_lock",
        )
        # Verify nv_rs_rmapi_alloc_put serializes refcount drop under nv_rs_rmapi_alloc_lock
        # and nv_rs_rmapi_alloc_destroy never relies on or acquires nv_rs_rmapi_lock.
        put_body = c_body(self.rmapi, "nv_rs_rmapi_alloc_put")
        self.assertRegex(
            put_body,
            r"(?s)mutex_lock\s*\(\s*&nv_rs_rmapi_alloc_lock\s*\).*?"
            r"nv_rs_alloc_reg_put_ptr\s*\(.*?"
            r"mutex_unlock\s*\(\s*&nv_rs_rmapi_alloc_lock\s*\).*?"
            r"nv_rs_rmapi_alloc_destroy\s*\(",
        )
        destroy_body = c_body(self.rmapi, "nv_rs_rmapi_alloc_destroy")
        self.assertNotIn("nv_rs_rmapi_lock", destroy_body)

        # Verify the production Rust `AllocLedger` + `FileMappingLedger` multithreaded race test
        # covers concurrent last-reference release vs retain on real heap-backed records.
        alloc_reg = (ROOT / "src/nvidia/src/rmapi/alloc_registry.rs").read_text(encoding="utf-8")
        self.assertIn(
            "fn concurrent_unlocked_release_window_preserves_production_alloc_lifetime()",
            alloc_reg,
        )

        # Compiled-C harness exercising the exact extracted `nv_rs_rmapi_alloc_put` body with
        # real heap storage (`malloc`/`free`) and slot-removal semantics matching `AllocLedger::put_ptr`
        # (`*slot = NULL` under `nv_rs_rmapi_alloc_lock` before releasing the lock to destroy):
        # verifies (1) `nv_rs_rmapi_alloc_destroy` frees the heap record strictly once after the
        # last reference drops, (2) never while holding `nv_rs_rmapi_lock`, and (3) once the slot
        # is removed under `nv_rs_rmapi_alloc_lock`, peer `retain_ptr` returns false and never
        # dereferences the freed storage.
        harness = f"""
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>

typedef uint64_t u64;
typedef uint32_t u32;

static pthread_mutex_t nv_rs_rmapi_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t nv_rs_rmapi_alloc_lock = PTHREAD_MUTEX_INITIALIZER;
static _Thread_local int tls_holds_rm_lock = 0;

static void mutex_lock(pthread_mutex_t *m) {{
    assert(pthread_mutex_lock(m) == 0);
    if (m == &nv_rs_rmapi_lock) tls_holds_rm_lock = 1;
}}
static void mutex_unlock(pthread_mutex_t *m) {{
    if (m == &nv_rs_rmapi_lock) tls_holds_rm_lock = 0;
    assert(pthread_mutex_unlock(m) == 0);
}}

#define ALLOC_MAGIC_LIVE 0xA1105AFEu

struct nv_rs_rmapi_alloc {{
    u32 magic;
    u64 charge;
    atomic_int *destroy_count;
    atomic_int *destroy_while_rm_held;
}};

struct alloc_slot {{
    struct nv_rs_rmapi_alloc *ptr;
    u32 users;
    bool freed;
    u64 charge;
}};

static struct alloc_slot g_slot;
static bool g_slot_used = false;
static struct nv_rs_rmapi_alloc *g_file_map = NULL;

static bool nv_rs_file_map_take(struct nv_rs_rmapi_alloc **out) {{
    if (!g_file_map) return false;
    *out = g_file_map;
    g_file_map = NULL;
    return true;
}}

/* Mirrors production `AllocLedger::retain_ptr`: scans live slots by pointer (allowed even after
 * `freed = true` while `users > 0`, fails once `put_ptr` clears the slot). The caller's record may
 * be gone, so it names it by address: a pointer to freed storage has no value to compare. */
static struct nv_rs_rmapi_alloc *nv_rs_alloc_reg_retain_addr(uintptr_t addr) {{
    if (!g_slot_used || (uintptr_t)g_slot.ptr != addr) return NULL;
    g_slot.users++;
    return g_slot.ptr;
}}

/* Mirrors production `AllocLedger::put_ptr`: removes the slot under `alloc_lock` iff `users <= 1`. */
static bool nv_rs_alloc_reg_put_ptr(struct nv_rs_rmapi_alloc *a, u64 *charge) {{
    if (!a || !g_slot_used || g_slot.ptr != a) {{
        *charge = 0;
        return false;
    }}
    if (g_slot.users <= 1) {{
        *charge = g_slot.charge;
        g_slot_used = false;
        g_slot.ptr = NULL;
        return true;
    }}
    g_slot.users--;
    *charge = 0;
    return false;
}}

static void nv_rs_rmapi_alloc_destroy(struct nv_rs_rmapi_alloc *a, u64 charge) {{
    assert(charge == a->charge);
    assert(a->magic == ALLOC_MAGIC_LIVE);
    if (tls_holds_rm_lock)
        atomic_fetch_add(a->destroy_while_rm_held, 1);
    int prev = atomic_fetch_add(a->destroy_count, 1);
    assert(prev == 0);
    a->magic = 0;
    free(a);
}}

/* Exact nv_rs_rmapi_alloc_put body extracted from kernel-open/nvidia/rmapi_node.c */
static void nv_rs_rmapi_alloc_put(struct nv_rs_rmapi_alloc *alloc)
{{{put_body}}}

struct race_ctx {{
    uintptr_t alloc_addr;
    pthread_barrier_t *window_bar;
    bool mark_freed_first;
}};

static void *peer_thread(void *arg) {{
    struct race_ctx *ctx = arg;
    struct nv_rs_rmapi_alloc *held;
    /* Wait until releaser has dropped nv_rs_rmapi_lock before nv_rs_rmapi_alloc_put. */
    pthread_barrier_wait(ctx->window_bar);
    mutex_lock(&nv_rs_rmapi_lock);
    mutex_lock(&nv_rs_rmapi_alloc_lock);
    if (ctx->mark_freed_first && g_slot_used && (uintptr_t)g_slot.ptr == ctx->alloc_addr)
        g_slot.freed = true;
    held = nv_rs_alloc_reg_retain_addr(ctx->alloc_addr);
    mutex_unlock(&nv_rs_rmapi_alloc_lock);
    mutex_unlock(&nv_rs_rmapi_lock);
    if (held) {{
        /* Heap storage must remain allocated and live until peer drops its own hold. */
        assert(held->magic == ALLOC_MAGIC_LIVE);
        assert(atomic_load(held->destroy_count) == 0);
        nv_rs_rmapi_alloc_put(held);
    }}
    return NULL;
}}

static void run_race(bool mark_freed_first, bool start_with_rm_ref) {{
    atomic_int destroy_count;
    atomic_int destroy_while_rm_held;
    atomic_init(&destroy_count, 0);
    atomic_init(&destroy_while_rm_held, 0);

    struct nv_rs_rmapi_alloc *a = malloc(sizeof(*a));
    assert(a != NULL);
    a->magic = ALLOC_MAGIC_LIVE;
    a->charge = 16;
    a->destroy_count = &destroy_count;
    a->destroy_while_rm_held = &destroy_while_rm_held;

    g_slot.ptr = a;
    g_slot.users = start_with_rm_ref ? 2u : 1u;
    g_slot.freed = !start_with_rm_ref;
    g_slot.charge = 16;
    g_slot_used = true;
    g_file_map = a;

    pthread_barrier_t bar;
    assert(pthread_barrier_init(&bar, NULL, 2) == 0);
    struct race_ctx ctx = {{ (uintptr_t)a, &bar, mark_freed_first }};
    pthread_t th;
    assert(pthread_create(&th, NULL, peer_thread, &ctx) == 0);

    /* Releaser sequence matching nv_rs_rmapi_release: detach under alloc_lock, drop
     * nv_rs_rmapi_lock, then call nv_rs_rmapi_alloc_put outside the global RM mutex. */
    struct nv_rs_rmapi_alloc *removed = NULL;
    mutex_lock(&nv_rs_rmapi_lock);
    mutex_lock(&nv_rs_rmapi_alloc_lock);
    bool had_map = nv_rs_file_map_take(&removed);
    mutex_unlock(&nv_rs_rmapi_alloc_lock);
    mutex_unlock(&nv_rs_rmapi_lock);
    assert(had_map && removed == a);

    /* Open the exact concurrency window between rm_lock unlock and alloc_put. */
    pthread_barrier_wait(&bar);
    nv_rs_rmapi_alloc_put(removed);

    assert(pthread_join(th, NULL) == 0);
    pthread_barrier_destroy(&bar);

    if (start_with_rm_ref) {{
        /* RM-object hold still keeps heap storage live until RM frees its own ref. */
        assert(a->magic == ALLOC_MAGIC_LIVE);
        assert(atomic_load(&destroy_count) == 0);
        nv_rs_rmapi_alloc_put(a);
    }}
    assert(!g_slot_used);
    assert(atomic_load(&destroy_count) == 1);
    assert(atomic_load(&destroy_while_rm_held) == 0);
}}

int main(void) {{
    for (int i = 0; i < 100; ++i) {{
        run_race(false, true);
        run_race(true, true);
        run_race(false, false);
    }}
    return 0;
}}
"""
        run_c_harness("release_lifetime", harness, extra_cflags=("-pthread",))

    def test_deferred_drain_ends_early_only_with_no_flush_and_no_range_pending(self):
        uvm_rs = without_comments((ROOT / "src/nvidia/kernel/uvm_node.rs").read_text(encoding="utf-8"))
        funcs = dict(rust_functions(uvm_rs))
        drain = funcs["drain_deferred_tlb_and_frees"]
        # A range that waits only for a held page tree leaves TLB_FLUSH_PENDING clear, so the flag
        # alone must not end the pass: nothing would free its pages once the hold is lifted.
        self.assertRegex(
            drain,
            r"(?s)^(?:(?!\breturn\b).)*if\s+!tlb_pending\s*&&\s*!has_pending_free\s*\{\s*return;\s*\}"
            r"(?:(?!\breturn\b).)*$",
        )
        publish = funcs["publish_and_schedule_deferred_tlb_drain"]
        self.assertLess(
            publish.index("TLB_FLUSH_PENDING.store(true"),
            publish.index("arm_managed_flush_worker()"),
        )
        self.assertLess(
            publish.index("arm_managed_flush_worker()"),
            publish.index("nv_rs_uvm_schedule_deferred_drain()"),
        )
        free_slot = funcs["free_managed_range_slot"]
        self.assertLess(
            free_slot.index("slot.pending_free = true;"),
            free_slot.index("publish_and_schedule_deferred_tlb_drain()"),
            "slot.pending_free must be stored before publishing TLB_FLUSH_PENDING",
        )
        self.assertIn("publish_and_schedule_deferred_tlb_drain()", funcs["flush_eager_managed_trees_trylock"])
        helper = funcs["drain_deferred_tlb_needs_escalation"]
        self.assertRegex(
            helper,
            r"(?s)drain_deferred_tlb_and_frees\s*\(\s*rm_lock_held\s*\)\s*;.*?"
            r"!\s*rm_lock_held\s*&&\s*owner_has_pending_deferred_flush\s*\(\s*owner\s*,\s*other_owner\s*\)",
            "drain_deferred_tlb_needs_escalation must drain and escalate only for the calling owner's pending flush",
        )
        file_ioctl = funcs["nv_rs_uvm_file_ioctl"]
        self.assertRegex(
            file_ioctl,
            r"(?s)if\s+drain_deferred_tlb_needs_escalation\s*\(\s*file\s+as\s+usize\s*,\s*other_owner\s*,\s*rm_lock_held\s*\)\s*\{\s*return\s+1\s*;\s*\}.*?"
            r"try_ioctl_without_rm",
            "nv_rs_uvm_file_ioctl must escalate (return 1) before try_ioctl_without_rm",
        )

    def test_version_lock_is_leaf_outside_firmware_probe(self):
        kw_skip = {
            "_", "mut", "ref", "let", "const", "static", "pub", "fn",
            "if", "else", "match", "while", "for", "loop", "in", "as",
            "true", "false", "Some", "None", "Ok", "Err",
        }
        use_stmt_pat = re.compile(r"\buse\s+([^;]+);", flags=re.S)
        type_alias_pat = re.compile(
            r"\btype\s+((?:r#)?[A-Za-z_]\w*)\s*(?:<[^>]*>)?\s*=\s*([^;]+);",
            flags=re.S,
        )

        def step_delim_depth(ch, bd, pd, kd):
            """Advance `(brace, paren, bracket)` nesting depths for one character."""
            if ch == "{":
                return bd + 1, pd, kd
            if ch == "}":
                return max(0, bd - 1), pd, kd
            if ch == "(":
                return bd, pd + 1, kd
            if ch == ")":
                return bd, max(0, pd - 1), kd
            if ch == "[":
                return bd, pd, kd + 1
            if ch == "]":
                return bd, pd, max(0, kd - 1)
            return bd, pd, kd

        def step_type_delim_depth(ch, pd, kd, ad):
            """Advance `(paren, bracket, angle)` nesting depths for closure param/type scans."""
            if ch == "<":
                return pd, kd, ad + 1
            if ch == ">":
                return pd, kd, max(0, ad - 1)
            _, pd, kd = step_delim_depth(ch, 0, pd, kd)
            return pd, kd, ad

        def split_top_level(text, sep, *, keep_tail=True):
            """Split `text` on single-char `sep` outside `{}`/`()`/`[]`.
            Returns `(parts, tail)` when `keep_tail=False`, or stripped segments
            (including non-empty tail) when `keep_tail=True`."""
            parts = []
            cur = []
            bd = pd = kd = 0
            for ch in text:
                if ch == sep and bd == 0 and pd == 0 and kd == 0:
                    parts.append("".join(cur).strip())
                    cur = []
                else:
                    bd, pd, kd = step_delim_depth(ch, bd, pd, kd)
                    cur.append(ch)
            tail = "".join(cur).strip()
            if not keep_tail:
                return parts, tail
            if tail:
                parts.append(tail)
            return parts

        def split_top_level_commas(expr):
            return split_top_level(expr, ",")

        def parse_use_tree(prefix, tree_src):
            """Expand a Rust `use` tree into `(path_segments, orig_name, alias_name)` tuples."""
            out = []
            for entry in split_top_level_commas(tree_src):
                entry = entry.strip()
                if not entry:
                    continue
                brace_pos = entry.find("{")
                if brace_pos != -1:
                    head = entry[:brace_pos].strip()
                    close_b = entry.rfind("}")
                    inner = entry[brace_pos + 1:close_b] if close_b > brace_pos else ""
                    head_segs = [s.strip() for s in head.split("::") if s.strip()]
                    out.extend(parse_use_tree(prefix + head_segs, inner))
                    continue
                m_as = re.match(r"^(.*?)\s+as\s+((?:r#)?[A-Za-z_]\w*)$", entry, flags=re.S)
                if m_as:
                    segs = prefix + [s.strip() for s in m_as[1].split("::") if s.strip()]
                    alias = m_as[2]
                else:
                    segs = prefix + [s.strip() for s in entry.split("::") if s.strip()]
                    alias = segs[-1] if segs else ""
                if not segs:
                    continue
                if segs[-1] == "self":
                    if len(segs) >= 2:
                        out.append((segs[:-2], segs[-2], alias if m_as else segs[-2]))
                elif segs[-1] == "*":
                    out.append((segs[:-1], "*", "*"))
                else:
                    out.append((segs[:-1], segs[-1], alias))
            return out

        def parse_use_stmts(text):
            entries = []
            for um in use_stmt_pat.finditer(text):
                entries.extend(parse_use_tree([], um[1]))
            return entries

        def collect_guard_type_names(clean_text):
            """Collect `VersionLockGuard` and every transitive `use ... as` / `type` alias."""
            guard_names = {"VersionLockGuard"}
            use_entries = parse_use_stmts(clean_text)
            type_entries = [
                (
                    tm[1][2:] if tm[1].startswith("r#") else tm[1],
                    re.findall(r"(?:r#)?([A-Za-z_]\w*)", tm[2]),
                )
                for tm in type_alias_pat.finditer(clean_text)
            ]
            g_changed = True
            while g_changed:
                g_changed = False
                for _, orig, alias in use_entries:
                    orig_n = orig[2:] if orig.startswith("r#") else orig
                    alias_n = alias[2:] if alias.startswith("r#") else alias
                    if orig_n in guard_names and alias_n not in kw_skip and alias_n not in guard_names:
                        guard_names.add(alias_n)
                        g_changed = True
                for t_alias, rhs_toks in type_entries:
                    if t_alias not in kw_skip and t_alias not in guard_names:
                        if any(tok in guard_names for tok in rhs_toks):
                            guard_names.add(t_alias)
                            g_changed = True
            return guard_names

        def _guard_head_pat(guard_names):
            alt = "|".join(re.escape(g) for g in sorted(guard_names, key=len, reverse=True))
            return rf"(?:\b(?:r#)?(?:{alt})|<\s*(?:(?:r#)?[A-Za-z_]\w*\s*::\s*)*(?:r#)?(?:{alt})(?:\s+as\s+[^>]*)?\s*>)"

        def build_guard_acquire_pat(guard_names):
            return re.compile(rf"{_guard_head_pat(guard_names)}\s*::\s*(?:r#)?acquire\s*\(\s*\)")

        def find_version_guard_bindings(code, guard_names=None, guard_acq_matches=None):
            """Return `(var_name, stmt_end, scope_end)` for every `let` binding whose value
            holds a `VersionLockGuard::acquire()` (or aliased guard `acquire()`) directly or
            wrapped (e.g. `Some(...)` or `if cond { Some(Guard::acquire()) } else { None }`),
            without conflating inner-scoped guards dropped inside a block expression."""
            if guard_acq_matches is None:
                if guard_names is None:
                    guard_names = collect_guard_type_names(code)
                guard_acq_matches = list(build_guard_acquire_pat(guard_names).finditer(code))
            bindings = []
            seen = set()
            for acq in guard_acq_matches:
                # Walk backward from `acq` to locate the statement that owns `acq`'s value.
                # Stop at `;` OR at a completed top-level block statement `}` (unless followed by
                # an expression continuation such as `else`, `.`, `,`, `&&`, `||`, `?`). If `acq`
                # is a tail expression of an inner `{ ... }` block, step out of that block into
                # the enclosing expression/statement.
                pos = acq.start()
                owning_let = None
                outer_stmt_start = 0
                while pos > 0:
                    cur = pos - 1
                    brace_d = paren_d = brack_d = 0
                    stmt_start = None
                    enclosing_open_brace = None
                    while cur >= 0:
                        c = code[cur]
                        if c == "}":
                            if (
                                stmt_start is None
                                and brace_d == 0
                                and paren_d == 0
                                and brack_d == 0
                                and not re.match(
                                    r"\s*(?:else\b|\.|,|&&|\|\||\?|=|:)", code[cur + 1:pos]
                                )
                            ):
                                stmt_start = cur + 1
                            brace_d += 1
                        elif c == "{":
                            if brace_d == 0:
                                enclosing_open_brace = cur
                                if stmt_start is None:
                                    stmt_start = cur + 1
                                break
                            brace_d -= 1
                        elif c == ")":
                            paren_d += 1
                        elif c == "(":
                            paren_d = max(0, paren_d - 1)
                        elif c == "]":
                            brack_d += 1
                        elif c == "[":
                            brack_d = max(0, brack_d - 1)
                        elif (
                            c == ";"
                            and stmt_start is None
                            and brace_d == 0
                            and paren_d == 0
                            and brack_d == 0
                        ):
                            stmt_start = cur + 1
                        cur -= 1
                    if stmt_start is None:
                        stmt_start = 0
                    outer_stmt_start = stmt_start
                    prefix_stmt = code[stmt_start:pos]
                    m = re.match(
                        r"\s*(?:#\[[^\]]*\]\s*)*let\s+(?:mut\s+)?([A-Za-z_]\w*)(?:\s*:\s*[^=;{]+)?\s*=",
                        prefix_stmt,
                    )
                    if m:
                        owning_let = (m[1], stmt_start + m.start(), stmt_start + m.end() - 1)
                        break
                    m_pat = re.match(
                        r"\s*(?:#\[[^\]]*\]\s*)*let\s+.+?(?<![=!<>])=(?!=)",
                        prefix_stmt,
                        flags=re.S,
                    )
                    if m_pat:
                        # Non-identifier `let` pattern (tuple, `let Some(_g) = ... else`,
                        # struct pattern, etc.): record with a non-droppable sentinel (`None`)
                        # so `version_guard_may_cover` keeps the guard held until scope exit
                        # and a later `drop(...)` on a sibling binding cannot release it.
                        owning_let = (None, stmt_start + m_pat.start(), stmt_start + m_pat.end() - 1)
                        break
                    # No `let` on this statement: if `acq` is part of the tail expression of the
                    # enclosing `{ ... }` block (no top-level `;` between `pos` and that block's
                    # closing `}`), keep walking out of `enclosing_open_brace`.
                    if enclosing_open_brace is None:
                        break
                    tail_block = block_body(code, enclosing_open_brace + 1)
                    rel = pos - (enclosing_open_brace + 1)
                    after_pos = tail_block[rel:]
                    # Check whether a top-level `;` terminates `acq`'s statement inside this block.
                    if split_top_level(after_pos, ";", keep_tail=False)[0]:
                        break
                    pos = enclosing_open_brace

                def find_stmt_end(start_pos, min_pos):
                    idx = start_pos
                    bd_l = pd_l = kd_l = 0
                    pending_headers = 0
                    last_was_else = False
                    open_brace_is_scrutinee = False
                    while idx < len(code):
                        ch = code[idx]
                        if (
                            bd_l == 0
                            and pd_l == 0
                            and kd_l == 0
                            and (ch.isalpha() or ch == "_")
                        ):
                            w_end = idx + 1
                            while w_end < len(code) and (
                                code[w_end].isalnum() or code[w_end] == "_"
                            ):
                                w_end += 1
                            word = code[idx:w_end]
                            if word in ("if", "match", "while", "for"):
                                if not (last_was_else and word == "if"):
                                    pending_headers += 1
                                last_was_else = False
                            elif word == "else":
                                pending_headers += 1
                                last_was_else = True
                            else:
                                last_was_else = False
                            idx = w_end
                            continue
                        if ch == "{":
                            if bd_l == 0 and pd_l == 0 and kd_l == 0:
                                open_brace_is_scrutinee = (
                                    pending_headers > 0
                                    and not last_was_else
                                    and re.search(
                                        r"(?:\b(?:match|if|while|in|mut|unsafe)\b|[=!&|+\-*/%^<>])\s*$",
                                        code[start_pos:idx],
                                    )
                                    is not None
                                )
                                last_was_else = False
                            bd_l += 1
                        elif ch == "}":
                            if bd_l == 0:
                                return idx
                            bd_l -= 1
                            if bd_l == 0 and pd_l == 0 and kd_l == 0:
                                if open_brace_is_scrutinee:
                                    open_brace_is_scrutinee = False
                                else:
                                    if pending_headers > 0:
                                        pending_headers -= 1
                                    if (
                                        pending_headers == 0
                                        and idx >= min_pos
                                        and not re.match(
                                            r"\s*(?:else\b|as\b|\.|,|&&|\|\||\?|=|:)",
                                            code[idx + 1:],
                                        )
                                    ):
                                        return idx + 1
                        elif ch in "()[]":
                            _, pd_l, kd_l = step_delim_depth(ch, 0, pd_l, kd_l)
                        elif ch == ";" and bd_l == 0 and pd_l == 0 and kd_l == 0:
                            return idx + 1
                        idx += 1
                    return len(code)

                def add_stmt_temp_coverage(stmt_lo, stmt_hi):
                    """Record every probe position in `[stmt_lo, stmt_hi]` that can execute
                    while `acq`'s temporary guard is live:
                    1. Expressions lexically after `acq.end()` through `stmt_hi`.
                    2. Enclosing callees whose `(...)` argument list spans `acq`.
                    3. Deferred closure bodies written before `acq.start()` inside the same
                       enclosing statement/initializer (e.g. `f(|| probe(), acquire())`),
                       without marking earlier directly-evaluated sibling expressions such as
                       `(probe(), acquire())`."""
                    if acq.end() < stmt_hi:
                        bindings.append((None, acq.end(), stmt_hi))
                    prefix_slice = code[stmt_lo:acq.start()]
                    # Enclosing callees whose argument list contains `acq`.
                    for cm in re.finditer(r"\b[A-Za-z_]\w*\s*\(", prefix_slice):
                        open_p = stmt_lo + cm.end() - 1
                        pdepth = 0
                        k = open_p
                        close_p = len(code)
                        while k < len(code):
                            if code[k] == "(":
                                pdepth += 1
                            elif code[k] == ")":
                                pdepth -= 1
                                if pdepth == 0:
                                    close_p = k
                                    break
                            k += 1
                        if close_p > acq.end():
                            bindings.append((None, stmt_lo + cm.start(), stmt_lo + cm.end()))
                    # Deferred closure bodies before `acq.start()` in `[stmt_lo, acq.start()]`.
                    ci = stmt_lo
                    while ci < acq.start():
                        if code[ci] != "|":
                            ci += 1
                            continue
                        before = code[stmt_lo:ci]
                        if not re.search(
                            r"(?:^|[(\[,={;:>&]|(?:\b(?:move|async|static|mut)))\s*$",
                            before,
                        ):
                            ci += 1
                            continue
                        if ci + 1 < acq.start() and code[ci + 1] == "|":
                            close_bar = ci + 1
                        else:
                            k = ci + 1
                            p_d = k_d = a_d = 0
                            close_bar = None
                            while k < acq.start():
                                ch = code[k]
                                if ch in "()[]<>":
                                    p_d, k_d, a_d = step_type_delim_depth(ch, p_d, k_d, a_d)
                                elif p_d == 0 and k_d == 0 and a_d == 0:
                                    if ch == "|":
                                        close_bar = k
                                        break
                                    if ch in ";{" or code[k:k + 2] == "=>":
                                        break
                                k += 1
                            if close_bar is None:
                                ci += 1
                                continue
                        j = close_bar + 1
                        while j < acq.start() and code[j].isspace():
                            j += 1
                        if code[j:j + 2] == "->":
                            j += 2
                            p_d = k_d = a_d = 0
                            while j < acq.start():
                                ch = code[j]
                                if ch in "()[]<>":
                                    p_d, k_d, a_d = step_type_delim_depth(ch, p_d, k_d, a_d)
                                elif ch in "{;" and p_d == 0 and k_d == 0 and a_d == 0:
                                    break
                                j += 1
                        body_start = j
                        if body_start >= acq.start():
                            ci = close_bar + 1
                            continue
                        if code[body_start] == "{":
                            b_d = 0
                            k = body_start
                            body_end = acq.start()
                            while k < acq.start():
                                if code[k] == "{":
                                    b_d += 1
                                elif code[k] == "}":
                                    b_d -= 1
                                    if b_d == 0:
                                        body_end = k + 1
                                        break
                                k += 1
                            bindings.append((None, body_start, body_end))
                            ci = body_end
                        else:
                            b_d = p_d = k_d = 0
                            k = body_start
                            is_match_arm = False
                            while k < acq.start():
                                ch = code[k]
                                if ch == "{":
                                    b_d += 1
                                elif ch == "}":
                                    if b_d == 0:
                                        break
                                    b_d -= 1
                                elif ch == "(":
                                    p_d += 1
                                elif ch == ")":
                                    if p_d == 0:
                                        break
                                    p_d -= 1
                                elif ch == "[":
                                    k_d += 1
                                elif ch == "]":
                                    if k_d == 0:
                                        break
                                    k_d -= 1
                                elif b_d == 0 and p_d == 0 and k_d == 0:
                                    if code[k:k + 2] == "=>":
                                        is_match_arm = True
                                        break
                                    if ch in ",;":
                                        break
                                k += 1
                            if is_match_arm:
                                ci = close_bar + 1
                                continue
                            bindings.append((None, body_start, k))
                            ci = max(k, close_bar + 1)

                def is_stmt_block_end(prefix_text):
                    """Return True iff `prefix_text` ends with a `}` block in statement
                    position inside an enclosing `{ ... }` block (Rust grammar: an
                    `ExpressionWithBlock` starting a statement — bare `{ ... }`, `if`,
                    `while`, `for`, `loop`, `match`, `unsafe`, or `'label:` — terminates the
                    statement at `}`, so a following `&`/`&&` begins a unary borrow; outside
                    block statement position, or when preceded by an expression/operator such
                    as `false || if ...`, a following `&`/`&&` is a binary operator)."""
                    s = prefix_text.rstrip()
                    if not s.endswith("}"):
                        return False
                    delims = []
                    open_b = None
                    for idx_b, ch_b in enumerate(s):
                        if ch_b in "{([":
                            delims.append((ch_b, idx_b))
                        elif ch_b in "})]":
                            if not delims:
                                return False
                            op_ch, op_idx = delims.pop()
                            if idx_b == len(s) - 1:
                                if op_ch != "{":
                                    return False
                                open_b = op_idx
                    if open_b is None or not delims or delims[-1][0] != "{":
                        return False
                    enclosing_brace_idx = delims[-1][1]
                    inside_block = s[enclosing_brace_idx + 1:open_b]
                    block_stmt_start_pat = re.compile(
                        r"^(?:#\[[^\]]*\]\s*)*(?:'[A-Za-z_]\w*\s*:\s*)?"
                        r"(?:$|\{|(?:if|while|for|loop|match|unsafe)\b)"
                    )
                    stmt_seg_start = 0
                    bd_i = pd_i = kd_i = 0
                    open_is_scrutinee = False
                    for j, ch_i in enumerate(inside_block):
                        if ch_i == "{":
                            if bd_i == 0 and pd_i == 0 and kd_i == 0:
                                open_is_scrutinee = (
                                    re.search(
                                        r"(?:\b(?:match|if|while|in|mut|unsafe)\b|"
                                        r"[=!&|+\-*/%^<>])\s*$",
                                        inside_block[stmt_seg_start:j],
                                    )
                                    is not None
                                )
                            bd_i += 1
                        elif ch_i == "}":
                            if bd_i > 0:
                                bd_i -= 1
                                if bd_i == 0 and pd_i == 0 and kd_i == 0:
                                    if open_is_scrutinee:
                                        open_is_scrutinee = False
                                    elif (
                                        block_stmt_start_pat.match(
                                            inside_block[stmt_seg_start:].lstrip()
                                        )
                                        is not None
                                        and not re.match(
                                            r"\s*(?:else\b|as\b|\.|,|&&|\|\||\?|=|:)",
                                            inside_block[j + 1:],
                                        )
                                    ):
                                        stmt_seg_start = j + 1
                        elif ch_i in "()[]":
                            _, pd_i, kd_i = step_delim_depth(ch_i, 0, pd_i, kd_i)
                        elif ch_i == ";" and bd_i == 0 and pd_i == 0 and kd_i == 0:
                            stmt_seg_start = j + 1
                    tail_head = inside_block[stmt_seg_start:].lstrip()
                    return block_stmt_start_pat.match(tail_head) is not None

                def is_borrowed_in_init(init_prefix):
                    """Return True iff a unary `&` (including stacked borrows like `&&`,
                    `&&mut`, `&mut &`, or wrapping an enclosing container such as `&Some(acq)` /
                    `&(1, acq)` / `&[acq]`) applies to `acq` inside a `let _ = ...;`
                    initializer, extending its temporary lifetime to block exit."""
                    k = len(init_prefix) - 1
                    b_d = p_d = k_d = 0
                    blocked = False
                    while k >= 0:
                        ch = init_prefix[k]
                        if ch == "}":
                            b_d += 1
                        elif ch == "{":
                            if b_d == 0:
                                before_b = init_prefix[:k]
                                # If `{` opens the body of `if`/`match`/`while`/`for`, any `&`
                                # inside its condition/scrutinee does not borrow the block; only
                                # a `&` preceding the control-flow keyword itself can.
                                if re.search(
                                    r"\b(?:if|match|while|for)\b", before_b
                                ) and not re.search(
                                    r"(?:^|[(\[{,;=:&]|\bmut)\s*$",
                                    before_b,
                                ):
                                    blocked = True
                                else:
                                    blocked = False
                            else:
                                b_d -= 1
                        elif ch == ")":
                            p_d += 1
                        elif ch == "(":
                            if p_d == 0:
                                blocked = False
                            else:
                                p_d -= 1
                        elif ch == "]":
                            k_d += 1
                        elif ch == "[":
                            if k_d == 0:
                                blocked = False
                            else:
                                k_d -= 1
                        elif b_d == 0 and p_d == 0 and k_d == 0:
                            if ch.isalpha() or ch == "_":
                                w_start = k
                                while w_start > 0 and (
                                    init_prefix[w_start - 1].isalnum()
                                    or init_prefix[w_start - 1] == "_"
                                ):
                                    w_start -= 1
                                if init_prefix[w_start:k + 1] in (
                                    "if",
                                    "match",
                                    "while",
                                    "for",
                                ):
                                    blocked = False
                                k = w_start - 1
                                continue
                            if ch in ",;":
                                blocked = True
                            elif ch == "&":
                                run_start = k
                                while run_start > 0 and init_prefix[run_start - 1] == "&":
                                    run_start -= 1
                                if not blocked:
                                    before_amp = init_prefix[:run_start]
                                    if re.search(
                                        r"(?:^|[(\[{,;=!?:|+\-*/%^<>]|"
                                        r"\b(?:mut|ref|return|break|match|if|else|while|in|move))\s*$",
                                        before_amp,
                                    ) or is_stmt_block_end(before_amp):
                                        return True
                                k = run_start - 1
                                continue
                        k -= 1
                    return False

                if owning_let is None:
                    # Unbound acquisition inside an expression statement (e.g. passed as a
                    # call argument alongside a callback): keep post-acquisition expressions,
                    # enclosing callees, and deferred callbacks tracked through statement end
                    # while letting bare / block-statement temporaries drop immediately.
                    expr_end = find_stmt_end(outer_stmt_start, acq.end())
                    add_stmt_temp_coverage(outer_stmt_start, expr_end)
                    continue
                var_name, let_start, eq_pos = owning_let
                # Find terminating `;` of this `let` statement at balanced depth 0.
                i = let_start
                bd = pd = kd = 0
                stmt_end = None
                while i < len(code):
                    c = code[i]
                    if c == "}" and bd == 0:
                        break
                    if c == ";" and bd == 0 and pd == 0 and kd == 0:
                        stmt_end = i + 1
                        break
                    bd, pd, kd = step_delim_depth(c, bd, pd, kd)
                    i += 1
                if stmt_end is None:
                    continue
                add_stmt_temp_coverage(let_start, stmt_end)
                if var_name == "_":
                    # `let _ = expr;` drops at `;` UNLESS temporary lifetime extension applies
                    # via `&` applied to the acquisition (e.g. `let _ = &VersionLockGuard::acquire();`),
                    # in which case Rust keeps the guard live until the enclosing block exits.
                    if is_borrowed_in_init(code[eq_pos + 1:acq.start()]):
                        scope = block_body(code + "}", stmt_end)
                        bindings.append((None, stmt_end, stmt_end + len(scope)))
                    continue
                if let_start in seen:
                    continue
                scope = block_body(code + "}", stmt_end)
                seen.add(let_start)
                bindings.append((var_name, stmt_end, stmt_end + len(scope)))
            return bindings

        def top_level_statements(segment):
            """Split `segment` into top-level statements outside nested `{}`/`()`/`[]`,
            preserving statement boundaries at closing `}` of block statements (such as
            `if let Some(_g) = opt {}`) while keeping struct patterns on the LHS of `let`."""
            stmts = []
            cur = []
            bd = pd = kd = 0
            in_let_pat_brace = False
            for ch in segment:
                if ch == "{":
                    if bd == 0:
                        prefix = "".join(cur).strip()
                        m_let = re.match(r"^(?:#\[[^\]]*\]\s*)*let\b", prefix)
                        if m_let and not re.search(
                            r"(?<![=!<>])=(?!=)", prefix[m_let.end():]
                        ):
                            in_let_pat_brace = True
                            cur.append(ch)
                    elif in_let_pat_brace:
                        cur.append(ch)
                    bd += 1
                elif ch == "}":
                    if bd > 0:
                        bd -= 1
                        if in_let_pat_brace:
                            cur.append(ch)
                            if bd == 0:
                                in_let_pat_brace = False
                        elif bd == 0 and pd == 0 and kd == 0:
                            s = "".join(cur).strip()
                            if s:
                                stmts.append(s)
                            cur = []
                elif bd == 0 or in_let_pat_brace:
                    if bd == 0:
                        if ch == ";" and pd == 0 and kd == 0:
                            s = "".join(cur).strip()
                            if s:
                                stmts.append(s)
                            cur = []
                        else:
                            _, pd, kd = step_delim_depth(ch, 0, pd, kd)
                            cur.append(ch)
                    else:
                        cur.append(ch)
            return stmts

        def version_guard_may_cover(code, call, guard_names=None, guard_acq_matches=None):
            """Fail-closed probe check: tracks direct, optional/wrapped, and destructured
            `VersionLockGuard` (and aliased guard) bindings; borrowing (`&_g`), shadowing
            (`let _g = ...; drop(_g);`), or capturing inside a closure (`|| drop(g)`) does
            not release the lock — only an executed standalone top-level `drop(g);` statement
            on a single-identifier binding before any enclosing-scope shadowing binding of `g`
            ends coverage before `call`."""
            for var_name, guard_end, scope_end in find_version_guard_bindings(
                code, guard_names, guard_acq_matches=guard_acq_matches
            ):
                if guard_end > call.start() or call.end() > scope_end:
                    continue
                if var_name is None:
                    return True
                drop_stmt = re.compile(
                    rf"^(?:(?:core|std)::mem::)?drop\s*\(\s*{re.escape(var_name)}\s*\)$"
                )
                shadow_pat = re.compile(rf"\b{re.escape(var_name)}\b")
                released = False
                for stmt in top_level_statements(code[guard_end:call.start()]):
                    if drop_stmt.match(stmt):
                        released = True
                        break
                    let_m = re.match(
                        r"^(?:#\[[^\]]*\]\s*)*let\b(.*?)(?:(?<![=!<>])=(?!=)|\Z)",
                        stmt,
                        flags=re.S,
                    )
                    if let_m and shadow_pat.search(let_m[1]):
                        break
                if not released:
                    return True
            return False

        def locked_block_returns_gen_snapshot(lhs_pat, block_src, snap):
            """Verify that the tuple element bound to `snap` in `let (...) = { ... };` is
            actually produced from `VERSION_CONFIG_GEN.(load|fetch_add)` (directly or via a
            local variable initialized from `VERSION_CONFIG_GEN` and not reassigned)."""
            lhs_m = re.match(r"^\s*\((.*)\)\s*$", lhs_pat.strip(), flags=re.S)
            if lhs_m is None:
                return False
            pat_elems = [
                re.sub(r"^\s*mut\s+", "", e.strip())
                for e in split_top_level_commas(lhs_m[1])
            ]
            if snap not in pat_elems:
                return False
            snap_idx = pat_elems.index(snap)
            # Split `block_src` into top-level `;`-terminated statements plus trailing expression.
            stmts, tail_expr = split_top_level(block_src, ";", keep_tail=False)
            ret_m = re.match(r"^\((.*)\)$", tail_expr, flags=re.S)
            if ret_m is None:
                return False
            ret_elems = split_top_level_commas(ret_m[1])
            if snap_idx >= len(ret_elems):
                return False
            elem = ret_elems[snap_idx].strip()
            gen_expr_pat = re.compile(
                r"^(?:VERSION_CONFIG_GEN\s*\.\s*load\s*\([^()]*\)"
                r"|VERSION_CONFIG_GEN\s*\.\s*fetch_add\s*\([^()]*\)\s*\.\s*wrapping_add\s*\(\s*1\s*\))\Z"
            )
            if gen_expr_pat.match(elem):
                return True
            # Otherwise `elem` must be a local variable bound to `VERSION_CONFIG_GEN.(load|fetch_add)`
            # inside this locked block (e.g. `let next_gen = VERSION_CONFIG_GEN.fetch_add(...).wrapping_add(1);`)
            # and never shadowed or reassigned to another value before the returned tuple.
            if not re.match(r"^[A-Za-z_]\w*$", elem):
                return False
            bound_from_gen = False
            let_pat = re.compile(rf"^let\s+(?:mut\s+)?{re.escape(elem)}(?:\s*:[^=]+)?\s*=\s*(.+)$", flags=re.S)
            assign_pat = re.compile(rf"^{re.escape(elem)}\s*=(?!=)\s*(.+)$", flags=re.S)
            for stmt in stmts:
                lm = let_pat.match(stmt)
                if lm:
                    bound_from_gen = bool(gen_expr_pat.match(lm[1].strip()))
                    continue
                am = assign_pat.match(stmt)
                if am:
                    bound_from_gen = bool(gen_expr_pat.match(am[1].strip()))
            return bound_from_gen

        def setter_errors(fn_name, body):
            errors = []
            code = strip_string_literals(body)
            guard_names = collect_guard_type_names(code)
            guard_acq_pat = build_guard_acquire_pat(guard_names)
            guard_head = _guard_head_pat(guard_names)
            probes = list(re.finditer(r"\bauto_default_version_for_abi\s*\(", code))
            if not probes:
                return [f"{fn_name} missing auto_default_version_for_abi"]
            for probe_match in probes:
                if version_guard_may_cover(code, probe_match, guard_names):
                    errors.append(
                        f"{fn_name} calls auto_default_version_for_abi while holding VersionLockGuard"
                    )
            if len(probes) != 1:
                errors.append(
                    f"{fn_name} must call auto_default_version_for_abi exactly once (found {len(probes)})"
                )
            probe = probes[0].start()
            prefix = code[:probe]
            if len(guard_acq_pat.findall(prefix)) != 1:
                errors.append(
                    f"{fn_name} should take VersionLockGuard exactly once before auto_default_version_for_abi"
                )
            scoped = re.search(
                rf"(?s)\{{\s*let\s+(_\w+)\s*=\s*{guard_head}\s*::\s*(?:r#)?acquire\s*\(\s*\)\s*;([^}}]*)\}}\s*;",
                prefix,
            )
            if scoped is None:
                errors.append(
                    f"{fn_name} must drop initial VersionLockGuard before auto_default_version_for_abi"
                )
            elif re.search(rf"\b{re.escape(scoped[1])}\b", scoped[2]):
                errors.append(
                    f"{fn_name} must not move or reuse the initial VersionLockGuard out of its block"
                )
            # Restrict post-probe checks to the enclosing auto-resolution block (`loop { ... }`
            # or `if need_auto { ... }`) so non-auto `else` branches are not conflated with it.
            post_tail = code[probe:]
            auto_post = block_body(post_tail + "}", 0)
            publish_calls = (
                ("publish_driver_version_locked",)
                if fn_name == "nv_rs_rmapi_set_driver_version"
                else ("sync_auto_booted_driver_version",)
            )
            direct_store_syms = (
                "set_auto_driver_version",
                "set_configured_driver_version",
                "set_driver_version_override",
            )
            for store_sym in direct_store_syms:
                if re.search(rf"\b{store_sym}\s*\(", code):
                    errors.append(
                        f"{fn_name} must not call {store_sym} directly (must go through publish_driver_version_locked)"
                    )
            gen_guard = re.search(
                r"(?s)\bif\s+VERSION_CONFIG_GEN\.load\s*\([^)]*\)\s*==\s*([A-Za-z_]\w*)"
                r"(?:\s*&&\s*[^{]+)?\s*\{",
                auto_post,
            )
            if gen_guard is None:
                errors.append(
                    f"{fn_name} must compare VERSION_CONFIG_GEN.load(...) == snapshot before publishing"
                )
            else:
                guarded_body = block_body(auto_post, gen_guard.end())
                outside_guard = (
                    auto_post[:gen_guard.start()]
                    + auto_post[gen_guard.end() + len(guarded_body):]
                )
                pub_matches = []
                for publish_call in publish_calls:
                    if publish_call not in guarded_body:
                        errors.append(
                            f"{fn_name} must guard {publish_call} inside VERSION_CONFIG_GEN revalidation block"
                        )
                    if re.search(rf"\b{re.escape(publish_call)}\s*\(", outside_guard):
                        errors.append(
                            f"{fn_name} must not call {publish_call} outside VERSION_CONFIG_GEN revalidation block"
                        )
                    pub_matches.extend(
                        re.finditer(rf"\b{re.escape(publish_call)}\s*\(", auto_post)
                    )
                # Require a SINGLE post-probe VersionLockGuard binding whose scope continuously
                # covers BOTH the generation comparison AND every publication call (rejecting
                # `drop(_ver_guard); let _pub_guard = VersionLockGuard::acquire();` split locks).
                post_guard_pat = r"\blet\s+(_\w+)\s*=\s*VersionLockGuard::acquire\s*\(\s*\)\s*;"
                continuous_guard = False
                for g in re.finditer(post_guard_pat, auto_post):
                    if g[1] == "_" or g.end() > gen_guard.start():
                        continue
                    scope = block_body(auto_post + "}", g.end())
                    scope_end = g.end() + len(scope)
                    targets = [gen_guard, *pub_matches]
                    if all(
                        t.start() >= g.end()
                        and t.end() <= scope_end
                        and not re.search(rf"\b{re.escape(g[1])}\b", auto_post[g.end():t.start()])
                        for t in targets
                    ):
                        continuous_guard = True
                        break
                if not continuous_guard:
                    errors.append(
                        f"{fn_name} must hold a single VersionLockGuard across VERSION_CONFIG_GEN revalidation and every publication"
                    )
                snap = gen_guard[1]
                # Require the generation snapshot to be initialized directly by the pre-probe
                # locked block that also captures/updates the ABI state, and never shadowed or
                # reassigned between that block and the comparison.
                abi_expr = (
                    "current_gsp_abi_for_version"
                    if fn_name == "nv_rs_rmapi_set_driver_version"
                    else "set_gsp_abi"
                )
                locked_snap = re.search(
                    rf"(?s)\blet\s+([^;={{}}]*\b{re.escape(snap)}\b[^;={{}}]*)=\s*\{{\s*"
                    r"let\s+(_\w+)\s*=\s*VersionLockGuard::acquire\s*\(\s*\)\s*;([^}]*)\}\s*;",
                    prefix,
                )
                if (
                    locked_snap is None
                    or not locked_block_returns_gen_snapshot(locked_snap[1], locked_snap[3], snap)
                    or abi_expr not in locked_snap[3]
                ):
                    errors.append(
                        f"{fn_name} generation snapshot {snap} must be captured inside the pre-probe locked {abi_expr} block"
                    )
                else:
                    after_locked = prefix[locked_snap.end():] + auto_post[:gen_guard.start()]
                    if re.search(
                        rf"\blet\b[^;]*\b{re.escape(snap)}\b|\b{re.escape(snap)}\s*=(?!=)",
                        after_locked,
                    ):
                        errors.append(
                            f"{fn_name} generation snapshot {snap} must not be shadowed or reassigned after the pre-probe locked block"
                        )
            return errors

        rmapi = without_comments((ROOT / "src/nvidia/kernel/rmapi_node.rs").read_text(encoding="utf-8"))
        funcs = dict(rust_functions(rmapi))
        for fn_name in ("auto_default_version_for_abi", "nv_rs_profile_select"):
            scrubbed = strip_string_literals(funcs[fn_name])
            self.assertNotIn("VersionLockGuard", scrubbed, f"{fn_name} must never take VersionLockGuard")
            self.assertNotIn("nv_rs_version_lock", scrubbed, f"{fn_name} must never take nv_rs_version_lock")
        for fn_name in ("nv_rs_rmapi_set_driver_version", "nv_rs_rmapi_set_gsp_abi"):
            body = funcs[fn_name]
            self.assertEqual(setter_errors(fn_name, body), [])
            # Mutation 1: moving the guard out of its scoped block must be rejected.
            moved_guard = re.sub(
                r"(\{\s*let\s+(_\w+)\s*=\s*VersionLockGuard::acquire\s*\(\s*\)\s*;[^}]*)(\}\s*;)",
                r"\1 \2 \3",
                body,
                count=1,
            )
            self.assertTrue(
                any("move or reuse" in e for e in setter_errors(fn_name, moved_guard)),
                f"{fn_name} gate must reject moved VersionLockGuard",
            )
            # Mutation 2: removing the generation comparison while retaining fetch_add must fail.
            no_cmp = re.sub(
                r"VERSION_CONFIG_GEN\.load\s*\([^)]*\)\s*==\s*[A-Za-z_]\w*",
                "true",
                body,
                count=1,
            )
            self.assertTrue(
                any("compare VERSION_CONFIG_GEN" in e for e in setter_errors(fn_name, no_cmp)),
                f"{fn_name} gate must reject missing VERSION_CONFIG_GEN comparison even when increment remains",
            )
            # Mutation 3: removing the post-probe VersionLockGuard::acquire() while retaining
            # generation comparison and fetch_add must fail.
            probe_idx = body.find("auto_default_version_for_abi")
            no_post_lock = body[:probe_idx] + re.sub(
                r"\blet\s+_\w+\s*=\s*VersionLockGuard::acquire\s*\(\s*\)\s*;",
                "",
                body[probe_idx:],
                count=1,
            )
            self.assertTrue(
                any("hold a single VersionLockGuard" in e for e in setter_errors(fn_name, no_post_lock)),
                f"{fn_name} gate must reject missing post-probe VersionLockGuard",
            )
            # Mutation 4: acquiring VersionLockGuard only inside the generation `if` body is too late.
            late_lock = body[:probe_idx] + re.sub(
                r"\blet\s+_\w+\s*=\s*VersionLockGuard::acquire\s*\(\s*\)\s*;\s*"
                r"(if\s+VERSION_CONFIG_GEN\.load\s*\([^)]*\)\s*==\s*[A-Za-z_]\w*(?:\s*&&\s*[^{]+)?\s*\{)",
                r"\1 let _late = VersionLockGuard::acquire();",
                body[probe_idx:],
                count=1,
            )
            self.assertTrue(
                any("hold a single VersionLockGuard" in e for e in setter_errors(fn_name, late_lock)),
                f"{fn_name} gate must reject post-comparison VersionLockGuard",
            )
            # Mutation 5: split-lock dropping `_ver_guard` and reacquiring `_pub_guard` inside
            # the generation-validation `if` body must fail.
            split_lock = body[:probe_idx] + re.sub(
                r"(if\s+VERSION_CONFIG_GEN\.load\s*\([^)]*\)\s*==\s*[A-Za-z_]\w*(?:\s*&&\s*[^{]+)?\s*\{)",
                r"\1 drop(_ver_guard); let _pub_guard = VersionLockGuard::acquire();",
                body[probe_idx:],
                count=1,
            )
            self.assertTrue(
                any("hold a single VersionLockGuard" in e for e in setter_errors(fn_name, split_lock)),
                f"{fn_name} gate must reject split VersionLockGuard between comparison and publication",
            )
            # Mutation 6: shadowing or reassigning the generation snapshot after probing must fail.
            snap_name = "gen_before" if fn_name == "nv_rs_rmapi_set_driver_version" else "expected_gen"
            shadow_snap = re.sub(
                r"(let\s+default_ver\s*=\s*auto_default_version_for_abi\([^)]*\);)",
                rf"\1 let {snap_name} = VERSION_CONFIG_GEN.load(core::sync::atomic::Ordering::Relaxed);",
                body,
                count=1,
            )
            self.assertTrue(
                any("shadowed or reassigned" in e for e in setter_errors(fn_name, shadow_snap)),
                f"{fn_name} gate must reject post-probe snapshot shadowing",
            )
            reassign_snap = re.sub(
                r"(let\s+default_ver\s*=\s*auto_default_version_for_abi\([^)]*\);)",
                rf"\1 {snap_name} = VERSION_CONFIG_GEN.load(core::sync::atomic::Ordering::Relaxed);",
                body,
                count=1,
            )
            self.assertTrue(
                any("shadowed or reassigned" in e for e in setter_errors(fn_name, reassign_snap)),
                f"{fn_name} gate must reject post-probe snapshot reassignment",
            )
            # Mutation 7: moving the VERSION_CONFIG_GEN snapshot load AFTER the pre-probe locked
            # block (so ABI and generation are not captured atomically under the same lock) must fail.
            unlocked_snap = re.sub(
                rf"\blet\s*\(\s*{snap_name}\s*,\s*(\w+)\s*\)\s*=\s*\{{\s*"
                r"(let\s+_\w+\s*=\s*VersionLockGuard::acquire\s*\(\s*\)\s*;[^}]*)\}\s*;",
                rf"let \1 = {{ \2 }}; let {snap_name} = VERSION_CONFIG_GEN.load(core::sync::atomic::Ordering::Relaxed);",
                body,
                count=1,
                flags=re.S,
            )
            self.assertTrue(
                any("captured inside the pre-probe locked" in e for e in setter_errors(fn_name, unlocked_snap)),
                f"{fn_name} gate must reject generation snapshot read outside the pre-probe locked block",
            )
            # Mutation 7b: inserting a direct version store into a setter must be rejected.
            direct_store = body + "\nset_driver_version_override(b\"580.178.04\");"
            self.assertTrue(
                any("must not call set_driver_version_override directly" in e for e in setter_errors(fn_name, direct_store)),
                f"{fn_name} gate must reject direct version stores outside publish_driver_version_locked",
            )
            # Mutation 7c: inserting a second auto_default_version_for_abi call under the
            # post-probe VersionLockGuard must be rejected.
            second_locked_probe = body[:probe_idx] + re.sub(
                r"(\blet\s+_\w+\s*=\s*VersionLockGuard::acquire\s*\(\s*\)\s*;)",
                r"\1 let _ = auto_default_version_for_abi(GspAbiVersion::R580);",
                body[probe_idx:],
                count=1,
            )
            self.assertNotEqual(
                second_locked_probe,
                body,
                f"{fn_name} post-probe VersionLockGuard anchor missing",
            )
            second_probe_errs = setter_errors(fn_name, second_locked_probe)
            self.assertTrue(
                any("while holding VersionLockGuard" in e for e in second_probe_errs),
                f"{fn_name} gate must reject a second auto_default_version_for_abi under post-probe VersionLockGuard",
            )
            self.assertTrue(
                any("exactly once" in e for e in second_probe_errs),
                f"{fn_name} gate must reject multiple auto_default_version_for_abi calls",
            )
            # Mutation 7d: reading VERSION_CONFIG_GEN inside the locked block while returning a
            # constant `0` in the snapshot tuple element must be rejected.
            if fn_name == "nv_rs_rmapi_set_driver_version":
                const_ret = re.sub(
                    r"(?s)(let\s+_ver_guard\s*=\s*VersionLockGuard::acquire\s*\(\s*\)\s*;\s*)\("
                    r"\s*VERSION_CONFIG_GEN\.load\s*\([^)]*\)\s*,",
                    r"\1let _seen = VERSION_CONFIG_GEN.load(core::sync::atomic::Ordering::Relaxed); (0,",
                    body,
                    count=1,
                )
            else:
                const_ret = body.replace(
                    "(next_gen, nv_rs_core::rmapi::client::is_auto_driver_version())",
                    "(0, nv_rs_core::rmapi::client::is_auto_driver_version())",
                    1,
                )
            self.assertNotEqual(const_ret, body, f"{fn_name} constant-return mutation anchor missing")
            self.assertTrue(
                any("captured inside the pre-probe locked" in e for e in setter_errors(fn_name, const_ret)),
                f"{fn_name} gate must reject locked block that loads VERSION_CONFIG_GEN but returns 0",
            )
            # Mutation 7e: returning an altered generation expression (`load(...) + 1` or
            # `wrapping_add(1) + 1`) instead of the exact generation read must be rejected.
            if fn_name == "nv_rs_rmapi_set_driver_version":
                altered_ret = re.sub(
                    r"(VERSION_CONFIG_GEN\.load\s*\([^)]*\))",
                    r"\1 + 1",
                    body,
                    count=1,
                )
            else:
                altered_ret = body.replace(
                    ".wrapping_add(1);",
                    ".wrapping_add(1) + 1;",
                    1,
                )
            self.assertNotEqual(altered_ret, body, f"{fn_name} altered-generation mutation anchor missing")
            self.assertTrue(
                any("captured inside the pre-probe locked" in e for e in setter_errors(fn_name, altered_ret)),
                f"{fn_name} gate must reject locked block returning altered VERSION_CONFIG_GEN expression",
            )
        # Verify shared publication helper enforces exact locked store order (each store once,
        # never out-of-order/duplicated) and never reaches firmware probes directly or transitively.
        expected_order = [
            "VERSION_CONFIG_GEN.fetch_add",
            "set_auto_driver_version",
            "set_configured_driver_version",
            "set_driver_version_override",
        ]
        direct_store_syms = (
            "set_auto_driver_version",
            "set_configured_driver_version",
            "set_driver_version_override",
        )

        def fn_bodies_map(src):
            by_name = {}
            for name, body in rust_functions(src):
                by_name.setdefault(name, []).append(body)
            return by_name

        def direct_store_errors(src):
            errs = []
            # Exempt ONLY the test teardown `impl Drop for VersionTestGuard`, never production `drop`.
            vtg_drop_bodies = set()
            vtg_impl = re.search(r"\bimpl\s+Drop\s+for\s+VersionTestGuard\s*\{", src)
            if vtg_impl is not None:
                vtg_block = block_body(src, vtg_impl.end())
                for name, body in rust_functions(vtg_block):
                    if name == "drop":
                        vtg_drop_bodies.add(body)
            for name, body in rust_functions(src):
                if name == "publish_driver_version_locked":
                    continue
                if name == "drop" and body in vtg_drop_bodies:
                    continue
                scrubbed = strip_string_literals(body)
                for store_sym in direct_store_syms:
                    if re.search(rf"\b{store_sym}\s*\(", scrubbed):
                        errs.append(
                            f"{name} must not call {store_sym} directly outside publish_driver_version_locked"
                        )
            return errs

        def publish_helper_errors(fn_bodies, pub_src):
            errs = []
            if not pub_src:
                return ["missing publish_driver_version_locked helper"]
            pub_code = strip_string_literals(pub_src)
            if "VersionLockGuard::acquire" in pub_code:
                errs.append("publish_driver_version_locked must not acquire VersionLockGuard")
            # Walk ALL bodies of every transitive callee in `rmapi_node.rs` so duplicate cfg
            # definitions cannot hide an earlier body reaching `nv_rs_firmware_installed`.
            visited = {"publish_driver_version_locked"}
            queue = [pub_code]
            while queue:
                cur = queue.pop()
                if "nv_rs_firmware_installed" in cur:
                    errs.append("publish_driver_version_locked transitively reaches nv_rs_firmware_installed")
                    break
                for callee in re.findall(r"\b([A-Za-z_]\w*)\s*\(", cur):
                    if callee in fn_bodies and callee not in visited:
                        visited.add(callee)
                        queue.extend(strip_string_literals(b) for b in fn_bodies[callee])
            # Require every store symbol in `expected_order` to appear exactly once and in order.
            positions = []
            for sym in expected_order:
                matches = list(re.finditer(rf"\b{re.escape(sym)}\s*\(", pub_code))
                if len(matches) != 1:
                    errs.append(
                        f"publish_driver_version_locked must call {sym} exactly once (found {len(matches)})"
                    )
                else:
                    positions.append(matches[0].start())
            if len(positions) == len(expected_order) and positions != sorted(positions):
                errs.append(f"publish_driver_version_locked must execute {expected_order} in order")
            return errs

        def all_publish_helper_errors(fn_bodies):
            bodies = fn_bodies.get("publish_driver_version_locked", [])
            if not bodies:
                return ["missing publish_driver_version_locked helper"]
            errs = []
            for pub_src in bodies:
                errs.extend(publish_helper_errors(fn_bodies, pub_src))
            return errs

        all_funcs = list(rust_functions(rmapi))
        fn_bodies = fn_bodies_map(rmapi)
        self.assertEqual(direct_store_errors(rmapi), [])

        self.assertEqual(all_publish_helper_errors(fn_bodies), [])
        pub_body = fn_bodies["publish_driver_version_locked"][0]
        # Mutation 8: moving publish_driver_version_locked before the generation `if` must fail.
        drv_body = funcs["nv_rs_rmapi_set_driver_version"]
        moved_cfg = re.sub(
            r"(if\s+VERSION_CONFIG_GEN\.load\s*\([^)]*\)\s*==\s*gen_before\s*\{)(.*?)"
            r"(publish_driver_version_locked\(&_ver_guard,\s*true,\s*default_ver\);)",
            r"\3 \1\2",
            drv_body,
            count=1,
            flags=re.S,
        )
        self.assertTrue(
            any("publish_driver_version_locked" in e for e in setter_errors("nv_rs_rmapi_set_driver_version", moved_cfg)),
            "nv_rs_rmapi_set_driver_version gate must reject unguarded publish_driver_version_locked",
        )
        # Mutation 9: calling a firmware-probing resolver from publish_driver_version_locked must fail.
        pub_with_probe = pub_body + "\nlet _ = auto_default_version_for_abi(GspAbiVersion::R580);"
        self.assertTrue(
            any("transitively reaches nv_rs_firmware_installed" in e for e in publish_helper_errors(fn_bodies, pub_with_probe)),
            "publish_driver_version_locked gate must reject transitive firmware probe callees",
        )
        # Mutation 10: appending a repeated out-of-order store in publish_driver_version_locked must fail.
        pub_dup_store = pub_body + "\nnv_rs_core::rmapi::client::set_auto_driver_version(auto);"
        self.assertTrue(
            any("exactly once" in e for e in publish_helper_errors(fn_bodies, pub_dup_store)),
            "publish_driver_version_locked gate must reject repeated/out-of-order stores",
        )
        # Mutation 11: inserting an earlier duplicate `publish_driver_version_locked` with out-of-order
        # stores into source text must fail via `fn_bodies_map` even when the later definition is valid.
        bad_order_fn = (
            "fn publish_driver_version_locked(_guard: &VersionLockGuard, auto: bool, version: &[u8]) {\n"
            "    VERSION_CONFIG_GEN.fetch_add(1, core::sync::atomic::Ordering::Relaxed);\n"
            "    nv_rs_core::rmapi::client::set_driver_version_override(version);\n"
            "    nv_rs_core::rmapi::client::set_configured_driver_version(version);\n"
            "    nv_rs_core::rmapi::client::set_auto_driver_version(auto);\n"
            "}\n"
        )
        dup_pub_src = rmapi.replace(
            "fn publish_driver_version_locked(",
            bad_order_fn + "fn publish_driver_version_locked(",
            1,
        )
        self.assertNotEqual(dup_pub_src, rmapi, "publish_driver_version_locked anchor missing")
        self.assertTrue(
            any("in order" in e for e in all_publish_helper_errors(fn_bodies_map(dup_pub_src))),
            "publish_driver_version_locked gate must validate duplicates extracted by fn_bodies_map",
        )
        # Mutation 12: inserting a direct store in an earlier duplicate cfg definition (host
        # `set_vaspace_page_directory_full`) must be rejected even though a later guest stub exists.
        self.assertGreaterEqual(
            len(fn_bodies.get("set_vaspace_page_directory_full", [])),
            2,
            "expected host + guest definitions of set_vaspace_page_directory_full",
        )
        host_store_mut = re.sub(
            r"(fn\s+set_vaspace_page_directory_full\b[^{]*\{)",
            r'\1 nv_rs_core::rmapi::client::set_driver_version_override(b"580.178.04");',
            rmapi,
            count=1,
        )
        self.assertTrue(
            any("set_vaspace_page_directory_full" in e for e in direct_store_errors(host_store_mut)),
            "direct-store ban must inspect earlier duplicate definitions",
        )
        # Mutation 13: inserting a direct store in production `VersionLockGuard::drop` must fail.
        prod_drop_mut = re.sub(
            r"(impl\s+Drop\s+for\s+VersionLockGuard\s*\{(?:\s*#\[[^\]]*\])*\s*fn\s+drop\s*\([^)]*\)\s*\{)",
            r'\1 nv_rs_core::rmapi::client::set_driver_version_override(b"580.178.04");',
            rmapi,
            count=1,
            flags=re.S,
        )
        self.assertNotEqual(prod_drop_mut, rmapi, "VersionLockGuard::drop anchor missing")
        self.assertTrue(
            any("drop must not call set_driver_version_override" in e for e in direct_store_errors(prod_drop_mut)),
            "direct-store ban must reject stores in production VersionLockGuard::drop",
        )
        # Mutation 14: duplicated callee in source text whose earlier body reaches
        # `nv_rs_firmware_installed` must fail via `fn_bodies_map`.
        dup_probe_src = (
            rmapi
            + "\nfn dup_probe_helper() { nv_rs_firmware_installed(); }\n"
            + "fn dup_probe_helper() {}\n"
        )
        self.assertTrue(
            any(
                "transitively reaches nv_rs_firmware_installed" in e
                for e in publish_helper_errors(
                    fn_bodies_map(dup_probe_src), pub_body + "\ndup_probe_helper();"
                )
            ),
            "transitive firmware-probe walk must inspect all duplicate bodies extracted by fn_bodies_map",
        )
        # Also verify no function holds VersionLockGuard across direct, transitive,
        # module-scoped `use ... as` aliased, or function-pointer firmware-probing callees
        # (retaining duplicate cfg bodies, respecting module scope and local shadowing, and
        # treating borrowed guards as still held).
        def probe_under_lock_errors(src):
            const_bind_pat = re.compile(
                r"\b(?:const|static)\s+(?:mut\s+)?([A-Za-z_]\w*)\s*:[^;=]*=([^;]+);",
                flags=re.S,
            )
            let_stmt_pat = re.compile(
                r"^((?:#\[[^\]]*\]\s*)*)let\s+(.+?)\s*(?<![=!<>])=(?!=)(.+);$",
                flags=re.S,
            )
            const_stmt_pat = re.compile(
                r"^((?:#\[[^\]]*\]\s*)*)(?:pub(?:\([^)]*\))?\s+)?(?:const|static)\s+"
                r"(?:mut\s+)?([A-Za-z_]\w*)\s*:[^;=]*=(.+);$",
                flags=re.S,
            )
            assign_stmt_pat = re.compile(
                r"^((?:#\[[^\]]*\]\s*)*)([A-Za-z_]\w*)\s*(?<![=!<>])=(?!=)(.+);$",
                flags=re.S,
            )
            attr_path_prefix = r"^(?:::\s*)?(?:(?:r#)?[A-Za-z_]\w*\s*::\s*)*(?:r#)?"

            def attr_may_remove_item(attr_body):
                body = attr_body.strip()
                if re.match(attr_path_prefix + r"cfg\s*\(", body):
                    return True
                m_ca = re.match(attr_path_prefix + r"cfg_attr\s*\(", body)
                if not m_ca:
                    return False
                close_p = body.rfind(")")
                if close_p < m_ca.end():
                    return True
                inner_args = split_top_level_commas(body[m_ca.end():close_p])
                return any(attr_may_remove_item(arg) for arg in inner_args[1:])

            def has_removing_cfg_attr(attrs_text):
                return any(
                    attr_may_remove_item(am[1])
                    for am in re.finditer(r"#\[([^\]]*)\]", attrs_text)
                )

            def lhs_binding_idents(lhs_raw):
                # Strip top-level `: Type` annotation from `let <pat>: <ty> = ...`.
                bd = pd = kd = 0
                colon_idx = None
                for idx_c, ch_c in enumerate(lhs_raw):
                    if ch_c == ":" and bd == 0 and pd == 0 and kd == 0:
                        prev_c = lhs_raw[idx_c - 1] if idx_c > 0 else ""
                        next_c = lhs_raw[idx_c + 1] if idx_c + 1 < len(lhs_raw) else ""
                        if prev_c != ":" and next_c != ":":
                            colon_idx = idx_c
                            break
                    bd, pd, kd = step_delim_depth(ch_c, bd, pd, kd)
                pat_part = lhs_raw[:colon_idx] if colon_idx is not None else lhs_raw
                return [
                    tok for tok in re.findall(r"\b([A-Za-z_]\w*)\b", pat_part)
                    if tok not in kw_skip and not tok[0].isupper()
                ]

            def mask_non_value_spans(clean_text):
                """Replace `use ...;` items and `let <lhs> [: <ty>] =` declaration headers
                with spaces (preserving character offsets) so bare-reference scans check
                only value expressions and never flag declaration LHS names."""
                chars = list(clean_text)
                for um in use_stmt_pat.finditer(clean_text):
                    for k_u in range(um.start(), um.end()):
                        chars[k_u] = " "
                for lm in re.finditer(
                    r"\blet\s+([^;{}]+?)\s*(?<![=!<>])=(?!=)",
                    clean_text,
                    flags=re.S,
                ):
                    for k_l in range(lm.start(), lm.end()):
                        chars[k_l] = " "
                return "".join(chars)

            def cfg_requires_test(expr):
                """True only when a `#[cfg(...)]` predicate unconditionally requires `test`."""
                expr = expr.strip()
                if expr == "test":
                    return True
                if expr.startswith("all(") and expr.endswith(")"):
                    return any(cfg_requires_test(a) for a in split_top_level_commas(expr[4:-1]))
                if expr.startswith("any(") and expr.endswith(")"):
                    args = split_top_level_commas(expr[4:-1])
                    return bool(args) and all(cfg_requires_test(a) for a in args)
                return False

            def preceding_outer_attrs(text, item_pos):
                """Return the list of outer `#[...]` attribute texts immediately preceding
                an item at `item_pos` (skipping optional `unsafe` and `pub`/`pub(...)`)."""
                j = item_pos - 1
                while j >= 0 and text[j].isspace():
                    j -= 1
                if (
                    j >= 5
                    and text[j - 5:j + 1] == "unsafe"
                    and (j == 5 or not (text[j - 6].isalnum() or text[j - 6] == "_"))
                ):
                    j -= 6
                    while j >= 0 and text[j].isspace():
                        j -= 1
                # Optional `pub` or `pub(...)` directly before the item.
                if j >= 0 and text[j] == ")":
                    depth = 1
                    k = j - 1
                    while k >= 0 and depth > 0:
                        if text[k] == ")":
                            depth += 1
                        elif text[k] == "(":
                            depth -= 1
                        k -= 1
                    while k >= 0 and text[k].isspace():
                        k -= 1
                    if k >= 2 and text[k - 2:k + 1] == "pub" and (k == 2 or not (text[k - 3].isalnum() or text[k - 3] == "_")):
                        j = k - 3
                elif j >= 2 and text[j - 2:j + 1] == "pub" and (j == 2 or not (text[j - 3].isalnum() or text[j - 3] == "_")):
                    j -= 3
                attrs = []
                while j >= 0:
                    while j >= 0 and text[j].isspace():
                        j -= 1
                    if j < 0 or text[j] != "]":
                        break
                    depth = 1
                    k = j - 1
                    while k >= 0 and depth > 0:
                        if text[k] == "]":
                            depth += 1
                        elif text[k] == "[":
                            depth -= 1
                        k -= 1
                    if depth != 0 or k < 0 or text[k] != "#":
                        break
                    # Inner attributes `#![...]` belong to the enclosing module, not this item.
                    if k + 1 < len(text) and text[k + 1] == "!":
                        break
                    attrs.append(text[k:j + 1])
                    j = k - 1
                return attrs

            def mod_has_cfg_test_only(text, mod_pos):
                """Return True iff `mod` at `mod_pos` carries an outer `#[cfg(...)]` that
                unconditionally requires `test` (skipping optional `pub(...)` visibility)."""
                for attr in preceding_outer_attrs(text, mod_pos):
                    inner = attr[2:-1].strip()
                    m_cfg = re.match(r"^(?:r#)?cfg\s*\((.*)\)$", inner, flags=re.S)
                    if m_cfg and cfg_requires_test(m_cfg[1]):
                        return True
                return False

            clean_src = strip_string_literals(src)
            # Build module tree `(id, name, start, end, parent, children, cfg_test_only)` so
            # `use ... as` aliases, plain `use` imports, `const`/`static`/`type` bindings,
            # `#[cfg(test)]` guards, and `fn` definitions resolve against their exact module path.
            modules = [{
                "id": 0, "name": None, "start": 0, "end": len(clean_src),
                "parent": None, "children": {}, "cfg_test_only": False,
            }]
            for mm in re.finditer(r"\bmod\s+([A-Za-z_]\w*)\s*\{", clean_src):
                mb = block_body(clean_src, mm.end())
                m_start = mm.end()
                m_end = mm.end() + len(mb)
                modules.append({
                    "id": len(modules),
                    "name": mm[1],
                    "start": m_start,
                    "end": m_end,
                    "parent": 0,
                    "children": {},
                    "cfg_test_only": mod_has_cfg_test_only(clean_src, mm.start()),
                })
            # Assign exact innermost parent module and populate direct children map.
            for m in modules[1:]:
                best_p = 0
                best_span = len(clean_src) + 1
                for cand in modules:
                    if cand["id"] == m["id"]:
                        continue
                    if cand["start"] <= m["start"] and m["end"] <= cand["end"]:
                        span = cand["end"] - cand["start"]
                        if span < best_span:
                            best_span = span
                            best_p = cand["id"]
                m["parent"] = best_p
                modules[best_p]["children"].setdefault(m["name"], set()).add(m["id"])

            def mod_of(pos):
                best_id = 0
                best_span = len(clean_src) + 1
                for m in modules:
                    if m["start"] <= pos <= m["end"]:
                        span = m["end"] - m["start"]
                        if span < best_span:
                            best_span = span
                            best_id = m["id"]
                return best_id

            def parse_fn_params(sig_text):
                p_open = sig_text.find("(")
                p_close = sig_text.rfind(")")
                if p_open == -1 or p_close <= p_open:
                    return set()
                params = set()
                for part in split_top_level_commas(sig_text[p_open + 1:p_close]):
                    for ident in lhs_binding_idents(part):
                        params.add(ident)
                return params

            # Collect all functions with their exact module IDs, parameter names, spans, and return types.
            fn_records = []
            fn_spans = []
            for fn_m in re.finditer(RUST_FN_SIGNATURE, clean_src):
                fn_name = fn_m[1]
                fn_body = block_body(clean_src, fn_m.end())
                fn_mod = mod_of(fn_m.start())
                fn_params = parse_fn_params(fn_m[0])
                fn_ret = fn_m[0].split("->", 1)[1] if "->" in fn_m[0] else ""
                fn_records.append((fn_name, fn_mod, fn_body, fn_params, fn_m.start(), fn_ret))
                fn_spans.append((fn_m.end(), fn_m.end() + len(fn_body)))

            # For each module, extract its own direct item text (excluding child modules
            # and function bodies) to read module-scoped `use` imports, `type` aliases,
            # local type definitions, and `const`/`static`.
            local_type_def_pat = re.compile(
                r"\b(?:struct|enum|union|trait)\s+((?:r#)?[A-Za-z_]\w*)\b"
            )
            mod_direct_items = {}
            for m in modules:
                m_chars = list(clean_src[m["start"]:m["end"]])
                m_off = m["start"]
                for child in modules:
                    if child["parent"] == m["id"]:
                        for k_c in range(max(0, child["start"] - m_off), min(len(m_chars), child["end"] - m_off)):
                            m_chars[k_c] = " "
                for fs, fe in fn_spans:
                    if m["start"] <= fs and fe <= m["end"]:
                        for k_f in range(fs - m_off, fe - m_off):
                            m_chars[k_f] = " "
                direct_txt = "".join(m_chars)
                local_defs = {
                    (dm[1][2:] if dm[1].startswith("r#") else dm[1])
                    for dm in local_type_def_pat.finditer(direct_txt)
                    if not has_removing_cfg_attr(
                        " ".join(preceding_outer_attrs(direct_txt, dm.start()))
                    )
                }
                local_defs.discard("VersionLockGuard")
                mod_direct_items[m["id"]] = {
                    "use_entries": parse_use_stmts(direct_txt),
                    "type_entries": [
                        (
                            tm[1][2:] if tm[1].startswith("r#") else tm[1],
                            tm[2],
                        )
                        for tm in type_alias_pat.finditer(direct_txt)
                    ],
                    "local_type_defs": local_defs,
                    "const_binds": [
                        (cm[1], cm[2])
                        for cm in const_bind_pat.finditer(direct_txt)
                    ],
                }

            seed_probers = {"nv_rs_firmware_installed", "auto_default_version_for_abi"}
            # `(mod_id, fn_name)` pairs known to probe firmware.
            fn_probers = {(0, s) for s in seed_probers}
            # Per-module visible prober identifiers and imported module aliases.
            mod_probers = {m["id"]: set(seed_probers) for m in modules}
            mod_imports = {m["id"]: {} for m in modules}

            def resolve_mod_path(segments, cur_mod, local_mod_imports=None):
                """Resolve a `::`-separated module path starting from `cur_mod`, returning
                the set of matching module IDs (empty if it refers to a type/external crate)."""
                if not segments:
                    return {cur_mod}
                idx_s = 0
                first = segments[0]
                if first == "crate":
                    cur_mods = {0}
                    idx_s = 1
                    if idx_s < len(segments) and segments[idx_s] == "rmapi_node":
                        idx_s += 1
                elif first == "rmapi_node":
                    cur_mods = {0}
                    idx_s = 1
                elif first == "self":
                    cur_mods = {cur_mod}
                    idx_s = 1
                elif first == "super":
                    cur_mods = {cur_mod}
                    while idx_s < len(segments) and segments[idx_s] == "super":
                        cur_mods = {
                            modules[m]["parent"]
                            for m in cur_mods
                            if modules[m]["parent"] is not None
                        }
                        if not cur_mods:
                            return set()
                        idx_s += 1
                else:
                    cur_mods = set()
                    if local_mod_imports is not None:
                        if first in local_mod_imports:
                            cur_mods.update(local_mod_imports[first])
                    else:
                        if first in modules[cur_mod]["children"]:
                            cur_mods.update(modules[cur_mod]["children"][first])
                        if first in mod_imports[cur_mod]:
                            cur_mods.update(mod_imports[cur_mod][first])
                    if not cur_mods:
                        return set()
                    idx_s = 1
                while idx_s < len(segments):
                    seg = segments[idx_s]
                    next_mods = set()
                    for m in cur_mods:
                        if seg in modules[m]["children"]:
                            next_mods.update(modules[m]["children"][seg])
                        if seg in mod_imports[m]:
                            next_mods.update(mod_imports[m][seg])
                    if not next_mods:
                        return set()
                    cur_mods = next_mods
                    idx_s += 1
                return cur_mods

            def is_qualified_prober_ref(text, match_start, sym, cur_mod, local_mod_imp, all_fn_names):
                pm = re.search(r"((?:[A-Za-z_]\w*\s*::\s*)+)$", text[:match_start])
                if pm is None:
                    return False
                segments = re.findall(r"[A-Za-z_]\w*", pm[1])
                target_mods = resolve_mod_path(segments, cur_mod, local_mod_imp)
                if target_mods:
                    return any(sym in mod_probers[tm] for tm in target_mods)
                # Non-module qualifier (e.g. `Foo::helper` or `Self::helper` on an `impl`):
                # fail closed against all known prober function names.
                return sym in seed_probers or sym in all_fn_names

            def rhs_has_prober_callable(rhs, syms, cur_mod, local_mod_imp, all_fn_names):
                has_closure = "|" in rhs
                for m in re.finditer(r"\b([A-Za-z_]\w*)\b", rhs):
                    sym = m[1]
                    if sym in kw_skip:
                        continue
                    prefix = rhs[:m.start()]
                    suffix = rhs[m.end():]
                    if re.match(r"\s*::\s*[A-Za-z_]", suffix):
                        continue
                    if re.search(r"(?<!\.)\.\s*$", prefix):
                        is_prober = sym in all_fn_names
                    elif re.search(r"::\s*$", prefix):
                        is_prober = is_qualified_prober_ref(
                            rhs, m.start(), sym, cur_mod, local_mod_imp, all_fn_names
                        )
                    else:
                        is_prober = sym in syms
                    if not is_prober:
                        continue
                    if has_closure or not re.match(r"\s*(?:::\s*<[^>]*>\s*)?\(", suffix):
                        return True
                return False

            def add_mod_targets(target_map, key, mids):
                s = target_map.setdefault(key, set())
                before = len(s)
                s.update(mids)
                return len(s) > before

            def apply_use_mod_entry(path_segs, orig, alias, cur_mod, target_mod_imp, lookup_mod_imp):
                progressed = False
                if orig == "*":
                    src_mods = resolve_mod_path(path_segs, cur_mod, lookup_mod_imp)
                    for sm in src_mods:
                        for src_map in (modules[sm]["children"], mod_imports[sm]):
                            for mname, mids in src_map.items():
                                if add_mod_targets(target_mod_imp, mname, mids):
                                    progressed = True
                    return progressed, False
                imported_mods = resolve_mod_path(path_segs + [orig], cur_mod, lookup_mod_imp)
                if imported_mods and alias not in kw_skip:
                    return add_mod_targets(target_mod_imp, alias, imported_mods), True
                return False, False

            def apply_use_val_entry(path_segs, orig, alias, cur_mod, target_vis, lookup_mod_imp, all_fn_names):
                progressed = False
                src_mods = resolve_mod_path(path_segs, cur_mod, lookup_mod_imp)
                if orig == "*":
                    for sm in src_mods:
                        for sym in mod_probers[sm]:
                            if sym not in target_vis:
                                target_vis.add(sym)
                                progressed = True
                    return progressed
                if src_mods:
                    is_prober = any(orig in mod_probers[sm] for sm in src_mods)
                else:
                    is_prober = orig in seed_probers or orig in all_fn_names
                if is_prober and alias not in target_vis and alias not in kw_skip:
                    target_vis.add(alias)
                    progressed = True
                return progressed

            def sync_mod_probers():
                all_fn_names = {fn_n for _, fn_n in fn_probers}
                progressed = False
                for m in modules:
                    mid = m["id"]
                    vis = mod_probers[mid]
                    for fm, fn_n in fn_probers:
                        if fm == mid and fn_n not in vis:
                            vis.add(fn_n)
                            progressed = True
                    info = mod_direct_items[mid]
                    for path_segs, orig, alias in info["use_entries"]:
                        mod_prog, _ = apply_use_mod_entry(
                            path_segs, orig, alias, mid, mod_imports[mid], None
                        )
                        val_prog = apply_use_val_entry(
                            path_segs, orig, alias, mid, vis, None, all_fn_names
                        )
                        if mod_prog or val_prog:
                            progressed = True
                    for cname, crhs in info["const_binds"]:
                        if cname not in vis and rhs_has_prober_callable(
                            crhs, vis, mid, None, all_fn_names
                        ):
                            vis.add(cname)
                            progressed = True
                return progressed

            def direct_block_items(blk_text):
                """Extract direct top-level `;`-terminated items in `blk_text` (excluding
                nested `{ ... }` bodies) so block-scoped `use`/`const`/`static` items are
                hoisted across the entire block as Rust specifies."""
                items = []
                cur = []
                bd = pd = kd = 0
                keep_brace = False
                type_brace = False
                for ch_b in blk_text:
                    if ch_b == "{":
                        if bd == 0:
                            head_b = "".join(cur).lstrip()
                            type_brace = re.match(
                                r"^(?:#\[[^\]]*\]\s*)*(?:pub(?:\([^)]*\))?\s+)?"
                                r"(?:unsafe\s+)?(?:struct|enum|union|trait)\b",
                                head_b,
                            ) is not None
                            keep_brace = type_brace or re.match(
                                r"^(?:#\[[^\]]*\]\s*)*(?:pub(?:\([^)]*\))?\s+)?"
                                r"(?:use|const|static)\b",
                                head_b,
                            ) is not None
                            if keep_brace:
                                cur.append(ch_b)
                        elif keep_brace:
                            cur.append(ch_b)
                        bd += 1
                    elif ch_b == "}":
                        if bd > 0:
                            bd -= 1
                            if bd == 0:
                                if keep_brace:
                                    cur.append(ch_b)
                                    if type_brace:
                                        s_item = "".join(cur).strip()
                                        if s_item:
                                            items.append(s_item)
                                        cur = []
                                        type_brace = False
                                    keep_brace = False
                                else:
                                    cur = []
                            elif keep_brace:
                                cur.append(ch_b)
                    elif bd == 0:
                        if ch_b == ";" and pd == 0 and kd == 0:
                            cur.append(ch_b)
                            s_item = "".join(cur).strip()
                            if s_item:
                                items.append(s_item)
                            cur = []
                        else:
                            _, pd, kd = step_delim_depth(ch_b, 0, pd, kd)
                            cur.append(ch_b)
                    elif keep_brace:
                        cur.append(ch_b)
                return items

            def merge_effective_mod_imp(outer_mod_imp, local_mod_imp, uncond_mod_aliases):
                eff = {
                    k: set(v)
                    for k, v in outer_mod_imp.items()
                    if k not in uncond_mod_aliases
                }
                for k, v in local_mod_imp.items():
                    eff.setdefault(k, set()).update(v)
                return eff

            def eval_block_state(blk_text, stop_pos, cur_mod, active, outer_mod_imp, all_fn_names, is_enclosing):
                """Evaluate block-hoisted items (`use`/`const`/`static`) and sequential
                statements (`let` shadows, assignments, nested blocks) up to `stop_pos`.
                Returns `(final_active, final_mod_imp, outer_mutated_probers)` where
                `outer_mutated_probers` carries prober assignments made to bindings declared
                outside `blk_text` so closed inner blocks preserve mutations to outer vars."""
                active = set(active)
                # 1. Hoist direct `use` / `const` / `static` items across the full block.
                hoisted_uses = []
                hoisted_consts = []
                for item in direct_block_items(blk_text):
                    um = re.match(
                        r"^((?:#\[[^\]]*\]\s*)*)(?:pub(?:\([^)]*\))?\s+)?use\s+([^;]+);$",
                        item,
                        flags=re.S,
                    )
                    if um:
                        is_cfg = has_removing_cfg_attr(um[1])
                        for path_segs, orig, alias in parse_use_tree([], um[2]):
                            hoisted_uses.append((is_cfg, path_segs, orig, alias))
                        continue
                    cm = const_stmt_pat.match(item)
                    if cm:
                        is_cfg = has_removing_cfg_attr(cm[1])
                        hoisted_consts.append((is_cfg, cm[2], cm[3]))
                # 1a. Resolve block-local module imports monotonically (accumulating
                # cfg-alternative targets so mutually exclusive cfg imports converge).
                block_mod_imp = {}
                uncond_mod_aliases = set()
                mod_changed = True
                while mod_changed:
                    mod_changed = False
                    for is_cfg, path_segs, orig, alias in hoisted_uses:
                        eff_mod_imp = merge_effective_mod_imp(
                            outer_mod_imp, block_mod_imp, uncond_mod_aliases
                        )
                        prog, matched_mod = apply_use_mod_entry(
                            path_segs, orig, alias, cur_mod, block_mod_imp, eff_mod_imp
                        )
                        if prog:
                            mod_changed = True
                        if matched_mod and not is_cfg and alias not in uncond_mod_aliases:
                            uncond_mod_aliases.add(alias)
                            mod_changed = True
                local_mod_imp = merge_effective_mod_imp(
                    outer_mod_imp, block_mod_imp, uncond_mod_aliases
                )

                # 1b. Clear outer value bindings unconditionally shadowed in this block,
                # then propagate block-local value imports and consts monotonically.
                for is_cfg, _, orig, alias in hoisted_uses:
                    if not is_cfg and orig != "*" and alias not in kw_skip and alias not in block_mod_imp:
                        active.discard(alias)
                for is_cfg, cname, _ in hoisted_consts:
                    if not is_cfg and cname not in kw_skip:
                        active.discard(cname)
                val_changed = True
                while val_changed:
                    val_changed = False
                    for _, path_segs, orig, alias in hoisted_uses:
                        if apply_use_val_entry(
                            path_segs, orig, alias, cur_mod, active, local_mod_imp, all_fn_names
                        ):
                            val_changed = True
                    for _, cname, crhs in hoisted_consts:
                        if cname not in active and rhs_has_prober_callable(
                            crhs, active, cur_mod, local_mod_imp, all_fn_names
                        ):
                            active.add(cname)
                            val_changed = True

                # 2. Walk sequential statements and nested `{ ... }` blocks up to `stop_pos`.
                local_lets = set()
                outer_mutated = set()
                cur = []
                pd = kd = 0
                i_b = 0
                limit = min(stop_pos, len(blk_text))
                while i_b < limit:
                    ch_b = blk_text[i_b]
                    if ch_b == "{":
                        inner = block_body(blk_text, i_b + 1)
                        close_b = i_b + 1 + len(inner)
                        if i_b < stop_pos <= close_b and is_enclosing:
                            return eval_block_state(
                                inner, stop_pos - (i_b + 1), cur_mod, active,
                                local_mod_imp, all_fn_names, True
                            )
                        # Closed inner block before `stop_pos`: keep inner `let` shadows
                        # local, but propagate prober assignments to outer bindings.
                        _, _, sub_mut = eval_block_state(
                            inner, len(inner), cur_mod, active,
                            local_mod_imp, all_fn_names, False
                        )
                        for sym_m in sub_mut:
                            active.add(sym_m)
                            if sym_m not in local_lets:
                                outer_mutated.add(sym_m)
                        head_cur = "".join(cur).lstrip()
                        if pd > 0 or kd > 0 or re.match(
                            r"^(?:#\[[^\]]*\]\s*)*(?:pub(?:\([^)]*\))?\s+)?"
                            r"(?:let|const|static|use)\b",
                            head_cur,
                        ):
                            cur.append(blk_text[i_b:close_b + 1])
                        else:
                            cur = []
                        i_b = close_b + 1
                        continue
                    if ch_b == ";" and pd == 0 and kd == 0:
                        cur.append(ch_b)
                        stmt = "".join(cur).strip()
                        cur = []
                        lm = let_stmt_pat.match(stmt)
                        if lm:
                            is_cfg = has_removing_cfg_attr(lm[1])
                            lhs_idents = lhs_binding_idents(lm[2])
                            is_p = rhs_has_prober_callable(
                                lm[3], active, cur_mod, local_mod_imp, all_fn_names
                            )
                            for ln in lhs_idents:
                                if not is_cfg:
                                    local_lets.add(ln)
                                if is_p:
                                    active.add(ln)
                                elif not is_cfg:
                                    active.discard(ln)
                        else:
                            am = assign_stmt_pat.match(stmt)
                            if am and am[2] not in kw_skip:
                                is_cfg = has_removing_cfg_attr(am[1])
                                if rhs_has_prober_callable(
                                    am[3], active, cur_mod, local_mod_imp, all_fn_names
                                ):
                                    active.add(am[2])
                                    if am[2] not in local_lets:
                                        outer_mutated.add(am[2])
                                elif is_enclosing and not is_cfg:
                                    active.discard(am[2])
                    else:
                        _, pd, kd = step_delim_depth(ch_b, 0, pd, kd)
                        cur.append(ch_b)
                    i_b += 1
                return active, local_mod_imp, outer_mutated

            def is_prober_sym_at(val_src, pos, sym, cur_mod, base_vis, clean, all_fn_names):
                prefix = val_src[:pos]
                if re.search(r"(?<!\.)\.\s*$", prefix):
                    # Method receiver: fail closed against known prober function names.
                    return sym in all_fn_names
                if re.match(r"\s*::\s*[A-Za-z_]", val_src[pos + len(sym):]):
                    return False
                base_mod_imp = {}
                for mname, mids in modules[cur_mod]["children"].items():
                    base_mod_imp.setdefault(mname, set()).update(mids)
                for mname, mids in mod_imports[cur_mod].items():
                    base_mod_imp.setdefault(mname, set()).update(mids)
                active, local_mod_imp, _ = eval_block_state(
                    clean, pos, cur_mod, base_vis, base_mod_imp, all_fn_names, True
                )
                if re.search(r"::\s*$", prefix):
                    return is_qualified_prober_ref(
                        val_src, pos, sym, cur_mod, local_mod_imp, all_fn_names
                    )
                return sym in active

            # Pre-tokenize each function body once so functions that mention no known
            # prober (or no VersionLockGuard/alias) are skipped in O(1) without rescanning.
            fn_tokens = [set(re.findall(r"\b([A-Za-z_]\w*)\b", b)) for _, _, b, _, _, _ in fn_records]
            fn_val_srcs = [None] * len(fn_records)

            def get_val_src(idx_f):
                v = fn_val_srcs[idx_f]
                if v is None:
                    v = mask_non_value_spans(fn_records[idx_f][2])
                    fn_val_srcs[idx_f] = v
                return v

            def in_version_lock_tests_mod(mid):
                cur_m = mid
                while cur_m is not None:
                    if modules[cur_m]["name"] == "version_lock_tests" and modules[cur_m]["cfg_test_only"]:
                        return True
                    cur_m = modules[cur_m]["parent"]
                return False

            def strip_raw(ident):
                return ident[2:] if ident.startswith("r#") else ident

            def path_prefix_segs(prefix_text):
                return [strip_raw(s) for s in re.findall(r"(?:r#)?[A-Za-z_]\w*", prefix_text)]

            type_path_pat = re.compile(
                r"(?:::\s*)?((?:(?:r#)?[A-Za-z_]\w*\s*::\s*)*)((?:r#)?[A-Za-z_]\w*)"
            )
            any_acq_head = (
                r"(?:"
                r"<\s*(?:::\s*)?((?:(?:r#)?[A-Za-z_]\w*\s*::\s*)*)((?:r#)?[A-Za-z_]\w*)(?:\s+as\s+[^>]*)?\s*>"
                r"|(?:::\s*)?((?:(?:r#)?[A-Za-z_]\w*\s*::\s*)*)((?:r#)?[A-Za-z_]\w*)"
                r")"
            )
            any_acq_call_pat = re.compile(rf"{any_acq_head}\s*::\s*(?:r#)?acquire\s*\(\s*\)")
            any_acq_bare_pat = re.compile(rf"{any_acq_head}\s*::\s*(?:r#)?acquire\b(?!\s*\(\s*\))")

            def split_acq_match(m_acq):
                if m_acq[2] is not None:
                    return path_prefix_segs(m_acq[1] or ""), strip_raw(m_acq[2])
                return path_prefix_segs(m_acq[3] or ""), strip_raw(m_acq[4])

            # Compute per-module visible `VersionLockGuard` names without leaking aliases across sibling modules.
            mod_guards = {m["id"]: {"VersionLockGuard"} for m in modules}

            def is_guard_type_ref(
                prefix_segs,
                type_name,
                cur_mod,
                cur_guards,
                cur_mod_imp,
                in_self_guard_impl=False,
            ):
                if type_name in kw_skip:
                    return False
                if not prefix_segs and type_name == "Self" and in_self_guard_impl:
                    return True
                if prefix_segs:
                    target_mods = resolve_mod_path(prefix_segs, cur_mod, cur_mod_imp)
                    if target_mods:
                        return any(type_name in mod_guards[tm] for tm in target_mods)
                    return type_name == "VersionLockGuard"
                return type_name in cur_guards

            def text_names_guard_type(
                text, cur_mod, cur_guards, cur_mod_imp, in_self_guard_impl=False
            ):
                for tm in type_path_pat.finditer(text):
                    if is_guard_type_ref(
                        path_prefix_segs(tm[1]),
                        strip_raw(tm[2]),
                        cur_mod,
                        cur_guards,
                        cur_mod_imp,
                        in_self_guard_impl=in_self_guard_impl,
                    ):
                        return True
                return False

            def base_mod_imp_of(cur_mod):
                out = {}
                for mname, mids in modules[cur_mod]["children"].items():
                    out.setdefault(mname, set()).update(mids)
                for mname, mids in mod_imports[cur_mod].items():
                    out.setdefault(mname, set()).update(mids)
                return out

            changed = True
            while changed:
                changed = sync_mod_probers()
                all_fn_names = {fn_n for _, fn_n in fn_probers}
                all_known = set(all_fn_names)
                for vis_s in mod_probers.values():
                    all_known.update(vis_s)
                for idx_f, (fn_name, fn_mod, clean, fn_params, _, _) in enumerate(fn_records):
                    if (fn_mod, fn_name) in fn_probers:
                        continue
                    if not (fn_tokens[idx_f] & all_known):
                        continue
                    base_vis = mod_probers[fn_mod] - fn_params
                    val_src = get_val_src(idx_f)
                    for tok_m in re.finditer(r"\b([A-Za-z_]\w*)\b", val_src):
                        tok = tok_m[1]
                        if tok in kw_skip:
                            continue
                        if is_prober_sym_at(
                            val_src, tok_m.start(), tok, fn_mod, base_vis, clean, all_fn_names
                        ):
                            fn_probers.add((fn_mod, fn_name))
                            changed = True
                            break

            # Propagate per-module `VersionLockGuard` aliases once `mod_imports` has converged.
            g_mod_changed = True
            while g_mod_changed:
                g_mod_changed = False
                for m in modules:
                    mid = m["id"]
                    info = mod_direct_items[mid]
                    local_defs = info["local_type_defs"]
                    gset = mod_guards[mid]
                    for path_segs, orig, alias in info["use_entries"]:
                        orig_n = strip_raw(orig)
                        alias_n = strip_raw(alias)
                        src_mods = resolve_mod_path(path_segs, mid, None)
                        if orig_n == "*":
                            for sm in src_mods:
                                for g in mod_guards[sm]:
                                    if g not in local_defs and g not in gset:
                                        gset.add(g)
                                        g_mod_changed = True
                            continue
                        if path_segs:
                            is_g = (
                                any(orig_n in mod_guards[sm] for sm in src_mods)
                                if src_mods
                                else orig_n == "VersionLockGuard"
                            )
                        else:
                            is_g = orig_n in gset
                        if is_g and alias_n not in kw_skip and alias_n not in gset:
                            gset.add(alias_n)
                            g_mod_changed = True
                    for t_alias, t_rhs in info["type_entries"]:
                        if t_alias not in kw_skip and t_alias not in gset:
                            if text_names_guard_type(t_rhs, mid, gset, None):
                                gset.add(t_alias)
                                g_mod_changed = True

            # Propagate imported `Drop` trait aliases per module (e.g. `use core::ops::Drop as GuardDrop;`)
            # so `impl GuardDrop for VersionLockGuard`, `impl core :: ops :: Drop for VersionLockGuard`,
            # and `use core::ops as guard_ops; impl guard_ops::Drop for VersionLockGuard` are classified
            # as the destructor while file-local unrelated `trait Drop` definitions are excluded.
            mod_drop_traits = {
                m["id"]: (
                    set()
                    if "Drop" in mod_direct_items[m["id"]]["local_type_defs"]
                    else {"Drop"}
                )
                for m in modules
            }
            drop_mod_changed = True
            while drop_mod_changed:
                drop_mod_changed = False
                for m in modules:
                    mid = m["id"]
                    info = mod_direct_items[mid]
                    local_defs = info["local_type_defs"]
                    dset = mod_drop_traits[mid]
                    for path_segs, orig, alias in info["use_entries"]:
                        orig_n = strip_raw(orig)
                        alias_n = strip_raw(alias)
                        clean_segs = [strip_raw(s) for s in path_segs if s]
                        src_mods = resolve_mod_path(path_segs, mid, None)
                        if orig_n == "*":
                            for sm in src_mods:
                                for d in mod_drop_traits[sm]:
                                    if d not in local_defs and d not in dset:
                                        dset.add(d)
                                        drop_mod_changed = True
                            continue
                        if clean_segs:
                            is_drop = (
                                any(orig_n in mod_drop_traits[sm] for sm in src_mods)
                                if src_mods
                                else orig_n == "Drop"
                            )
                        else:
                            is_drop = orig_n in dset
                        if is_drop and alias_n not in kw_skip and alias_n not in dset:
                            dset.add(alias_n)
                            drop_mod_changed = True

            def local_scope_at(clean, cur_mod, pos, in_self_guard_impl=False):
                """Resolve `(guard_names, mod_imports, drop_traits)` visible at `pos` inside
                function body `clean`, hoisting only direct `use`/`type`/type-def items of
                blocks that enclose `pos`."""
                cur_guards = set(mod_guards[cur_mod])
                if in_self_guard_impl:
                    cur_guards.add("Self")
                cur_drop_traits = set(mod_drop_traits[cur_mod])
                cur_mod_imp = base_mod_imp_of(cur_mod)
                if not re.search(r"\b(?:use|type|struct|enum|union|trait)\b", clean):
                    return cur_guards, cur_mod_imp, cur_drop_traits

                blk_s, blk_e = 0, len(clean)
                while True:
                    blk_text = clean[blk_s:blk_e]
                    hoisted_uses = []
                    hoisted_types = []
                    uncond_local_defs = set()
                    for item in direct_block_items(blk_text):
                        um = re.match(
                            r"^((?:#\[[^\]]*\]\s*)*)(?:pub(?:\([^)]*\))?\s+)?use\s+([^;]+);$",
                            item,
                            flags=re.S,
                        )
                        if um:
                            is_cfg = has_removing_cfg_attr(um[1])
                            for path_segs, orig, alias in parse_use_tree([], um[2]):
                                hoisted_uses.append((is_cfg, path_segs, orig, alias))
                            continue
                        tm = re.match(
                            r"^((?:#\[[^\]]*\]\s*)*)(?:pub(?:\([^)]*\))?\s+)?type\s+((?:r#)?[A-Za-z_]\w*)\s*(?:<[^>]*>)?\s*=\s*([^;]+);$",
                            item,
                            flags=re.S,
                        )
                        if tm:
                            hoisted_types.append(
                                (has_removing_cfg_attr(tm[1]), strip_raw(tm[2]), tm[3])
                            )
                            continue
                        dm = re.match(
                            r"^((?:#\[[^\]]*\]\s*)*)(?:pub(?:\([^)]*\))?\s+)?(?:unsafe\s+)?(?:struct|enum|union|trait)\s+((?:r#)?[A-Za-z_]\w*)\b",
                            item,
                            flags=re.S,
                        )
                        if dm and not has_removing_cfg_attr(dm[1]):
                            uncond_local_defs.add(strip_raw(dm[2]))

                    uncond_non_guard_defs = uncond_local_defs - {"VersionLockGuard"}
                    if hoisted_uses or hoisted_types or uncond_local_defs:
                        for d_name in uncond_non_guard_defs:
                            cur_guards.discard(d_name)
                        for d_name in uncond_local_defs:
                            cur_drop_traits.discard(d_name)
                        # Non-cfg `use` items that rebind `alias` from a different or qualified
                        # source shadow any outer `VersionLockGuard` or `Drop` alias before the
                        # fixed-point loop adds this block's own matches; pathless self-reimports
                        # (`use Guard;` / `use D;`) keep their resolved outer identity.
                        for is_cfg, path_segs, orig, alias in hoisted_uses:
                            orig_n = strip_raw(orig)
                            alias_n = strip_raw(alias)
                            if not is_cfg and orig_n != "*" and (path_segs or orig_n != alias_n):
                                if alias_n != "VersionLockGuard":
                                    cur_guards.discard(alias_n)
                                cur_drop_traits.discard(alias_n)
                        blk_mod_imp = {}
                        uncond_mod_aliases = set()

                        # Shadow outer non-VersionLockGuard guard aliases unconditionally redefined
                        # by non-guard `use`/`type` items in this block, then converge guard & Drop
                        # alias additions.
                        local_g_changed = True
                        while local_g_changed:
                            local_g_changed = False
                            for is_cfg, path_segs, orig, alias in hoisted_uses:
                                emi = merge_effective_mod_imp(
                                    cur_mod_imp, blk_mod_imp, uncond_mod_aliases
                                )
                                prog, matched_mod = apply_use_mod_entry(
                                    path_segs, orig, alias, cur_mod, blk_mod_imp, emi
                                )
                                if prog:
                                    local_g_changed = True
                                if matched_mod and not is_cfg and alias not in uncond_mod_aliases:
                                    uncond_mod_aliases.add(alias)
                                    local_g_changed = True
                                orig_n = strip_raw(orig)
                                alias_n = strip_raw(alias)
                                clean_segs = [strip_raw(s) for s in path_segs if s]
                                src_mods = resolve_mod_path(path_segs, cur_mod, emi)
                                if orig_n == "*":
                                    for sm in src_mods:
                                        for g in mod_guards[sm]:
                                            if g not in uncond_non_guard_defs and g not in cur_guards:
                                                cur_guards.add(g)
                                                local_g_changed = True
                                        for d in mod_drop_traits[sm]:
                                            if d not in uncond_local_defs and d not in cur_drop_traits:
                                                cur_drop_traits.add(d)
                                                local_g_changed = True
                                else:
                                    if path_segs:
                                        is_g = (
                                            any(orig_n in mod_guards[sm] for sm in src_mods)
                                            if src_mods
                                            else orig_n == "VersionLockGuard"
                                        )
                                    else:
                                        is_g = orig_n in cur_guards
                                    if is_g and alias_n not in kw_skip and alias_n not in cur_guards:
                                        cur_guards.add(alias_n)
                                        local_g_changed = True
                                    if clean_segs:
                                        is_drop = (
                                            any(orig_n in mod_drop_traits[sm] for sm in src_mods)
                                            if src_mods
                                            else orig_n == "Drop"
                                        )
                                    else:
                                        is_drop = orig_n in cur_drop_traits
                                    if (
                                        is_drop
                                        and alias_n not in kw_skip
                                        and alias_n not in cur_drop_traits
                                    ):
                                        cur_drop_traits.add(alias_n)
                                        local_g_changed = True
                            emi = merge_effective_mod_imp(
                                cur_mod_imp, blk_mod_imp, uncond_mod_aliases
                            )
                            for is_cfg, t_alias, t_rhs in hoisted_types:
                                if t_alias not in kw_skip and t_alias not in cur_guards:
                                    if text_names_guard_type(
                                        t_rhs,
                                        cur_mod,
                                        cur_guards,
                                        emi,
                                        in_self_guard_impl=in_self_guard_impl,
                                    ):
                                        cur_guards.add(t_alias)
                                        local_g_changed = True
                        cur_mod_imp = merge_effective_mod_imp(
                            cur_mod_imp, blk_mod_imp, uncond_mod_aliases
                        )
                        for is_cfg, t_alias, t_rhs in hoisted_types:
                            if (
                                not is_cfg
                                and t_alias != "VersionLockGuard"
                                and not text_names_guard_type(
                                    t_rhs,
                                    cur_mod,
                                    cur_guards,
                                    cur_mod_imp,
                                    in_self_guard_impl=in_self_guard_impl,
                                )
                            ):
                                cur_guards.discard(t_alias)

                    # Find the direct child `{ ... }` block enclosing `pos`, if any.
                    next_blk = None
                    bd = 0
                    child_open = None
                    for idx_c in range(blk_s, blk_e):
                        ch_c = clean[idx_c]
                        if ch_c == "{":
                            if bd == 0:
                                child_open = idx_c + 1
                            bd += 1
                        elif ch_c == "}":
                            if bd > 0:
                                bd -= 1
                                if bd == 0 and child_open is not None:
                                    if child_open <= pos <= idx_c:
                                        next_blk = (child_open, idx_c)
                                        break
                                    child_open = None
                    if next_blk is None:
                        break
                    blk_s, blk_e = next_blk
                return cur_guards, cur_mod_imp, cur_drop_traits

            def enclosing_fn_of(pos, im_mod):
                best = None
                for idx_f, (_, fn_mod, fn_body, _, _, _) in enumerate(fn_records):
                    fs, fe = fn_spans[idx_f]
                    if fn_mod == im_mod and fs <= pos <= fe:
                        span = fe - fs
                        if best is None or span > best[0]:
                            best = (span, fs, fn_body)
                return (best[1], best[2]) if best is not None else None

            # Record every `impl` item span (excluding argument/return-position `impl Trait`
            # types) together with whether its target is `VersionLockGuard` and whether it is
            # `impl Drop for VersionLockGuard` (using each `impl`'s own module/block scope) so
            # `in_guard_impl(pos)` inspects the innermost enclosing `impl` and resolves `Self`
            # accurately even with nested `impl`s.
            def is_impl_item_start(src, pos):
                j = pos
                for _ in range(2):
                    while j > 0 and src[j - 1].isspace():
                        j -= 1
                    m_kw = re.search(r"\b(?:unsafe|default)$", src[:j])
                    if not m_kw:
                        break
                    j = m_kw.start()
                while j > 0 and src[j - 1].isspace():
                    j -= 1
                return j == 0 or src[j - 1] in "{};]"

            def step_impl_delim_depth(src, j, base, angle_d, bracket_d, paren_d):
                ch = src[j]
                if ch == "[":
                    bracket_d += 1
                elif ch == "]" and bracket_d > 0:
                    bracket_d -= 1
                elif ch == "(":
                    paren_d += 1
                elif ch == ")" and paren_d > 0:
                    paren_d -= 1
                elif ch == "<":
                    angle_d += 1
                elif ch == ">" and not (j > base and src[j - 1] in "-=") and angle_d > 0:
                    angle_d -= 1
                return angle_d, bracket_d, paren_d

            def scan_impl_header(src, start):
                """Scan an `impl` header from right after `impl` to its body `{`,
                respecting `<>`, `[]`, `()`, and const-argument `{ ... }` blocks so
                array semicolons like `[u8; 4]` or comparisons like `{ 1 < 2 }` do not
                misbalance delimiter depth or prematurely terminate the header."""
                n = len(src)
                j = start
                angle_d = bracket_d = paren_d = 0
                while j < n:
                    if src[j] == "{" and (angle_d or bracket_d or paren_d):
                        # Skip a const-argument block such as `{ 1 < 2 }`.
                        j += len(block_body(src, j + 1)) + 2
                        continue
                    if angle_d == 0 and bracket_d == 0 and paren_d == 0:
                        if src[j] == "{":
                            return src[start:j], j + 1
                        if src[j] == ";":
                            return None, -1
                    angle_d, bracket_d, paren_d = step_impl_delim_depth(
                        src, j, start, angle_d, bracket_d, paren_d
                    )
                    j += 1
                return None, -1

            def strip_leading_generics(text):
                s = text.lstrip()
                if not s.startswith("<"):
                    return s
                d = 0
                j = 0
                n = len(s)
                while j < n:
                    ch = s[j]
                    if ch == "{" and d > 0:
                        # Skip a const-argument block such as `{ 1 < 2 }`.
                        j += len(block_body(s, j + 1)) + 2
                        continue
                    if ch == "<":
                        d += 1
                    elif ch == ">":
                        if j > 0 and s[j - 1] in "-=":
                            j += 1
                            continue
                        d -= 1
                        if d == 0:
                            return s[j + 1 :].lstrip()
                    j += 1
                return s

            def split_impl_header(hdr):
                """Return `(trait_part_or_none, target_part)` for an `impl` header,
                splitting only at a top-level trait `for` (never at higher-ranked `for<'a>`
                or inside generics/brackets/parens/const-arg blocks) and trimming any
                top-level `where` clause."""
                s = strip_leading_generics(hdr)
                n = len(s)
                angle_d = bracket_d = paren_d = 0
                for_pos = None
                where_pos = None
                j = 0
                while j < n:
                    if s[j] == "{" and (angle_d or bracket_d or paren_d):
                        # Skip a const-argument block such as `{ 1 < 2 }`.
                        j += len(block_body(s, j + 1)) + 2
                        continue
                    if angle_d == 0 and bracket_d == 0 and paren_d == 0:
                        if (
                            s.startswith("where", j)
                            and (j == 0 or not (s[j - 1].isalnum() or s[j - 1] == "_"))
                            and (j + 5 == n or not (s[j + 5].isalnum() or s[j + 5] == "_"))
                        ):
                            where_pos = j
                            break
                        if (
                            for_pos is None
                            and s.startswith("for", j)
                            and (j == 0 or not (s[j - 1].isalnum() or s[j - 1] == "_"))
                            and (j + 3 == n or not (s[j + 3].isalnum() or s[j + 3] == "_"))
                        ):
                            rest_after = s[j + 3 :].lstrip()
                            if not rest_after.startswith("<"):
                                for_pos = j
                                j += 3
                                continue
                    angle_d, bracket_d, paren_d = step_impl_delim_depth(
                        s, j, 0, angle_d, bracket_d, paren_d
                    )
                    j += 1
                head = s[:where_pos] if where_pos is not None else s
                if for_pos is not None:
                    return head[:for_pos].strip(), head[for_pos + 3 :].strip()
                return None, head.strip()

            def is_drop_trait_hdr(trait_hdr, im_mod, cur_drop_traits, cur_mod_imp):
                t = re.sub(r"^(?:const\s+|!\s*)", "", trait_hdr).strip()
                t = re.sub(r"\s*::\s*", "::", t).strip()
                tm_t = type_path_pat.match(t)
                if not tm_t or tm_t.end() != len(t):
                    return False
                t_segs = [strip_raw(s) for s in path_prefix_segs(tm_t[1]) if s]
                t_name = strip_raw(tm_t[2])
                if not t_segs:
                    return t_name in cur_drop_traits
                src_mods = resolve_mod_path(t_segs, im_mod, cur_mod_imp)
                if src_mods:
                    return any(t_name in mod_drop_traits[sm] for sm in src_mods)
                # Unresolved external module prefix (e.g. `core::ops::Drop`, `std::ops::Drop`,
                # or an aliased external module `use core::ops as guard_ops; impl guard_ops::Drop`):
                # conservatively treat qualified `...::Drop` on `VersionLockGuard` as the destructor.
                return t_name == "Drop"

            all_impl_spans = []
            for im in re.finditer(r"\bimpl\b", clean_src):
                if not is_impl_item_start(clean_src, im.start()):
                    continue
                hdr, body_open = scan_impl_header(clean_src, im.end())
                if hdr is None:
                    continue
                im_mod = mod_of(im.start())
                enc_fn = enclosing_fn_of(im.start(), im_mod)
                if enc_fn is not None:
                    im_guards, im_mod_imp, im_drop_traits = local_scope_at(
                        enc_fn[1], im_mod, im.start() - enc_fn[0]
                    )
                else:
                    im_guards, im_mod_imp, im_drop_traits = (
                        mod_guards[im_mod],
                        None,
                        mod_drop_traits[im_mod],
                    )
                trait_hdr, target_hdr = split_impl_header(hdr)
                target_norm = re.sub(r"\s*::\s*", "::", target_hdr).strip()
                tm_impl = type_path_pat.match(target_norm)
                is_guard_target = bool(
                    tm_impl
                    and is_guard_type_ref(
                        path_prefix_segs(tm_impl[1]),
                        strip_raw(tm_impl[2]),
                        im_mod,
                        im_guards,
                        im_mod_imp,
                    )
                )
                is_guard_drop_impl = bool(
                    is_guard_target
                    and trait_hdr is not None
                    and is_drop_trait_hdr(trait_hdr, im_mod, im_drop_traits, im_mod_imp)
                )
                ib = block_body(clean_src, body_open)
                all_impl_spans.append(
                    (body_open, body_open + len(ib), is_guard_target, is_guard_drop_impl)
                )

            def enclosing_impl_flags(pos):
                innermost = None
                for lo, hi, is_g, is_drop in all_impl_spans:
                    if lo <= pos <= hi:
                        span = hi - lo
                        if innermost is None or span < innermost[0]:
                            innermost = (span, is_g, is_drop)
                if innermost is None:
                    return (False, False)
                return (innermost[1], innermost[2])

            def in_guard_impl(pos):
                return enclosing_impl_flags(pos)[0]

            def in_guard_drop_impl(pos):
                return enclosing_impl_flags(pos)[1]

            all_fn_names = {fn_n for _, fn_n in fn_probers}
            all_known = set(all_fn_names)
            for vis_s in mod_probers.values():
                all_known.update(vis_s)
            errs = []
            for idx_f, (name, fn_mod, clean, fn_params, fn_start, fn_ret) in enumerate(fn_records):
                if in_version_lock_tests_mod(fn_mod):
                    continue
                fn_body_start = fn_spans[idx_f][0]
                fn_in_guard_impl = in_guard_impl(fn_start)
                is_guard_drop = name == "drop" and in_guard_drop_impl(fn_start)
                is_guard_ctor = name == "acquire" and fn_in_guard_impl
                scoped_guard_acqs = []
                has_bare_guard_acq = False
                if "acquire" in fn_tokens[idx_f]:
                    for m_acq in any_acq_call_pat.finditer(clean):
                        p_segs, t_name = split_acq_match(m_acq)
                        self_is_guard = in_guard_impl(fn_body_start + m_acq.start())
                        loc_g, loc_mi, _ = local_scope_at(
                            clean, fn_mod, m_acq.start(), in_self_guard_impl=self_is_guard
                        )
                        if is_guard_type_ref(
                            p_segs,
                            t_name,
                            fn_mod,
                            loc_g,
                            loc_mi,
                            in_self_guard_impl=self_is_guard,
                        ):
                            scoped_guard_acqs.append(m_acq)
                    if not is_guard_ctor:
                        for m_bare in any_acq_bare_pat.finditer(clean):
                            p_segs, t_name = split_acq_match(m_bare)
                            self_is_guard = in_guard_impl(fn_body_start + m_bare.start())
                            loc_g, loc_mi, _ = local_scope_at(
                                clean, fn_mod, m_bare.start(), in_self_guard_impl=self_is_guard
                            )
                            if is_guard_type_ref(
                                p_segs,
                                t_name,
                                fn_mod,
                                loc_g,
                                loc_mi,
                                in_self_guard_impl=self_is_guard,
                            ):
                                has_bare_guard_acq = True
                                break
                if not is_guard_ctor:
                    if re.search(r"\bnv_rs_version_lock\s*\(", clean):
                        errs.append(
                            f"{name} uses unsupported VersionLockGuard acquisition form (direct nv_rs_version_lock)"
                        )
                    if has_bare_guard_acq:
                        errs.append(
                            f"{name} uses unsupported VersionLockGuard acquisition form (non-call acquire reference)"
                        )
                    if fn_ret and text_names_guard_type(
                        fn_ret,
                        fn_mod,
                        mod_guards[fn_mod],
                        None,
                        in_self_guard_impl=fn_in_guard_impl,
                    ):
                        errs.append(
                            f"{name} uses unsupported VersionLockGuard acquisition form (returns guard wrapper)"
                        )
                if (
                    not is_guard_drop
                    and not scoped_guard_acqs
                    and not (fn_tokens[idx_f] & mod_guards[fn_mod])
                    and not (fn_in_guard_impl and "Self" in fn_tokens[idx_f])
                ):
                    continue
                if "nv_rs_firmware_installed" in clean and (
                    is_guard_drop
                    or scoped_guard_acqs
                    or text_names_guard_type(
                        clean,
                        fn_mod,
                        mod_guards[fn_mod],
                        None,
                        in_self_guard_impl=fn_in_guard_impl,
                    )
                ):
                    errs.append(f"{name} mixes VersionLockGuard and firmware probe")
                if (not is_guard_drop and not scoped_guard_acqs) or not (
                    fn_tokens[idx_f] & all_known
                ):
                    continue
                base_vis = mod_probers[fn_mod] - fn_params
                val_src = get_val_src(idx_f)
                reported_starts = set()
                for call_m in re.finditer(
                    r"\b([A-Za-z_]\w*)(?:\s*\[[^\]]*\]|\s*\))*\s*\(", val_src
                ):
                    callee = call_m[1]
                    if not is_guard_drop and not version_guard_may_cover(
                        clean, call_m, guard_acq_matches=scoped_guard_acqs
                    ):
                        continue
                    if is_prober_sym_at(
                        val_src, call_m.start(), callee, fn_mod, base_vis, clean, all_fn_names
                    ):
                        reported_starts.add(call_m.start())
                        errs.append(
                            f"{name} calls {callee} (reaches firmware probe) while holding VersionLockGuard"
                        )
                # Also reject direct value/fn-pointer references to any active prober (e.g.
                # `invoke(auto_default_version_for_abi, abi)` or `let f = prober;` under lock).
                for ref_m in re.finditer(r"\b([A-Za-z_]\w*)\b", val_src):
                    sym = ref_m[1]
                    if ref_m.start() in reported_starts or (
                        not is_guard_drop
                        and not version_guard_may_cover(
                            clean, ref_m, guard_acq_matches=scoped_guard_acqs
                        )
                    ):
                        continue
                    if is_prober_sym_at(
                        val_src, ref_m.start(), sym, fn_mod, base_vis, clean, all_fn_names
                    ):
                        errs.append(
                            f"{name} references {sym} (reaches firmware probe) while holding VersionLockGuard"
                        )
            return errs

        self.assertEqual(probe_under_lock_errors(rmapi), [])

        # Mutation 15: string literals mentioning lock/probe/store tokens (including comment-like
        # delimiters preserved by `without_comments`) must not falsely trip `setter_errors`,
        # `direct_store_errors`, or `publish_helper_errors`.
        lit_setter = (
            'let _m1 = "/*VersionLockGuard::acquire*/";\n'
            'let _m2 = "/*set_driver_version_override(x)*/";\n'
            + funcs["nv_rs_rmapi_set_driver_version"]
            + '\nlet _msg = "auto_default_version_for_abi(x)";'
        )
        self.assertEqual(
            setter_errors("nv_rs_rmapi_set_driver_version", lit_setter),
            [],
            "string literals must not trip setter_errors guard/probe/store checks",
        )
        lit_direct_src = without_comments(
            rmapi
            + '\nfn ok_literal_direct_store_control() {\n'
            + '    let _m = "/*set_driver_version_override(x)*/";\n'
            + '}\n'
        )
        self.assertEqual(
            direct_store_errors(lit_direct_src),
            [],
            "string literal containing store call must not trip direct_store_errors",
        )
        lit_pub_body = (
            pub_body
            + '\nlet _m = "/*VersionLockGuard::acquire nv_rs_firmware_installed set_auto_driver_version(x)*/";'
        )
        self.assertEqual(
            publish_helper_errors(fn_bodies, lit_pub_body),
            [],
            "string literal containing guard/probe/store tokens must not trip publish_helper_errors",
        )
        # Mutation 16: borrowing the VersionLockGuard before calling auto_default_version_for_abi
        # must still be rejected (borrowing does not release the mutex).
        borrowed_guard_src = (
            rmapi
            + "\nfn bad_borrowed_guard_probe() {\n"
            + "    let _guard = VersionLockGuard::acquire();\n"
            + "    let _borrow = &_guard;\n"
            + "    let _ = auto_default_version_for_abi(GspAbiVersion::R580);\n"
            + "}\n"
        )
        self.assertTrue(
            any("bad_borrowed_guard_probe" in e and "while holding VersionLockGuard" in e
                for e in probe_under_lock_errors(borrowed_guard_src)),
            "borrowed VersionLockGuard must still be treated as held across probe call",
        )
        # Mutation 17: guarded function calling an unguarded wrapper that transitively probes
        # (including via an earlier duplicate cfg body) must be rejected.
        transitive_probe_src = (
            rmapi
            + "\nfn unguarded_probe_wrapper() { let _ = auto_default_version_for_abi(GspAbiVersion::R580); }\n"
            + "fn unguarded_probe_wrapper() {}\n"
            + "fn bad_guarded_transitive_caller() {\n"
            + "    let _guard = VersionLockGuard::acquire();\n"
            + "    let _borrow = &_guard;\n"
            + "    unguarded_probe_wrapper();\n"
            + "}\n"
        )
        self.assertTrue(
            any("bad_guarded_transitive_caller" in e and "unguarded_probe_wrapper" in e
                for e in probe_under_lock_errors(transitive_probe_src)),
            "global probe-under-lock gate must reject guarded calls to transitive probe wrappers",
        )
        # Mutation 18a/18b: Rust raw string containing an embedded `"` (and embedded `}`)
        # must not truncate `block_body` or mask a following VersionLockGuard + probe call.
        for bad_fn_name, raw_lit in (
            ("bad_raw_string_guard_probe", 'r#"a " b"#'),
            ("bad_raw_string_brace_probe", 'r#"a " }"#'),
        ):
            raw_string_probe_src = (
                rmapi
                + f"\nfn {bad_fn_name}() {{\n"
                + f"    let _msg = {raw_lit};\n"
                + "    let _guard = VersionLockGuard::acquire();\n"
                + "    let _ = auto_default_version_for_abi(GspAbiVersion::R580);\n"
                + '    let _end = "done";\n'
                + "}\n"
            )
            self.assertTrue(
                any(bad_fn_name in e and "while holding VersionLockGuard" in e
                    for e in probe_under_lock_errors(raw_string_probe_src)),
                f"raw string literal {raw_lit} must not truncate block_body or mask locked probe call",
            )
        # Mutation 18c: direct guard binding immediately following a semicolon-less block
        # statement (`if condition { return; }`) must still be detected.
        after_block_probe_src = (
            rmapi
            + "\nfn bad_after_block_guard_probe(condition: bool, abi: GspAbiVersion) {\n"
            + "    if condition { return; }\n"
            + "    let _guard = VersionLockGuard::acquire();\n"
            + "    let _ = auto_default_version_for_abi(abi);\n"
            + "}\n"
        )
        self.assertTrue(
            any("bad_after_block_guard_probe" in e and "while holding VersionLockGuard" in e
                for e in probe_under_lock_errors(after_block_probe_src)),
            "direct VersionLockGuard binding after a block statement must still be detected",
        )
        # Mutation 18d: guard returned as tail value of a block containing a preceding inner
        # block statement (`let _guard = { if condition {} VersionLockGuard::acquire() };`)
        # must still bind `_guard` and reject a following probe.
        nested_tail_probe_src = (
            rmapi
            + "\nfn bad_nested_tail_guard_probe(condition: bool, abi: GspAbiVersion) {\n"
            + "    let _guard = {\n"
            + "        if condition {}\n"
            + "        VersionLockGuard::acquire()\n"
            + "    };\n"
            + "    let _ = auto_default_version_for_abi(abi);\n"
            + "}\n"
        )
        self.assertTrue(
            any("bad_nested_tail_guard_probe" in e and "while holding VersionLockGuard" in e
                for e in probe_under_lock_errors(nested_tail_probe_src)),
            "guard returned after inner block statement must still be tracked across probe",
        )
        # Mutation 18e: comment-like delimiters inside string literals (`"http://x"` and `"/*"`)
        # must not cause `without_comments` to strip a following VersionLockGuard and probe.
        for bad_fn_name, lit_code in (
            (
                "bad_line_comment_in_str_probe",
                'let _u = "http://x"; let _g = VersionLockGuard::acquire(); let _ = auto_default_version_for_abi(GspAbiVersion::R580);',
            ),
            (
                "bad_block_comment_in_str_probe",
                'let _u = "/*"; let _g = VersionLockGuard::acquire(); let _ = auto_default_version_for_abi(GspAbiVersion::R580); let _v = "*/";',
            ),
        ):
            lit_comment_src = without_comments(
                rmapi + f"\nfn {bad_fn_name}() {{\n    {lit_code}\n}}\n"
            )
            self.assertTrue(
                any(bad_fn_name in e and "while holding VersionLockGuard" in e
                    for e in probe_under_lock_errors(lit_comment_src)),
                f"comment delimiter inside literal must not hide locked probe in {bad_fn_name}",
            )
        # Mutation 19: optional guard binding (`if cond { Some(VersionLockGuard::acquire()) } else { None }`)
        # as used in production ioctl dispatch must still be tracked as held across a following probe.
        prod_opt_anchor = (
            "let _ver_guard = if is_build_version_escape(escape, top) {\n"
            "            Some(VersionLockGuard::acquire())\n"
            "        } else {\n"
            "            None\n"
            "        };"
        )
        self.assertIn(prod_opt_anchor, rmapi, "production optional VersionLockGuard anchor missing")
        prod_opt_mut = rmapi.replace(
            prod_opt_anchor,
            prod_opt_anchor + "\n        let _ = auto_default_version_for_abi(GspAbiVersion::R580);",
            1,
        )
        self.assertTrue(
            any("while holding VersionLockGuard" in e for e in probe_under_lock_errors(prod_opt_mut)),
            "production optional Some(VersionLockGuard::acquire()) binding must reject a following probe",
        )
        # Mutation 20a/20b: a closure capturing `drop(_guard)` does not execute before the probe
        # and must be rejected, while an executed standalone `drop(_guard);` statement must pass.
        closure_drop_src = (
            rmapi
            + "\nfn bad_closure_drop_probe() {\n"
            + "    let _guard = VersionLockGuard::acquire();\n"
            + "    let _release = || drop(_guard);\n"
            + "    let _ = auto_default_version_for_abi(GspAbiVersion::R580);\n"
            + "}\n"
        )
        self.assertTrue(
            any("bad_closure_drop_probe" in e and "while holding VersionLockGuard" in e
                for e in probe_under_lock_errors(closure_drop_src)),
            "uninvoked closure `|| drop(_guard)` must not count as releasing VersionLockGuard",
        )
        standalone_drop_src = (
            rmapi
            + "\nfn ok_standalone_drop_probe() {\n"
            + "    let _guard = VersionLockGuard::acquire();\n"
            + "    drop(_guard);\n"
            + "    let _ = auto_default_version_for_abi(GspAbiVersion::R580);\n"
            + "}\n"
        )
        self.assertEqual(
            probe_under_lock_errors(standalone_drop_src),
            [],
            "executed standalone `drop(_guard);` before probe must be accepted",
        )
        # Mutation 20c/20d/20e/20f/20g: dropping a shadowing binding (`let _guard = ...; drop(_guard);`)
        # — including after a semicolon-less `if` block, `if x == y {}`, `if let Some(v) = opt {}`,
        # or struct-pattern shadowing `let Holder { g: _guard } = h;` — leaves the original
        # VersionLockGuard live until scope exit and must be rejected.
        for bad_fn_name, shadow_stmt in (
            (
                "bad_shadowed_drop_probe",
                "let _guard = alloc::vec::Vec::<u8>::new();",
            ),
            (
                "bad_after_if_shadowed_drop_probe",
                "if condition {} let _guard = alloc::vec::Vec::<u8>::new();",
            ),
            (
                "bad_after_eq_if_shadowed_drop_probe",
                "if x == y {} let _guard = alloc::vec::Vec::<u8>::new();",
            ),
            (
                "bad_after_if_let_shadowed_drop_probe",
                "if let Some(v) = opt {} let _guard = alloc::vec::Vec::<u8>::new();",
            ),
            (
                "bad_struct_pat_shadowed_drop_probe",
                "let Holder { g: _guard } = Holder { g: 1 };",
            ),
            (
                "bad_attr_shadowed_drop_probe",
                "#[allow(unused_variables)]\n    let _guard = 1u32;",
            ),
            (
                "bad_attr_eq_struct_shadowed_drop_probe",
                '#[cfg(feature = "x")]\n    let Holder { g: _guard } = Holder { g: 1 };',
            ),
        ):
            shadowed_drop_src = (
                rmapi
                + f"\nfn {bad_fn_name}(condition: bool, x: u32, y: u32, opt: Option<u32>, abi: GspAbiVersion) {{\n"
                + "    let _guard = VersionLockGuard::acquire();\n"
                + f"    {shadow_stmt}\n"
                + "    drop(_guard);\n"
                + "    let _ = auto_default_version_for_abi(abi);\n"
                + "}\n"
            )
            self.assertTrue(
                any(bad_fn_name in e and "while holding VersionLockGuard" in e
                    for e in probe_under_lock_errors(shadowed_drop_src)),
                f"dropping a shadowing binding ({shadow_stmt}) must not release the original VersionLockGuard",
            )
        # Control 20h: a conditional-scope `if let Some(_guard) = opt {}` does NOT shadow
        # `_guard` in the enclosing scope, so a subsequent standalone `drop(_guard);` releases it.
        cond_if_let_drop_src = (
            rmapi
            + "\nfn ok_if_let_then_drop_probe(opt: Option<u32>, abi: GspAbiVersion) {\n"
            + "    let _guard = VersionLockGuard::acquire();\n"
            + "    if let Some(_guard) = opt {}\n"
            + "    drop(_guard);\n"
            + "    let _ = auto_default_version_for_abi(abi);\n"
            + "}\n"
        )
        self.assertEqual(
            probe_under_lock_errors(cond_if_let_drop_src),
            [],
            "conditional-scope `if let Some(_guard) = opt {}` must not mask subsequent `drop(_guard);`",
        )
        # Mutation 20i/20j/20k/20l: destructured `VersionLockGuard` bindings (tuple, `Some(...)`
        # let-else, struct pattern, and tuple with `drop(_x)` on a non-guard element) must stay
        # tracked fail-closed until scope exit without letting `drop(...)` release them.
        for bad_fn_name, body_lines in (
            (
                "bad_tuple_guard_probe",
                "    let (_g, _x) = (VersionLockGuard::acquire(), 1);\n"
                "    let _ = auto_default_version_for_abi(abi);\n",
            ),
            (
                "bad_tuple_drop_sibling_probe",
                "    let (_g, _x) = (VersionLockGuard::acquire(), 1);\n"
                "    drop(_x);\n"
                "    let _ = auto_default_version_for_abi(abi);\n",
            ),
            (
                "bad_let_else_guard_probe",
                "    let Some(_g) = Some(VersionLockGuard::acquire()) else { return; };\n"
                "    let _ = auto_default_version_for_abi(abi);\n",
            ),
            (
                "bad_struct_pat_guard_probe",
                "    let Holder { g: _g } = Holder { g: VersionLockGuard::acquire() };\n"
                "    let _ = auto_default_version_for_abi(abi);\n",
            ),
            (
                "bad_call_arg_guard_probe",
                "    helper(VersionLockGuard::acquire(), || auto_default_version_for_abi(abi));\n",
            ),
            (
                "bad_discard_let_call_arg_guard_probe",
                "    let _ = helper(VersionLockGuard::acquire(), || auto_default_version_for_abi(abi));\n",
            ),
            (
                "bad_callback_before_guard_named_let_probe",
                "    let _r = helper(|| auto_default_version_for_abi(abi), VersionLockGuard::acquire());\n",
            ),
            (
                "bad_callback_before_guard_expr_probe",
                "    helper(|| auto_default_version_for_abi(abi), VersionLockGuard::acquire());\n",
            ),
            (
                "bad_callback_before_guard_discard_let_probe",
                "    let _ = helper(move |_x: u32| { auto_default_version_for_abi(abi) }, VersionLockGuard::acquire());\n",
            ),
            (
                "bad_borrowed_callback_before_guard_probe",
                "    let _r = helper(&|| auto_default_version_for_abi(abi), VersionLockGuard::acquire());\n",
            ),
            (
                "bad_tuple_probe_after_guard_discard_let",
                "    let _ = (VersionLockGuard::acquire(), auto_default_version_for_abi(abi));\n",
            ),
            (
                "bad_borrowed_wildcard_guard_probe",
                "    let _ = &VersionLockGuard::acquire();\n"
                "    let _ = auto_default_version_for_abi(abi);\n",
            ),
            (
                "bad_borrowed_mut_wildcard_guard_probe",
                "    let _ = &mut VersionLockGuard::acquire();\n"
                "    let _ = auto_default_version_for_abi(abi);\n",
            ),
            (
                "bad_borrowed_wrapped_wildcard_guard_probe",
                "    let _ = Some(&VersionLockGuard::acquire());\n"
                "    let _ = auto_default_version_for_abi(abi);\n",
            ),
            (
                "bad_double_borrowed_wildcard_guard_probe",
                "    let _ = &&VersionLockGuard::acquire();\n"
                "    let _ = auto_default_version_for_abi(abi);\n",
            ),
            (
                "bad_mut_ref_borrowed_wildcard_guard_probe",
                "    let _ = &mut &VersionLockGuard::acquire();\n"
                "    let _ = auto_default_version_for_abi(abi);\n",
            ),
            (
                "bad_borrowed_if_else_wildcard_guard_probe",
                "    let _ = &if let Some(_) = &Some(abi) { VersionLockGuard::acquire() } else { VersionLockGuard::acquire() };\n"
                "    let _ = auto_default_version_for_abi(abi);\n",
            ),
            (
                "bad_match_scrutinee_block_guard_probe",
                "    match { VersionLockGuard::acquire() } {\n"
                "        _guard => { let _ = auto_default_version_for_abi(abi); }\n"
                "    }\n",
            ),
            (
                "bad_match_unsafe_scrutinee_block_guard_probe",
                "    match unsafe { VersionLockGuard::acquire() } {\n"
                "        _guard => { let _ = auto_default_version_for_abi(abi); }\n"
                "    }\n",
            ),
            (
                "bad_borrowed_after_block_stmt_wildcard_guard_probe",
                "    let _ = {\n"
                "        if true {}\n"
                "        &VersionLockGuard::acquire()\n"
                "    };\n"
                "    let _ = auto_default_version_for_abi(abi);\n",
            ),
            (
                "bad_double_borrowed_after_block_stmt_wildcard_guard_probe",
                "    let _ = {\n"
                "        if true { drop(1); }\n"
                "        &&VersionLockGuard::acquire()\n"
                "    };\n"
                "    let _ = auto_default_version_for_abi(abi);\n",
            ),
            (
                "bad_borrowed_after_nonempty_else_block_stmt_wildcard_guard_probe",
                "    let _ = { if true { g(); } else { h() } &VersionLockGuard::acquire() };\n"
                "    let _ = auto_default_version_for_abi(abi);\n",
            ),
            (
                "bad_borrowed_after_exclusive_range_for_loop_wildcard_guard_probe",
                "    let _ = { for _ in 0..1 {} &VersionLockGuard::acquire() };\n"
                "    let _ = auto_default_version_for_abi(abi);\n",
            ),
            (
                "bad_borrowed_after_inclusive_range_for_loop_wildcard_guard_probe",
                "    let _ = { for _ in 0..=0 {} &VersionLockGuard::acquire() };\n"
                "    let _ = auto_default_version_for_abi(abi);\n",
            ),
            (
                "bad_borrowed_after_labeled_block_wildcard_guard_probe",
                "    let _ = { 'label: {} &VersionLockGuard::acquire() };\n"
                "    let _ = auto_default_version_for_abi(abi);\n",
            ),
            (
                "bad_borrowed_after_bare_block_then_if_wildcard_guard_probe",
                "    let _ = { {} if true {} &VersionLockGuard::acquire() };\n"
                "    let _ = auto_default_version_for_abi(abi);\n",
            ),
            (
                "bad_local_use_alias_guard_probe",
                "    use crate::rmapi_node::auto_default_version_for_abi as probe;\n"
                "    let _g = VersionLockGuard::acquire();\n"
                "    let _ = probe(abi);\n",
            ),
            (
                "bad_fn_ptr_binding_guard_probe",
                "    let f: fn(GspAbiVersion) -> &'static [u8] = auto_default_version_for_abi;\n"
                "    let _g = VersionLockGuard::acquire();\n"
                "    let _ = f(abi);\n",
            ),
            (
                "bad_higher_order_fn_ptr_guard_probe",
                "    let _g = VersionLockGuard::acquire();\n"
                "    invoke(auto_default_version_for_abi, abi);\n",
            ),
            (
                "bad_closure_binding_guard_probe",
                "    let f = |a| auto_default_version_for_abi(a);\n"
                "    let _g = VersionLockGuard::acquire();\n"
                "    let _ = f(abi);\n",
            ),
            (
                "bad_if_let_scrutinee_block_guard_probe",
                "    if let Some(_guard) = { Some(VersionLockGuard::acquire()) } {\n"
                "        let _ = auto_default_version_for_abi(abi);\n"
                "    }\n",
            ),
        ):
            destr_src = (
                rmapi
                + f"\nfn {bad_fn_name}(abi: GspAbiVersion) {{\n"
                + body_lines
                + "}\n"
            )
            self.assertTrue(
                any(bad_fn_name in e and "while holding VersionLockGuard" in e
                    for e in probe_under_lock_errors(destr_src)),
                f"destructured/argument guard binding in {bad_fn_name} must remain tracked across probe",
            )
        # Mutation 20l2: an enclosing probing callee receiving VersionLockGuard::acquire() as an
        # argument executes AFTER acquiring the guard and must be rejected; likewise for module
        # `use ... as` aliases, `const` fn-ptr aliases, and wrapper functions using aliases or fn-ptrs.
        enclosing_callee_probe_src = (
            rmapi
            + "\nfn probe_taking_guard(_g: VersionLockGuard, abi: GspAbiVersion) {\n"
            + "    let _ = auto_default_version_for_abi(abi);\n"
            + "}\n"
            + "fn bad_enclosing_callee_guard_probe(abi: GspAbiVersion) {\n"
            + "    let _ = probe_taking_guard(VersionLockGuard::acquire(), abi);\n"
            + "}\n"
        )
        self.assertTrue(
            any("bad_enclosing_callee_guard_probe" in e and "probe_taking_guard" in e
                for e in probe_under_lock_errors(enclosing_callee_probe_src)),
            "enclosing probing callee receiving VersionLockGuard::acquire() must be rejected",
        )
        for bad_fn_name, extra_src in (
            (
                "bad_mod_use_alias_probe",
                "\nuse crate::rmapi_node::auto_default_version_for_abi as mod_probe;\n"
                "fn bad_mod_use_alias_probe(abi: GspAbiVersion) {\n"
                "    let _g = VersionLockGuard::acquire();\n"
                "    let _ = mod_probe(abi);\n"
                "}\n",
            ),
            (
                "bad_use_alias_wrapper_caller",
                "\nfn alias_probe_wrapper(abi: GspAbiVersion) {\n"
                "    use crate::rmapi_node::auto_default_version_for_abi as probe;\n"
                "    let _ = probe(abi);\n"
                "}\n"
                "fn bad_use_alias_wrapper_caller(abi: GspAbiVersion) {\n"
                "    let _g = VersionLockGuard::acquire();\n"
                "    alias_probe_wrapper(abi);\n"
                "}\n",
            ),
            (
                "bad_fn_ptr_wrapper_caller",
                "\nfn fn_ptr_probe_wrapper(abi: GspAbiVersion) {\n"
                "    let f: fn(GspAbiVersion) -> &'static [u8] = auto_default_version_for_abi;\n"
                "    let _ = f(abi);\n"
                "}\n"
                "fn bad_fn_ptr_wrapper_caller(abi: GspAbiVersion) {\n"
                "    let _g = VersionLockGuard::acquire();\n"
                "    fn_ptr_probe_wrapper(abi);\n"
                "}\n",
            ),
            (
                "bad_rebound_alias_to_real_prober",
                "\nuse crate::rmapi_node::auto_default_version_for_abi as probe;\n"
                "fn bad_rebound_alias_to_real_prober(abi: GspAbiVersion) {\n"
                "    let probe = auto_default_version_for_abi;\n"
                "    let _g = VersionLockGuard::acquire();\n"
                "    let _ = probe(abi);\n"
                "}\n",
            ),
            (
                "bad_inner_block_shadow_does_not_escape_alias",
                "\nuse crate::rmapi_node::auto_default_version_for_abi as probe;\n"
                "fn bad_inner_block_shadow_does_not_escape_alias(abi: GspAbiVersion) {\n"
                "    { let probe = |x: GspAbiVersion| x; let _ = probe(abi); }\n"
                "    let _g = VersionLockGuard::acquire();\n"
                "    let _ = probe(abi);\n"
                "}\n",
            ),
            (
                "bad_outer_var_assigned_in_inner_block_probe",
                "\nfn bad_outer_var_assigned_in_inner_block_probe(abi: GspAbiVersion) {\n"
                "    let mut f: fn(GspAbiVersion) -> &'static [u8] = |_| b\"\";\n"
                "    { f = auto_default_version_for_abi; }\n"
                "    let _g = VersionLockGuard::acquire();\n"
                "    let _ = f(abi);\n"
                "}\n",
            ),
            (
                "bad_hoisted_local_use_after_call_probe",
                "\nfn bad_hoisted_local_use_after_call_probe(abi: GspAbiVersion) {\n"
                "    let _g = VersionLockGuard::acquire();\n"
                "    let _ = probe(abi);\n"
                "    use crate::rmapi_node::auto_default_version_for_abi as probe;\n"
                "}\n",
            ),
            (
                "bad_child_imports_parent_alias_via_super",
                "\nmod parent_alias_mod {\n"
                "    use crate::rmapi_node::auto_default_version_for_abi as probe;\n"
                "    mod child_importer {\n"
                "        use super::probe;\n"
                "        fn bad_child_imports_parent_alias_via_super(abi: GspAbiVersion) {\n"
                "            let _g = VersionLockGuard::acquire();\n"
                "            let _ = probe(abi);\n"
                "        }\n"
                "    }\n"
                "}\n",
            ),
            (
                "bad_type_qualified_impl_method_probe",
                "\nstruct Foo;\n"
                "impl Foo {\n"
                "    fn helper(abi: GspAbiVersion) { let _ = auto_default_version_for_abi(abi); }\n"
                "}\n"
                "fn bad_type_qualified_impl_method_probe(abi: GspAbiVersion) {\n"
                "    let _g = VersionLockGuard::acquire();\n"
                "    Foo::helper(abi);\n"
                "}\n",
            ),
            (
                "bad_self_qualified_impl_method_probe",
                "\nstruct Bar;\n"
                "impl Bar {\n"
                "    fn helper(abi: GspAbiVersion) { let _ = auto_default_version_for_abi(abi); }\n"
                "    fn bad_self_qualified_impl_method_probe(abi: GspAbiVersion) {\n"
                "        let _g = VersionLockGuard::acquire();\n"
                "        Self::helper(abi);\n"
                "    }\n"
                "}\n",
            ),
            (
                "bad_cfg_alt_module_prober_not_hidden",
                "\n#[cfg(test)]\n"
                "mod cfg_b {\n"
                "    pub fn probe(abi: GspAbiVersion) { let _ = auto_default_version_for_abi(abi); }\n"
                "}\n"
                "#[cfg(not(test))]\n"
                "mod cfg_b {\n"
                "    pub fn probe(x: GspAbiVersion) -> GspAbiVersion { x }\n"
                "}\n"
                "fn bad_cfg_alt_module_prober_not_hidden(abi: GspAbiVersion) {\n"
                "    let _g = VersionLockGuard::acquire();\n"
                "    let _ = cfg_b::probe(abi);\n"
                "}\n",
            ),
            (
                "bad_mod_level_cfg_alt_imports_probe",
                "\nmod cfg_probe_a {\n"
                "    pub fn probe(abi: GspAbiVersion) { let _ = auto_default_version_for_abi(abi); }\n"
                "}\n"
                "mod cfg_safe_b {\n"
                "    pub fn probe(x: GspAbiVersion) -> GspAbiVersion { x }\n"
                "}\n"
                "#[cfg(test)]\n"
                "use crate::cfg_probe_a as selected;\n"
                "#[cfg(not(test))]\n"
                "use crate::cfg_safe_b as selected;\n"
                "fn bad_mod_level_cfg_alt_imports_probe(abi: GspAbiVersion) {\n"
                "    let _g = VersionLockGuard::acquire();\n"
                "    let _ = selected::probe(abi);\n"
                "}\n",
            ),
            (
                "bad_block_local_cfg_alt_mod_imports_probe",
                "\nmod cfg_probe_a {\n"
                "    pub fn probe(abi: GspAbiVersion) { let _ = auto_default_version_for_abi(abi); }\n"
                "}\n"
                "mod cfg_safe_b {\n"
                "    pub fn probe(x: GspAbiVersion) -> GspAbiVersion { x }\n"
                "}\n"
                "fn bad_block_local_cfg_alt_mod_imports_probe(abi: GspAbiVersion) {\n"
                "    #[cfg(test)]\n"
                "    use crate::cfg_probe_a as selected;\n"
                "    #[cfg(not(test))]\n"
                "    use crate::cfg_safe_b as selected;\n"
                "    let _g = VersionLockGuard::acquire();\n"
                "    let _ = selected::probe(abi);\n"
                "}\n",
            ),
            (
                "bad_block_local_cfg_alt_sym_imports_probe",
                "\nmod cfg_probe_a {\n"
                "    pub fn probe(abi: GspAbiVersion) { let _ = auto_default_version_for_abi(abi); }\n"
                "}\n"
                "mod cfg_safe_b {\n"
                "    pub fn probe(x: GspAbiVersion) -> GspAbiVersion { x }\n"
                "}\n"
                "fn bad_block_local_cfg_alt_sym_imports_probe(abi: GspAbiVersion) {\n"
                "    #[cfg(test)]\n"
                "    use crate::cfg_probe_a::probe as sel_probe;\n"
                "    #[cfg(not(test))]\n"
                "    use crate::cfg_safe_b::probe as sel_probe;\n"
                "    let _g = VersionLockGuard::acquire();\n"
                "    let _ = sel_probe(abi);\n"
                "}\n",
            ),
            (
                "bad_qualified_let_before_guard_probe",
                "\nmod probe_mod {\n"
                "    pub fn inner_wrapper(abi: GspAbiVersion) { let _ = auto_default_version_for_abi(abi); }\n"
                "}\n"
                "fn bad_qualified_let_before_guard_probe(abi: GspAbiVersion) {\n"
                "    let f = probe_mod::inner_wrapper;\n"
                "    let _g = VersionLockGuard::acquire();\n"
                "    f(abi);\n"
                "}\n",
            ),
            (
                "bad_qualified_assign_before_guard_probe",
                "\nmod probe_mod {\n"
                "    pub fn inner_wrapper(abi: GspAbiVersion) { let _ = auto_default_version_for_abi(abi); }\n"
                "}\n"
                "mod safe_mod {\n"
                "    pub fn inner_wrapper(_abi: GspAbiVersion) {}\n"
                "}\n"
                "fn bad_qualified_assign_before_guard_probe(abi: GspAbiVersion) {\n"
                "    let mut f: fn(GspAbiVersion) = safe_mod::inner_wrapper;\n"
                "    f = probe_mod::inner_wrapper;\n"
                "    let _g = VersionLockGuard::acquire();\n"
                "    f(abi);\n"
                "}\n",
            ),
            (
                "bad_qualified_local_const_before_guard_probe",
                "\nmod probe_mod {\n"
                "    pub fn inner_wrapper(abi: GspAbiVersion) { let _ = auto_default_version_for_abi(abi); }\n"
                "}\n"
                "fn bad_qualified_local_const_before_guard_probe(abi: GspAbiVersion) {\n"
                "    const F: fn(GspAbiVersion) = probe_mod::inner_wrapper;\n"
                "    let _g = VersionLockGuard::acquire();\n"
                "    F(abi);\n"
                "}\n",
            ),
            (
                "bad_qualified_mod_const_before_guard_probe",
                "\nmod probe_mod {\n"
                "    pub fn inner_wrapper(abi: GspAbiVersion) { let _ = auto_default_version_for_abi(abi); }\n"
                "}\n"
                "const MOD_F: fn(GspAbiVersion) = probe_mod::inner_wrapper;\n"
                "fn bad_qualified_mod_const_before_guard_probe(abi: GspAbiVersion) {\n"
                "    let _g = VersionLockGuard::acquire();\n"
                "    MOD_F(abi);\n"
                "}\n",
            ),
            (
                "bad_cfg_attr_nested_cfg_shadow_retains_prober",
                "\nuse crate::rmapi_node::auto_default_version_for_abi as probe;\n"
                "fn bad_cfg_attr_nested_cfg_shadow_retains_prober(abi: GspAbiVersion) {\n"
                "    #[cfg_attr(test, cfg(unix))]\n"
                "    let probe = |x: GspAbiVersion| x;\n"
                "    let _g = VersionLockGuard::acquire();\n"
                "    let _ = probe(abi);\n"
                "}\n",
            ),
            (
                "bad_cfg_attr_nested_raw_cfg_shadow_retains_prober",
                "\nuse crate::rmapi_node::auto_default_version_for_abi as probe;\n"
                "fn bad_cfg_attr_nested_raw_cfg_shadow_retains_prober(abi: GspAbiVersion) {\n"
                "    #[cfg_attr(all(), r#cfg(any()))]\n"
                "    let probe = |x: GspAbiVersion| x;\n"
                "    let _g = VersionLockGuard::acquire();\n"
                "    let _ = probe(abi);\n"
                "}\n",
            ),
            (
                "bad_direct_raw_cfg_shadow_retains_prober",
                "\nuse crate::rmapi_node::auto_default_version_for_abi as probe;\n"
                "fn bad_direct_raw_cfg_shadow_retains_prober(abi: GspAbiVersion) {\n"
                "    #[r#cfg(test)]\n"
                "    let probe = |x: GspAbiVersion| x;\n"
                "    let _g = VersionLockGuard::acquire();\n"
                "    let _ = probe(abi);\n"
                "}\n",
            ),
            (
                "bad_direct_raw_cfg_attr_shadow_retains_prober",
                "\nuse crate::rmapi_node::auto_default_version_for_abi as probe;\n"
                "fn bad_direct_raw_cfg_attr_shadow_retains_prober(abi: GspAbiVersion) {\n"
                "    #[r#cfg_attr(test, cfg(unix))]\n"
                "    let probe = |x: GspAbiVersion| x;\n"
                "    let _g = VersionLockGuard::acquire();\n"
                "    let _ = probe(abi);\n"
                "}\n",
            ),
            (
                "bad_method_receiver_probe",
                "\nstruct Resolver;\n"
                "impl Resolver {\n"
                "    fn default_for(&self, abi: GspAbiVersion) -> &'static [u8] {\n"
                "        auto_default_version_for_abi(abi)\n"
                "    }\n"
                "}\n"
                "fn bad_method_receiver_probe(r: &Resolver, abi: GspAbiVersion) {\n"
                "    let _g = VersionLockGuard::acquire();\n"
                "    let _ = r.default_for(abi);\n"
                "}\n",
            ),
            (
                "bad_closure_method_receiver_probe",
                "\nstruct Resolver;\n"
                "impl Resolver {\n"
                "    fn default_for(&self, abi: GspAbiVersion) -> &'static [u8] {\n"
                "        auto_default_version_for_abi(abi)\n"
                "    }\n"
                "}\n"
                "fn bad_closure_method_receiver_probe(r: &Resolver, abi: GspAbiVersion) {\n"
                "    let f = |a| r.default_for(a);\n"
                "    let _g = VersionLockGuard::acquire();\n"
                "    let _ = f(abi);\n"
                "}\n",
            ),
            (
                "bad_transitive_method_receiver_probe",
                "\nstruct Resolver;\n"
                "impl Resolver {\n"
                "    fn default_for(&self, abi: GspAbiVersion) -> &'static [u8] {\n"
                "        auto_default_version_for_abi(abi)\n"
                "    }\n"
                "}\n"
                "fn method_probe_wrapper(r: &Resolver, abi: GspAbiVersion) {\n"
                "    let _ = r.default_for(abi);\n"
                "}\n"
                "fn bad_transitive_method_receiver_probe(r: &Resolver, abi: GspAbiVersion) {\n"
                "    let _g = VersionLockGuard::acquire();\n"
                "    method_probe_wrapper(r, abi);\n"
                "}\n",
            ),
            (
                "bad_local_use_guard_alias_probe",
                "\nfn bad_local_use_guard_alias_probe(abi: GspAbiVersion) {\n"
                "    use crate::rmapi_node::VersionLockGuard as Guard;\n"
                "    let _g = Guard::acquire();\n"
                "    let _ = auto_default_version_for_abi(abi);\n"
                "}\n",
            ),
            (
                "bad_hoisted_local_use_guard_alias_probe",
                "\nfn bad_hoisted_local_use_guard_alias_probe(abi: GspAbiVersion) {\n"
                "    let _g = Guard::acquire();\n"
                "    let _ = auto_default_version_for_abi(abi);\n"
                "    use crate::rmapi_node::VersionLockGuard as Guard;\n"
                "}\n",
            ),
            (
                "bad_mod_use_guard_alias_probe",
                "\nuse crate::rmapi_node::VersionLockGuard as ModGuard;\n"
                "fn bad_mod_use_guard_alias_probe(abi: GspAbiVersion) {\n"
                "    let _g = ModGuard::acquire();\n"
                "    let _ = auto_default_version_for_abi(abi);\n"
                "}\n",
            ),
            (
                "bad_type_guard_alias_probe",
                "\ntype GuardTy = crate::rmapi_node::VersionLockGuard;\n"
                "fn bad_type_guard_alias_probe(abi: GspAbiVersion) {\n"
                "    let _g = GuardTy::acquire();\n"
                "    let _ = auto_default_version_for_abi(abi);\n"
                "}\n",
            ),
            (
                "bad_raw_type_guard_alias_probe",
                "\ntype r#GuardTy = crate::rmapi_node::VersionLockGuard;\n"
                "fn bad_raw_type_guard_alias_probe(abi: GspAbiVersion) {\n"
                "    let _g = r#GuardTy::acquire();\n"
                "    let _ = auto_default_version_for_abi(abi);\n"
                "}\n",
            ),
            (
                "bad_cfg_removed_local_struct_glob_guard_probe",
                "\nuse crate::rmapi_node::VersionLockGuard as CfgGlobGuard;\n"
                "mod cfg_glob_child {\n"
                "    use super::*;\n"
                "    #[cfg(any())]\n"
                "    struct CfgGlobGuard;\n"
                "    fn bad_cfg_removed_local_struct_glob_guard_probe(abi: GspAbiVersion) {\n"
                "        let _g = CfgGlobGuard::acquire();\n"
                "        let _ = auto_default_version_for_abi(abi);\n"
                "    }\n"
                "}\n",
            ),
            (
                "bad_angle_bracket_guard_probe",
                "\nfn bad_angle_bracket_guard_probe(abi: GspAbiVersion) {\n"
                "    let _g = <VersionLockGuard>::acquire();\n"
                "    let _ = auto_default_version_for_abi(abi);\n"
                "}\n",
            ),
            (
                "bad_qualified_sibling_guard_alias_probe",
                "\nmod guard_export_a {\n"
                "    pub use super::VersionLockGuard as Guard;\n"
                "}\n"
                "mod guard_caller_b {\n"
                "    fn bad_qualified_sibling_guard_alias_probe(abi: super::GspAbiVersion) {\n"
                "        let _g = <super::guard_export_a::Guard>::acquire();\n"
                "        let _ = super::auto_default_version_for_abi(abi);\n"
                "    }\n"
                "}\n",
            ),
            (
                "bad_nontest_version_lock_tests_mod_probe",
                "\nmod version_lock_tests {\n"
                "    fn bad_nontest_version_lock_tests_mod_probe(abi: super::GspAbiVersion) {\n"
                "        let _g = super::VersionLockGuard::acquire();\n"
                "        let _ = super::auto_default_version_for_abi(abi);\n"
                "    }\n"
                "}\n",
            ),
            (
                "bad_any_cfg_version_lock_tests_mod_probe",
                "\n#[cfg(any(test, feature = \"extra\"))]\n"
                "mod version_lock_tests {\n"
                "    fn bad_any_cfg_version_lock_tests_mod_probe(abi: super::GspAbiVersion) {\n"
                "        let _g = super::VersionLockGuard::acquire();\n"
                "        let _ = super::auto_default_version_for_abi(abi);\n"
                "    }\n"
                "}\n",
            ),
        ):
            self.assertTrue(
                any(bad_fn_name in e and "while holding VersionLockGuard" in e
                    for e in probe_under_lock_errors(rmapi + extra_src)),
                f"alias/fn-ptr mutation {bad_fn_name} must be rejected",
            )
        # Unsupported VersionLockGuard acquisition forms (fn-pointer aliasing of acquire,
        # wrapper functions returning a guard, or raw `nv_rs_version_lock()` outside
        # `VersionLockGuard::acquire`) must be rejected fail-closed.
        for bad_acq_name, extra_src in (
            (
                "bad_guard_acquire_fn_ptr_probe",
                "\nfn bad_guard_acquire_fn_ptr_probe(abi: GspAbiVersion) {\n"
                "    let acq = VersionLockGuard::acquire;\n"
                "    let _g = acq();\n"
                "    let _ = auto_default_version_for_abi(abi);\n"
                "}\n",
            ),
            (
                "bad_angle_bracket_guard_acquire_fn_ptr_probe",
                "\nfn bad_angle_bracket_guard_acquire_fn_ptr_probe(abi: GspAbiVersion) {\n"
                "    let acq = <VersionLockGuard>::acquire;\n"
                "    let _g = acq();\n"
                "    let _ = auto_default_version_for_abi(abi);\n"
                "}\n",
            ),
            (
                "bad_guard_wrapper_return_probe",
                "\nfn bad_guard_wrapper_return_probe() -> VersionLockGuard {\n"
                "    VersionLockGuard::acquire()\n"
                "}\n",
            ),
            (
                "bad_impl_guard_self_wrapper_probe",
                "\nimpl VersionLockGuard {\n"
                "    fn bad_impl_guard_self_wrapper_probe() -> Self {\n"
                "        Self::acquire()\n"
                "    }\n"
                "}\n",
            ),
            (
                "bad_raw_version_lock_probe",
                "\nfn bad_raw_version_lock_probe(abi: GspAbiVersion) {\n"
                "    unsafe { nv_rs_version_lock(); }\n"
                "    let _ = auto_default_version_for_abi(abi);\n"
                "    unsafe { nv_rs_version_unlock(); }\n"
                "}\n",
            ),
        ):
            self.assertTrue(
                any(bad_acq_name in e and "unsupported VersionLockGuard acquisition form" in e
                    for e in probe_under_lock_errors(rmapi + extra_src)),
                f"unsupported guard acquisition mutation {bad_acq_name} must be rejected",
            )
        # Controls for module-scoped aliases and local shadowing: a harmless local closure
        # shadowing a module-level probing alias, and a sibling module's unrelated callable
        # sharing an alias name imported in another module, must both be accepted.
        for ok_scope_name, extra_src in (
            (
                "ok_local_closure_shadows_mod_alias",
                "\nuse crate::rmapi_node::auto_default_version_for_abi as probe;\n"
                "fn ok_local_closure_shadows_mod_alias(abi: GspAbiVersion) {\n"
                "    let probe = |x: GspAbiVersion| x;\n"
                "    let _g = VersionLockGuard::acquire();\n"
                "    let _ = probe(abi);\n"
                "}\n",
            ),
            (
                "ok_sibling_module_alias_isolated",
                "\nmod alias_owner {\n"
                "    use crate::rmapi_node::auto_default_version_for_abi as probe;\n"
                "    fn _use_owner(abi: GspAbiVersion) { let _ = probe(abi); }\n"
                "}\n"
                "mod sibling_safe {\n"
                "    fn probe(x: GspAbiVersion) -> GspAbiVersion { x }\n"
                "    fn ok_sibling_module_alias_isolated(abi: GspAbiVersion) {\n"
                "        let _g = VersionLockGuard::acquire();\n"
                "        let _ = probe(abi);\n"
                "    }\n"
                "}\n",
            ),
            (
                "ok_same_named_submod_path_disambiguated",
                "\nmod mod_a {\n"
                "    pub mod b {\n"
                "        pub fn probe(abi: GspAbiVersion) { let _ = auto_default_version_for_abi(abi); }\n"
                "    }\n"
                "}\n"
                "mod mod_c {\n"
                "    pub mod b {\n"
                "        pub fn probe(x: GspAbiVersion) -> GspAbiVersion { x }\n"
                "    }\n"
                "    fn ok_same_named_submod_path_disambiguated(abi: GspAbiVersion) {\n"
                "        let _g = VersionLockGuard::acquire();\n"
                "        let _ = b::probe(abi);\n"
                "        let _ = crate::mod_c::b::probe(abi);\n"
                "    }\n"
                "}\n",
            ),
            (
                "ok_mod_level_cfg_alt_safe_imports_converge",
                "\nmod cfg_safe_a {\n"
                "    pub fn probe(x: GspAbiVersion) -> GspAbiVersion { x }\n"
                "}\n"
                "mod cfg_safe_b {\n"
                "    pub fn probe(x: GspAbiVersion) -> GspAbiVersion { x }\n"
                "}\n"
                "#[cfg(test)]\n"
                "use crate::cfg_safe_a as selected;\n"
                "#[cfg(not(test))]\n"
                "use crate::cfg_safe_b as selected;\n"
                "fn ok_mod_level_cfg_alt_safe_imports_converge(abi: GspAbiVersion) {\n"
                "    let _g = VersionLockGuard::acquire();\n"
                "    let _ = selected::probe(abi);\n"
                "}\n",
            ),
            (
                "ok_block_local_cfg_alt_safe_imports_converge",
                "\nmod cfg_safe_a {\n"
                "    pub fn probe(x: GspAbiVersion) -> GspAbiVersion { x }\n"
                "}\n"
                "mod cfg_safe_b {\n"
                "    pub fn probe(x: GspAbiVersion) -> GspAbiVersion { x }\n"
                "}\n"
                "fn ok_block_local_cfg_alt_safe_imports_converge(abi: GspAbiVersion) {\n"
                "    #[cfg(test)]\n"
                "    use crate::cfg_safe_a as selected;\n"
                "    #[cfg(not(test))]\n"
                "    use crate::cfg_safe_b as selected;\n"
                "    let _g = VersionLockGuard::acquire();\n"
                "    let _ = selected::probe(abi);\n"
                "}\n",
            ),
            (
                "ok_qualified_safe_callable_bindings_control",
                "\nmod probe_mod {\n"
                "    pub fn inner_wrapper(abi: GspAbiVersion) { let _ = auto_default_version_for_abi(abi); }\n"
                "}\n"
                "mod safe_mod {\n"
                "    pub fn inner_wrapper(_abi: GspAbiVersion) {}\n"
                "}\n"
                "const SAFE_MOD_F: fn(GspAbiVersion) = safe_mod::inner_wrapper;\n"
                "fn ok_qualified_safe_callable_bindings_control(abi: GspAbiVersion) {\n"
                "    let f = safe_mod::inner_wrapper;\n"
                "    let mut g: fn(GspAbiVersion) = safe_mod::inner_wrapper;\n"
                "    g = safe_mod::inner_wrapper;\n"
                "    const SAFE_LOCAL_F: fn(GspAbiVersion) = safe_mod::inner_wrapper;\n"
                "    let _g = VersionLockGuard::acquire();\n"
                "    f(abi);\n"
                "    g(abi);\n"
                "    SAFE_LOCAL_F(abi);\n"
                "    SAFE_MOD_F(abi);\n"
                "}\n",
            ),
            (
                "ok_cfg_attr_allow_shadows_mod_alias",
                "\nuse crate::rmapi_node::auto_default_version_for_abi as probe;\n"
                "mod probe_attr_mod {\n"
                "    pub fn run(abi: GspAbiVersion) { let _ = auto_default_version_for_abi(abi); }\n"
                "}\n"
                "mod safe_attr_mod {\n"
                "    pub fn probe(x: GspAbiVersion) -> GspAbiVersion { x }\n"
                "    pub fn run(_abi: GspAbiVersion) {}\n"
                "}\n"
                "fn ok_cfg_attr_allow_let_and_assign(abi: GspAbiVersion) {\n"
                "    #[cfg_attr(test, allow(unused_variables))]\n"
                "    let probe = |x: GspAbiVersion| x;\n"
                "    let mut f: fn(GspAbiVersion) -> GspAbiVersion = |x| x;\n"
                "    f = auto_default_version_for_abi;\n"
                "    #[cfg_attr(all(test, unix), allow(unused_assignments))]\n"
                "    f = safe_attr_mod::probe;\n"
                "    let _g = VersionLockGuard::acquire();\n"
                "    let _ = probe(abi);\n"
                "    let _ = f(abi);\n"
                "}\n"
                "fn ok_cfg_attr_allow_use(abi: GspAbiVersion) {\n"
                "    #[cfg_attr(test, allow(unused_imports))]\n"
                "    use crate::safe_attr_mod::probe;\n"
                "    let _g = VersionLockGuard::acquire();\n"
                "    let _ = probe(abi);\n"
                "}\n"
                "fn ok_cfg_attr_allow_mod_use(abi: GspAbiVersion) {\n"
                "    #[cfg_attr(test, allow(unused_imports))]\n"
                "    use crate::safe_attr_mod as probe_attr_mod;\n"
                "    let _g = VersionLockGuard::acquire();\n"
                "    probe_attr_mod::run(abi);\n"
                "}\n"
                "fn ok_cfg_attr_allow_const(abi: GspAbiVersion) {\n"
                "    #[cfg_attr(test, allow(dead_code))]\n"
                "    const probe: fn(GspAbiVersion) -> GspAbiVersion = safe_attr_mod::probe;\n"
                "    let _g = VersionLockGuard::acquire();\n"
                "    let _ = probe(abi);\n"
                "}\n",
            ),
            (
                "ok_harmless_method_receiver_control",
                "\nstruct Resolver;\n"
                "impl Resolver {\n"
                "    fn default_for(&self, abi: GspAbiVersion) -> &'static [u8] {\n"
                "        auto_default_version_for_abi(abi)\n"
                "    }\n"
                "    fn harmless_method(&self, abi: GspAbiVersion) -> GspAbiVersion {\n"
                "        abi\n"
                "    }\n"
                "}\n"
                "fn ok_harmless_method_receiver_control(r: &Resolver, abi: GspAbiVersion) {\n"
                "    let f = |a| r.harmless_method(a);\n"
                "    let _g = VersionLockGuard::acquire();\n"
                "    let _ = r.harmless_method(abi);\n"
                "    let _ = f(abi);\n"
                "}\n",
            ),
            (
                "ok_guard_alias_dropped_before_probe",
                "\nuse crate::rmapi_node::VersionLockGuard as Guard;\n"
                "fn ok_guard_alias_dropped_before_probe(abi: GspAbiVersion) {\n"
                "    let _g = Guard::acquire();\n"
                "    drop(_g);\n"
                "    let _ = auto_default_version_for_abi(abi);\n"
                "}\n",
            ),
            (
                "ok_sibling_module_unrelated_guard_control",
                "\nmod guard_alias_a {\n"
                "    use super::VersionLockGuard as Guard;\n"
                "    fn use_alias() { let _ = Guard::acquire(); }\n"
                "}\n"
                "mod unrelated_guard_b {\n"
                "    struct Guard;\n"
                "    impl Guard {\n"
                "        fn acquire() -> Self { Self }\n"
                "        fn helper() -> Self { Self::acquire() }\n"
                "    }\n"
                "    fn make_guard() -> Guard { Guard::acquire() }\n"
                "    fn ok_sibling_unrelated_guard_probe(abi: super::GspAbiVersion) {\n"
                "        let _g = Guard::acquire();\n"
                "        let _f = <Guard>::acquire;\n"
                "        let _ = super::auto_default_version_for_abi(abi);\n"
                "    }\n"
                "}\n",
            ),
            (
                "ok_sibling_block_guard_alias_control",
                "\nstruct LocalGuard;\n"
                "impl LocalGuard { fn acquire() -> Self { Self } }\n"
                "fn ok_sibling_block_guard_alias_control(abi: GspAbiVersion) {\n"
                "    { use crate::rmapi_node::VersionLockGuard as LocalGuard; let _ = LocalGuard::acquire(); }\n"
                "    let _g = LocalGuard::acquire();\n"
                "    let _ = auto_default_version_for_abi(abi);\n"
                "}\n",
            ),
            (
                "ok_unconditional_local_struct_shadows_glob_guard_control",
                "\nuse crate::rmapi_node::VersionLockGuard as ShadowedGlobGuard;\n"
                "mod shadowed_glob_child {\n"
                "    use super::*;\n"
                "    struct ShadowedGlobGuard;\n"
                "    impl ShadowedGlobGuard { fn acquire() -> Self { Self } }\n"
                "    fn ok_unconditional_local_struct_shadows_glob_guard_control(abi: GspAbiVersion) {\n"
                "        let _g = ShadowedGlobGuard::acquire();\n"
                "        let _ = auto_default_version_for_abi(abi);\n"
                "    }\n"
                "}\n",
            ),
        ):
            self.assertEqual(
                probe_under_lock_errors(rmapi + extra_src),
                [],
                f"module/shadowing control {ok_scope_name} must be accepted",
            )
        # Controls 20m/20n/20o/20p: temporaries that drop before the probe — bare `acquire();`,
        # `let _ = acquire();`, semicolon-less `if condition { drop(acquire()) }`, and earlier
        # directly-evaluated sibling expressions before `acquire()` in tuples/calls — must pass.
        for ok_fn_name, body_lines in (
            (
                "ok_bare_temp_guard_then_probe",
                "    VersionLockGuard::acquire();\n"
                "    let _ = auto_default_version_for_abi(abi);\n",
            ),
            (
                "ok_discard_let_guard_then_probe",
                "    let _ = VersionLockGuard::acquire();\n"
                "    let _ = auto_default_version_for_abi(abi);\n",
            ),
            (
                "ok_semicolonless_if_drop_temp_then_probe",
                "    if condition {\n"
                "        drop(VersionLockGuard::acquire())\n"
                "    }\n"
                "    let _ = auto_default_version_for_abi(abi);\n",
            ),
            (
                "ok_discard_let_tuple_probe_before_guard",
                "    let _ = (auto_default_version_for_abi(abi), VersionLockGuard::acquire());\n",
            ),
            (
                "ok_named_let_tuple_probe_before_guard",
                "    let _r = (auto_default_version_for_abi(abi), VersionLockGuard::acquire());\n",
            ),
            (
                "ok_expr_tuple_probe_before_guard",
                "    (auto_default_version_for_abi(abi), VersionLockGuard::acquire());\n",
            ),
            (
                "ok_sibling_borrow_does_not_extend_wildcard_guard",
                "    let _ = (&condition, VersionLockGuard::acquire());\n"
                "    let _ = auto_default_version_for_abi(abi);\n",
            ),
            (
                "ok_binary_and_in_if_does_not_extend_wildcard_guard",
                "    let _ = if condition && true { VersionLockGuard::acquire() } else { VersionLockGuard::acquire() };\n"
                "    let _ = auto_default_version_for_abi(abi);\n",
            ),
            (
                "ok_value_block_binary_and_does_not_extend_wildcard_guard",
                "    let _ = { condition } && is_valid(VersionLockGuard::acquire());\n"
                "    let _ = auto_default_version_for_abi(abi);\n",
            ),
            (
                "ok_loop_value_binary_and_does_not_extend_wildcard_guard",
                "    let _ = loop { break condition; } && is_valid(VersionLockGuard::acquire());\n"
                "    let _ = auto_default_version_for_abi(abi);\n",
            ),
            (
                "ok_match_value_binary_and_does_not_extend_wildcard_guard",
                "    let _ = match condition { true => {true}, false => {false} } && is_valid(VersionLockGuard::acquire());\n"
                "    let _ = auto_default_version_for_abi(abi);\n",
            ),
            (
                "ok_if_else_value_binary_and_does_not_extend_wildcard_guard",
                "    let _ = if condition { true } else { false } && is_valid(VersionLockGuard::acquire());\n"
                "    let _ = auto_default_version_for_abi(abi);\n",
            ),
            (
                "ok_nested_or_if_else_binary_and_does_not_extend_wildcard_guard",
                "    let _ = {\n"
                "        false || if true { true } else { false }\n"
                "            && is_valid(VersionLockGuard::acquire())\n"
                "    };\n"
                "    let _ = auto_default_version_for_abi(abi);\n",
            ),
            (
                "ok_unlocked_fn_ptr_after_drop",
                "    let _g = VersionLockGuard::acquire();\n"
                "    drop(_g);\n"
                "    let f: fn(GspAbiVersion) -> &'static [u8] = auto_default_version_for_abi;\n"
                "    let _ = f(abi);\n",
            ),
            (
                "ok_if_let_borrow_cond_does_not_extend_wildcard_guard",
                "    let _ = if let Some(_) = &Some(condition) { VersionLockGuard::acquire() } else { VersionLockGuard::acquire() };\n"
                "    let _ = auto_default_version_for_abi(abi);\n",
            ),
            (
                "ok_semicolonless_if_drop_followed_by_block_probe",
                "    if condition {\n"
                "        drop(VersionLockGuard::acquire())\n"
                "    }\n"
                "    { let _ = auto_default_version_for_abi(abi); }\n",
            ),
        ):
            ok_temp_src = (
                rmapi
                + f"\nfn {ok_fn_name}(condition: bool, abi: GspAbiVersion) {{\n"
                + body_lines
                + "}\n"
            )
            self.assertEqual(
                probe_under_lock_errors(ok_temp_src),
                [],
                f"control {ok_fn_name} must not be falsely rejected as holding VersionLockGuard",
            )
        # Mutation 21: nested Rust block comments (`/* outer /* inner */ " */`) must not
        # close at the inner `*/` and turn following executable code into a fake string literal;
        # C callers (`nested_block_comments=False`) retain non-nesting C block comments.
        nested_comment_probe_src = without_comments(
            rmapi
            + '\nfn bad_nested_comment_guard_probe(abi: GspAbiVersion) {\n'
            + '    /* outer /* inner */ " */\n'
            + '    let _rogue = VersionLockGuard::acquire();\n'
            + '    /* " */\n'
            + '    let _ = auto_default_version_for_abi(abi);\n'
            + '}\n'
        )
        self.assertTrue(
            any("bad_nested_comment_guard_probe" in e and "while holding VersionLockGuard" in e
                for e in probe_under_lock_errors(nested_comment_probe_src)),
            "nested Rust block comment must not mask a following VersionLockGuard acquisition",
        )
        nested_setter_body = without_comments(
            '/* outer /* inner */ " */\n'
            + 'let _rogue = VersionLockGuard::acquire();\n'
            + '/* " */\n'
            + funcs["nv_rs_rmapi_set_driver_version"]
        )
        self.assertTrue(
            setter_errors("nv_rs_rmapi_set_driver_version", nested_setter_body),
            "nested Rust block comment must not mask rogue guard in setter_errors",
        )
        nested_direct_src = without_comments(
            rmapi
            + '\nfn bad_nested_comment_direct_store() {\n'
            + '    /* outer /* inner */ " */\n'
            + '    set_driver_version_override(x);\n'
            + '    /* " */\n'
            + '}\n'
        )
        self.assertTrue(
            direct_store_errors(nested_direct_src),
            "nested Rust block comment must not mask direct store call in direct_store_errors",
        )
        nested_pub_body = without_comments(
            pub_body
            + '\n/* outer /* inner */ " */\n'
            + 'let _ = nv_rs_firmware_installed(0);\n'
            + '/* " */\n'
        )
        self.assertTrue(
            publish_helper_errors(fn_bodies, nested_pub_body),
            "nested Rust block comment must not mask firmware probe in publish_helper_errors",
        )
        c_non_nested = without_comments(
            "/* outer /* inner */ kept_c_call();", nested_block_comments=False
        )
        self.assertIn(
            "kept_c_call()",
            c_non_nested,
            "C without_comments(nested_block_comments=False) must close at first `*/`",
        )
        # Mutation 22: `Self::acquire()` (and `type Alias = Self;` / bare `Self::acquire`)
        # inside `impl VersionLockGuard` must resolve `Self` to the enclosing guard type,
        # while `Self::acquire()` inside an unrelated `impl OtherType` must not false-positive.
        self_acquire_probe_src = (
            rmapi
            + "\nimpl VersionLockGuard {\n"
            + "    fn bad_self_acquire_probe(abi: GspAbiVersion) {\n"
            + "        let _g = Self::acquire();\n"
            + "        let _ = auto_default_version_for_abi(abi);\n"
            + "    }\n"
            + "    fn bad_self_alias_acquire_probe(abi: GspAbiVersion) {\n"
            + "        type LocalSelf = Self;\n"
            + "        let _g = LocalSelf::acquire();\n"
            + "        let _ = auto_default_version_for_abi(abi);\n"
            + "    }\n"
            + "    fn bad_self_bare_acquire() {\n"
            + "        let _f = Self::acquire;\n"
            + "    }\n"
            + "    fn bad_arg_impl_trait_self_acquire(_arg: impl Sized, abi: GspAbiVersion) {\n"
            + "        let _g = Self::acquire();\n"
            + "        let _ = auto_default_version_for_abi(abi);\n"
            + "    }\n"
            + "    fn bad_ret_impl_trait_self_acquire(abi: GspAbiVersion) -> impl Sized {\n"
            + "        let _g = Self::acquire();\n"
            + "        let _ = auto_default_version_for_abi(abi);\n"
            + "    }\n"
            + "}\n"
        )
        self_errs = probe_under_lock_errors(self_acquire_probe_src)
        self.assertTrue(
            any("bad_self_acquire_probe" in e and "while holding VersionLockGuard" in e for e in self_errs),
            f"`Self::acquire()` inside `impl VersionLockGuard` must be caught: {self_errs}",
        )
        self.assertTrue(
            any("bad_self_alias_acquire_probe" in e and "while holding VersionLockGuard" in e for e in self_errs),
            f"`type LocalSelf = Self; LocalSelf::acquire()` inside `impl VersionLockGuard` must be caught: {self_errs}",
        )
        self.assertTrue(
            any("bad_self_bare_acquire" in e and "non-call acquire reference" in e for e in self_errs),
            f"bare `Self::acquire` inside `impl VersionLockGuard` must be caught: {self_errs}",
        )
        self.assertTrue(
            any("bad_arg_impl_trait_self_acquire" in e and "while holding VersionLockGuard" in e for e in self_errs),
            f"arg-position `impl Trait` must not hide `Self::acquire()` inside `impl VersionLockGuard`: {self_errs}",
        )
        self.assertTrue(
            any("bad_ret_impl_trait_self_acquire" in e and "while holding VersionLockGuard" in e for e in self_errs),
            f"return-position `impl Trait` must not hide `Self::acquire()` inside `impl VersionLockGuard`: {self_errs}",
        )
        unrelated_self_src = (
            rmapi
            + "\nstruct UnrelatedSelfGuard;\n"
            + "impl UnrelatedSelfGuard {\n"
            + "    fn acquire() -> Self { Self }\n"
            + "    fn ok_other_self_acquire_probe(abi: GspAbiVersion) {\n"
            + "        let _g = Self::acquire();\n"
            + "        let _ = auto_default_version_for_abi(abi);\n"
            + "    }\n"
            + "}\n"
            + "impl VersionLockGuard {\n"
            + "    fn ok_nested_unrelated_impl_control(abi: GspAbiVersion) {\n"
            + "        struct NestedOther;\n"
            + "        impl NestedOther {\n"
            + "            fn acquire() -> Self { Self }\n"
            + "            fn ok_inner_self_acquire(abi: GspAbiVersion) {\n"
            + "                let _g = Self::acquire();\n"
            + "                let _ = auto_default_version_for_abi(abi);\n"
            + "            }\n"
            + "        }\n"
            + "        NestedOther::ok_inner_self_acquire(abi);\n"
            + "    }\n"
            + "}\n"
        )
        self.assertEqual(
            probe_under_lock_errors(unrelated_self_src),
            [],
            "`Self::acquire()` inside an unrelated or nested unrelated `impl` must not false-positive",
        )
        # Mutation 23: `Drop for VersionLockGuard` executes while `nv_rs_version_lock_mtx` is still
        # held; both direct and transitive firmware probes inserted before `nv_rs_version_unlock()`
        # must be rejected.
        drop_unlock_stmt = "            nv_rs_version_unlock();"
        self.assertEqual(rmapi.count(drop_unlock_stmt), 1)
        drop_direct_probe_src = rmapi.replace(
            drop_unlock_stmt,
            "            let _ = auto_default_version_for_abi(GspAbiVersion::R580);\n"
            + drop_unlock_stmt,
            1,
        )
        drop_direct_errs = probe_under_lock_errors(drop_direct_probe_src)
        self.assertTrue(
            any("drop" in e and "auto_default_version_for_abi" in e for e in drop_direct_errs),
            f"direct firmware probe inside `Drop for VersionLockGuard` must be rejected: {drop_direct_errs}",
        )
        drop_transitive_probe_src = (
            rmapi.replace(
                drop_unlock_stmt,
                "            drop_probe_wrapper(GspAbiVersion::R580);\n"
                + drop_unlock_stmt,
                1,
            )
            + "\nfn drop_probe_wrapper(abi: GspAbiVersion) {\n"
            + "    let _ = auto_default_version_for_abi(abi);\n"
            + "}\n"
        )
        drop_trans_errs = probe_under_lock_errors(drop_transitive_probe_src)
        self.assertTrue(
            any("drop" in e and "drop_probe_wrapper" in e for e in drop_trans_errs),
            f"transitive firmware probe inside `Drop for VersionLockGuard` must be rejected: {drop_trans_errs}",
        )
        # Mutation 24: `impl` headers with array-type semicolons (`[u8; 4]`, `[[u8; 4]; 2]`),
        # higher-ranked trait bounds (`for<'a>`), whitespace-separated `core :: ops :: Drop`,
        # and imported `Drop` aliases (`use core::ops::Drop as GuardDrop;`) must all be resolved
        # accurately without breaking unrelated-implementation controls.
        complex_impl_src = (
            rmapi
            + "\ntrait Probe<T> {}\n"
            + "impl Probe<[u8; 4]> for VersionLockGuard {\n"
            + "    fn bad_array_impl_self_acquire(abi: GspAbiVersion) {\n"
            + "        let _g = Self::acquire();\n"
            + "        let _ = auto_default_version_for_abi(abi);\n"
            + "    }\n"
            + "}\n"
            + "impl Probe<[[u8; 4]; 2]> for VersionLockGuard {\n"
            + "    fn bad_nested_array_impl_self_acquire(abi: GspAbiVersion) {\n"
            + "        let _g = Self::acquire();\n"
            + "        let _ = auto_default_version_for_abi(abi);\n"
            + "    }\n"
            + "}\n"
            + "impl<F: for<'a> Fn(&'a u8)> Probe<F> for VersionLockGuard {\n"
            + "    fn bad_hrtb_generic_impl_self_acquire(abi: GspAbiVersion) {\n"
            + "        let _g = Self::acquire();\n"
            + "        let _ = auto_default_version_for_abi(abi);\n"
            + "    }\n"
            + "}\n"
            + "impl Probe<for<'a> fn(&'a u8)> for VersionLockGuard {\n"
            + "    fn bad_hrtb_trait_arg_impl_self_acquire(abi: GspAbiVersion) {\n"
            + "        let _g = Self::acquire();\n"
            + "        let _ = auto_default_version_for_abi(abi);\n"
            + "    }\n"
            + "}\n"
            + "impl Probe<{ 1 < 2 }> for VersionLockGuard {\n"
            + "    fn bad_const_arg_block_impl_self_acquire(abi: GspAbiVersion) {\n"
            + "        let _g = Self::acquire();\n"
            + "        let _ = auto_default_version_for_abi(abi);\n"
            + "    }\n"
            + "}\n"
            + "impl<T: Probe<{ 1 < 2 }>> Probe<[u8; { 1 < 2 }]> for VersionLockGuard {\n"
            + "    fn bad_const_generic_and_array_impl_self_acquire(abi: GspAbiVersion) {\n"
            + "        let _g = Self::acquire();\n"
            + "        let _ = auto_default_version_for_abi(abi);\n"
            + "    }\n"
            + "}\n"
        )
        complex_errs = probe_under_lock_errors(complex_impl_src)
        for bad_name in (
            "bad_array_impl_self_acquire",
            "bad_nested_array_impl_self_acquire",
            "bad_hrtb_generic_impl_self_acquire",
            "bad_hrtb_trait_arg_impl_self_acquire",
            "bad_const_arg_block_impl_self_acquire",
            "bad_const_generic_and_array_impl_self_acquire",
        ):
            self.assertTrue(
                any(bad_name in e and "while holding VersionLockGuard" in e for e in complex_errs),
                f"complex impl header mutation {bad_name} must be rejected: {complex_errs}",
            )
        spaced_drop_src = (
            rmapi
            + "\nimpl core :: ops :: Drop for VersionLockGuard {\n"
            + "    fn drop(&mut self) {\n"
            + "        let _ = auto_default_version_for_abi(GspAbiVersion::R580);\n"
            + "    }\n"
            + "}\n"
        )
        self.assertTrue(
            any("drop" in e and "auto_default_version_for_abi" in e for e in probe_under_lock_errors(spaced_drop_src)),
            "whitespace-separated `core :: ops :: Drop` destructor probe must be rejected",
        )
        aliased_drop_src = (
            rmapi
            + "\nuse core::ops::Drop as GuardDrop;\n"
            + "impl GuardDrop for VersionLockGuard {\n"
            + "    fn drop(&mut self) {\n"
            + "        let _ = auto_default_version_for_abi(GspAbiVersion::R580);\n"
            + "    }\n"
            + "}\n"
        )
        self.assertTrue(
            any("drop" in e and "auto_default_version_for_abi" in e for e in probe_under_lock_errors(aliased_drop_src)),
            "aliased `GuardDrop` destructor probe must be rejected",
        )
        # Rewriting the production destructor via an imported external module alias
        # (`use core::ops as guard_ops; impl guard_ops::Drop for VersionLockGuard`)
        # must still inspect `drop` when a probe is added before unlocking, and pass cleanly
        # without the probe.
        prod_drop_hdr = "impl Drop for VersionLockGuard {"
        self.assertEqual(rmapi.count(prod_drop_hdr), 1)
        mod_alias_drop_clean = rmapi.replace(
            prod_drop_hdr,
            "use core::ops as guard_ops;\nimpl guard_ops::Drop for VersionLockGuard {",
            1,
        )
        self.assertEqual(
            probe_under_lock_errors(mod_alias_drop_clean),
            [],
            "clean `guard_ops::Drop` destructor must pass without probes",
        )
        mod_alias_drop_probe = mod_alias_drop_clean.replace(
            drop_unlock_stmt,
            "            let _ = auto_default_version_for_abi(GspAbiVersion::R580);\n"
            + drop_unlock_stmt,
            1,
        )
        self.assertTrue(
            any("drop" in e and "auto_default_version_for_abi" in e for e in probe_under_lock_errors(mod_alias_drop_probe)),
            "aliased module `guard_ops::Drop` destructor probe before unlock must be rejected",
        )
        # Block-scoped `Drop` aliases inside enclosing function blocks (including nested blocks
        # and module-aliased `Drop` imports) must also be resolved.
        fn_block_drop_alias_src = (
            rmapi
            + "\nfn fn_scoped_drop_alias() {\n"
            + "    use core::ops::Drop as LocalDrop;\n"
            + "    {\n"
            + "        impl LocalDrop for VersionLockGuard {\n"
            + "            fn drop(&mut self) {\n"
            + "                let _ = auto_default_version_for_abi(GspAbiVersion::R580);\n"
            + "            }\n"
            + "        }\n"
            + "    }\n"
            + "}\n"
        )
        self.assertTrue(
            any("drop" in e and "auto_default_version_for_abi" in e for e in probe_under_lock_errors(fn_block_drop_alias_src)),
            "function-block-scoped `Drop` alias destructor probe must be rejected",
        )
        # An `impl` inside a nested function also inherits item-level `use` aliases from
        # enclosing outer functions in the same module.
        nested_fn_drop_alias_src = (
            rmapi
            + "\nfn outer_scoped_drop_alias() {\n"
            + "    use core::ops::Drop as OuterDrop;\n"
            + "    fn inner_scoped_drop_impl() {\n"
            + "        impl OuterDrop for VersionLockGuard {\n"
            + "            fn drop(&mut self) {\n"
            + "                let _ = auto_default_version_for_abi(GspAbiVersion::R580);\n"
            + "            }\n"
            + "        }\n"
            + "    }\n"
            + "}\n"
        )
        self.assertTrue(
            any("drop" in e and "auto_default_version_for_abi" in e for e in probe_under_lock_errors(nested_fn_drop_alias_src)),
            "outer-function `Drop` alias used in nested function destructor must be rejected",
        )
        # Pathless block-local re-imports (`use Guard;` / `use D;`) preserve the resolved outer
        # `VersionLockGuard` and `Drop` aliases instead of clearing them.
        pathless_reimport_guard_src = (
            rmapi
            + "\nuse VersionLockGuard as Guard;\n"
            + "fn bad_pathless_reimport_guard_probe(abi: GspAbiVersion) {\n"
            + "    use Guard;\n"
            + "    let _g = Guard::acquire();\n"
            + "    let _ = auto_default_version_for_abi(abi);\n"
            + "}\n"
        )
        self.assertTrue(
            any(
                "bad_pathless_reimport_guard_probe" in e and "while holding VersionLockGuard" in e
                for e in probe_under_lock_errors(pathless_reimport_guard_src)
            ),
            "pathless block-local `use Guard;` must preserve module-level guard alias",
        )
        pathless_reimport_drop_src = (
            rmapi
            + "\nuse core::ops::Drop as ReimportedDrop;\n"
            + "fn bad_pathless_reimport_drop_fn() {\n"
            + "    use ReimportedDrop;\n"
            + "    impl ReimportedDrop for VersionLockGuard {\n"
            + "        fn drop(&mut self) {\n"
            + "            let _ = auto_default_version_for_abi(GspAbiVersion::R580);\n"
            + "        }\n"
            + "    }\n"
            + "}\n"
        )
        self.assertTrue(
            any("drop" in e and "auto_default_version_for_abi" in e for e in probe_under_lock_errors(pathless_reimport_drop_src)),
            "pathless block-local `use ReimportedDrop;` must preserve module-level Drop alias",
        )
        unrelated_drop_alias_ctrl = (
            rmapi
            + "\nuse core::ops::Drop as GuardDrop;\n"
            + "struct OtherDrop;\n"
            + "impl GuardDrop for OtherDrop {\n"
            + "    fn drop(&mut self) {\n"
            + "        let _ = auto_default_version_for_abi(GspAbiVersion::R580);\n"
            + "    }\n"
            + "}\n"
            + "fn fn_scoped_unrelated_drop_ctrl() {\n"
            + "    use core::ops::Drop as LocalDrop;\n"
            + "    struct LocalOther;\n"
            + "    impl LocalDrop for LocalOther {\n"
            + "        fn drop(&mut self) {\n"
            + "            let _ = auto_default_version_for_abi(GspAbiVersion::R580);\n"
            + "        }\n"
            + "    }\n"
            + "}\n"
            + "mod local_fake_drop {\n"
            + "    pub trait Drop { fn drop(&mut self); }\n"
            + "    pub trait Unrelated { fn drop(&mut self); }\n"
            + "    pub struct OtherGuard;\n"
            + "    impl OtherGuard { pub fn acquire() -> Self { Self } }\n"
            + "}\n"
            + "impl local_fake_drop::Drop for VersionLockGuard {\n"
            + "    fn drop(&mut self) {\n"
            + "        let _ = auto_default_version_for_abi(GspAbiVersion::R580);\n"
            + "    }\n"
            + "}\n"
            + "fn braced_local_struct_shadows_outer_guard_alias_ctrl() {\n"
            + "    use crate::rmapi_node::VersionLockGuard as Guard;\n"
            + "    {\n"
            + "        struct Guard { x: u32 }\n"
            + "        impl Guard { fn acquire() -> Self { Self { x: 0 } } }\n"
            + "        let _g = Guard::acquire();\n"
            + "        let _ = auto_default_version_for_abi(GspAbiVersion::R580);\n"
            + "    }\n"
            + "}\n"
            + "fn nested_unrelated_use_shadows_outer_drop_and_guard_ctrl() {\n"
            + "    use core::ops::Drop as D;\n"
            + "    use crate::rmapi_node::VersionLockGuard as Guard;\n"
            + "    fn inner_rebinds_drop() {\n"
            + "        use local_fake_drop::Unrelated as D;\n"
            + "        impl D for VersionLockGuard {\n"
            + "            fn drop(&mut self) {\n"
            + "                let _ = auto_default_version_for_abi(GspAbiVersion::R580);\n"
            + "            }\n"
            + "        }\n"
            + "    }\n"
            + "    fn inner_rebinds_guard() {\n"
            + "        use local_fake_drop::OtherGuard as Guard;\n"
            + "        let _g = Guard::acquire();\n"
            + "        let _ = auto_default_version_for_abi(GspAbiVersion::R580);\n"
            + "    }\n"
            + "}\n"
        )
        self.assertEqual(
            probe_under_lock_errors(unrelated_drop_alias_ctrl),
            [],
            "aliased `GuardDrop` on unrelated types, braced local shadowing structs, or nested unrelated `use` rebinds must not false-positive",
        )


if __name__ == "__main__":
    unittest.main()
