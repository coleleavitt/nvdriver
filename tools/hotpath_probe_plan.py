#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Generate an offline, exact-module symbol plan and optional bpftrace program.

Does not attach probes, elevate privileges, or load modules. Requires a
separately authorized test environment for live tracing. Inclusive timings
include scheduling/waits and overlap; never sum them as total driver cost.
"""
import argparse
import ctypes
import errno
import uuid
import hashlib
import json
import os
import stat
from pathlib import Path
import re
import subprocess
import shutil
import tempfile

TARGETS = {
    'rmapi_ioctl': r'nv_rs_rmapi_ioctl',
    'rmapi_lock_wrapper': r'nv_rs_rmapi_node_lock',
    'gsp_rpc': r'_R[A-Za-z0-9_]*Ga10xGsp[0-9]+rpc',
    'gsp_rpc_staged': r'_R[A-Za-z0-9_]*Ga10xGsp[0-9]+rpc_inplace_staged',
    'uvm_dma_translate': r'nv_rs_uvm_cpu_to_dma',
    'uvm_dma_find': r'nv_rs_uvm_dma_find',
    'uvm_fault_service': r'nv_rs_uvm_service_replayable_faults',
}


# The node-lock wrappers of kernel-open/nvidia/rmapi_node.c, all of them.
LOCK_WRAPPERS = {
    'lock': 'nv_rs_rmapi_node_lock',
    'lock_interruptible': 'nv_rs_rmapi_node_lock_interruptible',
    'trylock': 'nv_rs_rmapi_node_trylock',
    'unlock': 'nv_rs_rmapi_node_unlock',
}


def resolve(nm_output):
    symbols = []
    for line in nm_output.splitlines():
        fields = line.split()
        if len(fields) == 3 and fields[1] in ('t', 'T') and re.fullmatch(r'[A-Za-z0-9_]+', fields[2]):
            symbols.append(fields[2])
    targets, missing, ambiguous = {}, [], {}
    for name, pattern in TARGETS.items():
        matches = [s for s in symbols if re.fullmatch(pattern, s)]
        if len(matches) == 1:
            targets[name] = matches[0]
        elif not matches:
            missing.append(name)
        else:
            ambiguous[name] = matches
    # Keep hold pairing separate from inclusive function durations. All four
    # wrappers must be resolved uniquely; direct mutex callers are invisible.
    lock_group = {key: symbol for key, symbol in LOCK_WRAPPERS.items()
                  if symbols.count(symbol) == 1}
    return {'targets': targets, 'missing': missing, 'ambiguous': ambiguous,
            'lock_hold_available': len(lock_group) == len(LOCK_WRAPPERS),
            'lock_hold_targets': lock_group}


def lock_hold_program(plan):
    group = plan.get('lock_hold_targets', {})
    if not plan.get('lock_hold_available', False):
        return []
    if group != LOCK_WRAPPERS or plan['targets'].get('rmapi_lock_wrapper') != LOCK_WRAPPERS['lock']:
        raise ValueError('unexpected lock-hold probe target')
    # Start at a successful return, stop before unlock. Never interpret a
    # failed trylock or an interrupted wait as ownership. Unexpected acquisition or release counts
    # invalidate complete pairing; no cross-thread or nested inference.
    acquire = """@wrapper_acquired = count();
    if (@wrapper_held_since[tid(init)] != 0) {
        @wrapper_duplicate_acquire = count();
    } else {
        @wrapper_held_since[tid(init)] = nsecs;
    }"""
    return [f"""kretprobe:nvidia_rs:{group['lock']}
{{
    {acquire}
}}
kretprobe:nvidia_rs:{group['lock_interruptible']}
{{
    if (retval == 0) {{
        {acquire}
    }} else {{ @wrapper_interrupted = count(); }}
}}
kretprobe:nvidia_rs:{group['trylock']}
{{
    @wrapper_try_returned = count();
    if (retval != 0) {{
        {acquire}
    }} else {{ @wrapper_try_failed = count(); }}
}}
kprobe:nvidia_rs:{group['unlock']}
{{
    @wrapper_released = count();
    if (@wrapper_held_since[tid(init)] != 0) {{
        $held = nsecs - @wrapper_held_since[tid(init)];
        @wrapper_hold_ns = hist($held);
        @wrapper_hold_total_ns = sum($held);
        @wrapper_hold_completed = count();
        delete(@wrapper_held_since, tid(init));
    }} else {{ @wrapper_unmatched_unlock = count(); }}
}}"""]


def program(plan, seconds):
    if type(seconds) is not int or not 1 <= seconds <= 120:
        raise ValueError('duration must be 1..120 seconds')
    if not plan['targets']:
        raise ValueError('no exact targets')
    blocks = ['// bpftrace 0.24 syntax; run only on a dedicated authorized test GPU.\n// Inclusive wall time; nested calls counted separately, not double timed.']
    for label, symbol in plan['targets'].items():
        if label not in TARGETS or not re.fullmatch(TARGETS[label], symbol):
            raise ValueError('unexpected probe target')
        blocks.append(f'''kprobe:nvidia_rs:{symbol}
{{
    @entered["{label}"] = count();
    if (@depth_{label}[tid(init)] == 0) {{ @start_{label}[tid(init)] = nsecs; }}
    else {{ @nested["{label}"] = count(); }}
    @depth_{label}[tid(init)] = @depth_{label}[tid(init)] + 1;
}}
kretprobe:nvidia_rs:{symbol}
{{
    @returned["{label}"] = count();
    if (@depth_{label}[tid(init)] == 0) {{ @unmatched["{label}"] = count(); }}
    else {{
        @depth_{label}[tid(init)] = @depth_{label}[tid(init)] - 1;
        if (@depth_{label}[tid(init)] == 0) {{
            $delta = nsecs - @start_{label}[tid(init)];
            @wall_ns["{label}"] = hist($delta);
            @total_wall_ns["{label}"] = sum($delta);
            @completed_outer["{label}"] = count();
            delete(@start_{label}, tid(init));
            delete(@depth_{label}, tid(init));
        }}
    }}
}}''')
    blocks.extend(lock_hold_program(plan))
    blocks.append(f'interval:s:{seconds} {{ exit(); }}')
    # Do not print thread identifiers or in-progress timestamps.
    cleanup = [f'    clear(@start_{label}); clear(@depth_{label});' for label in plan['targets']]
    if plan.get('lock_hold_available'):
        cleanup.append('    clear(@wrapper_held_since);')
    blocks.append('END {\n' + '\n'.join(cleanup) + '\n}')
    return '\n\n'.join(blocks) + '\n'


def module_snapshot(module):
    # Bind symbol extraction to the exact same private bytes as the digest.
    # A replacement of the original path cannot change either observation.
    with tempfile.TemporaryDirectory(prefix='nvdriver-probe-plan-') as tmp:
        snapshot = Path(tmp) / 'nvidia_rs.ko'
        shutil.copyfile(module, snapshot)
        digest = hashlib.sha256(snapshot.read_bytes()).hexdigest()
        raw = subprocess.check_output(['nm', '--defined-only', str(snapshot)], text=True)
        return raw, digest


class PublicationUncertain(RuntimeError):
    """The visible final pair exists but publication durability is unconfirmed."""


def rename_noreplace(parent_fd, source, destination):
    # Linux renameat2 with RENAME_NOREPLACE is atomic even when a competing
    # invocation has reserved an empty destination directory. Never fall
    # back to a check-then-rename sequence that could overwrite it.
    libc = ctypes.CDLL(None, use_errno=True)
    rename = getattr(libc, 'renameat2', None)
    if rename is None:
        raise OSError(errno.ENOSYS, 'atomic no-replace directory rename unavailable')
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(parent_fd, os.fsencode(source), parent_fd, os.fsencode(destination), 1):
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), destination)


def publish_plan(out, plan, script):
    if plan['script_sha256'] != hashlib.sha256(script.encode()).hexdigest():
        raise ValueError('script digest mismatch')
    out = out.absolute()
    out.parent.mkdir(parents=True, exist_ok=True)
    pfd = os.open(out.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    staged = '.nvdriver-probe-'+uuid.uuid4().hex
    dfd = None
    published = False
    try:
        try:
            os.stat(out.name, dir_fd=pfd, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            raise FileExistsError(out)
        # Reserve a random, private staging sibling rather than opening a
        # predictable final pathname after mkdir. Caller owns the parent;
        # same-privilege malicious mutation is outside this contract.
        os.mkdir(staged, 0o700, dir_fd=pfd)
        dfd = os.open(staged, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=pfd)
        identity = os.fstat(dfd)
        parent = os.fstat(pfd)
        def check_destination(name):
            current = os.stat(name, dir_fd=pfd, follow_symlinks=False)
            current_parent = os.stat(out.parent, follow_symlinks=False)
            if ((current.st_dev, current.st_ino) != (identity.st_dev, identity.st_ino)
                    or (current_parent.st_dev, current_parent.st_ino) != (parent.st_dev, parent.st_ino)):
                raise RuntimeError('output directory rebound during publication')
        def write_owned(name, data):
            fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=dfd)
            with os.fdopen(fd, 'w') as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
        if identity.st_uid != os.geteuid() or stat.S_IMODE(identity.st_mode) != 0o700:
            raise RuntimeError('staging directory is not private')
        write_owned('INCOMPLETE', 'Incomplete; do not run any probe from this directory.\n')
        os.fsync(dfd)
        write_owned('plan.json', json.dumps(plan, indent=2)+'\n')
        write_owned('hotpaths.bt', script)
        os.fsync(dfd)
        check_destination(staged)
        os.unlink('INCOMPLETE', dir_fd=dfd)
        os.fsync(dfd)
        rename_noreplace(pfd, staged, out.name)
        published = True
        try:
            check_destination(out.name)
            os.fsync(pfd)
        except (OSError, RuntimeError) as exc:
            raise PublicationUncertain('final plan may be visible; identity or directory durability uncertain; preserve it and generate a fresh plan at a new destination') from exc
    except BaseException:
        # Do not recursively remove a failed or possibly rebound staging
        # directory. Its private name is never a valid final output.
        if not published and dfd is not None:
            import sys
            print(f'Unpublished staging evidence retained at {out.parent/staged}', file=sys.stderr)
        raise
    finally:
        if dfd is not None:
            os.close(dfd)
        os.close(pfd)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('module', type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--seconds', type=int, default=30)
    a = p.parse_args()
    if a.module.name != 'nvidia_rs.ko':
        p.error('expected an uncompressed nvidia_rs.ko')
    raw, digest = module_snapshot(a.module)
    plan = resolve(raw)
    script = program(plan, a.seconds)
    plan.update(schema=1, module_sha256=digest,
                script_sha256=hashlib.sha256(script.encode()).hexdigest(), duration_s=a.seconds,
                scope='Offline symbol plan only; check exact loaded module identity, probe availability and losses on a dedicated test host. Wrapper lock wait and optional successful-acquisition-to-unlock timing exclude direct mutex callers. UVM lookup is not DMA engine time. RPC latency includes firmware waits; overlapping inclusive spans cannot be summed.')
    publish_plan(a.out, plan, script)
    print(json.dumps(plan, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
