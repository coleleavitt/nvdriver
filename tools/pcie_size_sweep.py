#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Capture verified transfer timings across sizes on one explicitly chosen CUDA GPU.

Run only on authorized test hardware. The existing perf_bench checks final
outputs of each phase; neither these timings nor fitted slopes are hardware
copy-engine timings. No link, clock, or driver settings are changed.
"""
import argparse
import ctypes
from contextlib import contextmanager
import fcntl
import hashlib
import stat
import uuid
import json
import math
import statistics
import os
import sys
from pathlib import Path


def validate_sizes(sizes, repeats):
    maximum = min(sys.maxsize, ctypes.c_size_t(-1).value)
    if (len(sizes) < 3 or any(type(n) is not int or not 0 < n <= maximum or n % 4 for n in sizes)
            or len(set(sizes)) != len(sizes)):
        raise ValueError("need at least three distinct positive representable word-aligned sizes")
    if type(repeats) is not int or repeats < 2 or repeats % 2:
        raise ValueError("need an even number of repeats >= 2")


def output_journal(path):
    if path.name.endswith(".partial.jsonl") or path.name.startswith((".pcie-summary-", ".pcie-reservation-")):
        raise ValueError("output name is reserved for internal evidence")
    journal = path.with_name(path.name + ".partial.jsonl")
    if os.path.lexists(path) or os.path.lexists(journal):
        raise FileExistsError("output or journal already exists")
    return journal


def same_inode(a, b):
    return (a.st_dev, a.st_ino) == (b.st_dev, b.st_ino)


class PublicationUncertain(RuntimeError):
    """A visible result exists but commit/rollback durability is not confirmed."""


def publish_at(dfd, name, result, verify=lambda: None):
    temp = '.pcie-summary-'+uuid.uuid4().hex
    fd = os.open(temp, os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW, 0o600, dir_fd=dfd)
    identity = os.fstat(fd)
    committed = False
    linked = False
    def owned(path):
        try:
            return same_inode(os.stat(path, dir_fd=dfd, follow_symlinks=False), identity)
        except FileNotFoundError:
            return False
    try:
        with os.fdopen(fd, 'w', closefd=False) as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        verify()
        if not owned(temp):
            raise RuntimeError('summary staging inode changed')
        # Linux linkat follows the open-file reference, not a mutable staging
        # name. Keep the descriptor open through publication and verification.
        os.link(f'/proc/self/fd/{fd}', name, dst_dir_fd=dfd, follow_symlinks=True)
        linked = True
        try:
            if not owned(name) or not owned(temp):
                raise RuntimeError('summary staging or final inode changed')
            verify()
        except BaseException:
            if not owned(name):
                raise PublicationUncertain('final result identity changed; inspect existing artifacts')
            try:
                os.unlink(name, dir_fd=dfd)
                linked = False
                os.fsync(dfd)
            except OSError as exc:
                raise PublicationUncertain('summary rollback durability uncertain; inspect existing artifacts') from exc
            raise
        try:
            os.fsync(dfd)
        except OSError as exc:
            raise PublicationUncertain('summary visible, directory durability uncertain; inspect existing artifacts') from exc
        committed = True
    finally:
        try:
            if owned(temp):
                os.unlink(temp, dir_fd=dfd)
            else:
                print('WARN: staging identity changed; foreign artifact retained', file=sys.stderr)
        except OSError as exc:
            outcome = 'published' if committed else 'visible, durability uncertain' if linked else 'not published'
            print(f"WARN: summary {outcome}; temporary cleanup failed: {exc}", file=sys.stderr)
        finally:
            os.close(fd)
    return committed


def publish_summary(path, result):
    # Low-level standalone publisher; live capture uses its bound reservation.
    dfd = os.open(path.parent, os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    try:
        return publish_at(dfd, path.name, result)
    finally:
        os.close(dfd)


class CaptureReservation:
    def __init__(self, path, dfd, lock_name, lockfd, journal_name, raw):
        self.path, self.dfd, self.lock_name, self.lockfd = path, dfd, lock_name, lockfd
        self.journal_name, self.raw = journal_name, raw

    def verify(self):
        try:
            current = os.stat(self.path.parent, follow_symlinks=False)
        except OSError as exc:
            raise RuntimeError('output directory rebound') from exc
        if not same_inode(current, os.fstat(self.dfd)) or not stat.S_ISDIR(current.st_mode):
            raise RuntimeError('output directory rebound')
        for name, fd in ((self.lock_name,self.lockfd),(self.journal_name,self.raw.fileno())):
            try:
                current = os.stat(name,dir_fd=self.dfd,follow_symlinks=False)
            except OSError as exc:
                raise RuntimeError('capture reservation disappeared') from exc
            if not same_inode(current,os.fstat(fd)) or not stat.S_ISREG(current.st_mode):
                raise RuntimeError('capture reservation rebound')

    def publish(self, result):
        self.verify()
        self.raw.flush()
        os.fsync(self.raw.fileno())
        return publish_at(self.dfd,self.path.name,result,self.verify)


@contextmanager
def capture_reservation(path):
    journal = output_journal(path)
    path = path.absolute()
    dfd = os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    lockfd = None
    try:
        # Persistent lock inode is never unlinked by this program. Cooperating
        # capture runs cannot reclaim a journal removed while its writer lives.
        lock_name = '.pcie-reservation-'+hashlib.sha256(os.fsencode(path.name)).hexdigest()
        lockfd = os.open(lock_name,os.O_RDWR|os.O_CREAT|os.O_NOFOLLOW,0o600,dir_fd=dfd)
        if not stat.S_ISREG(os.fstat(lockfd).st_mode):
            raise RuntimeError('invalid reservation lock')
        fcntl.flock(lockfd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            os.stat(path.name,dir_fd=dfd,follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            raise FileExistsError('final output already exists')
        fd=os.open(journal.name,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600,dir_fd=dfd)
        with os.fdopen(fd,'w') as raw:
            reservation=CaptureReservation(path,dfd,lock_name,lockfd,journal.name,raw)
            reservation.verify()
            yield reservation
    finally:
        if lockfd is not None:os.close(lockfd)
        os.close(dfd)


def sweep(sizes, repeats, capture, on_record=None):
    validate_sizes(sizes, repeats)
    sizes = sorted(sizes)
    results = []
    identity = None
    for run in range(repeats):
        for size in sizes if run % 2 == 0 else reversed(sizes):
            record = capture(size)
            e = record["transfer_evidence"]
            current = (e.get("pci_bdf"), e.get("boot_id_sha256"))
            if not all(isinstance(v, str) and v for v in current) or identity is not None and current != identity:
                raise ValueError("GPU or boot identity missing or changed")
            identity = current
            if e.get("round_trip_verified") is not True or e.get("d2d_verified") is not True:
                raise ValueError("transfer verification failed")
            phases = {p["name"]: p for p in e["phases"]}
            if set(phases) != {"h2d", "d2h", "d2d"} or len(e["phases"]) != 3:
                raise ValueError("invalid phases")
            for name, p in phases.items():
                if p["bytes_per_copy"] != size or not p["samples"]:
                    raise ValueError("invalid sample size")
                for sample in p["samples"]:
                    elapsed = sample["elapsed_s"]
                    if not math.isfinite(elapsed) or elapsed <= 0:
                        raise ValueError("invalid transfer interval")
            row = {"repeat": run, "size_bytes": size, "capture": record}
            results.append(row)
            if on_record is not None:
                on_record(row)
    summary = []
    for size in sizes:
        group = [r for r in results if r["size_bytes"] == size]
        for name in ("h2d", "d2h", "d2d"):
            vals = []
            for r in group:
                p = next(p for p in r["capture"]["transfer_evidence"]["phases"] if p["name"] == name)
                vals.append(statistics.median(x["elapsed_s"] for x in p["samples"]))
            median = statistics.median(vals)
            summary.append({"size_bytes": size, "direction": name, "median_wall_us": median*1e6,
                            "min_run_median_us": min(vals)*1e6, "max_run_median_us": max(vals)*1e6,
                            "payload_GBps": size/median/1e9})
    return {"schema": 1, "pci_bdf": identity[0], "boot_id_sha256": identity[1], "repeats": repeats,
            "summary": summary, "raw": results,
            "scope": "Per-copy synchronized host wall time; includes submission/sync. D2D reports payload bytes (not doubled traffic). Size scaling can suggest fixed overhead but cannot establish link or engine causation. Final phase outputs checked, not every intermediate copy."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--sizes", nargs="+", type=int, default=[4096, 65536, 1048576, 16777216, 268435456])
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        validate_sizes(args.sizes, args.repeats)
        output_journal(args.output)
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))
    from perf_bench import torch, bench_pcie_and_d2d
    if torch is None or not 0 <= args.device < torch.cuda.device_count():
        parser.error("explicit CUDA device unavailable")
    with capture_reservation(args.output) as reservation, torch.cuda.device(args.device):
        raw = reservation.raw
        init = torch.empty(1, device=f"cuda:{args.device}")
        torch.cuda.synchronize(args.device)
        del init
        def retain(row):
            raw.write(json.dumps(row, allow_nan=False) + "\n")
            raw.flush()
        result = sweep(args.sizes, args.repeats, lambda size: bench_pcie_and_d2d(
            d2d_bytes=size, pcie_bytes=size, include_evidence=True), retain)
        result["torch_version"] = str(torch.__version__)
        result["device_name"] = torch.cuda.get_device_name(args.device)
        reservation.publish(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
