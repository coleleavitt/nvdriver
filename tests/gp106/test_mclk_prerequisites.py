"""Prerequisite handling of the GP106 MCLK oracle (tools/gp106/mclk.py).

The oracle must report an unusable reference binary as a prerequisite gap
(SKIP, exit 2) and keep exit 1 for a real mismatch. These tests cover the
shared NV_RS_ORIGINAL / NV_RS_580_BINARY overrides, which the all-run gate
also uses for the 580.178.04 object, and a malformed reference ELF.
"""

import importlib.util
import io
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
ORACLE = ROOT / "tools/gp106/mclk.py"


def load_oracle():
    spec = importlib.util.spec_from_file_location("gp106_mclk_oracle", ORACLE)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def minimal_elf(*, symtab=b"\x00" * 24, strtab=b"\x00", rela_text=b"",
                data=b"\x00", rodata=b"\x00", bss_size=8):
    """Build a small relocatable ELF64 with the sections the oracle reads."""
    names = [b"", b".text", b".data", b".rodata", b".bss", b".symtab",
             b".strtab", b".rela.text", b".shstrtab"]
    shstrtab = b""
    offsets = {}
    for name in names[1:]:
        offsets[name] = len(shstrtab)
        shstrtab += name + b"\x00"
    contents = {
        b".text": b"\xc3",
        b".data": data,
        b".rodata": rodata,
        b".bss": b"",
        b".symtab": symtab,
        b".strtab": strtab,
        b".rela.text": rela_text,
        b".shstrtab": shstrtab,
    }
    types = {
        b".text": 1, b".data": 1, b".rodata": 1, b".bss": 8, b".symtab": 2,
        b".strtab": 3, b".rela.text": 4, b".shstrtab": 3,
    }
    body = b""
    header_size = 64
    placed = {}
    for name in names[1:]:
        if name == b".bss":
            placed[name] = (0, bss_size)
            continue
        placed[name] = (header_size + len(body), len(contents[name]))
        body += contents[name]
    section_count = len(names)
    section_header_offset = header_size + len(body)
    headers = struct.pack("<IIQQQQIIQQ", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    index = {name: number for number, name in enumerate(names)}
    for name in names[1:]:
        offset, size = placed[name]
        link = index[b".strtab"] if name == b".symtab" else 0
        if name == b".rela.text":
            link = index[b".symtab"]
        entsize = 24 if name in (b".symtab", b".rela.text") else 0
        headers += struct.pack(
            "<IIQQQQIIQQ", offsets[name], types[name], 0, 0, offset, size,
            link, 0, 8 if name == b".symtab" else 1, entsize)
    ident = b"\x7fELF\x02\x01\x01" + b"\x00" * 9
    header = ident + struct.pack(
        "<HHIQQQIHHHHHH", 1, 62, 1, 0, 0, section_header_offset, 0, 64, 0, 0,
        64, section_count, index[b".shstrtab"])
    return header + body + headers


class MclkPrerequisiteTests(unittest.TestCase):
    def test_dedicated_override_is_not_version_checked(self):
        oracle = load_oracle()
        with tempfile.TemporaryDirectory() as work:
            other = Path(work) / "nv-kernel.o_binary"
            other.write_bytes(b"580.178.04 object")
            with mock.patch.dict(os.environ, {"NV_RS_GP106_MCLK_BINARY": str(other)}, clear=True):
                path, shared = oracle.find_binary()
            self.assertEqual(path, other)
            self.assertFalse(shared)

    def test_shared_overrides_require_the_580_196_07_version(self):
        oracle = load_oracle()
        with tempfile.TemporaryDirectory() as work:
            other = Path(work) / "nv-kernel.o_binary"
            other.write_bytes(b"580.178.04 object")
            for variable in ("NV_RS_ORIGINAL", "NV_RS_580_BINARY"):
                with mock.patch.dict(os.environ, {variable: str(other)}, clear=True):
                    path, shared = oracle.find_binary()
                self.assertEqual(path, other)
                self.assertTrue(shared)
                self.assertFalse(oracle.has_version_string(path))

    def test_version_string_is_found_across_read_chunks(self):
        oracle = load_oracle()
        with tempfile.TemporaryDirectory() as work:
            reference = Path(work) / "reference.o"
            reference.write_bytes(b"\x00" * 10 + b"580.196.07" + b"\x00" * 10)
            self.assertTrue(oracle.has_version_string(reference, chunk=8))
            self.assertFalse(oracle.has_version_string(reference, chunk=8, version=b"580.196.08"))

    def test_shared_override_without_the_version_reports_skip(self):
        oracle = load_oracle()
        if oracle._MISSING_IMPORT:
            self.skipTest(f"reference imports unavailable: {oracle._MISSING_IMPORT}")
        with tempfile.TemporaryDirectory() as work:
            other = Path(work) / "nv-kernel.o_binary"
            other.write_bytes(b"580.178.04 object")
            with mock.patch.dict(os.environ, {"NV_RS_ORIGINAL": str(other)}, clear=True):
                with mock.patch("sys.stderr", new_callable=io.StringIO) as err:
                    self.assertEqual(oracle.main(), 2)
            self.assertIn("SKIP:", err.getvalue())
            self.assertIn("580.196.07", err.getvalue())

    def test_unreadable_shared_override_reports_skip(self):
        oracle = load_oracle()
        if oracle._MISSING_IMPORT:
            self.skipTest(f"reference imports unavailable: {oracle._MISSING_IMPORT}")
        if hasattr(os, "geteuid") and os.geteuid() == 0:
            self.skipTest("root can read a mode-000 file")
        with tempfile.TemporaryDirectory() as work:
            blocked = Path(work) / "unreadable.o"
            blocked.write_bytes(b"580.196.07")
            blocked.chmod(0)
            try:
                for variable in ("NV_RS_ORIGINAL", "NV_RS_580_BINARY"):
                    with mock.patch.dict(os.environ, {variable: str(blocked)}, clear=True):
                        with mock.patch("sys.stderr", new_callable=io.StringIO) as err:
                            self.assertEqual(oracle.main(), 2)
                    self.assertIn("SKIP:", err.getvalue())
            finally:
                blocked.chmod(0o600)

    def test_malformed_reference_is_a_prerequisite_gap(self):
        oracle = load_oracle()
        if oracle.ELFFile is None:
            self.skipTest("pyelftools not available")
        with tempfile.TemporaryDirectory() as work:
            # .symtab size is not a multiple of the 24-byte symbol entry.
            truncated = Path(work) / "truncated.o"
            truncated.write_bytes(minimal_elf(symtab=b"\x00" * 7))
            with self.assertRaises(oracle.MissingPrerequisite):
                oracle.load_elf(truncated)
            # The first symbol name runs past the end of .strtab.
            unterminated = Path(work) / "unterminated.o"
            unterminated.write_bytes(minimal_elf(symtab=b"\x00" * 24, strtab=b"abc"))
            with self.assertRaises(oracle.MissingPrerequisite):
                oracle.load_elf(unterminated)
            # A zero-size mapped section cannot be backed by UC memory.
            empty = Path(work) / "empty-data.o"
            empty.write_bytes(minimal_elf(data=b""))
            with self.assertRaises(oracle.MissingPrerequisite):
                oracle.load_elf(empty)
            # A .bss that cannot be mapped is refused before it is allocated.
            huge = Path(work) / "huge-bss.o"
            huge.write_bytes(minimal_elf(bss_size=(1 << 64) - 1))
            with self.assertRaises(oracle.MissingPrerequisite):
                oracle.load_elf(huge)
            # A well-formed reference parses.
            valid = Path(work) / "valid.o"
            valid.write_bytes(minimal_elf())
            oracle.load_elf(valid)

            # An unsupported relocation kind is an error even when its symbol is
            # undefined: validate the kind before skipping an unresolved target.
            symtab = b"\x00" * 24 + struct.pack("<IBBHQQ", 0, 0, 0, 0, 0, 0)
            unknown = Path(work) / "unknown-reloc.o"
            unknown.write_bytes(minimal_elf(
                symtab=symtab, rela_text=struct.pack("<QQq", 0, (1 << 32) | 999, 0)))
            with self.assertRaises(SystemExit):
                oracle.load_elf(unknown)
            # Kind zero stays a no-op even with an unresolved target.
            none = Path(work) / "none-reloc.o"
            none.write_bytes(minimal_elf(
                symtab=symtab, rela_text=struct.pack("<QQq", 0, (1 << 32) | 0, 0)))
            oracle.load_elf(none)

    def test_global_symbol_outside_mapped_sections_is_a_prerequisite_gap(self):
        oracle = load_oracle()
        if oracle.ELFFile is None or oracle.Uc is None:
            self.skipTest("pyelftools/unicorn not available")
        with tempfile.TemporaryDirectory() as work:
            # .data is 8 bytes but _nv029077rm has st_value 0x1000, so writing
            # the 8-byte global would target unmapped memory.
            symtab = b"\x00" * 24 + struct.pack("<IBBHQQ", 1, 0x10, 0, 2, 0x1000, 8)
            bad = Path(work) / "global-outside.o"
            bad.write_bytes(minimal_elf(data=b"\x00" * 8,
                                        strtab=b"\x00_nv029077rm\x00", symtab=symtab))
            with self.assertRaises(oracle.MissingPrerequisite):
                oracle.Oracle(bad)


    def test_case_entry_outside_text_is_a_prerequisite_gap(self):
        oracle = load_oracle()
        if oracle.ELFFile is None or oracle.Uc is None:
            self.skipTest("pyelftools/unicorn not available")
        names = ("_nv029077rm", *oracle.CASE_ENTRIES)
        strtab, symtab = b"\x00", b"\x00" * 24
        for name in names:
            section, value = (2, 0) if name == names[0] else (1, 0x1000)
            symtab += struct.pack("<IBBHQQ", len(strtab), 0x10, 0, section, value, 8)
            strtab += name.encode() + b"\x00"
        with tempfile.TemporaryDirectory() as work:
            bad = Path(work) / "entry-outside.o"
            bad.write_bytes(minimal_elf(data=b"\x00" * 8, strtab=strtab, symtab=symtab))
            with mock.patch.object(oracle.Oracle, "install_handlers"), \
                    mock.patch.dict(os.environ, {"NV_RS_GP106_MCLK_BINARY": str(bad)}, clear=True), \
                    mock.patch("sys.stderr", new_callable=io.StringIO) as err:
                self.assertEqual(oracle.main(), 2)
        self.assertIn("outside .text", err.getvalue())

    def test_witness_requires_the_closing_seq_trigger(self):
        oracle = load_oracle()
        base = 0x81000000
        head = [
            "MARK 4 1.0 workload start",
            "R 4 1.1 1 0x%x 0xe0000195" % (base + 0x88150),
            "W 4 1.2 1 0x%x 0xe0000195" % (base + 0x88150),
        ]
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "mmiotrace.txt"
            path.write_text("\n".join(head) + "\n")
            rows, complete, well_formed = oracle.witness_from_trace(path)
        self.assertEqual(
            rows, [["R", 0x88150, 0xE0000195], ["W", 0x88150, 0xE0000195]])
        self.assertFalse(complete)
        self.assertTrue(well_formed)

        # With the closing SEQ trigger the block is complete and later accesses
        # (after the trigger) are not part of the witness.
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "mmiotrace.txt"
            path.write_text("\n".join(head + [
                "W 4 1.3 1 0x%x 0x00000000" % (base + 0x137300),
                "W 4 1.4 1 0x%x 0x00000001" % (base + 0x88150),
            ]) + "\n")
            rows, complete, well_formed = oracle.witness_from_trace(path)
        self.assertTrue(complete)
        self.assertTrue(well_formed)
        self.assertEqual(
            rows, [["R", 0x88150, 0xE0000195], ["W", 0x88150, 0xE0000195]])

        # Uppercase hex is accepted; a genuinely unparseable in-window access line
        # marks the capture as malformed instead of being skipped. A trailing
        # garbage suffix is not a complete hex value token, and out-of-window
        # records with malformed values are excluded before that judgement.
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "mmiotrace.txt"
            path.write_text("\n".join(head + [
                "R 4 1.25 1 0x%X 0xE0000195" % (base + 0x88150),
                "R 4 1.3 1 0x%x 0xZZZZ" % (base + 0x88150),
                "W 4 1.4 1 0x%x 0x00000000" % (base + 0x137300),
            ]) + "\n")
            rows, complete, well_formed = oracle.witness_from_trace(path)
        self.assertTrue(complete)
        self.assertFalse(well_formed)
        self.assertEqual(len(rows), 3)

        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "mmiotrace.txt"
            path.write_text("\n".join([
                "MARK 4 1.0 workload start",
                "R 4 1.1 1 0x%x 0xe0000195ZZ" % (base + 0x88150),
                "W 4 1.2 1 0x83000000 0xnothex",
                "W 4 1.3 1 0x%x 0x00000000" % (base + 0x137300),
            ]) + "\n")
            rows, complete, well_formed = oracle.witness_from_trace(path)
        self.assertTrue(complete)
        self.assertFalse(well_formed)
        self.assertEqual(rows, [])

        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "mmiotrace.txt"
            path.write_text("\n".join(head + [
                "W 4 1.2 1 0x83000000 0xnothex",
                "W 4 1.3 1 0x%x 0x00000000" % (base + 0x137300),
            ]) + "\n")
            rows, complete, well_formed = oracle.witness_from_trace(path)
        self.assertTrue(complete)
        self.assertTrue(well_formed)
        self.assertEqual(rows, [["R", 0x88150, 0xE0000195],
                                ["W", 0x88150, 0xE0000195]])

        # A malformed map-ID token must not hide an in-window access from the
        # address-recovery check: the strict parser rejects the line, and the
        # loose address parse still marks the witness malformed.
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "mmiotrace.txt"
            path.write_text("\n".join(head + [
                "R 4 1.25 bad 0x%x 0xZZZZ" % (base + 0x88150),
                "W 4 1.3 1 0x%x 0x00000000" % (base + 0x137300),
            ]) + "\n")
            rows, complete, well_formed = oracle.witness_from_trace(path)
        self.assertTrue(complete)
        self.assertFalse(well_formed)
        self.assertEqual(rows, [["R", 0x88150, 0xE0000195],
                                ["W", 0x88150, 0xE0000195]])

        # Rows of a workload that ended before its trigger do not count for the next one.
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "mmiotrace.txt"
            path.write_text("\n".join(head + [
                "MARK 4 1.25 workload end",
                "MARK 4 1.26 workload start",
                "W 4 1.3 1 0x%x 0x00000000" % (base + 0x137300),
            ]) + "\n")
            rows, complete, well_formed = oracle.witness_from_trace(path)
        self.assertEqual((rows, complete, well_formed), ([], True, True))

        # An in-window access of another or malformed width, or with a malformed timestamp,
        # must also invalidate the witness.
        for width_line in ("R bad 1.25 1 0x%x 0x0" % (base + 0x88150),
                           "R 4 . 1 0x%x 0xe0000195" % (base + 0x88150),
                           "R 4 1..25 1 0x%x 0xe0000195" % (base + 0x88150),
                           "R 8 1.25 1 0x%x 0x0000000000000000" % (base + 0x88150),
                           "W 1 1.25 1 0x%x 0x00" % (base + 0x88150)):
            with tempfile.TemporaryDirectory() as work:
                path = Path(work) / "mmiotrace.txt"
                path.write_text("\n".join(head + [
                    width_line,
                    "W 4 1.3 1 0x%x 0x00000000" % (base + 0x137300),
                ]) + "\n")
                rows, complete, well_formed = oracle.witness_from_trace(path)
            self.assertTrue(complete)
            self.assertFalse(well_formed, width_line)
            self.assertEqual(rows, [["R", 0x88150, 0xE0000195],
                                    ["W", 0x88150, 0xE0000195]])

        # A UTF-8 decode error inside a value must not be dropped (which could
        # glue the bytes into a valid-looking value): "replace" keeps a marker
        # that the strict parser rejects and the in-window check flags.
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "mmiotrace.txt"
            with path.open("wb") as stream:
                stream.write(("\n".join(head) + "\n").encode())
                stream.write(("R 4 1.3 1 0x%x " % (base + 0x88150)).encode())
                stream.write(b"0xe0000\xff195\n")
                stream.write(("W 4 1.4 1 0x%x 0x00000000\n" % (base + 0x137300)).encode())
            rows, complete, well_formed = oracle.witness_from_trace(path)
        self.assertTrue(complete)
        self.assertFalse(well_formed)
        self.assertEqual(rows, [["R", 0x88150, 0xE0000195],
                                ["W", 0x88150, 0xE0000195]])

    def test_unreadable_witness_is_a_prerequisite_gap(self):
        oracle = load_oracle()
        if oracle._MISSING_IMPORT:
            self.skipTest(f"reference imports unavailable: {oracle._MISSING_IMPORT}")
        if hasattr(os, "geteuid") and os.geteuid() == 0:
            self.skipTest("root can read a mode-000 file")
        reference = Path("/home/user/p106_nvdriver/refs/nv-kernel-580.196.07.o_binary")
        if not reference.is_file():
            self.skipTest("staff 580.196.07 reference not present; witness SKIP test needs the oracle to run")
        with tempfile.TemporaryDirectory() as work:
            witness_dir = Path(work) / "repo" / "mmiotrace-p106-p0"
            witness_dir.mkdir(parents=True)
            trace = witness_dir / "mmiotrace.txt"
            trace.write_bytes(b"data")
            trace.chmod(0)
            try:
                with mock.patch.object(oracle, "ROOT", Path(work) / "repo" / "x"):
                    with mock.patch.dict(os.environ, {
                            "NV_RS_GP106_MCLK_BINARY": str(reference),
                            "NV_RS_GP106_MCLK_WITNESS": "1"}, clear=True):
                        with mock.patch("sys.stderr", new_callable=io.StringIO) as err:
                            self.assertEqual(oracle.main(), 2)
            finally:
                trace.chmod(0o600)
        self.assertIn("SKIP:", err.getvalue())

    def test_missing_witness_is_a_prerequisite_gap(self):
        oracle = load_oracle()
        if oracle._MISSING_IMPORT:
            self.skipTest(f"reference imports unavailable: {oracle._MISSING_IMPORT}")
        reference = Path("/home/user/p106_nvdriver/refs/nv-kernel-580.196.07.o_binary")
        if not reference.is_file():
            self.skipTest("stock 580.196.07 reference not present; witness SKIP test needs the oracle to run")
        with tempfile.TemporaryDirectory() as work:
            with mock.patch.object(oracle, "ROOT", Path(work) / "repo" / "x"):
                with mock.patch.dict(os.environ, {
                        "NV_RS_GP106_MCLK_BINARY": str(reference),
                        "NV_RS_GP106_MCLK_WITNESS": "1"}, clear=True):
                    with mock.patch("sys.stderr", new_callable=io.StringIO) as err:
                        self.assertEqual(oracle.main(), 2)
        self.assertIn("SKIP:", err.getvalue())
        self.assertIn("witness trace not found", err.getvalue())

    def test_unreadable_binary_path_reports_skip(self):
        oracle = load_oracle()
        if oracle._MISSING_IMPORT:
            self.skipTest(f"reference imports unavailable: {oracle._MISSING_IMPORT}")
        if hasattr(os, "geteuid") and os.geteuid() == 0:
            self.skipTest("root can stat a mode-000 directory")
        with tempfile.TemporaryDirectory() as work:
            locked = Path(work) / "locked"
            locked.mkdir()
            binary = locked / "nv-kernel.o_binary"
            binary.write_bytes(b"580.196.07")
            locked.chmod(0)
            try:
                with mock.patch.dict(
                        os.environ, {"NV_RS_GP106_MCLK_BINARY": str(binary)},
                        clear=True):
                    with mock.patch("sys.stderr", new_callable=io.StringIO) as err:
                        self.assertEqual(oracle.main(), 2)
            finally:
                locked.chmod(0o700)
        self.assertIn("SKIP:", err.getvalue())


if __name__ == "__main__":
    unittest.main()
