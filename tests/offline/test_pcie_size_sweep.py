import importlib.util
from pathlib import Path
import unittest
import tempfile
import json
from unittest.mock import patch
spec = importlib.util.spec_from_file_location('sweep', Path(__file__).resolve().parents[2] / 'tools/pcie_size_sweep.py')
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)


def capture(size):
    return {'transfer_evidence': {'pci_bdf': '0000:01:00.0', 'boot_id_sha256': 'a'*64,
        'round_trip_verified': True, 'd2d_verified': True,
        'phases': [{'name': n, 'bytes_per_copy': size, 'samples': [{'elapsed_s': 1e-6+size/1e9}]} for n in ('h2d','d2h','d2d')]}}


class SweepTests(unittest.TestCase):
    def test_balanced_order_and_units(self):
        sizes=[]
        def record(n):
            sizes.append(n)
            return capture(n)
        result=p.sweep([4,8,12],2,record)
        self.assertEqual(sizes,[4,8,12,12,8,4])
        self.assertEqual(len(result['raw']),6)
        self.assertAlmostEqual(result['summary'][0]['payload_GBps'],4/(1e-6+4e-9)/1e9)

    def test_partial_capture_retained(self):
        rows = []
        def fails(n):
            if n == 8: raise RuntimeError("copy failed")
            return capture(n)
        with self.assertRaises(RuntimeError):p.sweep([4,8,12],2,fails,rows.append)
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]['size_bytes'],4)

    def test_invalid_inputs(self):
        for sizes,repeats in [([4,8],2),([4,4,8],2),([3,8,12],2),([4,8,12],3)]:
            with self.assertRaises(ValueError):
                p.sweep(sizes,repeats,capture)

    def test_changed_device_or_failed_copy(self):
        for key,value in [('pci_bdf',None),('round_trip_verified',False),('d2d_verified',False)]:
            def bad(n):
                r=capture(n);r['transfer_evidence'][key]=value;return r
            with self.assertRaises(ValueError):p.sweep([4,8,12],2,bad)

    def test_publish_is_atomic_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/'result.json'
            with self.assertRaises(ValueError):p.publish_summary(path,{'bad':float('nan')})
            self.assertFalse(path.exists())
            self.assertEqual(list(Path(t).iterdir()),[])
            with patch.object(p.os,'link',side_effect=OSError('publish interrupted')):
                with self.assertRaises(OSError):p.publish_summary(path,{'ok':1})
            self.assertFalse(path.exists())
            p.publish_summary(path,{'ok':1})
            with self.assertRaises(FileExistsError):p.publish_summary(path,{'ok':2})
            self.assertEqual(json.loads(path.read_text()),{'ok':1})
            self.assertEqual(list(Path(t).iterdir()),[path])

    def test_oversized_sweep_rejected_before_capture(self):
        import sys
        with patch.object(p,'validate_sizes',wraps=p.validate_sizes) as checked:
            with self.assertRaises(ValueError):p.sweep([4,8,sys.maxsize+1],2,lambda _:self.fail('native capture'))
            checked.assert_called_once()

    def test_journal_namespace_cannot_be_final_output(self):
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/'result.json'
            journal=p.output_journal(path)
            self.assertEqual(journal.name,'result.json.partial.jsonl')
            with self.assertRaises(ValueError):p.output_journal(journal)
            with self.assertRaises(ValueError):p.output_journal(Path(t)/'.pcie-summary-test')
            with journal.open('x') as raw:
                raw.write('partial')
            with self.assertRaises(FileExistsError):p.output_journal(path)

    def test_successful_publication_survives_cleanup_failure(self):
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/'result.json'
            with patch.object(p.os,'unlink',side_effect=OSError('cleanup interrupted')):
                self.assertTrue(p.publish_summary(path,{'ok':1}))
            self.assertEqual(json.loads(path.read_text()),{'ok':1})
            self.assertEqual(len(list(Path(t).glob('.pcie-summary-*'))),1)

    def test_removed_journal_cannot_be_reclaimed_during_capture(self):
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/'result.json'
            with p.capture_reservation(path) as reservation:
                journal=path.with_name(path.name+'.partial.jsonl')
                journal.unlink()
                with self.assertRaises((BlockingIOError,RuntimeError)):
                    with p.capture_reservation(path):self.fail('second capture')
                with self.assertRaisesRegex(RuntimeError,'reservation'):
                    reservation.publish({'ok':1})
                self.assertFalse(path.exists())

    def test_rebound_directory_cannot_receive_foreign_summary(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)/'capture';root.mkdir();path=root/'result.json'
            with p.capture_reservation(path) as reservation:
                root.rename(Path(t)/'old');root.mkdir()
                with self.assertRaisesRegex(RuntimeError,'directory'):
                    reservation.publish({'ok':1})
                self.assertFalse(path.exists())

    def test_reservation_publishes_and_retains_journal(self):
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/'result.json'
            with p.capture_reservation(path) as reservation:
                reservation.raw.write('record\n');reservation.raw.flush()
                self.assertTrue(reservation.publish({'ok':1}))
            self.assertEqual(json.loads(path.read_text()),{'ok':1})
            self.assertEqual(path.with_name(path.name+'.partial.jsonl').read_text(),'record\n')

    def test_failed_postlink_verification_removes_owned_result(self):
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/'result.json'
            with p.capture_reservation(path) as reservation:
                real=reservation.verify
                def verify():
                    if path.exists():raise RuntimeError('reservation changed')
                    real()
                with patch.object(reservation,'verify',side_effect=verify):
                    with self.assertRaisesRegex(RuntimeError,'reservation changed'):
                        reservation.publish({'ok':1})
                self.assertFalse(path.exists())
                self.assertTrue(path.with_name(path.name+'.partial.jsonl').exists())

    def test_directory_sync_failure_is_uncertain_not_clean_abort(self):
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/'result.json';real=p.os.fsync
            def fail_dir(fd):
                if p.stat.S_ISDIR(p.os.fstat(fd).st_mode):raise OSError('directory sync failed')
                real(fd)
            with patch.object(p.os,'fsync',side_effect=fail_dir):
                with self.assertRaisesRegex(p.PublicationUncertain,'durability'):
                    p.publish_summary(path,{'ok':1})
            self.assertEqual(json.loads(path.read_text()),{'ok':1})

    def test_staging_name_replacement_never_publishes_foreign_inode(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);path=root/'result.json';real=p.os.link
            def replace_staging(src,dst,**kwargs):
                tmp=next(root.glob('.pcie-summary-*'));tmp.rename(root/'original-staging');tmp.write_text('foreign')
                return real(src,dst,**kwargs)
            with patch.object(p.os,'link',side_effect=replace_staging):
                with self.assertRaises(RuntimeError):p.publish_summary(path,{'ok':1})
            self.assertFalse(path.exists())
            self.assertEqual((root/'original-staging').read_text(),'{\n  "ok": 1\n}\n')
            self.assertEqual(next(root.glob('.pcie-summary-*')).read_text(),'foreign')
