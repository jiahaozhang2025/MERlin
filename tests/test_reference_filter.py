"""A reference filter selects physical Decode rows, even with repeated IDs."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from merlin.analysis import filterbarcodes as fb
from merlin.util import barcodedb

if __package__:
    from .test_barcode_batched import _plane
else:
    from test_barcode_batched import _plane


class _DataSet:
    def __init__(self, folder):
        self.root = Path(folder)
        self.tasks = {}

    def get_fovs(self):
        return [5, 6]

    def load_analysis_task(self, name):
        return self.tasks[name]

    def _analysis_result_save_path(self, name, task, fov, subdir, suffix):
        folder = self.root / task.analysisName / subdir
        folder.mkdir(exist_ok=True, parents=True)
        return str(folder / f'{name}_{fov}{suffix}')

    def open_pandas_hdfstore(self, mode, *args, **options):
        return pd.HDFStore(self._analysis_result_save_path(*args, '.h5'), mode, **options)


class ReferenceTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.ds = _DataSet(tmp.name)
        decode = SimpleNamespace(parameters={}, analysisName='Decode',
                                 get_codebook=lambda: SimpleNamespace(get_bit_count=lambda: 22))
        self.ds.tasks['Decode'] = decode
        decode.get_barcode_database = lambda: barcodedb.PyTablesBarcodeDB(self.ds, decode)
        self.source = decode.get_barcode_database()
        self.threshold = t = object.__new__(fb.GenerateAdaptiveThreshold)
        t.parameters = dict(decode_task='Decode', intensity_transform='linear')
        t.get_blank_fraction_histogram = lambda: np.array([[[0.5, 0.1]]])
        t.get_intensity_bins = t.get_distance_bins = lambda: np.array([0., 1.])
        t.get_area_bins = lambda: np.array([1, 3, 100])
        t.calculate_threshold_for_misidentification_rate = lambda rate: .5
        self.ds.tasks['Threshold'] = t
        self.params = dict(adaptive_task='Threshold', decode_task='Decode',
                           write_filtered_fovs=[5], write_filtered_z=[0],
                           barcode_write_backend='reference')
        self.task = fb.AdaptiveFilterBarcodes(self.ds, self.params, 'Ref')
        self.task._write_filtered_images = Mock()
        self.db = self.task.get_barcode_database()

    def populate(self, fov=5, size=11, backend='batched', cache=False):
        self.ds.tasks['Decode'].parameters.update(
            barcode_write_backend=backend, write_threshold_cache=cache)
        for z in (0, 1):
            frame = _plane(z, traces=True, size=size)
            frame['unique_id'] %= size
            frame['fov'] = fov
            self.source.write_barcodes(frame, fov)
        raw = self.source.get_barcodes(fov)
        return raw[raw.area >= 3]

    def test_order_and_projected_reads(self):
        for mode in ('batched', 'compact', 'packed'):
            with self.subTest(mode=mode):
                self.ds.tasks['Decode'].analysisName = mode
                expected = self.populate(size=8211, backend=mode, cache=True)
                self.task._run_analysis(5)
                db = self.task.get_barcode_database()
                assert_frame_equal(db.get_barcodes(5), expected, check_exact=True)
                cols = ['unique_id', 'barcode_id', 'area', 'z']
                assert_frame_equal(db.get_barcodes(5, cols), expected[cols], check_exact=True)
                images = self.task._write_filtered_images.call_args[0][1]
                assert_frame_equal(images, expected[['z', 'unique_id']].reset_index(drop=True),
                                   check_exact=True)
                blocks = list(db.iter_barcode_columns(5, cols, chunk_size=751))
                for col in cols:
                    np.testing.assert_array_equal(
                        np.concatenate([b[col] for b in blocks]), expected[col])
                again = db.get_selected_barcodes(5, ['area'], lambda a: a > 4, chunk_size=31)
                assert_frame_equal(again, expected[expected.area > 4], check_exact=True)

    def test_copied_default_and_all_fields(self):
        params = self.params.copy()
        del params['barcode_write_backend']
        copy = fb.AdaptiveFilterBarcodes(self.ds, params, 'Copy')
        copy._write_filtered_images = Mock()
        self.assertIs(type(copy.get_barcode_database()), barcodedb.PyTablesBarcodeDB)
        for fov in self.ds.get_fovs():
            self.populate(fov, cache=True)
            self.task._run_analysis(fov)
            copy._run_analysis(fov)
        self.task._write_filtered_images.assert_called_once()
        assert_frame_equal(self.db.get_barcodes(), copy.get_barcode_database().get_barcodes(),
                           check_exact=True)
        self.db.empty_database(5)
        with self.assertRaises(FileNotFoundError):
            self.db.get_barcodes(5)
        self.assertFalse(self.db.get_barcodes(6).empty)
        self.db.empty_database()
        self.assertFalse(self.source.get_barcodes(5).empty)
        self.assertFalse(self.source.get_barcodes(6).empty)

    def test_no_survivors(self):
        expected = self.populate(size=2)
        self.task._run_analysis(5)
        self.assertTrue(expected.empty)
        assert_frame_equal(self.db.get_barcodes(5), expected, check_exact=True)
        self.assertEqual(list(self.db.iter_barcode_columns(5, ['area'])), [])

    def test_stale_or_missing_source(self):
        with self.assertRaisesRegex(FileNotFoundError, 'Decode'):
            self.task._run_analysis(5)
        self.populate()
        self.task._run_analysis(5)
        self.source.write_barcodes(_plane(2, traces=True, size=11), 5)
        with self.assertRaisesRegex(ValueError, 'Stale'):
            self.db.get_barcodes(5)
        self.task._run_analysis(5)
        Path(self.db._source_path(5)).unlink()
        with self.assertRaisesRegex(FileNotFoundError, 'Decode'):
            self.db.get_barcodes(5)

    def test_replaced_table_and_changed_target(self):
        self.populate()
        self.task._run_analysis(5)
        self.task.parameters['misidentification_rate'] = .1
        with self.assertRaisesRegex(ValueError, 'mismatched'):
            self.db.get_barcodes(5)
        self.task.parameters['misidentification_rate'] = .05
        source = Path(self.db._source_path(5))
        replacement = source.with_suffix('.new')
        replacement.write_bytes(source.read_bytes())
        replacement.replace(source)
        with self.assertRaisesRegex(ValueError, 'Stale'):
            list(self.db.iter_barcode_columns(5, ['area']))

    def test_incomplete_scan_never_publishes(self):
        self.populate()
        with patch.object(self.db._source, 'iter_barcode_columns', return_value=iter(())):
            with self.assertRaisesRegex(ValueError, 'changed'):
                self.db.write_selection(5, lambda *args: None, .5)
        self.assertFalse(self.db._path(5).exists())

    def test_corrupt_selection_and_atomic_publish(self):
        expected = self.populate()
        self.task._run_analysis(5)
        path = self.db._path(5)
        with patch('merlin.util.barcodereference.os.replace', side_effect=OSError):
            with self.assertRaises(OSError):
                self.task._run_analysis(5)
        self.assertEqual(list(path.parent.iterdir()), [path])
        assert_frame_equal(self.db.get_barcodes(5), expected, check_exact=True)
        path.write_bytes(path.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, 'Corrupt'):
            self.db.get_barcodes(5)

    def test_unsupported_settings_and_read_only(self):
        for change in (dict(filter_backend='legacy'), dict(location_stratified=True),
                       dict(remove_z_duplicated_barcodes=True)):
            with self.assertRaisesRegex(ValueError, 'pooled'):
                fb.AdaptiveFilterBarcodes(self.ds, dict(self.params, **change))
        with self.assertRaisesRegex(ValueError, 'pooled'):
            fb.AdaptiveFilterBarcodesLocal(self.ds, self.params)
        self.threshold.parameters['decode_task'] = 'Other'
        with self.assertRaisesRegex(ValueError, 'same Decode'):
            self.task._run_analysis(5)
        with self.assertRaises(TypeError):
            self.db.write_barcodes(pd.DataFrame(), 5)
