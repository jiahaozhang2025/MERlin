"""Compatibility tests for barcode table writers and the column reader."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from merlin.util import barcodedb
from merlin.util import thresholdcache


class _DataSet:
    def __init__(self, folder):
        self.folder = Path(folder)

    def get_codebook(self):
        return SimpleNamespace(get_bit_count=lambda: 22)

    def open_pandas_hdfstore(self, mode, name, task, fov, subdir, **kwargs):
        return pd.HDFStore(self.folder / f'{fov}.h5', mode, **kwargs)

    def _analysis_result_save_path(self, name, task, fov, subdir, suffix):
        return str(self.folder / f'{fov}{suffix}')

    def delete_pandas_hdfstore(self, name, task, fov, subdir):
        (self.folder / f'{fov}.h5').unlink(missing_ok=True)


def _plane(z=0, traces=False, size=17931):
    rows = np.arange(size, dtype=np.int32)
    values = np.random.default_rng(z).normal(size=size)
    data = dict(barcode_id=rows % 347, fov=rows * 0 + 5,
                area=(rows % 11 + 1).astype(np.int16), cell_index=rows * 0 - 1,
                mean_intensity=values, max_intensity=values + 1,
                x=values.astype('f4'), y=values.astype('f4'),
                z=np.full(size, z, dtype='f4'), global_x=values * 100,
                global_y=values * 200, global_z=values + z,
                min_distance=values / 2, mean_distance=values / 3,
                unique_id=rows + z * size)
    if traces:
        for i in range(22):
            data[f'intensity_{i}'] = (values + i).astype('f4')
    return pd.DataFrame(data)


class BarcodeWriteTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def db(self, folder, **settings):
        dest = self.root / folder
        dest.mkdir(exist_ok=True)
        return barcodedb.PyTablesBarcodeDB(
            _DataSet(dest), SimpleNamespace(parameters=settings))

    def check_readers(self):
        ref = self.db('ref')
        test = self.db('test')
        for cols in (None, ['global_z', 'barcode_id', 'unique_id']):
            assert_frame_equal(ref.get_barcodes(5, cols),
                               test.get_barcodes(5, cols), check_exact=True)
        assert_frame_equal(ref.get_filtered_barcodes(3, .2, .8, fov=5),
                           test.get_filtered_barcodes(3, .2, .8, fov=5),
                           check_exact=True)

    def check_columns(self, db, expected):
        columns = ['min_distance', 'area', 'mean_intensity', 'barcode_id']
        chunks = list(db.iter_barcode_columns(5, columns, chunk_size=7))
        self.assertEqual([len(b['area']) for b in chunks], [7, 7, 7, 1])
        for c in columns:
            for block in chunks:
                self.assertTrue(block[c].flags.owndata)
                self.assertEqual(block[c].dtype, expected[c].dtype)
            np.testing.assert_array_equal(
                np.concatenate([block[c] for block in chunks]), expected[c])

    def test_read_projected_columns(self):
        for backend in ('pandas', 'batched'):
            for level in (0, 5):
                with self.subTest(backend=backend, level=level):
                    db = self.db(backend + str(level), barcode_write_backend=backend,
                                 barcode_complevel=level)
                    for z in (0, 1):
                        db.write_barcodes(_plane(z, traces=True, size=11), 5)
                    self.check_columns(db, db.get_barcodes(5))

    def test_column_reader_pandas_layouts(self):
        frame = _plane(size=22)
        for fmt in ('fixed', 'table'):
            with self.subTest(fmt=fmt):
                db = self.db(fmt)
                with pd.HDFStore(self.root / fmt / '5.h5', 'w') as store:
                    store.put('barcodes', frame, format=fmt,
                              data_columns=['area'] if fmt == 'table' else None)
                self.check_columns(db, frame)

    def test_column_reader_empty_field(self):
        db = self.db('missing')
        self.assertEqual(list(db.iter_barcode_columns(5, ['area'])), [])
        with pd.HDFStore(self.root / 'missing' / '5.h5', 'w'):
            pass
        self.assertEqual(list(db.iter_barcode_columns(5, ['area'])), [])
        with self.assertRaises(ValueError):
            list(db.iter_barcode_columns(5, ['area'], chunk_size=0))

    def test_threshold_cache_append_read_and_reset(self):
        for backend in ('batched', 'pandas'):
            db = self.db(backend, barcode_write_backend=backend, write_threshold_cache=True)
            for z in (0, 1):
                db.write_barcodes(_plane(z, traces=True, size=11), 5)
            cache = self.root / backend / '5.h5.threshold'
            self.assertTrue(cache.is_file())
            expected = db.get_barcodes(5)
            with patch.object(barcodedb, '_numeric_blocks', side_effect=AssertionError):
                self.check_columns(db, expected)
                chunks = db.iter_barcode_columns(5, ['mean_intensity'], 9)
                np.testing.assert_array_equal(
                    np.concatenate([b['mean_intensity'] for b in chunks]),
                    expected.mean_intensity)
            blocks = list(db.iter_barcode_columns(5, ['area', 'intensity_21']))
            np.testing.assert_array_equal(blocks[0]['intensity_21'], expected.intensity_21)
            db.empty_database(5)
            self.assertFalse(cache.exists())

    def test_threshold_cache_rejects_rewritten_table(self):
        db = self.db('replace', write_threshold_cache=True)
        db.write_barcodes(_plane(size=22), 5)
        path = self.root / 'replace' / '5.h5'
        # An independent writer replaces the source with the same row count.
        other = self.db('other')
        other.write_barcodes(_plane(4, size=22), 5)
        (self.root / 'other' / '5.h5').replace(path)
        expected = db.get_barcodes(5)
        self.check_columns(db, expected)
        db.write_barcodes(_plane(5, size=9), 5)
        chunks = list(db.iter_barcode_columns(5, ['mean_intensity']))
        np.testing.assert_array_equal(chunks[0]['mean_intensity'],
                                      db.get_barcodes(5).mean_intensity)

    def test_missing_or_damaged_threshold_cache(self):
        db = self.db('miss', write_threshold_cache=True)
        db.write_barcodes(_plane(size=11), 5)
        cache = self.root / 'miss' / '5.h5.threshold'
        cache.unlink()
        db.write_barcodes(_plane(1, size=11), 5)
        self.assertFalse(cache.exists())
        expected = db.get_barcodes(5)
        self.check_columns(db, expected)
        cache.write_bytes(b'truncated')
        with self.assertLogs(thresholdcache.__name__, level='WARNING'):
            self.check_columns(db, expected)

    def test_threshold_cache_failure_mid_field(self):
        db = self.db('partial', write_threshold_cache=True)
        db.write_barcodes(_plane(size=22), 5)
        expected = db.get_barcodes(5)
        original = thresholdcache.tables.Table.read

        def fault(table, start=None, *args, **kwargs):
            if table.name == 'inputs' and start == 7:
                raise OSError('bad cache chunk')
            return original(table, start, *args, **kwargs)

        with patch.object(thresholdcache.tables.Table, 'read', fault), \
                self.assertLogs(thresholdcache.__name__, level='WARNING'):
            self.check_columns(db, expected)

    def test_select_records_preserves_table_axes_and_types(self):
        for backend, traces in [('pandas', False), ('batched', True)]:
            db = self.db(backend, barcode_write_backend=backend)
            for z in [0, 1]:
                frame = _plane(z, traces=traces, size=51)
                frame.index = pd.Index(np.arange(51) * 3, name='spot')
                frame.loc[12, 'x'] = np.nan
                db.write_barcodes(frame, 5)
            source = db.get_barcodes(5)
            for lower in (0, 4, 99):
                actual = db.get_selected_barcodes(
                    5, ['area', 'min_distance'],
                    lambda a, d: (a >= lower) & (d < 5), chunk_size=7)
                expected = source[(source.area >= lower) & (source.min_distance < 5)]
                assert_frame_equal(actual, expected, check_exact=True, check_index_type=True)
            with self.assertRaisesRegex(ValueError, 'boolean'):
                db.get_selected_barcodes(5, ['area'], lambda a: a)

    def test_select_falls_back_on_nonstandard_layouts(self):
        db = self.db('custom')
        self.assertIsNone(db.get_selected_barcodes(5, ['area'], None))
        frame = _plane(size=16)
        for kwargs in [dict(format='fixed'), dict(format='table', data_columns=['area'])]:
            with pd.HDFStore(self.root / 'custom' / '5.h5', 'w') as store:
                store.put('barcodes', frame, **kwargs)
            self.assertIsNone(db.get_selected_barcodes(5, ['area'], None))

    def test_indexed_batches_respect_explicit_writer(self):
        frame = _plane(size=9123, traces=True)
        for writer in (None, 'pandas', 'batched'):
            options = {} if writer is None else {'barcode_write_backend': writer}
            target = self.db(str(writer), **options)
            with patch.object(barcodedb, '_append_batched',
                              wraps=barcodedb._append_batched) as batch:
                target.write_barcodes(frame, 5, batch_with_index=True)
                self.assertEqual(batch.called, writer != 'pandas')
            with pd.HDFStore(self.root / str(writer) / '5.h5', 'r') as store:
                table = store.get_storer('barcodes').table
                self.assertEqual(table.cols.index.is_indexed, writer != 'batched')
                assert_frame_equal(store.select('barcodes', where='index >= 9000'),
                                   store['barcodes'].iloc[9000:], check_exact=True)

    def test_two_planes(self):
        for traces in (False, True):
            with self.subTest(traces=traces):
                ref = self.db('ref')
                test = self.db('test', barcode_write_backend='batched')
                for z in (0, 1):
                    data = _plane(z, traces)
                    # Include duplicated labels across planes and gaps within a plane.
                    data.index = pd.Index(np.arange(len(data), dtype='i8') * 3,
                                          name='spot')
                    data.loc[30000, 'max_intensity'] = np.nan
                    original = data.copy()
                    ref.write_barcodes(data, 5)
                    with patch.object(barcodedb, '_record_layout',
                                      wraps=barcodedb._record_layout) as layout:
                        test.write_barcodes(data, 5)
                        layout.assert_called_once()
                    assert_frame_equal(original, data, check_exact=True)
                self.check_readers()
                for folder in ('ref', 'test'):
                    path = self.root / folder / '5.h5'
                    with pd.HDFStore(path, 'r') as store:
                        table = store.get_storer('barcodes').table
                        self.assertEqual(table.cols.index.is_indexed, folder == 'ref')
                        self.assertEqual(table.filters.complib, 'blosc:lz4')
                        self.assertEqual(table.filters.complevel, 5)
                        frame = store['barcodes']
                        self.assertEqual('intensity_21' in frame, traces)
                        assert_frame_equal(store.select('barcodes', where='index > 48000'),
                                           frame[frame.index > 48000], check_exact=True)
                    path.unlink()

    @unittest.skipIf(barcodedb._barcode_rows is None, 'requires native row packing')
    def test_pack_numeric_rows_with_partial_batches(self):
        # The final record can be unaligned. Check float bit patterns
        # (including NaNs), duplicate indices, signed and unsigned values.
        rng = np.random.default_rng(17)
        for width in (1, 4, 10, 32, 33):
            values = rng.integers(2**32, size=(width, 19), dtype=np.uint32).view('f4')
            values[0, :4] = [-0., np.nan, np.inf, -np.inf]
            ids = rng.integers(-100000, 100000, size=(2, 19), dtype=np.int32)
            small = rng.integers(65536, size=(3, 19), dtype=np.uint16)
            for n in (1, 3, 4, 6, 17, 19):
                expected = np.empty(n, [('index', 'i8'), ('values', 'f4', (width,)),
                                        ('ids', 'i4', (2,)), ('small', 'u2', (3,))])
                index = (np.arange(n, dtype='i8') % 5 - 2) * 2**35
                expected['index'] = index
                expected['values'] = values[:, :n].T
                expected['ids'] = ids[:, :n].T
                expected['small'] = small[:, :n].T
                out = np.empty((n, expected.dtype.itemsize), 'u1')
                barcodedb._barcode_rows.pack(out, index, values, ids, small)
                self.assertEqual(out.tobytes(), expected.tobytes())

    @unittest.skipIf(barcodedb._barcode_rows is None, 'requires native row packing')
    def test_invalid_packing_buffers(self):
        pack = barcodedb._barcode_rows.pack
        out = np.zeros((7, 62), 'u1')
        vals = np.ones((10, 8), 'f4')
        ids, small = np.ones((2, 8), 'i4'), np.ones((3, 8), 'u2')
        index = np.arange(7, dtype='i8')
        for args in ((out[:-1], index, vals, ids, small),
                     (out, index, vals[:9], ids, small),
                     (out, index, vals, ids[:1], small),
                     (out, index, vals, ids, small.astype('i2')),
                     (out, index, vals[:, ::-1], ids, small)):
            with self.assertRaises((BufferError, ValueError)):
                pack(*args)
        self.assertFalse(out.any())
        out.flags.writeable = False
        with self.assertRaises((BufferError, ValueError)):
            pack(out, index, vals, ids, small)

    def test_batched_fallback_and_optional_traces(self):
        source = _plane(traces=True, size=4096 + 8192 + 3)
        source.index = pd.Index(source.index.to_numpy()[::-1] // 2, name='spot')
        base = self.db('base', barcode_write_backend='batched')
        full = self.db('full', barcode_write_backend='batched')
        lean = self.db('lean', barcode_write_backend='batched')
        with patch.object(barcodedb, '_barcode_rows', None):
            base.write_barcodes(source, 5)
        full.write_barcodes(source, 5)
        keep = [c for c in source if not c.startswith('intensity_')]
        lean.write_barcodes(source[keep], 5)
        expected = base.get_barcodes(5)
        assert_frame_equal(full.get_barcodes(5), expected, check_exact=True)
        assert_frame_equal(lean.get_barcodes(5), expected[keep], check_exact=True)

    def test_compact_append_reads_and_selection(self):
        ref = self.db('ref', barcode_write_backend='batched')
        db = self.db('test', barcode_write_backend='compact', barcode_summary='full',
                     write_threshold_cache=True)
        for z in (4, 1):
            frame = _plane(z, traces=True, size=8211)
            frame['global_z'] = np.float32(z * .5)
            if z == 1:
                # Repeated row labels, interleaved cells and mixed z must survive.
                frame.index = pd.Index((np.arange(len(frame)) // 3)[::-1])
                frame['cell_index'] = np.arange(len(frame)) % 7
                frame.loc[1, 'z'] = 8
            for target in (ref, db):
                target.write_barcodes(frame, 5)
        self.check_readers()
        expected = ref.get_barcodes(5)
        for threshold in (-1, 8, 12):
            result = db.get_selected_barcodes(
                5, ['area', 'z'], lambda area, z: area > threshold, chunk_size=777)
            assert_frame_equal(result, expected[expected.area > threshold],
                               check_exact=True)
        with self.assertRaisesRegex(ValueError, 'boolean'):
            db.get_selected_barcodes(5, ['area'], lambda area: area)
        self.assertIsNone(db.get_selected_barcodes(5, ['missing'], lambda x: x))

        # A new reader detects the layout even without the original parameters.
        with pd.HDFStore(self.root / 'test' / '5.h5', 'r') as store:
            table = barcodedb.compactbarcodes.CompactTable(store)
            first, second = [group for group, _ in table.parts]
            for name in ['fov', 'cell_index', 'z', 'global_z']:
                key = table.fields[name][0]
                self.assertEqual(first._f_get_child(key).shape, ())
            trace = first._f_get_child(table.fields['intensity_0'][0])
            self.assertTrue(trace.filters.bitshuffle)
            self.assertFalse(first._f_get_child(table.fields['area'][0]).filters.bitshuffle)
            self.assertNotIn('index', first)
            self.assertIn('index', second)
            for name in ['cell_index', 'z']:
                self.assertEqual(second._f_get_child(table.fields[name][0]).shape, (8211,))
        for reader in (db, self.db('test')):
            blocks = list(reader.iter_barcode_columns(
                5, ['area', 'min_distance'], chunk_size=6000))
            self.assertEqual([len(b['area']) for b in blocks], [6000, 6000, 4422])
            for c in blocks[0]:
                np.testing.assert_array_equal(np.concatenate([b[c] for b in blocks]),
                                              expected[c])
        db.empty_database(5)
        self.assertFalse((self.root / 'test' / '5.h5.threshold').exists())
        self.assertTrue(db.get_barcodes(5).empty)

    def test_decode_defers_global_xy_without_verification_arrays(self):
        from merlin.analysis.decode import Decode
        from merlin.analysis.globalalign import SimpleGlobalAlignment
        from merlin.util import decoding

        rng = np.random.default_rng(317)
        image = rng.integers(-1, 5, (86, 73), dtype=np.int32)
        mag = rng.random(image.shape, dtype='f4')
        traces = rng.random((22, *image.shape), dtype='f4')
        traces[traces < .6] = 0
        dist = rng.random(image.shape, dtype='f4')
        decoder = object.__new__(decoding.PixelBasedDecoder)
        for mode in ('compact', 'packed'):
            for summary in ('filter', 'full'):
                db = self.db(mode + summary, barcode_write_backend=mode,
                             barcode_summary=summary, write_threshold_cache=True)
                ds = db._dataSet
                ds.get_fov_offset = lambda fov: (314.1572, -1256.033)
                ds.get_microns_per_pixel = lambda: .108
                align = SimpleGlobalAlignment(ds)
                ds.load_analysis_task = lambda name: align
                settings = dict(global_align_task='GA', crop_in_image_space=False,
                                minimum_area=2, write_unique_id_images=True,
                                spot_extraction_backend='grouped',
                                extract_intensity_traces=mode == 'packed')
                task = object.__new__(Decode)
                task.dataSet = ds
                task.parameters = dict(db._analysisTask.parameters, **settings)
                task.get_barcode_database = lambda: db
                task._pendingBarcodes = None
                task.cropWidth = 2
                ref = self.db('ref' + mode + summary, barcode_write_backend=mode,
                              barcode_summary=summary)
                for z in (1, 3):
                    full, ids = decoder.extract_barcodes_with_index(
                        image, mag, traces, dist, 5, 2, z, align, 2, True, mode == 'packed')
                    ref.write_barcodes(full, 5)
                    with patch.object(barcodedb.compactbarcodes, '_matches',
                                      side_effect=AssertionError), patch.object(
                            SimpleGlobalAlignment, 'fov_coordinate_array_to_global',
                            side_effect=AssertionError):
                        reduced, actual_ids = task._extract_and_save_barcodes(
                            decoder, image, mag, traces, dist, 5, z)
                    self.assertNotIn('global_x', reduced)
                    self.assertNotIn('global_y', reduced)
                    np.testing.assert_array_equal(actual_ids, ids)
                want = ref.get_barcodes(5)
                got = db.get_barcodes(5)
                assert_frame_equal(got, want, check_exact=True)
                for c in want:
                    self.assertEqual(got[c].values.tobytes(), want[c].values.tobytes())
                subset = db.get_selected_barcodes(
                    5, ['area', 'min_distance'], lambda a, d: (a > 2) & (d < .3))
                assert_frame_equal(subset, want[(want.area > 2) & (want.min_distance < .3)],
                                   check_exact=True)

    def test_filter_summary_global_coordinates(self):
        db = self.db('reduced', barcode_write_backend='compact', write_threshold_cache=True)
        db._dataSet.get_fov_offset = lambda fov: (1317.511, -52.315)
        db._dataSet.get_microns_per_pixel = lambda: .108
        transform = db._coordinate_transform(5)
        expect = []
        for z in (0, 1):
            frame = _plane(z, size=65549)
            # Match SimpleGlobalAlignment's float64 homogeneous coordinates.
            local = np.ones((len(frame), 3))
            local[:, :2] = frame[['x', 'y']]
            scale, x, y = transform
            matrix = np.float32([[scale, 0, x], [0, scale, y], [0, 0, 1]])
            xy = np.matmul(matrix, local.T).T
            frame['global_x'], frame['global_y'] = xy[:, 0], xy[:, 1]
            if z == 1:
                # A single different rounding beyond the first chunk must be kept.
                frame.loc[65540, 'global_y'] = np.nextafter(
                    np.float32(xy[65540, 1]), np.float32(np.inf))
            frame = frame[['global_y'] + [c for c in frame if c != 'global_y']]
            db.write_barcodes(frame, 5)
            expect.append(frame.drop(columns=['max_intensity', 'mean_distance']))
        expected = pd.concat(expect)
        types = db._get_bc_column_types()
        expected = expected.astype({k: types[k] for k in expected if k in types})
        # A reader with no stage positions must recover the coordinates.
        reader = self.db('reduced')
        assert_frame_equal(reader.get_barcodes(5), expected, check_exact=True)
        for cols in (['global_y'], ['global_x', 'x'], ['global_x', 'global_y']):
            assert_frame_equal(reader.get_barcodes(5, cols), expected[cols], check_exact=True)
            blocks = list(reader.iter_barcode_columns(5, cols, chunk_size=4031))
            for c in cols:
                self.assertEqual(np.concatenate([v[c] for v in blocks]).tobytes(),
                                 expected[c].to_numpy().tobytes())
        selected = db.get_selected_barcodes(
            5, ['area', 'min_distance'], lambda a, d: (a >= 7) & (d < .1))
        assert_frame_equal(selected, expected[(expected.area >= 7)
                                             & (expected.min_distance < .1)], check_exact=True)
        with pd.HDFStore(self.root / 'reduced' / '5.h5', 'r') as store:
            table = barcodedb.compactbarcodes.CompactTable(store)
            self.assertEqual(table.version, 3)
            for i, (group, rows) in enumerate(table.parts):
                self.assertNotIn(table.fields['global_x'][0], group)
                self.assertEqual(table.fields['global_y'][0] in group, bool(i))
        # The standard filter writes a separate indexed pandas file.
        filtered = self.db('filtered')
        filtered.write_barcodes(selected, 5, batch_with_index=True)
        assert_frame_equal(filtered.get_barcodes(5), selected, check_exact=True)

    def test_empty_compact_summary_columns(self):
        for writer, traces in (('compact', False), ('packed', True)):
            for summary in ('filter', 'full'):
                db = self.db(writer + summary, barcode_write_backend=writer,
                             extract_intensity_traces=traces, barcode_summary=summary)
                expected = set(_plane(size=1, traces=traces))
                if summary == 'filter':
                    expected -= {'max_intensity', 'mean_distance'}
                self.assertEqual(set(db.get_barcodes(5)), expected)

    def test_summary_resume_and_legacy_layouts(self):
        for packed in (True, False):
            backend = 'packed' if packed else 'compact'
            for summary in ('filter', 'full'):
                folder = backend + summary
                db = self.db(folder, barcode_write_backend=backend, barcode_summary=summary)
                db.write_barcodes(_plane(size=13), 5)
                self.db(folder, barcode_write_backend=backend,
                        barcode_summary='filter' if summary == 'full' else 'full'
                        ).write_barcodes(_plane(1, size=8), 5)
                result = db.get_barcodes(5)
                self.assertEqual(len(result), 21)
                for c in ['max_intensity', 'mean_distance']:
                    self.assertEqual(c in result, summary == 'full')
            # V1/V2 stored the original three-part schema and both summaries.
            folder = backend + 'full'
            with pd.HDFStore(self.root / folder / '5.h5', 'a') as store:
                import json
                root = store.get_node('merlin_barcodes')
                _, name, fields, _ = json.loads(root._v_attrs.schema)
                root._v_attrs.schema = json.dumps([2 if packed else 1, name, fields])
            resumed = self.db(folder, barcode_write_backend=backend)
            resumed.write_barcodes(_plane(2, size=9), 5)
            self.assertEqual(len(resumed.get_barcodes(5)), 30)
            self.assertIn('mean_distance', resumed.get_barcodes(5))
        with self.assertRaisesRegex(ValueError, 'barcode_summary'):
            self.db('invalid', barcode_write_backend='compact',
                    barcode_summary='unknown').write_barcodes(_plane(size=7), 5)

    def test_compact_float_bits_and_index(self):
        frame = _plane(size=9)
        frame.index = pd.RangeIndex(1000, 1009, name='spot')
        frame['z'] = np.float32(-0.)
        frame['global_z'] = np.float32(0.)
        frame.loc[1001, 'global_z'] = -0.
        db = self.db('test', barcode_write_backend='compact', barcode_complevel=0)
        db.write_barcodes(frame, 5)
        result = db.get_barcodes(5)
        self.assertEqual(result.index.name, 'spot')
        np.testing.assert_array_equal(result.index, frame.index)
        for c in ['z', 'global_z']:
            self.assertEqual(result[c].to_numpy().tobytes(),
                             frame[c].to_numpy(dtype='f4').tobytes())
        with self.assertRaisesRegex(ValueError, 'schema'):
            db.write_barcodes(frame.assign(extra=1), 5)
        assert_frame_equal(db.get_barcodes(5), result, check_exact=True)

    def test_compact_partial_append_is_not_visible(self):
        db = self.db('test', barcode_write_backend='compact')
        frame = _plane(size=57)
        db.write_barcodes(frame, 5)
        expected = db.get_barcodes(5)
        with patch.object(barcodedb.compactbarcodes, '_write_array',
                          side_effect=OSError('interrupted')):
            with self.assertRaises(OSError):
                db.write_barcodes(frame, 5)
        assert_frame_equal(db.get_barcodes(5), expected, check_exact=True)
        db.write_barcodes(frame, 5)
        assert_frame_equal(db.get_barcodes(5), pd.concat([expected, expected]),
                           check_exact=True)

    def test_packed_trace_and_dense_columns(self):
        ref = self.db('ref', barcode_write_backend='compact')
        test = self.db('test', barcode_write_backend='packed', write_threshold_cache=True)
        for z in (2, 1):
            frame = _plane(z, size=197, traces=True)
            pattern = np.array([0, 0x80000000, 0, 0x7fc00030, 1, 0, 0x7f800000],
                               dtype='u4')
            frame['intensity_0'] = np.resize(pattern, len(frame)).view('f4')
            frame['intensity_1'] = np.float32(0.)
            frame.index = pd.Index(np.arange(len(frame)) // 2)
            for db in (ref, test):
                db.write_barcodes(frame, 5)
        expected = ref.get_barcodes(5)
        self.check_readers()
        cols = ['intensity_0', 'area', 'intensity_1', 'intensity_2']
        with pd.HDFStore(self.root / 'test' / '5.h5', 'r') as store:
            table = barcodedb.compactbarcodes.CompactTable(store)
            self.assertTrue(table.packed)
            part = table.parts[0][0]
            self.assertIn('p%d' % expected.columns.get_loc(cols[0]), part)
            self.assertIn('c%d' % expected.columns.get_loc('intensity_2'), part)
            blocks = list(table.blocks(cols, 33, start=17))
            for c in cols:
                arr = np.concatenate([b[c] for b in blocks])
                self.assertEqual(arr.tobytes(), expected[c].to_numpy()[17:].tobytes())
        for chunk in (1, 32, 199, 512):
            blocks = list(test.iter_barcode_columns(5, cols, chunk))
            for c in cols:
                arr = np.concatenate([b[c] for b in blocks])
                self.assertEqual(arr.tobytes(), expected[c].to_numpy().tobytes())
        got = test.get_selected_barcodes(5, cols, lambda x, area, *_: area >= 7,
                                         chunk_size=7)
        assert_frame_equal(got, expected[expected.area >= 7], check_exact=True)
        # Pure-Python installations can decode native output.
        codec = barcodedb.compactbarcodes.tracepack
        with patch.object(codec, 'unpack_trace', None):
            data = self.db('test').get_barcodes(5)
            for c in cols:
                self.assertEqual(data[c].to_numpy().tobytes(), expected[c].to_numpy().tobytes())

    def test_trace_words_match_numpy_and_reject_damage(self):
        codec = barcodedb.compactbarcodes.tracepack
        rng = np.random.default_rng(7)
        for n in (32, 33, 63, 64, 65, 255, 8193, 65538):
            words = rng.integers(0, 2**32, size=n, dtype='u4')
            words[::2] = 0
            values = words.view('f4')
            with patch.object(codec, 'pack_trace', None):
                reference = codec.encode(values)
            encoded = codec.encode(values)
            np.testing.assert_array_equal(encoded, reference)
            if codec.unpack_trace is not None:
                decoded = np.empty_like(words)
                codec.unpack_trace(reference, decoded)
                np.testing.assert_array_equal(decoded, words)
                for bad in (encoded[:-1], np.append(encoded, np.uint32(4))):
                    with self.assertRaises(ValueError):
                        codec.unpack_trace(bad, decoded)
                with self.assertRaises(ValueError):
                    codec.pack_trace(words, np.empty_like(words))
                with self.assertRaises(ValueError):
                    codec.unpack_trace(encoded, encoded)
        self.assertIsNone(codec.encode(np.zeros(31, dtype='f4')))
        self.assertIsNone(codec.encode(np.ones(100, dtype='f4')))
        with self.assertRaises(ValueError):
            codec._mask(np.array([8], dtype='u4'), 2, 0)

    def test_packed_resume_matches_file(self):
        for first, second in [('compact', 'packed'), ('packed', 'compact')]:
            for z, backend in enumerate((first, second)):
                frame = _plane(z, size=117)
                frame['intensity_0'] = np.zeros(len(frame), dtype='f4')
                self.db(first, barcode_write_backend=backend).write_barcodes(frame, 5)
            with pd.HDFStore(self.root / first / '5.h5', 'r') as store:
                t = barcodedb.compactbarcodes.CompactTable(store)
                self.assertEqual(t.packed, first == 'packed')
                self.assertEqual(t.nrows, 234)
        assert_frame_equal(self.db('compact').get_barcodes(5),
                           self.db('packed').get_barcodes(5), check_exact=True)

    def test_compact_resume_keeps_existing_layout(self):
        for first, second in [('compact', 'batched'), ('batched', 'compact')]:
            for z, backend in enumerate([first, second]):
                self.db(first, barcode_write_backend=backend,
                        barcode_summary='full').write_barcodes(_plane(z), 5)
            with pd.HDFStore(self.root / first / '5.h5', 'r') as store:
                self.assertEqual('barcodes' in store, first == 'batched')
                self.assertEqual('merlin_barcodes' in store, first == 'compact')
        assert_frame_equal(self.db('compact').get_barcodes(5),
                           self.db('batched').get_barcodes(5), check_exact=True)

    def test_resume_in_both_directions(self):
        for z in (0, 1):
            data = _plane(z)
            self.db('ref').write_barcodes(data, 5)
            backend = 'pandas' if z == 0 else 'batched'
            self.db('test', barcode_write_backend=backend).write_barcodes(data, 5)
            other = 'batched' if z == 0 else 'pandas'
            self.db('reverse', barcode_write_backend=other).write_barcodes(data, 5)
        self.check_readers()
        expected = self.db('ref').get_barcodes(5)
        for folder in ('test', 'reverse'):
            with pd.HDFStore(self.root / folder / '5.h5', 'r') as store:
                self.assertTrue(store.get_storer('barcodes').table.cols.index.is_indexed)
                assert_frame_equal(store['barcodes'], expected, check_exact=True)
                assert_frame_equal(store.select('barcodes', where='index >= 15000'),
                                   expected[expected.index >= 15000], check_exact=True)

    def test_unknown_layout_only_retries_unwritten_rows(self):
        data = _plane().drop(columns=['global_x'])
        self.db('ref').write_barcodes(data, 5)
        with patch.object(barcodedb, '_record_layout', return_value=None) as layout:
            self.db('test', barcode_write_backend='batched').write_barcodes(data, 5)
            layout.assert_called_once()
        self.assertNotIn('global_x', data)
        self.check_readers()

    def test_string_column_uses_pandas(self):
        data = _plane()
        data['source'] = ['a'] * (len(data) - 1) + ['a much longer label']
        self.db('ref').write_barcodes(data, 5)
        with patch.object(barcodedb, '_append_batched') as append:
            self.db('test', barcode_write_backend='batched').write_barcodes(data, 5)
            append.assert_not_called()
        self.check_readers()

    def test_bad_integer_conversion_leaves_no_partial_rows(self):
        writer = self.db('test', barcode_write_backend='batched')
        data = _plane()
        writer.write_barcodes(data.iloc[:3], 5)
        before = writer.get_barcodes(5)
        data['area'] = data.area.astype(float)
        data.loc[len(data)-1, 'area'] = np.nan
        with self.assertRaises(ValueError):
            writer.write_barcodes(data, 5)
        assert_frame_equal(before, writer.get_barcodes(5), check_exact=True)

    def test_empty_and_small_multifov(self):
        data = _plane(size=37)
        data.loc[::2, 'fov'] = 6
        writer = self.db('test', barcode_write_backend='batched', barcode_complevel=0)
        writer.write_barcodes(data.iloc[:0], 5)
        self.assertFalse((self.root / 'test' / '5.h5').exists())
        writer.write_barcodes(data)
        for fov in (5, 6):
            self.assertTrue(writer.get_barcodes(fov).index.equals(data[data.fov == fov].index))
            with pd.HDFStore(self.root / 'test' / f'{fov}.h5', 'r') as store:
                self.assertEqual(store.get_storer('barcodes').table.filters.complevel, 0)

    def test_unknown_backend(self):
        with self.assertRaisesRegex(ValueError, 'barcode_write_backend'):
            self.db('test', barcode_write_backend='invalid').write_barcodes(_plane(), 5)
