"""Compare Optimize accelerators with the original scalar measurements."""
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import pandas as pd
from skimage import transform

from merlin.analysis import optimize
from merlin.util import decoding, registration, stripdecode


class OptimizeAccelerationTest(unittest.TestCase):

    def test_matching_requires_untiled_cpu_dot_product(self):
        params = dict(optimize_backend='auto', use_gpu=False,
                      distance_metric='dot_product', tiling_factor=None)

        def enabled(**kwargs):
            task = SimpleNamespace(parameters={**params, **kwargs})
            return optimize.OptimizeIteration._use_accelerated_matching(task)

        with mock.patch.object(decoding, 'TORCH_AVAILABLE', True):
            self.assertTrue(enabled())
            self.assertFalse(enabled(optimize_backend='legacy'))
            self.assertFalse(enabled(use_gpu=True))
            self.assertFalse(enabled(distance_metric='euclidean'))
            self.assertFalse(enabled(tiling_factor=2))
        with mock.patch.object(decoding, 'TORCH_AVAILABLE', False):
            self.assertFalse(enabled())

    def test_patch_pixels_match_full_warp_before_filtering(self):
        rng = np.random.default_rng(7)
        image = rng.integers(100, 65535, size=(41, 43), dtype=np.uint16)
        for source in (image[:, ::-1], image.astype(np.float64) / 7.1):
            for offset in ((0, 0), (-2, 3), (0.1, -0.6), (-1.2, 3.9)):
                with self.subTest(dtype=source.dtype, offset=offset):
                    mapping = transform.SimilarityTransform(translation=offset)
                    plan = stripdecode._Translation(source, mapping)
                    rows, cols = np.ogrid[:41, :43]
                    expected = transform.warp(
                        source, mapping, preserve_range=True).astype(source.dtype)
                    np.testing.assert_array_equal(plan.sample(rows, cols), expected)

    def test_radial_centers_include_singular_gradients(self):
        rng = np.random.default_rng(31)
        for patches in (rng.normal(size=(73, 6, 6)),
                        rng.integers(0, 4096, (73, 6, 6), dtype=np.uint16)):
            patches[0] = 1
            patches[1] = np.arange(6)
            patches[2] = np.eye(6)
            with np.errstate(all='ignore'):
                expected = np.asarray([registration.radial_center(p) for p in patches])
                np.testing.assert_array_equal(registration.radial_centers(patches), expected)

    def test_chromatic_samples_preserve_pair_order_and_edge_cuts(self):
        rng = np.random.default_rng(523)
        images = rng.integers(0, 4000, (5, 48, 48), dtype=np.uint16)
        words = np.array([[1, 1, 1, 0, 1], [1, 0, 0, 0, 0],
                          [0, 1, 0, 1, 0], [0, 0, 0, 0, 0]])
        book = SimpleNamespace(get_barcode=lambda i: words[i])
        task = SimpleNamespace(parameters={}, get_codebook=lambda: book,
                               _get_bit_colors=lambda: ['b', 'a', 'b', 'c', 'a'])
        spots = pd.DataFrame({'barcode_id': [0, 2, 3, 1, 0, 0, 0, 2] * 200,
                              'x': [14.25, 12.0, 30, 11, 10, 38, 24, 32] * 200,
                              'y': [28.75, 21.1, 17, 19, 23, 24, 10, 33] * 200})
        plane = stripdecode.RegisteredPlane([
            stripdecode._Translation(image, transform.SimilarityTransform())
            for image in images])
        measure = optimize.OptimizeIteration._measure_chromatic_samples
        for table in (spots, spots.iloc[:0]):
            task.parameters['optimize_backend'] = 'legacy'
            expected = measure(task, images, table)
            task.parameters['optimize_backend'] = 'auto'
            for source in (images, plane):
                actual = measure(task, source, table)
                self.assertEqual(actual.keys(), expected.keys())
                for a, group in expected.items():
                    self.assertEqual(actual[a].keys(), group.keys())
                    for b, (xy, shifts) in group.items():
                        np.testing.assert_array_equal(actual[a][b][0], xy)
                        np.testing.assert_array_equal(actual[a][b][1], shifts)

    def test_compact_refactors_preserve_masked_rectangles(self):
        words = np.array([[1, 1, 0, 0], [0, 1, 1, 0], [1, 0, 0, 1]])
        book = SimpleNamespace(get_barcodes=lambda **kw: words)
        decoder = decoding.PixelBasedDecoder(book)
        decoder.barcodesSeenThreshold = 0
        rng = np.random.default_rng(384)
        labels = np.full((32, 44), -1, dtype=np.int32)
        labels[3:10, 4:11] = 0
        labels[5:8, 5:10] = 1  # nested box and zeros in the outer component
        labels[15:22, 21:28] = 2
        labels[20:22, 24:28] = -1
        labels[12:16, 4:7] = 1
        labels[12:16, 7:10] = 2
        labels[19:23, 4:7] = 0
        labels[24, 31:33] = 2
        magnitudes = rng.random(labels.shape, dtype=np.float32)
        traces = rng.random((4, *labels.shape), dtype=np.float32)
        original = traces.copy()
        for area in (2, 5):
            decoder.refactorAreaThreshold = area
            for bg in (True, False):
                for section in (slice(None), slice(2, 39)):
                    args = labels[:, section], magnitudes[:, section], traces[:, :, section]
                    reference = decoder.extract_refactors(*args, extractBackgrounds=bg)
                    result = decoder.extract_refactors(*args, extractBackgrounds=bg, compact=True)
                    for actual, expected in zip(result, reference):
                        np.testing.assert_array_equal(actual, expected)
                    ids, mag, dense = args
                    packed = decoding.CalibrationTraces(4, *ids.shape)
                    for row in range(0, len(ids), 6):
                        band = slice(row, row + 6)
                        packed.add(band, ids[band], mag[band], dense[:, band])
                    self.assertEqual(packed.next, 1 + np.count_nonzero(ids >= 0))
                    actual = decoder.extract_refactors(ids, mag, packed, extractBackgrounds=bg)
                    for value, expected in zip(actual, reference):
                        np.testing.assert_array_equal(value, expected)
        np.testing.assert_array_equal(traces, original)

    def test_fused_windows_match_original_pixels_and_fits(self):
        rng = np.random.default_rng(51)
        sources = [rng.integers(50, 5000, (45, 51), dtype=np.uint16),
                   rng.normal(size=(45, 51)), np.ones((45, 51), dtype=np.uint16)]
        shifts = [(0.3, -1.8), (-1.6, 2.25), (0, 0)]
        plans = [stripdecode._Translation(frame[:, ::-1],
                 transform.SimilarityTransform(translation=shift))
                 for frame, shift in zip(sources, shifts)]
        plane = stripdecode.RegisteredPlane(plans)
        bits = np.array([1, 0, 1, 2] * 40)
        x = rng.integers(2, 48, len(bits))
        y = rng.integers(2, 42, len(bits))
        x[:2], y[:2] = (2, 47), (2, 41)
        delta = np.arange(-2, 4)
        patches = plane.patches(bits, y[:, None, None] + delta[:, None],
                                x[:, None, None] + delta)
        expected = registration.radial_centers(patches)
        actual = plane.refine(bits, x, y)
        np.testing.assert_array_equal(actual, expected)
        with mock.patch.object(stripdecode, '_spot_fit', None):
            np.testing.assert_array_equal(plane.refine(bits, x, y), expected)

    @unittest.skipIf(stripdecode._spot_fit is None, 'requires optional fit extension')
    def test_native_fit_checks_buffers_and_window_bounds(self):
        img = np.ones((9, 10), dtype=np.uint16)
        coords = np.array([[3, 3]], dtype=np.int32)
        op = stripdecode._spot_fit.centers
        for source, xy in [(img.astype(np.float32), coords), (img, coords.astype(np.int64)),
                           (img, coords.ravel()), (img, coords - 2), (img, coords + 3),
                           (img[:, ::-1], coords)]:
            with self.assertRaises((ValueError, BufferError)):
                op(source, xy, 0., 0., 0., 0.)
        with self.assertRaises(ValueError):
            op(img, coords, np.inf, 0., 0., 1.)
        self.assertEqual(op(img, coords[:0], 0., 0., 0., 0.), b'')

    def test_codebook_lookup_handles_nonconsecutive_ids(self):
        book = object.__new__(optimize.Codebook)
        book._data = pd.DataFrame({'r1': [1, 0], 'r2': [1, 1], 'r3': [0, 1]},
                                  index=[21, 4])
        spots = pd.DataFrame({'barcode_id': [4, 21, 4],
                              'x': [14., 16., 18.], 'y': [13., 15., 19.]})
        images = np.random.default_rng(42).normal(size=(3, 32, 32))
        colors = ['a', 'b', 'a']
        other = SimpleNamespace(get_barcode=book.get_barcode)
        expected = optimize._batch_chromatic_samples(other, colors, images, spots)
        with mock.patch.object(book, 'get_barcode', side_effect=AssertionError):
            result = optimize._batch_chromatic_samples(book, colors, images, spots)
        for a, pairs in result.items():
            for b, pair in pairs.items():
                np.testing.assert_array_equal(pair, expected[a][b])

    def test_pending_draws_only_and_duplicate_weight(self):
        task = object.__new__(optimize.OptimizeIteration)
        task.dataSet = mock.Mock()
        task.parameters = dict(fov_index=[[2, 1], [2, 1], [2, 0], [1, 1], [2, 1]],
                               preprocess_task='Pre', write_decoded_images=False,
                               use_segmentation_mask=False, chromatic_on_preprocessed=False)
        task._use_accelerated_matching = lambda: True
        with mock.patch.object(stripdecode, 'supports_preprocess', return_value=True):
            groups = task._fragment_groups([1, 2, 3, 4])
            self.assertEqual(groups, [[1, 4], [2], [3]])
            task.parameters['write_decoded_images'] = True
            self.assertEqual(task._fragment_groups([1, 4]), [[1], [4]])
        calls = []
        task.run = lambda i: calls.append((i, getattr(task, '_repeat_source', None)))
        task._run_fragment_batch(groups)
        self.assertEqual(calls, [(1, None), (4, 1), (2, None), (3, None)])
        self.assertIsNone(task._pending_reads)

    def test_read_ahead_is_one_plane_and_closes_on_failure(self):
        from contextlib import contextmanager
        task = object.__new__(optimize.OptimizeIteration)
        task.parameters = dict(fov_index=[[4, 0], [3, 2], [2, 0]],
                               optimize_read_threads=2)
        events = []

        @contextmanager
        def prefetch(pre, fov, zs, threads):
            self.assertEqual(threads, 2)
            events.append(('open', fov))
            try:
                yield (fov, zs[0])
            finally:
                events.append(('close', fov))

        def prepare(pre, fov, z, correction, raw_reader):
            self.assertEqual(raw_reader, (fov, z))
            events.append(('use', fov))

        def run(i):
            f, z = task.parameters['fov_index'][i]
            task._prepare_plane(None, f, z, None)
            if i == 1:
                raise RuntimeError('stop')

        task.run = run
        with mock.patch.object(optimize.daxprefetch, 'prefetch', prefetch), \
                mock.patch.object(stripdecode, 'prepare_plane', prepare):
            with self.assertRaisesRegex(RuntimeError, 'stop'):
                task._run_fragment_batch([[0], [1], [2]])
        self.assertEqual(events, [('open', 4), ('use', 4), ('close', 4),
                                  ('open', 3), ('use', 3), ('close', 3),
                                  ('open', 2), ('close', 2)])
        self.assertIsNone(task._raw_reader)
        self.assertIsNone(task._batch_cache)
        self.assertIsNone(task._reference_cache)
        task.parameters['optimize_read_threads'] = 0
        with mock.patch.object(stripdecode, 'prepare_plane') as plain:
            task._prepare_plane(None, 4, 0, None)
            plain.assert_called_once_with(None, 4, 0, None)


class ReferencePlaneCacheTest(unittest.TestCase):
    def setUp(self):
        self.task = SimpleNamespace(_highPassSigma=1, _lowPassSigma=1,
                                    _highPassClip=True, _clipStage='lowpass')
        self.pair = (3, 0)
        self.crop = (2, 38, 3, 20)
        self.size = 36 * 17 * 4
        rng = np.random.default_rng(28)
        self.plane = stripdecode.RegisteredPlane([
            stripdecode._Translation(rng.integers(0, 256, (40, 23), dtype=np.uint16),
                                     transform.SimilarityTransform())
            for _ in range(2)])

    def bands(self, cache, pair=None):
        return cache.bands(pair or self.pair, self.task, self.plane, [1], self.crop, 16)

    def test_loop_parameter_is_optional_bounded_and_local(self):
        loop = optimize.OptimizeLoop(None, {})
        self.assertNotIn('reference_cache_mib', loop.parameters)
        for params in [dict(reference_cache_mib=x) for x in (-1, 0.5, True)] + [
                dict(reference_cache_mib=1, num_workers=2),
                dict(reference_cache_mib=1, iteration_task='OptimizeIterationFOV'),
                dict(per_iteration={'reference_cache_mib': [1] * 10})]:
            with self.assertRaises(ValueError):
                optimize.OptimizeLoop(None, params)
        cached = optimize.OptimizeLoop(None, dict(reference_cache_mib=400))
        self.assertEqual(cached.get_estimated_memory(), loop.get_estimated_memory() + 400)
        self.assertNotIn('reference_cache_mib', cached._iterationParameters[0])

    def test_reuse_precedes_mutating_decoder_and_preserves_changed_color(self):
        cache = stripdecode.ReferencePlaneCache(self.size, [[self.pair]] * 3)

        def match(data, rows):
            data -= 7
            return (data,)

        def decode(**kwargs):
            result, _ = stripdecode.decode_plane(
                self.task, *self.pair, None, self.crop, 16, match, prepared=self.plane, **kwargs)
            return result[0]

        for i in range(3):
            cache.start_round(i)
            self.plane.plans[0].image[16:20, 5:8] += 123
            expected = decode()
            with self.bands(cache) as (src, dst):
                self.assertEqual(list(src), [1] if i else [])
                self.assertEqual(list(dst), [] if i else [1])
                with mock.patch.object(stripdecode, '_filter_strip',
                                       wraps=stripdecode._filter_strip) as filtered:
                    actual = decode(filtered_in=src, filtered_out=dst)
                    self.assertEqual(filtered.call_count, 3 if i else 6)
            np.testing.assert_array_equal(actual.view('u4'), expected.view('u4'))
        self.assertFalse(cache._entries)

    def test_cache_miss_after_source_shift_filter_or_crop_changes(self):
        cache = stripdecode.ReferencePlaneCache(self.size, [[self.pair]] * 5)
        for i in range(5):
            cache.start_round(i)
            if i == 1:
                self.plane.plans[1].image[3, 8] += 1
            if i == 2:
                self.plane.plans[1].shift = (1., 0.)
            if i == 3:
                self.task._lowPassSigma = 0
            if i == 4:
                self.crop = (1, 37, 3, 20)
            with self.bands(cache) as (src, dst):
                self.assertFalse(src)
                if i < 4:
                    dst[1].fill(11)
                else:
                    self.assertFalse(dst)

    def test_nearest_use_bypass_budget_and_incomplete_write(self):
        a, b, c = self.pair, (3, 1), (4, 0)
        draws = [[a, a, b, c], [b, a, c]]
        small = stripdecode.ReferencePlaneCache(self.size - 1, draws)
        small.start_round(0)
        with self.bands(small) as buffers:
            self.assertEqual(buffers, ({}, {}))
        cache = stripdecode.ReferencePlaneCache(self.size, draws)
        cache.start_round(0)
        with self.assertRaisesRegex(RuntimeError, 'incomplete'):
            with self.bands(cache) as (_, dst):
                dst[1][0] = 3
                raise RuntimeError('incomplete')
        self.assertFalse(cache._entries)
        for pair in (a, b):
            with self.bands(cache, pair) as (_, dst):
                dst[1].fill(7)
        with self.bands(cache, c) as buffers:
            self.assertEqual(buffers, ({}, {}))
        cache.start_round(1)
        with self.bands(cache, b) as (src, dst):
            self.assertTrue(np.all(src[1] == 7))
            self.assertFalse(dst)
        self.assertFalse(cache._entries)
