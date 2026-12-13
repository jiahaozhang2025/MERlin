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
        np.testing.assert_array_equal(traces, original)
