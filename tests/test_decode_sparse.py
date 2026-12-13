"""Numerical and dispatch checks for the optional weight-four decoder."""
import unittest
from unittest.mock import patch

import numpy as np

from merlin.util import decoding


class Codebook:
    def __init__(self, matrix):
        self.matrix = matrix

    def get_barcodes(self, ignoreBlanks=False):
        return self.matrix


@unittest.skipUnless(decoding.TORCH_AVAILABLE, 'requires PyTorch')
class SparseDecodeTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)
        matrix = np.zeros((252, 22), np.int32)
        for row in matrix:
            row[self.rng.choice(22, size=4, replace=False)] = 1
        matrix[1] = matrix[0]
        self.book = matrix
        self.model = decoding.PixelBasedDecoder(Codebook(matrix))

    def check_outputs(self, images, expectNative, **kwargs):
        options = dict(lowPassSigma=0, decodeChunkSize=2048)
        options.update(kwargs)
        model = self.model
        baseline = model.decode_pixels(images, dotProductBackend='blocked', **options)
        with patch.object(model, '_decode_dot_product_blocks',
                          wraps=model._decode_dot_product_blocks) as fallback:
            result = model.decode_pixels(images, dotProductBackend='sparse', **options)
        self.assertEqual(fallback.called, not expectNative)
        for x, y in zip(baseline, result):
            if x is None:
                self.assertIsNone(y)
            else:
                self.assertEqual(x.dtype, y.dtype)
                np.testing.assert_array_equal(x.view('u4'), y.view('u4'))
        return result

    def test_unavailable_extension(self):
        images = self.rng.random((22, 7, 61), dtype=np.float32)
        with patch.object(decoding, '_sparse_decode', None):
            self.check_outputs(images, False)

    def test_unsupported_inputs_use_blocked(self):
        images = self.rng.random((22, 13, 49), dtype=np.float32)
        self.check_outputs(images[:, :, ::-1], False)
        self.check_outputs(images.astype(np.uint16), False)
        self.check_outputs(images, False, backgrounds=np.zeros(22, np.float32))
        self.check_outputs(images, False, decodeChunkSize=1)
        self.check_outputs(images, False, decodeChunkSize=13 * 49 - 1)
        self.book[3] = 1
        self.model = decoding.PixelBasedDecoder(Codebook(self.book))
        self.check_outputs(images, False)

    @unittest.skipUnless(hasattr(decoding._sparse_decode, 'match'), 'requires AVX-512 kernel')
    def test_optimize_first_iteration_scales(self):
        images = self.rng.random((22, 13, 49), dtype=np.float32)
        for scales in (np.ones(22, np.float32), np.linspace(.5, 2, 22, dtype=np.float32)):
            self.check_outputs(images, True, scaleFactors=scales, backgrounds=np.zeros(22))

    @unittest.skipUnless(hasattr(decoding._sparse_decode, 'match'), 'requires AVX-512 kernel')
    def test_masked_calibration_and_partial_tiles(self):
        images = self.rng.uniform(-3, 27, (22, 69, 143)).astype('f4')
        mask = self.rng.integers(-1, 3, size=images.shape[1:])
        for traces in (True, False):
            with self.subTest(traces=traces):
                result = self.check_outputs(
                    images, True, decodeMask=mask, magnitudeThreshold=60,
                    backgrounds=np.linspace(-2, 3, 22), scaleFactors=np.linspace(.5, 2, 22),
                    distanceThreshold=.8, accumulatePixelTraces=traces)
                self.assertTrue(np.any(result[0] >= 0))
                self.assertTrue(np.all(result[3][mask <= 0] == 2))
                self.assertEqual(result[2] is not None, traces)

    @unittest.skipUnless(hasattr(decoding._sparse_decode, 'match'), 'requires AVX-512 kernel')
    def test_ties_zero_norm_and_inclusive_cutoffs(self):
        images = np.zeros((22, 1, 65), np.float32)
        images[:, 0, 0] = self.book[0]
        images[:, 0, 1] = -self.book[0]
        labels, mag, _, dist = self.check_outputs(
            images, True, distanceThreshold=0, magnitudeThreshold=1)
        self.assertEqual(labels[0, 0], 0)
        self.assertEqual(dist[0, 0], 0)
        self.assertEqual(mag[0, 2], 1)
        self.assertEqual(labels[0, 2], -1)
        self.assertLess(dist[0, 2], 2)

    @unittest.skipUnless(hasattr(decoding._sparse_decode, 'match'), 'requires AVX-512 kernel')
    def test_invalid_buffers_and_indices(self):
        ext = decoding._sparse_decode
        x = np.zeros((22, 11), np.float32)
        ids, scores = np.empty(11, np.int32), np.empty(11, np.float32)
        for index in (-1, 22):
            with self.assertRaises(ValueError):
                ext.match(x, np.array([[0, 1, 2, index]], np.int32), ids, scores)
        with self.assertRaises(ValueError):
            ext.normalize(x, 1, np.ones(22), np.zeros(22), x.copy(), scores)
        with self.assertRaises(ValueError):
            ext.match(x, np.zeros((2, 4), np.int32), ids[:-1], scores)


if __name__ == '__main__':
    unittest.main()
