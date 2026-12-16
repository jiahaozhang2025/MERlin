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

    def test_sparse_plan_is_shared_by_bands_and_local_to_one_codebook(self):
        plan = self.model._sparse_plan
        self.assertIs(plan, self.model._sparse_plan)
        np.testing.assert_array_equal(plan, np.nonzero(self.book)[1].reshape(-1, 4))
        other = self.book.copy()
        other[0] = 0
        other[0, :3] = 1
        self.assertIsNone(decoding.PixelBasedDecoder(Codebook(other))._sparse_plan)
        self.assertIs(plan, self.model._sparse_plan)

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

    @unittest.skipUnless(hasattr(decoding._sparse_decode, 'normalize'), 'requires AVX-512 kernel')
    def test_reciprocal_guard_and_calibration_tails(self):
        # A bare reciprocal changes the float32 result for this halfway case.
        value, divisor = 1.015625, 1.0156193701862437
        self.assertNotEqual(np.float32(value / divisor), np.float32(value * (1.0 / divisor)))
        scales = np.array([divisor, 1., 2. ** 64, 2. ** -64, 2. ** 80, 2. ** -80, 0.93, 1.2])
        bg = np.array([0., 0., 0., 0., 0., 0., -0.32, 2. ** -300])
        for n in (7, 8, 15, 16, 255, 256, 513, 8192):
            with self.subTest(n=n):
                pixels = self.rng.uniform(-2, 2, (8, n + 7)).astype('f4')
                pixels[0, 3::3] = value
                pixels[2] *= np.float32(2. ** -70)
                pixels[3] *= np.float32(2. ** -64)
                pixels[5] *= np.float32(2. ** -80)
                pixels[:, 4] = 0
                traces = np.empty((8, n), 'f4')
                mag = np.empty(n, 'f4')
                decoding._sparse_decode.normalize(pixels, 3, scales, bg, traces, mag)
                expected = ((pixels[:, 3:3+n] - bg[:, None]) / scales[:, None]).astype('f4')
                norms = np.sqrt(np.sum(expected * expected, axis=0))
                norms[norms == 0] = 1
                expected /= norms
                np.testing.assert_array_equal(mag.view('u4'), norms.view('u4'))
                np.testing.assert_array_equal(traces.view('u4'), expected.view('u4'))

    @unittest.skipUnless(hasattr(decoding._sparse_decode, 'match'), 'requires AVX-512 kernel')
    def test_sparse_trace_plane_view(self):
        images = self.rng.random((22, 69, 143), dtype=np.float32)
        plane = np.full((22, 77, 143), -1., dtype='f4')
        view = plane[:, 3:72]
        expected = self.model.decode_pixels(images, lowPassSigma=0, dotProductBackend='blocked')
        actual = self.model.decode_pixels(images, lowPassSigma=0, dotProductBackend='sparse',
                                          _traceOutput=view)
        self.assertIs(actual[2], view)
        for a, b in zip(actual, expected):
            np.testing.assert_array_equal(a.view('u4'), b.view('u4'))
        np.testing.assert_array_equal(plane[:, :3], -1.)
        np.testing.assert_array_equal(plane[:, 72:], -1.)
        for invalid in (images, view[:, :, ::-1], plane, view.astype('f8')):
            with self.assertRaises(ValueError):
                self.model.decode_pixels(images, lowPassSigma=0, dotProductBackend='sparse',
                                         _traceOutput=invalid)

    def test_strip_fallback_replaces_partial_trace_writes(self):
        from types import SimpleNamespace
        from merlin.util import stripdecode
        images = self.rng.random((22, 65, 143), dtype=np.float32)
        task = SimpleNamespace(_highPassSigma=0, _lowPassSigma=0, _highPassClip=False)
        plans = [SimpleNamespace(image=x, read=lambda a, b, x=x: x[a:b]) for x in images]
        seen = []

        def band(data, rows, destination):
            # One active pixel forces the blocked fallback after normalization.
            mask = np.ones(data.shape[1:], dtype=bool)
            if rows.start == 32:
                mask.ravel()[1:] = False
            opts = dict(lowPassSigma=0, decodeMask=mask, decodeChunkSize=2048)
            reference = self.model.decode_pixels(data, dotProductBackend='blocked', **opts)
            result = self.model.decode_pixels(data, dotProductBackend='sparse',
                                              _traceOutput=destination, **opts)
            if result[2] is not destination:
                destination.fill(np.nan)
            seen.append(reference[2].copy())
            return result

        with patch.object(stripdecode, '_load_plans', return_value=plans):
            result, _ = stripdecode.decode_plane(task, 0, 0, None, None, 32, band,
                                                  direct_traces=True)
        expected = np.concatenate(seen, axis=1)
        np.testing.assert_array_equal(result[2].view('u4'), expected.view('u4'))

    def test_fused_without_native_extension_uses_blocked(self):
        images = self.rng.random((22, 3, 19), dtype=np.float32)
        opts = dict(lowPassSigma=0, magnitudeThreshold=0, distanceThreshold=.8)
        expected = self.model.decode_pixels(images, dotProductBackend='blocked', **opts)
        with patch.object(decoding, '_sparse_decode', None):
            actual = self.model.decode_pixels(images, dotProductBackend='fused', **opts)
        for a, b in zip(actual, expected):
            np.testing.assert_array_equal(a, b)

    @unittest.skipUnless(hasattr(decoding._sparse_decode, 'fused'), 'requires AVX-512 kernel')
    def test_fused_winner_first_with_strided_traces(self):
        # Use a different codebook width, a partial vector and a mask.
        bits = 13
        book = np.zeros((29, bits), np.int32)
        for row in book:
            row[self.rng.choice(bits, size=4, replace=False)] = 1
        model = decoding.PixelBasedDecoder(Codebook(book))
        x = self.rng.uniform(-2, 7, (bits, 3, 67)).astype('f4')
        bg = np.linspace(-1., 2., bits)
        scales = np.linspace(.4, 1.7, bits)
        mask = self.rng.integers(-1, 3, x.shape[1:])
        values = (x - bg.astype('f4')[:, None, None]) * (
            (1 / scales).astype('f4')[:, None, None])
        # Fused multiply-add rounds once at the end of each squared term.
        norm = np.zeros_like(x[0])
        for v in values:
            norm = (norm + v.astype('f8') ** 2).astype('f4')
        norm = np.sqrt(norm)
        a, b, c, d = values[model._sparse_plan.T]
        scores = (a + b) + (c + d)
        expected = np.argmax(scores, axis=0)
        distance = np.sqrt(np.maximum(0., 2. - scores.max(axis=0) / norm))
        inactive = (mask <= 0) | (norm < 10)
        expected[inactive | (distance > .85)] = -1
        distance[inactive] = 2
        self.assertTrue(np.any(expected >= 0))
        out = np.full((bits, 7, 67), -7., np.float32)
        for traces in (False, True):
            dest = out[:, 1:4] if traces else None
            result = model.decode_pixels(
                x, scales, bg, lowPassSigma=0, dotProductBackend='fused',
                magnitudeThreshold=10, distanceThreshold=.85, decodeMask=mask,
                accumulatePixelTraces=traces, _traceOutput=dest)
            self.assertNotIn('scale_normalize_seconds', model.last_decode_timings)
            np.testing.assert_array_equal(result[0], expected)
            np.testing.assert_array_equal(result[1], norm)
            np.testing.assert_array_equal(result[3], distance)
            self.assertIs(result[2], dest)
            if traces:
                np.testing.assert_array_equal(dest, values / norm)
                np.testing.assert_array_equal(out[:, 0], -7.)
                np.testing.assert_array_equal(out[:, 4:], -7.)

    @unittest.skipUnless(hasattr(decoding._sparse_decode, 'fused'), 'requires AVX-512 kernel')
    def test_fused_ties_zero_and_tail(self):
        for n in (2, 15, 16, 17, 63, 64, 65, 8193):
            x = np.zeros((22, 1, n), np.float32)
            x[:, 0, -1] = self.book[0]
            ids, mag, traces, distance = self.model.decode_pixels(
                x, lowPassSigma=0, dotProductBackend='fused',
                magnitudeThreshold=1., distanceThreshold=0.)
            self.assertEqual(ids[0, -1], 0)
            self.assertEqual(distance[0, -1], 0.)
            np.testing.assert_array_equal(mag[0, :-1], 1.)
            np.testing.assert_array_equal(ids[0, :-1], -1)
            np.testing.assert_array_equal(traces[:, 0, :-1], 0.)

    @unittest.skipUnless(hasattr(decoding._sparse_decode, 'fused'), 'requires AVX-512 kernel')
    def test_fused_invalid_plan_or_destination(self):
        x = np.zeros((22, 7), np.float32)
        args = [x, np.ones(22, 'f4'), np.zeros(22, 'f4'), self.model._sparse_plan.copy(),
                np.empty(7, 'i4'), np.empty(7, 'f4'), np.empty(7, 'f4')]
        for dest in (x[:, ::-1], x[:, :6], x.astype('f8')):
            with self.assertRaises(ValueError):
                decoding._sparse_decode.fused(*args, dest)
        for bad in (-1, 22):
            args[3][-1, 3] = bad
            with self.assertRaises(ValueError):
                decoding._sparse_decode.fused(*args, None)

    def test_fused_other_weights_fall_back(self):
        other = self.book.copy()
        other[0] = 0
        other[0, :3] = 1
        model = decoding.PixelBasedDecoder(Codebook(other))
        x = self.rng.random((22, 5, 33), dtype=np.float32)
        ref = model.decode_pixels(x, lowPassSigma=0, dotProductBackend='blocked')
        actual = model.decode_pixels(x, lowPassSigma=0, dotProductBackend='fused')
        for a, b in zip(actual, ref):
            np.testing.assert_array_equal(a, b)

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
