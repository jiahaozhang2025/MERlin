"""Test native strip sampling against the full-frame registration path."""
import unittest

import numpy as np
from skimage import transform

from merlin.util import aberration, stripdecode


@unittest.skipIf(stripdecode._strip_warp is None, "requires the native strip extension")
class StripWarpTest(unittest.TestCase):
    def test_translation_has_full_image_coordinates_and_clipping(self):
        pixels = np.arange(63).reshape(7, 9) + 200
        for dtype in (np.uint16, np.float64):
            source = pixels.astype(dtype)[:, ::-1]
            for shift in ((0., 0.), (-0.3, 0.2), (1.4, -1.8), (-2., 0.5)):
                with self.subTest(dtype=dtype, shift=shift):
                    mapping = transform.SimilarityTransform(translation=shift)
                    expected = transform.warp(source, mapping, preserve_range=True).astype(dtype)
                    translation = stripdecode._Translation(source, mapping)
                    actual = np.concatenate([translation.read(first, min(first + 3, 7))
                                             for first in range(0, 7, 3)])
                    self.assertEqual(actual.dtype, np.float32)
                    np.testing.assert_array_equal(actual, expected.astype(np.float32))

    def test_float_translation_preserves_zero_fill(self):
        source = -np.arange(16, dtype=np.float64).reshape(4, 4) - 1
        mapping = transform.SimilarityTransform(translation=(1.25, -0.2))
        expected = transform.warp(source, mapping, preserve_range=True)
        translation = stripdecode._Translation(source, mapping)
        np.testing.assert_array_equal(translation.read(1, 4), expected[1:4].astype(np.float32))

    def test_translation_rounds_only_after_camera_conversion(self):
        rng = np.random.default_rng(4321)
        for dtype in (np.uint16, np.float64):
            source = rng.integers(0, 65536, (29, 103), dtype=np.uint16).astype(dtype)
            if dtype == np.float64:
                source += rng.random(source.shape)
            before = source.copy()
            for shift in ((0., 0.), (0., 1.), (1., 0.), (0.9999999999, 0.999999),
                          (-2.4, 1.25), (-0.000001, -1.2), (-130., 0.), (0., 45.)):
                with self.subTest(shift=shift, dtype=dtype):
                    mapping = transform.SimilarityTransform(translation=shift)
                    expected = transform.warp(source, mapping, preserve_range=True)
                    expected = expected.astype(dtype).astype(np.float32)
                    plan = stripdecode._Translation(source, mapping)
                    actual = np.vstack([plan.read(0, 8), plan.read(8, 29)])
                    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
                    plan.read(5, 6).fill(0)
                    np.testing.assert_array_equal(source, before)

    def test_affine_block_cache_and_fallback(self):
        rng = np.random.default_rng(7723)
        for shape in ((71, 131), (65, 128), (7, 32), (33, 31), (1, 77)):
            source = rng.integers(70, 65536, shape, dtype=np.uint16)[:, ::-1]
            for angle, offset in ((0., (0., 0.)), (0., (0.5, -0.5)),
                                  (0.0013, (-1.25, 0.25)), (-0.0007, (0.85, 0.99999)),
                                  (0.28, (-7.1, 2.3)), (0., (4., -1.))):
                with self.subTest(shape=shape, angle=angle, offset=offset):
                    mapping = transform.EuclideanTransform(rotation=angle, translation=offset)
                    correction = aberration.RigidChromaticCorrector(
                        {"ref": {"green": mapping}}, referenceColor="ref")
                    for image in (source, source[::-1]):
                        expected = correction.transform_image(image, "green")
                        actual, extrema = stripdecode._chromatic_frame(image, "green", correction)
                        self.assertEqual(extrema, (actual.min(), actual.max()))
                        np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))

    @staticmethod
    def _plans(image, affine, shift):
        correction = aberration.RigidChromaticCorrector(
            {"ref": {"green": affine}}, referenceColor="ref")
        mapping = transform.SimilarityTransform(translation=shift)
        args = image, "green", correction, mapping
        return (stripdecode._channel_plan(*args, stream=True),
                stripdecode._channel_plan(*args, stream=False))

    @unittest.skipUnless(hasattr(stripdecode._strip_warp, 'affine_strip'), 'requires affine strips')
    def test_single_pass_matches_composed_warp_and_preserves_default(self):
        rng = np.random.default_rng(743)
        affine = transform.SimilarityTransform(scale=.999, rotation=.003, translation=(.8, -.4))
        correction = aberration.RigidChromaticCorrector({'ref': {'green': affine}}, referenceColor='ref')
        for width, shift in ((31, (.5, -.25)), (96, (1.25, -.7)), (161, (-.12, .33))):
            image = rng.integers(50, 65536, (67, width), dtype=np.uint16)[:, ::-1]
            mapping = transform.SimilarityTransform(translation=shift)
            args = (image, 'green', correction, mapping)
            default = stripdecode._channel_plan(*args, stream=True)
            disabled = stripdecode._channel_plan(*args, stream=True, single_pass_warp=False)
            enabled = stripdecode._channel_plan(*args, stream=True, single_pass_warp=True)
            composed = transform.AffineTransform(matrix=affine.params @ mapping.params)
            expected = transform.warp(image, composed, preserve_range=True).astype('f4')
            actual = np.empty_like(expected)
            for start, stop in [(0, 32), (32, 64), (64, 67)]:
                enabled.read(start, stop, out=actual[start:stop])
            self.assertEqual(actual.tobytes(), expected.tobytes())
            original = default.read(0, 67)
            self.assertEqual(original.tobytes(), disabled.read(0, 67).tobytes())
            self.assertNotEqual(original.tobytes(), actual.tobytes())
            ref = stripdecode._channel_plan(image, 'ref', correction, mapping,
                                           stream=True, single_pass_warp=True)
            self.assertEqual(ref.read(0, 67).tobytes(),
                             stripdecode._Translation(image, mapping).read(0, 67).tobytes())

    @unittest.skipUnless(hasattr(stripdecode._strip_warp, 'affine_strip'), 'requires affine strips')
    def test_single_pass_clipping_uses_full_image_and_checks_bounds(self):
        source = np.full((35, 64), 100, dtype=np.uint16)
        for shift in ((.25, .25), (.25, 1.25), (99., 0.)):
            mapping = transform.SimilarityTransform(translation=shift)
            plan = stripdecode._SinglePassRows(source, np.eye(3), mapping)
            expected = transform.warp(source, mapping, preserve_range=True).astype('f4')
            self.assertEqual(plan.read(0, 9).tobytes(), expected[:9].tobytes())
        for start, end, size in ((-1, 8, 9), (0, 36, 36), (7, 7, 0), (0, 7, 6)):
            with self.assertRaises(ValueError):
                plan.read(start, end, out=np.zeros((size, 64), dtype='f4'))

    def test_single_pass_refuses_unsupported_corrected_inputs(self):
        from unittest.mock import patch
        mapping = transform.SimilarityTransform()
        image = np.ones((8, 8), dtype='u2')
        with patch.object(stripdecode, '_strip_warp', object()):
            with self.assertRaisesRegex(stripdecode.UnsupportedStripInput, 'Rebuild'):
                stripdecode._SinglePassRows(image, np.eye(3), mapping)
        if hasattr(stripdecode._strip_warp, 'affine_strip'):
            with self.assertRaisesRegex(stripdecode.UnsupportedStripInput, 'uint16'):
                stripdecode._SinglePassRows(image.astype('f4'), np.eye(3), mapping)
            with self.assertRaisesRegex(stripdecode.UnsupportedStripInput, 'translation'):
                stripdecode._SinglePassRows(image, np.eye(3), transform.SimilarityTransform(rotation=.1))

    def test_streamed_affine_preserves_both_interpolations(self):
        rng = np.random.default_rng(155)
        source = rng.integers(80, 65536, (67, 131), dtype=np.uint16)[::-1, ::-1]
        before = source.copy()
        affine = transform.SimilarityTransform(
            scale=0.991, rotation=0.0007, translation=(0.61, 0.24))
        for shift in ((0., 0.), (-1.13, 3.5), (1.25, -2.8), (0., 4.),
                      (-0.75, 0.001), (2., -0.9999999), (0., 85.), (-150., 1.)):
            with self.subTest(shift=shift):
                plan, full = self._plans(source, affine, shift)
                self.assertEqual(full.image.dtype, np.float64)
                for start, stop in ((11, 45), (0, 19), (40, 67), (66, 67), (1, 3)):
                    actual = plan.read(start, stop)
                    self.assertEqual(actual.dtype, np.float32)
                    self.assertEqual(actual.tobytes(), full.read(start, stop).tobytes())
                if hasattr(stripdecode._strip_warp, 'affine_translate'):
                    self.assertIsInstance(plan, stripdecode._AffineRows)
                    # Subpixel shifts can put edge samples below the strip's
                    # local minimum, requiring the global clipping bounds.
                    if shift == (0., 0.) or max(map(abs, shift)) >= 1:
                        self.assertIsNone(plan.full)
                    self.assertEqual(plan.scratch.size, 3 * source.shape[1])
        np.testing.assert_array_equal(source, before)

    def test_streamed_affine_resolves_ambiguous_clipping_once(self):
        source = np.full((37, 65), 100, dtype=np.uint16)
        # Fractional padding in either interpolation needs a global minimum.
        for offset, shift in (((0.25, 0.25), (0., 0.)), ((0., 0.), (0.25, 0.25)),
                              ((0.25, 1.25), (0., 0.))):
            with self.subTest(offset=offset, shift=shift):
                affine = transform.EuclideanTransform(translation=offset)
                plan, full = self._plans(source, affine, shift)
                self.assertEqual(plan.read(3, 17).tobytes(), full.read(3, 17).tobytes())
                if isinstance(plan, stripdecode._AffineRows):
                    self.assertIsNotNone(plan.full)
                    fallback = plan.full
                self.assertEqual(plan.read(14, 37).tobytes(), full.read(14, 37).tobytes())
                if isinstance(plan, stripdecode._AffineRows):
                    self.assertIs(plan.full, fallback)

    @unittest.skipUnless(hasattr(stripdecode._strip_warp, "affine_translate"),
                         "requires native affine streaming")
    def test_crop_checks_clipping_through_the_whole_filter_halo(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        source = np.full((64, 96), 100, dtype=np.uint16)
        task = SimpleNamespace(_highPassSigma=3, _lowPassSigma=1,
                               _highPassClip=True, _clipStage='lowpass')
        # Only column zero needs clipping. Its influence extends eight
        # columns through the two Gaussian filters (radii six and two).
        for left in (0, 8, 9, 15):
            with self.subTest(left=left):
                plan, full = self._plans(source, transform.EuclideanTransform(), (-0.5, 0.))
                crop = (2, 63, left, 93)
                with patch.object(stripdecode, '_load_plans', return_value=[plan]):
                    result, _ = stripdecode.decode_plane(
                        task, 0, 0, None, crop, 20, lambda band, rows: (band[0],))
                expected = stripdecode._filter_strip(task, full.read(0, 64))[2:63, left:93]
                self.assertEqual(result[0].tobytes(), expected.tobytes())
                self.assertEqual(plan.full is not None, left <= 8)

    def test_older_extension_uses_full_affine_frame(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        source = np.arange(89 * 32, dtype=np.uint16).reshape(89, 32)
        affine = transform.EuclideanTransform(translation=(1.25, -0.7))
        native = stripdecode._strip_warp
        old = SimpleNamespace(affine_u16=native.affine_u16, translate_strip=native.translate_strip)
        with patch.object(stripdecode, '_strip_warp', old):
            plan, full = self._plans(source, affine, (1.1, -0.2))
            self.assertIsInstance(plan, stripdecode._Translation)
            self.assertEqual(plan.read(7, 45).tobytes(), full.read(7, 45).tobytes())

    def test_affine_translate_rejects_invalid_buffers_and_indices(self):
        native = stripdecode._strip_warp
        if not hasattr(native, 'affine_translate'):
            return
        source = np.ones((9, 33), dtype=np.uint16)
        plan, _ = self._plans(source, transform.EuclideanTransform(), (0., 0.))
        out = np.full(source.shape, -1, dtype=np.float32)
        for index, value in ((0, source[:-1]), (3, 0), (7, plan.affine[-1][:-1]),
                             (8, np.full(33, 33, 'i4')), (12, np.full(9, -2, 'i4')),
                             (14, plan.scratch[:-1]), (15, out[:-1])):
            args = [source, *source.shape, 9, *plan.affine, *plan.x, *plan.y, plan.scratch, out]
            args[index] = value
            with self.assertRaises(ValueError):
                native.affine_translate(*args)
        np.testing.assert_array_equal(out, -1)

    def test_strip_filter_matches_preprocess(self):
        from merlin.analysis.preprocess import DeconvolutionPreprocess
        task = object.__new__(DeconvolutionPreprocess)
        task.parameters = {"lowpass_after_deconvolution": False, "decon_filter_size": 0}
        task._deconIterations = task._deconSigma = task._fftHighPassSigma = 0
        task._thresholdSubtractN, task._thresholdSubtractMode = 0, "none"
        image = np.random.default_rng(72).normal(1, 3, (69, 102)).astype(np.float32)
        for hp, lp in ((3, 1), (3, 0), (None, 1.5), (0, 0)):
            task._highPassSigma, task._lowPassSigma = hp, lp
            for clip, stage in ((True, "highpass"), (True, "lowpass"), (False, "highpass")):
                task._highPassClip, task._clipStage = clip, stage
                with self.subTest(hp=hp, lp=lp, clip=clip, stage=stage):
                    expected = task._preprocess_image(image)
                    actual = stripdecode._filter_strip(task, image.copy())
                    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))

    def test_strip_region_matches_full_filter_and_preserves_neighbors(self):
        from merlin.analysis.preprocess import DeconvolutionPreprocess
        task = object.__new__(DeconvolutionPreprocess)
        task.parameters = {"lowpass_after_deconvolution": True, "decon_filter_size": 0}
        task._deconIterations = task._deconSigma = task._fftHighPassSigma = 0
        task._thresholdSubtractN, task._thresholdSubtractMode = 0, "none"
        rng = np.random.default_rng(31)
        for shape in ((272, 3200), (145, 96), (13, 16), (12, 64), (31, 103)):
            image = rng.uniform(2000, 2100, shape).astype(np.float32)
            image[0, ::3] = 65535
            image[-1, 1::3] = 0
            region = (slice(2, -2), slice(3, -3))
            for hp, lp, clip, stage in ((3, 1, True, "lowpass"), (3, 0, True, "lowpass"),
                                         (3, 0, False, "highpass"), (3, 1, True, "highpass"),
                                         (1.5, 0, True, "lowpass")):
                task._highPassSigma, task._lowPassSigma = hp, lp
                task._highPassClip, task._clipStage = clip, stage
                with self.subTest(shape=shape, hp=hp, lp=lp, clip=clip, stage=stage):
                    expected = task._preprocess_image(image)[region]
                    target = np.full((3, *expected.shape), -1, dtype=np.float32)
                    stripdecode._filter_strip(task, image.copy(), region=region, out=target[1])
                    np.testing.assert_array_equal(target[1].view(np.uint32), expected.view(np.uint32))
                    self.assertTrue(np.all(target[[0, 2]] == -1))

    def test_highpass_kernel_fallback(self):
        self.assertIsNone(stripdecode._highpass13_weights(3200, False))
        self.assertIsNone(stripdecode._highpass13_weights(31, True))
        if hasattr(stripdecode._strip_warp, "highpass13"):
            kernel = np.ones(13, dtype=np.float32)
            with self.assertRaises(ValueError):
                stripdecode._strip_warp.highpass13(kernel, np.empty((17, 31), np.float32), 17, 31)

    def test_camera_orientation_and_translation_tails(self):
        rng = np.random.default_rng(519)
        for width in (1, 7, 8, 17, 32, 129, 3200):
            frame = rng.integers(1, 65536, (19, width), dtype=np.uint16)
            for pixels in (frame[:, ::-1], frame[::-1, ::-1], frame[:, ::2]):
                copy = stripdecode._camera_copy(pixels)
                np.testing.assert_array_equal(copy, pixels)
                self.assertTrue(copy.flags.c_contiguous)
                for shift in ((0.03, 0.), (-0.33, 2.93), (-1., -1.), (1.3, -0.07)):
                    mapping = transform.SimilarityTransform(translation=shift)
                    expected = transform.warp(pixels, mapping, preserve_range=True)
                    expected = expected.astype('u2').astype('f4')
                    plan = stripdecode._Translation(pixels, mapping)
                    actual = np.vstack([plan.read(0, 6), plan.read(6, 19)])
                    np.testing.assert_array_equal(actual, expected)

    def test_band_edges_and_short_last_row(self):
        from types import SimpleNamespace
        import cv2
        rng = np.random.default_rng(181)
        for h, w in ((13, 16), (23, 80), (42, 128), (49, 3200)):
            source = rng.uniform(0, 65535, (h, w)).astype('f4')
            source[0, :] = 0
            source[-1, -1] = 65535
            hp = source - cv2.GaussianBlur(source, (13, 13), 3, borderType=cv2.BORDER_REPLICATE)
            for low in (0, 1, 1.5):
                task = SimpleNamespace(_highPassSigma=3, _lowPassSigma=low,
                                       _highPassClip=True, _clipStage='lowpass')
                expected = hp
                if low:
                    size = int(2 * np.ceil(2 * low) + 1)
                    expected = cv2.GaussianBlur(hp, (size, size), low,
                                                borderType=cv2.BORDER_REPLICATE)
                expected = np.maximum(expected, 0)
                for region in ((slice(None), slice(None)), (slice(-2, None), slice(-1, None)),
                               (slice(0, 1), slice(3, w)), (slice(2, -1), slice(1, -2)),
                               (slice(None, None, 2), slice(None, None, 3))):
                    target = np.full((3, *expected[region].shape), -1, dtype='f4')
                    result = stripdecode._filter_strip(task, source.copy(), region=region,
                                                        out=target[1])
                    np.testing.assert_array_equal(result.view('u4'), expected[region].view('u4'))
                    self.assertTrue(np.all(target[[0, 2]] == -1))

    def test_gaussian_tiles_preserve_neighbors_and_crop_edges(self):
        from types import SimpleNamespace
        import cv2
        rng = np.random.default_rng(535)
        for width in (368, 384, 400, 752, 768, 784, 1152, 3200):
            # Offset the input and output to exercise unaligned camera buffers.
            source = rng.uniform(0, 512, 19 * width + 1).astype('f4')[1:].reshape(19, width)
            for x in (0, 380, 382, 383, 384, 385, 750, 752, 768, width - 1):
                if x < width:
                    source[::3, x] = 65535
            original = source.copy()
            high = source - cv2.GaussianBlur(source, (13, 13), 3, borderType=cv2.BORDER_REPLICATE)
            for low in (0, 1):
                task = SimpleNamespace(_highPassSigma=3, _lowPassSigma=low,
                                       _highPassClip=True, _clipStage='lowpass')
                expected = (cv2.GaussianBlur(high, (5, 5), 1, borderType=cv2.BORDER_REPLICATE)
                            if low else high)
                expected = np.maximum(expected, 0)
                for left, right in ((0, width), (3, width - 1), (99, width - 41),
                                    (width - 1, width), (381, 385), (382, 383), (383, 389)):
                    if right > width:
                        continue
                    with self.subTest(width=width, low=low, left=left, right=right):
                        region = (slice(1, 18), slice(left, right))
                        ref = expected[region]
                        guard = np.full(ref.size + 2, -1, dtype='f4')
                        out = guard[1:-1].reshape(ref.shape)
                        stripdecode._filter_strip(task, original.copy(), region=region, out=out)
                        self.assertEqual(out.tobytes(), ref.tobytes())
                        np.testing.assert_array_equal(guard[[0, -1]], -1)
                        # Check the native band directly when the local OpenCV
                        # arithmetic is compatible, including a shared buffer.
                        weights = stripdecode._highpass13_weights(width, cv2.useOptimized())
                        out.fill(-1)
                        if weights is not None and stripdecode._filter_band(
                                task, source, weights, region, out):
                            self.assertEqual(out.tobytes(), ref.tobytes())
                            self.assertEqual(source.tobytes(), original.tobytes())
                inplace = original.copy()
                stripdecode._filter_strip(task, inplace, region=(slice(None), slice(None)),
                                          out=inplace)
                self.assertEqual(inplace.tobytes(), expected.tobytes())

    def test_band_rejects_invalid_output_buffers(self):
        native = stripdecode._strip_warp
        if not hasattr(native, 'filter_band'):
            self.assertFalse(stripdecode._filter_band(None, None, None, None, None))
            return
        weights = np.ones(13, dtype='f4')
        image = np.ones((19, 32), dtype='f4')
        out = np.zeros((2, 5), dtype='f4')
        for y, x in ((-1, 0), (0, -1), (18, 0), (0, 28)):
            with self.assertRaises(ValueError):
                native.filter_band(weights, image, *image.shape, None, out, y, x, *out.shape)
        for low, dst in ((weights, out), (None, out[:, :1].copy())):
            with self.assertRaises(ValueError):
                native.filter_band(weights, image, *image.shape, low, dst, 0, 0, *out.shape)
        np.testing.assert_array_equal(out, 0)

    def test_filter_overlap_reads_each_translated_row_once(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        rng = np.random.default_rng(91)
        pixels = rng.integers(0, 65536, (81, 113), dtype=np.uint16)
        mapping = transform.SimilarityTransform(translation=(0.25, -2.8))
        affine = transform.SimilarityTransform(scale=0.999, translation=(0.6, 0.2))
        for low, crop in [(1, None), (0, (2, 79, 1, 112)), (1, (11, 63, 13, 97))]:
            with self.subTest(low=low, crop=crop):
                task = SimpleNamespace(_highPassSigma=3, _lowPassSigma=low,
                                       _highPassClip=True, _clipStage='lowpass')
                streamed, full = self._plans(pixels, affine, (-1.1, 0.2))
                shifted = stripdecode._Translation(pixels[:, ::-1], mapping)
                identity = stripdecode._Translation(pixels, transform.SimilarityTransform())
                plans = [streamed, shifted, identity]
                top, bottom, left, right = crop or (0, 81, 0, 113)
                expected = np.stack([stripdecode._filter_strip(task, p.read(0, 81))
                                     for p in (full, shifted, identity)])[:, top:bottom, left:right]
                reads = [[] for _ in plans]
                for plan, calls in zip(plans, reads):
                    original = plan.read

                    def record(a, b, read=original, rows=calls, **kw):
                        rows.extend(range(a, b))
                        return read(a, b, **kw)

                    plan.read = record
                # Width 113 forces the in-place OpenCV high-pass path.
                # The 81st row of the uncropped image is already in the halo.
                with patch.object(stripdecode, '_load_plans', return_value=plans):
                    result, _ = stripdecode.decode_plane(
                        task, 0, 0, None, crop, 20, lambda band, rows: (band,))
                np.testing.assert_array_equal(result[0].view('u4'), expected.view('u4'))
                radius = 6 + 2 * low
                needed = range(max(0, top - radius), min(81, bottom + radius))
                for calls in reads:
                    self.assertEqual(calls, list(needed))

    def test_reusable_bands_are_copied_before_next_strip(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        org = SimpleNamespace(get_data_channel_for_bit=lambda bit: bit,
                              get_data_channel_color=lambda bit: 'ref')
        book = SimpleNamespace(get_bit_names=lambda: [2, 1])
        frames = {bit: np.arange(35 * 20, dtype='u2').reshape(35, 20) * bit
                  for bit in book.get_bit_names()}
        ds = SimpleNamespace(z_index_to_position=lambda z: z,
                             get_data_organization=lambda: org,
                             get_raw_image=lambda bit, fov, z: frames[bit])
        from unittest.mock import Mock
        warp = SimpleNamespace(get_transformation=Mock(return_value=[
            None, transform.SimilarityTransform(), transform.SimilarityTransform(translation=(1, 0))]))
        task = SimpleNamespace(get_codebook=lambda: book, dataSet=ds, warpTask=warp,
                               _highPassSigma=0, _lowPassSigma=0, _highPassClip=False)
        sizes = []

        def receive(band, rows):
            self.assertTrue(band.flags.c_contiguous)
            sizes.append(band.shape[1])
            return band, band[0], None

        with patch.object(stripdecode, '_check_preprocess'):
            result, _ = stripdecode.decode_plane(task, 1, 0, None, (1, 34, 3, 15), 16, receive)
        warp.get_transformation.assert_called_once_with(1)
        expected = np.stack([frames[2][1:34, 4:16], frames[1][1:34, 3:15]])
        self.assertEqual(sizes, [16, 16, 1])
        np.testing.assert_array_equal(result[0], expected)
        np.testing.assert_array_equal(result[1], expected[0])
        self.assertIsNone(result[2])

    def test_chromatic_affine_matches_stock(self):
        source = np.arange(63, dtype=np.uint16).reshape(7, 9)[:, ::-1] + 75
        mapping = transform.EuclideanTransform(rotation=0.025, translation=(1.2, -0.4))
        correction = aberration.RigidChromaticCorrector(
            {"ref": {"green": mapping}}, referenceColor="ref")
        actual, extrema = stripdecode._chromatic_frame(source, "green", correction)
        np.testing.assert_array_equal(actual, correction.transform_image(source, "green"))


if __name__ == "__main__":
    unittest.main()
