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

    def test_chromatic_affine_matches_stock(self):
        source = np.arange(63, dtype=np.uint16).reshape(7, 9)[:, ::-1] + 75
        mapping = transform.EuclideanTransform(rotation=0.025, translation=(1.2, -0.4))
        correction = aberration.RigidChromaticCorrector(
            {"ref": {"green": mapping}}, referenceColor="ref")
        actual, extrema = stripdecode._chromatic_frame(source, "green", correction)
        np.testing.assert_array_equal(actual, correction.transform_image(source, "green"))


if __name__ == "__main__":
    unittest.main()
