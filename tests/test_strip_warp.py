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
                    np.testing.assert_array_equal(actual, expected)

    def test_float_translation_preserves_zero_fill(self):
        source = -np.arange(16, dtype=np.float64).reshape(4, 4) - 1
        mapping = transform.SimilarityTransform(translation=(1.25, -0.2))
        expected = transform.warp(source, mapping, preserve_range=True)
        translation = stripdecode._Translation(source, mapping)
        np.testing.assert_array_equal(translation.read(1, 4), expected[1:4])

    def test_chromatic_affine_matches_stock(self):
        source = np.arange(63, dtype=np.uint16).reshape(7, 9)[:, ::-1] + 75
        mapping = transform.EuclideanTransform(rotation=0.025, translation=(1.2, -0.4))
        correction = aberration.RigidChromaticCorrector(
            {"ref": {"green": mapping}}, referenceColor="ref")
        actual = stripdecode._chromatic_frame(source, "green", correction)
        np.testing.assert_array_equal(actual, correction.transform_image(source, "green"))


if __name__ == "__main__":
    unittest.main()
