"""Check exact spot summaries, labels and table layout against NumPy."""
import unittest
from unittest.mock import patch

import numpy as np
from pandas.testing import assert_frame_equal

from merlin.util import decoding


class Aligner:
    def fov_coordinate_array_to_global(self, fov, zxy):
        return zxy.astype(np.float64) * [1.5, .108, -.108] + [0, fov, 19]


class GroupedSpotTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(718)
        self.decoder = object.__new__(decoding.PixelBasedDecoder)
        self.image = self.rng.integers(-1, 9, (57, 122), dtype=np.int32)

    def compare(self, image, bits=0, minimum=2, crop=0, offset=(0, 0),
                aligner=None, native=True, labels=True, traces=None):
        shape = image.shape
        if traces is None and bits:
            traces = self.rng.standard_normal((bits, *shape), dtype=np.float32)
        mag = self.rng.random(shape, dtype=np.float32)
        dist = self.rng.random(shape, dtype=np.float32)
        args = (image, mag, traces, dist, 17, crop, 4, aligner, minimum,
                labels, traces is not None, offset)
        extract = self.decoder.extract_barcodes_with_index
        expected = extract(*args)
        kernel = decoding._grouped_spot_statistics

        def checked(*a):
            result = kernel(*a)
            self.assertEqual(result is not None, native)
            return result

        with patch.object(decoding, '_grouped_spot_statistics', side_effect=checked) as call:
            actual = extract(*args, extractionBackend='grouped')
            call.assert_called_once()
        if labels:
            expected, old = expected
            actual, new = actual
            self.assertEqual(old.dtype, new.dtype)
            np.testing.assert_array_equal(new, old)
        assert_frame_equal(expected, actual, check_exact=True, check_index_type=True,
                           check_column_type=True)
        for col in expected.select_dtypes(include='floating'):
            self.assertEqual(expected[col].values.tobytes(), actual[col].values.tobytes())
        return actual

    def test_fallback_without_extension_or_contiguous_arrays(self):
        with patch.object(decoding, '_spot_groups', None):
            self.compare(self.image, 4, native=False)
        self.compare(self.image[:, ::-1], 3, native=False)
        self.compare(self.image.astype(np.int64), 2, native=False)

    def test_invalid_backend_and_missing_traces(self):
        args = (self.image, self.image.astype('f4'), None, self.image.astype('f4'), 1, 0, 0)
        with self.assertRaisesRegex(ValueError, 'extractionBackend'):
            self.decoder.extract_barcodes_with_index(*args, extractionBackend='invalid')
        with self.assertRaisesRegex(ValueError, 'pixelTraces'):
            self.decoder.extract_barcodes_with_index(
                *args, extractionBackend='grouped', extractIntensityTraces=True)

    @unittest.skipIf(decoding._spot_groups is None, 'requires native extension')
    def test_unequal_crop_with_offsets_and_global_alignment(self):
        for bits in (0, 1, 2, 4, 7, 8, 22):
            with self.subTest(bits=bits):
                result = self.compare(self.image, bits, crop=[3, 7, 4, 11],
                                      offset=(7, 33), aligner=Aligner(),
                                      labels=bits != 22)
                self.assertGreater(len(result), 0)

    @unittest.skipIf(decoding._spot_groups is None, 'requires native extension')
    def test_diagonals_discarded_ids_and_disjoint_spots(self):
        image = np.full((12, 16), -1, np.int32)
        image[0, 0] = 2
        image[1, 4] = image[2, 5] = image[3, 6] = 0
        image[3, 7] = image[4, 7] = 2
        image[6, 3] = 9
        image[8, 6:9] = 0
        result = self.compare(image, 5)
        self.assertEqual(result.unique_id.tolist(), [2, 3, 5])
        self.assertEqual(result.barcode_id.tolist(), [0, 2, 0])
        self.assertEqual(result.area.tolist(), [3, 2, 3])

    @unittest.skipIf(decoding._spot_groups is None, 'requires native extension')
    def test_empty_and_single_component(self):
        self.compare(np.full((9, 27), -1, np.int32), 22)
        self.compare(self.image, 4, minimum=self.image.size + 1)
        self.compare(np.zeros((130, 257), np.int32), 7)
        self.compare(self.image[:1], minimum=1)

    @unittest.skipIf(decoding._spot_groups is None, 'requires native extension')
    def test_trace_cancellation_uses_raster_order(self):
        image = np.zeros((1, 4), np.int32)
        values = np.tile(np.array([1e20, 1, -1e20, 2], np.float32), (5, 1, 1))
        frame = self.compare(image, traces=values)
        self.assertEqual(frame.intensity_4.item(), 0.5)

    @unittest.skipIf(decoding._spot_groups is None, 'requires native extension')
    def test_native_rejects_invalid_labels_and_shapes(self):
        img = self.image
        lab = np.zeros_like(img, dtype=np.int64)
        mag = img.astype(np.float32)
        for value in (-1, img.size + 1):
            lab[0, 0] = value
            with self.assertRaises(ValueError):
                decoding._spot_groups.aggregate(lab, img, mag, mag, None, 2)
        lab.fill(0)
        with self.assertRaises(ValueError):
            decoding._spot_groups.aggregate(lab, img, mag, mag[:-1], None, 2)
        with self.assertRaises(ValueError):
            decoding._spot_groups.aggregate(lab, img, mag, mag, None, 0)


if __name__ == '__main__':
    unittest.main()
