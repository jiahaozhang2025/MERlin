"""Regression checks for shared 2D fiducial frames."""
import unittest
from unittest.mock import patch

import numpy as np
from scipy import fft
from skimage import registration

from merlin.analysis.warp import FiducialCorrelationWarp


class Fiducials:
    # Duplicate channels are non-adjacent. File or plane alone is ambiguous.
    keys = [('a', 0), ('a', 1), ('b', 1), ('a', 0), ('a', 1)]

    def __init__(self):
        self.reads = []
        rng = np.random.default_rng(25)
        self.image = rng.integers(0, 1000, (63, 76), dtype=np.uint16)

    def get_data_organization(self):
        return self

    def get_data_channels(self):
        return range(len(self.keys))

    def get_fiducial_filename(self, ch, fov):
        return self.keys[ch][0]

    def get_fiducial_frame_index(self, ch):
        return self.keys[ch][1]

    def get_fiducial_image(self, ch, fov):
        self.reads.append((ch, fov))
        file, plane = self.keys[ch]
        return np.roll(self.image, (plane * fov, 4 if file == 'b' else 0),
                       axis=(0, 1))


class TestFiducialReuse(unittest.TestCase):
    def test_matches_independent_correlations_and_resets_per_fov(self):
        ds = Fiducials()
        task = FiducialCorrelationWarp(ds)
        for fov in [2, 5]:
            fixed = task._filter(ds.get_fiducial_image(0, fov))
            expected = [registration.phase_cross_correlation(
                fixed, task._filter(ds.get_fiducial_image(ch, fov)),
                upsample_factor=100) for ch in ds.get_data_channels()]
            ds.reads.clear()
            with patch.object(fft, 'fftn', wraps=fft.fftn) as forward, \
                    patch.object(registration, 'phase_cross_correlation',
                                 wraps=registration.phase_cross_correlation) as align:
                channels, actual = task._find_2D_offsets(fov)
            self.assertEqual(channels, list(ds.get_data_channels()))
            self.assertEqual(ds.reads, [(0, fov), (1, fov), (2, fov)])
            self.assertEqual(forward.call_count, 3)
            self.assertEqual(align.call_count, 3)
            self.assertEqual(len(actual), len(expected))
            for got, ref in zip(actual, expected):
                np.testing.assert_array_equal(got[0], ref[0])
                self.assertEqual(got[1:], ref[1:])

    def test_window_centers_are_channel_specific(self):
        ds = Fiducials()
        task = FiducialCorrelationWarp(ds, {'search_window_px': 2})
        task._centers = {0: np.zeros(2), 3: np.array([9., 1.])}
        with patch('merlin.util.registration.windowed_phase_cross_correlation',
                   return_value=(task._centers[3], 0., 0.)) as window:
            _, results = task._find_2D_offsets(2)
        window.assert_called_once()
        self.assertFalse(task._windowInfo[0]['windowed'])
        self.assertTrue(task._windowInfo[3]['windowed'])
        np.testing.assert_array_equal(results[0][0], np.zeros(2))
        np.testing.assert_array_equal(results[3][0], task._centers[3])

    def test_3d_keeps_per_channel_registration(self):
        ds = Fiducials()
        task = FiducialCorrelationWarp(ds, {'register_3d': True})
        channels, _ = task._find_2D_offsets(2)
        self.assertEqual(ds.reads, [(ch, 2) for ch in [0] + channels])


if __name__ == '__main__':
    unittest.main()
