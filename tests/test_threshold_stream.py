"""Compare the streamed adaptive histogram with the original DataFrame path."""
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

from merlin.analysis.filterbarcodes import (
    GenerateAdaptiveThreshold, _ThresholdProjection, _pooled_selector,
    _right_closed_bins)


class PooledSelectionTests(unittest.TestCase):
    def test_float_lookup_at_edges_and_in_every_prefix(self):
        edges = np.array([-100.125, -1., -1., -1.e-38, 0., .1, .25, 1., 2.8, 100.])
        rounded = edges.astype('f4')
        prefixes = np.arange(65536, dtype=np.uint32) << 16
        # Include both signs, subnormals, signed zeros, infinities and NaNs.
        values = np.concatenate([
            (prefixes | low).view('f4') for low in (0, 12345, 65535)] + [
            rounded, np.nextafter(rounded, np.float32(-np.inf)),
            np.nextafter(rounded, np.float32(np.inf))])
        with np.errstate(invalid='ignore'):
            for bins in (edges, rounded, edges[:0]):
                lookup = _right_closed_bins(bins)
                for data in (values, values[::3], edges):
                    np.testing.assert_array_equal(
                        lookup(data), np.searchsorted(bins, data, side='left'))

    def test_pooled_mask_matches_dataframe(self):
        # Repeated edges, equality with the cutoff, and values outside the
        # grid must follow the same rules as the reference digitize + clip.
        fractions = np.arange(36).reshape(4, 3, 3) % 5
        task = SimpleNamespace(
            parameters={}, get_blank_fraction_histogram=lambda: fractions,
            get_intensity_bins=lambda: np.array([0., 1., 2., 2., 4.]),
            get_distance_bins=lambda: np.array([0., .25, .5, 1.]),
            get_area_bins=lambda: np.array([1., 2., 5., 12.]))
        intensity, distance, area = np.meshgrid(
            [-1., 0., 1., 1.001, 2., 10., 100., 1000., np.inf, np.nan],
            [-1., 0., .25, .25001, .5, 1., np.inf, np.nan], [0, 1, 2, 4, 5, 65535])
        with np.errstate(divide='ignore', invalid='ignore'):
            for transform in ('linear', 'log10'):
                task.parameters['intensity_transform'] = transform
                select = _pooled_selector(task, 2.)
                for dtype in ('u2', 'i4', 'f8'):
                    frame = pd.DataFrame(dict(mean_intensity=intensity.ravel().astype('f4'),
                                              min_distance=distance.ravel().astype('f4'),
                                              area=area.ravel().astype(dtype)))
                    expected = GenerateAdaptiveThreshold.extract_barcodes_with_threshold(
                        task, 2., frame)
                    mask = select(*(frame[c].to_numpy() for c in frame))
                    pd.testing.assert_frame_equal(frame[mask], expected, check_exact=True)
        task.get_area_bins = lambda: np.array([12., 5., 2., 1.])
        self.assertIsNone(_pooled_selector(task, 2.))


class _Chunks:
    def __init__(self, frame):
        self.frame = frame
        self.reads = []

    def iter_barcode_columns(self, fov, columns):
        self.reads.append(fov)
        if fov == 0:
            return
        for start in range(0, len(self.frame), 3):
            yield {c: self.frame[c].to_numpy()[start:start + 3] for c in columns}


class ThresholdStreamTests(unittest.TestCase):
    codebook = SimpleNamespace(get_blank_indexes=lambda: [0, 2],
                               get_coding_indexes=lambda: [1, 3])

    def compare(self, transform, id_dtype, area_dtype, budget):
        # Unknown IDs set the range but contribute to neither histogram.
        frame = pd.DataFrame(dict(
            barcode_id=np.array([0, 1, 2, 0, 2, 1, 3, 3, 65535], id_dtype),
            mean_intensity=np.array([np.nan] * 3 + [0, 1, 10, 100, 10.01, 999], 'f4'),
            min_distance=np.array([0, .25, .5, .75, 1, -1, 1.5, np.nan, 0], 'f4'),
            area=np.array([1, 2, 5, 0, 3, 4, 2, 100, 1], area_dtype)))
        db = _Chunks(frame)
        distance = np.linspace(0, 1, 5)
        area = np.array([1, 2, 4, 6])
        intensity = np.arange(4) if transform == 'log10' else np.arange(0, 31, 10)
        p = _ThresholdProjection(self.codebook, distance, area, transform, 1)
        p.remaining = budget
        ref = SimpleNamespace(parameters={'intensity_transform': transform})
        blank = np.zeros((3, 4, 3))
        coding = np.zeros_like(blank)
        with np.errstate(divide='ignore', invalid='ignore'):
            self.assertEqual(p.sample_max(db, [1]), 999)
            p.accumulate(db, 1, intensity, blank, coding)
            self.assertEqual(db.reads, [1] if budget == 1024 else [1, 1])
            self.assertEqual(p.cache, {})
            # With known edges a newly completed field is read just once.
            p.accumulate(db, 2, intensity, blank, coding)
            self.assertEqual(db.reads.count(2), 1)
            for actual, ids in ((blank, [0, 2]), (coding, [1, 3])):
                expected = GenerateAdaptiveThreshold._extract_counts(
                    ref, frame[frame.barcode_id.isin(ids)], intensity, distance, area)
                np.testing.assert_array_equal(actual, 2 * expected)

    def test_transform_boundaries_and_cache_overflow(self):
        for transform in ('linear', 'log10'):
            for ids, area in [('u2', 'u2'), ('i4', 'i4')]:
                # 30 bytes accept the first chunk but not the whole field.
                for budget in (0, 30, 1024):
                    with self.subTest(transform=transform, ids=ids, budget=budget):
                        self.compare(transform, ids, area, budget)

    def test_empty_sample_and_large_joint_index(self):
        db = _Chunks(pd.DataFrame(dict(barcode_id=[3], mean_intensity=[9.],
                                      min_distance=[1.], area=[300])))
        p = _ThresholdProjection(self.codebook, np.linspace(0, 1, 257),
                                 np.arange(257), 'linear', 1)
        self.assertTrue(np.isnan(p.sample_max(db, [0, 1])))
        blank = np.zeros((1, 256, 256))
        coding = np.zeros_like(blank)
        for fov in [0, 1]:
            p.accumulate(db, fov, [0, 10], blank, coding)
        self.assertEqual(coding[0, -1, -1], 1)
        self.assertEqual(blank.sum() + coding.sum(), 1)
        self.assertEqual(db.reads, [0, 1])
