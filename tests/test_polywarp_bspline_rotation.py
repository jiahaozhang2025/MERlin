"""FiducialDepthWarp3D bspline_correction together with rotation_task: a
frame field (bend) measured on the planes turned back by the round angle,
then the angle, input = c + R(theta) (p - c + h(p)) + t(z).

Synthetic bead stacks as in tests/test_polywarp_bspline.py, except that the
moving round is also turned by a round angle (given by a stand-in for a
finalized FiducialRoundRotation task) about the frame centre: the content at
reference p sits in moving plane k+1 at T(p) = c + R(theta) (p - c + h(p))
+ t(z), h a bend growing with depth. The task's own measurement, fit, table,
application and crop code run end to end; only the dataset and the round
task are stand-ins.

Run with `python -m unittest tests/test_polywarp_bspline_rotation.py`.
"""
import contextlib
import io
import os
import sys
import unittest
from unittest import mock

import cv2
import numpy as np

import merlin.analysis.depth as depth
from merlin.analysis.depth import FiducialDepthWarp3D, FieldTransform
from merlin.analysis.decode import compute_crop_bounds

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_polywarp_bspline as base  # noqa: E402
from test_polywarp_bspline import (  # noqa: E402
    CX, CY, NPLANES, PARAMETERS, POINTS, SHAPE, Z, bend, beads, translation)

THETA = np.radians(0.5)  # ~3.2 px at the frame corners of 512 x 512
ROTATION = np.array([[np.cos(THETA), -np.sin(THETA)],
                     [np.sin(THETA), np.cos(THETA)]])
CENTRE = np.array([CX, CY])


def truth(points, z, theta=THETA):
    """T(p) = c + R(theta) (p - c + h(p)) + t(z)."""
    p = np.asarray(points, dtype=float)
    gx, gy = bend(p[:, 0], p[:, 1], z)
    rotation = np.array([[np.cos(theta), -np.sin(theta)],
                         [np.sin(theta), np.cos(theta)]])
    return CENTRE + (p - CENTRE + np.column_stack([gx, gy])) @ rotation.T \
        + translation(z)


def inverse_map(z):
    """moving(q) = fixed(T^-1(q)): u = R^-1 (q - t - c) = p - c + h(p), so
    p = c + u - h(p) by fixed-point iteration (h is ~1.5 px and smooth)."""
    rows, cols = np.mgrid[0:SHAPE[0], 0:SHAPE[1]].astype(np.float64)
    q = np.stack([cols.ravel(), rows.ravel()], axis=1)
    u = (q - translation(z) - CENTRE) @ ROTATION  # R^-1 = R^T
    p = CENTRE + u
    for _ in range(30):
        gx, gy = bend(p[:, 0], p[:, 1], z)
        p = CENTRE + u - np.column_stack([gx, gy])
    return (p[:, 0].reshape(SHAPE).astype(np.float32),
            p[:, 1].reshape(SHAPE).astype(np.float32))


def moved(image, z):
    cols, rows = inverse_map(z)
    return cv2.remap(image, cols, rows, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=100)


class _RoundTask:
    """Stands in for a finalized FiducialRoundRotation task."""

    def get_round_angles(self):
        return {0: 0.0, 1: float(THETA)}

    def get_fov_verdicts(self, fov):
        return {1: (float(THETA), False, '')}


class _DataSet(base._DataSet):
    def __init__(self):
        self.fovs = [0]
        self.scale = 1.0
        self.fixed = [beads(10 + i) for i in range(NPLANES)]
        # axial offset of one plane: moving plane k+1 holds fixed plane k
        self.moving = [beads(999)] + [moved(self.fixed[k], Z[k])
                                      for k in range(NPLANES - 1)]
        self.fixed2D = beads(5)
        self.moving2D = moved(self.fixed2D, 0.0)
        self.saved = {}
        self.tasks = {'RoundRot': _RoundTask()}


_CACHE = {}


def run(**extra):
    key = tuple(sorted(extra.items()))
    if key not in _CACHE:
        dataSet = _DataSet()
        task = FiducialDepthWarp3D(dataSet, dict(PARAMETERS, **extra),
                                   'PolyWarp')
        dataSet.tasks['PolyWarp'] = task
        with contextlib.redirect_stdout(io.StringIO()):
            task._run_analysis(0)
        _CACHE[key] = task
    return _CACHE[key]


def mapping_error(task, zIndex, theta=THETA, points=POINTS):
    fitted = task.get_transformation(0, 1, zIndex)
    return np.linalg.norm(fitted(points) - truth(points, Z[zIndex], theta),
                          axis=1)


class RotationFieldTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.both = run(bspline_correction=True, rotation_task='RoundRot')
        cls.angle = run(rotation_task='RoundRot')

    def test_map_recovered(self):
        # over the whole frame, corners included, at every inner plane
        for zIndex in range(2, NPLANES - 2):
            error = mapping_error(self.both, zIndex)
            self.assertLess(error.max(), 0.3, (zIndex, error.round(2)))
        # the round angle alone cannot follow the bend
        deep = NPLANES - 3
        self.assertGreater(mapping_error(self.angle, deep).max(), 0.6)
        self.assertLess(mapping_error(self.both, deep).max(),
                        0.5 * mapping_error(self.angle, deep).max())

    def test_angle_is_applied_not_dropped(self):
        table = self.both.get_transformation_table(0)
        rows = table[table.dataChannel == 1]
        np.testing.assert_allclose(rows.rotation_radians, THETA)
        np.testing.assert_allclose(rows.rotation_center_x, CX)
        np.testing.assert_allclose(rows.rotation_center_y, CY)
        self.assertIn('bspline_x_0', rows.columns)
        t = self.both.get_transformation(0, 1, 6)
        self.assertIsInstance(t, FieldTransform)
        self.assertAlmostEqual(t.theta, THETA)
        # the same row read without its angle is ~3 px off at the corners
        row = rows[rows.zIndex == 6].iloc[0].copy()
        row['rotation_radians'] = 0.0
        flat = FiducialDepthWarp3D._row_transform(row)
        corners = np.array([[0, 0], [511, 511]], dtype=float)
        self.assertGreater(np.linalg.norm(
            flat(corners) - truth(corners, Z[6]), axis=1).max(), 2.0)
        reference = table[table.dataChannel == 0]
        np.testing.assert_array_equal(reference.rotation_radians, 0.0)

    def test_status(self):
        status = self.both.get_bspline_fit_status(0).set_index('dataChannel')
        self.assertEqual(status.loc[0, 'source'], 'reference')
        self.assertEqual(status.loc[1, 'source'], 'fit')
        rotation = self.both.get_rotation_status(0).set_index('dataChannel')
        self.assertAlmostEqual(rotation.loc[1, 'rotation_radians'], THETA)

    def test_aligned_image_reproduces_reference(self):
        zIndex = NPLANES - 4
        reference = self.both.dataSet.fixed[zIndex].astype(np.uint16)
        inner = (slice(30, -30), slice(30, -30))

        def score(task):
            a = task.get_aligned_image(0, 1, zIndex).astype(float)[inner]
            b = reference[inner].astype(float)
            a, b = a - a.mean(), b - b.mean()
            return float(a.ravel() @ b.ravel()
                         / np.linalg.norm(a) / np.linalg.norm(b))

        self.assertGreater(score(self.both), 0.97)
        self.assertGreater(score(self.both), score(self.angle))

    def test_crop_bounds_cover_the_border(self):
        top, bottom, left, right = compute_crop_bounds(
            self.both.dataSet, 'PolyWarp', 0, 0, True)
        xs = np.arange(left, right)
        ys = np.arange(top, bottom)
        border = np.r_[np.column_stack([xs, np.full(len(xs), top)]),
                       np.column_stack([xs, np.full(len(xs), bottom - 1)]),
                       np.column_stack([np.full(len(ys), left), ys]),
                       np.column_stack([np.full(len(ys), right - 1), ys])]
        for t in self.both.get_transformation(0):
            mapped = t(border.astype(float))
            self.assertGreaterEqual(mapped.min(), -1e-6)
            self.assertLessEqual(mapped.max(), SHAPE[0] - 1 + 1e-6)

    def test_refused_with_a_depthwarp_that_drops_the_angle(self):
        class _OldFieldTransform:
            pass

        with mock.patch.object(depth, 'FieldTransform', _OldFieldTransform):
            with self.assertRaises(ValueError):
                FiducialDepthWarp3D(_DataSet(), dict(
                    PARAMETERS, bspline_correction=True,
                    rotation_task='RoundRot'), 'PolyWarp')
            # without the angle the old transform is fine
            FiducialDepthWarp3D(base._DataSet(), dict(
                PARAMETERS, bspline_correction=True), 'PolyWarp')


if __name__ == '__main__':
    unittest.main()
