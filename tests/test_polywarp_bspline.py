"""FiducialPolynomialWarp3D bspline_correction (a smooth field across the
frame that changes with depth) and depth_fit 'pspline' (penalised spline
curves in depth instead of polynomials).

Synthetic bead stacks: the moving round's plane k+1 holds the fixed plane k
put through a known map whose in-plane part is a translation drifting with
depth plus a BEND -- a field that is not linear across the frame, so no
affine part can remove it -- that grows with depth. The task's own
measurement, fit, table, application and crop code run end to end; only the
dataset is a stand-in.

Run with `python -m unittest tests/test_polywarp_bspline.py`.
"""
import contextlib
import io
import unittest

import cv2
import numpy as np
import pandas as pd

from merlin.analysis import warp
from merlin.analysis.warp import FiducialPolynomialWarp3D, FieldTransform
from merlin.analysis.decode import compute_crop_bounds

SHAPE = (512, 512)
NPLANES = 14
Z = np.arange(NPLANES, dtype=float)
CX, CY = (SHAPE[1] - 1) / 2.0, (SHAPE[0] - 1) / 2.0
POINTS = np.array([[x, y] for x in (0, 128, 255.5, 384, 511)
                   for y in (0, 128, 255.5, 384, 511)], dtype=float)


def translation(z):
    return np.array([6.3 + 0.15 * z + 0.01 * z * z, -4.7 + 0.1 * z])


def bend(x, y, z, scale=1.0):
    """The field part of the truth: a bow (quadratic across the frame) and a
    twist, both growing with depth, up to ~1.5 px (times scale)."""
    u, v = (np.asarray(x) - CX) / CX, (np.asarray(y) - CY) / CY
    a = scale * (0.4 + 1.1 * z / (NPLANES - 1))
    return a * (v * v - 1.0 / 3.0), a * 0.8 * (u * u - 1.0 / 3.0) + 0.3 * a * u * v


def inverse_map(z, scale=1.0):
    """moving(q) = fixed(q - bend(q) - t): the (cols, rows) float32 maps."""
    rows, cols = np.mgrid[0:SHAPE[0], 0:SHAPE[1]].astype(np.float64)
    gx, gy = bend(cols, rows, z, scale)
    t = translation(z)
    return ((cols - gx - t[0]).astype(np.float32),
            (rows - gy - t[1]).astype(np.float32))


def truth(points, z, scale=1.0):
    """Where the content at reference p sits in the moving plane: T(p), the
    inverse of q -> q - bend(q) - t, by fixed-point iteration."""
    p = np.asarray(points, dtype=float)
    q = p.copy()
    for _ in range(30):
        gx, gy = bend(q[:, 0], q[:, 1], z, scale)
        q = p + np.column_stack([gx, gy]) + translation(z)
    return q


def beads(seed, n=1400):
    rng = np.random.default_rng(seed)
    image = np.zeros(SHAPE, np.float32)
    x = rng.integers(6, SHAPE[1] - 6, n)
    y = rng.integers(6, SHAPE[0] - 6, n)
    np.add.at(image, (y, x), rng.uniform(800, 3000, n))
    return cv2.GaussianBlur(image, (0, 0), 1.2) + 100


def moved(image, z, scale=1.0):
    cols, rows = inverse_map(z, scale)
    return cv2.remap(image, cols, rows, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=100)


class _Org:
    def __init__(self, channels=(0, 1)):
        self.channels = np.array(channels)

    def get_data_channels(self):
        return self.channels

    def get_fiducial3D_filename(self, dataChannel, fov):
        return str(dataChannel)

    def get_fiducial3D_stack_frame_indices(self, dataChannel):
        return np.arange(NPLANES)

    def get_fiducial3D_stack_frame_zPos(self, dataChannel):
        return Z

    def get_data_channel_color(self, dataChannel):
        return '650'

    def get_data_channel_index(self, name):
        return int(name)


class _DataSet:
    def __init__(self, fovs=(0,), scale=1.0):
        self.fovs = list(fovs)
        self.scale = scale
        self.fixed = [beads(10 + i) for i in range(NPLANES)]
        # axial offset of one plane: moving plane k+1 holds fixed plane k
        self.moving = [beads(999)] + [moved(self.fixed[k], Z[k], scale)
                                      for k in range(NPLANES - 1)]
        self.fixed2D = beads(5)
        self.moving2D = moved(self.fixed2D, 0.0, scale)
        self.saved = {}
        self.tasks = {}

    def get_data_organization(self):
        return _Org()

    def get_fovs(self):
        return self.fovs

    def get_fov_offset(self, fov):
        return (100.0 * fov, 0.0)

    def get_z_positions(self):
        return list(Z)

    def get_image_dimensions(self):
        return SHAPE

    def get_fiducial_image(self, dataChannel, fov):
        return self.fixed2D if dataChannel == 0 else self.moving2D

    def load_image(self, filename, frame):
        return (self.fixed if filename == '0' else self.moving)[int(frame)]

    def get_raw_image(self, dataChannel, fov, zPosition):
        stack = self.fixed if dataChannel == 0 else self.moving
        return stack[int(round(zPosition))].astype(np.uint16)

    def save_dataframe_to_csv(self, dataframe, resultName, analysisTask=None,
                              resultIndex=None, subdirectory=None, **kwargs):
        self.saved[resultName, resultIndex] = dataframe.to_csv(index=False)

    def load_dataframe_from_csv(self, resultName, analysisTask=None,
                                resultIndex=None, subdirectory=None, **kwargs):
        if (resultName, resultIndex) not in self.saved:
            raise FileNotFoundError(resultName)
        return pd.read_csv(io.StringIO(self.saved[resultName, resultIndex]),
                           **kwargs)

    def save_numpy_analysis_result(self, analysisResult, resultName,
                                   analysisName, resultIndex=None,
                                   subdirectory=None):
        self.saved[resultName, resultIndex] = np.array(analysisResult)

    def load_analysis_task(self, name):
        return self.tasks[name]


PARAMETERS = {
    'z_search_range': 2, 'z_sample_step': 1, 'xy_sample_step': 1,
    'z_polynomial_order': 0, 'xy_polynomial_order': 2,
    'minimum_overlap_pixels': 1000, 'edge_width_to_remove': 5,
    'rigid_search_bound': 50, 'z_min_good_samples': 3, 'z_min_score': 0.2,
    'affine_min_samples': 6, 'bspline_min_samples': 6,
    'bspline_polynomial_order': 1,
    'write_fiducial_images': False, 'write_aligned_images': False,
    'boundary_smooth': False}


_CACHE = {}


def run(fov=0, dataSet=None, scale=1.0, **extra):
    key = (fov, scale, tuple(sorted(extra.items())))
    if dataSet is None and key in _CACHE:
        return _CACHE[key]
    dataSet = dataSet if dataSet is not None else _DataSet(scale=scale)
    task = FiducialPolynomialWarp3D(dataSet, dict(PARAMETERS, **extra),
                                    'PolyWarp')
    dataSet.tasks['PolyWarp'] = task
    with contextlib.redirect_stdout(io.StringIO()):
        task._run_analysis(fov)
    _CACHE[key] = task
    return task


def mapping_error(task, zIndex, points=POINTS):
    """|fitted output->input map - truth| at points of plane zIndex."""
    fitted = task.get_transformation(0, 1, zIndex)
    return np.linalg.norm(fitted(points) - truth(points, Z[zIndex],
                                                 task.dataSet.scale), axis=1)


class BsplineRecoveryTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.on = run(bspline_correction=True)
        cls.affine = run(affine_correction=True)
        cls.off = run()

    def test_field_recovered(self):
        # over the whole frame, corners included, at every inner plane
        for zIndex in range(2, NPLANES - 2):
            error = mapping_error(self.on, zIndex)
            self.assertLess(error.max(), 0.3, (zIndex, error.round(2)))
        # a linear part cannot follow the bend
        deep = NPLANES - 3
        self.assertGreater(mapping_error(self.affine, deep).max(), 0.6)
        self.assertLess(mapping_error(self.on, deep).max(),
                        0.5 * mapping_error(self.affine, deep).max())

    def test_table_and_transform(self):
        table = self.on.get_transformation_table(0)
        count = (int(self.on.parameters['bspline_intervals']) + 3) ** 2
        for axis in ('x', 'y'):
            for k in range(count):
                self.assertIn('bspline_%s_%d' % (axis, k), table.columns)
        reference = table[table.dataChannel == 0]
        self.assertEqual(float(np.abs(reference.filter(
            like='bspline_x_').to_numpy()).max()), 0.0)
        t = self.on.get_transformation(0, 1, 5)
        self.assertIsInstance(t, FieldTransform)
        with self.assertRaises(AttributeError):
            t.params
        coeff = self.on.get_polynomial_coefficients(0)
        self.assertIn('bspline_x0_c1', coeff.columns)
        self.assertNotIn('bspline_x0_c2', coeff.columns)

    def test_status_and_samples(self):
        status = self.on.get_bspline_fit_status(0).set_index('dataChannel')
        self.assertEqual(status.loc[0, 'source'], 'reference')
        self.assertEqual(status.loc[1, 'source'], 'fit')
        self.assertGreater(status.loc[1, 'max_border_px'], 0.8)
        samples = self.on.get_bspline_samples(0)
        self.assertTrue(samples.ok.all())
        self.assertEqual(sorted(samples.dataChannel.unique()), [1])

    def test_off_writes_nothing_new(self):
        table = self.off.get_transformation_table(0)
        self.assertFalse(any('bspline' in c for c in table.columns))
        coeff = self.off.get_polynomial_coefficients(0)
        self.assertFalse(any('bspline' in c for c in coeff.columns))
        for name in ('bspline_fit_status', 'bspline_samples'):
            self.assertNotIn((name, 0), self.off.dataSet.saved)
        self.assertIsNone(self.off.get_crop_transformations(0))

    def test_z_unchanged_by_the_option(self):
        on = self.on.get_transformation_table(0)
        off = self.off.get_transformation_table(0)
        np.testing.assert_array_equal(on.z_offset, off.z_offset)

    def test_aligned_image_reproduces_reference(self):
        zIndex = NPLANES - 4
        reference = self.on.dataSet.fixed[zIndex].astype(np.uint16)
        inner = (slice(30, -30), slice(30, -30))

        def score(task):
            a = task.get_aligned_image(0, 1, zIndex).astype(float)[inner]
            b = reference[inner].astype(float)
            a, b = a - a.mean(), b - b.mean()
            return float(a.ravel() @ b.ravel()
                         / np.linalg.norm(a) / np.linalg.norm(b))

        self.assertGreater(score(self.on), 0.97)
        self.assertGreater(score(self.on), score(self.affine))

    def test_crop_bounds_cover_the_border(self):
        top, bottom, left, right = compute_crop_bounds(
            self.on.dataSet, 'PolyWarp', 0, 0, True)
        xs = np.arange(left, right)
        ys = np.arange(top, bottom)
        border = np.r_[np.column_stack([xs, np.full(len(xs), top)]),
                       np.column_stack([xs, np.full(len(xs), bottom - 1)]),
                       np.column_stack([np.full(len(ys), left), ys]),
                       np.column_stack([np.full(len(ys), right - 1), ys])]
        for t in self.on.get_transformation(0):
            mapped = t(border.astype(float))
            self.assertGreaterEqual(mapped.min(), -1e-6)
            self.assertLessEqual(mapped.max(), SHAPE[0] - 1 + 1e-6)

    def test_linear_field_is_the_affine_map(self):
        # cubic B-splines reproduce linear functions: coefficients at the
        # Greville abscissae give exactly the linear map
        intervals = 2
        count = intervals + 3
        knots = warp._uniform_knots(0.0, SHAPE[1] - 1.0, intervals)
        greville = np.array([knots[k + 1:k + 4].mean() for k in range(count)])
        gy, gx = np.meshgrid(greville, greville, indexing='ij')
        D = np.array([[2e-3, -1e-3], [1.5e-3, 3e-3]])
        cx = D[0, 0] * (gx - CX) + D[0, 1] * (gy - CY)
        cy = D[1, 0] * (gx - CX) + D[1, 1] * (gy - CY)
        field = FieldTransform(2.5, -1.25, cx.ravel(), cy.ravel(), intervals,
                               SHAPE[1], SHAPE[0])
        affine = FiducialPolynomialWarp3D._row_transform(dict(
            xshift=2.5, yshift=-1.25, affine_xx=1 + D[0, 0], affine_xy=D[0, 1],
            affine_yx=D[1, 0], affine_yy=1 + D[1, 1], affine_center_x=CX,
            affine_center_y=CY))
        np.testing.assert_allclose(field(POINTS), affine(POINTS), atol=1e-9)
        rows, cols = field.coordinate_map(SHAPE)
        expected = affine(np.column_stack([np.arange(SHAPE[1]),
                                           np.full(SHAPE[1], 7.0)]))
        np.testing.assert_allclose(cols[7], expected[:, 0], atol=1e-9)
        np.testing.assert_allclose(rows[7], expected[:, 1], atol=1e-9)

    def test_refused_combinations(self):
        with self.assertRaises(ValueError):
            FiducialPolynomialWarp3D(_DataSet(), dict(
                PARAMETERS, bspline_correction=True, affine_correction=True),
                'PolyWarp')
        with self.assertRaises(ValueError):
            FiducialPolynomialWarp3D(_DataSet(), dict(
                PARAMETERS, bspline_correction=True, rotation_task='RoundRot'),
                'PolyWarp')
        with self.assertRaises(ValueError):
            FiducialPolynomialWarp3D(_DataSet(), dict(
                PARAMETERS, depth_fit='cubic'), 'PolyWarp')


class SplineDepthTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # no bend: the depth curves alone must carry the drift
        cls.spline = run(depth_fit='pspline', scale=0.0)
        cls.both = run(depth_fit='pspline', bspline_correction=True)

    def test_shift_and_z_recovered(self):
        table = self.spline.get_transformation_table(0)
        rows = table[table.dataChannel == 1].set_index('zIndex')
        for zIndex in range(1, NPLANES - 1):
            error = mapping_error(self.spline, zIndex)
            self.assertLess(error.max(), 0.1, (zIndex, error.round(3)))
            self.assertAlmostEqual(rows.loc[zIndex, 'z_offset'], 1.0,
                                   delta=0.1)

    def test_spline_columns(self):
        coeff = self.spline.get_polynomial_coefficients(0)
        count = int(self.spline.parameters['depth_spline_intervals']) + 3
        for name in ('z', 'y', 'x'):
            self.assertIn('%s_s%d' % (name, count - 1), coeff.columns)
            self.assertNotIn('%s_c0' % name, coeff.columns)

    def test_field_with_spline_curves(self):
        for zIndex in range(2, NPLANES - 2):
            error = mapping_error(self.both, zIndex)
            self.assertLess(error.max(), 0.3, (zIndex, error.round(2)))
        coeff = self.both.get_polynomial_coefficients(0)
        self.assertIn('bspline_y3_s0', coeff.columns)

    def test_spline_fit_is_a_line_unless_needed(self):
        task = self.spline
        z = np.linspace(0, NPLANES - 1, 30)
        rng = np.random.default_rng(3)
        line = 0.4 + 0.05 * z
        values = line + rng.normal(0, 0.02, len(z))
        values[7] += 3.0                       # one failed sample
        curve, kept = task._robust_curvefit('z', z, values, 1)
        self.assertFalse(kept[7])
        np.testing.assert_allclose(task._curve_eval('z', curve, z), line,
                                   atol=0.03)
        # a constant curve is every coefficient equal to the constant
        np.testing.assert_allclose(
            task._curve_eval('z', task._curve_constant('z', 2.5, 1), z),
            2.5)

    def test_finalize_substitutes_spline_z(self):
        dataSet = _DataSet(fovs=(0, 1))
        params = dict(PARAMETERS, depth_fit='pspline',
                      z_neighbor_min_donors=1, z_neighbor_min_samples=3,
                      z_neighbor_rings_um=[150.0])
        task = FiducialPolynomialWarp3D(dataSet, params, 'PolyWarp')
        dataSet.tasks['PolyWarp'] = task
        measure = task._measure_z_offsets

        def failing(fov, dataChannel, *args, **kwargs):
            z, offset, score, ceiling = measure(fov, dataChannel, *args,
                                                **kwargs)
            if fov == 1 and dataChannel == 1:
                score = np.zeros_like(score)
            return z, offset, score, ceiling

        task._measure_z_offsets = failing
        with contextlib.redirect_stdout(io.StringIO()):
            task._run_analysis(0)
            task._run_analysis(1)
            before = task.get_transformation_table(1)
            self.assertTrue(np.all(before[before.dataChannel == 1]
                                   .z_offset == 0))
            task.finalize()
        after = task.get_transformation_table(1)
        donor = task.get_transformation_table(0)
        np.testing.assert_allclose(
            after[after.dataChannel == 1].z_offset.to_numpy(),
            donor[donor.dataChannel == 1].z_offset.to_numpy(), atol=1e-6)


class PerCurveDepthFitTests(unittest.TestCase):
    """z_depth_fit / xy_depth_fit / affine_depth_fit / bspline_depth_fit:
    each curve kind polynomial or spline on its own (absent = depth_fit)."""

    def test_overrides_equal_the_global_switch(self):
        both = run(depth_fit='pspline', bspline_correction=True)
        each = run(bspline_correction=True, z_depth_fit='pspline',
                   xy_depth_fit='pspline', affine_depth_fit='pspline',
                   bspline_depth_fit='pspline')
        pd.testing.assert_frame_equal(both.get_transformation_table(0),
                                      each.get_transformation_table(0))
        pd.testing.assert_frame_equal(both.get_polynomial_coefficients(0),
                                      each.get_polynomial_coefficients(0))

    def test_polynomial_overrides_equal_the_default(self):
        plain = run(bspline_correction=True)
        each = run(bspline_correction=True, depth_fit='pspline',
                   z_depth_fit='polynomial', xy_depth_fit='polynomial',
                   bspline_depth_fit='polynomial')
        pd.testing.assert_frame_equal(plain.get_transformation_table(0),
                                      each.get_transformation_table(0))

    def test_field_polynomial_z_spline(self):
        task = run(bspline_correction=True, z_depth_fit='pspline')
        coeff = task.get_polynomial_coefficients(0)
        self.assertIn('z_s0', coeff.columns)
        self.assertNotIn('z_c0', coeff.columns)
        for name in ('y', 'x', 'bspline_y3'):
            self.assertIn('%s_c0' % name, coeff.columns)
            self.assertNotIn('%s_s0' % name, coeff.columns)
        status = task.get_bspline_fit_status(0)
        self.assertTrue((status.depth_fit[status.fitted] == 'polynomial')
                        .all())
        for zIndex in range(2, NPLANES - 2):
            error = mapping_error(task, zIndex)
            self.assertLess(error.max(), 0.3, (zIndex, error.round(2)))

    def test_field_spline_rest_polynomial(self):
        task = run(bspline_correction=True, bspline_depth_fit='pspline')
        coeff = task.get_polynomial_coefficients(0)
        self.assertIn('bspline_y3_s0', coeff.columns)
        for name in ('z', 'y', 'x'):
            self.assertIn('%s_c0' % name, coeff.columns)
        status = task.get_bspline_fit_status(0)
        self.assertTrue((status.depth_fit[status.fitted] == 'pspline').all())
        for zIndex in range(2, NPLANES - 2):
            error = mapping_error(task, zIndex)
            self.assertLess(error.max(), 0.3, (zIndex, error.round(2)))

    def test_bad_override_refused(self):
        for kind in ('z', 'xy', 'affine', 'bspline'):
            with self.assertRaises(ValueError):
                FiducialPolynomialWarp3D(_DataSet(), dict(
                    PARAMETERS, **{'%s_depth_fit' % kind: 'cubic'}),
                    'PolyWarp')
        task = FiducialPolynomialWarp3D(_DataSet(), dict(PARAMETERS),
                                        'PolyWarp')
        self.assertNotIn('z_depth_fit', task.parameters)
        with self.assertRaises(ValueError):
            task._depth_fit_of('stretch')

    def test_finalize_substitutes_spline_z_only(self):
        dataSet = _DataSet(fovs=(0, 1))
        params = dict(PARAMETERS, z_depth_fit='pspline',
                      z_neighbor_min_donors=1, z_neighbor_min_samples=3,
                      z_neighbor_rings_um=[150.0])
        task = FiducialPolynomialWarp3D(dataSet, params, 'PolyWarp')
        dataSet.tasks['PolyWarp'] = task
        measure = task._measure_z_offsets

        def failing(fov, dataChannel, *args, **kwargs):
            z, offset, score, ceiling = measure(fov, dataChannel, *args,
                                                **kwargs)
            if fov == 1 and dataChannel == 1:
                score = np.zeros_like(score)
            return z, offset, score, ceiling

        task._measure_z_offsets = failing
        with contextlib.redirect_stdout(io.StringIO()):
            task._run_analysis(0)
            task._run_analysis(1)
            task.finalize()
        after = task.get_transformation_table(1)
        donor = task.get_transformation_table(0)
        np.testing.assert_allclose(
            after[after.dataChannel == 1].z_offset.to_numpy(),
            donor[donor.dataChannel == 1].z_offset.to_numpy(), atol=1e-6)
        coeff = task.get_polynomial_coefficients(1)
        self.assertIn('z_s0', coeff.columns)
        self.assertIn('y_c0', coeff.columns)


if __name__ == '__main__':
    unittest.main()
