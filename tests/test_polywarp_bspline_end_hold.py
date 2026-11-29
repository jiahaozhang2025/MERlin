"""FiducialPolynomialWarp3D bspline_end_hold: the frame field held constant
beyond the depth range of its stack's good samples.

Without the option the field's coefficient curves run on across planes no
sample saw (a spline continues as a line); with it every coefficient keeps
its value at the outermost good sample depth. The curve helpers are checked
directly (polynomial and spline depth curves); the end-to-end test reuses
tests/test_polywarp_bspline.py's synthetic bead stacks.

Run with `python -m unittest tests/test_polywarp_bspline_end_hold.py`.
"""
import os
import sys
import unittest

import numpy as np

from merlin.analysis.warp import FiducialPolynomialWarp3D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_polywarp_bspline import (  # noqa: E402
    NPLANES, PARAMETERS, _DataSet, run)


def bare(**extra):
    return FiducialPolynomialWarp3D(
        _DataSet(), dict(PARAMETERS, bspline_correction=True, **extra),
        'PolyWarp')


class CurveTests(unittest.TestCase):

    def test_option_validated_and_off_by_default(self):
        for bad in (1, 'yes', None):
            with self.assertRaises(ValueError):
                bare(bspline_end_hold=bad)
        off = bare()
        self.assertFalse(off.parameters['bspline_end_hold'])
        self.assertFalse(off._end_held('bspline'))
        self.assertEqual(len(off._curve_zero('bspline', 1)), 2)

    def test_polynomial_curve_held_constant(self):
        on = bare(bspline_end_hold=True)
        curve = np.r_[0.5, 2.0, 3.0, 9.0]        # 0.5 z + 2, held on [3, 9]
        z = np.array([0.0, 3.0, 5.0, 9.0, 13.0])
        np.testing.assert_allclose(on._curve_eval('bspline', curve, z),
                                   [3.5, 3.5, 4.5, 6.5, 6.5])
        self.assertIsInstance(on._curve_eval('bspline', curve, 13.0), float)
        self.assertEqual(on._curve_eval('bspline', curve, 13.0), 6.5)
        zero = on._curve_zero('bspline', 1)
        self.assertEqual(len(zero), 4)
        self.assertEqual(on._curve_eval('bspline', zero, 1e3), 0.0)
        self.assertEqual(on._curve_eval('bspline',
                                        on._curve_constant('bspline', 2.0, 1),
                                        -1e3), 2.0)
        columns = on._curve_columns('bspline', 'bspline_x0', curve)
        self.assertEqual(columns, {'bspline_x0_c0': 2.0, 'bspline_x0_c1': 0.5,
                                   'bspline_x0_hold_lo': 3.0,
                                   'bspline_x0_hold_hi': 9.0})
        np.testing.assert_array_equal(
            on._curve_from_row('bspline', columns, 'bspline_x0', 1), curve)
        # the other curves are not held by this option
        self.assertFalse(on._end_held('z'))
        self.assertFalse(on._end_held('xy'))
        self.assertEqual(len(on._curve_zero('z', 1)), 2)

    def test_spline_curve_held_constant(self):
        on = bare(bspline_end_hold=True, bspline_depth_fit='pspline')
        off = bare(bspline_depth_fit='pspline')
        size = off._curve_size('bspline', 1)
        coefficients = np.random.default_rng(0).normal(size=size)
        held = np.r_[coefficients, 4.0, 8.0]
        z = np.linspace(0, NPLANES - 1, 27)
        np.testing.assert_allclose(
            on._curve_eval('bspline', held, z),
            off._curve_eval('bspline', coefficients, np.clip(z, 4.0, 8.0)),
            rtol=0, atol=1e-12)
        columns = on._curve_columns('bspline', 'bspline_y3', held)
        self.assertEqual(sorted(columns),
                         sorted(['bspline_y3_s%d' % k for k in range(size)]
                                + ['bspline_y3_hold_lo', 'bspline_y3_hold_hi']))
        np.testing.assert_array_equal(
            on._curve_from_row('bspline', columns, 'bspline_y3', 1), held)
        self.assertEqual(len(on._curve_zero('bspline', 1)), size + 2)


class EndToEndTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # samples on a sub-range of the planes, so the stack ends are beyond
        # the good samples
        cls.off = run(bspline_correction=True, z_sample_step=2)
        cls.on = run(bspline_correction=True, z_sample_step=2,
                     bspline_end_hold=True)

    def test_held_beyond_the_good_samples(self):
        status = self.on.get_bspline_fit_status(0).set_index('dataChannel')
        self.assertEqual(status.loc[1, 'source'], 'fit')
        lo, hi = status.loc[1, 'z_min_good_um'], status.loc[1, 'z_max_good_um']
        on = self.on.get_transformation_table(0)
        off = self.off.get_transformation_table(0)
        on, off = on[on.dataChannel == 1], off[off.dataChannel == 1]
        columns = [c for c in on.columns
                   if c.startswith('bspline_x_') or c.startswith('bspline_y_')]
        z = on.zPos.to_numpy()
        self.assertTrue((z > hi).any(), (lo, hi, z))
        inside = (z >= lo) & (z <= hi)
        np.testing.assert_allclose(on.loc[inside, columns].to_numpy(),
                                   off.loc[inside, columns].to_numpy(),
                                   rtol=0, atol=1e-9)
        at = {lo: on[z == lo][columns].to_numpy(),
              hi: on[z == hi][columns].to_numpy()}
        for zi, row in zip(z, on[columns].to_numpy()):
            if zi < lo:
                np.testing.assert_array_equal(row, at[lo][0])
            elif zi > hi:
                np.testing.assert_array_equal(row, at[hi][0])
        # unheld, the field changes past the last good sample
        beyond = off[z > hi][columns].to_numpy()
        self.assertGreater(np.abs(beyond - off[z == hi][columns].to_numpy()).max(),
                           0.0)
        # the coefficient table carries the held range
        coeff = self.on.get_polynomial_coefficients(0).set_index('dataChannel')
        self.assertEqual(coeff.loc[1, 'bspline_x0_hold_lo'], lo)
        self.assertEqual(coeff.loc[1, 'bspline_x0_hold_hi'], hi)
        self.assertTrue(np.isinf(coeff.loc[0, 'bspline_x0_hold_hi']))

    def test_z_and_crop_consistent(self):
        on = self.on.get_transformation_table(0)
        off = self.off.get_transformation_table(0)
        np.testing.assert_array_equal(on.z_offset, off.z_offset)
        self.assertEqual(len(self.on.get_crop_transformations(0)),
                         2 * len(on))


if __name__ == '__main__':
    unittest.main()
