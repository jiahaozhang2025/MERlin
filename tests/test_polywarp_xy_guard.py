"""FiducialPolynomialWarp3D xy_zero_lock_keep_px and xy_end_hold: the two
guards on a cubic xy curve.

xy_zero_lock_keep_px: the lock test (xy_reject_zero_lock) takes the rigid
offset for where the stack sits; a stack whose xy drifts by a few px over
depth can really pass within reach of zero, and its flagged samples there are
measurements. A flagged sample on the straight line between its nearest
unflagged neighbours (within the distance) is kept; a true lock reads ~0
while its neighbours sit where the stack is; a block of flags at an end of
the stack has nothing to compare with and stays dropped.

xy_end_hold: beyond the outermost kept samples a polynomial xy curve is a
straight line with the polynomial's value and slope there.

The end-to-end tests reuse tests/test_polywarp_zero_lock.py's synthetic
volumes (channels 1 and 2 lock in a block at the top of the stack).

Run with `python -m unittest tests/test_polywarp_xy_guard.py`.
"""
import os
import sys
import unittest

import numpy as np

from merlin.analysis.warp import FiducialPolynomialWarp3D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_polywarp_zero_lock import (  # noqa: E402
    PARAMETERS, _DataSet, run, table, xy_samples, COEFFICIENT_COLUMNS)


def task(**extra):
    return FiducialPolynomialWarp3D(
        _DataSet(), dict(PARAMETERS, xy_reject_zero_lock=True, **extra),
        'PolyWarp')


class KeepNearZeroLockTests(unittest.TestCase):

    def setUp(self):
        self.z = np.arange(0.0, 200.0, 3.0)
        # a drift through zero: y 2.5 -> -0.9, x 1.0 -> 0.4
        self.y = 2.5 - 0.017 * self.z
        self.x = 1.0 - 0.003 * self.z

    def test_off_by_default(self):
        t = task()
        self.assertEqual(t.parameters['xy_zero_lock_keep_px'], 0.0)
        lock = np.abs(self.y) < 1.0
        out, kept = t._keep_near_zero_locks(self.z, self.y, self.x, lock)
        np.testing.assert_array_equal(out, lock)
        self.assertFalse(kept.any())

    def test_drift_through_zero_kept_true_locks_dropped(self):
        t = task(xy_zero_lock_keep_px=1.0)
        y, x = self.y.copy(), self.x.copy()
        # flagged where the drift is within reach of zero (interior run)
        drift = (self.z > 100) & (self.z < 180)
        # true locks: read (0, 0) where the stack sits ~2.5 px away
        trueLock = (self.z > 5) & (self.z < 15)
        y[trueLock], x[trueLock] = 0.02, -0.01
        # an end block (bottom), on the line, but nothing below it
        endBlock = self.z > 190
        lock = drift | trueLock | endBlock
        out, kept = t._keep_near_zero_locks(self.z, y, x, lock)
        np.testing.assert_array_equal(kept, drift)
        np.testing.assert_array_equal(out, trueLock | endBlock)
        # a sample off the line by more than the distance stays a lock
        y2 = y.copy()
        i = np.flatnonzero(drift)[3]
        y2[i] += 1.2
        out2, kept2 = t._keep_near_zero_locks(self.z, y2, x, lock)
        self.assertTrue(out2[i])
        self.assertEqual(int(kept2.sum()), int(drift.sum()) - 1)

    def test_non_finite_and_unsorted(self):
        t = task(xy_zero_lock_keep_px=1.0)
        order = np.random.default_rng(3).permutation(len(self.z))
        z, y, x = self.z[order], self.y[order].copy(), self.x[order]
        lock = (z > 100) & (z < 180)
        y[np.flatnonzero(~lock)[:3]] = np.nan     # anchors that are NaN
        y[np.flatnonzero(lock)[0]] = np.nan        # a flagged NaN
        out, kept = t._keep_near_zero_locks(z, y, x, lock)
        nan = ~np.isfinite(y)
        np.testing.assert_array_equal(kept, lock & ~nan)
        np.testing.assert_array_equal(out, lock & nan)

    def test_validated(self):
        for bad in (-0.5, True, 'a', float('nan')):
            with self.assertRaises(ValueError, msg=repr(bad)):
                task(xy_zero_lock_keep_px=bad)
        for bad in (1, 'yes'):
            with self.assertRaises(ValueError, msg=repr(bad)):
                task(xy_end_hold=bad)


class EndHoldTests(unittest.TestCase):

    def setUp(self):
        self.z = np.arange(0.0, 100.0, 5.0)
        self.truth = 0.002 * (self.z - 20) ** 2 + 3.0

    def test_off_unchanged(self):
        off, on = task(), task(xy_end_hold=True)
        lock = self.z > 62.0
        y = np.where(lock, 0.0, self.truth)
        x = np.where(lock, 0.0, -self.truth)
        (fy, ky), (fx, kx), rigid = off._fit_xy_samples(
            self.z, y, x, lock, 5.0, -5.0, 3)
        (hy, hky), (hx, hkx), hrigid = on._fit_xy_samples(
            self.z, y, x, lock, 5.0, -5.0, 3)
        self.assertEqual(len(fy), 4)
        self.assertEqual(len(hy), 6)
        np.testing.assert_array_equal(hy[:4], fy)
        np.testing.assert_array_equal(hx[:4], fx)
        np.testing.assert_array_equal(hky, ky)
        last = self.z[~lock].max()
        self.assertEqual(tuple(hy[4:]), (0.0, last))
        self.assertEqual(tuple(hx[4:]), (0.0, last))
        # inside the kept range: the polynomial
        inside = np.linspace(0, last, 17)
        np.testing.assert_allclose(on._curve_eval('xy', hy, inside),
                                   np.polyval(fy, inside), rtol=0, atol=1e-12)
        # beyond: value + slope at the last kept sample
        beyond = np.array([last + 1.0, 95.0, 140.0])
        slope = np.polyval(np.polyder(fy), last)
        np.testing.assert_allclose(
            on._curve_eval('xy', hy, beyond),
            np.polyval(fy, last) + slope * (beyond - last), rtol=0,
            atol=1e-12)
        self.assertIsInstance(on._curve_eval('xy', hy, 95.0), float)
        # z_xy_refine's shift uses the held curve too
        self.assertEqual(on._sample_shift(5.0, -5.0, (hy, hx), 140.0),
                         (on._curve_eval('xy', hy, 140.0),
                          on._curve_eval('xy', hx, 140.0)))
        # other kinds are not held
        self.assertFalse(on._end_held('z'))
        self.assertEqual(len(on._curve_constant('z', 1.0, 1)), 2)

    def test_option_off_path_and_fallback(self):
        # xy_reject_zero_lock off: every sample fitted, still held
        on = FiducialPolynomialWarp3D(
            _DataSet(), dict(PARAMETERS, xy_end_hold=True), 'PolyWarp')
        (hy, _), (hx, _), _ = on._fit_xy_samples(
            self.z, self.truth, -self.truth, np.zeros(len(self.z), bool),
            5.0, -5.0, 3)
        self.assertEqual(tuple(hy[4:]), (0.0, 95.0))
        # too few left: the constant rigid offset, unbounded
        held = task(xy_end_hold=True)
        (cy, _), (cx, _), rigid = held._fit_xy_samples(
            self.z, self.truth, -self.truth, self.z > 15.0, 5.0, -5.0, 3)
        self.assertTrue(rigid)
        self.assertEqual(held._curve_eval('xy', cy, 1e3), 5.0)
        self.assertEqual(held._curve_eval('xy', cx, -1e3), -5.0)

    def test_columns_round_trip(self):
        on = task(xy_end_hold=True)
        (hy, _), _, _ = on._fit_xy_samples(
            self.z, self.truth, -self.truth, self.z > 62.0, 5.0, -5.0, 3)
        columns = on._curve_columns('xy', 'y', hy)
        self.assertEqual(sorted(columns), ['y_c0', 'y_c1', 'y_c2', 'y_c3',
                                           'y_hold_hi', 'y_hold_lo'])
        np.testing.assert_array_equal(
            on._curve_from_row('xy', columns, 'y', 3), hy)
        off = task()
        self.assertEqual(sorted(off._curve_columns('xy', 'y', hy[:4])),
                         ['y_c0', 'y_c1', 'y_c2', 'y_c3'])

    def test_spline_xy_not_held(self):
        on = task(xy_end_hold=True, depth_fit='pspline',
                  depth_spline_intervals=4)
        self.assertFalse(on._end_held('xy'))
        (sy, _), _, _ = on._fit_xy_samples(
            self.z, self.truth, -self.truth, self.z > 62.0, 5.0, -5.0, 3)
        self.assertEqual(len(sy), 7)


class EndToEndTests(unittest.TestCase):
    """The synthetic volumes of test_polywarp_zero_lock: channels 1 and 2
    lock in a block at the top of the stack (true locks: nothing above them
    to compare with), channel 3 sits near zero and is never flagged."""

    @classmethod
    def setUpClass(cls):
        cls.plain = run(True)
        cls.guarded = run(True, xy_zero_lock_keep_px=1.0, xy_end_hold=True)

    def test_top_block_still_dropped_and_held(self):
        coefficients = table(self.guarded, 'polynomial_coefficients')\
            .set_index('dataChannel')
        self.assertEqual(
            list(coefficients.reset_index().columns),
            COEFFICIENT_COLUMNS[:9] + ['y_hold_lo', 'y_hold_hi']
            + COEFFICIENT_COLUMNS[9:] + ['x_hold_lo', 'x_hold_hi'])
        t = table(self.guarded, 'transformation_table')
        for channel in (1, 2):
            plain = xy_samples(self.plain, channel)
            samples = xy_samples(self.guarded, channel)
            # the top block has nothing above it: nothing kept back
            np.testing.assert_array_equal(samples.zero_lock, plain.zero_lock)
            m = table(self.guarded, 'measurements')
            self.assertFalse(m.zero_lock_kept.any())
            row = coefficients.loc[channel]
            first = samples.zPos[samples.kept].min()
            self.assertEqual(row['y_hold_lo'], first)
            rows = t[t.dataChannel == channel]
            above = rows[rows.zPos < first]
            self.assertGreater(len(above), 0)
            c = [row['y_c%d' % k] for k in (3, 2, 1, 0)]
            slope = np.polyval(np.polyder(c), first)
            np.testing.assert_allclose(
                -above.yshift, np.polyval(c, first) + slope
                * (above.zPos - first), rtol=0, atol=1e-9)
        st = table(self.guarded, 'z_fit_status')
        self.assertIn('n_xy_zero_lock_kept', st.columns)
        self.assertEqual(int(st.n_xy_zero_lock_kept.sum()), 0)


if __name__ == '__main__':
    unittest.main()
