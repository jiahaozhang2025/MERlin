"""FiducialPolynomialWarp3D bspline_channels: the frame field on chosen
stacks only. A listed stack is fitted exactly as with the field on every
stack; an unlisted one is not measured and is registered exactly as without
bspline_correction (field zero, xy and z as with the option off).

Uses tests/test_polywarp_bspline.py's synthetic stacks (channel 0 the
reference, channel 1 a moving stack with a bend across the frame).

Run with `python -m unittest tests/test_polywarp_bspline_channels.py`.
"""
import os
import sys
import unittest

import numpy as np

from merlin.analysis.warp import FiducialPolynomialWarp3D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_polywarp_bspline import PARAMETERS, _DataSet, run  # noqa: E402


class BsplineChannelsTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # tuples: the shared run() cache keys on the options
        cls.all = run(bspline_correction=True)
        cls.off = run()
        cls.listed = run(bspline_correction=True, bspline_channels=(1,))
        cls.byName = run(bspline_correction=True, bspline_channels=('1',))
        cls.none = run(bspline_correction=True, bspline_channels=())
        cls.refOnly = run(bspline_correction=True, bspline_channels=(0,))

    def test_default_is_every_stack(self):
        self.assertIsNone(self.all.parameters['bspline_channels'])

    def test_listed_equals_every_stack(self):
        a = self.all.get_transformation_table(0)
        for task in (self.listed, self.byName):
            b = task.get_transformation_table(0)
            self.assertEqual(list(a.columns), list(b.columns))
            np.testing.assert_array_equal(a.to_numpy(), b.to_numpy())

    def test_unlisted_is_registered_as_without_the_field(self):
        off = self.off.get_transformation_table(0)
        for task in (self.none, self.refOnly):
            t = task.get_transformation_table(0)
            self.assertIn('bspline_x_0', t.columns)
            self.assertEqual(float(np.abs(t.filter(like='bspline_').drop(
                columns=['bspline_intervals', 'bspline_width',
                         'bspline_height']).to_numpy()).max()), 0.0)
            for column in ('xshift', 'yshift', 'z_offset', 'zPos_new'):
                np.testing.assert_array_equal(t[column], off[column], column)
            status = task.get_bspline_fit_status(0).set_index('dataChannel')
            self.assertEqual(status.loc[0, 'source'], 'reference')
            self.assertEqual(status.loc[1, 'source'], 'not_listed')
            self.assertIn('not in bspline_channels', status.loc[1, 'reason'])
            flags = task.dataSet.load_dataframe_from_csv(
                'fit_quality_flags', resultIndex=0)
            self.assertFalse(flags.reasons.astype(str).str.contains(
                'bspline').any())

    def test_validated(self):
        for bad in ('1', 1, [True], [1.5], {'a': 1}):
            with self.assertRaises(ValueError, msg=repr(bad)):
                FiducialPolynomialWarp3D(
                    _DataSet(), dict(PARAMETERS, bspline_correction=True,
                                     bspline_channels=bad), 'PolyWarp')


if __name__ == '__main__':
    unittest.main()
