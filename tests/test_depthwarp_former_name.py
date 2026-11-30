"""FiducialDepthWarp3D's former name, FiducialPolynomialWarp3D, and its former
module, merlin.analysis.warp, which existing analysis files and the task.json
of analyses run before the move carry: both still find the task, which
records itself under its own name and writes exactly the tables
FiducialDepthWarp3D writes.

Run with `python -m unittest tests/test_depthwarp_former_name.py`.
"""
import contextlib
import importlib
import io
import unittest

import numpy as np

from merlin.analysis import depth
try:
    from tests import test_polywarp_rigid_only_e2e as e2e
except ImportError:            # unittest discover tests
    import test_polywarp_rigid_only_e2e as e2e

PARAMETERS = {
    'rigid_only_channels': [2, 3], 'highpass_sigma': 3,
    'median_filter': False, 'write_aligned_images': False,
    'write_fiducial_images': False, 'z_search_range': 4, 'z_sample_step': 3,
    'xy_sample_step': 2, 'edge_width_to_remove': 10,
    'rigid_search_bound': 60, 'rigid_plane_search': 0,
    'z_neighbor_substitution': False}


def run(taskClass):
    dataSet = e2e._DataSet()
    task = taskClass(dataSet, dict(PARAMETERS), 'PolyWarp')
    with contextlib.redirect_stdout(io.StringIO()):
        task._run_analysis(0)
    return task, dataSet.saved


class FormerName(unittest.TestCase):

    def test_is_the_same_task(self):
        self.assertTrue(issubclass(depth.FiducialPolynomialWarp3D,
                                   depth.FiducialDepthWarp3D))

    def test_former_module_finds_the_tasks(self):
        # what DataSet.load_analysis_task does with an old task.json
        former = importlib.import_module('merlin.analysis.warp')
        for name in ('FiducialPolynomialWarp3D', 'FiducialDepthWarp3D',
                     'FiducialRoundRotation', 'FieldTransform'):
            self.assertIs(getattr(former, name), getattr(depth, name))
        with self.assertRaises(AttributeError):
            getattr(former, 'NoSuchTask')

    def test_records_its_own_name(self):
        task, _ = run(depth.FiducialPolynomialWarp3D)
        self.assertEqual(task.parameters['class'], 'FiducialPolynomialWarp3D')
        self.assertEqual(task.parameters['module'], 'merlin.analysis.depth')

    def test_writes_the_same_tables(self):
        _, former = run(depth.FiducialPolynomialWarp3D)
        _, current = run(depth.FiducialDepthWarp3D)
        self.assertEqual(sorted(former), sorted(current))
        for key in current:
            if isinstance(current[key], str):
                self.assertEqual(former[key], current[key], key)
            else:
                np.testing.assert_array_equal(former[key], current[key])


if __name__ == '__main__':
    unittest.main()
