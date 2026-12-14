"""OptimizeIteration optimize_magnitude_threshold (2026-11).

Optimize never read 'magnitude_threshold' (a Decode setting); an Optimize block
that set it was silently ignored. optimize_magnitude_threshold is passed to the
optimize decode pass as decode_pixels' magnitudeThreshold. Default 1.0 =
decode_pixels' own default, so tasks without it decode exactly as before.

Run with `python -m unittest tests/test_optimize_magnitude.py`.
"""
import unittest
import warnings

from merlin.analysis.optimize import OptimizeIteration
from merlin.util import decoding


class _DataSet:
    def get_codebooks(self):
        return []

    def get_fovs(self):
        return [0, 1, 2]

    def get_z_positions(self):
        return [0.0, 1.0]


class OptimizeMagnitudeParameterTests(unittest.TestCase):

    def _init(self, **parameters):
        # run the real __init__ body after the base class, with a stand-in
        # base that only stores the parameters
        import merlin.analysis.decode as decode
        base = decode.BarcodeSavingParallelAnalysisTask.__init__

        def stand_in(self, dataSet, params=None, analysisName=None):
            self.parameters = dict(params or {})
            self.dataSet = dataSet
            self.analysisName = analysisName
        decode.BarcodeSavingParallelAnalysisTask.__init__ = stand_in
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                task = OptimizeIteration(_DataSet(), parameters, 'Opt1')
        finally:
            decode.BarcodeSavingParallelAnalysisTask.__init__ = base
        return task, caught

    def test_default_is_the_decoders_default(self):
        task, caught = self._init()
        self.assertEqual(task.parameters['optimize_magnitude_threshold'], 1.0)
        import inspect
        default = inspect.signature(
            decoding.PixelBasedDecoder.decode_pixels).parameters[
                'magnitudeThreshold'].default
        self.assertEqual(task.parameters['optimize_magnitude_threshold'],
                         default)
        self.assertFalse([w for w in caught if 'magnitude' in str(w.message)])

    def test_decode_key_warns_and_is_not_used(self):
        task, caught = self._init(magnitude_threshold=20)
        self.assertEqual(task.parameters['optimize_magnitude_threshold'], 1.0)
        self.assertTrue(any("'magnitude_threshold' is a Decode setting"
                            in str(w.message) for w in caught))

    def test_explicit_value_kept(self):
        task, _ = self._init(optimize_magnitude_threshold=20)
        self.assertEqual(task.parameters['optimize_magnitude_threshold'], 20)

    def test_bad_values_refused(self):
        for bad in (-1, True, 'twenty', float('nan')):
            with self.assertRaises(ValueError):
                self._init(optimize_magnitude_threshold=bad)

    def test_read_thread_count(self):
        self.assertEqual(self._init()[0].parameters['optimize_read_threads'], 0)
        self.assertEqual(self._init(optimize_read_threads=4)[0].parameters[
            'optimize_read_threads'], 4)
        for bad in (-1, True, '4', 2.5):
            with self.assertRaisesRegex(ValueError, 'optimize_read_threads'):
                self._init(optimize_read_threads=bad)


class DecodePassUsesItTests(unittest.TestCase):
    """The threshold reaches decode_pixels in both optimize classes: checked
    on the source, since a full optimize run needs a dataset."""

    def test_both_decode_calls_pass_it(self):
        import inspect
        import merlin.analysis.optimize as optimize
        source = inspect.getsource(optimize)
        calls = source.split('decoder.decode_pixels(')[1:]
        self.assertEqual(len(calls), 2)
        for call in calls:
            self.assertIn("optimize_magnitude_threshold", call[:1200])


if __name__ == '__main__':
    unittest.main()
