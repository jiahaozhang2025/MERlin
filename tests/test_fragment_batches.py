"""Process reuse, per-fragment completion and generated workflow rules."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock

from merlin.analysis.testtask import SimpleAnalysisTask, SimpleParallelAnalysisTask
from merlin.core import dataset, executor
from merlin.merlin import _parse_fragment_index
from merlin.util.snakewriter import SnakefileGenerator, SnakemakeRule


class TestFragmentBatches(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / 'data' / 'tiny').mkdir(parents=True)
        self.ds = dataset.DataSet('tiny', dataHome=str(self.root / 'data'),
                                  analysisHome=str(self.root / 'analysis'))
        self.task = SimpleParallelAnalysisTask(self.ds, {}, 'Fields')

    def test_default_is_one_job_per_fragment(self):
        rule = SnakemakeRule(self.task).as_string()
        self.assertIn(' -i {wildcards.i} ', rule)
        self.assertIn('Fields_{i}.done', rule)
        self.assertNotIn('batch_', rule)

    def test_ranges_cover_every_fragment_once(self):
        for size in (2, 3, 5, 9):
            with self.subTest(size=size):
                rule = SnakemakeRule(self.task, fragment_batch_size=size)
                seen = []
                for name, outputs, selection in rule._jobs():
                    indices = _parse_fragment_index(selection)
                    self.assertIn('Fields_{g}.done', outputs)
                    self.assertIn(f'range({indices[0]}, {indices[-1] + 1})', outputs)
                    self.assertIn(f' -i {selection} ', rule.as_string())
                    self.assertLessEqual(len(indices), size)
                    seen.extend(indices)
                self.assertEqual(seen, list(range(self.task.fragment_count())))
                self.assertEqual(rule.as_string().count('--check-done'), 1)

    def test_invalid_size(self):
        for bad in (True, False, 0, -2, 1.5, '4', None):
            with self.assertRaises(ValueError):
                SnakemakeRule(self.task, fragment_batch_size=bad)
        with self.assertRaises(ValueError):
            SnakemakeRule(SimpleAnalysisTask(self.ds), fragment_batch_size=2)

    def test_retry_only_runs_missing_fragments(self):
        run = executor.LocalExecutor().run
        self.task._run_analysis = Mock()
        for index in _parse_fragment_index('0,1,1,3'):
            run(self.task, index)
        for index in _parse_fragment_index('0-4'):
            run(self.task, index)
        self.assertEqual([c.args[0] for c in self.task._run_analysis.call_args_list],
                         [0, 1, 3, 2, 4])
        self.assertTrue(self.task.is_complete())
        # Simulate a lost fragment with a stale task-wide marker. Clear the
        # heartbeat too so this doesn't look like a currently running job.
        self.ds._reset_analysis_event(self.task, 'run', 2)
        self.ds._reset_analysis_event(self.task, 'done', 2)
        run(self.task, 2)
        self.assertEqual(self.task._run_analysis.call_count, 6)
        run(self.task, 2, rerunCompleted=True)
        self.assertEqual(self.task._run_analysis.call_count, 7)

    def test_generate_task_graph(self):
        params = {'analysis_tasks': [
            dict(module='merlin.analysis.testtask', task='SimpleAnalysisTask',
                 analysis_name='Before'),
            dict(module='merlin.analysis.testtask', task='SimpleParallelAnalysisTask',
                 analysis_name='Fields', fragment_batch_size=2,
                 parameters={'dependencies': ['Before']}),
            dict(module='merlin.analysis.testtask', task='SimpleAnalysisTask',
                 analysis_name='After', parameters={'dependencies': ['Fields']})]}
        workflow = SnakefileGenerator(params, self.ds, sys.executable).generate_workflow()
        text = Path(workflow).read_text()
        self.assertEqual(text.count('rule Fields_batch_'), 3)
        self.assertEqual(text.count('Before.done'), 4)
        self.assertIn('rule FieldsDone:', text)
        self.assertIn('Fields.done', text.split('rule After:')[1])
        self.assertIn(' -i 4 tiny', text)
        self.assertNotIn('fragment_batch_size',
                         self.ds.load_analysis_task('Fields').parameters)

    def _preprocess(self, **options):
        from merlin.analysis.preprocess import DeconvolutionPreprocess
        self.ds.get_fovs = Mock(return_value=list(range(12)))
        SimpleAnalysisTask(self.ds, {}, 'Warp').save()
        params = dict(warp_task='Warp', save_pixel_histogram=False,
                      write_preprocessed_images=True,
                      write_preprocessed_fovs=[9, 4, 5, 5, -1, 14],
                      write_preprocessed_z=[1])
        params.update(options)
        return DeconvolutionPreprocess(self.ds, params, 'Prepare')

    def test_standard_task_defaults_and_explicit_override(self):
        from merlin.analysis.decode import Decode
        from merlin.analysis.filterbarcodes import AdaptiveFilterBarcodes
        from merlin.analysis.preprocess import DeconvolutionPreprocess
        from merlin.analysis.warp import FiducialCorrelationWarp
        for cls in [FiducialCorrelationWarp, DeconvolutionPreprocess, Decode,
                    AdaptiveFilterBarcodes]:
            self.assertEqual(cls.default_fragment_batch_size, 4)
        prep = self._preprocess(save_pixel_histogram=True)
        self.assertEqual([s for _, _, s in SnakemakeRule(prep)._jobs()],
                         ['0-3', '4-7', '8-11'])
        self.assertIn(' -i {wildcards.i} ',
                      SnakemakeRule(prep, fragment_batch_size=1).as_string())
        self.assertNotIn('fragment_batch_size', prep.parameters)

    def test_sparse_outputs_and_completion_use_original_indices(self):
        task = self._preprocess()
        self.assertEqual(task.fragment_count(), 12)
        self.assertEqual(list(task.required_fragments()), [4, 5, 9])
        rule = SnakemakeRule(task)
        self.assertIn(' -i 4,5,9 tiny', rule.as_string())
        self.assertEqual(rule.as_string().count('g=[4, 5, 9]'), 2)
        self.assertEqual([s for _, _, s in
                          SnakemakeRule(task, fragment_batch_size=2)._jobs()],
                         ['4-5', '9'])
        self.assertIn('g=[4, 5, 9]', SnakemakeRule(
            task, fragment_batch_size=1).full_output())
        task._run_analysis = Mock()
        run = executor.LocalExecutor().run
        run(task, 4)
        run(task, 9)
        self.assertFalse(task.is_complete())
        for i in (4, 5, 9):
            run(task, i)
        self.assertTrue(task.is_complete())
        self.assertTrue(self.ds.check_analysis_done(task))
        self.assertFalse(self.ds.check_analysis_done(task, 0))
        self.assertEqual([c.args[0] for c in task._run_analysis.call_args_list],
                         [4, 9, 5])

    def test_run_all_does_no_placeholder_work(self):
        task = self._preprocess()
        task._run_analysis = Mock()
        task.run()
        self.assertEqual([c.args[0] for c in task._run_analysis.call_args_list],
                         [4, 5, 9])
        self.assertTrue(task.is_complete())

    def test_no_image_or_histogram_retains_dependencies(self):
        prep = self._preprocess(write_preprocessed_images=False)
        self.assertEqual(list(prep.required_fragments()), [])
        self.assertEqual(SnakemakeRule(prep).as_string(), '')
        self.assertIn('Warp.done', SnakemakeRule(prep).full_output())
        prep.save()
        consumer = SimpleAnalysisTask(
            self.ds, {'dependencies': ['Prepare', 'Warp']}, 'Consumer')
        generated = SnakemakeRule(consumer).as_string()
        self.assertNotIn('Prepare.done', generated)
        self.assertEqual(generated.count('Warp.done'), 1)
        self.assertTrue(prep.is_complete())
        self.assertFalse(self.ds.check_analysis_done(prep, 0))
        prep.parameters['write_preprocessed_images'] = True
        prep.parameters['write_preprocessed_fovs'] = []
        self.assertEqual(SnakemakeRule(prep).as_string(), '')

    def test_histograms_require_every_field_even_without_images(self):
        task = self._preprocess(save_pixel_histogram=True,
                                write_preprocessed_images=False)
        self.assertEqual(list(task.required_fragments()), list(range(12)))
        task._run_analysis = Mock()
        task.run()
        self.assertEqual(task._run_analysis.call_count, 12)
        self.assertTrue(task.is_complete())

    def test_no_standalone_job_keeps_hot_pixel_prerequisite(self):
        from unittest.mock import patch
        with patch.object(SimpleAnalysisTask, 'get_aligned_image',
                          lambda self, hotPixels=None: None, create=True):
            SimpleAnalysisTask(self.ds, {}, 'HotPixels').save()
            prep = self._preprocess(write_preprocessed_images=False,
                                    hot_pixel_task='HotPixels')
            prep.save()
            consumer = SimpleAnalysisTask(
                self.ds, {'dependencies': ['Prepare', 'Warp']}, 'Consumer')
            inputs = SnakemakeRule(consumer)._generate_current_task_inputs()
            self.assertEqual(inputs.count('Warp.done'), 1)
            self.assertEqual(inputs.count('HotPixels.done'), 1)
            self.assertNotIn('Prepare.done', inputs)
