"""Raw read ordering, bounds and cleanup for the strip DAX pipeline."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from merlin.core.dataset import MERFISHDataSet
from merlin.util import dataportal, imagereader, daxprefetch


class DaxPrefetchTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        self.dataset = ds = object.__new__(MERFISHDataSet)
        ds.transpose, ds.flipHorizontal, ds.flipVertical = True, True, True
        ds.rawDataPortal = dataportal.LocalDataPortal(folder.name)
        self.bits = [3, 0, 2, 1]  # Interleaved files, first channel read in reverse.
        self.task = SimpleNamespace(
            dataSet=ds, get_codebook=lambda: SimpleNamespace(get_bit_names=lambda: self.bits))
        ds.dataOrganization = SimpleNamespace(
            get_z_positions=lambda: [0.5, 1.5, 2.5],
            get_image_filename=lambda c, f: str(self.path / f'{f}_{c // 2}.dax'),
            get_data_channel_for_bit=lambda b: b,
            get_image_frame_index=lambda c, z: int(z) * 3 + c % 2 + 1)
        for file in range(2):
            stem = self.path / f'7_{file}'
            frames = np.arange(9 * 4 * 6).reshape(9, 4, 6) + file * 1000
            frames.astype('<u2').tofile(stem.with_suffix('.dax'))
            stem.with_suffix('.inf').write_text(
                'frame dimensions = 6 x 4\nnumber of frames = 9\n'
                'data type = 16 bit integers (binary, little endian)\n')

    def test_reuse_skip_planes_and_preserve_camera_orientation(self):
        ds = self.dataset
        expected = {(c, z): ds.get_raw_image(c, 7, z)
                    for z in (0.5, 2.5) for c in self.bits}
        opened, calls = [], []
        original = imagereader.infer_reader

        def record(portal):
            reader = original(portal)
            opened.append(portal)
            load = reader.load_frame

            def frame(i):
                calls.append((portal.get_file_name(), i))
                return load(i)

            reader.load_frame = frame
            return reader

        with patch.object(imagereader, 'infer_reader', side_effect=record):
            with daxprefetch.prefetch(self.task, 7, [0, 2], 2) as take:
                for (channel, z), image in expected.items():
                    raw = take(channel, 7, z)
                    self.assertEqual(raw.dtype, image.dtype)
                    np.testing.assert_array_equal(raw, image)
        self.assertEqual(len(opened), 2)
        for portal in opened:
            self.assertTrue(portal._fileHandle.closed)
            self.assertEqual([i for name, i in calls if name == portal.get_file_name()],
                             [1, 2, 7, 8])

    def test_no_next_plane_before_last_channel_is_consumed(self):
        with patch.object(imagereader.DaxReader, 'load_frame', return_value=np.ones((4, 6))) as load:
            with daxprefetch.prefetch(self.task, 7, [0, 1, 2], 2) as take:
                take(3, 7, .5)
                take(0, 7, .5)
                self.assertEqual(load.call_count, 4)
            self.assertEqual(load.call_count, 4)

    def test_error_and_early_exit_close_readers(self):
        opened = []
        original = imagereader.infer_reader

        def record(portal):
            opened.append(portal)
            return original(portal)

        with patch.object(imagereader, 'infer_reader', side_effect=record):
            with patch.object(imagereader.DaxReader, 'load_frame', side_effect=IOError('read')):
                with self.assertRaisesRegex(IOError, 'read'):
                    with daxprefetch.prefetch(self.task, 7, [0], 1) as take:
                        take(3, 7, .5)
            with self.assertRaisesRegex(ValueError, 'Out-of-order'):
                with daxprefetch.prefetch(self.task, 7, [0, 1], 2) as take:
                    take(3, 7, .5)
                    take(0, 7, 1.5)
        self.assertTrue(opened)
        self.assertTrue(all(portal._fileHandle.closed for portal in opened))

    def test_fallback_and_empty_schedule_do_not_open_files(self):
        ds = self.dataset
        with patch.object(imagereader, 'infer_reader') as open_reader:
            with daxprefetch.prefetch(self.task, 7, [], 2) as take:
                self.assertEqual(take, ds.get_raw_image)
            self.bits = [0, 0]
            with daxprefetch.prefetch(self.task, 7, [0], 2) as take:
                self.assertEqual(take, ds.get_raw_image)
            ds.dataOrganization.get_image_filename = lambda *args: 'raw.tif'
            with daxprefetch.prefetch(self.task, 7, [0], 2) as take:
                self.assertEqual(take, ds.get_raw_image)
            open_reader.assert_not_called()


if __name__ == '__main__':
    unittest.main()
