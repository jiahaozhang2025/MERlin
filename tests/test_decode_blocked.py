"""Regression checks for the optional row-blocked dot-product backend."""
import unittest

import numpy as np

from merlin.util import decoding


class Codebook:
    def get_barcodes(self, ignoreBlanks=False):
        return np.array([[1, 1, 0, 0], [1, 1, 0, 0],
                         [0, 0, 1, 1], [0, 0, 1, 0]])


@unittest.skipUnless(decoding.TORCH_AVAILABLE, 'requires PyTorch')
class BlockedDotProductTest(unittest.TestCase):
    def test_masked_nonsquare_crop_and_optional_traces(self):
        rng = np.random.default_rng(7)
        frame = rng.integers(0, 48, (4, 84, 30), dtype=np.uint16)[:, ::2, ::2]
        mask = rng.integers(-1, 2, frame.shape[1:])
        decoder = decoding.PixelBasedDecoder(Codebook())
        kwargs = dict(scaleFactors=np.array([0.5, 1.0, 1.0, 2.0]),
                      backgrounds=np.array([3., -1., 2., 3.]),
                      magnitudeThreshold=14.0, distanceThreshold=0.6,
                      decodeMask=mask, lowPassSigma=0, decodeChunkSize=31)
        native = decoder.decode_pixels(frame, **kwargs)
        self.assertGreater(np.count_nonzero(native[0] >= 0), 0)
        self.assertGreater(np.count_nonzero(native[3] == 2.0), 0)
        for keepTraces in (True, False):
            with self.subTest(keepTraces=keepTraces):
                blocked = decoder.decode_pixels(
                    frame, dotProductBackend='blocked',
                    accumulatePixelTraces=keepTraces, **kwargs)
                for i, (expected, actual) in enumerate(zip(native, blocked)):
                    if i == 2 and not keepTraces:
                        self.assertIsNone(actual)
                    else:
                        np.testing.assert_array_equal(actual, expected)

    def test_first_winner_on_equal_scores(self):
        decoder = decoding.PixelBasedDecoder(Codebook())
        frame = np.array([10., 10., 0., 0.], dtype=np.float32)[:, None, None]
        kwargs = dict(lowPassSigma=0, decodeChunkSize=1)
        for backend in ('torch', 'blocked'):
            decoded, _, _, _ = decoder.decode_pixels(frame, dotProductBackend=backend, **kwargs)
            self.assertEqual(decoded.item(), 0)


if __name__ == '__main__':
    unittest.main()
