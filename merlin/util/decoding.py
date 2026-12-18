"""Utility functions for pixel based decoding."""
from functools import cached_property, lru_cache
import numpy as np
import pandas
import cv2
import time
from typing import Tuple
from typing import Dict
from skimage import measure
from skimage import morphology
import gc
from concurrent.futures import ThreadPoolExecutor

from merlin.util import binary
from merlin.data import codebook as mcodebook

try:
    from merlin.util import _spot_groups
except ImportError:
    _spot_groups = None

try:
    from merlin.util import _sparse_decode
except ImportError:
    _sparse_decode = None


@lru_cache(maxsize=1)
def _get_torch():
    """Defer the optional backend until a decoder actually requests it."""
    try:
        import torch
    except ImportError:
        return None
    return torch


def __getattr__(name):
    # Preserve the existing public attributes for callers and plugins.
    if name == 'TORCH_AVAILABLE':
        return _get_torch() is not None
    if name == 'torch':
        return _get_torch()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def crop_widths(cropWidth) -> Tuple[int, int, int, int]:
    """(top, bottom, left, right) fixed crop from a crop width: one integer
    for every edge, or a list of four, [top, bottom, left, right]."""
    if isinstance(cropWidth, (list, tuple, np.ndarray)):
        values = list(cropWidth)
        if len(values) != 4:
            raise ValueError(
                'crop_width must be one integer or four, [top, bottom, left, '
                'right]; got %r' % (cropWidth,))
    else:
        values = [cropWidth] * 4
    widths = []
    for value in values:
        if isinstance(value, (bool, np.bool_)) \
                or not isinstance(value, (int, float, np.integer,
                                          np.floating)) \
                or not np.isfinite(value) or value != int(value) \
                or value < 0:
            raise ValueError('crop_width values must be integers >= 0; got %r'
                             % (cropWidth,))
        widths.append(int(value))
    return tuple(widths)


def crop_filter_mask(x, y, imageShape, cropWidth) -> np.ndarray:
    """True for the barcodes whose centroid is at least the crop width from
    each edge of an image of imageShape (rows, cols): x (a column) in
    [left, cols - right] and y (a row) in [top, rows - bottom], ends
    included. cropWidth is one integer or [top, bottom, left, right]."""
    top, bottom, left, right = crop_widths(cropWidth)
    rows, cols = imageShape[0], imageShape[1]
    x = np.asarray(x)
    y = np.asarray(y)
    return ((x >= left) & (x <= cols - right)
            & (y >= top) & (y <= rows - bottom))


def normalize(x):
    norm = np.linalg.norm(x)
    if norm > 0:
        return x/norm
    else:
        return x

# Try to import cupy for GPU decoding
# installing is annoying and only beneficial in limited (long codebook cases)
try:
    import cupy as cp
    from cupyx.scipy.spatial.distance import cdist

    # gpu nearest neighbor
    def calculate_distances_gpu(pixel_traces, codebook_matrix):
    
            if isinstance(pixel_traces, np.ndarray):
                pixel_traces = cp.asarray(pixel_traces,dtype=cp.float32)
            if isinstance(codebook_matrix, np.ndarray):
                codebook_matrix = cp.asarray(codebook_matrix,dtype=cp.float32)
            
            distances = cdist(cp.ascontiguousarray(pixel_traces),cp.ascontiguousarray(codebook_matrix), metric='euclidean')
            #distances = cdist(cp.ascontiguousarray(pixel_traces.T),cp.ascontiguousarray(codebook_matrix), metric='euclidean')
            min_indices = cp.argmin(distances, axis=1)
            min_distances = cp.min(distances, axis=1)

            del pixel_traces, codebook_matrix
            gc.collect()
            cp.get_default_memory_pool().free_all_blocks()
            
            return cp.asnumpy(min_distances), cp.asnumpy(min_indices)
except ImportError:
    # is this the right way of doing this...
    print('cupy not found, GPU decoding disabled')
    def calculate_distances_gpu():
        pass

"""
Back to Decoder class
"""

DOT_PRODUCT_ROW_BLOCK = 32


def _grouped_spot_statistics(labels, decoded, magnitudes, distances, traces,
                             minimumArea, filter_only=False):
    """Compute spot columns in label order, or use the NumPy implementation."""
    if (_spot_groups is None or decoded.ndim != 2 or not 0 < decoded.size < 2**31 - 1
            or not isinstance(minimumArea, (int, np.integer))
            or not 1 <= minimumArea < 2**31):
        return None
    for image, dtype in ((decoded, np.int32), (magnitudes, np.float32),
                         (distances, np.float32), (traces, np.float32)):
        if image is None:
            continue
        if (image.dtype != dtype or image.shape[-2:] != decoded.shape
                or not image.flags.c_contiguous or not image.flags.aligned):
            return None
    if (magnitudes.ndim != 2 or distances.ndim != 2
            or (traces is not None and traces.ndim != 3)):
        return None
    if labels is None:
        reduce = (_spot_groups.aggregate_decoded_filter if filter_only
                  else _spot_groups.aggregate_decoded)
        keys, xy, stats = reduce(
            decoded, magnitudes, distances, traces, int(minimumArea))
    else:
        reduce = _spot_groups.aggregate_filter if filter_only else _spot_groups.aggregate
        keys, xy, stats = reduce(
            np.ascontiguousarray(labels, dtype=np.int64), decoded, magnitudes,
            distances, traces, int(minimumArea))
    channels = 0 if traces is None else len(traces)
    return (np.frombuffer(keys, np.int32).reshape(3, -1),
            np.frombuffer(xy, np.float64).reshape(2, -1),
            np.frombuffer(stats, np.float32).reshape((2 if filter_only else 4) + channels, -1))


class CalibrationTraces:
    """Retain only the pixel traces needed by the subsequent component fit.

    Pixels discarded by matching contribute masked zeros to every rectangle.
    Keep nonfinite magnitudes too, to preserve NaN propagation. A single
    allocation bounds storage even for dense images. Only the used prefix
    is written, so sparse planes avoid touching the remaining pages.
    """
    dtype = np.dtype(np.float32)

    def __init__(self, bits, rows, cols):
        self.index = np.zeros((rows, cols), dtype=np.int32)
        self.values = np.empty((rows * cols + 1, bits), dtype=self.dtype)
        self.values[0] = 0
        self.next = 1

    def __len__(self):
        return self.values.shape[1]

    def add(self, rows, decoded, magnitudes, traces):
        keep = np.flatnonzero((decoded >= 0) | ~np.isfinite(magnitudes))
        stop = self.next + len(keep)
        self.index[rows].ravel()[keep] = np.arange(self.next, stop, dtype=np.int32)
        self.values[self.next:stop] = traces.reshape(len(self), -1)[:, keep].T
        self.next = stop


def _component_traces(labels, decoded, magnitudes, traces, extractBackgrounds):
    """Compute regionprops' masked bounding-box measurements in small batches.

    A spot's rectangle includes zeros outside its component. Those zeros
    affect both the mean denominator and the optional minimum. Group equal
    rectangles so each reduction keeps the same row-major pixel order.
    """
    from scipy.ndimage import find_objects

    groups = {}
    count = 0
    for label, box in enumerate(find_objects(labels), start=1):
        if box is None:
            continue
        y, x = box
        shape = (y.stop - y.start, x.stop - x.start)
        groups.setdefault(shape, []).append((count, label, y.start, x.start))
        count += 1

    ids = np.empty(count, dtype=np.intp)
    means = np.empty((count, len(traces)), dtype=traces.dtype)
    minima = np.empty_like(means) if extractBackgrounds else None
    for (height, width), group in groups.items():
        size = height * width
        batch = max(1, 1048576 // (size * len(traces)))
        dy, dx = np.divmod(np.arange(size), width)
        for start in range(0, len(group), batch):
            index, label, top, left = np.asarray(group[start:start + batch]).T
            rows = top[:, None] + dy
            cols = left[:, None] + dx
            mask = labels[rows, cols] == label[:, None]
            # All pixels in a connected label have the same barcode ID.
            first = mask.argmax(axis=1)
            ids[index] = decoded[top + dy[first], left + dx[first]]
            mag = magnitudes[rows, cols] * mask
            if isinstance(traces, CalibrationTraces):
                pixels = traces.values[traces.index[rows, cols]].transpose(2, 0, 1)
            else:
                pixels = traces[:, rows, cols]
            pixels = np.ascontiguousarray(pixels)
            pixels *= mask
            pixels *= mag
            means[index] = pixels.mean(axis=2).T
            if extractBackgrounds:
                minima[index] = pixels.min(axis=2).T
    return ids, means, minima


class PixelBasedDecoder(object):

    def __init__(self, codebook: mcodebook.Codebook,
                 scaleFactors: np.ndarray=None, backgrounds: np.ndarray=None):
        self._codebook = codebook
        self._decodingMatrix = self._calculate_normalized_barcodes()
        self._barcodeCount = self._decodingMatrix.shape[0]
        self._bitCount = self._decodingMatrix.shape[1]

        if scaleFactors is None:
            self._scaleFactors = np.ones(self._decodingMatrix.shape[1])
        else:
            self._scaleFactors = scaleFactors.copy()

        if backgrounds is None:
            self._backgrounds = np.zeros(self._decodingMatrix.shape[1])
        else:
            self._backgrounds = backgrounds.copy()

        self.refactorAreaThreshold = 4 # this gets reset in optimize task!
        self.last_decode_timings = {}
        self.last_softmax_top1_probability = None

    def _decode_pixels_by_similarity_numpy(
            self, pixels_to_decode: np.ndarray, chunk_size: int,
            softmax_temperature: float = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        best_indices = np.empty(len(pixels_to_decode), dtype=np.int32)
        best_dists = np.empty(len(pixels_to_decode), dtype=np.float32)

        if softmax_temperature is not None:
            top1_probability = np.empty(len(pixels_to_decode), dtype=np.float32)
            safe_temperature = max(float(softmax_temperature), 1e-8)
        else:
            top1_probability = None

        for start in range(0, len(pixels_to_decode), chunk_size):
            stop = min(start + chunk_size, len(pixels_to_decode))
            chunk = pixels_to_decode[start:stop]
            similarities = np.dot(chunk, self._decodingMatrix.T).astype(
                np.float32, copy=False)
            chunk_indices = np.argmax(similarities, axis=1).astype(np.int32)
            chunk_scores = similarities[
                np.arange(similarities.shape[0]), chunk_indices]

            best_indices[start:stop] = chunk_indices
            # Roundoff may put a normalized dot product just above one.
            best_dists[start:stop] = np.sqrt(
                np.maximum(2.0 * (1.0 - chunk_scores), 0.0)
            ).astype(np.float32, copy=False)

            if top1_probability is not None:
                scaled = similarities / safe_temperature
                scaled -= np.max(scaled, axis=1, keepdims=True)
                np.exp(scaled, out=scaled)
                denom = np.sum(scaled, axis=1)
                top1_probability[start:stop] = (
                    scaled[np.arange(scaled.shape[0]), chunk_indices] / denom
                ).astype(np.float32, copy=False)

        return best_indices, best_dists, top1_probability

    def _decode_pixels_by_similarity_torch(
            self, pixels_to_decode: np.ndarray, chunk_size: int,
            softmax_temperature: float = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        torch = _get_torch()
        if torch is None:
            return self._decode_pixels_by_similarity_numpy(
                pixels_to_decode, chunk_size, softmax_temperature)

        best_indices = np.empty(len(pixels_to_decode), dtype=np.int32)
        best_dists = np.empty(len(pixels_to_decode), dtype=np.float32)

        if softmax_temperature is not None:
            top1_probability = np.empty(len(pixels_to_decode), dtype=np.float32)
            safe_temperature = max(float(softmax_temperature), 1e-8)
        else:
            top1_probability = None
            safe_temperature = None

        codebook_tensor = torch.from_numpy(
            self._decodingMatrix.astype(np.float32, copy=False))

        with torch.inference_mode():
            for start in range(0, len(pixels_to_decode), chunk_size):
                stop = min(start + chunk_size, len(pixels_to_decode))
                chunk_tensor = torch.from_numpy(
                    pixels_to_decode[start:stop].astype(np.float32, copy=False))
                similarities = torch.matmul(chunk_tensor, codebook_tensor.T)
                chunk_scores, chunk_indices = torch.max(similarities, dim=1)
                # Clamp the radicand rather than capping scores separately.
                chunk_dists = torch.sqrt(torch.clamp(
                    2.0 * (1.0 - chunk_scores), min=0.0))

                best_indices[start:stop] = chunk_indices.numpy().astype(np.int32, copy=False)
                best_dists[start:stop] = chunk_dists.numpy().astype(np.float32, copy=False)

                if top1_probability is not None:
                    probabilities = torch.softmax(
                        similarities / safe_temperature, dim=1)
                    chunk_prob = probabilities.gather(
                        1, chunk_indices.unsqueeze(1)).squeeze(1)
                    top1_probability[start:stop] = chunk_prob.numpy().astype(
                        np.float32, copy=False)

        return best_indices, best_dists, top1_probability
                       
    @cached_property
    def _sparse_plan(self):
        """The codebook is fixed across every band matched by this decoder."""
        book = self._decodingMatrix.astype(np.float32, copy=False)
        if (len(book) < 2 or not np.all((book == 0) | (book == 0.5))
                or not np.all(np.count_nonzero(book, axis=1) == 4)):
            return None
        # np.nonzero traverses each row in ascending bit order, as in GEMM.
        return np.ascontiguousarray(np.nonzero(book)[1].reshape(-1, 4), np.int32)

    def _try_sparse_decode(self, images, scales, backgrounds, distanceThreshold,
                           magnitudeThreshold, decodeMask, chunkSize, returnTraces,
                           traceOutput=None, fused=False):
        """Match normalized weight-four codewords, or defer to blocked Torch."""
        if not hasattr(_sparse_decode, 'match'):
            return None
        bits, rows, cols = images.shape
        # Optimize seeds the first round with float32 scales. Subtraction
        # of float64 backgrounds already promotes the residual and the
        # subsequent division to float64 in the blocked implementation.
        if backgrounds.dtype == np.float64 and scales.dtype == np.float32:
            scales = scales.astype(np.float64)
        if (not 4 <= bits <= 64 or not rows or cols < 2 or chunkSize == 1
                or images.dtype != np.float32
                or not images.flags.c_contiguous or not images.flags.aligned
                or self._decodingMatrix.shape[1] != bits
                or any(a.dtype != np.float64 or a.shape != (bits,)
                       or not a.flags.c_contiguous or not a.flags.aligned
                       for a in (scales, backgrounds))
                or not np.all(scales > 0) or not np.isfinite(scales).all()
                or not np.isfinite(backgrounds).all()):
            return None
        plan = self._sparse_plan
        if plan is None:
            return None
        pixels = images.reshape(bits, -1)
        size = rows * cols
        decoded = np.empty(size, np.int32)
        magnitudes = np.empty(size, np.float32)
        distances = np.empty(size, np.float32)
        normalized = None
        if returnTraces:
            # A band can be a view into the final trace plane. Each channel
            # has contiguous rows, with a gap before the next channel.
            if traceOutput is None:
                traceOutput = np.empty_like(images)
            elif (traceOutput.shape != images.shape or traceOutput.dtype != np.float32
                  or not traceOutput.flags.writeable or not traceOutput[0].flags.c_contiguous
                  or traceOutput.strides[0] < size * traceOutput.itemsize
                  or np.may_share_memory(traceOutput, images)):
                raise ValueError("Invalid sparse trace destination")
            normalized = traceOutput.reshape(bits, size)
        if fused and hasattr(_sparse_decode, 'fused'):
            # For four equal nonzero weights (1/2), maximizing the raw
            # four-channel sum gives the winner. Only its distance needs
            # the norm of the entire trace. Float32 can change close calls.
            started = time.perf_counter()
            with np.errstate(over='ignore', under='ignore'):
                inv = (1.0 / scales).astype(np.float32)
                bg = backgrounds.astype(np.float32)
            if (np.isfinite(inv).all() and np.all(inv > 0) and np.isfinite(bg).all()
                    and (normalized is None or normalized.flags.aligned)):
                _sparse_decode.fused(pixels, inv, bg, plan, decoded, magnitudes,
                                     distances, normalized)
                if np.isfinite(magnitudes).all() and np.isfinite(distances).all():
                    inactive = magnitudes < magnitudeThreshold
                    if decodeMask is not None:
                        inactive |= ~(decodeMask.ravel() > 0)
                    decoded[inactive | (distances > distanceThreshold)] = -1
                    distances[inactive] = 2.0
                    self.last_decode_timings.update(
                        decode_core_seconds=time.perf_counter() - started)
                    return (decoded.reshape(rows, cols), magnitudes.reshape(rows, cols),
                            traceOutput if returnTraces else None,
                            distances.reshape(rows, cols))

        scaleSeconds = matchSeconds = 0.0
        # Bound the working set even when called on a whole plane.
        blockSize = 8192
        scratch = np.empty(bits * min(blockSize, size), np.float32)
        for first in range(0, size, blockSize):
            started = time.perf_counter()
            stop = min(first + blockSize, size)
            traces = scratch[:bits * (stop - first)].reshape(bits, -1)
            norms = magnitudes[first:stop]
            _sparse_decode.normalize(pixels, first, scales, backgrounds, traces, norms)
            if not np.isfinite(norms).all():
                return None
            if returnTraces:
                normalized[:, first:stop] = traces
            scaleSeconds += time.perf_counter() - started

            started = time.perf_counter()
            _sparse_decode.match(traces, plan, decoded[first:stop], distances[first:stop])
            matchSeconds += time.perf_counter() - started

        started = time.perf_counter()
        active = magnitudes >= magnitudeThreshold
        if decodeMask is not None:
            active &= decodeMask.ravel() > 0
        # A single active trace in a Torch chunk uses matrix-vector reduction,
        # which can round differently. Let Torch handle those strips.
        counts = np.count_nonzero(active.reshape(rows, cols), axis=1)
        blockCounts = np.add.reduceat(counts, np.arange(0, rows, DOT_PRODUCT_ROW_BLOCK))
        if np.any(blockCounts % chunkSize == 1):
            return None

        # Keep Torch's sqrt rounding. Rejected active pixels keep their
        # measured distance, whereas excluded pixels have the sentinel 2.
        torch = _get_torch()
        scores = torch.from_numpy(distances)
        scores.neg_().add_(1.0).mul_(2.0).clamp_min_(0.0).sqrt_()
        decoded[(~active) | (distances > distanceThreshold)] = -1
        distances[~active] = 2.0
        matchSeconds += time.perf_counter() - started
        self.last_decode_timings.update(
            scale_normalize_seconds=scaleSeconds, decode_core_seconds=matchSeconds)
        return (decoded.reshape(rows, cols), magnitudes.reshape(rows, cols),
                traceOutput if returnTraces else None,
                distances.reshape(rows, cols))

    def _decode_dot_product_blocks(
            self, images, scaleFactors, backgrounds, distanceThreshold,
            magnitudeThreshold, decodeMask, chunkSize, returnTraces):
        """Scale, normalize and match one block of image rows at a time."""
        bitCount, rows, cols = images.shape
        rowBlock = DOT_PRODUCT_ROW_BLOCK
        decoded = np.full((rows, cols), -1, dtype=np.int32)
        distances = np.full((rows, cols), 2.0, dtype=np.float32)
        magnitudes = np.empty((rows, cols), dtype=np.float32)
        normalized = (np.empty(images.shape, dtype=np.float32)
                      if returnTraces else None)
        torch = _get_torch()
        weights = torch.from_numpy(
            self._decodingMatrix.astype(np.float32, copy=False)).T
        rowIndexes = np.arange(min(chunkSize, rowBlock * cols))
        scaleSeconds = 0.0
        matchSeconds = 0.0

        with torch.inference_mode():
            for firstRow in range(0, rows, rowBlock):
                endRow = min(firstRow + rowBlock, rows)
                started = time.perf_counter()
                block = images[:, firstRow:endRow].astype(np.float32, copy=False)
                residual = np.subtract(block, backgrounds[:, None, None])
                scaled = np.empty(block.shape, dtype=np.float32)
                np.divide(residual, scaleFactors[:, None, None], out=scaled)
                del residual
                norms = np.linalg.norm(scaled, axis=0)
                norms[norms == 0] = 1.0
                magnitudes[firstRow:endRow] = norms
                active = norms.ravel() >= magnitudeThreshold
                if decodeMask is not None:
                    active &= decodeMask[firstRow:endRow].ravel() > 0

                if normalized is not None:
                    np.divide(scaled, norms, out=scaled)
                    normalized[:, firstRow:endRow] = scaled
                traces = scaled.reshape(bitCount, -1).T[active]
                if normalized is None:
                    traces /= norms.ravel()[active, None]
                scaleSeconds += time.perf_counter() - started

                started = time.perf_counter()
                bestIndices = np.empty(len(traces), dtype=np.int32)
                bestDistances = np.empty(len(traces), dtype=np.float32)
                for start in range(0, len(traces), chunkSize):
                    stop = min(start + chunkSize, len(traces))
                    scores = (torch.from_numpy(traces[start:stop]) @ weights).numpy()
                    choices = scores.argmax(axis=1)
                    bestScores = torch.from_numpy(scores[rowIndexes[:stop - start], choices])
                    dist = torch.sqrt(torch.clamp(2.0 * (1.0 - bestScores), min=0.0)).numpy()
                    bestIndices[start:stop] = np.where(dist > distanceThreshold, -1, choices)
                    bestDistances[start:stop] = dist
                decoded[firstRow:endRow].ravel()[active] = bestIndices
                distances[firstRow:endRow].ravel()[active] = bestDistances
                matchSeconds += time.perf_counter() - started

        self.last_decode_timings.update(
            scale_normalize_seconds=scaleSeconds, decode_core_seconds=matchSeconds)
        return decoded, magnitudes, normalized, distances

    def decode_pixels(self, imageData: np.ndarray,
                      scaleFactors: np.ndarray=None,
                      backgrounds: np.ndarray=None,
                      distanceThreshold: float=0.5176,
                      magnitudeThreshold: float=1.0,
                      lowPassSigma: float=1.0,
                      distanceMetric = 'dot_product',
                      softmaxTemperature: float=0.15,
                      decodeChunkSize: int=65536,
                      nnAlgorithm = 'brute',
                      decodeMask = None,
                      useGpu = False,
                      tilingFactor = None,
                      accumulatePixelTraces = True,
                      onTileDone = None,
                      tilingNumThreads = 1,
                      neighborNumJobs = -1,
                      tilingOverlap = None,
                      dotProductBackend: str = 'torch',
                      _traceOutput=None):
        """Assign barcodes to the pixels in the provided image stock.

        _traceOutput is an internal destination for sparse strip decoding.
        Other backends return their own traces, including on fallback.

        Each pixel is assigned to the nearest barcode from the codebook if
        the distance between the normalized pixel trace and the barcode is
        less than the distance threshold.

        Args:
            imageData: input image stack. The first dimension indexes the bit
                number and the second and third dimensions contain the
                corresponding image.
            scaleFactors: factors to rescale each bit prior to normalization.
                The length of scaleFactors must be equal to the number of bits.
            backgrounds: background to subtract from each bit prior to applying
                the scale factors and prior to normalization. The length of
                backgrounds must be equal to the number of bits.
            distanceThreshold: the maximum distance between an assigned pixel
                and the nearest barcode. Pixels for which the nearest barcode
                is greater than distanceThreshold are left unassigned.
            magnitudeThreshold: the minimum pixel magnitude for which a
                barcode can be assigned that pixel. All pixels that fall
                below the magnitude threshold are not assigned a barcode
                in the decoded image.
            lowPassSigma: standard deviation for the low pass filter that is
                applied to the images prior to decoding.
            tilingOverlap: (Optional) Buffer size for tile overlaps. if None,
                defaults to 2x filter size.
            dotProductBackend: 'blocked' streams row blocks for PyTorch
                dot-product decoding with lowPassSigma=0. It returns None
                for the trace map when accumulatePixelTraces is False.
                'sparse' uses the optional weight-four CPU kernel when
                supported and falls back to 'blocked' otherwise.
                'fused' opts into experimental float32 calibration and
                winner-first scoring with the same weight-four restriction.
                It can change assignments and falls back to 'sparse'.
                Other metrics and filtering use the existing implementation.
            
        Returns:
            Four results are returned as a tuple (decodedImage, pixelMagnitudes,
                normalizedPixelTraces, distances). decodedImage is an image
                indicating the barcode index assigned to each pixel. Pixels
                for which a barcode is not assigned have a value of -1.
                pixelMagnitudes is an image where each pixel is the norm of
                the pixel trace after scaling by the provided scaleFactors.
                normalizedPixelTraces is an image stack containing the
                normalized intensities for each pixel. distances is an
                image containing the distance for each pixel to the assigned
                barcode.
        """
        self.last_decode_timings = {}
        self.last_softmax_top1_probability = None
        if dotProductBackend not in ('torch', 'blocked', 'sparse', 'fused'):
            raise ValueError('dotProductBackend must be torch, blocked, sparse or fused')

        if tilingFactor is not None and tilingFactor > 1:
            image_shape = imageData.shape[1:]
            
            # prepare outputs
            decodedImage = np.zeros(image_shape, dtype=np.int32)
            pixelMagnitudes = np.zeros(image_shape, dtype=np.float32)
            if accumulatePixelTraces:
                normalizedPixelTraces = np.zeros((imageData.shape[0], *image_shape), dtype=np.float32)
            else:
                normalizedPixelTraces = None
            distanceImage = np.zeros(image_shape, dtype=np.float32)
            
            # tile iterations
            full_height = image_shape[0]
            full_width = image_shape[1]
            
            if tilingOverlap is None:
                 # Default tilingOverlap to cover filter size + safety margin
                 tilingOverlap = int(2 * np.ceil(2 * lowPassSigma) + 1) + 10
            
            # check if divisible
            if full_height % tilingFactor != 0 or full_width % tilingFactor != 0:
                 print(f"Warning: Image size ({full_height}, {full_width}) is not divisible by tiling factor {tilingFactor}. truncating last tiles.")

            tile_height = int(full_height // tilingFactor)
            tile_width = int(full_width // tilingFactor)
            
            # Pad size for tilingOverlap to handle boundary objects
            # Sufficient to cover filter checks and spot sizes
            
            # Define the tile processing function for parallel execution
            def process_single_tile(params):
                index_h, index_w = params
                
                h_start = index_h * tile_height
                h_end = (index_h + 1) * tile_height
                
                if index_h == tilingFactor - 1:
                    h_end = full_height

                # Calculate padded bounds
                h_start_pad = max(0, h_start - tilingOverlap)
                h_end_pad = min(full_height, h_end + tilingOverlap)
                
                w_start = index_w * tile_width
                w_end = (index_w + 1) * tile_width

                if index_w == tilingFactor - 1:
                    w_end = full_width
                
                w_start_pad = max(0, w_start - tilingOverlap)
                w_end_pad = min(full_width, w_end + tilingOverlap)

                # Extract tile with padding
                # Note: This slice creates a copy/view depending on memory layout
                # For threading, this read is safe.
                tile_image_data = imageData[:, h_start_pad:h_end_pad, w_start_pad:w_end_pad]
                
                tile_decode_mask = None
                if decodeMask is not None:
                    tile_decode_mask = decodeMask[h_start_pad:h_end_pad, w_start_pad:w_end_pad]
                    
                # Recurse for the tile. Tiles are already running
                # concurrently, so the neighbour search inside one must not
                # also fan out or the two oversubscribe each other.
                inner_neighborNumJobs = 1 if tilingNumThreads > 1 \
                    else neighborNumJobs
                
                t_di, t_pm, t_npt, t_dist = self.decode_pixels(
                    tile_image_data,
                    scaleFactors=scaleFactors, 
                    backgrounds=backgrounds,
                    distanceThreshold=distanceThreshold, 
                    magnitudeThreshold=magnitudeThreshold,
                    lowPassSigma=lowPassSigma,
                    distanceMetric=distanceMetric,
                    softmaxTemperature=softmaxTemperature,
                    decodeChunkSize=decodeChunkSize,
                    nnAlgorithm=nnAlgorithm,
                    decodeMask=tile_decode_mask,
                    useGpu=useGpu, 
                    tilingFactor=None,
                    tilingNumThreads=1,
                    neighborNumJobs=inner_neighborNumJobs,
                    dotProductBackend=dotProductBackend
                )
                
                # Offsets relative to the padded tile
                inner_h_start = h_start - h_start_pad
                inner_w_start = w_start - w_start_pad
                inner_h_end = inner_h_start + (h_end - h_start)
                inner_w_end = inner_w_start + (w_end - w_start)
                
                # Callback for extraction (happens in thread)
                if onTileDone is not None:
                    validBBox = (inner_h_start, inner_h_end, inner_w_start, inner_w_end)
                    onTileDone(t_di, t_pm, t_npt, t_dist, (h_start_pad, h_end_pad, w_start_pad, w_end_pad), validBBox)
                    
                # Crop back to original tile size for stitching
                results = {
                    'di': t_di[inner_h_start:inner_h_end, inner_w_start:inner_w_end],
                    'pm': t_pm[inner_h_start:inner_h_end, inner_w_start:inner_w_end],
                    'dist': t_dist[inner_h_start:inner_h_end, inner_w_start:inner_w_end],
                    'npt': None,
                    'coords': (h_start, h_end, w_start, w_end)
                }
                
                if accumulatePixelTraces and t_npt is not None:
                    results['npt'] = t_npt[:, inner_h_start:inner_h_end, inner_w_start:inner_w_end]
                    
                return results

            # Generate task list
            tile_indices = [(h, w) for h in range(tilingFactor) for w in range(tilingFactor)]
            
            # Execute
            if tilingNumThreads > 1:
                with ThreadPoolExecutor(max_workers=tilingNumThreads) as executor:
                    futures = executor.map(process_single_tile, tile_indices)
                    
                    for res in futures:
                        h_s, h_e, w_s, w_e = res['coords']
                        decodedImage[h_s:h_e, w_s:w_e] = res['di']
                        pixelMagnitudes[h_s:h_e, w_s:w_e] = res['pm']
                        distanceImage[h_s:h_e, w_s:w_e] = res['dist']
                        if accumulatePixelTraces and res['npt'] is not None:
                             normalizedPixelTraces[:, h_s:h_e, w_s:w_e] = res['npt']
            else:
                # Sequential fallback (avoids overhead)
                for indices in tile_indices:
                    res = process_single_tile(indices)
                    h_s, h_e, w_s, w_e = res['coords']
                    decodedImage[h_s:h_e, w_s:w_e] = res['di']
                    pixelMagnitudes[h_s:h_e, w_s:w_e] = res['pm']
                    distanceImage[h_s:h_e, w_s:w_e] = res['dist']
                    if accumulatePixelTraces and res['npt'] is not None:
                            normalizedPixelTraces[:, h_s:h_e, w_s:w_e] = res['npt']
            
            return decodedImage, pixelMagnitudes, normalizedPixelTraces, distanceImage
             
        if scaleFactors is None:
            scaleFactors = self._scaleFactors
        if backgrounds is None:
            backgrounds = self._backgrounds

        if (dotProductBackend in ('blocked', 'sparse', 'fused') and distanceMetric == 'dot_product'
                and lowPassSigma == 0 and _get_torch() is not None):
            chunkSize = int(decodeChunkSize)
            if chunkSize < 1:
                raise ValueError('decodeChunkSize must be positive')
            if dotProductBackend in ('sparse', 'fused'):
                result = self._try_sparse_decode(
                    imageData, scaleFactors, backgrounds, distanceThreshold,
                    magnitudeThreshold, decodeMask, chunkSize, accumulatePixelTraces,
                    _traceOutput, fused=dotProductBackend == 'fused')
                if result is not None:
                    return result
            return self._decode_dot_product_blocks(
                imageData, scaleFactors, backgrounds, distanceThreshold,
                magnitudeThreshold, decodeMask, chunkSize, accumulatePixelTraces)
             
        # the dimensions are num_bits x image_rows x image_cols
        t0 = time.perf_counter()
        if lowPassSigma == 0:
            filteredImages = imageData.astype(np.float32, copy=True)
        else:
            filteredImages = np.zeros(imageData.shape, dtype=np.float32)
            filterSize = int(2 * np.ceil(2 * lowPassSigma) + 1)
            for i in range(imageData.shape[0]):
                filteredImages[i, :, :] = cv2.GaussianBlur(
                    imageData[i, :, :], (filterSize, filterSize), lowPassSigma)
        self.last_decode_timings['lowpass_seconds'] = (
            time.perf_counter() - t0)

        # going to try to make this more numpy-ish
        # and add decode mask parameter, ie decode only in segmented regions...

        t1 = time.perf_counter()
        image_shape = filteredImages.shape[1:] # dimensions of one image plane
        scaledPixelTraces = ((filteredImages-backgrounds[:,None,None])/scaleFactors[:,None,None]).astype(np.float32)
        pixelMagnitudes = np.linalg.norm(scaledPixelTraces, axis = 0).astype(np.float32)
        pixelMagnitudes[pixelMagnitudes == 0] = 1.0
        normalizedPixelTraces = scaledPixelTraces/pixelMagnitudes # this should be a float32 to save a little mem
        self.last_decode_timings['scale_normalize_seconds'] = (
            time.perf_counter() - t1)
        
        # Flatten everything for uniform processing (simplifies mask/no-mask logic)
        rows, cols = image_shape
        N = rows * cols
        
        flat_traces = normalizedPixelTraces.reshape(normalizedPixelTraces.shape[0], -1).T
        flat_mags = pixelMagnitudes.reshape(-1)
        
        # Initialize outputs
        flat_di = np.full(N, -1, dtype=np.int32)
        flat_dist = np.full(N, 2.0, dtype=np.float32)

        # Identify pixels to process
        process_mask = (flat_mags >= magnitudeThreshold)
        if decodeMask is not None:
             process_mask &= (decodeMask.reshape(-1) > 0)

        t2 = time.perf_counter()
        if np.any(process_mask):
            pixels_to_decode = flat_traces[process_mask]
             
            # 1. GPU Path (Legacy support if needed, assumed CPU preferred for now due to complexity of re-integration)
            if useGpu and 'cupy' in globals():
                 # For brevity in cleanup, we rely on the Dot Product or NN path unless explicitly re-added.
                 # The previous complex block is removed for simplicity as requested.
                 pass

            # 2. Dot Product Path
            if distanceMetric in ('dot_product', 'softmax', 'softmax_dot_product'):
                softmax_mode = distanceMetric in ('softmax', 'softmax_dot_product')
                best_indices, best_dists, top1_probability = (
                    self._decode_pixels_by_similarity_torch(
                        pixels_to_decode,
                        chunk_size=int(decodeChunkSize),
                        softmax_temperature=(
                            softmaxTemperature if softmax_mode else None)
                    )
                )
                flat_di[process_mask] = best_indices
                flat_dist[process_mask] = best_dists
                if softmax_mode:
                    self.last_softmax_top1_probability = np.zeros(
                        N, dtype=np.float32)
                    self.last_softmax_top1_probability[process_mask] = (
                        top1_probability)

            # 3. Nearest Neighbors Path
            else:
                from sklearn.neighbors import NearestNeighbors
                metric_arg = 'euclidean' if distanceMetric is None else distanceMetric
                jobs_arg = neighborNumJobs if neighborNumJobs is not None else -1
                
                nbrs = NearestNeighbors(n_neighbors=1, algorithm=nnAlgorithm, 
                                      metric=metric_arg, n_jobs=jobs_arg)
                nbrs.fit(self._decodingMatrix)
                
                dists, inds = nbrs.kneighbors(pixels_to_decode, return_distance=True)
                 
                flat_di[process_mask] = inds.flatten()
                flat_dist[process_mask] = dists.flatten()
        self.last_decode_timings['decode_core_seconds'] = (
            time.perf_counter() - t2)

        # Final filtering
        t3 = time.perf_counter()
        flat_di[flat_dist > distanceThreshold] = -1
        
        decodedImage = flat_di.reshape(rows, cols)
        distanceImage = flat_dist.reshape(rows, cols)
        self.last_decode_timings['threshold_reshape_seconds'] = (
            time.perf_counter() - t3)
        
        return decodedImage, pixelMagnitudes, normalizedPixelTraces, distanceImage
        
    def extract_barcodes_with_index(
            self, decodedImage: np.ndarray,
            pixelMagnitudes: np.ndarray, pixelTraces: np.ndarray,
            distances: np.ndarray, fov: int, cropWidth: int, zIndex: int = None,
            globalAligner=None, minimumArea: int = 1, outputLabels: bool = False,
            extractIntensityTraces: bool = False, crop_offset=(0, 0),
            extractionBackend: str = 'numpy', filterSummary: bool = False,
            deferGlobalXY: bool = False
    ) -> pandas.DataFrame:
        """Extract the barcode information from the decoded image for barcodes
        that were decoded to the specified barcode index.

        Args:
            decodedImage: the image indicating the barcode index assigned to
                each pixel
            pixelMagnitudes: an image containing norm of the intensities for
                each pixel across all bits after scaling by the scale factors
            pixelTraces: an image stack containing the normalized pixel
                intensity traces
            distances: an image indicating the distance between the normalized
                pixel trace and the assigned barcode for each pixel
            fov: the index of the field of view
            cropWidth: the number of pixels around the edge of each image within
                which barcodes are excluded from the output list: one integer
                for every edge or [top, bottom, left, right]
                (crop_filter_mask, on the image's own x, y).
            zIndex: the index of the z position
            globalAligner: the aligner used for converted to local x,y
                coordinates to global x,y coordinates
            minimumArea: the minimum area of barcodes to identify. Barcodes
                less than the specified minimum area are ignored.
            outputLabels: output barcode labels and filtered labels
            extractionBackend: 'grouped' reuses grouped pixel indices for all
                statistics when the native extension supports the inputs.
                'numpy' is the default and fallback.
            filterSummary: skip peak magnitude and mean distance for a
                filter-only output. Retain per-bit traces when requested.
            deferGlobalXY: for the internal compact writer, keep local x/y
                and the plane index. The caller supplies the XY transform.
            crop_offset: (x, y) = (colStart, rowStart), the full-frame
                position of the image's pixel (0, 0) when the image was
                cropped before decoding. It is added to x and y (after the
                cropWidth filter, which works on the image's own frame), so
                x, y and the global coordinates are full-frame.

        Returns:
            a pandas dataframe containing all the barcodes decoded with the
                specified barcode index
            an image indicating the unique barcode index assigned to each pixel
            an image indicating the unique barcode index assigned to each pixel post minimum area filter
        """
        
        is3D = pixelTraces is not None and len(pixelTraces.shape) == 4
        if is3D:
            raise ValueError("3D barcode extraction not implimented")

        if extractionBackend not in ('numpy', 'grouped'):
            raise ValueError("extractionBackend must be numpy or grouped")
        # The grouped kernel can count areas while labeling. Keep explicit
        # scikit-image labels for image output and older native builds.
        labels = None
        grouped = None
        if extractionBackend == 'grouped':
            if outputLabels or not hasattr(_spot_groups, 'aggregate_decoded'):
                labels = measure.label(decodedImage + 1)
            # Older extensions can still return full statistics in one pass.
            reduced = filterSummary and hasattr(_spot_groups, 'aggregate_decoded_filter')
            grouped = _grouped_spot_statistics(
                labels, decodedImage, pixelMagnitudes, distances,
                pixelTraces if extractIntensityTraces else None, minimumArea, reduced)

        if grouped is not None:
            (validLabels, validAreas, barcodeIds), (xLocal, yLocal), stats = grouped
            if reduced:
                meanMagnitude, minDistance = stats[:2]
            else:
                meanMagnitude, maxMagnitude, meanDistance, minDistance = stats[:4]
            if outputLabels:
                filteredLabels = labels
                if minimumArea > 1:
                    counts = np.bincount(labels.ravel())
                    filteredLabels[counts[labels] < minimumArea] = 0
        else:
            if labels is None:
                labels = measure.label(decodedImage + 1)
            labelAreas = np.bincount(labels.ravel())
            if len(labelAreas) <= 1:
                filteredLabels = labels
                validLabels = np.array([], dtype=np.int32)
                validAreas = np.array([], dtype=np.int32)
            else:
                keepMask = labelAreas >= minimumArea
                keepMask[0] = False
                filteredLabels = labels.copy()
                filteredLabels[~keepMask[labels]] = 0
                validLabels = np.flatnonzero(keepMask).astype(np.int32, copy=False)
                validAreas = labelAreas[validLabels].astype(np.int32, copy=False)

            flatLabels = filteredLabels.ravel()
            positiveMask = flatLabels > 0

        if grouped is None and len(validLabels):
            labelIds = flatLabels[positiveMask].astype(np.int32, copy=False)
            flatIndexes = np.flatnonzero(positiveMask)
            imageWidth = decodedImage.shape[1]

            rowCoords = (flatIndexes // imageWidth).astype(np.float64, copy=False)
            colCoords = (flatIndexes % imageWidth).astype(np.float64, copy=False)
            validAreasFloat = validAreas.astype(np.float64, copy=False)

            magnitudeValues = pixelMagnitudes.ravel()[positiveMask].astype(
                np.float32, copy=False)
            distanceValues = distances.ravel()[positiveMask].astype(
                np.float32, copy=False)
            decodedValues = decodedImage.ravel()[positiveMask].astype(
                np.int32, copy=False)

            maxLabel = int(flatLabels.max())
            sumRows = np.bincount(
                labelIds, weights=rowCoords, minlength=maxLabel + 1)
            sumCols = np.bincount(
                labelIds, weights=colCoords, minlength=maxLabel + 1)
            sumMagnitudes = np.bincount(
                labelIds, weights=magnitudeValues, minlength=maxLabel + 1)
            if not filterSummary:
                sumDistances = np.bincount(
                    labelIds, weights=distanceValues, minlength=maxLabel + 1)
                maxMagnitudes = np.full(maxLabel + 1, -np.inf, dtype=np.float32)
                np.maximum.at(maxMagnitudes, labelIds, magnitudeValues)
            minDistances = np.full(maxLabel + 1, np.inf, dtype=np.float32)
            np.minimum.at(minDistances, labelIds, distanceValues)

            uniqueLabels, firstIndexes = np.unique(labelIds, return_index=True)
            barcodeIds = np.zeros(maxLabel + 1, dtype=np.int32)
            barcodeIds[uniqueLabels] = decodedValues[firstIndexes]
            barcodeIds = barcodeIds[validLabels]
            xLocal = sumCols[validLabels] / validAreasFloat
            yLocal = sumRows[validLabels] / validAreasFloat
            meanMagnitude = (sumMagnitudes[validLabels] / validAreasFloat).astype(np.float32)
            if not filterSummary:
                maxMagnitude = maxMagnitudes[validLabels]
                meanDistance = (sumDistances[validLabels] / validAreasFloat).astype(np.float32)
            minDistance = minDistances[validLabels]

        if len(validLabels):
            # The crop filter works on the image's own frame. Apply the
            # full-frame offset in float64 before rounding to float32.
            offX, offY = crop_offset
            insideCrop = crop_filter_mask(
                xLocal.astype(np.float32), yLocal.astype(np.float32),
                decodedImage.shape, cropWidth)
            x = (xLocal + offX).astype(np.float32)
            y = (yLocal + offY).astype(np.float32)
            z = np.full(len(validLabels), zIndex, dtype=np.float32)

            data = {
                'unique_id': validLabels.astype(np.int32, copy=False),
                'barcode_id': barcodeIds,
                'area': validAreas.astype(np.int16, copy=False),
                'mean_intensity': meanMagnitude,
                **({} if filterSummary else {'max_intensity': maxMagnitude,
                                              'mean_distance': meanDistance}),
                'min_distance': minDistance,
                'x': x,
                'y': y,
                'z': z,
                'fov': np.full(len(validLabels), fov, dtype=np.int32),
                'cell_index': np.full(len(validLabels), -1, dtype=np.int32)
            }

            if deferGlobalXY:
                data['global_z'] = z
            elif globalAligner is not None:
                # x, y already carry crop_offset (x, y) = (colStart,
                # rowStart): with an asymmetric per-FOV crop the two axes
                # differ, so a single scalar would skew every barcode by the
                # difference.
                centroids = np.stack([z, x, y], axis=1)
                globalCentroids = globalAligner.fov_coordinate_array_to_global(
                    fov, centroids)
                data['global_z'] = globalCentroids[:, 0]
                data['global_x'] = globalCentroids[:, 1]
                data['global_y'] = globalCentroids[:, 2]
            else:
                data['global_z'] = z
                data['global_x'] = x
                data['global_y'] = y

            if extractIntensityTraces:
                if pixelTraces is None:
                    raise ValueError(
                        'pixelTraces are required when '
                        'extractIntensityTraces=True')
                if grouped is not None:
                    for i, values in enumerate(stats[2 if reduced else 4:]):
                        data[f'intensity_{i}'] = values
                else:
                    for i in range(pixelTraces.shape[0]):
                        traceValues = pixelTraces[i].ravel()[positiveMask].astype(
                            np.float32, copy=False)
                        traceSums = np.bincount(
                            labelIds, weights=traceValues, minlength=maxLabel + 1)
                        data[f'intensity_{i}'] = (
                            traceSums[validLabels] / validAreasFloat).astype(
                                np.float32)
        else:
            insideCrop = np.zeros(0, dtype=bool)
            data = {
                'unique_id': np.array([], dtype=np.int32),
                'barcode_id': np.array([], dtype=np.int32),
                'area': np.array([], dtype=np.int16),
                'mean_intensity': np.array([], dtype=np.float32),
                'max_intensity': np.array([], dtype=np.float32),
                'mean_distance': np.array([], dtype=np.float32),
                'min_distance': np.array([], dtype=np.float32),
                'x': np.array([], dtype=np.float32),
                'y': np.array([], dtype=np.float32),
                'z': np.array([], dtype=np.float32),
                'fov': np.array([], dtype=np.int32),
                'cell_index': np.array([], dtype=np.int32),
                'global_z': np.array([], dtype=np.float32),
                'global_x': np.array([], dtype=np.float32),
                'global_y': np.array([], dtype=np.float32)
            }
            if filterSummary:
                del data['max_intensity'], data['mean_distance']
            if deferGlobalXY:
                del data['global_x'], data['global_y']
            if extractIntensityTraces and pixelTraces is not None:
                for i in range(pixelTraces.shape[0]):
                    data[f'intensity_{i}'] = np.array([], dtype=np.float32)

        # The native columns own their storage and the batched writer reads
        # them individually. Avoid consolidating a whole plane of traces.
        # Without an aligner the global columns alias x/y/z, so retain the
        # normal copy there to keep edits to each column independent.
        if grouped is not None and globalAligner is not None:
            df = pandas.DataFrame(data, copy=False)
        else:
            df = pandas.DataFrame(data)

        # Crop filter, on the image's own x (a column, against the image's
        # width) and y (a row, against its height). It used to compare x with
        # shape[0] and y with shape[1], which drops barcodes on a non-square
        # image.
        df = df[insideCrop]

        if outputLabels:
            return df, filteredLabels
            
        return df

    def extract_refactors(
            self, decodedImage, pixelMagnitudes, normalizedPixelTraces,
            extractBackgrounds=False, *, compact=False, componentLabels=None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Calculate the scale factors that would result in the mean
        on bit intensity for each bit to be equal.

        This code follows the legacy matlab decoder.

        If the scale factors for this decoder are not set to 1, then the
        calculated scale factors are dependent on the input scale factors
        used for the decoding.

        Caution the refactorAreaThreshold is set in 
        Optimize parameters['area_threshold']

        Args:
            decodedImage
            pixelMagnitudes
            normalizedPixelTraces
            extractBackgrounds: Also estimate the off-bit backgrounds.
            compact: Batch float32 2D spot measurements by bounding box.
            componentLabels: Optional labels already filtered with the same
                area threshold and edge exclusions as the decoded region.

        Returns:
             a tuple containing an array of the scale factors, an array
                of the backgrounds, and an array of the abundance of each
                barcode determined during the decoding. For the scale factors
                and the backgrounds, the i'th entry is the scale factor
                for bit i. If extractBackgrounds is false, the returned
                background array is all zeros.
        """

        labels = componentLabels
        if labels is None:
            labels = measure.label(decodedImage + 1)
            labels = morphology.remove_small_objects(
                labels, min_size=self.refactorAreaThreshold)
        elif labels.shape != decodedImage.shape:
            raise ValueError('Component labels and decoded image must have the same shape')

        packed = isinstance(normalizedPixelTraces, CalibrationTraces)
        if packed or (compact and decodedImage.ndim == 2 and normalizedPixelTraces.ndim == 3
                      and normalizedPixelTraces.dtype == pixelMagnitudes.dtype == np.float32):
            ids, means, minima = _component_traces(
                labels, decodedImage, pixelMagnitudes, normalizedPixelTraces, extractBackgrounds)
            return self._aggregate_refactors(ids, means, minima)

        # If no barcodes survive (e.g. an empty or out-of-tissue FOV), return
        # neutral values instead of failing on the empty regionprops tables
        # below: unit scale factors, zero backgrounds, zero barcode counts.
        if not labels.any():
            print('*** warning: no barcodes detected while refactoring ***')
            return (np.ones(self._bitCount), np.zeros(self._bitCount),
                    np.zeros(self._barcodeCount))

        # get props of decoded regions to find the barcode id
        properties = measure.regionprops_table(labels,
                    intensity_image = decodedImage,
                    properties=('area', 'intensity_mean'), # intensity_mean is just a way to get barcode id
                    cache=False)

        ids = properties['intensity_mean'].astype(int)

        # deal with the image intensity traces
        # annoying but to save time put the pixel mag and pixel traces together
        intensity_image = np.vstack([pixelMagnitudes.reshape(1,*pixelMagnitudes.shape),
                                     normalizedPixelTraces])
        intensity_image = np.moveaxis(intensity_image, 0,-1) # last axis needs to be channel axis

        # get the pixel values at each label region
        properties_traces = measure.regionprops_table(labels,
                    intensity_image = intensity_image,
                    properties=('area', 'image_intensity'), # for some reason need to call area first...
                    cache=False)

        # note again the first column is the pixel mag followed by pixel trace
        num_intensity_images = intensity_image.shape[-1] # num images is #bits + 1, first slice is the pixel mag followed by traces
        image_intensity_traces = [im.reshape(-1,num_intensity_images).T 
                                  for im in properties_traces['image_intensity']]
        # this returns #labels x numbits+1 x num_pixels in label
        # where a label is an identified spot

        means = np.array([np.mean(t[0] * t[1:], axis=1) for t in image_intensity_traces])
        minima = (np.array([np.min(t[0] * t[1:], axis=1) for t in image_intensity_traces])
                  if extractBackgrounds else None)
        return self._aggregate_refactors(ids, means, minima)

    def _aggregate_refactors(self, ids, means, minPixelTrace):
        """Combine spot measurements in label order for both extraction paths."""
        df = pandas.DataFrame({'barcode_id': ids})
        barcodesSeen = np.zeros(self._barcodeCount)
        vc = df['barcode_id'].value_counts()
        barcodesSeen[vc.index] = vc.values
        if minPixelTrace is not None:
            sumMinPixelTraces = np.zeros((self._barcodeCount, self._bitCount))
            # dataframe with barcode_id and min pixel trace
            df_min = pandas.concat([df,pandas.DataFrame(minPixelTrace)], 
                                   axis = 1)
            # for each barcode_id sum up the min pixel trace
            for bid, group in df_min.groupby('barcode_id'):
                num_bcs_in_group = len(group)

                if num_bcs_in_group > self.barcodesSeenThreshold: # ignore low abundance barcodes?
                    sumMinPixelTraces[bid] = group.iloc[:,1:].sum(axis = 0)

            offPixelTraces = sumMinPixelTraces.copy() # necessary?
            offPixelTraces[self._decodingMatrix > 0] = np.nan

            # if some barcodes are not seen don't include them
            # see also this step for the intensity refactoring...
            offPixelTraces[offPixelTraces == 0] = np.nan

            offBitIntensity = np.nansum(offPixelTraces, axis = 0) / np.sum(
                (self._decodingMatrix == 0) * barcodesSeen[:, None], axis = 0)
            backgroundRefactors = offBitIntensity
        else:
            backgroundRefactors = np.zeros(self._bitCount)

        # back to calculating refactors
        # this is mean of pixelmag * pixeltrace for every pixel
        meanPixelTrace = means - backgroundRefactors
        normPixelTrace = meanPixelTrace/np.linalg.norm(meanPixelTrace, axis = 1)[:,None]

        # dataframe with the barcode id and norm pixel trace
        df_npt = pandas.concat([df, pandas.DataFrame(normPixelTrace)], axis = 1)

        sumPixelTraces = np.zeros((self._barcodeCount, self._bitCount))
        # for each barcode get the average pixel trace
        for bid, group in df_npt.groupby('barcode_id'):
            num_bcs_in_group = len(group)

            if num_bcs_in_group > self.barcodesSeenThreshold: # ignore low abundance barcodes?
                sumPixelTraces[bid] = group.iloc[:,1:].sum(axis = 0)/num_bcs_in_group

        sumPixelTraces[self._decodingMatrix == 0] = np.nan

        # add extra step here to deal with barcodes we don't see
        # relevant for large codebooks??
        sumPixelTraces[sumPixelTraces == 0] = np.nan

        onBitIntensity = np.nanmean(sumPixelTraces, axis = 0)
        refactors = onBitIntensity/np.mean(onBitIntensity)

        return refactors, backgroundRefactors, barcodesSeen

    def _calculate_normalized_barcodes(self, ignoreBlanks=False):
        """Normalize the barcodes present in the provided codebook so that
        their L2 norm is 1.

        The dot product of a normalized pixel trace with a row of this matrix
        is therefore the cosine similarity, which is what makes the distance
        sqrt(2(1-cos)) meaningful. For a constant-weight codebook -- every
        MHD4 codeword here has weight 4, so norm exactly 2 -- this is a single
        global factor and cannot change which codeword wins; it sets the
        distance SCALE that distanceThreshold is compared against. It is
        computed once at construction, so it costs nothing at decode time.
        The structure it hides is exploited instead by the sparse backend,
        which sums the 4 on-bits directly (see _try_sparse_decode).

        An includeErrors branch used to live here, adding every single-bit
        flip of every codeword. It was dead -- the one call site passes no
        arguments -- and also broken: it returned a 3D array, (barcodes, 1+bits,
        bits), which no caller could have matmul'd against a pixel trace.

        Args:
            ignoreBlanks: Flag to set if the barcodes corresponding to blanks
                should be ignored. If True, barcodes corresponding to a name
                that contains 'Blank' are ignored.
        Returns:
            A 2d numpy array where each row is a normalized barcode and each
                column is the corresponding normalized bit value.
        """
        barcodeSet = self._codebook.get_barcodes(ignoreBlanks=ignoreBlanks)
        return np.array([normalize(x) for x in barcodeSet])
    
        
