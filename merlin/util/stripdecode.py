"""Process row strips with the usual MERlin camera-space sampling and filters."""
from contextlib import contextmanager
from functools import lru_cache
import hashlib
from math import prod
from time import perf_counter
from typing import NamedTuple

import cv2
import numpy as np

from merlin.util import aberration

try:
    from merlin.util import _strip_warp
except ImportError:
    _strip_warp = None

try:
    from merlin.util import _spot_fit
except ImportError:
    _spot_fit = None


class UnsupportedStripInput(ValueError):
    """The recipe or source requires full-plane preprocessing."""


@lru_cache(maxsize=128)
def _axis_plan(length, shift):
    positions = np.arange(length, dtype=np.float64) + shift
    lower = np.floor(positions)
    fractions = positions - lower
    left = lower.astype(np.int32)
    right = np.ceil(positions).astype(np.int32)
    for indexes in (left, right):
        indexes[(indexes < 0) | (indexes >= length)] = -1
    return left, right, fractions


@lru_cache(maxsize=64)
def _column_terms(width, xx, yx):
    cols = np.arange(width, dtype=np.float64)
    return cols * xx, cols * yx


@lru_cache(maxsize=4)
def _affine_blocks(height, width, xx, xy, tx, yx, yy, ty):
    """Cache a source origin per 32 columns for near-identity color transforms.

    Verify the whole block, including samples near integer boundaries.
    A negative x selects scalar sampling for blocks crossing source rows,
    skipped/repeated columns, or the left edge. Limit temporary maps to 64 rows.
    """
    blocks = np.empty((height, width // 32, 2), dtype=np.int32)
    if width < 32:
        return blocks
    n = 32 * (width // 32)
    col_x, col_y = _column_terms(n, xx, yx)
    columns = np.arange(32, dtype=np.int32)
    for start in range(0, height, 64):
        rows = np.arange(start, min(start + 64, height), dtype=np.float64)[:, None]
        x = np.floor(col_x + xy * rows + tx).astype(np.int32).reshape(len(rows), -1, 32)
        y = np.floor(col_y + yy * rows + ty).astype(np.int32).reshape(x.shape)
        valid = (x == x[:, :, :1] + columns).all(axis=2) & (y == y[:, :, :1]).all(axis=2)
        blocks[start:start+64, :, 0] = np.where(valid, x[:, :, 0], -1)
        blocks[start:start+64, :, 1] = y[:, :, 0]
    return blocks


def _camera_copy(image):
    """Use a vectorized reversal when the camera flipped a contiguous frame."""
    if image.dtype == np.uint16 and image.strides == (image.shape[1] * 2, -2):
        return cv2.flip(image[:, ::-1], 1)
    return np.ascontiguousarray(image)


def _chromatic_matrix(color, correction):
    if correction is None or type(correction) is aberration.IdentityChromaticCorrector:
        return None
    transforms = correction.transformations[correction.referenceColor]
    if color == correction.referenceColor or color not in transforms:
        return None
    return transforms[color].params


def _chromatic_inputs(image, color, correction):
    """Return a source image and optional native affine parameters."""
    matrix = _chromatic_matrix(color, correction)
    if matrix is None:
        return image, None
    if (image.dtype != np.uint16 or matrix.shape != (3, 3)
            or not np.array_equal(matrix[2], [0, 0, 1])
            or not np.isfinite(matrix[:2]).all()
            or np.max(np.abs(matrix[:2])) * (sum(image.shape) + 1) >= 1e8):
        return correction.transform_image(image, color), None
    source = _camera_copy(image)
    height, width = source.shape
    coefficients = np.ascontiguousarray(matrix[:2], dtype=np.float64)
    col_x, col_y = _column_terms(width, coefficients[0, 0], coefficients[1, 0])
    blocks = _affine_blocks(height, width, *coefficients.ravel())
    return source, (coefficients, col_x, col_y, blocks)


def _correct_full(source, coefficients, col_x, col_y, blocks):
    height, width = source.shape
    output = np.empty(source.shape, dtype=np.float64)
    low, high = _strip_warp.affine_u16(
        source, height, width, coefficients, col_x, col_y, blocks, output)
    # Match skimage's constant-zero clipping for finite uint16 sources.
    # Extend the range to include zero only when it occurs in the result.
    minimum = 0.0 if low == 0 else float(source.min())
    maximum = float(source.max())
    if low < minimum or high > maximum:
        np.clip(output, minimum, maximum, out=output)
        low = min(max(low, minimum), maximum)
        high = min(max(high, minimum), maximum)
    return output, (low, high)


def _round_shift(mapping):
    matrix = mapping.params
    if (matrix.shape != (3, 3) or matrix[2, 2] != 1
            or not np.array_equal(matrix[:, :2], np.eye(3)[:, :2])
            or not np.isfinite(matrix[:2, 2]).all()
            or np.any(np.abs(matrix[:2, 2]) >= 1e8)):
        raise UnsupportedStripInput("Row-strip decoding needs a pure round translation")
    return tuple(map(float, matrix[:2, 2]))


class _Translation:
    def __init__(self, image, mapping, extrema=None):
        if image.ndim != 2 or image.dtype not in (np.dtype("uint16"), np.dtype("float64")):
            raise UnsupportedStripInput("Row-strip decoding needs uint16 or float64 2D readouts")
        self.image = _camera_copy(image)
        self.height, self.width = image.shape
        self.shift = _round_shift(mapping)
        dx, dy = self.shift
        self.identity = dx == 0 and dy == 0
        if self.identity:
            return
        self.x = _axis_plan(self.width, dx)
        self.y = _axis_plan(self.height, dy)
        self.scratch = np.empty(2 * self.width, dtype=np.float64)
        if extrema is None:
            # Camera flips can leave negative strides on the original frame.
            # Reduce the contiguous copy we already use for sampling.
            extrema = float(self.image.min()), float(self.image.max())
        self.minimum, self.maximum = extrema
        if not np.isfinite((self.minimum, self.maximum)).all():
            raise UnsupportedStripInput("Row-strip decoding requires finite readouts")
        # scikit-image admits zero into the clipping range only if it
        # occurs in the output. Check the interpolation support globally.
        if self.minimum > 0 or self.maximum < 0:
            for left, right, weight in (self.x, self.y):
                if np.any((left < 0) & ((right < 0) | (weight == 0))):
                    self.minimum = min(self.minimum, 0.0)
                    self.maximum = max(self.maximum, 0.0)
                    break

    def read(self, first, last, *, out=None):
        if out is None:
            out = np.empty((last - first, self.width), dtype=np.float32)
        if self.identity:
            out[:] = self.image[first:last]
            return out
        y = tuple(axis[first:last] for axis in self.y)
        _strip_warp.translate_strip(
            self.image, self.height, self.width, last - first, self.image.itemsize,
            *self.x, *y, self.scratch, self.minimum, self.maximum, out)
        return out

    def sample(self, rows, cols):
        """Sample registered raw pixels before float32 filtering.

        Chromatic calibration needs the camera's original precision. Apply
        exactly the horizontal then vertical interpolation from read(), but
        keep corrected floating channels in double precision.
        """
        if self.identity:
            return self.image[rows, cols]
        left, right, dx = (a[cols] for a in self.x)
        top, bottom, dy = (a[rows] for a in self.y)

        def horizontal(y):
            a = np.where((y < 0) | (left < 0), 0, self.image[y, left])
            b = np.where((y < 0) | (right < 0), 0, self.image[y, right])
            return (1.0 - dx) * a + dx * b

        values = (1.0 - dy) * horizontal(top) + dy * horizontal(bottom)
        np.clip(values, self.minimum, self.maximum, out=values)
        return values.astype(self.image.dtype, copy=False)


class _AffineRows:
    """Feed affine rows into the translation while they are still in cache."""

    def __init__(self, source, mapping, affine):
        self.image = source
        self.mapping = mapping
        self.affine = affine
        self.bounds = float(source.min()), float(source.max())
        height, width = source.shape
        dx, dy = _round_shift(mapping)
        self.x = _axis_plan(width, dx)
        self.y = _axis_plan(height, dy)
        self.scratch = np.empty(3 * width, dtype=np.float64)
        self.full = None
        self.zero = abs(dx) >= 1 or abs(dy) >= 1

    def read(self, first, last, *, required_columns=slice(None), out=None):
        """Only the requested columns are guaranteed to be clipped correctly."""
        if self.full is not None:
            return self.full.read(first, last, out=out)
        height, width = self.image.shape
        if out is None:
            out = np.empty((last - first, width), dtype=np.float32)
        y = tuple(axis[first:last] for axis in self.y)
        low, high = _strip_warp.affine_translate(
            self.image, height, width, last - first, *self.affine,
            *self.x, *y, self.scratch, out)
        # A zero elsewhere in the affine image can relax the camera minimum.
        # If this strip might need clipping, resolve it on the full frame.
        if 0 < low < self.bounds[0] or high > self.bounds[1]:
            return self._fallback(first, last, out)
        # The global corrected range contains the local one. Rounding to
        # float32 is monotone. A shift of at least one pixel guarantees
        # zero padding somewhere, so translation then has a zero lower bound.
        if ((not self.zero and out[:, required_columns].min() < np.float32(low))
                or out.max() > np.float32(high)):
            return self._fallback(first, last, out)
        return out

    def _fallback(self, first, last, out):
        self.image, extrema = _correct_full(self.image, *self.affine)
        self.full = _Translation(self.image, self.mapping, extrema)
        return self.full.read(first, last, out=out)


def _chromatic_frame(image, color, correction):
    source, affine = _chromatic_inputs(image, color, correction)
    if affine is None:
        return source, None
    return _correct_full(source, *affine)


class _SinglePassRows:
    """Sample a composed output-to-camera map once, only for opt-in Decode."""

    def __init__(self, image, chromatic, mapping):
        if not hasattr(_strip_warp, 'affine_strip'):
            raise UnsupportedStripInput('Rebuild the native strip extension for single_pass_warp')
        if (image.ndim != 2 or image.dtype != np.uint16 or chromatic.shape != (3, 3)
                or not np.array_equal(chromatic[2], [0, 0, 1])):
            raise UnsupportedStripInput('single_pass_warp requires 2D uint16 camera frames '
                                        'and affine chromatic correction')
        _round_shift(mapping)
        # Both matrices are inverse maps. A registered output pixel first
        # maps to the corrected frame, then to a raw camera coordinate.
        matrix = np.asarray(chromatic, dtype=np.float64) @ mapping.params
        self.matrix = np.ascontiguousarray(matrix[:2])
        if (not np.isfinite(self.matrix).all()
                or np.max(np.abs(self.matrix)) * (sum(image.shape) + 1) >= 1e8):
            raise UnsupportedStripInput('Invalid composed transform for single_pass_warp')
        self.image = _camera_copy(image)
        h, w = image.shape
        self.x, self.y = _column_terms(w, matrix[0, 0], matrix[1, 0])
        # Match constant-zero warp clipping over the full frame, even for
        # a cropped strip. Each affine axis reaches its extrema at corners.
        x = self.x[[0, -1]] + np.array([[0.], [matrix[0, 1] * (h - 1)]]) + matrix[0, 2]
        y = self.y[[0, -1]] + np.array([[0.], [matrix[1, 1] * (h - 1)]]) + matrix[1, 2]
        zero = x.min() <= -1 or x.max() >= w or y.min() <= -1 or y.max() >= h
        self.minimum = 0 if zero else self.image.min()

    def read(self, first, last, *, out=None):
        h, w = self.image.shape
        if out is None:
            out = np.empty((last - first, w), dtype=np.float32)
        _strip_warp.affine_strip(self.image, h, w, self.matrix, self.x, self.y, first, last, out)
        if self.minimum:
            np.maximum(out, self.minimum, out=out)
        return out


def _channel_plan(image, color, correction, mapping, *, stream, single_pass_warp=False):
    if single_pass_warp:
        matrix = _chromatic_matrix(color, correction)
        if matrix is not None:
            return _SinglePassRows(image, matrix, mapping)
        return _Translation(image, mapping)
    if stream and hasattr(_strip_warp, 'affine_translate'):
        source, affine = _chromatic_inputs(image, color, correction)
        if affine is not None:
            return _AffineRows(source, mapping, affine)
        return _Translation(source, mapping)
    corrected, extrema = _chromatic_frame(image, color, correction)
    return _Translation(corrected, mapping, extrema)


@lru_cache(maxsize=1)
def _matching_fit_arithmetic():
    """Check the compiler's reduction order against this NumPy build."""
    from merlin.util import registration
    windows = np.random.default_rng(74).normal(size=(24, 6, 6))
    xy = np.column_stack((np.full(24, 2), 6 * np.arange(24) + 2)).astype(np.int32)
    result = _spot_fit.centers(windows.reshape(-1, 6), xy, 0., 0., 0., 0.)
    return result == registration.radial_centers(windows).tobytes()


def _plane_shape(plans):
    shape = plans[0].image.shape
    if any(p.image.shape != shape for p in plans):
        raise UnsupportedStripInput("All strip inputs must share the same shape")
    return (len(plans), *shape)


class RegisteredPlane:
    """Hold the corrected channels and translation plans for one plane."""

    def __init__(self, plans):
        self.plans = plans
        self.shape = _plane_shape(plans)

    def patches(self, channels, rows, cols):
        """Gather only the neighborhoods used for chromatic calibration."""
        out = np.empty((len(channels), rows.shape[1], cols.shape[2]), np.float64)
        for c in np.unique(channels):
            keep = channels == c
            out[keep] = self.plans[c].sample(rows[keep], cols[keep])
        return out

    def refine(self, channels, x, y):
        """Fit unfiltered windows, preserving the order of the on bits."""
        from merlin.util import registration
        result = np.empty((len(x), 2), dtype=np.float64)
        if (_spot_fit is not None and _matching_fit_arithmetic()
                and all(plan.image.flags.aligned for plan in self.plans)):
            xy = np.column_stack((x, y)).astype(np.int32)
            for c in np.unique(channels):
                plan = self.plans[c]
                bounds = (0., 0.) if plan.identity else (plan.minimum, plan.maximum)
                keep = channels == c
                fits = _spot_fit.centers(plan.image, xy[keep], *plan.shift, *bounds)
                result[keep] = np.frombuffer(fits, np.float64).reshape(-1, 2)
            fallback = ~np.isfinite(result).all(axis=1)
        else:
            fallback = np.ones(len(x), dtype=bool)
        if fallback.any():
            delta = np.arange(-2, 4)
            rows = y[fallback, None, None] + delta[:, None]
            cols = x[fallback, None, None] + delta
            windows = self.patches(channels[fallback], rows, cols)
            result[fallback] = registration.radial_centers(windows)
        return result


def _check_preprocess(task, correction):
    from merlin.analysis.preprocess import DeconvolutionPreprocess
    from merlin.analysis.warp import FiducialCorrelationWarp

    if _strip_warp is None:
        raise RuntimeError("Row-strip decoding needs the native MERlin extension. "
                           "Reinstall MERlin with a C compiler to build it.")
    if (type(task) is not DeconvolutionPreprocess
            or type(task.warpTask) is not FiducialCorrelationWarp
            or task.warpTask.parameters["register_3d"]
            or task.warpTask.parameters["boundary_smooth"]
            or task.parameters.get("hot_pixel_task")):
        raise UnsupportedStripInput(
            "Row-strip decoding requires standard 2D FiducialCorrelationWarp "
            "and DeconvolutionPreprocess without boundary smoothing or hot-pixel correction")
    if task._fftHighPassSigma or (task._thresholdSubtractMode != "none" and task._thresholdSubtractN):
        raise UnsupportedStripInput("Row-strip decoding requires local spatial filters")
    if task._deconIterations > 0 and task._deconSigma > 0 and task.parameters["decon_filter_size"] > 0:
        raise UnsupportedStripInput("Row-strip decoding requires deconvolution to be disabled")
    if correction is not None and type(correction) not in (
            aberration.IdentityChromaticCorrector, aberration.RigidChromaticCorrector):
        raise UnsupportedStripInput("Row-strip decoding requires rigid or identity chromatic correction")


def supports_preprocess(task, correction):
    """Check eligibility before opening any read-ahead streams."""
    if _strip_warp is None:
        return False
    try:
        _check_preprocess(task, correction)
    except UnsupportedStripInput:
        return False
    return True


@lru_cache(maxsize=4)
def _highpass13_weights(width, optimized):
    """Check this OpenCV build's accumulation order against the fused filter."""
    if not hasattr(_strip_warp, "highpass13") or not optimized or width % 16:
        return None
    kernel = cv2.getGaussianKernel(13, 3, cv2.CV_32F)
    trial = np.random.default_rng(81).uniform(0, 65535, (33, width)).astype(np.float32)
    expected = trial - cv2.GaussianBlur(trial, (13, 13), 3, borderType=cv2.BORDER_REPLICATE)
    _strip_warp.highpass13(kernel, trial, *trial.shape)
    if np.array_equal(trial.view(np.uint32), expected.view(np.uint32)):
        return kernel
    return None


@lru_cache(maxsize=4)
def _lowpass5_weights(width):
    """Check the build's rounding for both passes of the 5-tap filter."""
    weights = cv2.getGaussianKernel(5, 1, cv2.CV_32F)
    high = cv2.getGaussianKernel(13, 3, cv2.CV_32F)
    trial = np.random.default_rng(42).uniform(0, 65535, (33, width)).astype(np.float32)
    residual = trial - cv2.GaussianBlur(trial, (13, 13), 3, borderType=cv2.BORDER_REPLICATE)
    expected = cv2.GaussianBlur(residual, (5, 5), 1, borderType=cv2.BORDER_REPLICATE)
    np.maximum(expected, 0, out=expected)
    actual = np.empty_like(trial)
    _strip_warp.filter_band(high, trial, *trial.shape, weights, actual, 0, 0, *actual.shape)
    if np.array_equal(actual.view(np.uint32), expected.view(np.uint32)):
        return weights
    return None


def _filter_band(task, image, weights, region, out):
    """Try to emit a clipped band directly from the native Gaussian rows."""
    if (not hasattr(_strip_warp, "filter_band") or not task._highPassClip
            or task._clipStage != "lowpass" or task._lowPassSigma not in (0, 1, None)
            or out is None or out.dtype != np.float32 or not out.flags.c_contiguous
            or not isinstance(region, tuple) or len(region) != 2
            or not all(isinstance(s, slice) and s.step in (None, 1) for s in region)
            or image[region].shape != out.shape or not out.size):
        return False
    low = None
    if task._lowPassSigma:
        low = _lowpass5_weights(image.shape[1])
        if low is None:
            return False
    y, x = (s.indices(n)[0] for s, n in zip(region, image.shape))
    _strip_warp.filter_band(weights, image, *image.shape, low, out, y, x, *out.shape)
    return True


def _filter_strip(task, image, *, region=None, out=None):
    """Apply only the local stages allowed by _check_preprocess.

    Translation returns a private float32 buffer. Reuse it for the
    high-pass residual and clipping, preserving the order of both blurs.
    """
    if task._highPassSigma:
        sigma = task._highPassSigma
        weights = (_highpass13_weights(image.shape[1], cv2.useOptimized())
                   if sigma == 3 and image.shape[0] >= 13 else None)
        if weights is not None:
            if _filter_band(task, image, weights, region, out):
                return out
            _strip_warp.highpass13(weights, image, *image.shape)
        else:
            size = int(2 * np.ceil(2 * sigma) + 1)
            blurred = cv2.GaussianBlur(image, (size, size), sigma, borderType=cv2.BORDER_REPLICATE)
            np.subtract(image, blurred, out=image)
        if task._highPassClip and task._clipStage == "highpass":
            np.maximum(image, 0, out=image)
    if task._lowPassSigma:
        sigma = task._lowPassSigma
        size = int(2 * np.ceil(2 * sigma) + 1)
        image = cv2.GaussianBlur(image, (size, size), sigma, borderType=cv2.BORDER_REPLICATE)
    # Rectification after the last blur is pointwise. Skip the halo and
    # write directly into the decoder band instead of making a second pass.
    if region is not None:
        image = image[region]
    if task._highPassClip and task._clipStage == "lowpass":
        return np.maximum(image, 0, out=image if out is None else out)
    if out is not None:
        np.copyto(out, image)
        return out
    return image


def _load_plans(task, fov, z, correction, raw_reader, *, stream, single_pass_warp=False):
    """Load each bit once, in codebook order, and plan its sampling."""
    _check_preprocess(task, correction)
    dataset = task.dataSet
    z_position = dataset.z_index_to_position(z)
    org = dataset.get_data_organization()
    channels = [org.get_data_channel_for_bit(bit) for bit in task.get_codebook().get_bit_names()]
    if raw_reader is None:
        raw_reader = dataset.get_raw_image
    # This 2D warp stores every data channel in one offsets file per FOV.
    mappings = task.warpTask.get_transformation(fov)
    plans = []
    for channel in channels:
        raw = raw_reader(channel, fov, z_position)
        color = org.get_data_channel_color(channel)
        mapping = mappings[channel]
        plans.append(_channel_plan(raw, color, correction, mapping, stream=stream,
                                   single_pass_warp=single_pass_warp))
        del raw
    return plans


def prepare_plane(task, fov, z, correction, raw_reader=None):
    """Keep double-precision corrected images for Optimize's later patch fits."""
    return RegisteredPlane(_load_plans(task, fov, z, correction, raw_reader, stream=False))


class _ReferenceEntry(NamedTuple):
    next_use: tuple
    signature: tuple
    pixels: np.ndarray


class ReferencePlaneCache:
    """Keep filtered reference channels until their next scheduled use in Optimize.

    One loop, one worker. Draws guide eviction only. Check the actual sampling
    inputs before every reuse, even when a task resumes partway through a round.
    """

    def __init__(self, budget_bytes, draws):
        self.budget = budget_bytes
        self._entries = {}
        self._next = {}
        previous = {}
        for i, pairs in enumerate(draws):
            for j, pair in enumerate(map(tuple, pairs)):
                if pair in previous and previous[pair] != i:
                    self._next[previous[pair], pair] = (i, j)
                previous[pair] = i

    def start_round(self, i):
        self._round = i
        # A resume can skip draws or entire rounds.
        self._entries = {k: v for k, v in self._entries.items() if v.next_use[0] >= i}

    def _make_room(self, size, following):
        # Bypass this plane if every resident plane will be needed sooner.
        free = self.budget - sum(e.pixels.nbytes for e in self._entries.values())
        victims = []
        for key in sorted(self._entries, key=lambda k: self._entries[k].next_use, reverse=True):
            if free >= size or self._entries[key].next_use <= following:
                break
            victims.append(key)
            free += self._entries[key].pixels.nbytes
        if free < size:
            return False
        for key in victims:
            del self._entries[key]
        return True

    @staticmethod
    def _signature(task, prepared, indices, crop, height):
        # Hash the contiguous camera pixels only for a candidate or a hit.
        # The current intensity calibration is applied after these filters.
        channels = []
        for i in indices:
            plan = prepared.plans[i]
            channels.append((i, plan.shift, plan.image.dtype, hashlib.sha256(plan.image).digest()))
        return (prepared.shape, crop, height, task._highPassSigma, task._lowPassSigma,
                task._highPassClip, task._clipStage, cv2.useOptimized(), tuple(channels))

    @contextmanager
    def bands(self, pair, task, prepared, indices, crop, height):
        """Yield per-bit sources or destinations. Publish only complete planes."""
        following = self._next.get((self._round, pair))
        entry = self._entries.pop(pair, None)
        r0, r1, c0, c1 = crop
        shape = (len(indices), r1 - r0, c1 - c0)
        size = prod(shape) * np.dtype(np.float32).itemsize
        if not indices or size > self.budget:
            yield {}, {}
            return

        signature = None
        if entry is not None:
            signature = self._signature(task, prepared, indices, crop, height)
            if entry.signature != signature:
                entry = None
        if entry is not None:
            pixels = entry.pixels
            yield dict(zip(indices, pixels)), {}
        elif following is not None and self._make_room(size, following):
            if signature is None:
                signature = self._signature(task, prepared, indices, crop, height)
            pixels = np.empty(shape, np.float32)
            yield {}, dict(zip(indices, pixels))
        else:
            yield {}, {}
            return
        if following is not None:
            self._entries[pair] = _ReferenceEntry(following, signature, pixels)


def decode_plane(task, fov, z, correction, crop, height, decode_band, raw_reader=None,
                 *, prepared=None, direct_traces=False, single_pass_warp=False,
                 filtered_in=None, filtered_out=None):
    """Decode through row bands and return whole-plane arrays and preprocessing time.

    The callback receives a reusable band and its slice in output coordinates.
    With direct_traces the callback also receives a view of the final
    trace array. Other outputs are copied before reusing the band.
    Optimize can retain the prepared plane to sample raw neighborhoods later.
    filtered_in and filtered_out map reference bits to float32 crops, before
    intensity calibration. Never give the decoder a view into cached pixels.
    """
    started = perf_counter()
    if prepared is None:
        plans = _load_plans(task, fov, z, correction, raw_reader, stream=True,
                            single_pass_warp=single_pass_warp)
        image_height, image_width = _plane_shape(plans)[1:]
    else:
        if single_pass_warp:
            raise UnsupportedStripInput('single_pass_warp cannot resample a prepared plane')
        plans = prepared.plans
        image_height, image_width = prepared.shape[1:]
    r0, r1, c0, c1 = crop if crop is not None else (0, image_height, 0, image_width)
    rows, cols = r1 - r0, c1 - c0
    halo = sum(int(np.ceil(2 * (sigma or 0))) for sigma in (task._highPassSigma, task._lowPassSigma))
    # The filters cannot carry values from beyond the halo into the crop.
    # Ignore padding there when deciding if translation needs global clipping.
    required_columns = slice(max(0, c0 - halo), min(image_width, c1 + halo))
    processing_seconds = perf_counter() - started
    plane = None
    traces = np.empty((len(plans), rows, cols), np.float32) if direct_traces else None
    # A flat allocation keeps even the shorter final band contiguous.
    buffer = np.empty(len(plans) * min(height, rows) * cols, dtype=np.float32)
    # Save the raw, translated overlap before a filter can mutate its input.
    # Only one channel needs a full working strip. Limit the per-channel
    # cache to a single strip boundary, even for unusually large blurs.
    reuse = 0 < 2 * halo <= height < rows
    if reuse:
        saved = np.empty((len(plans), 2 * halo, image_width), dtype=np.float32)
        scratch = np.empty((min(image_height, height + 2 * halo), image_width), dtype=np.float32)
    common = 0
    for row in range(0, rows, height):
        started = perf_counter()
        stop = min(rows, row + height)
        first = max(0, r0 + row - halo)
        last = min(image_height, r0 + stop + halo)
        inner = slice(r0 + row - first, r0 + stop - first)
        band = buffer[:len(plans) * (stop - row) * cols].reshape(
            len(plans), stop - row, cols)
        region = (inner, slice(c0, c1))
        # The next strip begins at r0 + stop - halo. At the bottom of
        # the image the overlap may contain the entire last short strip.
        keep = last - (r0 + stop - halo) if reuse and stop < rows else 0
        for index, plan in enumerate(plans):
            if filtered_in and index in filtered_in:
                band[index] = filtered_in[index][row:stop]
                continue
            options = {'required_columns': required_columns} if isinstance(plan, _AffineRows) else {}
            if reuse:
                aligned = scratch[:last - first]
                if common:
                    aligned[:common] = saved[index, :common]
                if first + common < last:
                    plan.read(first + common, last, out=aligned[common:], **options)
                if keep:
                    saved[index, :keep] = aligned[-keep:]
            else:
                aligned = plan.read(first, last, **options)
            _filter_strip(task, aligned, region=region, out=band[index])
            if filtered_out and index in filtered_out:
                filtered_out[index][row:stop] = band[index]
        common = keep
        processing_seconds += perf_counter() - started

        region_rows = slice(row, stop)
        trace_view = traces[:, region_rows, :] if direct_traces else None
        if direct_traces:
            decoded = decode_band(band, region_rows, trace_view)
        else:
            decoded = decode_band(band, region_rows)
        if plane is None:
            plane = tuple(traces if i == 2 and traces is not None else
                          None if data is None else
                          np.empty((*data.shape[:-2], rows, cols), dtype=data.dtype)
                          for i, data in enumerate(decoded))
        for full, part in zip(plane, decoded):
            if full is None:
                continue
            # A sparse fallback can return an independent trace array,
            # even after some blocks have written to the shared plane.
            if full is traces and part is trace_view:
                continue
            full[..., region_rows, :] = part
        del band, decoded
    return plane, processing_seconds
