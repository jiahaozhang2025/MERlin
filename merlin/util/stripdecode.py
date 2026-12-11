"""Process row strips with the usual MERlin camera-space sampling and filters."""
from functools import lru_cache
from time import perf_counter

import numpy as np
from skimage.transform._warps import _clip_warp_output

from merlin.util import aberration

try:
    from merlin.util import _strip_warp
except ImportError:
    _strip_warp = None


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


def _chromatic_frame(image, color, correction):
    if correction is None or type(correction) is aberration.IdentityChromaticCorrector:
        return image
    transforms = correction.transformations[correction.referenceColor]
    if color == correction.referenceColor or color not in transforms:
        return image
    matrix = transforms[color].params
    if (image.dtype != np.uint16 or matrix.shape != (3, 3)
            or not np.array_equal(matrix[2], [0, 0, 1])
            or not np.isfinite(matrix[:2]).all()
            or np.max(np.abs(matrix[:2])) * (sum(image.shape) + 1) >= 1e8):
        return correction.transform_image(image, color)
    source = np.ascontiguousarray(image)
    height, width = source.shape
    coefficients = np.ascontiguousarray(matrix[:2], dtype=np.float64)
    col_x, col_y = _column_terms(width, coefficients[0, 0], coefficients[1, 0])
    output = np.empty(source.shape, dtype=np.float64)
    _strip_warp.affine_u16(source, height, width, coefficients, col_x, col_y, output)
    _clip_warp_output(image, output, "constant", 0, True)
    return output


class _Translation:
    def __init__(self, image, mapping):
        matrix = mapping.params
        if (matrix.shape != (3, 3) or matrix[2, 2] != 1
                or not np.array_equal(matrix[:, :2], np.eye(3)[:, :2])
                or not np.isfinite(matrix[:2, 2]).all()
                or np.any(np.abs(matrix[:2, 2]) >= 1e8)):
            raise ValueError("Row-strip decoding needs a pure round translation")
        if image.ndim != 2 or image.dtype not in (np.dtype("uint16"), np.dtype("float64")):
            raise ValueError("Row-strip decoding needs uint16 or float64 2D readouts")
        self.image = np.ascontiguousarray(image)
        self.height, self.width = image.shape
        dx, dy = matrix[:2, 2]
        self.identity = dx == 0 and dy == 0
        if self.identity:
            return
        self.x = _axis_plan(self.width, float(dx))
        self.y = _axis_plan(self.height, float(dy))
        self.scratch = np.empty(2 * self.width, dtype=np.float64)
        self.minimum, self.maximum = float(image.min()), float(image.max())
        if not np.isfinite((self.minimum, self.maximum)).all():
            raise ValueError("Row-strip decoding requires finite readouts")
        # scikit-image admits zero into the clipping range only if it
        # occurs in the output. Check the interpolation support globally.
        if self.minimum > 0 or self.maximum < 0:
            for left, right, weight in (self.x, self.y):
                if np.any((left < 0) & ((right < 0) | (weight == 0))):
                    self.minimum = min(self.minimum, 0.0)
                    self.maximum = max(self.maximum, 0.0)
                    break

    def read(self, first, last):
        if self.identity:
            return self.image[first:last]
        output = np.empty((last - first, self.width), dtype=np.float64)
        y = tuple(axis[first:last] for axis in self.y)
        _strip_warp.translate_strip(
            self.image, self.height, self.width, last - first, self.image.itemsize,
            *self.x, *y, self.scratch, output)
        np.clip(output, self.minimum, self.maximum, out=output)
        return output.astype(self.image.dtype, copy=False)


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
        raise ValueError("Row-strip decoding requires standard 2D FiducialCorrelationWarp "
                         "and DeconvolutionPreprocess without boundary smoothing or hot-pixel correction")
    if task._fftHighPassSigma or (task._thresholdSubtractMode != "none" and task._thresholdSubtractN):
        raise ValueError("Row-strip decoding requires local spatial filters")
    if task._deconIterations > 0 and task._deconSigma > 0 and task.parameters["decon_filter_size"] > 0:
        raise ValueError("Row-strip decoding requires deconvolution to be disabled")
    if correction is not None and type(correction) not in (
            aberration.IdentityChromaticCorrector, aberration.RigidChromaticCorrector):
        raise ValueError("Row-strip decoding requires rigid or identity chromatic correction")


def decode_plane(task, fov, z, correction, crop, height, decode_band):
    """Decode through row bands and return whole-plane arrays and preprocessing time.

    The callback takes the band stack and its slice in output coordinates.
    """
    started = perf_counter()
    _check_preprocess(task, correction)
    dataset = task.dataSet
    z_position = dataset.z_index_to_position(z)
    org = dataset.get_data_organization()
    channels = [org.get_data_channel_for_bit(bit) for bit in task.get_codebook().get_bit_names()]
    plans = []
    for channel in channels:
        raw = dataset.get_raw_image(channel, fov, z_position)
        color = org.get_data_channel_color(channel)
        corrected = _chromatic_frame(raw, color, correction)
        plans.append(_Translation(corrected, task.warpTask.get_transformation(fov, channel)))
        del raw, corrected

    image_height, image_width = plans[0].image.shape
    r0, r1, c0, c1 = crop if crop is not None else (0, image_height, 0, image_width)
    rows, cols = r1 - r0, c1 - c0
    halo = sum(int(np.ceil(2 * (sigma or 0))) for sigma in (task._highPassSigma, task._lowPassSigma))
    processing_seconds = perf_counter() - started
    plane = None
    for row in range(0, rows, height):
        started = perf_counter()
        stop = min(rows, row + height)
        first = max(0, r0 + row - halo)
        last = min(image_height, r0 + stop + halo)
        inner = slice(r0 + row - first, r0 + stop - first)
        band = np.empty((len(channels), stop - row, cols), dtype=np.float32)
        for index, plan in enumerate(plans):
            aligned = plan.read(first, last)
            band[index] = task._preprocess_image(aligned)[inner, c0:c1]
        processing_seconds += perf_counter() - started

        decoded = decode_band(band, slice(row, stop))
        if plane is None:
            plane = tuple(None if data is None else
                          np.empty((*data.shape[:-2], rows, cols), dtype=data.dtype)
                          for data in decoded)
        for full, part in zip(plane, decoded):
            if full is not None:
                full[..., row:stop, :] = part
        del band, decoded
    return plane, processing_seconds
