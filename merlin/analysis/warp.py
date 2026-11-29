from typing import List
from typing import Union
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import time
import os
import pickle
from skimage import registration
from skimage import transform
from skimage import registration
from skimage import morphology
import cv2
from scipy.interpolate import BSpline

from merlin.core import analysistask
from merlin.util import registration as merlin_registration
from merlin.util import aberration


# ======================================================================
# Uniform cubic B-splines, shared by FiducialPolynomialWarp3D's spline depth
# curves (depth_fit 'pspline') and its frame B-spline (bspline_correction)
# ======================================================================

# Penalty weights tried by _penalised_fit, smallest to largest. The fit's
# basis values are at most 1 and its targets are in pixels or microns, so the
# range covers an interpolating curve at the bottom and the penalty's null
# space (a straight line, or a bilinear field on the frame) at the top.
_PENALTY_GRID = 10.0 ** np.arange(-4.0, 9.01, 0.5)


def _uniform_knots(lo: float, hi: float, intervals: int,
                   degree: int = 3) -> np.ndarray:
    """Knots of a uniform B-spline basis with `intervals` equal intervals on
    [lo, hi], extended by `degree` knots on each side (intervals + degree
    basis functions)."""
    step = (float(hi) - float(lo)) / int(intervals)
    return float(lo) + step * np.arange(-degree, int(intervals) + degree + 1)


def bspline_basis(values, lo: float, hi: float, intervals: int,
                  degree: int = 3) -> np.ndarray:
    """Design matrix (n, intervals + degree) of the uniform B-spline basis on
    [lo, hi] at values, which are clipped into [lo, hi] (a curve is constant
    beyond its domain). The rows sum to 1, so a constant curve has every
    coefficient equal to that constant."""
    knots = _uniform_knots(lo, hi, intervals, degree)
    values = np.clip(np.asarray(values, dtype=float).ravel(),
                     knots[degree], knots[-degree - 1])
    return BSpline.design_matrix(values, knots, degree,
                                 extrapolate=False).toarray()


def second_difference_penalty(count: int) -> np.ndarray:
    """D'D for the second differences of `count` coefficients: zero exactly
    for coefficients on a straight line."""
    difference = np.diff(np.eye(count), 2, axis=0)
    return difference.T @ difference


def penalised_fit(design: np.ndarray, target: np.ndarray,
                  penalty: np.ndarray, weight: np.ndarray = None,
                  gamma: float = 1.4):
    """Penalised least squares with its weight chosen by generalised
    cross-validation: minimises sum w (target - design c)^2 + lam c'Pc over
    the lam of _PENALTY_GRID that minimises
    n RSS_w / (n - gamma tr(H))^2. gamma > 1 is the usual guard against GCV
    choosing too wiggly a fit on few points. Returns (c, lam, edf); edf =
    tr(H), the fit's effective number of parameters."""
    n = len(target)
    w = np.ones(n) if weight is None else np.asarray(weight, dtype=float)
    weighted = design * w[:, None]
    gram = design.T @ weighted
    moment = weighted.T @ target
    best = None
    for lam in _PENALTY_GRID:
        system = gram + lam * penalty + 1e-12 * np.eye(len(gram))
        coefficients = np.linalg.solve(system, moment)
        edf = float(np.trace(np.linalg.solve(system, gram)))
        if n - gamma * edf <= 0.5:
            continue
        rss = float(np.sum(w * (target - design @ coefficients) ** 2))
        score = n * rss / (n - gamma * edf) ** 2
        if best is None or score < best[0]:
            best = (score, coefficients, float(lam), edf)
    if best is None:
        # too few points for any penalty weight to leave slack: the
        # penalty's null space
        lam = float(_PENALTY_GRID[-1])
        system = gram + lam * penalty + 1e-12 * np.eye(len(gram))
        coefficients = np.linalg.solve(system, moment)
        return coefficients, lam, float(np.trace(np.linalg.solve(system, gram)))
    return best[1], best[2], best[3]


class FieldTransform:

    """output->input map of a transformation-table row of a
    FiducialPolynomialWarp3D with bspline_correction:

        input = p + g(p) + t

    t = (xshift, yshift), the table's translation, and g a smooth field over
    the frame, a uniform cubic tensor B-spline with `intervals` intervals per
    side on [0, width - 1] x [0, height - 1]; coefficient k of each component
    belongs to basis function (iy, ix) = divmod(k, intervals + 3).

    Callable like a skimage transform (coords (n, 2) as (x, y) in, input
    coordinates out), so transform.warp() and point mapping work. There is no
    3x3 matrix: a consumer that reads .params fails loudly rather than
    silently dropping g. get_aligned_image() resamples through
    coordinate_map(), Decode's adaptive crop through
    FiducialPolynomialWarp3D.get_crop_transformations()."""

    def __init__(self, xshift: float, yshift: float, coefficientsX,
                 coefficientsY, intervals: int, width: int, height: int):
        self.translation = np.array([float(xshift), float(yshift)])
        self.intervals = int(intervals)
        self.width, self.height = int(width), int(height)
        count = self.intervals + 3
        self.coefficientsX = np.asarray(coefficientsX, dtype=float) \
            .reshape(count, count)
        self.coefficientsY = np.asarray(coefficientsY, dtype=float) \
            .reshape(count, count)
        if not (np.all(np.isfinite(self.coefficientsX))
                and np.all(np.isfinite(self.coefficientsY))
                and np.all(np.isfinite(self.translation))):
            raise ValueError('transformation row with a non-finite frame '
                             'B-spline or translation')

    def _basis_x(self, x):
        return bspline_basis(x, 0.0, self.width - 1.0, self.intervals)

    def _basis_y(self, y):
        return bspline_basis(y, 0.0, self.height - 1.0, self.intervals)

    def field(self, x, y):
        """g at points (x, y): arrays (gx, gy)."""
        bx, by = self._basis_x(x), self._basis_y(y)
        return (np.einsum('ni,ij,nj->n', by, self.coefficientsX, bx),
                np.einsum('ni,ij,nj->n', by, self.coefficientsY, bx))

    def __call__(self, coords):
        coords = np.atleast_2d(np.asarray(coords, dtype=float))
        gx, gy = self.field(coords[:, 0], coords[:, 1])
        return coords + np.column_stack([gx, gy]) + self.translation

    def inverse(self, coords):
        raise NotImplementedError('FieldTransform has no closed-form inverse')

    def coordinate_map(self, shape) -> np.ndarray:
        """(2, rows, cols) input coordinates (row, col) of every output
        pixel of an image of this shape, for transform.warp(image, map)."""
        rows, cols = int(shape[0]), int(shape[1])
        bx = self._basis_x(np.arange(cols))
        by = self._basis_y(np.arange(rows))
        gx = by @ self.coefficientsX @ bx.T
        gy = by @ self.coefficientsY @ bx.T
        rowGrid, colGrid = np.mgrid[0:rows, 0:cols].astype(np.float64)
        return np.stack([rowGrid + gy + self.translation[1],
                         colGrid + gx + self.translation[0]])

    def border_displacement(self, step: int = 8):
        """(dx, dy) = input - output along the frame border, every `step`
        px plus the corners: what Decode's adaptive crop must cover."""
        xs = np.unique(np.r_[np.arange(0, self.width, step), self.width - 1])
        ys = np.unique(np.r_[np.arange(0, self.height, step),
                             self.height - 1])
        x = np.r_[xs, xs, np.zeros(len(ys)), np.full(len(ys), self.width - 1)]
        y = np.r_[np.zeros(len(xs)), np.full(len(xs), self.height - 1), ys, ys]
        gx, gy = self.field(x, y)
        return gx + self.translation[0], gy + self.translation[1]


class Warp(analysistask.ParallelAnalysisTask):

    """
    An abstract class for warping a set of images so that the corresponding
    pixels align between images taken in different imaging rounds.
    """

    outputGroup = 'Prepare'

    def __init__(self, dataSet, parameters=None, analysisName=None):
        super().__init__(dataSet, parameters, analysisName)

        if 'write_fiducial_images' not in self.parameters:
            self.parameters['write_fiducial_images'] = False
        if 'write_aligned_images' not in self.parameters:
            self.parameters['write_aligned_images'] = False
        if 'write_aligned_fovs' not in self.parameters:
            self.parameters['write_aligned_fovs'] = [-1]
        if 'write_aligned_z' not in self.parameters:
            # None = save all z; otherwise list of zIndexes to write
            self.parameters['write_aligned_z'] = None
        if 'write_averaged_aligned_images' not in self.parameters:
            self.parameters['write_averaged_aligned_images'] = False
        if 'write_averaged_lowpass_sigma' not in self.parameters:
            self.parameters['write_averaged_lowpass_sigma'] = None  
        if 'write_averaged_post_lowpass_sigma' not in self.parameters:
            self.parameters['write_averaged_post_lowpass_sigma'] = None  
        if 'write_averaged_reverse_transform' not in self.parameters:
            self.parameters['write_averaged_reverse_transform'] = True 
        if 'write_fiducial_fovs' not in self.parameters:
            self.parameters['write_fiducial_fovs'] = [-1]

        # this is an attempt to fix boundary issues for excessive warping
        # may be useful for long codebooks
        if 'boundary_smooth' not in self.parameters:
            self.parameters['boundary_smooth'] = False

    def get_aligned_image_set(
            self, fov: int,
            chromaticCorrector: aberration.ChromaticCorrector=None
    ) -> np.ndarray:
        """Get the set of transformed images for the specified fov.

        Args:
            fov: index of the field of view
            chromaticCorrector: the ChromaticCorrector to use to chromatically
                correct the images. If not supplied, no correction is
                performed.
        Returns:
            a 4-dimensional numpy array containing the aligned images. The
                images are arranged as [channel, zIndex, x, y]
        """
        dataChannels = self.dataSet.get_data_organization().get_data_channels()
        zIndexes = range(len(self.dataSet.get_z_positions()))
        return np.array([[self.get_aligned_image(fov, d, z, chromaticCorrector)
            for z in zIndexes] for d in dataChannels])

    def get_aligned_image(
            self, fov: int, dataChannel: int, zIndex: int,
            chromaticCorrector: aberration.ChromaticCorrector=None,
            hotPixels=None
    ) -> np.ndarray:
        """Get the specified transformed image

        Args:
            fov: index of the field of view
            dataChannel: index of the data channel
            zIndex: index of the z position
            chromaticCorrector: the ChromaticCorrector to use to chromatically
                correct the images. If not supplied, no correction is
                performed.
            hotPixels: a merlin.util.hotpixel.HotPixelCorrection (anything
                with correct(image, dataChannel)), applied to the raw frame
                before the chromatic correction and the warp. If not
                supplied, the raw frame is used as read.
        Returns:
            a 2-dimensional numpy array containing the specified image
        """
        inputImage = self.dataSet.get_raw_image(
            dataChannel, fov, self.dataSet.z_index_to_position(zIndex))
        if hotPixels is not None:
            inputImage = hotPixels.correct(inputImage, dataChannel)
        transformation = self.get_transformation(fov, dataChannel)

        if chromaticCorrector is not None:
            imageColor = self.dataSet.get_data_organization()\
                .get_data_channel_color(dataChannel)
            inputImage = chromaticCorrector.transform_image(
                inputImage, imageColor)

        # this is the warped image with no padding
        warped_image = transform.warp(inputImage, transformation,
            preserve_range=True)
        
        # an overly complicated attempt to smooth boundary at poorly warped images
        if self.parameters['boundary_smooth']:
            warped_image_blur = transform.warp(inputImage, transformation,
                preserve_range=True, mode = 'edge')
            warped_image_blur = cv2.GaussianBlur(warped_image_blur,
                ksize = (23, 23), 
                sigmaX = 11, 
                borderType=cv2.BORDER_REPLICATE)
            
            mask = (warped_image == 0)
            mask = morphology.binary_dilation(mask) # dilate by one pixel
            warped_image[mask] = warped_image_blur[mask]
            
        return warped_image.astype(inputImage.dtype)

    def _process_transformations(self, transformationList, fov) -> None:
        """
        Process the transformations determined for a given fov. 

        The list of transformation is used to write registered images and 
        the transformation list is archived.

        Args:
            transformationList: A list of transformations that contains a
                transformation for each data channel. 
            fov: The fov that is being transformed.
        """

        dataChannels = self.dataSet.get_data_organization().get_data_channels()

        _alignedFOVs = self.parameters['write_aligned_fovs']
        _alignedZ = self.parameters['write_aligned_z']
        if self.parameters['write_aligned_images'] \
                and (_alignedFOVs == [-1] or fov in _alignedFOVs):
            zPositions = self.dataSet.get_z_positions()
            imageDescription = self.dataSet.analysis_tiff_description(
                len(zPositions), len(dataChannels))

            with self.dataSet.writer_for_analysis_images(
                self, 'aligned_images', fov) as outputTif:
                for t, x in zip(transformationList, dataChannels):
                    for zi, z in enumerate(zPositions):
                        if _alignedZ is not None and zi not in _alignedZ:
                            continue
                        inputImage = self.dataSet.get_raw_image(x, fov, z)
                        transformedImage = transform.warp(
                            inputImage, t, preserve_range=True).astype(inputImage.dtype)
                        outputTif.write(
                            transformedImage,
                            photometric='MINISBLACK',
                            contiguous=True,
                            metadata=imageDescription)
        
        if self.parameters['write_averaged_aligned_images']:
            zPositions = self.dataSet.get_z_positions()
            imageDescription = self.dataSet.analysis_tiff_description(
                len(zPositions), 1)

            with self.dataSet.writer_for_analysis_images(
                self, 'averaged_aligned_images', fov) as outputTif:
                for z in zPositions:
                    sumImage = None
                    for t, x in zip(transformationList, dataChannels):
                        inputImage = self.dataSet.get_raw_image(x, fov, z)
                        transformedImage = transform.warp(
                            inputImage, t, preserve_range=True).astype('float64')
                        transformedImage = transformedImage / np.mean(transformedImage) * 1000 # for normalization
                        if self.parameters['write_averaged_lowpass_sigma'] is not None:
                            lowPassSigma = self.parameters['write_averaged_lowpass_sigma']
                            filterSize = int(2 * np.ceil(2 * lowPassSigma) + 1)
                            transformedImage = cv2.GaussianBlur(transformedImage, (filterSize, filterSize), lowPassSigma, borderType=cv2.BORDER_REPLICATE)
                        if self.parameters['write_averaged_reverse_transform']:
                            if self.dataSet.flipVertical:
                                transformedImage = np.flip(transformedImage, axis=0)
                            if self.dataSet.flipHorizontal:
                                transformedImage = np.flip(transformedImage, axis=1)
                            if self.dataSet.transpose:
                                transformedImage = np.transpose(transformedImage)

                        if sumImage is None:
                            sumImage = transformedImage
                        else:
                            sumImage += transformedImage
                            
                    avgImage = sumImage / float(len(dataChannels))
                    if self.parameters['write_averaged_post_lowpass_sigma'] is not None:
                        lowPassSigma = self.parameters['write_averaged_post_lowpass_sigma']
                        filterSize = int(2 * np.ceil(2 * lowPassSigma) + 1)
                        avgImage = cv2.GaussianBlur(avgImage, (filterSize, filterSize), lowPassSigma, borderType=cv2.BORDER_REPLICATE)
                            
                    outputTif.write(
                        avgImage.astype(inputImage.dtype),
                        photometric='MINISBLACK',
                        contiguous=True,
                        metadata=imageDescription)
        
        if self.parameters['write_fiducial_images']:
            fiducialFOVs = self.parameters['write_fiducial_fovs']
            if isinstance(fiducialFOVs, np.ndarray):
                fiducialFOVs = fiducialFOVs.tolist()
            elif not isinstance(fiducialFOVs, list):
                fiducialFOVs = list(fiducialFOVs)

            if fiducialFOVs == [-1] or (fov in fiducialFOVs):
                fiducialImageDescription = self.dataSet.analysis_tiff_description(
                    1, len(dataChannels))
                    
                with self.dataSet.writer_for_analysis_images(
                    self, 'fiducial_images', fov) as outputTif:
                    for t, x in zip(transformationList, dataChannels):
                        inputImage = self.dataSet.get_fiducial_image(x, fov)
                        transformedImage = transform.warp(
                            inputImage, t, preserve_range=True).astype(inputImage.dtype)
                        outputTif.write(
                            transformedImage, 
                            photometric='MINISBLACK',
                            contiguous=True,
                            metadata=fiducialImageDescription)

        self._save_transformations(transformationList, fov)

    def _save_transformations(self, transformationList: List, fov: int) -> None:
    
        # fix for futurewarning np.array object
        # save the matrix directly from the transform.SimilarityTransform object
        transformationList = np.array([t.params for t in transformationList])
        self.dataSet.save_numpy_analysis_result(
            np.array(transformationList), 'offsets',
            self.get_analysis_name(), resultIndex=fov,
            subdirectory='transformations')

    def get_transformation(self, fov: int, dataChannel: int=None
                            ) -> Union[transform.EuclideanTransform,
                                 List[transform.EuclideanTransform]]:
        """Get the transformations for aligning images for the specified field
        of view.

        Args:
            fov: the fov to get the transformations for.
            dataChannel: the index of the data channel to get the transformation
                for. If None, then all data channels are returned.
        Returns:
            a EuclideanTransform if dataChannel is specified or a list of
                EuclideanTransforms for all dataChannels if dataChannel is
                not specified.
        """
        transformationMatrices = self.dataSet.load_numpy_analysis_result(
            'offsets', self, resultIndex=fov, subdirectory='transformations')
        
        # fix for futurewarning np.array object 
        # convert the matrix back to transform.SimilarityTransform object
        transformationMatrices = [transform.SimilarityTransform(mat) for mat in transformationMatrices]
        
        if dataChannel is not None:
            return transformationMatrices[dataChannel]
        else:
            return transformationMatrices


class FiducialCorrelationWarp(Warp):

    """
    An analysis task that warps a set of images taken in different imaging
    rounds based on the crosscorrelation between fiducial images.

    With register_3d off (the default) this is the standard MERFISH
    registration: one xy offset per imaging round, measured by phase
    correlation between the 2D coverglass fiducial frames.

    With register_3d on, two further corrections are applied for thick samples:

      * piezo-induced xy drift, from a calibration of the z stage position
        against the .off file, if piezo_correction_filepath is given
      * a single 3D phase correlation of the whole fiducial bead stack per
        round, which becomes an xy shift growing linearly with depth and a
        linear rescaling of z

    The 3D model is deliberately proportional: one measurement per round,
    extrapolated through depth. FiducialPolynomialWarp3D measures every plane
    and fits a polynomial instead, and reduces to this one at order 1 with the
    intercept forced through zero.
    """

    def __init__(self, dataSet, parameters=None, analysisName=None):
        super().__init__(dataSet, parameters, analysisName)

        if 'highpass_sigma' not in self.parameters:
            self.parameters['highpass_sigma'] = 3
        if 'clip_negative_after_highpass' not in self.parameters:
            self.parameters['clip_negative_after_highpass'] = False
        # 3x3 median pre-filter on the fiducial image to suppress hot pixels.
        # Default True (prior behaviour); set False to match runs that skip it.
        if 'median_filter' not in self.parameters:
            self.parameters['median_filter'] = True

        # add this parameter to control the next two parameters
        # if beads are not sparse its probably not necessary...
            #percentile_pixel_to_keep
            #edge_width_to_remove
        if 'sparse_bead_fix' not in self.parameters:
            self.parameters['sparse_bead_fix'] = False
        # search_window_px (off unless set) + window_reference_task: restrict
        # the phase-correlation peak search to +-search_window_px around each
        # channel's median shift over all fovs, taken from the (completed)
        # reference warp task -- see _window_centers. Read with .get() and
        # not given a default here, so task files written before this option
        # existed keep identical parameters.

        # xingjie parameters to add
        if 'percentile_pixel_to_keep' not in self.parameters:
            self.parameters['percentile_pixel_to_keep'] = 99
        if 'edge_width_to_remove' not in self.parameters: # not entirely sure the point of this one...
            self.parameters['edge_width_to_remove'] = 10

        # Correct depth-dependent drift as well as the per-round xy offset.
        # Requires fiducial3D columns in the data organization.
        if 'register_3d' not in self.parameters:
            self.parameters['register_3d'] = False
        # Pickle of interpolation functions {'yshift':f, 'xshift':f} mapping
        # (merlin z position, true piezo position from the .off file) to a
        # shift. Optional: without it the piezo term is zero and only the bead
        # stack registration is applied.
        if 'piezo_correction_filepath' not in self.parameters:
            self.parameters['piezo_correction_filepath'] = None
        # 'weighted' interpolates between the two nearest planes when
        # resampling to the corrected depth; 'nearest' snaps to one plane.
        if 'interpolation' not in self.parameters:
            self.parameters['interpolation'] = 'weighted'

        self._piezoYShift = None
        self._piezoXShift = None
        if self.parameters['register_3d']:
            self._load_piezo_parameters(
                self.parameters['piezo_correction_filepath'])

    def fragment_count(self):
        return len(self.dataSet.get_fovs())

    def get_estimated_memory(self):
        return 4096 if self.parameters['register_3d'] else 2048

    def get_estimated_time(self):
        return 5

    def get_dependencies(self):
        reference = self.parameters.get('window_reference_task')
        return [reference] if reference else []

    def _filter(self, inputImage: np.ndarray) -> np.ndarray:
        highPassSigma = self.parameters['highpass_sigma']
        if highPassSigma is None:
            high_passed_img = inputImage.astype(float)
        else:
            highPassFilterSize = int(2 * np.ceil(2 * highPassSigma) + 1)

            # median filter to deal with hot pixels (optional)
            if self.parameters['median_filter']:
                inputImage = cv2.medianBlur(inputImage.astype(np.uint16), ksize = 3)

            high_passed_img = inputImage.astype(float) - cv2.GaussianBlur(
                inputImage, (highPassFilterSize, highPassFilterSize),
                highPassSigma, borderType=cv2.BORDER_REPLICATE)

            if self.parameters['clip_negative_after_highpass']:
                high_passed_img[high_passed_img < 0] = 0

        # add some features from Xingjie https://github.com/xingjiepan/MERlin/blob/xingjie/merlin/analysis/warp.py

        if self.parameters['sparse_bead_fix']:

            # Remove the boundaries
            edge_width_to_remove = self.parameters['edge_width_to_remove']
            high_passed_img[:edge_width_to_remove] = 0
            high_passed_img[high_passed_img.shape[0] - edge_width_to_remove:] = 0
            high_passed_img[:, :edge_width_to_remove] = 0
            high_passed_img[:, high_passed_img.shape[1] - edge_width_to_remove:] = 0

            # Only keep the most bright pixels
            # this is useful for sparse beads
            percentile_pixel_to_keep = self.parameters['percentile_pixel_to_keep']
            high_passed_img[high_passed_img <
                    np.percentile(high_passed_img, percentile_pixel_to_keep)] = 0

        return high_passed_img

    def _find_2D_offsets(self, fov: int):
        """The per-round xy offset from the 2D coverglass fiducial frame.

        Returns (y, x) shifts, i.e. what has to be added to the moving image to
        bring it onto the reference.
        """
        fixedImage = self._filter(self.dataSet.get_fiducial_image(0, fov))
        dataChannels = list(
            self.dataSet.get_data_organization().get_data_channels())
        window = self.parameters.get('search_window_px')
        centers = self._window_centers() if window else None
        results, self._windowInfo = [], []
        for ch in dataChannels:
            moving = self._filter(self.dataSet.get_fiducial_image(ch, fov))
            result = registration.phase_cross_correlation(
                fixedImage, moving, upsample_factor=100)
            info = {'global_shift_y': float(result[0][0]),
                    'global_shift_x': float(result[0][1]), 'windowed': False}
            if window and ch in centers:
                center = centers[ch]
                if np.max(np.abs(np.asarray(result[0]) - center)) > window:
                    result = merlin_registration.windowed_phase_cross_correlation(
                        fixedImage, moving, center, window, 100)
                    info['windowed'] = True
            results.append(result)
            self._windowInfo.append(info)
        return dataChannels, results

    def _window_centers(self):
        """{data channel: median (y, x) shift over all fovs} from the task
        named by window_reference_task, the centre of the search window.

        The whitened phase correlation of sparse bead images can put its
        highest peak hundreds of pixels from the true shift on a few fovs,
        while the true shift varies little between fovs of the same round
        (stage repeatability), so the median over fovs is a robust centre. A
        fov whose own peak lies within search_window_px of it keeps the
        unrestricted result unchanged; the others are re-measured with the
        peak search confined to the window.
        """
        if getattr(self, '_centers', None) is None:
            reference = self.dataSet.load_analysis_task(
                self.parameters['window_reference_task'])
            frames = [self.dataSet.load_dataframe_from_csv(
                'metrics', reference, resultIndex=f,
                subdirectory='transformations')
                for f in self.dataSet.get_fovs()]
            allMetrics = pd.concat(frames)
            medians = allMetrics.groupby('channel')[['shift_y', 'shift_x']]\
                .median()
            self._centers = {int(ch): np.array([r.shift_y, r.shift_x])
                             for ch, r in medians.iterrows()}
        return self._centers

    # ==================================================================
    # 3D registration, only used when register_3d is set
    # ==================================================================

    def _load_piezo_parameters(self, path) -> None:
        """Load the piezo drift calibration, if there is one.

        A missing or unset path is not an error: the piezo term simply drops
        out and the bead stack registration carries the whole correction.
        """
        if not path or not os.path.exists(path):
            print('no piezo calibration found, no piezo correction applied')
            return
        with open(path, 'rb') as inputFile:
            piezoParameters = pickle.load(inputFile)
        # Pickled 2D interpolation functions. Inputs are, in HAL terms,
        # (z_offset, piezo stage z); in MERlin terms, (z position, true piezo
        # position from the .off file).
        self._piezoYShift = piezoParameters.get('yshift', None)
        self._piezoXShift = piezoParameters.get('xshift', None)

    def _piezo_correction(self, zPositions, zStagePositions):
        """Negated piezo shift at the given positions, as (x, y)."""
        zPositions = np.asarray(zPositions)
        if self._piezoXShift is None or self._piezoYShift is None:
            zeros = np.zeros(zPositions.shape)
            return zeros, zeros
        return (-self._piezoXShift(zPositions, zStagePositions),
                -self._piezoYShift(zPositions, zStagePositions))

    def get_piezo_corrected_frame(
            self, fov: int, dataChannel: int, zIndex: int) -> np.ndarray:
        """One raw image plane with the piezo xy drift taken out."""
        zPosition = self.dataSet.z_index_to_position(zIndex)
        inputImage = self.dataSet.get_raw_image(dataChannel, fov, zPosition)
        if self._piezoXShift is None or self._piezoYShift is None:
            return inputImage
        stagePosition = self.dataSet.get_raw_image_zstage_positions(
            dataChannel, fov)[zIndex]
        xCorrection, yCorrection = self._piezo_correction(
            zPosition, stagePosition)
        return transform.warp(
            inputImage,
            transform.SimilarityTransform(
                translation=[float(xCorrection), float(yCorrection)]),
            preserve_range=True).astype(inputImage.dtype)

    def get_piezo_corrected_fiducial3D_stack(self, dataChannel: int,
                                             fov: int) -> np.ndarray:
        """The fiducial bead stack with the piezo xy drift taken out.

        The first frame is assumed to be the beads on the coverglass surface.
        """
        stack = self.dataSet.get_fiducial3D_stack(dataChannel, fov)
        if self._piezoXShift is None or self._piezoYShift is None:
            # Nothing to correct, and reading the stage positions would open
            # the .off file for no reason -- it is not always present.
            return stack

        stackZPositions = self.dataSet.get_data_organization()\
            .get_fiducial3D_stack_frame_zPos(dataChannel)
        stackStagePositions = self.dataSet.get_fiducial_image_zstage_positions(
            dataChannel, fov)
        xCorrection, yCorrection = self._piezo_correction(
            stackZPositions, stackStagePositions)

        for i in range(len(stack)):
            stack[i] = transform.warp(
                stack[i],
                transform.SimilarityTransform(
                    translation=[float(xCorrection[i]), float(yCorrection[i])]),
                preserve_range=True).astype(stack.dtype)
        return stack

    def _find_offsets_from_3D_stacks(self, fov: int):
        """One (z, y, x) offset per round from the whole bead stack, plus the
        (y, x) offset of its surface plane."""
        fixedStack = self.get_piezo_corrected_fiducial3D_stack(0, fov)

        baseOffsets, stackOffsets = [], []
        for dataChannel in self.dataSet.get_data_organization()\
                .get_data_channels():
            movingStack = self.get_piezo_corrected_fiducial3D_stack(
                dataChannel, fov)
            baseOffsets.append(registration.phase_cross_correlation(
                fixedStack[0], movingStack[0], upsample_factor=100)[0])
            stackOffsets.append(registration.phase_cross_correlation(
                fixedStack[1:], movingStack[1:], upsample_factor=100)[0])
        return baseOffsets, stackOffsets

    def _save_transformation_dataFrame(self, offsets2D, baseOffsets,
                                       stackOffsets, fov: int) -> None:
        dataChannels = self.dataSet.get_data_organization().get_data_channels()
        zPositions = np.array(
            self.dataSet.get_data_organization().get_z_positions())
        # assume all fiducial z positions are the same across channels
        fiducialZPositions = self.dataSet.get_data_organization()\
            .get_fiducial3D_stack_frame_zPos(0)
        # the first frame is the coverglass surface, so it is excluded
        centre = np.mean(fiducialZPositions[1:])

        tables = []
        for (dataChannel, (offset2DY, offset2DX), (baseY, baseX),
             (stackZ, stackY, stackX)) in zip(
                dataChannels, offsets2D, baseOffsets, stackOffsets):
            table = pd.DataFrame({'zPos': zPositions})
            # the 2D shift plus a z-dependent shift from the 3D registration,
            # negated because it is the fixed image that moves
            table['yshift'] = -offset2DY - (stackY - baseY) * zPositions / centre
            table['xshift'] = -offset2DX - (stackX - baseX) * zPositions / centre
            # a negative z shift means the moving image expanded, so its new z
            # position has to be larger -- hence the minus in the numerator
            table['zPos_new'] = zPositions * (centre - stackZ) / centre
            table['dataChannel'] = dataChannel
            table['zshift'] = stackZ
            tables.append(table)

        self.dataSet.save_dataframe_to_csv(
            pd.concat(tables, ignore_index=True), 'transformation_table',
            self.get_analysis_name(), resultIndex=fov,
            subdirectory='transformations')

    def get_transformation_table(self, fov: int) -> pd.DataFrame:
        """The per-plane transformations, only written when register_3d is on."""
        return self.dataSet.load_dataframe_from_csv(
            'transformation_table', self, resultIndex=fov,
            subdirectory='transformations')

    def _resample_to_depth(self, fov: int, dataChannel: int,
                           newZPosition: float,
                           hotPixels=None) -> np.ndarray:
        def read(zPosition):
            image = self.dataSet.get_raw_image(dataChannel, fov, zPosition)
            if hotPixels is not None:
                image = hotPixels.correct(image, dataChannel)
            return image

        zPositions = np.asarray(self.dataSet.get_z_positions(), dtype=float)
        newZPosition = float(np.clip(newZPosition,
                                     zPositions.min(), zPositions.max()))
        if self.parameters['interpolation'] == 'nearest':
            nearest = zPositions[np.abs(zPositions - newZPosition).argmin()]
            return read(nearest)
        if self.parameters['interpolation'] != 'weighted':
            raise ValueError('Unknown interpolation: %s'
                             % self.parameters['interpolation'])
        order = np.abs(zPositions - newZPosition).argsort()
        nearZ = zPositions[order[:2]]
        distances = np.abs(newZPosition - nearZ)
        if distances.sum() < 1e-10:
            return read(nearZ[0])
        weights = 1.0 - distances / distances.sum()
        first = read(nearZ[0])
        second = read(nearZ[1])
        return (first.astype(np.float32) * weights[0]
                + second.astype(np.float32) * weights[1]).astype(first.dtype)

    def get_aligned_image(
            self, fov: int, dataChannel: int, zIndex: int,
            chromaticCorrector: aberration.ChromaticCorrector=None,
            hotPixels=None
    ) -> np.ndarray:
        """hotPixels: as for Warp.get_aligned_image, applied to each raw
        frame before the depth blend."""
        if not self.parameters['register_3d']:
            return super().get_aligned_image(
                fov, dataChannel, zIndex, chromaticCorrector, hotPixels)

        table = self.get_transformation_table(fov)
        zPosition = self.dataSet.z_index_to_position(zIndex)
        row = table[(table['dataChannel'] == dataChannel)
                    & (table['zPos'] == zPosition)].iloc[0]

        inputImage = self._resample_to_depth(fov, dataChannel, row['zPos_new'],
                                             hotPixels)
        if chromaticCorrector is not None:
            imageColor = self.dataSet.get_data_organization()\
                            .get_data_channel_color(dataChannel)
            inputImage = chromaticCorrector.transform_image(
                inputImage, imageColor).astype(inputImage.dtype)
        return transform.warp(
            inputImage,
            transform.SimilarityTransform(
                translation=[row['xshift'], row['yshift']]),
            preserve_range=True).astype(inputImage.dtype)

    def _run_analysis(self, fragmentIndex: int):
        # map fragment index -> real FOV id
        fov = list(self.dataSet.get_fovs())[fragmentIndex]

        if self.parameters['write_fiducial_images']:
            if self.parameters['write_fiducial_fovs'] == [-1]:
                self.parameters['write_fiducial_fovs'] = self.dataSet.get_fovs()

        dataChannels, results = self._find_2D_offsets(fov)
        offsets = [r[0] for r in results]      # (y, x)
        errors  = [r[1] for r in results]      # registration error
        phases  = [r[2] for r in results]      # phase diff

        transformations = [
            transform.SimilarityTransform(translation=[-x[1], -x[0]])
            for x in offsets
        ]

        self._process_transformations(transformations, fov)

        if self.parameters['register_3d']:
            baseOffsets, stackOffsets = self._find_offsets_from_3D_stacks(fov)
            self._save_transformation_dataFrame(
                offsets, baseOffsets, stackOffsets, fov)

        df_metrics = pd.DataFrame({
            "channel": dataChannels,
            "shift_y": [float(s[0]) for s in offsets],
            "shift_x": [float(s[1]) for s in offsets],
            "error":   [float(e) for e in errors],
            "phasediff": [float(p) for p in phases],
        })
        if self.parameters.get('search_window_px'):
            for key in ('global_shift_y', 'global_shift_x', 'windowed'):
                df_metrics[key] = [i[key] for i in self._windowInfo]

        self.dataSet.save_dataframe_to_csv(
            df_metrics,
            "metrics",
            self.get_analysis_name(),
            resultIndex=fov,
            subdirectory="transformations",
            index=False,
        )


class FiducialPolynomialWarp3D(FiducialCorrelationWarp):

    """
    An analysis task that registers each imaging round to the first one in
    three dimensions, modelling the drift as a smooth polynomial function of
    depth.

    Gel-embedded thick samples drift in both z and xy as a function of depth,
    and the drift differs from round to round. A single rigid offset per round
    therefore leaves a depth-dependent residual, while measuring an independent
    offset for every plane is noisy and occasionally catastrophic. This task
    measures per-plane offsets from the 3D fiducial bead stack and then reduces
    them to a low-order polynomial in z, which suppresses the per-plane noise
    and removes isolated failures altogether.

    The pipeline, per (fov, imaging round):

      1. Rigid xy, from the 2D coverglass fiducial frame. This is exactly what
         FiducialCorrelationWarp does and it is accurate to about a pixel, but
         only at the depth the beads sit at.
      2. Per-plane z offset, measured at the rigid xy by maximising the
         normalised cross-correlation over integer plane offsets and refining
         the peak with a parabola. Fit robustly with a polynomial of order
         z_polynomial_order to give dz(z).
      3. Per-plane xy offset, measured AFTER resampling the moving fiducial
         stack to z + dz(z) so the xy estimate is not contaminated by a z
         mismatch. The correlation peak is searched only within
         xy_search_bound pixels of the rigid offset: an unbounded search on
         this kind of dense, self-similar texture regularly locks onto a
         secondary maximum of the image autocorrelation hundreds of pixels
         away. Fit robustly with a polynomial of order xy_polynomial_order to
         give dy(z), dx(z).
      4. Apply: resample the raw image at z + dz(z) and translate it by
         (dx(z), dy(z)).

    IN-PLANE ROTATION, ONE ANGLE PER ROUND (rotation_task, default unset).
    The sample can turn slightly about the optical axis between rounds, and a
    translation cannot absorb that: the frame centre is aligned and the
    corners stay off by theta * r. The design takes the turn to come from
    the stage: the whole sample turns as one rigid body, so every fov of a
    round turns by the same angle, and the angle is not measured here.
    rotation_task names a FiducialRoundRotation task, which measures each
    fov's angle on one shallow bead plane and takes the median over fovs as
    the round's angle (see its docstring). What a fov's bead field does
    beyond that with depth (stretch, shear) is not treated as a rotation;
    affine_correction (below) models it as a linear part per fov. Per fov,
    every moving stack of a round is then handled as follows:

      t1. its fiducial planes and its 2D fiducial frame are turned back by
          the round angle about the frame centre, from the start;
      t2. the rigid offset is measured on those turned-back frames: the 2D
          frame refined by the walk (rigid_walk_confirm), or with
          rigid_source 'frame' the 2D frame alone (RIGID SOURCE below);
      t3. steps 2-3 (and z_xy_refine, if on) run on the turned-back planes,
          about that rigid offset, exactly as without rotation;
      t4. the rigid offset and the xy shifts are turned back into the
          moving frame before they are stored, so rigid_y/rigid_x and
          xshift/yshift keep their meaning (xshift/yshift = displacement of
          the frame centre).

    Applied as one resampling, input = c + R(theta) (p - c) + t(z) with c
    the frame centre. The table keeps xshift/yshift as the displacement OF
    THE CENTRE, t(z), and gains rotation_radians (the round angle),
    rotation_center_x and rotation_center_y, so a consumer that ignores
    those columns is still right at the centre. rotation_status has source
    'round', and its measured_radians, trusted and reason echo the rotation
    task's verdict on this fov's own first-plane angle (trusted false = that
    task flagged this fov), for information only: the round angle is
    applied regardless. rigid_only_channels get the round angle too, with
    their rigid offset measured on turned-back frames. The reference stack
    gets angle 0. The rigid_walk table holds the walk as measured, i.e. on
    the turned-back frames.

    Without rotation_task there is no rotation at all: no frame is turned
    and the tables have no rotation columns. The round angle is the only
    way an angle is estimated. An earlier per-stack angle (rotation_correction
    without rotation_task: an angle measured on every stack through its
    depth, with a neighbour substitution in finalize()) was removed. A task
    saved with it still loads, so the tables it wrote can be read and
    applied (their angle is in rotation_radians), but it does not run (see
    __init__).

    RIGID SOURCE (rigid_source). 'frame_and_walk' (the default) takes the
    rigid offset from the 2D fiducial frame and lets the walk into the bead
    stack (rigid_plane_search, rigid_walk_confirm) refine or overrule it.
    'frame' takes it from the 2D frame alone: one bounded correlation
    (+-rigid_search_bound about zero) of the filtered 2D frames, no walk;
    the walk options are not used, and with rigid_walk_confirm on the
    rigid_walk table reads branch 'frame'. Steps 2-3 and z_xy_refine then
    search about that offset as usual. Together with a rotation task that
    measures on the 2D frame (FiducialRoundRotation measure_on
    'fiducial_frame') this gives the surface-first order:

      s1. surface rigid xy: the round task's coarse shift, the 2D frame's
          own offset (unrotated frames);
      s2. rotation: the round task's tile fit on the 2D frames, starting
          from that shift; the round angle is the median over fovs;
      s3. surface rigid xy again: here, on the 2D frame turned back by the
          round angle (t1-t2), no walk;
      s4. polywarp: the z search, the xy polynomial, z_xy_refine, the z
          gate and finalize()'s neighbour substitution, from that offset.

    PER-FOV LINEAR PART THAT CHANGES WITH DEPTH (affine_correction, default
    off). The round angle is the rigid turn of the whole sample. On top of
    it a fov's bead field can stretch, shear and turn a little further, by
    amounts that change with depth: the gel deforms, unevenly and not as a
    rigid body. A translation cannot absorb that either. With the option on,
    every non-reference stack also gets a 2x2 linear part L(z) about the
    frame centre, per fov and changing with depth, measured at the depths
    and fitted the way the xy shift is. Without rotation_task the planes are
    not turned back and L also takes up the turn of the whole sample (a
    general 2x2 holds a small turn as well as stretch and shear); that is the
    intended use where the round angle cannot be measured reliably.

      a1. at every depth the xy pass sampled (every xy_sample_step'th
          plane), on the planes it used -- the reference plane, and the
          moving plane at the fitted z, turned back by the round angle --
          the moving plane is shifted by that depth's xy sample (its
          whole-frame correlation peak);
      a2. both planes are cut into affine_tiles x affine_tiles tiles and
          each tile pair is correlated as FiducialRoundRotation does (peak
          within xy_search_bound px of zero; empty tiles, peaks on the
          window edge and snr below affine_tile_min_snr dropped). The tile
          displacements are fitted, weighted by tile snr and robustly
          trimmed as FiducialRoundRotation does, with a translation and a
          linear part D = L - I: d(v) = t + D v, v the tile position
          relative to the frame centre. A tile's position is where its
          beads are (the centroid of the signed product of the two tiles,
          i.e. of each pixel's contribution to the tile's correlation), not
          its centre: a tile that beads cover only partly measures the
          displacement there. A sample is usable if at least
          affine_min_tiles tiles survive and they spread over the frame in
          both directions (_AFFINE_MIN_SPREAD_TILES);
      a3. affine_refine_passes residual passes (default 1): the moving plane
          is resampled with the fit so far and a2 is repeated on it; the
          residual is composed in. As for the round angle, a single fit of
          sub-pixel tile displacements reads a few percent short;
      a4. each element of D is fitted as a polynomial in depth of order
          affine_polynomial_order, with the xy fit's sigma trimming. With
          fewer than affine_min_samples usable samples nothing is fitted: L
          is the identity, the stack is registered exactly as without the
          option, and fit_quality_flags says so. The same holds for a stack
          whose z is unfitted (fewer than z_min_good_samples good z
          samples), which is not measured at all: its planes would be
          compared at the zero z curve. finalize() leaves its L at the
          identity when it substitutes the z curve;
      a5. the xy samples are moved to the frame centre. A whole-frame
          correlation peak measures the shift where the frame's beads are,
          at the centroid b of the signed product of the two planes; with a
          linear part the shift at the frame centre differs from it by
          D(z) (b - c), which is added before the y/x polynomials are
          fitted. The tile fit's own centre shift is recorded beside it, as
          a check.

    Applied as one resampling: input = c + R(theta) L(z) (p - c) + t(z). The
    table gains affine_xx, affine_xy, affine_yx and affine_yy (L, acting on
    (x, y), in the frame turned back by the round angle) and
    affine_center_x/y; xshift/yshift stay the displacement of the frame
    centre. polynomial_coefficients gains the polynomials of D's elements
    (affine_dxx_c0, ...), and two QC tables are written, affine_fit_status
    per channel and affine_samples per sample (see their getters); with the
    option on, the y/x rows of the measurements table hold the samples moved
    to the frame centre. z is not touched: the linear part is measured after
    the z fit (and z_xy_refine, which still shifts the planes it samples z
    on by a translation only). The reference stack and rigid_only_channels
    keep the identity; offsets_<fov>.npy and the fiducial QC images stay
    rigid. L is extrapolated beyond the depths of the usable samples, as the
    xy polynomial is, and beyond the part of the frame that holds beads.

    The tiles are compared at one depth per sample, the frame's. Where the
    depth match changes across the frame (a z tilt between rounds), tiles
    on opposite sides are compared at different relative defocus, and a
    tile's apparent displacement can depend on its defocus; this adds
    scatter to the samples, which the depth fit averages over but does not
    remove. affine_samples (scatter of the samples about the fit) and
    affine_fit_status (residual_ppm) show how large it is.

    PER-FOV SMOOTH FIELD ACROSS THE FRAME THAT CHANGES WITH DEPTH
    (bspline_correction, default off; not with affine_correction or
    rotation_task). A gel can bend across the frame, which no linear part
    removes. With the option on, every non-reference stack gets a field g(z)
    over the frame, a uniform cubic tensor B-spline with bspline_intervals
    intervals per side, and input = p + g_z(p) + t(z), t = (xshift, yshift):

      b1. as a1, at every xy sample depth the moving plane is shifted by
          that depth's xy sample s_w;
      b2. both planes are cut into bspline_tiles x bspline_tiles tiles, each
          tile pair correlated and rejected as in a2 (bspline_tile_min_snr),
          and the field F (content at reference p sits in the shifted plane
          at p + F(p)) is fitted to the tile displacements by penalised
          least squares, weighted by tile snr, with a second-difference
          penalty along x and y whose weight generalised cross-validation
          picks per sample (bspline_gcv_gamma); heavily penalised, F is
          bilinear, which holds every linear map. Tiles more than 3 robust sd
          off are trimmed (twice at most, never below bspline_min_tiles) and
          the kept tiles must spread over the frame as in a2;
      b3. bspline_refine_passes residual passes on the moving plane
          resampled by the field so far; the residual field adds to F (first
          order in its size, which is sub-pixel);
      b4. g = F - F(c) (zero at the frame centre c); each of its
          coefficients is a curve in depth (bspline_polynomial_order, or a
          spline with depth_fit 'pspline'), robustly trimmed; with fewer than
          bspline_min_samples usable samples g is zero and the stack is
          registered exactly as without the option;
      b5. the xy samples become s = s_w + <g_z>, the mean of the fitted
          field over the frame weighted by each pixel's contribution to the
          frame correlation (the product of the two planes) -- what the
          whole-frame correlation measured; for a linear field this is g at
          the beads' centroid, as in a5 -- before the xy curves are fitted.

    bspline_channels (default unset = every stack) limits the field to the
    stacks of the listed data channels (names or indices; one listed channel
    fits its whole stack); the others are not measured for it and are
    registered exactly as without the option (bspline_fit_status source
    'not_listed', no flag).

    bspline_end_hold (default off) holds the field constant beyond the depth
    range of its stack's good samples (bspline_fit_status z_min_good_um /
    z_max_good_um): every coefficient curve is evaluated at the depth clipped
    to that range, for the table, the xy samples' re-reference (b5) and the
    crop. Without it the depth curves run on across planes no sample saw; a
    spline continues as a line, which over a long gap is the blow-up itself
    (hundreds of px at the frame border, and Decode's adaptive crop trims the
    worst border over all stacks and planes from the whole fov). The
    coefficient columns gain bspline_<axis><k>_hold_lo / _hold_hi.

    The table gains bspline_intervals, bspline_width, bspline_height and
    bspline_x_k / bspline_y_k (g's coefficients at each plane);
    _row_transform returns a FieldTransform for such a row, get_aligned_image
    resamples through its dense coordinate map (the same bilinear sampling as
    the matrix transforms), and Decode's adaptive crop reads the border
    displacements from get_crop_transformations(). polynomial_coefficients
    gains the coefficient curves (bspline_x<k>_..., bspline_y<k>_...), and
    bspline_fit_status / bspline_samples are written (see their getters).
    finalize() does not repair g: a stack whose z was unfitted keeps g = 0.

    DEPTH CURVES (depth_fit). 'polynomial' (default): z, xy, the linear part's
    elements and the field's coefficients are polynomials in depth of their
    options' orders. 'pspline': each is instead a cubic B-spline with
    depth_spline_intervals equal intervals over the depth range of the image
    and fiducial planes, with a second-difference penalty whose weight GCV
    (gamma depth_spline_gcv_gamma) picks per curve -- a straight line unless
    the samples call for more -- inside the same robust trimming; the
    *_polynomial_order options are not used. The coefficient tables then hold
    <name>_s<k> (basis k) instead of <name>_c<k> (power k), and finalize()'s
    neighbour substitution refits the donors' median curve as a spline.
    z_depth_fit, xy_depth_fit, affine_depth_fit and bspline_depth_fit
    (absent = depth_fit) set the kind per curve, e.g. the frame B-spline
    with polynomial depth curves but z as a spline; each curve then uses its
    own kind everywhere above (fit, evaluation, columns, neighbour refit).
    A penalised spline is local, so at the stack ends it follows the last few
    samples and extrapolates their slope (field hooks of several px at the
    end planes); polynomials are held by every sample.

    RIGID WALK CONFIRMATION (rigid_walk_confirm, default off). The walk's
    first plane is searched wide, so that it can overrule a bad 2D frame. On
    a self-similar bead field that wide search can also lock onto a ghost
    peak that no later plane corrects. With the option on, a first-plane
    answer far from the 2D answer must be confirmed by a wide search on the
    next walk plane, which must agree with it, pass the same snr test and
    not be a zero-shift (camera fixed-pattern) lock; otherwise the 2D answer
    is kept. The branch taken per channel is written to the rigid_walk
    table.

    Z SAMPLED AT EACH DEPTH'S OWN XY (z_xy_refine, default off). Step 2
    measures z at one xy, the rigid offset, which describes the bead stack
    only near the depth it was measured at. When the stack's xy moves by a
    few pixels with depth, the deeper z samples compare misaligned bead
    textures, their ZNCC collapses and they fail the gate, so the z fit is
    lost or rests on a few shallow samples, although step 3 recovers the
    xy drift without trouble (it searches +-xy_search_bound about the rigid
    offset). Neither a different rigid offset nor a different walk plane
    fixes this: no single xy is right at every depth. With the option on,
    after steps 2-3:

      r1. the xy samples are fitted in the frame they were measured in, and
          z is measured again with each sample's moving planes shifted by
          that fit at the sample's depth. Same gate, robust fit and
          z_min_good_samples. The refined samples replace the first ones
          unless fewer of them pass the gate.
      r2. xy is measured again on the new z curve, as in step 3.

    If the first z fit was unfitted, the first xy pass uses zero z
    coefficients, as without the option, and the refinement still runs.
    z_fit_status gains n_good_first, fitted_first, z_refined and
    refine_max_shift_px (the largest |xy(z) - rigid| used); the QC table
    gains the first pass's z samples (stage 'z_first'). With rotation_task
    the refinement runs on the turned-back planes and the angle is not
    refined; rotation_status gains unrefined_radians and unrefined_trusted,
    which repeat rotation_radians and trusted.

    XY ZERO-SHIFT LOCK (xy_reject_zero_lock, default off). Two frames from
    the same camera share its fixed pattern, which correlates at exactly
    zero shift whatever the sample did. On a plane with little bead texture
    (the glass beyond the tissue, a deep plane without beads) that spike can
    beat the beads inside the step-3 window, and the sample reads (0, 0)
    although the stack is offset; when the window misses zero shift by a
    pixel or two, its best pixel is the spike's shoulder at the window edge
    nearest zero. A cubic through such samples is pulled towards zero, or is
    zero at every depth when every sample locks. rigid_walk_confirm rejects
    the same lock for the rigid offset (a confirming peak within a pixel of
    zero while the 2D answer is far from zero). With the option on, an xy
    sample is a zero-shift lock, and is dropped, when

      - the correlation at zero shift is at least the window's best (the
        spike is the peak, or lies just outside the window and is higher
        than anything inside it),
      - the window's best pixel is within xy_zero_lock_reach_px (default 3)
        of zero shift, and
      - the stack's rigid offset, the window's centre, is more than
        xy_zero_lock_min_rigid_px (default 2) from zero (a stack that really
        sits near zero keeps its samples; the reference stack is at 0).

    The test is made in the frame the sample is measured in (with
    rotation_task, on the turned-back planes, whose zero shift is the same).
    A dropped sample enters neither the xy polynomials nor z_xy_refine's xy
    fit (r1), counts as not kept (kept false in the QC table, so
    min_xy_planes_kept counts it against the stack) and is left out of the
    xy fit residual. If fewer than xy_polynomial_order + 2 samples are left,
    no polynomial is fitted: xy is the constant rigid offset at every depth,
    as for a rigid_only channel, and fit_quality_flags gives the reason
    'xy not fitted'. Otherwise xy is the polynomial through the remaining
    samples at every depth, also beyond the outermost of them where a block
    of locks ends the stack (nothing is held there, so on glass or other
    beadless planes, or where most of a stack locks, the cubic can run off
    beyond the kept samples: check the stacks with many locks). The z samples
    have no xy search and are not tested; the z gate, finalize()'s z
    substitution and the rigid offset are unchanged. z_fit_status gains
    n_xy_samples, n_xy_zero_lock and xy_rigid_fallback (and with z_xy_refine
    n_xy_zero_lock_first, the locks of the first xy pass); the QC table gains
    zero_lock. Off: no sample is tested and the tables are exactly as before
    the option.

    The test takes the rigid offset for where the stack sits. A stack whose
    xy drifts by a few px over depth can really pass within reach of zero,
    and its samples there are flagged although they are measurements (they
    lie within a fraction of a px of their neighbours' line). With
    xy_zero_lock_keep_px > 0 (default 0, off) a flagged sample is kept when
    it lies within that distance of the straight line between the nearest
    unflagged samples above and below it; a block of flags with no unflagged
    sample beyond it (at an end of the stack) stays dropped. Kept samples
    count as unflagged everywhere (zero_lock false, fits, residual,
    n_xy_zero_lock); z_fit_status gains n_xy_zero_lock_kept and the QC table
    zero_lock_kept.

    END HOLD (xy_end_hold, default off). Beyond the outermost samples its fit
    kept, a polynomial xy curve otherwise runs on as the polynomial across
    planes no sample saw (a block of locks or trimmed samples at an end of
    the stack, which can span tens of um). With the option on it continues
    there as a straight line with the polynomial's value and slope at the
    outermost kept sample, separately for y and x. The curve's coefficient
    row gains y_hold_lo / y_hold_hi and x_hold_lo / x_hold_hi (the kept
    depth range; -inf / inf for the constant rigid fallback). Spline xy
    curves (xy_depth_fit 'pspline') are not held: their penalty already
    continues them straight.

    Setting z_polynomial_order and xy_polynomial_order to 1 recovers a linear
    ramp in z; setting them to 0 recovers a rigid offset per round with a
    constant z shift.

    THE Z FIT IS GATED, AND A STACK THAT CANNOT BE FITTED BORROWS ITS CURVE
    FROM ITS NEIGHBOURS. Step 2 above assumes every sampled plane produced a
    usable correlation peak. Deep in a thick gel that is not true: the bead
    signal can be gone over a contiguous run of planes, and the argmax of a
    flat landscape is arbitrary, which can put a swing several times the
    typical one on a single (fov, round). So:

      a) a z sample is DROPPED if its peak ZNCC is below z_min_score, or if
         |offset| sits on the +-(z_search_range * plane spacing) ceiling,
         which means the argmax railed rather than found a peak;
      b) if fewer than z_min_good_samples survive, NO POLYNOMIAL IS FITTED --
         the z coefficients are zero and the round falls back to its rigid xy,
         which is honest about having no depth information;
      c) finalize() then replaces those zeroed curves with the curve of the
         same round in the spatially adjacent fovs, if z_neighbor_substitution
         is on. This is a cross-fov step, so it cannot happen inside a
         per-fov fragment; it runs once, from `merlin -t <task> --check-done`.

    The substitution is justified by leave-one-out over fully sampled stacks:
    a curve borrowed from the 8-neighbourhood reproduces a stack's own fit to
    well under the span of the curves themselves. On the decode, at a matched
    misidentification rate, gating raises coding barcodes over the ungated
    cubic, while falling all the way back to a rigid offset at the first plane
    loses most of them.
    The depth-dependent xy polynomial is doing most of the work even when the
    z fit is broken, so dropping to rigid is the worst option, not the safe
    one.

    To restore the pre-gate behaviour exactly: z_min_score 0,
    z_reject_at_search_limit false, z_min_good_samples 0,
    z_neighbor_substitution false, z_polynomial_order 3.

    All correlations use plain cross-correlation rather than phase
    correlation. Whitening the spectrum amplifies the high-frequency noise
    that dominates the deep, dim planes and was the direct cause of the large
    outliers this task exists to avoid.
    """

    # Tuning options of the removed per-stack angle (see __init__ for how an
    # old analysis json or task.json that sets them is read).
    # FiducialRoundRotation has options of the same names for its own fit.
    _REMOVED_PARAMETERS = (
        'rotation_tiles', 'rotation_tile_min_snr', 'rotation_min_tiles',
        'rotation_min_planes', 'rotation_max_degrees',
        'rotation_max_spread_degrees', 'rotation_neighbor_substitution')

    # rigid_source values (see the class docstring)
    _RIGID_SOURCES = ('frame_and_walk', 'frame')

    def __init__(self, dataSet, parameters=None, analysisName=None):
        super().__init__(dataSet, parameters, analysisName)

        # ---- drift model ----
        # Order of the polynomial in z used for the z offset and for the xy
        # residual. 1 gives a linear ramp, 0 a constant offset, 3 a cubic.
        #
        # z defaults to 1, xy stays at 3. Gel expansion between rounds is a
        # bulk strain, which is linear in depth; the extra cubic freedom buys
        # nothing and costs stability where the samples are sparse. In
        # leave-one-out over the sampled planes -- hold one sample out, fit
        # the rest, predict it -- order 1 predicts better than order 3 on most
        # stacks. The xy residual is not a bulk strain (it is stage and
        # optical) and is left cubic.
        if 'z_polynomial_order' not in self.parameters:
            self.parameters['z_polynomial_order'] = 1
        if 'xy_polynomial_order' not in self.parameters:
            self.parameters['xy_polynomial_order'] = 3

        # ---- measurement ----
        # Half-width, in fiducial planes, of the integer z search.
        if 'z_search_range' not in self.parameters:
            self.parameters['z_search_range'] = 6

        # ---- z sample gate (see the class docstring) ----
        # Minimum peak ZNCC for a z sample to enter the fit. 0.5 is well below
        # the 0.9-1.0 a real bead lock scores and well above the 0.2-0.4 of a
        # dead plane. 0 disables the gate.
        if 'z_min_score' not in self.parameters:
            self.parameters['z_min_score'] = 0.5
        # Also drop a sample whose |offset| is at the search ceiling. A railed
        # argmax is not a measurement, and its score can still be high because
        # ZNCC is measured against whatever tissue is there, so the score gate
        # alone can let it through.
        if 'z_reject_at_search_limit' not in self.parameters:
            self.parameters['z_reject_at_search_limit'] = True
        # Fewer surviving samples than this and no polynomial is fitted at all.
        # 4 leaves order 1 two degrees of freedom of slack. 0 disables.
        if 'z_min_good_samples' not in self.parameters:
            self.parameters['z_min_good_samples'] = 4

        # ---- neighbour substitution, applied in finalize() ----
        if 'z_neighbor_substitution' not in self.parameters:
            self.parameters['z_neighbor_substitution'] = True
        # Stage-coordinate radii, in microns, tried in order until one holds
        # at least z_neighbor_min_donors usable donors. The defaults are the
        # 8-neighbourhood, the two-step ring and one wider, for a 280 um
        # pitch; scale them with the tile pitch on other layouts.
        if 'z_neighbor_rings_um' not in self.parameters:
            self.parameters['z_neighbor_rings_um'] = [400.0, 580.0, 800.0]
        if 'z_neighbor_min_donors' not in self.parameters:
            self.parameters['z_neighbor_min_donors'] = 3
        # A donor must itself be well measured, not merely fitted.
        if 'z_neighbor_min_samples' not in self.parameters:
            self.parameters['z_neighbor_min_samples'] = 8
        # Sample every n'th fiducial plane when measuring z / xy. The fits need
        # far fewer points than there are planes, and the z search is the
        # expensive half of the task.
        if 'z_sample_step' not in self.parameters:
            self.parameters['z_sample_step'] = 16
        if 'xy_sample_step' not in self.parameters:
            self.parameters['xy_sample_step'] = 6
        # Half-width, in pixels, of the xy peak search around the rigid offset.
        # The result is insensitive to this between about 3 and 20 px; it only
        # has to exclude the distant secondary maxima.
        if 'xy_search_bound' not in self.parameters:
            self.parameters['xy_search_bound'] = 10
        # Restrict the correlation to the first n rows of the frame. None uses
        # the whole frame. Only useful for held-out validation, where the
        # remaining rows score a shift they did not contribute to.
        # Minimum number of jointly non-zero pixels for a usable correlation.
        if 'minimum_overlap_pixels' not in self.parameters:
            self.parameters['minimum_overlap_pixels'] = 5000
        # Filtered fiducial planes to hold in memory. Each is a float32 frame.
        if 'plane_cache_size' not in self.parameters:
            self.parameters['plane_cache_size'] = 150

        # ---- robust fitting ----
        # Iteratively drop points more than robust_trim_sigma robust standard
        # deviations from the fit. Without this a single bad plane drags the
        # cubic by tens of pixels; with it the fit is unaffected.
        if 'robust_trim_iterations' not in self.parameters:
            self.parameters['robust_trim_iterations'] = 3
        if 'robust_trim_sigma' not in self.parameters:
            self.parameters['robust_trim_sigma'] = 3.0

        # ---- fiducial filtering ----
        # Overrides the inherited defaults. Zeroing the dimmest pixels and the
        # frame edges is what makes the bead texture correlate cleanly; the
        # inherited sparse_bead_fix path keeps only the top 1%, which is right
        # for sparse beads on a coverglass and wrong for a bead stack through
        # tissue.
        if 'edge_width_to_remove' not in self.parameters:
            self.parameters['edge_width_to_remove'] = 20
        # Zero every pixel below this percentile of the high-passed frame.
        # 5 keeps the brightest 95%. Note this is the opposite sense to the
        # inherited percentile_pixel_to_keep, which is a keep-above threshold.
        if 'zero_below_percentile' not in self.parameters:
            self.parameters['zero_below_percentile'] = 5

        # ---- application ----
        # 'weighted' interpolates between the two nearest planes; 'nearest'
        # snaps to the closest plane and discards the sub-step remainder.
        if 'interpolation' not in self.parameters:
            self.parameters['interpolation'] = 'weighted'

        if 'write_qc_table' not in self.parameters:
            self.parameters['write_qc_table'] = True

        # Threads over sampled z planes when measuring. Every plane's z search
        # and xy correlation is independent of every other, and the heavy
        # steps (OpenCV filtering, the FFTs, the ZNCC reductions) release the
        # GIL, so this scales the same way Decode's per-z pool does.
        # ---- rigid offset: which plane to measure it on ----
        # The 2D coverglass frame (fiducialFrame) is the default and is a poor
        # choice on some datasets. Some fovs can give either no correlation
        # peak at all or a lock onto a secondary maximum hundreds of pixels
        # away when measured there -- the frame is dominated by tissue
        # autofluorescence rather than beads. The SAME fovs can correlate
        # strongly a few microns into the sample. Beads are present at every
        # depth; it is frame 0 specifically that is bad.
        #
        # So: measure at the 2D frame, then walk INTO the stack while each next
        # plane is rigid_snr_ratio times better than the best so far, and keep
        # the best plane's offset. 1.0 would chase noise; the default demands a
        # real improvement. rigid_plane_search=0 keeps the old behaviour.
        if 'rigid_plane_search' not in self.parameters:
            self.parameters['rigid_plane_search'] = 0
        if 'rigid_plane_step' not in self.parameters:
            self.parameters['rigid_plane_step'] = 4
        if 'rigid_snr_ratio' not in self.parameters:
            self.parameters['rigid_snr_ratio'] = 1.5
        # The rigid search must be wide: the offset itself can be tens to
        # hundreds of px, far beyond xy_search_bound, which bounds the
        # per-plane RESIDUAL after the rigid shift.
        if 'rigid_search_bound' not in self.parameters:
            self.parameters['rigid_search_bound'] = 200
        # How far a LATER plane may move the estimate from the previous plane's.
        # Consecutive planes see the same rigid offset, so this is small; it is
        # what stops the walk from drifting cumulatively.
        if 'rigid_walk_bound' not in self.parameters:
            self.parameters['rigid_walk_bound'] = 15
        # Confirm a far first walk plane before it may overrule the 2D answer.
        # The first plane is searched wide (about zero), which is what lets the
        # walk overrule a bad 2D frame. On a self-similar bead field it can
        # also lock onto a ghost peak, a secondary maximum hundreds of px from
        # the true one whose snr is marginally higher and so beats
        # rigid_snr_ratio x the 2D snr. Every later plane is searched only
        # +-rigid_walk_bound about it, so nothing corrects it. With this on, a
        # first-plane answer more than rigid_walk_bound from the 2D answer is
        # accepted only if a wide search on the next walk plane
        # (rigid_plane_step deeper, and still inside rigid_plane_search) lands
        # within rigid_walk_bound of it AND passes the same snr test
        # (rigid_snr_ratio x the 2D snr). A confirming peak within a pixel of
        # zero shift does not count when the 2D answer is more than
        # rigid_walk_bound from zero: two frames from the same camera share
        # its fixed pattern, which correlates at exactly zero shift, so two
        # planes "agreeing" there is no evidence. Otherwise the 2D answer is
        # kept and the walk stops. Restarting the walk from the 2D answer
        # instead (the first plane searched tightly about it) is worse: that
        # plane's local peak can sit a few px from the 2D answer, and z
        # samples measured at the offset it gives fail the gate. Agreement of
        # two DEEPER planes is not used either: they can agree on a ghost
        # while the first plane and the 2D frame are right, so the check
        # starts from the first plane and its snr test. False keeps the
        # earlier behaviour exactly.
        if 'rigid_walk_confirm' not in self.parameters:
            self.parameters['rigid_walk_confirm'] = False
        if not isinstance(self.parameters['rigid_walk_confirm'],
                          (bool, np.bool_)):
            raise ValueError('rigid_walk_confirm must be true or false')
        # Where the rigid offset comes from (RIGID SOURCE in the class
        # docstring). 'frame_and_walk' (the default, the behaviour before the
        # option): the 2D fiducial frame, refined by the walk into the bead
        # stack above. 'frame': the 2D fiducial frame alone; the walk options
        # (rigid_plane_search, rigid_plane_step, rigid_snr_ratio,
        # rigid_walk_bound, rigid_walk_confirm) are not used. It applies to
        # every channel, rigid_only_channels included.
        if 'rigid_source' not in self.parameters:
            self.parameters['rigid_source'] = 'frame_and_walk'
        if self.parameters['rigid_source'] not in self._RIGID_SOURCES:
            raise ValueError('rigid_source must be one of %s, not %r'
                             % (list(self._RIGID_SOURCES),
                                self.parameters['rigid_source']))
        # ---- z sampled at each depth's own xy (see the class docstring) ----
        # The z samples are measured with the moving plane shifted by ONE xy,
        # the rigid offset, which is right only at the depth the rigid offset
        # was measured at. Where the stack's xy moves by a few px with depth,
        # the deep z samples compare misaligned bead textures, their ZNCC
        # collapses and they fail the gate, although the xy pass (searched
        # +-xy_search_bound about the rigid offset) finds the drift without
        # trouble. With this on, after the first z and xy fits the z samples
        # are measured again with each moving plane shifted by the xy
        # polynomial at that sample's depth, z is refitted (same gate, robust
        # fit and z_min_good_samples), and xy is measured again on the new z
        # curve. False keeps the earlier behaviour exactly.
        if 'z_xy_refine' not in self.parameters:
            self.parameters['z_xy_refine'] = False
        if not isinstance(self.parameters['z_xy_refine'], (bool, np.bool_)):
            raise ValueError('z_xy_refine must be true or false')
        # ---- xy samples: drop zero-shift locks (XY ZERO-SHIFT LOCK in the
        # class docstring) ----
        # Two frames from the same camera share its fixed pattern, which
        # correlates at exactly zero shift. On a plane with little bead
        # texture that spike can beat the beads inside the xy window, and the
        # sample reads (0, 0) although the stack is offset; rigid_walk_confirm
        # rejects the same lock for the rigid offset. With this on, an xy
        # sample is dropped when the correlation at zero shift is at least the
        # window's best (the spike is the peak, or lies just outside the
        # window and its shoulder is), the window's best pixel is within
        # xy_zero_lock_reach_px of zero shift, and the stack's rigid offset is
        # more than xy_zero_lock_min_rigid_px from zero. Dropped samples
        # enter neither the xy fit nor z_xy_refine's xy fit and count as not
        # kept; xy is the cubic through the rest at every depth (no end
        # hold). False keeps the earlier behaviour exactly.
        #
        # The two distances:
        #   - reach 3 px: where the window misses zero shift by 1 or 2 px its
        #     best pixel is the one nearest zero shift (the spike's shoulder
        #     after the 3x3 median and the high pass); 3 or more px away it
        #     is not;
        #   - rigid offset 2 px: samples near zero shift in stacks that sit
        #     within 2 px of zero score like every other sample, so those
        #     stacks really are near zero; beyond 2 px they score far lower
        #     and are locks. (3.5 px was tried: the near-zero samples it kept
        #     were mostly locks.)
        if 'xy_reject_zero_lock' not in self.parameters:
            self.parameters['xy_reject_zero_lock'] = False
        if not isinstance(self.parameters['xy_reject_zero_lock'],
                          (bool, np.bool_)):
            raise ValueError('xy_reject_zero_lock must be true or false')
        if 'xy_zero_lock_reach_px' not in self.parameters:
            self.parameters['xy_zero_lock_reach_px'] = 3.0
        if 'xy_zero_lock_min_rigid_px' not in self.parameters:
            self.parameters['xy_zero_lock_min_rigid_px'] = 2.0
        # xy_zero_lock_keep_px (0 = off): a flagged sample is kept when it
        # lies within this distance of the straight line between the nearest
        # unflagged samples above and below it. The lock test takes the rigid
        # offset for where the stack sits, but a stack whose xy drifts a few
        # px over depth can really pass within reach of zero, and its flagged
        # samples there continue their neighbours' line to a fraction of a
        # px; dropping them leaves the cubic to cross the gap alone, several
        # px off. A true lock reads ~0 while its neighbours sit where the
        # stack is. Flagged samples with no unflagged sample beyond them (a
        # block at an end of the stack) stay dropped.
        if 'xy_zero_lock_keep_px' not in self.parameters:
            self.parameters['xy_zero_lock_keep_px'] = 0.0
        for name in ('xy_zero_lock_reach_px', 'xy_zero_lock_min_rigid_px',
                     'xy_zero_lock_keep_px'):
            value = self.parameters[name]
            if isinstance(value, (bool, np.bool_)) \
                    or not isinstance(value, (int, float, np.integer,
                                              np.floating)) \
                    or not np.isfinite(value) or value < 0:
                raise ValueError('%s must be a number >= 0, not %r'
                                 % (name, value))
        # xy_end_hold (default false): a polynomial xy curve continues as a
        # straight line (its value and slope there) beyond the outermost
        # samples its fit kept, instead of the polynomial running on across
        # planes no sample saw (a block of locks or trimmed samples at an end
        # of the stack). Spline xy curves (xy_depth_fit 'pspline') are not
        # held: their penalty already continues them straight.
        if 'xy_end_hold' not in self.parameters:
            self.parameters['xy_end_hold'] = False
        if not isinstance(self.parameters['xy_end_hold'], (bool, np.bool_)):
            raise ValueError('xy_end_hold must be true or false')
        # Channels that get a rigid xy offset and NO 3D warp. Empty by
        # default, so nothing changes for a dataset that does not set it.
        if 'rigid_only_channels' not in self.parameters:
            self.parameters['rigid_only_channels'] = []
        # Fit-quality guard. A bad rigid offset does not announce itself in the
        # offset -- an in-band offset can agree with its neighbours and still
        # be wrong -- but it DOES show up in the residual of the polynomial
        # fitted on top of it. Set these thresholds well above the tail of
        # ordinary fits and well below a failed one, so they flag a real
        # failure without crying about ordinary variation.
        if 'max_z_fit_residual' not in self.parameters:
            self.parameters['max_z_fit_residual'] = 0.5       # microns
        if 'max_xy_fit_residual' not in self.parameters:
            self.parameters['max_xy_fit_residual'] = 0.5       # pixels
        if 'min_xy_planes_kept' not in self.parameters:
            self.parameters['min_xy_planes_kept'] = 0.5        # fraction
        if 'stack_num_threads' not in self.parameters:
            # Threads over DISTINCT FIDUCIAL STACKS. per_z_slice_num_threads
            # only fans out sampled planes, and the z pass has few of those, so
            # per-z threads sit partly idle while the stacks queue up behind
            # each other. 1 keeps the previous serial-over-stacks behaviour.
            # Total concurrency is stack_num_threads x per_z_slice_num_threads,
            # so keep the product near the cores actually allocated.
            self.parameters['stack_num_threads'] = 1
        if 'per_z_slice_num_threads' not in self.parameters:
            self.parameters['per_z_slice_num_threads'] = 1

        # ---- in-plane rotation: one angle per round (see the class docstring) ----
        # Name of a FiducialRoundRotation task. Every stack of a round gets
        # that task's round angle. None (the default): no rotation at all,
        # and nothing is computed or written differently.
        if 'rotation_task' not in self.parameters:
            self.parameters['rotation_task'] = None

        # ---- per-fov linear part that changes with depth (see the class
        # docstring, affine_correction) ----
        # False (the default): no linear part; nothing is measured, computed
        # or written differently.
        if 'affine_correction' not in self.parameters:
            self.parameters['affine_correction'] = False
        if not isinstance(self.parameters['affine_correction'],
                          (bool, np.bool_)):
            raise ValueError('affine_correction must be true or false')
        # Order of the polynomial in depth fitted to each element of the
        # linear part; 1 is a straight line in depth. On real thick-gel
        # stacks, leaving one sample out at a time, orders 1, 2 and 3
        # predicted it equally well; predicting the deepest quarter of the
        # samples from the rest, order 1 was usually better than 2 and 3
        # (the higher orders swing at the
        # ends, which a fitted L reaches wherever the deep tile fits fail).
        # Order 0 was worse than 1 where L changes with depth.
        if 'affine_polynomial_order' not in self.parameters:
            self.parameters['affine_polynomial_order'] = 1
        # Fewer usable samples than this and no linear part is fitted: the
        # stack keeps the identity and is registered exactly as without the
        # option, and a fit-quality flag is written.
        if 'affine_min_samples' not in self.parameters:
            self.parameters['affine_min_samples'] = 8
        # The tile measurement, as FiducialRoundRotation's: tiles per side,
        # minimum tile snr, minimum usable tiles per sample.
        if 'affine_tiles' not in self.parameters:
            self.parameters['affine_tiles'] = 6
        if 'affine_tile_min_snr' not in self.parameters:
            self.parameters['affine_tile_min_snr'] = 8.0
        if 'affine_min_tiles' not in self.parameters:
            self.parameters['affine_min_tiles'] = 8
        # Residual passes of the tile fit on the plane resampled by the fit so
        # far (as FiducialRoundRotation's refine_passes); 0 = one fit only.
        if 'affine_refine_passes' not in self.parameters:
            self.parameters['affine_refine_passes'] = 1
        for name in ('affine_polynomial_order', 'affine_min_samples',
                     'affine_tiles', 'affine_min_tiles',
                     'affine_refine_passes'):
            value = self.parameters[name]
            if not isinstance(value, (int, np.integer)) \
                    or isinstance(value, bool) or value < 0:
                raise ValueError('%s must be an integer >= 0' % name)
        if self.parameters['affine_tiles'] < 2:
            raise ValueError('affine_tiles must be at least 2')
        # The linear part is what a fov does on top of the round angle. Without
        # rotation_task there is no round angle, the planes are not turned
        # back, and L also takes up the turn of the whole sample (a general
        # 2x2 holds a small turn as well as stretch and shear). Allowed since
        # 2026-11: on a dataset whose round angle cannot be measured reliably
        # (a defocused surface frame) L is the only in-plane model.

        # ---- depth curves (see the class docstring, DEPTH CURVES) ----
        # 'polynomial' (the default): every curve in depth is a polynomial of
        # its option's order (z_polynomial_order, xy_polynomial_order,
        # affine_polynomial_order, bspline_polynomial_order) and nothing is
        # computed or written differently. 'pspline': every curve is a
        # penalised cubic B-spline instead -- depth_spline_intervals equal
        # intervals over the stack's depth range, a second-difference penalty
        # whose weight generalised cross-validation picks per curve (with
        # gamma depth_spline_gcv_gamma), so a curve is a straight line unless
        # its samples call for more -- with the same robust trimming. The
        # *_polynomial_order options are then not used.
        if 'depth_fit' not in self.parameters:
            self.parameters['depth_fit'] = 'polynomial'
        if self.parameters['depth_fit'] not in ('polynomial', 'pspline'):
            raise ValueError("depth_fit must be 'polynomial' or 'pspline'")
        # per-curve overrides, read where used (absent or null = depth_fit),
        # so a task saved before they existed reloads unchanged
        for kind in self._CURVE_KINDS:
            value = self.parameters.get('%s_depth_fit' % kind)
            if value is not None and value not in ('polynomial', 'pspline'):
                raise ValueError("%s_depth_fit must be 'polynomial' or "
                                 "'pspline' (or absent: depth_fit)" % kind)
        if 'depth_spline_intervals' not in self.parameters:
            self.parameters['depth_spline_intervals'] = 12
        if 'depth_spline_gcv_gamma' not in self.parameters:
            self.parameters['depth_spline_gcv_gamma'] = 1.4

        # ---- per-fov smooth field across the frame that changes with depth
        # (see the class docstring, bspline_correction) ----
        # False (the default): nothing is measured, computed or written
        # differently. True: a cubic tensor B-spline field with
        # bspline_intervals intervals per side ((bspline_intervals + 3)^2
        # coefficients per component), measured on bspline_tiles x
        # bspline_tiles tiles at every xy sample depth, its penalty weight
        # picked per sample by GCV (gamma bspline_gcv_gamma); each coefficient
        # is then a curve in depth (bspline_polynomial_order, or a spline with
        # depth_fit 'pspline'). It replaces affine_correction (a linear map
        # is one such field), so the two cannot both be on.
        if 'bspline_correction' not in self.parameters:
            self.parameters['bspline_correction'] = False
        if not isinstance(self.parameters['bspline_correction'],
                          (bool, np.bool_)):
            raise ValueError('bspline_correction must be true or false')
        for name, default in (('bspline_intervals', 2), ('bspline_tiles', 8),
                              ('bspline_min_tiles', 16),
                              ('bspline_refine_passes', 1),
                              ('bspline_min_samples', 8),
                              ('bspline_polynomial_order', 3)):
            if name not in self.parameters:
                self.parameters[name] = default
        if 'bspline_tile_min_snr' not in self.parameters:
            self.parameters['bspline_tile_min_snr'] = 8.0
        if 'bspline_gcv_gamma' not in self.parameters:
            self.parameters['bspline_gcv_gamma'] = 1.4
        for name in ('depth_spline_intervals', 'bspline_intervals',
                     'bspline_tiles', 'bspline_min_tiles',
                     'bspline_refine_passes', 'bspline_min_samples',
                     'bspline_polynomial_order'):
            value = self.parameters[name]
            if not isinstance(value, (int, np.integer)) \
                    or isinstance(value, bool) or value < 0:
                raise ValueError('%s must be an integer >= 0' % name)
        if self.parameters['depth_spline_intervals'] < 1 \
                or self.parameters['bspline_intervals'] < 1:
            raise ValueError('depth_spline_intervals and bspline_intervals '
                             'must be at least 1')
        if self.parameters['bspline_tiles'] < 2:
            raise ValueError('bspline_tiles must be at least 2')
        if self.parameters['bspline_correction']:
            if self.parameters['affine_correction']:
                raise ValueError('bspline_correction and affine_correction '
                                 'cannot both be on: the B-spline field holds '
                                 'the linear part')
            if self.parameters['rotation_task']:
                raise ValueError('bspline_correction is not implemented with '
                                 'rotation_task')
        # bspline_channels (default unset = every stack): the data channels
        # (names or indices) whose fiducial stacks get the frame field; the
        # other stacks are not measured for it and are registered exactly as
        # without bspline_correction (field zero, xy samples the whole-frame
        # shift). The channels of one stack share its field, so listing one
        # of them fits the whole stack. For testing a per-round field (one
        # round only) against the field on every round.
        if 'bspline_channels' not in self.parameters:
            self.parameters['bspline_channels'] = None
        channels = self.parameters['bspline_channels']
        if channels is not None and (
                not isinstance(channels, (list, tuple))
                or not all(isinstance(c, str) or (
                    isinstance(c, (int, np.integer))
                    and not isinstance(c, (bool, np.bool_)))
                    for c in channels)):
            raise ValueError('bspline_channels must be a list of data channel '
                             'names or indices, not %r' % (channels,))
        # bspline_end_hold (default false): the field is held constant beyond
        # the depth range of its stack's good samples (each coefficient keeps
        # its value at the outermost good sample depth) instead of its depth
        # curves running on across planes no sample saw. Where the good
        # samples end well above the bottom of the stack, the extrapolated
        # field can reach hundreds of px at the frame border, which Decode's
        # adaptive crop then trims from the whole fov.
        if 'bspline_end_hold' not in self.parameters:
            self.parameters['bspline_end_hold'] = False
        if not isinstance(self.parameters['bspline_end_hold'],
                          (bool, np.bool_)):
            raise ValueError('bspline_end_hold must be true or false')

        # Options of the removed per-stack angle, and how an old analysis json
        # or saved task.json that still sets them is read. Dropping them where
        # they carry nothing keeps the saved and the regenerated parameters of
        # an existing dataset equal.
        #   - the tuning options in _REMOVED_PARAMETERS: dropped, whatever
        #     their value (they had defaults, so every task saved while they
        #     existed carries them);
        #   - rotation_correction false: dropped (the old default: no
        #     rotation);
        #   - rotation_correction true with rotation_task: dropped (earlier
        #     versions required it for the round angle; it adds nothing);
        #   - rotation_correction true without rotation_task: a task that
        #     measured an angle per stack. It is kept, so the task still loads
        #     and the tables it wrote (the angle is in their rotation_radians
        #     column) can be read and applied, but _run_analysis and
        #     finalize() refuse to run it.
        for name in self._REMOVED_PARAMETERS:
            self.parameters.pop(name, None)
        legacy = self.parameters.get('rotation_correction')
        if legacy is not None:
            if not isinstance(legacy, (bool, np.bool_)):
                raise ValueError('rotation_correction must be true or false')
            if not legacy and self.parameters['rotation_task']:
                raise ValueError(
                    'rotation_correction false contradicts rotation_task; '
                    'drop rotation_correction (rotation_task alone turns the '
                    'round angle on)')
            if not legacy or self.parameters['rotation_task']:
                del self.parameters['rotation_correction']
        # (fov, dataChannel) -> angle the moving planes are turned back by
        # while they are measured; empty unless rotation_task is set.
        self._measurementRotation = {}
        # (fov, dataChannel) -> the flagged xy samples xy_zero_lock_keep_px
        # kept, from the stack's last xy measurement
        self._zeroLockKept = {}
        # z_xy_refine: the number of refinement passes. Deliberately not an
        # option; it is an attribute only so the alternative can be
        # re-measured. On stacks whose xy moves by a few px with depth, a
        # second pass did not change the good-sample counts, moved the
        # residuals both ways and cost more time.
        self._zXyRefinePasses = 1
        # fov -> per-channel record of the rigid walk, written as the
        # rigid_walk table when rigid_walk_confirm is on.
        self._rigidWalkRecords = {}

        self._planeCache = {}
        self._planeCacheLock = threading.Lock()
        # rfft2 of the FIXED plane, which is channel 0 and therefore identical
        # for every data channel at a given plane index. Without this it is
        # recomputed once per channel per sampled plane -- many redundant
        # full-frame transforms per fov.
        self._fftCache = {}
        self._fftCacheLock = threading.Lock()

    def fragment_count(self):
        return len(self.dataSet.get_fovs())

    def get_estimated_memory(self):
        return 8192

    def get_estimated_time(self):
        return 60

    def get_dependencies(self):
        if self.parameters['rotation_task']:
            return [self.parameters['rotation_task']]
        return []

    def _refuse_stack_rotation(self, step: str) -> None:
        """A task saved with the removed per-stack angle (rotation_correction
        true without rotation_task) loads, so its tables can still be read,
        but it does not run: rerunning it without the angle would silently
        change what the saved parameters say was done."""
        if self.parameters.get('rotation_correction', False):
            raise ValueError(
                '%s: cannot run %s. rotation_correction without rotation_task '
                'is the per-stack angle, which was removed. Set rotation_task '
                'to a FiducialRoundRotation task (one angle per round) or drop '
                'rotation_correction (no rotation). The tables this task has '
                'already written can still be read.'
                % (self.get_analysis_name(), step))

    # ==================================================================
    # filtering and correlation primitives
    # ==================================================================

    def _filter(self, inputImage: np.ndarray) -> np.ndarray:
        """High-pass the fiducial frame and suppress everything that does not
        carry alignable texture."""
        highPassSigma = self.parameters['highpass_sigma']
        image = np.asarray(inputImage)

        if self.parameters['median_filter']:
            image = cv2.medianBlur(image.astype(np.uint16), ksize=3)

        if highPassSigma is None:
            filtered = image.astype(np.float64)
        else:
            filterSize = int(2 * np.ceil(2 * highPassSigma) + 1)
            filtered = image.astype(np.float64) - cv2.GaussianBlur(
                image, (filterSize, filterSize), highPassSigma,
                borderType=cv2.BORDER_REPLICATE)

        edgeWidth = self.parameters['edge_width_to_remove']
        if edgeWidth > 0:
            filtered[:edgeWidth] = 0
            filtered[-edgeWidth:] = 0
            filtered[:, :edgeWidth] = 0
            filtered[:, -edgeWidth:] = 0

        percentile = self.parameters['zero_below_percentile']
        if percentile is not None and percentile > 0:
            filtered[filtered < np.percentile(filtered, percentile)] = 0

        return filtered

    def _fiducial_plane(self, dataChannel: int, fov: int,
                        planeIndex: int) -> np.ndarray:
        """Filtered plane planeIndex of the 3D fiducial stack, cached.

        The stack is read a frame at a time rather than through
        get_fiducial3D_stack: a 399 plane stack is 3.3 GB as uint16 and twice
        that once filtered, and only a handful of planes are live at once.
        """
        theta = self._measurementRotation.get((fov, dataChannel), 0.0)
        key = (dataChannel, fov, planeIndex, theta)
        cached = self._planeCache.get(key)
        if cached is not None:
            return cached

        dataOrganization = self.dataSet.get_data_organization()
        frameIndices = dataOrganization.get_fiducial3D_stack_frame_indices(
            dataChannel)
        planeIndex = int(np.clip(planeIndex, 0, len(frameIndices) - 1))
        key = (dataChannel, fov, planeIndex, theta)
        cached = self._planeCache.get(key)
        if cached is not None:
            return cached

        rawPlane = self.dataSet.load_image(
            dataOrganization.get_fiducial3D_filename(dataChannel, fov),
            frameIndices[planeIndex])
        filtered = self._filter(rawPlane).astype(np.float32)
        if theta != 0.0:
            filtered = self._rotate_about_centre(filtered, theta)
        # Filtering happens outside the lock, so two threads may occasionally
        # compute the same plane; that is wasted work, not a wrong answer. The
        # lock only covers the eviction check, which is the part that is not
        # atomic. plane_cache_size may need raising when threading: many more
        # planes are in flight at once.
        with self._planeCacheLock:
            if len(self._planeCache) >= self.parameters['plane_cache_size']:
                self._planeCache.clear()
            self._planeCache[key] = filtered
        return filtered

    def _fiducial_plane_at_z(self, dataChannel: int, fov: int,
                             zPosition: float) -> np.ndarray:
        """Filtered fiducial plane at an arbitrary z, linearly interpolated
        between the two bracketing planes."""
        zPositions = np.asarray(
            self.dataSet.get_data_organization()
            .get_fiducial3D_stack_frame_zPos(dataChannel), dtype=float)
        planeCount = len(zPositions)
        fractionalIndex = np.interp(zPosition, zPositions,
                                    np.arange(planeCount, dtype=float))
        lowerIndex = int(np.clip(np.floor(fractionalIndex), 0, planeCount - 2))
        weight = float(fractionalIndex - lowerIndex)
        if weight <= 1e-9:
            return self._fiducial_plane(dataChannel, fov, lowerIndex)
        return ((1.0 - weight) * self._fiducial_plane(
                    dataChannel, fov, lowerIndex)
                + weight * self._fiducial_plane(
                    dataChannel, fov, lowerIndex + 1))

    @staticmethod
    def _shift_image(image: np.ndarray, dy: float, dx: float) -> np.ndarray:
        """Translate an image by (dy, dx), filling with zeros."""
        return cv2.warpAffine(
            np.ascontiguousarray(image, dtype=np.float32),
            np.float32([[1, 0, dx], [0, 1, dy]]),
            (image.shape[1], image.shape[0]),
            flags=cv2.INTER_LINEAR, borderValue=0)

    @staticmethod
    def _rotate_about_centre(image: np.ndarray, theta: float) -> np.ndarray:
        """out(q) = image(c + R(theta) (q - c)), c the frame centre, zero
        fill: a moving plane put back into the reference orientation."""
        height, width = image.shape
        cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
        c, s = np.cos(theta), np.sin(theta)
        matrix = np.float32([[c, -s, cx - c * cx + s * cy],
                             [s, c, cy - s * cx - c * cy]])
        return cv2.warpAffine(
            np.ascontiguousarray(image, dtype=np.float32), matrix,
            (width, height), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderValue=0)

    @staticmethod
    def _rotate_vector(vector, theta: float):
        """R(theta) applied to an (x, y) pair (or to coefficient arrays)."""
        x, y = vector
        c, s = np.cos(theta), np.sin(theta)
        return c * x - s * y, s * x + c * y

    def _sample_shift(self, rigidY: float, rigidX: float, shiftCoefficients,
                      zPosition: float):
        """The (dy, dx) a moving plane is shifted by when sampled at
        zPosition: the rigid offset, or, given (y, x) curves (z_xy_refine),
        the xy fit at that depth."""
        if shiftCoefficients is None:
            return rigidY, rigidX
        yCoefficients, xCoefficients = shiftCoefficients
        return (float(self._curve_eval('xy', yCoefficients, float(zPosition))),
                float(self._curve_eval('xy', xCoefficients, float(zPosition))))

    def _zncc(self, first: np.ndarray, second: np.ndarray) -> float:
        """Normalised cross-correlation over the jointly non-zero pixels."""
        overlap = (first != 0) & (second != 0)
        if overlap.sum() < self.parameters['minimum_overlap_pixels']:
            return np.nan
        a = first[overlap] - first[overlap].mean()
        b = second[overlap] - second[overlap].mean()
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

    @staticmethod
    def _parabolic_vertex(left: float, centre: float, right: float) -> float:
        """Sub-sample offset of the vertex of the parabola through three
        equally spaced samples, clipped to the central interval."""
        denominator = left - 2 * centre + right
        if abs(denominator) < 1e-12:
            return 0.0
        return float(np.clip(0.5 * (left - right) / denominator, -1, 1))

    def _fixed_fft(self, fixedImage: np.ndarray, fixedKey):
        """rfft2 of the fixed plane, cached on fixedKey.

        Exact: the same transform, computed once instead of once per channel.
        fixedKey=None disables the cache.
        """
        if fixedKey is None:
            return np.fft.rfft2(fixedImage)
        cached = self._fftCache.get(fixedKey)
        if cached is not None:
            return cached
        transformed = np.fft.rfft2(fixedImage)
        with self._fftCacheLock:
            if len(self._fftCache) >= self.parameters['plane_cache_size']:
                self._fftCache.clear()
            self._fftCache[fixedKey] = transformed
        return transformed

    def _bounded_correlation_peak(self, fixedImage: np.ndarray,
                                  movingImage: np.ndarray,
                                  centreY: float, centreX: float,
                                  fixedKey=None, bound=None,
                                  zeroShift=False):
        """Peak of the cross-correlation of two frames, searched only within
        xy_search_bound pixels of (centreY, centreX).

        Returns (dy, dx, snr, onEdge) where (dy, dx) is the shift to apply
        to movingImage to bring it onto fixedImage. With zeroShift, a fifth
        element (zeroBest, peakDistance) describes zero shift for
        xy_reject_zero_lock: zeroBest is true when the correlation at zero
        shift is at least the window's best (whether zero shift lies in the
        window or not), peakDistance is the distance of the window's best
        pixel (before the sub-pixel step) from zero shift.
        """
        correlation = np.fft.irfft2(
            self._fixed_fft(fixedImage, fixedKey)
            * np.conj(np.fft.rfft2(movingImage)),
            s=fixedImage.shape)
        height, width = correlation.shape

        if bound is None:
            bound = self.parameters['xy_search_bound']
        rows = np.arange(int(np.floor(centreY)) - bound,
                         int(np.ceil(centreY)) + bound + 1)
        columns = np.arange(int(np.floor(centreX)) - bound,
                            int(np.ceil(centreX)) + bound + 1)
        window = correlation[np.mod(rows, height)[:, None],
                             np.mod(columns, width)[None, :]]

        i, j = np.unravel_index(np.argmax(window), window.shape)
        peakY, peakX = rows[i], columns[j]

        # Refine against the full surface so the parabola is not distorted by
        # the window edge, but only when the peak is interior to the window.
        subY = subX = 0.0
        if 0 < i < window.shape[0] - 1:
            subY = self._parabolic_vertex(
                correlation[(peakY - 1) % height, peakX % width],
                correlation[peakY % height, peakX % width],
                correlation[(peakY + 1) % height, peakX % width])
        if 0 < j < window.shape[1] - 1:
            subX = self._parabolic_vertex(
                correlation[peakY % height, (peakX - 1) % width],
                correlation[peakY % height, peakX % width],
                correlation[peakY % height, (peakX + 1) % width])

        snr = float((window.max() - correlation.mean())
                    / (correlation.std() + 1e-12))
        onEdge = bool(i in (0, window.shape[0] - 1)
                      or j in (0, window.shape[1] - 1))
        if zeroShift:
            zeroBest = bool(correlation[0, 0] >= window[i, j])
            peakDistance = float(np.hypot(peakY, peakX))
            return (peakY + subY, peakX + subX, snr, onEdge,
                    (zeroBest, peakDistance))
        return peakY + subY, peakX + subX, snr, onEdge

    def _robust_polyfit(self, z: np.ndarray, values: np.ndarray,
                        order: int, usable=None) -> np.ndarray:
        """Polynomial fit with iterative sigma trimming.

        Returns the coefficients in np.polyval order. Points that survive the
        trimming are the ones the fit is based on; the trimmed ones are
        recorded in the QC table by the caller. usable (boolean, one per
        point; None = all) leaves points out of the fit altogether, as if
        they were not finite.
        """
        z = np.asarray(z, dtype=float)
        values = np.asarray(values, dtype=float)
        finite = np.isfinite(z) & np.isfinite(values)
        if usable is not None:
            finite &= np.asarray(usable, dtype=bool)
        if finite.sum() < order + 2:
            return np.zeros(order + 1), finite

        kept = finite.copy()
        for _ in range(self.parameters['robust_trim_iterations']):
            if kept.sum() < order + 2:
                break
            coefficients = np.polyfit(z[kept], values[kept], order)
            residuals = values - np.polyval(coefficients, z)
            scale = 1.4826 * np.median(
                np.abs(residuals[kept] - np.median(residuals[kept]))) + 1e-9
            candidate = finite & (np.abs(residuals)
                                  < self.parameters['robust_trim_sigma'] * scale)
            if candidate.sum() < order + 2:
                break
            kept = candidate

        if kept.sum() < order + 2:
            kept = finite
        return np.polyfit(z[kept], values[kept], order), kept

    # ---- depth curves: polynomial (default) or penalised spline ----------
    # Every curve in depth is fitted, evaluated, stored and re-fitted through
    # these, with its kind: 'z' (z offset), 'xy' (xy shift), 'affine' (the
    # linear part's elements) or 'bspline' (the frame B-spline's
    # coefficients). Each kind is a polynomial or a spline by its
    # <kind>_depth_fit option, else by depth_fit. A curve is a coefficient
    # array: np.polyval order for 'polynomial', the spline coefficients over
    # _depth_domain() for 'pspline'.

    _CURVE_KINDS = ('z', 'xy', 'affine', 'bspline')

    def _depth_fit_of(self, kind: str) -> str:
        """'polynomial' or 'pspline' for curves of this kind."""
        if kind not in self._CURVE_KINDS:
            raise ValueError('unknown depth curve kind %r' % (kind,))
        value = self.parameters.get('%s_depth_fit' % kind)
        return self.parameters['depth_fit'] if value is None else value

    def _spline_depth(self, kind: str) -> bool:
        return self._depth_fit_of(kind) == 'pspline'

    def _depth_domain(self):
        """(lo, hi): every depth a curve is evaluated at -- the image planes
        and every channel's fiducial planes."""
        if getattr(self, '_depthDomainCache', None) is None:
            organization = self.dataSet.get_data_organization()
            depths = [np.asarray(self.dataSet.get_z_positions(), dtype=float)]
            for dataChannel in organization.get_data_channels():
                depths.append(np.asarray(
                    organization.get_fiducial3D_stack_frame_zPos(dataChannel),
                    dtype=float))
            depths = np.concatenate(depths)
            lo, hi = float(depths.min()), float(depths.max())
            if hi <= lo:
                hi = lo + 1.0
            self._depthDomainCache = (lo, hi)
        return self._depthDomainCache

    def _depth_basis(self, z) -> np.ndarray:
        lo, hi = self._depth_domain()
        return bspline_basis(z, lo, hi,
                             int(self.parameters['depth_spline_intervals']))

    def _curve_size(self, kind: str, order: int) -> int:
        if self._spline_depth(kind):
            return int(self.parameters['depth_spline_intervals']) + 3
        return int(order) + 1

    def _curve_zero(self, kind: str, order: int) -> np.ndarray:
        zero = np.zeros(self._curve_size(kind, order))
        if kind == 'bspline' and self._end_held(kind):
            # held field curves carry their (lo, hi): unbounded for zero
            return np.r_[zero, -np.inf, np.inf]
        return zero

    def _curve_constant(self, kind: str, value: float,
                        order: int) -> np.ndarray:
        """The constant curve: for a spline every coefficient is the value
        (the basis sums to 1)."""
        if kind == 'bspline' and self._end_held(kind):
            constant = (np.full(self._curve_size(kind, order), float(value))
                        if self._spline_depth(kind)
                        else np.r_[np.zeros(int(order)), float(value)])
            return np.r_[constant, -np.inf, np.inf]
        if self._spline_depth(kind):
            return np.full(self._curve_size(kind, order), float(value))
        if self._end_held(kind):
            return np.r_[np.zeros(int(order)), float(value), -np.inf, np.inf]
        return np.r_[np.zeros(int(order)), float(value)]

    def _end_held(self, kind: str) -> bool:
        """Curves that carry a depth range as two trailing entries, (lo, hi).
        xy_end_hold: polynomial xy curves, straight beyond the samples their
        fit kept. bspline_end_hold: the field's coefficient curves (spline or
        polynomial), constant beyond the stack's good field samples."""
        if kind == 'xy':
            return (bool(self.parameters.get('xy_end_hold'))
                    and not self._spline_depth('xy'))
        if kind == 'bspline':
            return bool(self.parameters.get('bspline_end_hold'))
        return False

    def _curve_eval(self, kind: str, coefficients, z):
        """The curve at depth(s) z (a float for a scalar z)."""
        scalar = np.ndim(z) == 0
        if kind == 'bspline' and self._end_held(kind):
            # bspline_end_hold: evaluated at the depth clipped to (lo, hi),
            # i.e. constant beyond the good field samples
            coefficients = np.asarray(coefficients, dtype=float)
            lo, hi = coefficients[-2], coefficients[-1]
            coefficients = coefficients[:-2]
            z = np.clip(np.asarray(z, dtype=float), lo, hi)
        if self._spline_depth(kind):
            values = self._depth_basis(np.atleast_1d(z)) @ np.asarray(
                coefficients, dtype=float)
            return float(values[0]) if scalar else values
        if kind == 'xy' and self._end_held(kind):
            coefficients = np.asarray(coefficients, dtype=float)
            polynomial, (lo, hi) = coefficients[:-2], coefficients[-2:]
            depth = np.asarray(z, dtype=float)
            inside = np.clip(depth, lo, hi)
            values = (np.polyval(polynomial, inside)
                      + np.polyval(np.polyder(polynomial), inside)
                      * (depth - inside))
            return float(values) if scalar else values
        values = np.polyval(coefficients, z)
        return float(values) if scalar else values

    def _spline_minimum_points(self) -> int:
        # the penalty's null space is a straight line: two points fix it, and
        # the trimming needs slack on top
        return 4

    def _robust_curvefit(self, kind: str, z: np.ndarray, values: np.ndarray,
                         order: int, usable=None):
        """_robust_polyfit for the task's depth curves: the polynomial fit
        itself for 'polynomial'; for 'pspline' the same iterative sigma
        trimming around a GCV-penalised spline. Returns (coefficients,
        kept)."""
        if not self._spline_depth(kind):
            return self._robust_polyfit(z, values, order, usable)
        z = np.asarray(z, dtype=float)
        values = np.asarray(values, dtype=float)
        finite = np.isfinite(z) & np.isfinite(values)
        if usable is not None:
            finite &= np.asarray(usable, dtype=bool)
        minPoints = self._spline_minimum_points()
        if finite.sum() < minPoints:
            # the bare curve (no held range): callers add their own
            return np.zeros(self._curve_size(kind, order)), finite
        count = self._curve_size(kind, order)
        penalty = second_difference_penalty(count)
        gamma = float(self.parameters['depth_spline_gcv_gamma'])

        def fit(mask):
            return penalised_fit(self._depth_basis(z[mask]), values[mask],
                                 penalty, gamma=gamma)[0]

        kept = finite.copy()
        for _ in range(self.parameters['robust_trim_iterations']):
            if kept.sum() < minPoints:
                break
            coefficients = fit(kept)
            residuals = np.full(len(z), np.inf)
            residuals[finite] = values[finite] - self._depth_basis(
                z[finite]) @ coefficients
            scale = 1.4826 * np.median(
                np.abs(residuals[kept] - np.median(residuals[kept]))) + 1e-9
            candidate = finite & (np.abs(residuals)
                                  < self.parameters['robust_trim_sigma'] * scale)
            if candidate.sum() < minPoints:
                break
            kept = candidate
        if kept.sum() < minPoints:
            kept = finite
        return fit(kept), kept

    def _refit_curve(self, kind: str, z: np.ndarray, values: np.ndarray,
                     order: int) -> np.ndarray:
        """A curve through a densely given curve (finalize()'s pointwise
        median of donor curves): least squares, no trimming, no penalty."""
        if self._spline_depth(kind):
            coefficients, *_ = np.linalg.lstsq(self._depth_basis(z), values,
                                               rcond=None)
            return coefficients
        return np.polyfit(z, values, order)

    def _curve_columns(self, kind: str, prefix: str, coefficients) -> dict:
        """Coefficient-table columns of one curve: '<prefix>_c<k>' (k = power
        of z) for a polynomial, '<prefix>_s<k>' (k = basis index) for a
        spline."""
        coefficients = np.asarray(coefficients, dtype=float)
        held = {}
        if self._end_held(kind):
            held = {'%s_hold_lo' % prefix: float(coefficients[-2]),
                    '%s_hold_hi' % prefix: float(coefficients[-1])}
            coefficients = coefficients[:-2]
        if self._spline_depth(kind):
            columns = {'%s_s%d' % (prefix, k): float(v)
                       for k, v in enumerate(coefficients)}
        else:
            columns = {'%s_c%d' % (prefix, k): float(v)
                       for k, v in enumerate(coefficients[::-1])}
        columns.update(held)
        return columns

    def _curve_from_row(self, kind: str, row, prefix: str,
                        order: int) -> np.ndarray:
        """The inverse of _curve_columns, from a coefficient-table row."""
        if self._spline_depth(kind):
            curve = np.array([float(row['%s_s%d' % (prefix, k)])
                              for k in range(self._curve_size(kind, order))])
        else:
            curve = np.array([float(row['%s_c%d' % (prefix, k)])
                              for k in range(int(order), -1, -1)
                              if '%s_c%d' % (prefix, k) in row])
        if self._end_held(kind):
            curve = np.r_[curve, float(row['%s_hold_lo' % prefix]),
                          float(row['%s_hold_hi' % prefix])]
        return curve

    # ==================================================================
    # tile displacements: FiducialRoundRotation's angle and
    # affine_correction's linear part
    # ==================================================================

    def _tile_displacements(self, fixedImage: np.ndarray,
                            movingImage: np.ndarray, tiles: int,
                            minSnr: float, weightedPosition: bool = False):
        """The tile measurement shared by FiducialRoundRotation and
        affine_correction.

        Both planes are cut into tiles x tiles tiles, and each tile pair is
        correlated with its peak searched within xy_search_bound px of zero
        (_bounded_correlation_peak). A tile is dropped if either side is
        empty, if its peak lies on the edge of the search window or if its
        snr is below minSnr.

        Returns (vx, vy, dx, dy, weight, measured), one entry per usable tile:
        (vx, vy) its position relative to the frame centre, (dx, dy) its
        displacement (the content at reference position p sits in movingImage
        at p + d, i.e. minus the measured shift), weight its snr; measured is
        the number of tile pairs with both sides non-empty. The position is
        the tile centre, or with weightedPosition the centroid of each pixel's
        contribution to the tile's correlation peak (_correlation_centroid).
        A tile that is only partly covered by beads measures the displacement
        where its beads are, not at its centre; the two differ wherever the
        displacement varies across the frame.
        """
        height, width = fixedImage.shape
        cy, cx = (height - 1) / 2.0, (width - 1) / 2.0
        rows = np.linspace(0, height, tiles + 1).astype(int)
        cols = np.linspace(0, width, tiles + 1).astype(int)
        vx, vy, dx, dy, weight = [], [], [], [], []
        measured = 0
        for i in range(tiles):
            for j in range(tiles):
                f = fixedImage[rows[i]:rows[i + 1], cols[j]:cols[j + 1]]
                m = movingImage[rows[i]:rows[i + 1], cols[j]:cols[j + 1]]
                if not f.any() or not m.any():
                    continue
                measured += 1
                sy, sx, snr, onEdge = self._bounded_correlation_peak(
                    f, m, 0.0, 0.0)
                if onEdge or not np.isfinite(snr) or snr < minSnr:
                    continue
                px = 0.5 * (cols[j] + cols[j + 1] - 1)
                py = 0.5 * (rows[i] + rows[i + 1] - 1)
                if weightedPosition:
                    wx, wy = self._correlation_centroid(f, m)
                    if np.isfinite(wx):
                        px, py = cols[j] + wx, rows[i] + wy
                vx.append(px - cx)
                vy.append(py - cy)
                dx.append(-sx)          # displacement = minus the shift
                dy.append(-sy)
                weight.append(snr)
        return (np.asarray(vx), np.asarray(vy), np.asarray(dx),
                np.asarray(dy), np.asarray(weight), measured)

    @staticmethod
    def _correlation_centroid(fixedImage: np.ndarray,
                              movingImage: np.ndarray):
        """(x, y), in pixels of the image, of the centroid of each pixel's
        contribution to the correlation of two aligned images: their
        product. This is where a correlation measures its shift when the
        shift varies across the image. The product is signed: in bead-free
        pixels the two rounds' noise is independent, so its product averages
        to zero there (clipping it at zero would give those pixels a positive
        weight and pull the centroid towards the image centre). (NaN, NaN)
        if the products do not sum to a positive value; the centroid is
        clipped to the image."""
        product = (np.asarray(fixedImage, dtype=np.float64)
                   * np.asarray(movingImage, dtype=np.float64))
        total = float(product.sum())
        if not total > 0:
            return np.nan, np.nan
        height, width = product.shape
        x = float(product.sum(axis=0) @ np.arange(width)) / total
        y = float(product.sum(axis=1) @ np.arange(height)) / total
        return (float(np.clip(x, 0, width - 1)),
                float(np.clip(y, 0, height - 1)))

    @staticmethod
    def _robust_tile_lstsq(design: np.ndarray, target: np.ndarray,
                           weight: np.ndarray, minTiles: int):
        """Weighted least squares of tile displacements with robust trimming,
        shared by FiducialRoundRotation and affine_correction.

        design has 2k rows, the k tiles' x rows then their y rows; target is
        (dx..., dy...); weight is the tiles' snr. Tiles whose residual (the
        length of the tile's residual vector) is more than 3 robust sd
        (1.4826 x the median residual) are dropped and the fit repeated,
        twice at most, never keeping fewer than minTiles tiles. Returns
        (solution, keep, rms, solve): rms is the snr-weighted rms residual of
        the kept tiles, and solve(matrix, keep) fits another design to the
        same tiles."""
        k = len(weight)
        rootWeight = np.sqrt(np.r_[weight, weight])

        def solve(matrix, keep):
            rowsKept = np.r_[keep, keep]
            solution, *_ = np.linalg.lstsq(
                matrix[rowsKept] * rootWeight[rowsKept, None],
                target[rowsKept] * rootWeight[rowsKept], rcond=None)
            residual = target - matrix @ solution
            return solution, np.hypot(residual[:k], residual[k:])

        keep = np.ones(k, bool)
        for _ in range(2):
            _, tileResidual = solve(design, keep)
            scale = 1.4826 * np.median(tileResidual) + 1e-6
            good = tileResidual < 3.0 * scale
            if good.sum() < minTiles:
                break
            keep = good
        solution, tileResidual = solve(design, keep)
        rms = float(np.sqrt(np.sum(weight[keep] * tileResidual[keep] ** 2)
                            / np.sum(weight[keep])))
        return solution, keep, rms, solve

    # ==================================================================
    # measurement
    # ==================================================================

    def _map_over_planes(self, function, planeIndices):
        """Apply function to each sampled plane, in order, possibly threaded."""
        threads = max(1, int(self.parameters['per_z_slice_num_threads']))
        if threads > 1 and len(planeIndices) > 1:
            with ThreadPoolExecutor(
                    max_workers=min(threads, len(planeIndices))) as pool:
                return list(pool.map(function, planeIndices))
        return [function(p) for p in planeIndices]

    def _rigid_only_channel_set(self):
        """Channels to register with a rigid xy offset and NO drift polynomial.

        A channel acquired in a SEPARATE stack from the bit rounds, such as a
        polyT or DAPI stack in its own file, may have fiducial beads only near
        the coverslip, so its correlation against the bit-round fiducial falls
        away a few microns into the sample. _measure_z_offsets samples planes
        across the whole slab, so the great majority of its samples would be
        beadless noise and the fitted polynomial would be garbage rather than
        merely imprecise.

        The rigid offset and the plane WALK still run, and both are worth
        having: on fovs whose 2D nuclear frame is weak the walk moves
        the answer and raises its confidence substantially.
        Only the depth fit is skipped: the z coefficients are zero and
        the y/x polynomials are the constant rigid offset, so the
        transformation table carries the rigid xy at every plane.

        With rotation_task a rigid-only channel gets its round's angle, and
        its rigid offset is measured on frames turned back by it.

        Accepts channel names or indices. Empty by default.
        """
        requested = self.parameters['rigid_only_channels']
        if not requested:
            return set()
        dataOrganization = self.dataSet.get_data_organization()
        resolved = set()
        for entry in requested:
            if isinstance(entry, str):
                resolved.add(int(
                    dataOrganization.get_data_channel_index(entry)))
            else:
                resolved.add(int(entry))
        return resolved

    def _bspline_channel_set(self):
        """bspline_channels resolved to data channel indices; None = every
        stack."""
        requested = self.parameters.get('bspline_channels')
        if requested is None:
            return None
        dataOrganization = self.dataSet.get_data_organization()
        return {int(dataOrganization.get_data_channel_index(entry))
                if isinstance(entry, str) else int(entry)
                for entry in requested}

    def _measure_rigid_offsets(self, fov: int, dataChannels=None, walk=None):
        """Rigid xy per data channel, from the 2D fiducial frame or, if
        rigid_plane_search is on, from whichever early plane correlates best.

        dataChannels: the channels to measure, in order (default: every data
        channel). A channel with a measurement rotation set (rotation_task)
        is measured on frames turned back by it: its walk planes through
        _fiducial_plane, its 2D frame here.

        walk: False measures the 2D frame only (no walk; the rigid_walk
        record's branch reads 'frame'); None (the default) takes it from
        rigid_source ('frame_and_walk' walks, 'frame' does not).

        The search is BOUNDED at rigid_search_bound about zero. An unbounded
        peak search on a dense self-similar bead field regularly locks onto a
        secondary maximum of the autocorrelation, hundreds of px from the true
        offset. Bounding alone recovers some of these and turns the others
        into an honest zero.

        With rigid_walk_confirm on, a first-plane answer more than
        rigid_walk_bound from the 2D answer must be confirmed by a wide search
        on the next walk plane (see __init__); the branch taken for every
        channel is kept in self._rigidWalkRecords[fov] and written by
        _run_analysis as the rigid_walk table.
        """
        bound = self.parameters['rigid_search_bound']
        if walk is None:
            walk = self.parameters['rigid_source'] == 'frame_and_walk'
        search = int(self.parameters['rigid_plane_search']) if walk else 0
        step = max(1, int(self.parameters['rigid_plane_step']))
        ratio = float(self.parameters['rigid_snr_ratio'])
        walkBound = self.parameters['rigid_walk_bound']
        confirm = bool(self.parameters['rigid_walk_confirm'])
        fixed2D = self._filter(self.dataSet.get_fiducial_image(0, fov))
        offsets = []
        records = []
        if dataChannels is None:
            dataChannels = self.dataSet.get_data_organization()\
                .get_data_channels()
        for dataChannel in dataChannels:
            moving2D = self._filter(
                self.dataSet.get_fiducial_image(dataChannel, fov))
            turn = self._measurementRotation.get((fov, dataChannel), 0.0)
            if turn != 0.0:
                moving2D = self._rotate_about_centre(moving2D, turn)
            dy, dx, snr, _ = self._bounded_correlation_peak(
                fixed2D, moving2D, 0.0, 0.0, bound=bound)
            best = (dy, dx, snr, -1)
            record = {'fov': fov, 'dataChannel': int(dataChannel),
                      'branch': ('2d' if search else 'off') if walk
                      else 'frame',
                      'y_2d': dy, 'x_2d': dx, 'snr_2d': snr,
                      'y_first': np.nan, 'x_first': np.nan,
                      'snr_first': np.nan, 'confirm_plane': -1,
                      'y_confirm': np.nan, 'x_confirm': np.nan,
                      'snr_confirm': np.nan}
            plane = 0
            first = True
            while search and plane < search:
                try:
                    f = self._fiducial_plane(0, fov, plane)
                    m = self._fiducial_plane(dataChannel, fov, plane)
                except Exception:
                    break
                # The FIRST plane searches wide about the ORIGIN, not about the
                # 2D answer, because the whole point is to be able to overrule a
                # bad 2D answer. Every later plane searches TIGHTLY about the
                # running best, because consecutive planes must agree: without
                # that cap each step could move a full `bound` and the walk
                # drifts far enough to wreck the polynomial fit.
                if first:
                    cy, cx, csnr, _ = self._bounded_correlation_peak(
                        f, m, 0.0, 0.0, bound=bound)
                    if confirm:
                        record.update(y_first=cy, x_first=cx, snr_first=csnr)
                        if csnr > ratio * best[2]:
                            if np.hypot(cy - dy, cx - dx) <= walkBound:
                                record['branch'] = 'agree'
                            elif self._confirm_first_walk_plane(
                                    fov, dataChannel, plane + step, cy, cx,
                                    record, (dy, dx, snr)):
                                record['branch'] = 'confirmed'
                            else:
                                # a ghost: keep the 2D answer, stop walking
                                record['branch'] = 'rejected'
                                break
                else:
                    cy, cx, csnr, _ = self._bounded_correlation_peak(
                        f, m, best[0], best[1],
                        bound=self.parameters['rigid_walk_bound'])
                if csnr <= ratio * best[2]:
                    break            # no longer clearly better: stop walking
                best = (cy, cx, csnr, plane)
                first = False
                plane += step
            if best[3] >= 0:
                print('fov %d channel %d: rigid offset taken from plane %d '
                      '(snr %.0f) rather than the 2D frame (snr %.0f)'
                      % (fov, dataChannel, best[3], best[2], snr), flush=True)
            if confirm:
                record.update(plane=best[3], rigid_y=float(best[0]),
                              rigid_x=float(best[1]), snr=best[2])
                if record['branch'] in ('confirmed', 'rejected'):
                    print('fov %d channel %d: rigid walk %s -- first plane '
                          '(%.1f, %.1f) snr %.0f is %.1f px from the 2D answer '
                          '(%.1f, %.1f) snr %.0f; plane %d wide (%.1f, %.1f) '
                          'snr %.0f; rigid offset (%.1f, %.1f) from %s'
                          % (fov, dataChannel, record['branch'].upper(),
                             record['y_first'], record['x_first'],
                             record['snr_first'],
                             np.hypot(record['y_first'] - dy,
                                      record['x_first'] - dx),
                             dy, dx, snr, record['confirm_plane'],
                             record['y_confirm'], record['x_confirm'],
                             record['snr_confirm'], best[0], best[1],
                             'plane %d' % best[3] if best[3] >= 0
                             else 'the 2D frame'), flush=True)
                records.append(record)
            offsets.append((float(best[0]), float(best[1])))
        if confirm:
            self._rigidWalkRecords[fov] = records
        return offsets

    # A peak this close to zero shift, in px, can be the camera's fixed
    # pattern, which two frames from the same camera share (rigid_walk_confirm).
    _ZERO_LOCK_PX = 1.0

    def _confirm_first_walk_plane(self, fov: int, dataChannel: int,
                                  plane: int, y: float, x: float,
                                  record: dict, answer2D) -> bool:
        """rigid_walk_confirm: does a WIDE search (+-rigid_search_bound about
        zero) on fiducial plane `plane` confirm the first walk plane's answer
        (y, x)? answer2D = (dy, dx, snr) of the 2D frame. It confirms only if
        its peak

          - lands within rigid_walk_bound of (y, x),
          - has snr above rigid_snr_ratio x the 2D snr, the test the first
            plane itself had to pass, and
          - is not a zero-shift lock: within _ZERO_LOCK_PX of (0, 0) while
            the 2D answer is more than rigid_walk_bound from zero.

        False without a search when `plane` is outside the walk
        (>= rigid_plane_search) or the stack has no such plane. The
        confirming peak, when searched, is recorded in `record`."""
        if plane >= int(self.parameters['rigid_plane_search']):
            return False
        dataOrganization = self.dataSet.get_data_organization()
        planeCount = min(
            len(dataOrganization.get_fiducial3D_stack_frame_indices(0)),
            len(dataOrganization.get_fiducial3D_stack_frame_indices(
                dataChannel)))
        if plane >= planeCount:
            return False
        try:
            f = self._fiducial_plane(0, fov, plane)
            m = self._fiducial_plane(dataChannel, fov, plane)
        except Exception:
            return False
        py, px, psnr, _ = self._bounded_correlation_peak(
            f, m, 0.0, 0.0, bound=self.parameters['rigid_search_bound'])
        record.update(confirm_plane=int(plane), y_confirm=py, x_confirm=px,
                      snr_confirm=psnr)
        walkBound = self.parameters['rigid_walk_bound']
        dy, dx, snr2D = answer2D
        zeroLock = bool(np.hypot(py, px) <= self._ZERO_LOCK_PX
                        and np.hypot(dy, dx) > walkBound)
        return bool(np.hypot(py - y, px - x) <= walkBound
                    and psnr > float(self.parameters['rigid_snr_ratio'])
                    * snr2D
                    and not zeroLock)

    def _measure_z_offsets(self, fov: int, dataChannel: int,
                           rigidY: float, rigidX: float,
                           shiftCoefficients=None):
        """Per-plane z offset in microns, measured at the rigid xy or, given
        shiftCoefficients (z_xy_refine), with each sample's moving planes
        shifted by the xy fit at that sample's depth."""
        dataOrganization = self.dataSet.get_data_organization()
        zPositions = np.asarray(
            dataOrganization.get_fiducial3D_stack_frame_zPos(dataChannel),
            dtype=float)
        planeCount = len(zPositions)
        planeSpacing = float(np.median(np.diff(zPositions))) if planeCount > 1 \
            else 1.0

        searchRange = self.parameters['z_search_range']
        planeIndices = list(range(searchRange + 1,
                                  planeCount - searchRange - 1,
                                  self.parameters['z_sample_step']))

        def measure_one(planeIndex):
            fixedImage = self._fiducial_plane(0, fov, planeIndex)
            shiftY, shiftX = self._sample_shift(
                rigidY, rigidX, shiftCoefficients, zPositions[planeIndex])
            scores = []
            for delta in range(-searchRange, searchRange + 1):
                movingImage = self._fiducial_plane(
                    dataChannel, fov, planeIndex + delta)
                scores.append(self._zncc(
                    fixedImage,
                    self._shift_image(movingImage, shiftY, shiftX)))
            scores = np.where(np.isfinite(scores), scores, -1.0)

            best = int(np.argmax(scores))
            sub = 0.0
            if 0 < best < len(scores) - 1:
                sub = self._parabolic_vertex(
                    scores[best - 1], scores[best], scores[best + 1])
            return (zPositions[planeIndex],
                    (best - searchRange + sub) * planeSpacing,
                    float(scores[best]))

        results = self._map_over_planes(measure_one, planeIndices)
        measuredZ, measuredOffset, measuredScore = (
            zip(*results) if results else ((), (), ()))
        # The ceiling is returned rather than recomputed by the caller so the
        # gate can never disagree with the search that produced the numbers.
        return (np.array(measuredZ), np.array(measuredOffset),
                np.array(measuredScore), searchRange * planeSpacing)

    def _z_sample_gate(self, offsets: np.ndarray, scores: np.ndarray,
                       ceiling: float) -> np.ndarray:
        """Which z samples may enter the fit. See the class docstring.

        Two independent failure modes, and the score alone does not catch the
        second: a railed argmax is still scored against whatever tissue sits
        at the edge of the search, which can correlate perfectly well.
        """
        good = np.isfinite(offsets) & np.isfinite(scores)
        minScore = float(self.parameters['z_min_score'] or 0.0)
        if minScore > 0:
            good &= scores >= minScore
        if self.parameters['z_reject_at_search_limit'] and ceiling > 0:
            good &= np.abs(offsets) < ceiling - 1e-6
        return good

    def _measure_xy_offsets(self, fov: int, dataChannel: int,
                            rigidY: float, rigidX: float,
                            zCoefficients: np.ndarray):
        """Per-plane xy offset, measured after the z correction is applied.

        Returns (z, dy, dx, snr, onEdge, zeroLock), one entry per sample.
        zeroLock marks the zero-shift locks (xy_reject_zero_lock; all false
        with the option off): see _is_zero_lock."""
        dataOrganization = self.dataSet.get_data_organization()
        zPositions = np.asarray(
            dataOrganization.get_fiducial3D_stack_frame_zPos(dataChannel),
            dtype=float)
        planeCount = len(zPositions)
        planeIndices = list(range(1, planeCount - 1,
                                  self.parameters['xy_sample_step']))
        guard = bool(self.parameters['xy_reject_zero_lock'])

        def measure_one(planeIndex):
            zPosition = zPositions[planeIndex]
            zOffset = float(self._curve_eval('z', zCoefficients, float(zPosition)))
            fixedImage = self._fiducial_plane(0, fov, planeIndex)
            movingImage = self._fiducial_plane_at_z(
                dataChannel, fov, zPosition + zOffset)
            if not guard:
                dy, dx, snr, onEdge = self._bounded_correlation_peak(
                    fixedImage, movingImage, rigidY, rigidX,
                    fixedKey=planeIndex)
                return zPosition, dy, dx, snr, onEdge, False
            dy, dx, snr, onEdge, zero = self._bounded_correlation_peak(
                fixedImage, movingImage, rigidY, rigidX, fixedKey=planeIndex,
                zeroShift=True)
            return (zPosition, dy, dx, snr, onEdge,
                    self._is_zero_lock(zero, rigidY, rigidX))

        results = self._map_over_planes(measure_one, planeIndices)
        (measuredZ, measuredY, measuredX, measuredSnr, measuredEdge,
         measuredLock) = (zip(*results) if results
                          else ((), (), (), (), (), ()))
        measuredZ, measuredY, measuredX = (
            np.array(measuredZ), np.array(measuredY), np.array(measuredX))
        # xy_zero_lock_keep_px: flagged samples on their neighbours' line are
        # measurements, not locks (the last call per stack is the one fitted)
        measuredLock, lockKept = self._keep_near_zero_locks(
            measuredZ, measuredY, measuredX,
            np.array(measuredLock, dtype=bool))
        self._zeroLockKept[(fov, dataChannel)] = lockKept
        return (measuredZ, measuredY, measuredX,
                np.array(measuredSnr), np.array(measuredEdge, dtype=bool),
                measuredLock)

    def _is_zero_lock(self, zero, rigidY: float, rigidX: float) -> bool:
        """xy_reject_zero_lock: is an xy sample the camera's fixed pattern?
        zero = (zeroBest, peakDistance) from _bounded_correlation_peak. True
        when the correlation at zero shift is at least the window's best,
        the window's best pixel is within xy_zero_lock_reach_px of zero
        shift, and the rigid offset (the window's centre) is more than
        xy_zero_lock_min_rigid_px from zero. The same test as
        rigid_walk_confirm's (a peak at zero shift while the answer it is
        checked against is far from zero), with distances suited to the
        +-xy_search_bound window, which can miss zero shift by a pixel or
        two (see __init__)."""
        zeroBest, peakDistance = zero
        return bool(
            zeroBest
            and peakDistance <= float(self.parameters['xy_zero_lock_reach_px'])
            and np.hypot(rigidY, rigidX)
            > float(self.parameters['xy_zero_lock_min_rigid_px']))

    def _fit_xy_samples(self, sampleZ, sampleY, sampleX, zeroLock,
                        rigidY: float, rigidX: float, order: int):
        """The y and x polynomials through the xy samples:
        ((yCoefficients, yKept), (xCoefficients, xKept), rigidFallback).

        Option off (xy_reject_zero_lock false): _robust_polyfit of every
        sample, exactly as before the option. On: the zero-shift locks are
        left out; if fewer than order + 2 samples remain, no polynomial can
        be fitted and the curves are the constant rigid offset (as for a
        rigid_only channel), kept all false and rigidFallback true. rigidY /
        rigidX must be in the frame the samples are in."""
        if not self.parameters['xy_reject_zero_lock']:
            return (self._end_hold_of(sampleZ, self._robust_curvefit(
                        'xy', sampleZ, sampleY, order)),
                    self._end_hold_of(sampleZ, self._robust_curvefit(
                        'xy', sampleZ, sampleX, order)), False)
        usable = (~np.asarray(zeroLock, dtype=bool)
                  & np.isfinite(sampleZ) & np.isfinite(sampleY)
                  & np.isfinite(sampleX))
        minimum = self._spline_minimum_points() if self._spline_depth('xy') \
            else order + 2
        if int(usable.sum()) < minimum:
            nothing = np.zeros(len(sampleZ), bool)
            return ((self._curve_constant('xy', rigidY, order), nothing),
                    (self._curve_constant('xy', rigidX, order), nothing.copy()),
                    True)
        return (self._end_hold_of(sampleZ, self._robust_curvefit(
                    'xy', sampleZ, sampleY, order, usable)),
                self._end_hold_of(sampleZ, self._robust_curvefit(
                    'xy', sampleZ, sampleX, order, usable)), False)

    def _end_hold_of(self, sampleZ, fit):
        """xy_end_hold: (coefficients, kept) -> the coefficients with the
        depth range of the kept samples appended (unbounded if none kept);
        without the option, fit unchanged."""
        if not self._end_held('xy'):
            return fit
        coefficients, kept = fit
        depths = np.asarray(sampleZ, dtype=float)[np.asarray(kept, bool)]
        lo, hi = ((float(depths.min()), float(depths.max())) if len(depths)
                  else (-np.inf, np.inf))
        return np.r_[np.asarray(coefficients, dtype=float), lo, hi], kept

    def _keep_near_zero_locks(self, sampleZ, sampleY, sampleX, zeroLock):
        """xy_zero_lock_keep_px: (locks, kept). kept marks the flagged
        samples that lie within xy_zero_lock_keep_px of the straight line
        between the nearest unflagged finite samples above and below them in
        depth; locks is zeroLock without them. Off (0), or no flagged sample:
        zeroLock unchanged, kept all false."""
        lock = np.asarray(zeroLock, dtype=bool).copy()
        kept = np.zeros(len(lock), bool)
        reach = float(self.parameters['xy_zero_lock_keep_px'])
        if reach <= 0 or not lock.any():
            return lock, kept
        z = np.asarray(sampleZ, dtype=float)
        y = np.asarray(sampleY, dtype=float)
        x = np.asarray(sampleX, dtype=float)
        finite = np.isfinite(z) & np.isfinite(y) & np.isfinite(x)
        anchor = np.flatnonzero(~lock & finite)
        anchor = anchor[np.argsort(z[anchor], kind='stable')]
        za = z[anchor]
        for i in np.flatnonzero(lock & finite):
            below = np.flatnonzero(za < z[i])
            above = np.flatnonzero(za > z[i])
            if not len(below) or not len(above):
                continue
            j, k = anchor[below[-1]], anchor[above[0]]
            t = (z[i] - z[j]) / (z[k] - z[j])
            lineY = y[j] + t * (y[k] - y[j])
            lineX = x[j] + t * (x[k] - x[j])
            if np.hypot(y[i] - lineY, x[i] - lineX) <= reach:
                kept[i] = True
        return lock & ~kept, kept

    @staticmethod
    def _row_transform(row):
        """The output->input map of one transformation-table row.

        input = c + R(theta) (p - c) + t, t = (xshift, yshift); a table
        without rotation columns, or with theta 0, gives exactly the plain
        translation of a table without rotation.

        With affine_correction the row also holds the linear part L
        (affine_xx, affine_xy, affine_yx, affine_yy, acting on (x, y)) and
        its centre, and input = c + R(theta) L (p - c) + t: L is applied in
        the measurement frame (planes turned back by theta), then the round
        angle, as the measurement composed them. A row whose L is exactly
        the identity gives exactly the transform of a row without it.
        """
        theta = float(row['rotation_radians']) \
            if 'rotation_radians' in row else 0.0
        if 'bspline_intervals' in row:
            intervals = int(row['bspline_intervals'])
            count = (intervals + 3) ** 2
            return FieldTransform(
                float(row['xshift']), float(row['yshift']),
                [float(row['bspline_x_%d' % k]) for k in range(count)],
                [float(row['bspline_y_%d' % k]) for k in range(count)],
                intervals, int(row['bspline_width']),
                int(row['bspline_height']))
        if 'affine_xx' in row:
            linear = np.array([
                [float(row['affine_xx']), float(row['affine_xy'])],
                [float(row['affine_yx']), float(row['affine_yy'])]])
            if not np.all(np.isfinite(linear)):
                raise ValueError('transformation row with a non-finite '
                                 'linear part: %s' % linear.tolist())
            if not np.array_equal(linear, np.eye(2)):
                if not np.isfinite(theta):
                    theta = 0.0
                c, s = np.cos(theta), np.sin(theta)
                matrix = np.array([[c, -s], [s, c]]) @ linear
                centre = np.array([float(row['affine_center_x']),
                                   float(row['affine_center_y'])])
                offset = centre - matrix @ centre + np.array(
                    [float(row['xshift']), float(row['yshift'])])
                return transform.AffineTransform(matrix=np.array([
                    [matrix[0, 0], matrix[0, 1], offset[0]],
                    [matrix[1, 0], matrix[1, 1], offset[1]],
                    [0.0, 0.0, 1.0]]))
        if not np.isfinite(theta) or theta == 0.0:
            return transform.SimilarityTransform(
                translation=[row['xshift'], row['yshift']])
        cx = float(row['rotation_center_x'])
        cy = float(row['rotation_center_y'])
        c, s = np.cos(theta), np.sin(theta)
        return transform.AffineTransform(matrix=np.array([
            [c, -s, cx - c * cx + s * cy + float(row['xshift'])],
            [s, c, cy - s * cx - c * cy + float(row['yshift'])],
            [0.0, 0.0, 1.0]]))

    def _rigid_transformations(self, coefficients, dataChannels):
        """One depth-independent transform per channel, for offsets_<fov>.npy
        and the fiducial QC images: the rigid offset, as a
        SimilarityTransform translation (the negated measured shift), and with
        rotation_task also the round angle about the frame centre, through
        the same _row_transform the table uses. With rotation_task the rigid
        offset was measured on frames turned back by the round angle and
        turned into the moving frame, so it is the displacement of the frame
        centre. Channels without an angle (the reference stack, or no
        rotation_task) get the plain translation."""
        rotation = bool(self.parameters['rotation_task'])
        if rotation:
            height, width = self.dataSet.get_image_dimensions()
        transformations = []
        for dataChannel in dataChannels:
            entry = coefficients[dataChannel]
            row = {'xshift': -entry['rigid_x'], 'yshift': -entry['rigid_y']}
            if rotation:
                row.update(rotation_radians=entry.get('theta', 0.0),
                           rotation_center_x=(width - 1) / 2.0,
                           rotation_center_y=(height - 1) / 2.0)
            transformations.append(self._row_transform(row))
        return transformations

    # ==================================================================
    # rotation_task: one angle per round from a FiducialRoundRotation task
    # ==================================================================

    def _round_rotation_inputs(self, fov: int):
        """The rotation task's round angle for every data channel (0 for the
        channels on the reference stack), and its verdict on this fov's own
        first-plane angle per data channel: {channel: (own angle rad or NaN,
        flagged, reason)}. Raises if the task has not been finalized or a
        round has no angle."""
        name = self.parameters['rotation_task']
        rotationTask = self.dataSet.load_analysis_task(name)
        dataOrganization = self.dataSet.get_data_organization()
        referenceStack = dataOrganization.get_fiducial3D_filename(0, fov)
        allAngles = rotationTask.get_round_angles()
        fovVerdicts = rotationTask.get_fov_verdicts(fov)
        angles, verdicts = {}, {}
        for dataChannel in dataOrganization.get_data_channels():
            dataChannel = int(dataChannel)
            if dataOrganization.get_fiducial3D_filename(
                    dataChannel, fov) == referenceStack:
                angles[dataChannel] = 0.0
                continue
            angle = allAngles.get(dataChannel, np.nan)
            if not np.isfinite(angle):
                raise ValueError(
                    '%s: rotation task %s has no round angle for data channel '
                    '%d (no trusted fov in its round; see its round_rotation '
                    'table)' % (self.get_analysis_name(), name, dataChannel))
            angles[dataChannel] = float(angle)
            verdicts[dataChannel] = fovVerdicts.get(
                dataChannel, (np.nan, True,
                              'no first-plane measurement for this fov'))
        return angles, verdicts

    def _round_status_row(self, fov: int, dataChannel: int, angle: float,
                          onReference: bool, verdicts) -> dict:
        """One rotation_status row under rotation_task (see
        get_rotation_status): the round angle, and for a channel off the
        reference stack the rotation task's verdict on this fov's own
        first-plane angle."""
        row = {'fov': fov, 'dataChannel': dataChannel,
               'rotation_radians': angle, 'measured_radians': angle,
               'first_pass_radians': angle, 'spread_radians': np.nan,
               'n_planes': 0, 'n_sampled': 0, 'trusted': True, 'reason': '',
               'source': 'reference'}
        if not onReference:
            own, flagged, reason = verdicts[dataChannel]
            row.update(measured_radians=own, n_planes=int(np.isfinite(own)),
                       n_sampled=1, trusted=not flagged, reason=reason,
                       source='round')
        if self.parameters['z_xy_refine']:
            row.update(unrefined_radians=angle,
                       unrefined_trusted=row['trusted'])
        return row

    def _to_moving_frame(self, shiftY: float, shiftX: float, angle: float):
        """A shift measured on planes turned back by angle, re-expressed in
        the moving frame: s = R(angle) s'. Unchanged when angle is 0."""
        if angle == 0.0:
            return shiftY, shiftX
        x, y = self._rotate_vector((shiftX, shiftY), angle)
        return float(y), float(x)

    # ==================================================================
    # affine_correction: a per-fov linear part that changes with depth
    # ==================================================================

    # A sample counts only if its kept tiles spread over the frame in both
    # directions: the snr-weighted standard deviation of their positions,
    # along the direction where it is smallest, must be at least this many
    # tile sizes. Below it (every tile in one row, say) the linear part is
    # not determined by the tiles.
    _AFFINE_MIN_SPREAD_TILES = 0.5
    # Where a tile's displacement is taken to be: 'weighted', where its beads
    # are (see _tile_displacements), or 'centre', the tile centre.
    # Deliberately not an option; an attribute only so the two can be
    # compared.
    _affineTilePosition = 'weighted'
    # Elements of the linear part, L = [[xx, xy], [yx, yy]], acting on (x, y).
    _AFFINE_ELEMENTS = ('xx', 'xy', 'yx', 'yy')

    @staticmethod
    def _resample_affine(image: np.ndarray, linear: np.ndarray,
                         shiftX: float, shiftY: float) -> np.ndarray:
        """out(q) = image(c + linear (q - c) - s), c the frame centre,
        s = (shiftX, shiftY), zero fill: a moving plane put onto the
        reference by a linear part about the centre and a centre shift (s in
        the sense of _bounded_correlation_peak: the shift applied to the
        moving plane)."""
        height, width = image.shape
        cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
        (a, b), (c, d) = linear
        matrix = np.array([[a, b, cx - a * cx - b * cy - shiftX],
                           [c, d, cy - c * cx - d * cy - shiftY]],
                          dtype=np.float64)
        return cv2.warpAffine(
            np.ascontiguousarray(image, dtype=np.float32), matrix,
            (width, height), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderValue=0)

    def _affine_tile_fit(self, fixedImage: np.ndarray,
                         movingImage: np.ndarray) -> dict:
        """Translation and linear part fitted to the tile displacements of
        movingImage against fixedImage: d(v) = t + D v, v the tile position
        relative to the frame centre, so the content at reference p sits in
        movingImage at c + (I + D)(p - c) + t. Tiles, tile rejection and the
        robust weighted fit are FiducialRoundRotation's (_tile_displacements,
        _robust_tile_lstsq), with this task's affine_tiles,
        affine_tile_min_snr and affine_min_tiles; tile positions follow
        _affineTilePosition.

        Returns a dict: ok, reason, n_measured, n_usable, n_used, spread_px
        (see _AFFINE_MIN_SPREAD_TILES), rms_px (snr-weighted rms tile
        residual), D (2x2, acting on (x, y)) and tx, ty."""
        tiles = int(self.parameters['affine_tiles'])
        minTiles = int(self.parameters['affine_min_tiles'])
        vx, vy, dx, dy, weight, measured = self._tile_displacements(
            fixedImage, movingImage, tiles,
            float(self.parameters['affine_tile_min_snr']),
            weightedPosition=self._affineTilePosition == 'weighted')
        result = {'ok': False, 'reason': '', 'n_measured': measured,
                  'n_usable': len(vx), 'n_used': 0, 'spread_px': np.nan,
                  'rms_px': np.nan, 'D': None, 'tx': np.nan, 'ty': np.nan}
        # six unknowns: fewer tiles than that cannot be fitted at all
        if len(vx) < max(minTiles, 3):
            result['reason'] = ('only %d of %d tiles usable (min %d)'
                                % (len(vx), tiles * tiles, minTiles))
            return result
        k = len(vx)
        # dx = tx + Dxx vx + Dxy vy; dy = ty + Dyx vx + Dyy vy
        design = np.zeros((2 * k, 6))
        design[:k, 0] = 1.0
        design[k:, 1] = 1.0
        design[:k, 2] = vx
        design[:k, 3] = vy
        design[k:, 4] = vx
        design[k:, 5] = vy
        solution, keep, rms, _ = self._robust_tile_lstsq(
            design, np.r_[dx, dy], weight, max(minTiles, 3))
        w = weight[keep] / np.sum(weight[keep])
        px, py = vx[keep], vy[keep]
        px, py = px - np.sum(w * px), py - np.sum(w * py)
        covariance = np.array([[np.sum(w * px * px), np.sum(w * px * py)],
                               [np.sum(w * px * py), np.sum(w * py * py)]])
        spread = float(np.sqrt(max(np.linalg.eigvalsh(covariance)[0], 0.0)))
        height, width = fixedImage.shape
        minSpread = self._AFFINE_MIN_SPREAD_TILES * min(height, width) / tiles
        result.update(n_used=int(keep.sum()), spread_px=spread, rms_px=rms)
        if spread < minSpread:
            result['reason'] = ('kept tiles spread %.0f px, below %.0f px: '
                                'linear part not determined'
                                % (spread, minSpread))
            return result
        result.update(ok=True, tx=float(solution[0]), ty=float(solution[1]),
                      D=np.array([[solution[2], solution[3]],
                                  [solution[4], solution[5]]]))
        return result

    def _measure_affine_samples(self, fov: int, dataChannel: int,
                                zCoefficients, sampleY, sampleX):
        """affine_correction, steps a1-a3 of the class docstring, at every
        depth the xy pass sampled, on the same planes it used: the reference
        plane, and the moving plane at the fitted z (turned back by the round
        angle). sampleY, sampleX are the xy pass's frame shifts in the
        measurement frame, in its order. Returns one dict per sample."""
        zPositions = np.asarray(
            self.dataSet.get_data_organization()
            .get_fiducial3D_stack_frame_zPos(dataChannel), dtype=float)
        planeIndices = list(range(1, len(zPositions) - 1,
                                  self.parameters['xy_sample_step']))
        if len(planeIndices) != len(sampleY):
            raise ValueError('affine_correction: %d xy samples for %d sample '
                             'planes' % (len(sampleY), len(planeIndices)))
        frameShift = dict(zip(planeIndices, zip(sampleY, sampleX)))
        passes = int(self.parameters['affine_refine_passes'])

        def measure_one(planeIndex):
            frameY, frameX = (float(v) for v in frameShift[planeIndex])
            zPosition = float(zPositions[planeIndex])
            fixedImage = self._fiducial_plane(0, fov, planeIndex)
            movingImage = self._fiducial_plane_at_z(
                dataChannel, fov,
                zPosition + float(self._curve_eval('z', zCoefficients, zPosition)))
            # a1: the moving plane shifted by the xy pass's own frame shift
            shifted = self._shift_image(movingImage, frameY, frameX)
            record = dict(zPos=zPosition, plane_index=int(planeIndex),
                          ok=False, reason='', frame_shift_y=frameY,
                          frame_shift_x=frameX)
            # where the frame's correlation peak is measured: the centroid of
            # each pixel's contribution to it
            record['centroid_x'], record['centroid_y'] = \
                self._correlation_centroid(fixedImage, shifted)
            # a2: tile fit on the shifted plane
            fit = self._affine_tile_fit(fixedImage, shifted)
            prefix = 'first pass: '
            first = fit
            if fit['ok']:
                # content at reference p sits in the moving plane at
                # c + (I + D)(p - c) + t - s_w: centre shift s = s_w - t
                linear = np.eye(2) + fit['D']
                shift = np.array([frameX - fit['tx'], frameY - fit['ty']])
                # a3: residual passes on the plane resampled by the fit so
                # far; the residual (D_r, t_r) composes as
                # L <- L (I + D_r), s <- s - L t_r
                for _ in range(passes):
                    prefix = 'residual pass: '
                    residual = self._affine_tile_fit(
                        fixedImage, self._resample_affine(
                            movingImage, linear, shift[0], shift[1]))
                    fit = residual
                    if not residual['ok']:
                        break
                    shift = shift - linear @ np.array(
                        [residual['tx'], residual['ty']])
                    linear = linear @ (np.eye(2) + residual['D'])
            record.update(n_measured=fit['n_measured'],
                          n_usable=fit['n_usable'], n_used=fit['n_used'],
                          spread_px=fit['spread_px'], rms_px=fit['rms_px'])
            for name in self._AFFINE_ELEMENTS:
                record['d' + name] = np.nan
                record['first_d' + name] = np.nan
            record.update(tile_shift_y=np.nan, tile_shift_x=np.nan)
            if first['ok']:
                for (i, j), name in zip(((0, 0), (0, 1), (1, 0), (1, 1)),
                                        self._AFFINE_ELEMENTS):
                    record['first_d' + name] = float(first['D'][i, j])
            if not fit['ok']:
                record['reason'] = prefix + fit['reason']
                return record
            deformation = linear - np.eye(2)
            for (i, j), name in zip(((0, 0), (0, 1), (1, 0), (1, 1)),
                                    self._AFFINE_ELEMENTS):
                record['d' + name] = float(deformation[i, j])
            record.update(ok=True, tile_shift_x=float(shift[0]),
                          tile_shift_y=float(shift[1]))
            return record

        return self._map_over_planes(measure_one, planeIndices)

    def _affine_matrices(self, coefficients, zPositions) -> np.ndarray:
        """D(z) = L(z) - I at each depth, from the per-element polynomials:
        an array (n, 2, 2) acting on (x, y)."""
        zPositions = np.asarray(zPositions, dtype=float)
        matrices = np.zeros((len(zPositions), 2, 2))
        for (i, j), name in zip(((0, 0), (0, 1), (1, 0), (1, 1)),
                                self._AFFINE_ELEMENTS):
            matrices[:, i, j] = self._curve_eval('affine', coefficients[name],
                                                 zPositions)
        return matrices

    def _solve_affine(self, fov: int, dataChannel: int, onReference: bool,
                      zCoefficients, sampleZ, sampleY, sampleX,
                      zUnfitted: str = None) -> dict:
        """affine_correction for one stack: measure (a1-a3), fit in depth
        (a4) and re-reference the xy samples to the frame centre (a5); see
        the class docstring. sampleZ/Y/X are the xy pass's samples in the
        measurement frame. zUnfitted: None if the stack's z was fitted, else
        why not; such a stack is not measured.

        Returns a dict: source ('fit', 'identity', or 'reference' for the
        reference stack, which is not measured), fitted, n_samples, n_good,
        reason, coefficients ({element: polynomial of D's element in z}),
        samples (the per-sample records, with the fit and the kept flags)
        and, if fitted, centre_y / centre_x (the re-referenced xy samples)."""
        order = int(self.parameters['affine_polynomial_order'])
        zeros = {name: self._curve_zero('affine', order)
                 for name in self._AFFINE_ELEMENTS}
        info = {'source': 'reference', 'fitted': False,
                'n_samples': 0, 'n_good': 0, 'reason': '',
                'coefficients': zeros, 'samples': []}
        if onReference:
            return info
        if zUnfitted is not None:
            # its planes would be compared at the zero z curve, not at the
            # depth finalize() may substitute: the identity, not measured
            info.update(source='identity',
                        reason='z unfitted (%s), not measured' % zUnfitted)
            return info
        samples = self._measure_affine_samples(
            fov, dataChannel, zCoefficients, sampleY, sampleX)
        z = np.array([s['zPos'] for s in samples], dtype=float)
        good = np.array([bool(s['ok']) for s in samples], dtype=bool)
        nGood = int(good.sum())
        # the robust fit needs order + 2 points to trim anything
        minSamples = max(int(self.parameters['affine_min_samples']),
                         self._spline_minimum_points() if self._spline_depth('affine')
                         else order + 2)
        fitted = nGood >= minSamples
        info.update(source='fit' if fitted else 'identity', fitted=fitted,
                    n_samples=len(samples), n_good=nGood, samples=samples)
        if not fitted:
            info['reason'] = ('only %d of %d samples usable (min %d)'
                              % (nGood, len(samples), minSamples))
        coefficients = {}
        for name in self._AFFINE_ELEMENTS:
            values = np.array([s['d' + name] for s in samples], dtype=float)
            kept = np.zeros(len(samples), bool)
            if fitted:
                coefficients[name], goodKept = self._robust_curvefit('affine', 
                    z[good], values[good], order)
                kept[np.flatnonzero(good)] = goodKept
            else:
                coefficients[name] = self._curve_zero('affine', order)
            fitValues = self._curve_eval('affine', coefficients[name], z)
            for record, value, isKept in zip(samples, fitValues, kept):
                record['fit_d' + name] = float(value) if fitted else np.nan
                record['kept_d' + name] = bool(isKept)
        info['coefficients'] = coefficients
        if fitted:
            # a5: the frame shift is the displacement where the frame's beads
            # are (their centroid b); at the frame centre it is
            # s_w + D(z) (b - c)
            height, width = self.dataSet.get_image_dimensions()
            centre = np.array([(width - 1) / 2.0, (height - 1) / 2.0])
            matrices = self._affine_matrices(coefficients, z)
            centreY, centreX = [], []
            for record, matrix in zip(samples, matrices):
                b = np.array([record['centroid_x'], record['centroid_y']])
                correction = matrix @ (b - centre) if np.all(np.isfinite(b)) \
                    else np.zeros(2)
                record['centre_shift_x'] = record['frame_shift_x'] \
                    + float(correction[0])
                record['centre_shift_y'] = record['frame_shift_y'] \
                    + float(correction[1])
                centreX.append(record['centre_shift_x'])
                centreY.append(record['centre_shift_y'])
            info['centre_y'] = np.array(centreY)
            info['centre_x'] = np.array(centreX)
        else:
            for record in samples:
                record['centre_shift_x'] = record['frame_shift_x']
                record['centre_shift_y'] = record['frame_shift_y']
        return info

    def _affine_status_row(self, fov: int, dataChannel: int, info: dict,
                           zPositions) -> dict:
        """One affine_fit_status row (see get_affine_fit_status)."""
        row = {'fov': fov, 'dataChannel': dataChannel,
               'n_samples': info['n_samples'], 'n_good': info['n_good'],
               'fitted': bool(info['fitted']), 'source': info['source'],
               'reason': info['reason'],
               'order': int(self.parameters['affine_polynomial_order']),
               'z_min_good_um': np.nan, 'z_max_good_um': np.nan,
               'kept_fraction': np.nan, 'residual_ppm': np.nan,
               'max_corner_px': 0.0}
        samples = info['samples']
        good = [s for s in samples if s['ok']]
        if good:
            row.update(z_min_good_um=min(s['zPos'] for s in good),
                       z_max_good_um=max(s['zPos'] for s in good))
        if info['fitted']:
            keptFraction, residual = [], []
            for name in self._AFFINE_ELEMENTS:
                kept = [s for s in good if s['kept_d' + name]]
                keptFraction.append(len(kept) / float(len(good)))
                residual.append(np.median(np.abs(
                    [s['d' + name] - s['fit_d' + name] for s in kept])))
            height, width = self.dataSet.get_image_dimensions()
            corners = np.array([[0.0, 0.0], [width - 1.0, 0.0],
                                [0.0, height - 1.0],
                                [width - 1.0, height - 1.0]]) \
                - np.array([(width - 1) / 2.0, (height - 1) / 2.0])
            matrices = self._affine_matrices(info['coefficients'], zPositions)
            row.update(kept_fraction=float(min(keptFraction)),
                       residual_ppm=float(1e6 * max(residual)),
                       max_corner_px=float(np.max(np.hypot(
                           *np.einsum('nij,kj->ink', matrices, corners)))))
        return row

    # ==================================================================
    # bspline_correction: a per-fov smooth field across the frame that
    # changes with depth (b1-b5 of the class docstring)
    # ==================================================================

    def _bspline_count(self) -> int:
        """Coefficients per component of the frame field."""
        return (int(self.parameters['bspline_intervals']) + 3) ** 2

    def _frame_design(self, x, y) -> np.ndarray:
        """(n, count) tensor B-spline design matrix of the frame field at
        points (x, y), coefficient k = (iy, ix) as in FieldTransform."""
        height, width = self.dataSet.get_image_dimensions()
        intervals = int(self.parameters['bspline_intervals'])
        bx = bspline_basis(x, 0.0, width - 1.0, intervals)
        by = bspline_basis(y, 0.0, height - 1.0, intervals)
        return (by[:, :, None] * bx[:, None, :]).reshape(len(bx), -1)

    def _frame_penalty(self) -> np.ndarray:
        """Second differences along x and along y of the coefficient grid;
        zero on span{1, x, y, xy}, so a heavily penalised field is bilinear
        (which holds every linear map)."""
        count = int(self.parameters['bspline_intervals']) + 3
        dd = second_difference_penalty(count)
        identity = np.eye(count)
        return np.kron(dd, identity) + np.kron(identity, dd)

    def _frame_field(self, coefficientsX, coefficientsY, x, y):
        design = self._frame_design(x, y)
        return design @ coefficientsX, design @ coefficientsY

    def _resample_field(self, image: np.ndarray, coefficientsX,
                        coefficientsY, shiftX: float,
                        shiftY: float) -> np.ndarray:
        """out(q) = image(q + F(q) - s), zero fill: a moving plane put onto the
        reference by a frame field F and the shift s it is measured about
        (the frame shift, in the sense of _bounded_correlation_peak)."""
        height, width = image.shape
        transform_ = FieldTransform(-shiftX, -shiftY, coefficientsX,
                                    coefficientsY,
                                    int(self.parameters['bspline_intervals']),
                                    width, height)
        rows, cols = transform_.coordinate_map(image.shape)
        return cv2.remap(np.ascontiguousarray(image, dtype=np.float32),
                         cols.astype(np.float32), rows.astype(np.float32),
                         interpolation=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    def _bspline_tile_fit(self, fixedImage: np.ndarray,
                          movingImage: np.ndarray) -> dict:
        """The frame field fitted to the tile displacements of movingImage
        against fixedImage: the content at reference p sits in movingImage at
        p + F(p), F a tensor B-spline (bspline_intervals), each component
        fitted by penalised least squares weighted by tile snr, its penalty
        weight picked by GCV (bspline_gcv_gamma). Tiles and their rejection
        are _tile_displacements' with bspline_tiles and
        bspline_tile_min_snr; tiles whose residual is more than 3 robust sd
        are dropped and the fit repeated, twice at most, never keeping fewer
        than bspline_min_tiles. The kept tiles must spread over the frame as
        affine_correction's must (_AFFINE_MIN_SPREAD_TILES).

        Returns a dict: ok, reason, n_measured, n_usable, n_used, spread_px,
        rms_px (snr-weighted rms tile residual), cx / cy (the coefficients of
        F's components) and edf (the x and y fits' effective number of
        parameters, summed)."""
        tiles = int(self.parameters['bspline_tiles'])
        minTiles = max(int(self.parameters['bspline_min_tiles']), 4)
        vx, vy, dx, dy, weight, measured = self._tile_displacements(
            fixedImage, movingImage, tiles,
            float(self.parameters['bspline_tile_min_snr']),
            weightedPosition=self._affineTilePosition == 'weighted')
        result = {'ok': False, 'reason': '', 'n_measured': measured,
                  'n_usable': len(vx), 'n_used': 0, 'spread_px': np.nan,
                  'rms_px': np.nan, 'cx': None, 'cy': None, 'edf': np.nan}
        if len(vx) < minTiles:
            result['reason'] = ('only %d of %d tiles usable (min %d)'
                                % (len(vx), tiles * tiles, minTiles))
            return result
        height, width = fixedImage.shape
        x = vx + (width - 1) / 2.0
        y = vy + (height - 1) / 2.0
        design = self._frame_design(x, y)
        penalty = self._frame_penalty()
        gamma = float(self.parameters['bspline_gcv_gamma'])

        def fit(keep):
            cx, _, edfX = penalised_fit(design[keep], dx[keep], penalty,
                                        weight[keep], gamma)
            cy, _, edfY = penalised_fit(design[keep], dy[keep], penalty,
                                        weight[keep], gamma)
            residual = np.hypot(dx - design @ cx, dy - design @ cy)
            return cx, cy, edfX + edfY, residual

        keep = np.ones(len(vx), bool)
        for _ in range(2):
            _, _, _, residual = fit(keep)
            scale = 1.4826 * np.median(residual[keep]) + 1e-6
            good = residual < 3.0 * scale
            if good.sum() < minTiles:
                break
            keep = good
        cx, cy, edf, residual = fit(keep)
        rms = float(np.sqrt(np.sum(weight[keep] * residual[keep] ** 2)
                            / np.sum(weight[keep])))
        w = weight[keep] / np.sum(weight[keep])
        px, py = vx[keep], vy[keep]
        px, py = px - np.sum(w * px), py - np.sum(w * py)
        covariance = np.array([[np.sum(w * px * px), np.sum(w * px * py)],
                               [np.sum(w * px * py), np.sum(w * py * py)]])
        spread = float(np.sqrt(max(np.linalg.eigvalsh(covariance)[0], 0.0)))
        minSpread = self._AFFINE_MIN_SPREAD_TILES * min(height, width) / tiles
        result.update(n_used=int(keep.sum()), spread_px=spread, rms_px=rms,
                      edf=edf)
        if spread < minSpread:
            result['reason'] = ('kept tiles spread %.0f px, below %.0f px: '
                                'field not determined' % (spread, minSpread))
            return result
        result.update(ok=True, cx=cx, cy=cy)
        return result

    def _measure_bspline_samples(self, fov: int, dataChannel: int,
                                 zCoefficients, sampleY, sampleX):
        """bspline_correction, steps b1-b3 of the class docstring, at every
        depth the xy pass sampled, on the planes it used. sampleY, sampleX
        are the xy pass's frame shifts, in its order. Returns one dict per
        sample; an ok sample holds gx_k / gy_k, the coefficients of the field
        relative to the frame centre, g = F - F(c)."""
        zPositions = np.asarray(
            self.dataSet.get_data_organization()
            .get_fiducial3D_stack_frame_zPos(dataChannel), dtype=float)
        planeIndices = list(range(1, len(zPositions) - 1,
                                  self.parameters['xy_sample_step']))
        if len(planeIndices) != len(sampleY):
            raise ValueError('bspline_correction: %d xy samples for %d sample '
                             'planes' % (len(sampleY), len(planeIndices)))
        frameShift = dict(zip(planeIndices, zip(sampleY, sampleX)))
        passes = int(self.parameters['bspline_refine_passes'])
        count = self._bspline_count()
        height, width = self.dataSet.get_image_dimensions()
        centreX, centreY = (width - 1) / 2.0, (height - 1) / 2.0

        def measure_one(planeIndex):
            frameY, frameX = (float(v) for v in frameShift[planeIndex])
            zPosition = float(zPositions[planeIndex])
            fixedImage = self._fiducial_plane(0, fov, planeIndex)
            movingImage = self._fiducial_plane_at_z(
                dataChannel, fov,
                zPosition + float(self._curve_eval('z', zCoefficients, zPosition)))
            # b1: the moving plane shifted by the xy pass's own frame shift
            shifted = self._shift_image(movingImage, frameY, frameX)
            record = dict(zPos=zPosition, plane_index=int(planeIndex),
                          ok=False, reason='', frame_shift_y=frameY,
                          frame_shift_x=frameX, edf=np.nan)
            record['centroid_x'], record['centroid_y'] = \
                self._correlation_centroid(fixedImage, shifted)
            # where the frame correlation measures: the mean of each basis
            # function over the frame, weighted by each pixel's contribution
            # to the correlation (b5)
            record['_basis_mean'] = self._correlation_basis_mean(
                fixedImage, shifted)
            # b2: field fit on the shifted plane: the content at reference p
            # sits in the moving plane at p + F(p) - s_w
            fit = self._bspline_tile_fit(fixedImage, shifted)
            prefix = 'first pass: '
            if fit['ok']:
                cx, cy = fit['cx'].copy(), fit['cy'].copy()
                # b3: residual passes on the plane resampled by the field so
                # far; a residual field R composes, to first order in its
                # size, as F <- F + R
                for _ in range(passes):
                    prefix = 'residual pass: '
                    residual = self._bspline_tile_fit(
                        fixedImage, self._resample_field(
                            movingImage, cx, cy, frameX, frameY))
                    fit = residual
                    if not residual['ok']:
                        break
                    cx, cy = cx + residual['cx'], cy + residual['cy']
            record.update(n_measured=fit['n_measured'],
                          n_usable=fit['n_usable'], n_used=fit['n_used'],
                          spread_px=fit['spread_px'], rms_px=fit['rms_px'],
                          edf=fit['edf'])
            for axis in ('x', 'y'):
                for k in range(count):
                    record['g%s_%d' % (axis, k)] = np.nan
            record.update(tile_shift_y=np.nan, tile_shift_x=np.nan)
            if not fit['ok']:
                record['reason'] = prefix + fit['reason']
                return record
            # g = F - F(c): the basis sums to 1, so subtracting a constant
            # from every coefficient subtracts it from the field
            fx, fy = self._frame_field(cx, cy, [centreX], [centreY])
            for k in range(count):
                record['gx_%d' % k] = float(cx[k] - fx[0])
                record['gy_%d' % k] = float(cy[k] - fy[0])
            record.update(ok=True, tile_shift_x=frameX - float(fx[0]),
                          tile_shift_y=frameY - float(fy[0]))
            return record

        return self._map_over_planes(measure_one, planeIndices)

    def _correlation_basis_mean(self, fixedImage: np.ndarray,
                                movingImage: np.ndarray):
        """The mean of each frame basis function over the image, weighted by
        the product of the two aligned planes (_correlation_centroid's
        weights): <g> = this . (g's coefficients). None if the products do
        not sum to a positive value."""
        product = (np.asarray(fixedImage, dtype=np.float64)
                   * np.asarray(movingImage, dtype=np.float64))
        total = float(product.sum())
        if not total > 0:
            return None
        height, width = product.shape
        intervals = int(self.parameters['bspline_intervals'])
        bx = bspline_basis(np.arange(width), 0.0, width - 1.0, intervals)
        by = bspline_basis(np.arange(height), 0.0, height - 1.0, intervals)
        return (by.T @ product @ bx).ravel() / total

    def _bspline_curves_at(self, curves, zPositions) -> np.ndarray:
        """(n, count) coefficients of one component of the field at each
        depth, from its per-coefficient curves."""
        zPositions = np.asarray(zPositions, dtype=float)
        return np.column_stack([self._curve_eval('bspline', curve, zPositions)
                                for curve in curves]) \
            if len(curves) else np.zeros((len(zPositions), 0))

    def _solve_bspline(self, fov: int, dataChannel: int, onReference: bool,
                       zCoefficients, sampleZ, sampleY, sampleX,
                       zUnfitted: str = None, listed: bool = True) -> dict:
        """bspline_correction for one stack: measure (b1-b3), fit each
        coefficient in depth (b4) and re-reference the xy samples (b5); see
        the class docstring. Arguments and result as _solve_affine's, with
        coefficients = {'x': [curve per coefficient], 'y': [...]}. listed
        false (bspline_channels names none of the stack's channels): not
        measured, field zero, source 'not_listed'."""
        order = int(self.parameters['bspline_polynomial_order'])
        count = self._bspline_count()
        zeros = {axis: [self._curve_zero('bspline', order) for _ in range(count)]
                 for axis in ('x', 'y')}
        info = {'source': 'reference', 'fitted': False,
                'n_samples': 0, 'n_good': 0, 'reason': '',
                'coefficients': zeros, 'samples': []}
        if onReference:
            return info
        if not listed:
            info.update(source='not_listed',
                        reason='not in bspline_channels, not measured')
            return info
        if zUnfitted is not None:
            info.update(source='identity',
                        reason='z unfitted (%s), not measured' % zUnfitted)
            return info
        samples = self._measure_bspline_samples(
            fov, dataChannel, zCoefficients, sampleY, sampleX)
        z = np.array([s['zPos'] for s in samples], dtype=float)
        good = np.array([bool(s['ok']) for s in samples], dtype=bool)
        nGood = int(good.sum())
        minSamples = max(int(self.parameters['bspline_min_samples']),
                         self._spline_minimum_points() if self._spline_depth('bspline')
                         else order + 2)
        fitted = nGood >= minSamples
        info.update(source='fit' if fitted else 'identity', fitted=fitted,
                    n_samples=len(samples), n_good=nGood, samples=samples)
        if not fitted:
            info['reason'] = ('only %d of %d samples usable (min %d)'
                              % (nGood, len(samples), minSamples))
            return info
        coefficients = {'x': [], 'y': []}
        keptCount = np.zeros(len(samples))
        residuals = []
        # bspline_end_hold: every coefficient of the stack is held beyond the
        # same depths, those of its good samples
        held = ((float(z[good].min()), float(z[good].max()))
                if self._end_held('bspline') else None)
        for axis in ('x', 'y'):
            for k in range(count):
                values = np.array([s['g%s_%d' % (axis, k)] for s in samples],
                                  dtype=float)
                curve, goodKept = self._robust_curvefit('bspline', z[good], values[good],
                                                        order)
                if held is not None:
                    curve = np.r_[np.asarray(curve, dtype=float), held]
                coefficients[axis].append(curve)
                kept = np.zeros(len(samples), bool)
                kept[np.flatnonzero(good)] = goodKept
                keptCount += kept
                fitValues = self._curve_eval('bspline', curve, z)
                residuals.append(np.median(np.abs(values[kept]
                                                  - fitValues[kept])))
        for record, n in zip(samples, keptCount):
            record['kept_fraction'] = float(n) / (2 * count)
        info['coefficients'] = coefficients
        info['residual_px'] = float(max(residuals)) if residuals else np.nan
        # b5: the frame shift is the displacement the frame correlation
        # averages, weighted by each pixel's contribution to it; the
        # translation of the model p + g(p) - s is s = s_w + <g_z>, g_z the
        # depth-fitted field (for a linear field <g> is g at the beads'
        # centroid, affine_correction's a5)
        fieldX = self._bspline_curves_at(coefficients['x'], z)
        fieldY = self._bspline_curves_at(coefficients['y'], z)
        centreY, centreX = [], []
        for i, record in enumerate(samples):
            mean = record.get('_basis_mean')
            if mean is not None:
                gx, gy = float(mean @ fieldX[i]), float(mean @ fieldY[i])
            else:
                gx, gy = 0.0, 0.0
            record['centre_shift_x'] = record['frame_shift_x'] + gx
            record['centre_shift_y'] = record['frame_shift_y'] + gy
            centreX.append(record['centre_shift_x'])
            centreY.append(record['centre_shift_y'])
        info['centre_y'] = np.array(centreY)
        info['centre_x'] = np.array(centreX)
        return info

    def _bspline_status_row(self, fov: int, dataChannel: int, info: dict,
                            zPositions) -> dict:
        """One bspline_fit_status row (see get_bspline_fit_status)."""
        row = {'fov': fov, 'dataChannel': dataChannel,
               'n_samples': info['n_samples'], 'n_good': info['n_good'],
               'fitted': bool(info['fitted']), 'source': info['source'],
               'reason': info['reason'],
               'depth_fit': self._depth_fit_of('bspline'),
               'z_min_good_um': np.nan, 'z_max_good_um': np.nan,
               'kept_fraction': np.nan, 'residual_px': np.nan,
               'max_border_px': 0.0}
        good = [s for s in info['samples'] if s['ok']]
        if good:
            row.update(z_min_good_um=min(s['zPos'] for s in good),
                       z_max_good_um=max(s['zPos'] for s in good))
        if info['fitted']:
            height, width = self.dataSet.get_image_dimensions()
            intervals = int(self.parameters['bspline_intervals'])
            fieldX = self._bspline_curves_at(info['coefficients']['x'],
                                             zPositions)
            fieldY = self._bspline_curves_at(info['coefficients']['y'],
                                             zPositions)
            border = 0.0
            for cx, cy in zip(fieldX, fieldY):
                gx, gy = FieldTransform(0.0, 0.0, cx, cy, intervals, width,
                                        height).border_displacement(32)
                border = max(border, float(np.max(np.hypot(gx, gy))))
            row.update(kept_fraction=float(np.median(
                [s['kept_fraction'] for s in good])),
                residual_px=info['residual_px'], max_border_px=border)
        return row

    def get_crop_transformations(self, fov: int, dataChannels=None):
        """For Decode's adaptive crop (decode.warp_transformations): None,
        meaning 'use get_transformation()', unless bspline_correction is on.
        Then two translations per table row (of dataChannels, or all), the
        smallest and the largest displacement along the frame border: the
        crop's corner rule cannot see a field that bends between corners."""
        # getattr: stand-ins built without __init__ have no parameters
        if not getattr(self, 'parameters', {}).get('bspline_correction'):
            return None
        table = self.get_transformation_table(fov)
        if dataChannels is not None:
            wanted = sorted({int(c) for c in dataChannels})
            missing = sorted(set(wanted)
                             - set(table['dataChannel'].astype(int)))
            if missing:
                raise ValueError('fov %d: the warp task has no transformation '
                                 'for data channels %s' % (fov, missing))
            table = table[table['dataChannel'].isin(wanted)]
        out = []
        for _, row in table.iterrows():
            t = self._row_transform(row)
            if isinstance(t, FieldTransform):
                dx, dy = t.border_displacement()
                out.append(transform.AffineTransform(
                    translation=(float(dx.min()), float(dy.min()))))
                out.append(transform.AffineTransform(
                    translation=(float(dx.max()), float(dy.max()))))
            else:
                out.append(t)
        return out

    # ==================================================================
    # storage
    # ==================================================================

    def _save_results(self, fov: int, coefficients, measurements) -> None:
        dataOrganization = self.dataSet.get_data_organization()
        dataChannels = list(dataOrganization.get_data_channels())
        zPositions = np.asarray(self.dataSet.get_z_positions(), dtype=float)

        # Rigid transforms, in the same format the other warp tasks use, so
        # anything that only wants a per-channel offset still works.
        self._save_transformations(
            self._rigid_transformations(coefficients, dataChannels), fov)

        coefficientRows = []
        for dataChannel in dataChannels:
            entry = coefficients[dataChannel]
            row = {'dataChannel': dataChannel,
                   'rigid_y': entry['rigid_y'],
                   'rigid_x': entry['rigid_x']}
            if self.parameters['rotation_task']:
                row['rotation_radians'] = entry.get('theta', 0.0)
            for name in ('z', 'y', 'x'):
                row.update(self._curve_columns(
                    'z' if name == 'z' else 'xy', name, entry[name]))
            if self.parameters['affine_correction']:
                # curves in z of the elements of D = L - I
                for name in self._AFFINE_ELEMENTS:
                    row.update(self._curve_columns('affine', 'affine_d' + name,
                                                   entry['affine'][name]))
            if self.parameters['bspline_correction']:
                # curves in z of the frame B-spline's coefficients
                for axis in ('x', 'y'):
                    for k, curve in enumerate(entry['bspline'][axis]):
                        row.update(self._curve_columns('bspline', 
                            'bspline_%s%d' % (axis, k), curve))
            coefficientRows.append(row)
        self.dataSet.save_dataframe_to_csv(
            pd.DataFrame(coefficientRows), 'polynomial_coefficients',
            self.get_analysis_name(), resultIndex=fov,
            subdirectory='transformations', index=False)

        tableRows = []
        if self.parameters['rotation_task']:
            height, width = self.dataSet.get_image_dimensions()
        if self.parameters['affine_correction']:
            affineHeight, affineWidth = self.dataSet.get_image_dimensions()
        for dataChannel in dataChannels:
            entry = coefficients[dataChannel]
            zOffset = self._curve_eval('z', entry['z'], zPositions)
            shiftY = self._curve_eval('xy', entry['y'], zPositions)
            shiftX = self._curve_eval('xy', entry['x'], zPositions)
            planeTable = pd.DataFrame({
                'dataChannel': dataChannel,
                'zIndex': np.arange(len(zPositions)),
                'zPos': zPositions,
                'zPos_new': zPositions + zOffset,
                'z_offset': zOffset,
                # stored as transform.SimilarityTransform translation
                # parameters, i.e. the negated measured shift; with
                # rotation_task, the displacement of the frame centre
                'xshift': -shiftX,
                'yshift': -shiftY})
            if self.parameters['rotation_task']:
                planeTable['rotation_radians'] = entry.get('theta', 0.0)
                planeTable['rotation_center_x'] = (width - 1) / 2.0
                planeTable['rotation_center_y'] = (height - 1) / 2.0
            if self.parameters['affine_correction']:
                # L(z) = I + D(z), in the measurement frame (see
                # _row_transform); exactly the identity where nothing was
                # fitted
                matrices = self._affine_matrices(entry['affine'], zPositions)
                planeTable['affine_xx'] = 1.0 + matrices[:, 0, 0]
                planeTable['affine_xy'] = matrices[:, 0, 1]
                planeTable['affine_yx'] = matrices[:, 1, 0]
                planeTable['affine_yy'] = 1.0 + matrices[:, 1, 1]
                planeTable['affine_center_x'] = (affineWidth - 1) / 2.0
                planeTable['affine_center_y'] = (affineHeight - 1) / 2.0
            if self.parameters['bspline_correction']:
                # the frame field g at each plane (FieldTransform): its
                # coefficients, and the basis it is on
                height, width = self.dataSet.get_image_dimensions()
                planeTable['bspline_intervals'] = int(
                    self.parameters['bspline_intervals'])
                planeTable['bspline_width'] = int(width)
                planeTable['bspline_height'] = int(height)
                columns = {}
                for axis in ('x', 'y'):
                    for k, curve in enumerate(entry['bspline'][axis]):
                        columns['bspline_%s_%d' % (axis, k)] = \
                            self._curve_eval('bspline', curve, zPositions)
                planeTable = pd.concat(
                    [planeTable, pd.DataFrame(columns)], axis=1)
            tableRows.append(planeTable)
        self.dataSet.save_dataframe_to_csv(
            pd.concat(tableRows, ignore_index=True), 'transformation_table',
            self.get_analysis_name(), resultIndex=fov,
            subdirectory='transformations', index=False)

        if self.parameters['write_qc_table'] and len(measurements):
            self.dataSet.save_dataframe_to_csv(
                pd.concat(measurements, ignore_index=True), 'measurements',
                self.get_analysis_name(), resultIndex=fov,
                subdirectory='transformations', index=False)

    def get_transformation_table(self, fov: int) -> pd.DataFrame:
        return self.dataSet.load_dataframe_from_csv(
            'transformation_table', self, resultIndex=fov,
            subdirectory='transformations')

    def get_bspline_fit_status(self, fov: int) -> pd.DataFrame:
        """bspline_correction: one row per data channel -- n_samples /
        n_good (sample depths measured / with a usable field fit), fitted,
        source ('fit', 'identity' = not fitted, field zero, 'reference',
        'rigid_only', 'not_listed' = left out by bspline_channels, field
        zero), reason, depth_fit, the depth range of the good
        samples, kept_fraction (median over samples of the share of the
        coefficient curves that kept it), residual_px (the largest median
        |sample - curve| over the coefficients) and max_border_px (the
        largest |g| on the frame border over the image planes)."""
        return self.dataSet.load_dataframe_from_csv(
            'bspline_fit_status', self, resultIndex=fov,
            subdirectory='transformations')

    def get_bspline_samples(self, fov: int) -> pd.DataFrame:
        """bspline_correction: one row per measured stack and sample depth
        -- the tile counts, rms tile residual and edf of the field fit, the
        frame shift, the tile fit's own shift at the centre, the beads'
        centroid, the re-referenced shift (centre_shift), and gx_k / gy_k,
        the measured field relative to the frame centre."""
        return self.dataSet.load_dataframe_from_csv(
            'bspline_samples', self, resultIndex=fov,
            subdirectory='transformations')

    def get_polynomial_coefficients(self, fov: int) -> pd.DataFrame:
        return self.dataSet.load_dataframe_from_csv(
            'polynomial_coefficients', self, resultIndex=fov,
            subdirectory='transformations')

    def get_z_fit_status(self, fov: int) -> pd.DataFrame:
        return self.dataSet.load_dataframe_from_csv(
            'z_fit_status', self, resultIndex=fov,
            subdirectory='transformations')

    def get_rotation_status(self, fov: int) -> pd.DataFrame:
        """Per data channel, written only with rotation_task: the angle in
        the tables (rotation_radians, the round angle), its source ('round',
        or 'reference' on the reference stack), and the rotation task's
        verdict on this fov's own first-plane angle (measured_radians, NaN
        if untrusted; trusted, false where that task flagged the fov;
        reason). first_pass_radians repeats rotation_radians, and
        spread_radians is NaN; with z_xy_refine, unrefined_radians and
        unrefined_trusted repeat rotation_radians and trusted. These columns
        keep the layout of the removed per-stack angle, whose tables (sources
        'fit', 'untrusted', 'neighbor', 'rigid_only') read the same way."""
        return self.dataSet.load_dataframe_from_csv(
            'rotation_status', self, resultIndex=fov,
            subdirectory='transformations')

    def get_rigid_walk(self, fov: int) -> pd.DataFrame:
        """Per data channel: the rigid walk's branch ('off', '2d', 'agree',
        'confirmed', 'rejected') and the peaks behind it. Written only with
        rigid_walk_confirm on."""
        return self.dataSet.load_dataframe_from_csv(
            'rigid_walk', self, resultIndex=fov,
            subdirectory='transformations')

    def get_affine_fit_status(self, fov: int) -> pd.DataFrame:
        """Per data channel, written only with affine_correction: whether
        the linear part was fitted (source 'fit'), left at the identity
        because too few samples were usable or the stack's z is unfitted
        ('identity', with the reason; a z-unfitted stack is not measured,
        n_samples 0), or not measured ('reference': the reference stack;
        'rigid_only').
        n_samples / n_good: the xy sample depths and how many gave a usable
        tile fit; z_min_good_um / z_max_good_um: the depth range of those (a
        fitted L is extrapolated beyond it); kept_fraction: the smallest
        fraction of usable samples the robust depth fit kept, over the four
        elements; residual_ppm: the largest, over the elements, median
        |sample - fit| of the kept samples, in ppm; max_corner_px: the
        largest displacement L(z) - I gives a frame corner at any table
        depth, i.e. how much the linear part changes the registration."""
        return self.dataSet.load_dataframe_from_csv(
            'affine_fit_status', self, resultIndex=fov,
            subdirectory='transformations')

    def get_affine_samples(self, fov: int) -> pd.DataFrame:
        """Per measured stack and xy sample depth, written only with
        affine_correction: the tile fit (ok, reason, n_measured, n_usable,
        n_used, spread_px, rms_px), the measured elements of D = L - I
        (dxx, dxy, dyx, dyy; first_d.. = before the residual pass), the depth
        fit at that depth (fit_d..) and whether the fit kept the sample
        (kept_d..), and the shifts, in px in the measurement frame (planes
        turned back by the round angle) and in the sense of the xy samples:
        frame_shift (the xy pass's whole-frame peak), tile_shift
        (the tile fit's centre shift), centre_shift (the frame shift moved
        from the beads' centroid (centroid_x, centroid_y) to the frame
        centre with the fitted L; what the y/x polynomials are fitted on)."""
        return self.dataSet.load_dataframe_from_csv(
            'affine_samples', self, resultIndex=fov,
            subdirectory='transformations')

    # ==================================================================
    # cross-fov repair
    # ==================================================================

    def finalize(self) -> None:
        """Repair stacks from their neighbouring fovs: unfitted z curves
        (z_neighbor_substitution).

        Runs once, from `merlin -t <task> --check-done`, which is the only
        point in the DAG where every fragment is finished and nothing
        downstream has started. It has to be here rather than in
        _run_analysis: a fragment knows one fov, and the donors are other
        fovs that may not have been solved yet when it ran.

        Idempotent, as finalize() must be: the decision of WHICH stacks to
        repair comes from z_fit_status, which records the fragment's verdict
        and is never rewritten except for the source label, and the donors
        are by definition stacks that fitted, whose values this never
        touches. A repaired stack's source becomes 'neighbor', so a second
        run finds nothing left to repair and writes nothing.

        No angle is repaired: with rotation_task every stack has its round's
        angle, and without it there is none. No linear part is repaired
        either (affine_correction): a stack whose z was unfitted keeps the
        identity once its z curve is substituted.
        """
        self._refuse_stack_rotation('finalize()')
        if self.parameters['z_neighbor_substitution']:
            self._substitute_z_curves()

    def _neighbor_donors(self, fov, dataChannel, usable, fovXY):
        """Donor fovs for (fov, dataChannel): the fovs within the first ring
        of z_neighbor_rings_um that holds z_neighbor_min_donors usable
        stacks, else whatever the widest ring holds. Returns (donors, ring)."""
        minDonors = int(self.parameters['z_neighbor_min_donors'])
        rings = [float(r) for r in self.parameters['z_neighbor_rings_um']]
        tx, ty = fovXY[fov]
        donors, usedRing = [], rings[-1]
        for ring in rings:
            donors = [f for f in fovXY
                      if f != fov and (f, dataChannel) in usable
                      and np.hypot(fovXY[f][0] - tx, fovXY[f][1] - ty) <= ring]
            if len(donors) >= minDonors:
                usedRing = ring
                break
        return donors, usedRing

    def _substitute_z_curves(self) -> None:
        """Give every unfitted z stack the curve of its neighbouring fovs
        (z_neighbor_substitution; see finalize())."""
        fovs = list(self.dataSet.get_fovs())
        try:
            status = pd.concat([self.get_z_fit_status(f) for f in fovs],
                               ignore_index=True)
        except FileNotFoundError:
            print('%s: no z_fit_status tables, nothing to substitute'
                  % self.get_analysis_name(), flush=True)
            return
        needed = status[status.source == 'unfitted']
        if not len(needed):
            print('%s: every z stack fitted, no neighbour substitution needed'
                  % self.get_analysis_name(), flush=True)
            return

        zPositions = np.asarray(self.dataSet.get_z_positions(), dtype=float)
        zOrder = self.parameters['z_polynomial_order']
        minSamples = int(self.parameters['z_neighbor_min_samples'])
        rings = [float(r) for r in self.parameters['z_neighbor_rings_um']]
        xy = {f: self.dataSet.get_fov_offset(f) for f in fovs}
        coeffCache = {}

        def coefficients_of(fov):
            if fov not in coeffCache:
                coeffCache[fov] = self.get_polynomial_coefficients(
                    fov).set_index('dataChannel')
            return coeffCache[fov]

        def z_curve(fov, dataChannel):
            row = coefficients_of(fov).loc[dataChannel]
            return self._curve_eval('z', self._curve_from_row('z', row, 'z', zOrder),
                                    zPositions)

        fitted = {(int(r.fov), int(r.dataChannel)): int(r.n_good)
                  for r in status.itertuples()
                  if r.source == 'fit' and int(r.n_good) >= minSamples}

        records = []
        for target in needed.itertuples():
            fov, dataChannel = int(target.fov), int(target.dataChannel)
            donors, usedRing = self._neighbor_donors(fov, dataChannel,
                                                     fitted, xy)
            if not donors:
                print('  fov %d channel %d: NO usable donor within %.0f um, '
                      'left unfitted' % (fov, dataChannel, rings[-1]),
                      flush=True)
                continue
            # Pointwise median of the donors' curves, then re-fit at the
            # task's own order. Order-agnostic, and for the order-1 default it
            # reproduces the median-slope / median-intercept estimator that
            # the leave-one-out validation was run on.
            curve = np.median(np.vstack([z_curve(f, dataChannel)
                                         for f in donors]), axis=0)
            newPoly = self._refit_curve('z', zPositions, curve, zOrder)
            records.append(dict(
                fov=fov, dataChannel=dataChannel, n_donors=len(donors),
                ring_um=usedRing, donors=','.join(str(f) for f in sorted(donors)),
                span_um=float(np.ptp(self._curve_eval('z', newPoly, zPositions))),
                coefficients=newPoly))

        if not records:
            print('%s: %d unfitted stacks but no donors for any of them'
                  % (self.get_analysis_name(), len(needed)), flush=True)
            return

        byFov = OrderedDict()
        for rec in records:
            byFov.setdefault(rec['fov'], []).append(rec)
        for fov, recs in byFov.items():
            coeff = self.get_polynomial_coefficients(fov).set_index('dataChannel')
            for rec in recs:
                for column, value in self._curve_columns('z', 
                        'z', rec['coefficients']).items():
                    coeff.loc[rec['dataChannel'], column] = value
            coeff = coeff.reset_index()
            self.dataSet.save_dataframe_to_csv(
                coeff, 'polynomial_coefficients', self.get_analysis_name(),
                resultIndex=fov, subdirectory='transformations', index=False)
            self._rewrite_transformation_table(fov, coeff, zPositions, zOrder)
            st = self.get_z_fit_status(fov)
            touched = {r['dataChannel'] for r in recs}
            st.loc[st.dataChannel.isin(touched), 'source'] = 'neighbor'
            self.dataSet.save_dataframe_to_csv(
                st, 'z_fit_status', self.get_analysis_name(), resultIndex=fov,
                subdirectory='transformations', index=False)
            coeffCache.pop(fov, None)

        report = pd.DataFrame([{k: v for k, v in rec.items()
                                if k != 'coefficients'} for rec in records])
        self.dataSet.save_dataframe_to_csv(
            report, 'z_neighbor_substitutions', self.get_analysis_name(),
            subdirectory='transformations', index=False)
        print('%s: substituted %d z stacks in %d fovs from their neighbours'
              % (self.get_analysis_name(), len(records), len(byFov)),
              flush=True)
        print(report.to_string(index=False), flush=True)

    def _rewrite_transformation_table(self, fov, coeff, zPositions, zOrder):
        """Recompute only the z columns of an existing transformation table.

        xy is deliberately left alone. It was measured at the plane the
        UNFITTED (zero) z curve pointed at, and re-measuring it at the
        substituted depth would mean going back to the images from finalize().
        It is not worth it: the fitted xy drift is small over the slab, so the
        largest substitutions seen (about two planes)
        move the xy far below the
        measurement noise. This is also exactly the construction that the
        end-to-end decode comparison was run on.
        """
        table = self.get_transformation_table(fov)
        byChannel = coeff.set_index('dataChannel')
        for dataChannel in table['dataChannel'].unique():
            row = byChannel.loc[dataChannel]
            curve = self._curve_from_row('z', row, 'z', zOrder)
            select = table['dataChannel'] == dataChannel
            zPos = table.loc[select, 'zPos'].to_numpy(float)
            offset = self._curve_eval('z', curve, zPos)
            table.loc[select, 'z_offset'] = offset
            table.loc[select, 'zPos_new'] = zPos + offset
        self.dataSet.save_dataframe_to_csv(
            table, 'transformation_table', self.get_analysis_name(),
            resultIndex=fov, subdirectory='transformations', index=False)

    def get_transformation(self, fov: int, dataChannel: int = None,
                           zIndex: int = None):
        """Get the xy transformation for a field of view.

        With a dataChannel and a zIndex, the transformation for that plane.
        With a dataChannel only, the transformation at the middle plane, which
        is the closest thing to a single representative offset for the round.
        With neither, the transformations for every (channel, plane) pair.
        Decode's adaptive crop consumes that last form and takes the extreme
        corner displacement over the whole list, which is exactly the union
        of the invalid margins over depth (and over the turned corners when
        rotation_task is set).
        """
        table = self.get_transformation_table(fov)
        _transform = self._row_transform

        if dataChannel is not None:
            channelTable = table[table['dataChannel'] == dataChannel]
            if zIndex is None:
                zIndex = len(channelTable) // 2
            row = channelTable[channelTable['zIndex'] == zIndex]
            if len(row) == 0:
                row = channelTable.iloc[[min(zIndex, len(channelTable) - 1)]]
            return _transform(row.iloc[0])

        if zIndex is not None:
            planeTable = table[table['zIndex'] == zIndex]
            return [_transform(r) for _, r in planeTable.iterrows()]

        return [_transform(r) for _, r in table.iterrows()]

    # ==================================================================
    # application
    # ==================================================================

    def get_aligned_image(
            self, fov: int, dataChannel: int, zIndex: int,
            chromaticCorrector: aberration.ChromaticCorrector = None,
            hotPixels=None
    ) -> np.ndarray:
        """Get the specified image, resampled to the corrected depth and
        moved by the fitted xy offset (and angle, with rotation_task).

        hotPixels: a merlin.util.hotpixel.HotPixelCorrection (anything with
        correct(image, dataChannel)), applied to each raw frame in camera
        space, before the depth blend, the chromatic correction and the warp.
        None (default) uses the raw frames as read."""
        table = self.get_transformation_table(fov)
        row = table[(table['dataChannel'] == dataChannel)
                    & (table['zIndex'] == zIndex)]
        if len(row) == 0:
            raise Exception(
                'No transformation for fov %d channel %d zIndex %d'
                % (fov, dataChannel, zIndex))
        row = row.iloc[0]

        def read(zPosition):
            image = self.dataSet.get_raw_image(dataChannel, fov, zPosition)
            if hotPixels is not None:
                image = hotPixels.correct(image, dataChannel)
            return image

        zPositions = np.asarray(self.dataSet.get_z_positions(), dtype=float)
        newZPosition = float(np.clip(row['zPos_new'],
                                     zPositions.min(), zPositions.max()))

        if self.parameters['interpolation'] == 'nearest':
            nearest = zPositions[np.abs(zPositions - newZPosition).argmin()]
            inputImage = read(nearest)
        elif self.parameters['interpolation'] == 'weighted':
            order = np.abs(zPositions - newZPosition).argsort()
            nearZ = zPositions[order[:2]]
            distances = np.abs(newZPosition - nearZ)
            if distances.sum() < 1e-10:
                inputImage = read(nearZ[0])
            else:
                weights = 1.0 - distances / distances.sum()
                first = read(nearZ[0])
                second = read(nearZ[1])
                inputImage = (first.astype(np.float32) * weights[0]
                              + second.astype(np.float32) * weights[1]
                              ).astype(first.dtype)
        else:
            raise ValueError('Unknown interpolation: %s'
                             % self.parameters['interpolation'])

        if chromaticCorrector is not None:
            imageColor = self.dataSet.get_data_organization()\
                .get_data_channel_color(dataChannel)
            inputImage = chromaticCorrector.transform_image(
                inputImage, imageColor).astype(inputImage.dtype)

        transformation = self._row_transform(row)
        if isinstance(transformation, FieldTransform):
            # bspline_correction: the dense input coordinates, same bilinear
            # sampling and fill as the matrix transforms' warp
            transformation = transformation.coordinate_map(inputImage.shape)
        warpedImage = transform.warp(inputImage, transformation,
                                     preserve_range=True)

        if self.parameters['boundary_smooth']:
            blurred = cv2.GaussianBlur(
                transform.warp(inputImage, transformation,
                               preserve_range=True, mode='edge'),
                ksize=(23, 23), sigmaX=11, borderType=cv2.BORDER_REPLICATE)
            mask = morphology.binary_dilation(warpedImage == 0)
            warpedImage[mask] = blurred[mask]

        return warpedImage.astype(inputImage.dtype)

    # ==================================================================
    # main analysis
    # ==================================================================

    def _process_transformations(self, transformationList, fov) -> None:
        """Write the requested fiducial and aligned image stacks.

        The base implementation warps with one transformation per channel,
        which cannot express a per-plane offset, so aligned images go through
        get_aligned_image instead (depth, per-plane xy and, with
        rotation_task, the angle). The fiducial images use
        transformationList, the per-channel rigid transforms of
        _rigid_transformations: rigid offset plus, with rotation_task,
        the round angle.
        """
        dataChannels = self.dataSet.get_data_organization().get_data_channels()

        alignedFOVs = self.parameters['write_aligned_fovs']
        alignedZ = self.parameters['write_aligned_z']
        if self.parameters['write_aligned_images'] \
                and (alignedFOVs == [-1] or fov in alignedFOVs):
            zPositions = self.dataSet.get_z_positions()
            imageDescription = self.dataSet.analysis_tiff_description(
                len(zPositions), len(dataChannels))
            with self.dataSet.writer_for_analysis_images(
                    self, 'aligned_images', fov) as outputTif:
                for dataChannel in dataChannels:
                    for zIndex in range(len(zPositions)):
                        if alignedZ is not None and zIndex not in alignedZ:
                            continue
                        outputTif.write(
                            self.get_aligned_image(fov, dataChannel, zIndex),
                            photometric='MINISBLACK', contiguous=True,
                            metadata=imageDescription)

        if self.parameters['write_fiducial_images']:
            fiducialFOVs = self.parameters['write_fiducial_fovs']
            if not isinstance(fiducialFOVs, list):
                fiducialFOVs = list(fiducialFOVs)
            if fiducialFOVs == [-1] or fov in fiducialFOVs:
                fiducialImageDescription = \
                    self.dataSet.analysis_tiff_description(
                        1, len(dataChannels))
                with self.dataSet.writer_for_analysis_images(
                        self, 'fiducial_images', fov) as outputTif:
                    for t, dataChannel in zip(transformationList,
                                              dataChannels):
                        inputImage = self.dataSet.get_fiducial_image(
                            dataChannel, fov)
                        outputTif.write(
                            transform.warp(inputImage, t, preserve_range=True)
                            .astype(inputImage.dtype),
                            photometric='MINISBLACK', contiguous=True,
                            metadata=fiducialImageDescription)

    def _run_analysis(self, fragmentIndex: int):
        self._refuse_stack_rotation('a fragment')
        fov = list(self.dataSet.get_fovs())[fragmentIndex]
        dataOrganization = self.dataSet.get_data_organization()
        dataChannels = list(dataOrganization.get_data_channels())

        zOrder = self.parameters['z_polynomial_order']
        xyOrder = self.parameters['xy_polynomial_order']

        # rotation_task: every moving channel's frames are turned back by its
        # round's angle BEFORE anything is measured (steps t1-t2 of the class
        # docstring); None without the option, and then nothing is turned
        roundAngles, roundVerdicts = None, None
        if self.parameters['rotation_task']:
            roundAngles, roundVerdicts = self._round_rotation_inputs(fov)
            for dataChannel, angle in roundAngles.items():
                if angle != 0.0:
                    self._measurementRotation[(fov, dataChannel)] = angle

        rigidOffsets = self._measure_rigid_offsets(fov)
        walkRecords = self._rigidWalkRecords.pop(fov, None)

        # Data channels imaged in the same round share a fiducial stack, so
        # the drift only has to be measured once per distinct stack.
        # Group channels by fiducial stack FIRST. Channels sharing a stack
        # share its drift, so only one measurement per distinct stack is made.
        # Grouping up front (rather than skipping duplicates inside the loop)
        # is what lets the stacks be solved concurrently.
        rigidOnly = self._rigid_only_channel_set()
        stackMembers = OrderedDict()
        rigidOnlyMembers = []
        for dataChannel, (rigidY, rigidX) in zip(dataChannels, rigidOffsets):
            if dataChannel in rigidOnly:
                rigidOnlyMembers.append((dataChannel, rigidY, rigidX))
                continue
            key = dataOrganization.get_fiducial3D_filename(dataChannel, fov)
            stackMembers.setdefault(key, []).append(
                (dataChannel, rigidY, rigidX))

        referenceStack = (dataOrganization.get_fiducial3D_filename(0, fov)
                          if roundAngles is not None else None)
        # affine_correction: the reference stack (channel 0's) is not
        # measured; its linear part is the identity
        affineReference = (dataOrganization.get_fiducial3D_filename(0, fov)
                           if self.parameters['affine_correction'] else None)
        # bspline_correction: likewise, the reference stack's field is zero
        bsplineReference = (dataOrganization.get_fiducial3D_filename(0, fov)
                            if self.parameters['bspline_correction'] else None)
        bsplineChannels = self._bspline_channel_set()

        def solve_stack(item):
            key, members = item
            dataChannel, rigidY, rigidX = members[0]
            # the angle this stack's planes are turned back by while they are
            # measured: its round's angle with rotation_task (0 on the
            # reference stack), else 0
            theta = roundAngles[dataChannel] if roundAngles is not None \
                else 0.0
            zSampleZ, zSampleOffset, zSampleScore, zCeiling = \
                self._measure_z_offsets(fov, dataChannel, rigidY, rigidX)
            zGate = self._z_sample_gate(zSampleOffset, zSampleScore, zCeiling)

            def fit_z(gate, sampleZ, sampleOffset):
                good = int(gate.sum())
                fitted = good >= int(self.parameters['z_min_good_samples']
                                     or 0)
                if fitted:
                    coefficients, gateKept = self._robust_curvefit('z', 
                        sampleZ[gate], sampleOffset[gate], zOrder)
                    # gateKept indexes the gated subset; lift it back so the
                    # QC table keeps one row per sample and a gated-out
                    # sample reads as not kept rather than vanishing.
                    kept = np.zeros(len(gate), bool)
                    kept[np.flatnonzero(gate)] = gateKept
                else:
                    # No depth information worth having. Zero coefficients
                    # mean this round falls back to its rigid xy, and
                    # finalize() may replace the curve from the neighbouring
                    # fovs.
                    coefficients = self._curve_zero('z', zOrder)
                    kept = np.zeros(len(gate), bool)
                return good, fitted, coefficients, kept

            nGood, zFitted, zCoefficients, zKept = fit_z(
                zGate, zSampleZ, zSampleOffset)
            xySampleZ, xySampleY, xySampleX, xySnr, xyEdge, xyLock = \
                self._measure_xy_offsets(fov, dataChannel, rigidY, rigidX,
                                         zCoefficients)
            zeroGuard = bool(self.parameters['xy_reject_zero_lock'])

            # z_xy_refine: z measured again with each moving plane shifted by
            # the xy fit at its own depth, then z refitted and xy measured
            # again on the new z curve. Everything stays in the measurement
            # frame (planes turned back by theta, if any) until the shifts
            # are turned back below.
            refineStatus, firstZ = None, None
            if self.parameters['z_xy_refine']:
                refineStatus = {'n_good_first': nGood,
                                'fitted_first': bool(zFitted),
                                'z_refined': False,
                                'refine_max_shift_px': np.nan}
                if zeroGuard:
                    refineStatus['n_xy_zero_lock_first'] = int(xyLock.sum())
                firstZ = (zSampleZ, zSampleOffset, zSampleScore, zKept,
                          zCoefficients)
                for _ in range(max(1, int(self._zXyRefinePasses))):
                    # the xy fit without the zero-shift locks
                    # (xy_reject_zero_lock), in the measurement frame
                    yFit, xFit, _ = self._fit_xy_samples(
                        xySampleZ, xySampleY, xySampleX, xyLock, rigidY,
                        rigidX, xyOrder)
                    shiftCoefficients = (yFit[0], xFit[0])
                    rZ, rOffset, rScore, rCeiling = self._measure_z_offsets(
                        fov, dataChannel, rigidY, rigidX, shiftCoefficients)
                    rGate = self._z_sample_gate(rOffset, rScore, rCeiling)
                    if len(rZ):
                        refineStatus['refine_max_shift_px'] = float(max(
                            np.hypot(sy - rigidY, sx - rigidX)
                            for sy, sx in (self._sample_shift(
                                rigidY, rigidX, shiftCoefficients, z)
                                for z in rZ)))
                    if int(rGate.sum()) < nGood:
                        # fewer refined samples pass the gate: the xy fit is
                        # not to be trusted for this, keep what there is
                        break
                    refineStatus['z_refined'] = True
                    zSampleZ, zSampleOffset, zSampleScore, zGate = \
                        rZ, rOffset, rScore, rGate
                    nGood, zFitted, zCoefficients, zKept = fit_z(
                        zGate, zSampleZ, zSampleOffset)
                    (xySampleZ, xySampleY, xySampleX, xySnr, xyEdge,
                     xyLock) = self._measure_xy_offsets(
                        fov, dataChannel, rigidY, rigidX, zCoefficients)

            # affine_correction (steps a1-a5 of the class docstring): the
            # linear part, measured at the final xy sample depths on the same
            # (turned-back) planes, and the xy samples moved from where the
            # frame's beads are to the frame centre with it; nothing changes
            # for a stack that is not fitted, and a stack whose z is unfitted
            # is not measured
            affineInfo = None
            if self.parameters['affine_correction']:
                affineInfo = self._solve_affine(
                    fov, dataChannel, key == affineReference, zCoefficients,
                    xySampleZ, xySampleY, xySampleX,
                    zUnfitted=None if zFitted else (
                        '%d of %d z samples passed the gate, min %s'
                        % (nGood, len(zGate),
                           self.parameters['z_min_good_samples'])))
                if affineInfo['fitted']:
                    xySampleY, xySampleX = \
                        affineInfo['centre_y'], affineInfo['centre_x']

            # bspline_correction (steps b1-b5 of the class docstring): the
            # same, with a smooth field across the frame for the linear part
            bsplineInfo = None
            if self.parameters['bspline_correction']:
                bsplineInfo = self._solve_bspline(
                    fov, dataChannel, key == bsplineReference, zCoefficients,
                    xySampleZ, xySampleY, xySampleX,
                    zUnfitted=None if zFitted else (
                        '%d of %d z samples passed the gate, min %s'
                        % (nGood, len(zGate),
                           self.parameters['z_min_good_samples'])),
                    listed=bsplineChannels is None or any(
                        member[0] in bsplineChannels for member in members))
                if bsplineInfo['fitted']:
                    xySampleY, xySampleX = \
                        bsplineInfo['centre_y'], bsplineInfo['centre_x']

            if theta != 0.0:
                # shifts measured on the turned-back planes -> shift of the
                # frame centre in the moving frame: s = R(theta) s'
                xySampleX, xySampleY = self._rotate_vector(
                    (xySampleX, xySampleY), theta)
            self._measurementRotation.pop((fov, dataChannel), None)
            # the fallback for too few samples left by xy_reject_zero_lock is
            # the rigid offset, in the frame the samples are now in
            movingRigidY, movingRigidX = self._to_moving_frame(
                rigidY, rigidX, theta)
            (yCoefficients, yKept), (xCoefficients, xKept), xyRigid = \
                self._fit_xy_samples(xySampleZ, xySampleY, xySampleX, xyLock,
                                     movingRigidY, movingRigidX, xyOrder)

            entry = {'z': zCoefficients, 'y': yCoefficients,
                     'x': xCoefficients}
            if roundAngles is not None:
                entry['theta'] = theta
            affineStatus = None
            if affineInfo is not None:
                entry['affine'] = affineInfo['coefficients']
                affineStatus = self._affine_status_row(
                    fov, dataChannel, affineInfo, self.dataSet.get_z_positions())
            bsplineStatus = None
            if bsplineInfo is not None:
                entry['bspline'] = bsplineInfo['coefficients']
                bsplineStatus = self._bspline_status_row(
                    fov, dataChannel, bsplineInfo,
                    self.dataSet.get_z_positions())
            status = {'fov': fov, 'dataChannel': dataChannel,
                      'n_samples': int(len(zGate)), 'n_good': nGood,
                      'n_gated_out': int(len(zGate) - nGood),
                      'fitted': bool(zFitted),
                      'source': 'fit' if zFitted else 'unfitted'}
            lockKept = self._zeroLockKept.pop(
                (fov, dataChannel), np.zeros(len(xySampleZ), bool))
            if zeroGuard:
                status.update(n_xy_samples=int(len(xySampleZ)),
                              n_xy_zero_lock=int(xyLock.sum()),
                              xy_rigid_fallback=bool(xyRigid))
                if float(self.parameters['xy_zero_lock_keep_px']) > 0:
                    status['n_xy_zero_lock_kept'] = int(lockKept.sum())
            if refineStatus is not None:
                # n_good above is the refined count when z_refined
                status.update(refineStatus)

            stackMeasurements = []
            if self.parameters['write_qc_table']:
                measurements = stackMeasurements
                measurements.append(pd.DataFrame({
                    'dataChannel': dataChannel, 'stage': 'z',
                    'zPos': zSampleZ, 'measured': zSampleOffset,
                    'fitted': self._curve_eval('z', zCoefficients, zSampleZ),
                    'score': zSampleScore, 'kept': zKept,
                    'on_edge': False}))
                if firstZ is not None:
                    # z_xy_refine: the first pass's z samples (at the rigid
                    # offset) and the fit they gave, for comparison
                    fZ, fOffset, fScore, fKept, fCoefficients = firstZ
                    measurements.append(pd.DataFrame({
                        'dataChannel': dataChannel, 'stage': 'z_first',
                        'zPos': fZ, 'measured': fOffset,
                        'fitted': self._curve_eval('z', fCoefficients, fZ),
                        'score': fScore, 'kept': fKept, 'on_edge': False}))
                measurements.append(pd.DataFrame({
                    'dataChannel': dataChannel, 'stage': 'y',
                    'zPos': xySampleZ, 'measured': xySampleY,
                    'fitted': self._curve_eval('xy', yCoefficients, xySampleZ),
                    'score': xySnr, 'kept': yKept, 'on_edge': xyEdge}))
                measurements.append(pd.DataFrame({
                    'dataChannel': dataChannel, 'stage': 'x',
                    'zPos': xySampleZ, 'measured': xySampleX,
                    'fitted': self._curve_eval('xy', xCoefficients, xySampleZ),
                    'score': xySnr, 'kept': xKept, 'on_edge': xyEdge}))
                if zeroGuard:
                    # xy_reject_zero_lock: which xy samples were dropped as
                    # zero-shift locks (false on the z rows)
                    for frame in measurements[:-2]:
                        frame['zero_lock'] = False
                    measurements[-2]['zero_lock'] = xyLock
                    measurements[-1]['zero_lock'] = xyLock
                    if float(self.parameters['xy_zero_lock_keep_px']) > 0:
                        # flagged by the lock test but kept by
                        # xy_zero_lock_keep_px (zero_lock false on them)
                        for frame in measurements[:-2]:
                            frame['zero_lock_kept'] = False
                        measurements[-2]['zero_lock_kept'] = lockKept
                        measurements[-1]['zero_lock_kept'] = lockKept

            residualY = xySampleY - self._curve_eval('xy', yCoefficients, xySampleZ)
            residualX = xySampleX - self._curve_eval('xy', xCoefficients, xySampleZ)
            if zeroGuard:
                # a zero-shift lock is not a measurement: the residual is the
                # remaining samples' (NaN if none), while the kept fraction
                # below still counts it in its denominator
                residualY = residualY[~xyLock]
                residualX = residualX[~xyLock]
            zResidual = float(np.median(np.abs(
                zSampleOffset - self._curve_eval('z', zCoefficients, zSampleZ))))
            yResidual = (float(np.median(np.abs(residualY)))
                         if not zeroGuard or len(residualY) else np.nan)
            xResidual = (float(np.median(np.abs(residualX)))
                         if not zeroGuard or len(residualX) else np.nan)
            keptFraction = (float(yKept.sum()) / len(xySampleZ)
                            if len(xySampleZ) else 0.0)
            line = ('fov %d channel %d: z fit residual %.3f um, '
                    'xy fit residual %.3f / %.3f px, %d/%d xy planes kept'
                    % (fov, dataChannel, zResidual, yResidual, xResidual,
                       int(yKept.sum()), len(xySampleZ)))
            if zeroGuard:
                line += ', %d xy zero-shift lock%s dropped' % (
                    int(xyLock.sum()), '' if int(xyLock.sum()) == 1 else 's')

            reasons = []
            if zResidual > self.parameters['max_z_fit_residual']:
                reasons.append('z residual %.3f um > %.3f'
                               % (zResidual, self.parameters['max_z_fit_residual']))
            if max(yResidual, xResidual) > self.parameters['max_xy_fit_residual']:
                reasons.append('xy residual %.3f/%.3f px > %.3f'
                               % (yResidual, xResidual,
                                  self.parameters['max_xy_fit_residual']))
            if keptFraction < self.parameters['min_xy_planes_kept']:
                reasons.append('only %.0f%% of xy planes kept' % (100 * keptFraction))
            if xyRigid:
                reasons.append('xy not fitted: %d of %d xy samples were '
                               'zero-shift locks, rigid offset at every depth'
                               % (int(xyLock.sum()), len(xySampleZ)))
            if roundAngles is not None and key != referenceStack:
                line += ', round angle %.4f deg' % np.degrees(theta)
            if refineStatus is not None:
                line += (', z_xy_refine: %d -> %d good z samples, max xy '
                         'shift %.2f px%s' % (
                             refineStatus['n_good_first'], nGood,
                             refineStatus['refine_max_shift_px'],
                             '' if refineStatus['z_refined']
                             else ' (fewer passed: first pass kept)'))
            flag = None
            if reasons:
                line += '\n  *** REGISTRATION SUSPECT, fov %d channel %d: %s. ' \
                        'The rigid offset this was fitted on top of is ' \
                        'probably wrong -- do not trust this channel here ' \
                        'without looking. ***' % (fov, dataChannel, '; '.join(reasons))
                flag = {'fov': fov, 'dataChannel': dataChannel,
                        'z_residual_um': zResidual, 'y_residual_px': yResidual,
                        'x_residual_px': xResidual, 'fraction_kept': keptFraction,
                        'reasons': '; '.join(reasons)}
            if not zFitted:
                line += ('\n  *** Z NOT FITTED, fov %d channel %d: only %d of '
                         '%d samples passed the gate (min %s). z_offset is 0 '
                         'here; finalize() will substitute the neighbouring '
                         'fovs curve if z_neighbor_substitution is on. ***'
                         % (fov, dataChannel, nGood, len(zGate),
                            self.parameters['z_min_good_samples']))
            if xyRigid:
                line += ('\n  *** XY NOT FITTED, fov %d channel %d: %d of %d '
                         'xy samples were zero-shift locks, fewer than %d '
                         'left. xy is the rigid offset (%.2f, %.2f) at every '
                         'depth. ***'
                         % (fov, dataChannel, int(xyLock.sum()),
                            len(xySampleZ), xyOrder + 2, movingRigidY,
                            movingRigidX))
            if affineStatus is not None and affineStatus['source'] == 'fit':
                line += (', affine: %d/%d samples, up to %.2f px at the '
                         'corners' % (affineStatus['n_good'],
                                      affineStatus['n_samples'],
                                      affineStatus['max_corner_px']))
            elif affineStatus is not None \
                    and affineStatus['source'] == 'identity':
                line += ('\n  *** AFFINE NOT FITTED, fov %d channel %d: %s; '
                         'linear part left at the identity (registered as '
                         'without affine_correction). ***'
                         % (fov, dataChannel, affineStatus['reason']))
            if bsplineStatus is not None and bsplineStatus['source'] == 'fit':
                line += (', bspline: %d/%d samples, up to %.2f px at the '
                         'border' % (bsplineStatus['n_good'],
                                     bsplineStatus['n_samples'],
                                     bsplineStatus['max_border_px']))
            elif bsplineStatus is not None \
                    and bsplineStatus['source'] == 'identity':
                line += ('\n  *** BSPLINE NOT FITTED, fov %d channel %d: %s; '
                         'field left at zero (registered as without '
                         'bspline_correction). ***'
                         % (fov, dataChannel, bsplineStatus['reason']))
            # rotation_task: the round angle and the rotation task's verdict
            # on this fov's own first-plane angle, written as rotation_status
            rotationStatus = None
            if roundAngles is not None:
                rotationStatus = self._round_status_row(
                    fov, dataChannel, theta, key == referenceStack,
                    roundVerdicts)
            return (key, entry, stackMeasurements, line, flag, status,
                    rotationStatus, affineInfo, affineStatus, bsplineInfo,
                    bsplineStatus)

        stackThreads = max(1, int(self.parameters['stack_num_threads']))
        items = list(stackMembers.items())
        if stackThreads > 1 and len(items) > 1:
            with ThreadPoolExecutor(
                    max_workers=min(stackThreads, len(items))) as pool:
                solvedStacks = list(pool.map(solve_stack, items))
        else:
            solvedStacks = [solve_stack(i) for i in items]
        if roundAngles is not None:
            # every plane this fov needs has been measured
            for dataChannel in roundAngles:
                self._measurementRotation.pop((fov, dataChannel), None)

        # Reassemble in the ORIGINAL channel order, so the output is identical
        # whatever order the threads happened to finish in.
        coefficients = {}
        measurements = []
        entryOf = {key: entry for key, entry, *_ in solvedStacks}
        qcFlags = []
        zStatus = []
        rotationOf = {}
        affineOf = {}
        affineSamples = []
        bsplineOf = {}
        bsplineSamples = []
        for key, _, stackMeasurements, line, flag, status, rotationStatus, \
                affineInfo, affineStatus, bsplineInfo, bsplineStatus \
                in solvedStacks:
            zStatus.append(status)
            rotationOf[status['dataChannel']] = rotationStatus
            measurements.extend(stackMeasurements)
            print(line, flush=True)
            if flag is not None:
                qcFlags.append(flag)
            if affineStatus is not None:
                affineOf[status['dataChannel']] = affineStatus
                affineSamples.extend(
                    dict(record, fov=fov, dataChannel=status['dataChannel'])
                    for record in affineInfo['samples'])
                if affineStatus['source'] == 'identity':
                    qcFlags.append({
                        'fov': fov, 'dataChannel': status['dataChannel'],
                        'z_residual_um': np.nan, 'y_residual_px': np.nan,
                        'x_residual_px': np.nan, 'fraction_kept': np.nan,
                        'reasons': 'affine: %s; linear part left at the '
                                   'identity' % affineStatus['reason']})
            if bsplineStatus is not None:
                bsplineOf[status['dataChannel']] = bsplineStatus
                bsplineSamples.extend(
                    dict(record, fov=fov, dataChannel=status['dataChannel'])
                    for record in bsplineInfo['samples'])
                if bsplineStatus['source'] == 'identity':
                    qcFlags.append({
                        'fov': fov, 'dataChannel': status['dataChannel'],
                        'z_residual_um': np.nan, 'y_residual_px': np.nan,
                        'x_residual_px': np.nan, 'fraction_kept': np.nan,
                        'reasons': 'bspline: %s; field left at zero'
                                   % bsplineStatus['reason']})
        if self.parameters['rigid_walk_confirm'] and walkRecords is not None:
            # a far first walk plane either overruled the 2D answer (confirmed)
            # or was thrown away as a ghost (rejected); both are worth a look
            for record in walkRecords:
                if record['branch'] not in ('confirmed', 'rejected'):
                    continue
                distance = np.hypot(record['y_first'] - record['y_2d'],
                                    record['x_first'] - record['x_2d'])
                if record['branch'] == 'confirmed':
                    reason = ('rigid walk: 2D answer (%.1f, %.1f) overruled by '
                              'plane 0 (%.1f, %.1f), %.1f px away, confirmed by '
                              'plane %d (%.1f, %.1f)')
                else:
                    reason = ('rigid walk: plane 0 peak (%.1f, %.1f) %.1f px '
                              'from the 2D answer (%.1f, %.1f) NOT confirmed '
                              'by plane %d (%.1f, %.1f); 2D answer kept')
                values = ((record['y_2d'], record['x_2d'], record['y_first'],
                           record['x_first'], distance)
                          if record['branch'] == 'confirmed' else
                          (record['y_first'], record['x_first'], distance,
                           record['y_2d'], record['x_2d']))
                qcFlags.append({
                    'fov': fov, 'dataChannel': record['dataChannel'],
                    'z_residual_um': np.nan, 'y_residual_px': np.nan,
                    'x_residual_px': np.nan, 'fraction_kept': np.nan,
                    'reasons': reason % (values + (
                        record['confirm_plane'], record['y_confirm'],
                        record['x_confirm']))})
            # one row per data channel: which branch the walk took
            self.dataSet.save_dataframe_to_csv(
                pd.DataFrame(walkRecords, columns=[
                    'fov', 'dataChannel', 'branch', 'rigid_y', 'rigid_x',
                    'snr', 'plane', 'y_2d', 'x_2d', 'snr_2d', 'y_first',
                    'x_first', 'snr_first', 'confirm_plane', 'y_confirm',
                    'x_confirm', 'snr_confirm']),
                'rigid_walk', self.get_analysis_name(), resultIndex=fov,
                subdirectory='transformations', index=False)
        # Written whether or not anything tripped, so its ABSENCE never has to
        # be read as "the guard did not run".
        self.dataSet.save_dataframe_to_csv(
            pd.DataFrame(qcFlags, columns=[
                'fov', 'dataChannel', 'z_residual_um', 'y_residual_px',
                'x_residual_px', 'fraction_kept', 'reasons']),
            'fit_quality_flags', self.get_analysis_name(), resultIndex=fov,
            subdirectory='transformations', index=False)
        statusOf = {row['dataChannel']: row for row in zStatus}
        statusRows = []
        for key, members in stackMembers.items():
            owner = members[0][0]
            for dataChannel, rigidY, rigidX in members:
                if roundAngles is not None:
                    # measured on turned-back frames -> moving frame (t4)
                    rigidY, rigidX = self._to_moving_frame(
                        rigidY, rigidX, roundAngles[dataChannel])
                coefficients[dataChannel] = dict(
                    entryOf[key], rigid_y=rigidY, rigid_x=rigidX)
                # Channels sharing a fiducial stack share its fit, so they
                # share its status; `owner` names the one actually measured.
                statusRows.append(dict(statusOf[owner], dataChannel=dataChannel,
                                       owner_channel=owner))
        for dataChannel, rigidY, rigidX in rigidOnlyMembers:
            # The y/x polynomials are the TOTAL shift (a fitted channel's xy
            # samples are measured about its rigid offset, not relative to
            # it), and they are what the transformation table and therefore
            # get_aligned_image apply. A rigid-only channel's polynomial is
            # therefore the constant rigid offset, not zero: all-zero
            # coefficients left these channels unregistered in the table.
            if roundAngles is not None:
                rigidY, rigidX = self._to_moving_frame(
                    rigidY, rigidX, roundAngles[dataChannel])
            coefficients[dataChannel] = {
                'z': self._curve_zero('z', zOrder),
                'y': self._curve_constant('xy', rigidY, xyOrder),
                'x': self._curve_constant('xy', rigidX, xyOrder),
                'rigid_y': rigidY, 'rigid_x': rigidX}
            if roundAngles is not None:
                coefficients[dataChannel]['theta'] = roundAngles[dataChannel]
            if self.parameters['affine_correction']:
                # no depth information: the identity, as for the 3D warp
                rigidOnlyAffine = {
                    'source': 'rigid_only', 'fitted': False, 'n_samples': 0,
                    'n_good': 0, 'reason': '', 'samples': [],
                    'coefficients': {
                        name: self._curve_zero('affine', int(self.parameters[
                            'affine_polynomial_order']))
                        for name in self._AFFINE_ELEMENTS}}
                coefficients[dataChannel]['affine'] = \
                    rigidOnlyAffine['coefficients']
                affineOf[dataChannel] = self._affine_status_row(
                    fov, dataChannel, rigidOnlyAffine,
                    self.dataSet.get_z_positions())
            if self.parameters['bspline_correction']:
                order = int(self.parameters['bspline_polynomial_order'])
                rigidOnlyBspline = {
                    'source': 'rigid_only', 'fitted': False, 'n_samples': 0,
                    'n_good': 0, 'reason': '', 'samples': [],
                    'coefficients': {
                        axis: [self._curve_zero('bspline', order)
                               for _ in range(self._bspline_count())]
                        for axis in ('x', 'y')}}
                coefficients[dataChannel]['bspline'] = \
                    rigidOnlyBspline['coefficients']
                bsplineOf[dataChannel] = self._bspline_status_row(
                    fov, dataChannel, rigidOnlyBspline,
                    self.dataSet.get_z_positions())
            print('fov %d channel %d: rigid only (%.2f, %.2f), no 3D warp '
                  'fitted' % (fov, dataChannel, rigidY, rigidX), flush=True)
            statusRows.append(dict(
                fov=fov, dataChannel=dataChannel, owner_channel=dataChannel,
                n_samples=0, n_good=0, n_gated_out=0, fitted=False,
                source='rigid_only'))
            if self.parameters['xy_reject_zero_lock']:
                statusRows[-1].update(n_xy_samples=0, n_xy_zero_lock=0,
                                      xy_rigid_fallback=False)
                if float(self.parameters['xy_zero_lock_keep_px']) > 0:
                    statusRows[-1]['n_xy_zero_lock_kept'] = 0
            if self.parameters['z_xy_refine']:
                statusRows[-1].update(n_good_first=0, fitted_first=False,
                                      z_refined=False,
                                      refine_max_shift_px=np.nan)
                if self.parameters['xy_reject_zero_lock']:
                    statusRows[-1]['n_xy_zero_lock_first'] = 0

        # One row per data channel, always written, so finalize() can find the
        # stacks needing substitution without re-reading any measurement, and
        # so the ABSENCE of a row never has to be read as "the gate did not
        # run". source is 'fit', 'unfitted' or 'rigid_only'; finalize()
        # rewrites 'unfitted' to 'neighbor' when it substitutes one. With
        # z_xy_refine, n_good / fitted are the final values and the first
        # pass's are kept beside them. With xy_reject_zero_lock, the xy
        # samples of the final xy pass, how many of them were dropped as
        # zero-shift locks, and whether too few were left for a fit (the
        # rigid offset at every depth); with z_xy_refine too, the locks of
        # the first xy pass, whose fit z_xy_refine used.
        statusColumns = ['fov', 'dataChannel', 'owner_channel', 'n_samples',
                         'n_good', 'n_gated_out', 'fitted', 'source']
        if self.parameters['xy_reject_zero_lock']:
            statusColumns += ['n_xy_samples', 'n_xy_zero_lock',
                              'xy_rigid_fallback']
            if float(self.parameters['xy_zero_lock_keep_px']) > 0:
                statusColumns += ['n_xy_zero_lock_kept']
        if self.parameters['z_xy_refine']:
            statusColumns += ['n_good_first', 'fitted_first', 'z_refined',
                              'refine_max_shift_px']
            if self.parameters['xy_reject_zero_lock']:
                statusColumns += ['n_xy_zero_lock_first']
        self.dataSet.save_dataframe_to_csv(
            pd.DataFrame(statusRows, columns=statusColumns)
            .sort_values('dataChannel'),
            'z_fit_status', self.get_analysis_name(), resultIndex=fov,
            subdirectory='transformations', index=False)

        if roundAngles is not None:
            # One row per data channel, like z_fit_status (see
            # get_rotation_status).
            rotationRows = []
            for key, members in stackMembers.items():
                owner = members[0][0]
                for dataChannel, _, _ in members:
                    rotationRows.append(dict(rotationOf[owner],
                                             dataChannel=dataChannel,
                                             owner_channel=owner))
            for dataChannel, _, _ in rigidOnlyMembers:
                # the round angle, as for every stack
                row = self._round_status_row(
                    fov, dataChannel, roundAngles[dataChannel],
                    dataOrganization.get_fiducial3D_filename(
                        dataChannel, fov) == referenceStack, roundVerdicts)
                row.update(owner_channel=dataChannel)
                rotationRows.append(row)
            rotationColumns = [
                'fov', 'dataChannel', 'owner_channel', 'rotation_radians',
                'measured_radians', 'first_pass_radians', 'spread_radians',
                'n_planes', 'n_sampled', 'trusted', 'reason', 'source']
            if self.parameters['z_xy_refine']:
                rotationColumns += ['unrefined_radians', 'unrefined_trusted']
            self.dataSet.save_dataframe_to_csv(
                pd.DataFrame(rotationRows, columns=rotationColumns)
                .sort_values('dataChannel'),
                'rotation_status', self.get_analysis_name(), resultIndex=fov,
                subdirectory='transformations', index=False)

        if self.parameters['affine_correction']:
            # One row per data channel, like z_fit_status (see
            # get_affine_fit_status), and one row per measured stack and
            # sample depth (see get_affine_samples).
            affineRows = []
            for key, members in stackMembers.items():
                owner = members[0][0]
                for dataChannel, _, _ in members:
                    affineRows.append(dict(affineOf[owner],
                                           dataChannel=dataChannel,
                                           owner_channel=owner))
            for dataChannel, _, _ in rigidOnlyMembers:
                affineRows.append(dict(affineOf[dataChannel],
                                       owner_channel=dataChannel))
            self.dataSet.save_dataframe_to_csv(
                pd.DataFrame(affineRows, columns=[
                    'fov', 'dataChannel', 'owner_channel', 'n_samples',
                    'n_good', 'fitted', 'source', 'reason', 'order',
                    'z_min_good_um', 'z_max_good_um', 'kept_fraction',
                    'residual_ppm', 'max_corner_px'])
                .sort_values('dataChannel'),
                'affine_fit_status', self.get_analysis_name(),
                resultIndex=fov, subdirectory='transformations', index=False)
            sampleColumns = (
                ['fov', 'dataChannel', 'zPos', 'plane_index', 'ok', 'reason',
                 'n_measured', 'n_usable', 'n_used', 'spread_px', 'rms_px']
                + ['d' + n for n in self._AFFINE_ELEMENTS]
                + ['fit_d' + n for n in self._AFFINE_ELEMENTS]
                + ['kept_d' + n for n in self._AFFINE_ELEMENTS]
                + ['first_d' + n for n in self._AFFINE_ELEMENTS]
                + ['frame_shift_y', 'frame_shift_x', 'tile_shift_y',
                   'tile_shift_x', 'centroid_y', 'centroid_x',
                   'centre_shift_y', 'centre_shift_x'])
            self.dataSet.save_dataframe_to_csv(
                pd.DataFrame(affineSamples, columns=sampleColumns),
                'affine_samples', self.get_analysis_name(), resultIndex=fov,
                subdirectory='transformations', index=False)

        if self.parameters['bspline_correction']:
            # as affine_correction's tables: bspline_fit_status per data
            # channel, bspline_samples per measured stack and sample depth
            bsplineRows = []
            for key, members in stackMembers.items():
                owner = members[0][0]
                for dataChannel, _, _ in members:
                    bsplineRows.append(dict(bsplineOf[owner],
                                            dataChannel=dataChannel,
                                            owner_channel=owner))
            for dataChannel, _, _ in rigidOnlyMembers:
                bsplineRows.append(dict(bsplineOf[dataChannel],
                                        owner_channel=dataChannel))
            self.dataSet.save_dataframe_to_csv(
                pd.DataFrame(bsplineRows, columns=[
                    'fov', 'dataChannel', 'owner_channel', 'n_samples',
                    'n_good', 'fitted', 'source', 'reason', 'depth_fit',
                    'z_min_good_um', 'z_max_good_um', 'kept_fraction',
                    'residual_px', 'max_border_px'])
                .sort_values('dataChannel'),
                'bspline_fit_status', self.get_analysis_name(),
                resultIndex=fov, subdirectory='transformations', index=False)
            count = self._bspline_count()
            sampleColumns = (
                ['fov', 'dataChannel', 'zPos', 'plane_index', 'ok', 'reason',
                 'n_measured', 'n_usable', 'n_used', 'spread_px', 'rms_px',
                 'edf', 'kept_fraction', 'frame_shift_y', 'frame_shift_x',
                 'tile_shift_y', 'tile_shift_x', 'centroid_y', 'centroid_x',
                 'centre_shift_y', 'centre_shift_x']
                + ['gx_%d' % k for k in range(count)]
                + ['gy_%d' % k for k in range(count)])
            self.dataSet.save_dataframe_to_csv(
                pd.DataFrame(bsplineSamples, columns=sampleColumns),
                'bspline_samples', self.get_analysis_name(), resultIndex=fov,
                subdirectory='transformations', index=False)

        self._save_results(fov, coefficients, measurements)
        self._planeCache.clear()
        self._fftCache.clear()

        self._process_transformations(
            self._rigid_transformations(coefficients, dataChannels), fov)


class FiducialRoundRotation(analysistask.ParallelAnalysisTask):

    """
    One in-plane rotation angle per imaging round, shared by every fov, for
    FiducialPolynomialWarp3D's rotation_task.

    Between rounds the whole sample can turn slightly about the optical
    axis. That is one rigid rotation of the whole slab, so every fov of a
    round turns by the same angle, while the translation differs from fov to
    fov (the stage does not return to exactly the same position). This task
    therefore measures the angle in every fov, on one shallow plane of the
    3D bead stack (measure_on 'stack_plane', the default) or on the 2D
    fiducial frame (measure_on 'fiducial_frame', below), and takes the
    median over the fovs as the round's angle. FiducialPolynomialWarp3D then
    applies that one angle to every fov and measures only translation and
    depth.

    Channels are grouped by fiducial bead stack, as FiducialPolynomialWarp3D
    groups them: the channels of one imaging round share a stack, and a
    separately acquired stack (a nuclear stack with its own beads, say) is a
    group of its own. A group is named by its first data channel
    (owner_channel). Channel 0's stack is the reference and has angle 0.

    PER FOV (one fragment), for every non-reference stack:

      1. coarse shift: FiducialPolynomialWarp3D's rigid offset on unrotated
         frames -- the 2D fiducial frame, refined by the walk into the bead
         stack (rigid_plane_search, rigid_plane_step, rigid_snr_ratio,
         rigid_search_bound, rigid_walk_bound), with rigid_walk_confirm's
         false-peak guard if set. (measure_on 'fiducial_frame': the 2D
         frame's own offset, no walk; see below.)
      2. depth match: plane measure_plane of the reference bead stack is
         compared with the moving stack's planes within +-z_search_range of
         the same index, each shifted by the coarse shift. The highest
         normalised correlation, refined with a parabola, gives the moving
         depth. The angle is not known yet, so this correlation is weakened
         towards the frame edges by the turn itself; it chooses the depth
         and is recorded (depth_score), but is not what the gate tests.
      3. tile fit: the moving plane at that depth (interpolated between the
         two nearest planes) is shifted by the coarse shift; it and the
         reference plane are cut into rotation_tiles x rotation_tiles tiles,
         and each tile pair is correlated with its peak searched within
         xy_search_bound px of zero. A tile is dropped if either side is
         empty, if its peak lies on the edge of the search window or if its
         snr is below rotation_tile_min_snr. The remaining tile
         displacements are fitted by weighted least squares, weight = tile
         snr, with a translation plus a rotation about the frame centre
         (rigid: no scale). Tiles more than 3 robust sd from the fit are
         dropped and the fit repeated (twice at most).
      4. residual pass (refine_passes, default 1): the moving plane is
         resampled with the fitted rotation and translation, step 3 is
         repeated on it, and the residual angle and translation are added.
         Parabolic refinement of a correlation peak pulls a sub-pixel
         displacement towards the nearest whole pixel, so the first fit
         comes out a few percent short of the true angle; on the resampled
         plane the displacements are close to zero, where that bias
         vanishes. 0 skips this pass.
      5. diagnostic only: on the first pass's tiles a similarity fit
         (translation, rotation and one isotropic scale) is made as well;
         its scale (scale_ppm) is recorded and never applied. (On
         synthetic frames it reads about 5% low; the residual pass's tiles,
         where the rotation is gone, read lower still.)
      6. alignment check: the moving plane at the matched depth, resampled
         with the final rotation and translation, is correlated with the
         reference plane (aligned_score).

    A fov's angle is trusted when FiducialPolynomialWarp3D's z sample gate
    passes -- aligned_score at least z_min_score, and the depth not on the
    +-z_search_range limit (z_reject_at_search_limit) -- every pass keeps at
    least rotation_min_tiles tiles, and |angle| is within
    rotation_max_degrees; otherwise `reason` says why.

    measure_on 'fiducial_frame': everything runs on the 2D fiducial frames
    (DataSet.get_fiducial_image: the data organization's fiducial frame of
    channel 0 for the reference, of the group's owner_channel for the moving
    round), filtered as the bead planes are, instead of on a bead-stack
    plane. Such a frame is typically imaged at the coverslip, where the
    beads sit on the glass, so the gel's swelling or shear between rounds
    does not move them and there is no depth to match. The order is:

      f1. surface rigid xy (step 1): the coarse shift is the 2D frame's own
          offset, one bounded correlation (+-rigid_search_bound about zero)
          of the two filtered 2D frames -- FiducialPolynomialWarp3D's 2D
          answer, with no walk into the bead stack (the walk options are not
          used; with rigid_walk_confirm on, the rigid_walk table reads
          branch 'frame');
      f2. rotation: steps 3-6 on the 2D frames, from that shift (step 2 is
          skipped).

    FiducialPolynomialWarp3D with rigid_source 'frame' then measures the
    rigid xy again on the 2D frame turned back by the round angle and fits
    the depth drift from it (its docstring, RIGID SOURCE). Without a depth
    the gate is only aligned_score >= z_min_score (aligned_score now
    compares the two 2D frames); the tile, residual-pass and angle
    conditions are the same. In the tables plane_index is -1 and
    plane_z_um, depth_offset_um and depth_score are NaN; depth_ok holds the
    gate. measure_plane must be left unset.

    ACROSS FOVS, in finalize() (`merlin -t <task> --check-done`, once every
    fragment is done), per stack group:

      - round angle = median of the trusted fov angles;
      - robust sd = 1.4826 x the median absolute deviation from it;
        standard error of the median = 1.2533 x robust sd / sqrt(n);
      - a fov is FLAGGED when its angle is untrusted, or deviates from the
        round angle by more than max(deviation_min_degrees,
        deviation_robust_sd x robust sd). A flag is a report only: the fov
        still gets the round angle downstream.

    A round with no trusted fov has no angle (NaN), and
    FiducialPolynomialWarp3D refuses to run on it rather than assume 0.
    finalize() aggregates whatever fragments have written their table and
    reports how many fovs were missing.

    OUTPUTS, under transformations/:

      first_plane_rotation_<fov>.csv  per fragment, one row per stack group
      rigid_walk_<fov>.csv            per fragment, with rigid_walk_confirm
      round_rotation.csv              finalize(): one row per stack group
      fov_rotation.csv                finalize(): one row per fov and group,
                                      with the deviation and the flag

    Conventions are FiducialPolynomialWarp3D's: the content at reference
    position p sits in the moving frame at c + R(theta) (p - c) + t, c the
    frame centre, theta in radians; xshift/yshift is t, the displacement of
    the frame centre, as in its transformation table. scale_ppm > 0 means
    the moving frame's content lies further from the centre than the
    reference's.

    The measurement code (filtering, cached planes, bounded correlation,
    rigid walk, z gate) is FiducialPolynomialWarp3D's own, run by an
    internal instance of it built from this task's parameters. The shared
    parameters have the same names, meanings and defaults; give them the
    same values as the registration task that uses this one.
    """

    outputGroup = 'Prepare'

    # Passed to the internal FiducialPolynomialWarp3D; their defaults are
    # whatever that class defaults to. The tile-fit options (rotation_*) are
    # this task's own.
    _MEASUREMENT_PARAMETERS = (
        'highpass_sigma', 'median_filter', 'edge_width_to_remove',
        'zero_below_percentile', 'rigid_plane_search', 'rigid_plane_step',
        'rigid_snr_ratio', 'rigid_search_bound', 'rigid_walk_bound',
        'rigid_walk_confirm', 'z_search_range', 'z_min_score',
        'z_reject_at_search_limit', 'xy_search_bound',
        'minimum_overlap_pixels', 'plane_cache_size',
        'per_z_slice_num_threads')

    _MEASURE_ON = ('stack_plane', 'fiducial_frame')

    _FRAGMENT_COLUMNS = [
        'fov', 'owner_channel', 'members', 'stack_label', 'plane_index',
        'plane_z_um', 'coarse_y', 'coarse_x', 'depth_offset_um',
        'depth_score', 'aligned_score', 'depth_ok', 'first_pass_radians',
        'first_pass_tiles_used', 'first_pass_residual_px', 'n_tiles',
        'n_tiles_usable', 'n_tiles_used', 'residual_px', 'angle_radians',
        'angle_deg', 'xshift', 'yshift', 'scale_ppm', 'trusted', 'reason']

    def __init__(self, dataSet, parameters=None, analysisName=None):
        super().__init__(dataSet, parameters, analysisName)

        defaults = FiducialPolynomialWarp3D(dataSet).parameters
        for name in self._MEASUREMENT_PARAMETERS:
            if name not in self.parameters:
                self.parameters[name] = defaults[name]
        # ---- the tile fit (step 3) ----
        # Tiles per side. 6 (341 px tiles on a 2048 frame) recovers a known
        # 0.05-0.2 deg rotation of synthetic 2048 px bead frames to within
        # 3% in one pass; 4 to within 5%.
        if 'rotation_tiles' not in self.parameters:
            self.parameters['rotation_tiles'] = 6
        # A tile counts only if its peak is inside the bounded window and its
        # snr (as FiducialPolynomialWarp3D's bounded correlation defines it)
        # reaches this.
        if 'rotation_tile_min_snr' not in self.parameters:
            self.parameters['rotation_tile_min_snr'] = 8.0
        # A fit needs at least this many usable tiles.
        if 'rotation_min_tiles' not in self.parameters:
            self.parameters['rotation_min_tiles'] = 8
        # Index of the reference bead-stack plane the angle is measured on.
        # None = z_search_range + 1, the shallowest plane whose depth search
        # stays inside the stack and the first plane FiducialPolynomialWarp3D
        # samples z on.
        if 'measure_plane' not in self.parameters:
            self.parameters['measure_plane'] = None
        # What the angle is measured on: 'stack_plane', plane measure_plane
        # of the 3D bead stack after a depth match, or 'fiducial_frame', the
        # 2D fiducial frame from its own rigid offset, with no walk and no
        # depth match (see the class docstring).
        if 'measure_on' not in self.parameters:
            self.parameters['measure_on'] = 'stack_plane'
        # Residual passes of the tile fit (step 4); 0 = the first fit only.
        if 'refine_passes' not in self.parameters:
            self.parameters['refine_passes'] = 1
        # A fov's angle beyond this is not trusted.
        if 'rotation_max_degrees' not in self.parameters:
            self.parameters['rotation_max_degrees'] = 1.0
        # finalize(): flag a fov whose angle is more than
        # max(deviation_min_degrees, deviation_robust_sd x robust sd) from
        # its round's angle.
        if 'deviation_min_degrees' not in self.parameters:
            self.parameters['deviation_min_degrees'] = 0.01
        if 'deviation_robust_sd' not in self.parameters:
            self.parameters['deviation_robust_sd'] = 4.0
        # Threads over the stacks of a fov.
        if 'stack_num_threads' not in self.parameters:
            self.parameters['stack_num_threads'] = 1

        plane = self.parameters['measure_plane']
        if plane is not None and (not isinstance(plane, (int, np.integer))
                                  or isinstance(plane, bool) or plane < 0):
            raise ValueError('measure_plane must be null or a plane index')
        passes = self.parameters['refine_passes']
        if not isinstance(passes, (int, np.integer)) \
                or isinstance(passes, bool) or passes < 0:
            raise ValueError('refine_passes must be an integer >= 0')
        if self.parameters['measure_on'] not in self._MEASURE_ON:
            raise ValueError('measure_on must be one of %s, not %r'
                             % (list(self._MEASURE_ON),
                                self.parameters['measure_on']))
        if self.parameters['measure_on'] == 'fiducial_frame' \
                and plane is not None:
            raise ValueError("measure_plane is a bead-stack plane; it does "
                             "not apply to measure_on 'fiducial_frame'")

        self._measurer = FiducialPolynomialWarp3D(
            dataSet, {name: self.parameters[name]
                      for name in self._MEASUREMENT_PARAMETERS},
            self.analysisName)

    def fragment_count(self):
        return len(self.dataSet.get_fovs())

    def get_estimated_memory(self):
        return 8192

    def get_estimated_time(self):
        return 15

    def get_dependencies(self):
        return []

    # ==================================================================
    # per fov
    # ==================================================================

    def _measure_plane(self) -> int:
        plane = self.parameters['measure_plane']
        if plane is None:
            return int(self.parameters['z_search_range']) + 1
        return int(plane)

    def _stack_groups(self, fov: int):
        """{fiducial stack: [data channels]} in data channel order, as
        FiducialPolynomialWarp3D groups them."""
        dataOrganization = self.dataSet.get_data_organization()
        groups = OrderedDict()
        for dataChannel in dataOrganization.get_data_channels():
            dataChannel = int(dataChannel)
            groups.setdefault(dataOrganization.get_fiducial3D_filename(
                dataChannel, fov), []).append(dataChannel)
        return groups

    def _stack_label(self, dataChannel: int) -> str:
        """Image type and imaging round of a channel's bead stack, for the
        tables; empty if the data organization does not say."""
        data = getattr(self.dataSet.get_data_organization(), 'data', None)
        try:
            return '%s round %s' % (
                data.loc[dataChannel, 'fiducial3DImageType'],
                data.loc[dataChannel, 'fiducial3DImagingRound'])
        except (AttributeError, KeyError, TypeError):
            return ''

    @staticmethod
    def _resample_rigid(image: np.ndarray, theta: float, tx: float,
                        ty: float) -> np.ndarray:
        """out(p) = image(c + R(theta) (p - c) + t), c the frame centre,
        zero fill: a moving plane put into the reference frame by a rigid
        transform."""
        height, width = image.shape
        cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
        c, s = np.cos(theta), np.sin(theta)
        matrix = np.float32([[c, -s, cx - c * cx + s * cy + tx],
                             [s, c, cy - s * cx - c * cy + ty]])
        return cv2.warpAffine(
            np.ascontiguousarray(image, dtype=np.float32), matrix,
            (width, height), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderValue=0)

    def _tile_fit(self, fixedImage: np.ndarray, movingImage: np.ndarray):
        """Rigid fit (translation + small rotation about the frame centre)
        to the tile displacements of movingImage against fixedImage, weighted
        by tile snr, with robust trimming; plus a similarity fit (one more
        parameter, an isotropic scale) on the kept tiles, as a diagnostic.

        Returns a dict: ok, reason, n_tiles, n_measured (both sides of the
        tile non-empty), n_usable (peak inside the window, snr high enough),
        n_used (kept by the trimming), theta, tx, ty (displacement sense:
        the content at reference p sits in movingImage at
        c + R(theta) (p - c) + t), rms_px (snr-weighted rms tile residual of
        the rigid fit) and scale_ppm (of the similarity fit)."""
        measurer = self._measurer
        n = int(self.parameters['rotation_tiles'])
        minSnr = float(self.parameters['rotation_tile_min_snr'])
        minTiles = int(self.parameters['rotation_min_tiles'])
        # the tile measurement and the robust fit are FiducialPolynomialWarp3D's
        # (shared with its affine_correction); tile positions are tile centres
        vx, vy, dx, dy, weight, measured = measurer._tile_displacements(
            fixedImage, movingImage, n, minSnr)
        result = {'ok': False, 'reason': '', 'n_tiles': n * n,
                  'n_measured': measured, 'n_usable': len(vx), 'n_used': 0,
                  'theta': np.nan, 'tx': np.nan, 'ty': np.nan,
                  'rms_px': np.nan, 'scale_ppm': np.nan}
        if len(vx) < minTiles:
            result['reason'] = ('only %d of %d tiles usable (min %d)'
                                % (len(vx), n * n, minTiles))
            return result
        k = len(vx)
        # d = t + theta * (-v_y, v_x): rows 0..k-1 are x, k..2k-1 are y
        design = np.zeros((2 * k, 3))
        design[:k, 0] = 1.0
        design[k:, 1] = 1.0
        design[:k, 2] = -vy
        design[k:, 2] = vx
        solution, keep, rms, solve = measurer._robust_tile_lstsq(
            design, np.r_[dx, dy], weight, minTiles)
        # diagnostic: d = t + theta * (-v_y, v_x) + kappa * (v_x, v_y),
        # scale = 1 + kappa
        similarity = np.zeros((2 * k, 4))
        similarity[:, :3] = design
        similarity[:k, 3] = vx
        similarity[k:, 3] = vy
        similaritySolution, _ = solve(similarity, keep)
        result.update(ok=True, theta=float(solution[2]),
                      tx=float(solution[0]), ty=float(solution[1]),
                      n_used=int(keep.sum()), rms_px=rms,
                      scale_ppm=float(similaritySolution[3] * 1e6))
        return result

    def _fiducial_frame(self, dataChannel: int, fov: int) -> np.ndarray:
        """The channel's 2D fiducial frame (DataSet.get_fiducial_image),
        filtered as the bead planes are (measure_on 'fiducial_frame')."""
        return self._measurer._filter(self.dataSet.get_fiducial_image(
            dataChannel, fov)).astype(np.float32)

    def _measure_stack(self, fov: int, members, coarseY: float,
                       coarseX: float, fixedFrame=None) -> dict:
        """Steps 2-6 of the class docstring for one stack; returns its row
        of first_plane_rotation. fixedFrame: the reference's filtered 2D
        fiducial frame (measure_on 'fiducial_frame'; read here if None)."""
        if self.parameters['measure_on'] == 'fiducial_frame':
            return self._measure_frame(fov, members, coarseY, coarseX,
                                       fixedFrame)
        measurer = self._measurer
        owner = members[0]
        zPositions = np.asarray(
            self.dataSet.get_data_organization()
            .get_fiducial3D_stack_frame_zPos(owner), dtype=float)
        planeCount = len(zPositions)
        searchRange = int(self.parameters['z_search_range'])
        plane = self._measure_plane()
        if plane - searchRange < 0 or plane + searchRange > planeCount - 1:
            raise ValueError(
                'measure_plane %d with z_search_range %d needs planes %d-%d; '
                'the bead stack of channel %d has %d'
                % (plane, searchRange, plane - searchRange,
                   plane + searchRange, owner, planeCount))
        spacing = float(np.median(np.diff(zPositions))) if planeCount > 1 \
            else 1.0
        row = dict.fromkeys(self._FRAGMENT_COLUMNS, np.nan)
        row.update(fov=fov, owner_channel=owner,
                   members=';'.join(str(c) for c in members),
                   stack_label=self._stack_label(owner), plane_index=plane,
                   plane_z_um=float(zPositions[plane]),
                   coarse_y=float(coarseY), coarse_x=float(coarseX),
                   trusted=False, reason='')
        reasons = []

        # 2. depth match
        fixedImage = measurer._fiducial_plane(0, fov, plane)

        def score(delta):
            return measurer._zncc(fixedImage, measurer._shift_image(
                measurer._fiducial_plane(owner, fov, plane + delta),
                coarseY, coarseX))

        scores = np.asarray(measurer._map_over_planes(
            score, list(range(-searchRange, searchRange + 1))), dtype=float)
        scores = np.where(np.isfinite(scores), scores, -1.0)
        best = int(np.argmax(scores))
        sub = 0.0
        if 0 < best < len(scores) - 1:
            sub = measurer._parabolic_vertex(
                scores[best - 1], scores[best], scores[best + 1])
        depthOffset = (best - searchRange + sub) * spacing
        row.update(depth_offset_um=float(depthOffset),
                   depth_score=float(scores[best]))

        # 3. tile fit on the plane at the matched depth, coarse-shifted
        movingImage = measurer._fiducial_plane_at_z(
            owner, fov, zPositions[plane] + depthOffset)
        fit, alignedScore = self._fit_rotation(
            fixedImage, movingImage, coarseY, coarseX, row, reasons)
        # FiducialPolynomialWarp3D's z sample gate, on the aligned planes
        depthOk = bool(measurer._z_sample_gate(
            np.array([depthOffset]), np.array([alignedScore]),
            searchRange * spacing)[0])
        row.update(aligned_score=float(alignedScore), depth_ok=depthOk)
        if not depthOk and fit['ok']:
            reasons.append('z gate failed (aligned score %.2f, depth offset '
                           '%+.2f um)' % (alignedScore, depthOffset))
        row.update(trusted=not reasons, reason='; '.join(reasons))
        return row

    def _measure_frame(self, fov: int, members, coarseY: float,
                       coarseX: float, fixedFrame=None) -> dict:
        """measure_on 'fiducial_frame': steps 3-6 of the class docstring on
        the 2D fiducial frames, no depth match; returns the stack's row of
        first_plane_rotation (plane_index -1; plane_z_um, depth_offset_um
        and depth_score NaN)."""
        owner = members[0]
        row = dict.fromkeys(self._FRAGMENT_COLUMNS, np.nan)
        row.update(fov=fov, owner_channel=owner,
                   members=';'.join(str(c) for c in members),
                   stack_label=self._stack_label(owner), plane_index=-1,
                   coarse_y=float(coarseY), coarse_x=float(coarseX),
                   trusted=False, reason='')
        reasons = []
        fixedImage = self._fiducial_frame(0, fov) if fixedFrame is None \
            else fixedFrame
        fit, alignedScore = self._fit_rotation(
            fixedImage, self._fiducial_frame(owner, fov), coarseY, coarseX,
            row, reasons)
        # the z sample gate without a depth: aligned_score >= z_min_score
        frameOk = bool(self._measurer._z_sample_gate(
            np.array([0.0]), np.array([alignedScore]), 0.0)[0])
        row.update(aligned_score=float(alignedScore), depth_ok=frameOk)
        if not frameOk and fit['ok']:
            reasons.append('aligned score %.2f below z_min_score %s'
                           % (alignedScore, self.parameters['z_min_score']))
        row.update(trusted=not reasons, reason='; '.join(reasons))
        return row

    def _fit_rotation(self, fixedImage: np.ndarray, movingImage: np.ndarray,
                      coarseY: float, coarseX: float, row: dict,
                      reasons: list):
        """Steps 3-6 of the class docstring: the tile fit of movingImage
        (coarse-shifted) against fixedImage, the residual passes and the
        alignment check. Fills row's fit columns and appends to reasons;
        returns (the first fit, aligned_score)."""
        measurer = self._measurer
        fit = self._tile_fit(fixedImage, measurer._shift_image(
            movingImage, coarseY, coarseX))
        row.update(first_pass_radians=fit['theta'],
                   first_pass_tiles_used=fit['n_used'],
                   first_pass_residual_px=fit['rms_px'],
                   scale_ppm=fit['scale_ppm'])
        final, alignedScore = fit, np.nan
        if not fit['ok']:
            reasons.append('first pass: ' + fit['reason'])
        else:
            # the shifted plane holds moving(q - coarse): t - coarse is the
            # displacement of the centre in the moving plane itself
            theta = fit['theta']
            tx, ty = fit['tx'] - coarseX, fit['ty'] - coarseY
            # 4. residual passes on the plane resampled by the fit so far
            for _ in range(int(self.parameters['refine_passes'])):
                residualFit = self._tile_fit(
                    fixedImage, self._resample_rigid(movingImage, theta,
                                                     tx, ty))
                if not residualFit['ok']:
                    reasons.append('residual pass: '
                                   + residualFit['reason'])
                    final = residualFit
                    break
                # content at p sits at c + R(theta) R(r) (p - c)
                #                       + R(theta) t_r + t
                rx, ry = measurer._rotate_vector(
                    (residualFit['tx'], residualFit['ty']), theta)
                final = residualFit
                theta += residualFit['theta']
                tx, ty = tx + rx, ty + ry
            row.update(angle_radians=theta, angle_deg=float(np.degrees(theta)),
                       xshift=float(tx), yshift=float(ty))
            # 6. how well the final rigid fit aligns the two planes
            alignedScore = measurer._zncc(
                fixedImage, self._resample_rigid(movingImage, theta, tx, ty))
            if abs(np.degrees(theta)) > float(
                    self.parameters['rotation_max_degrees']):
                reasons.append('angle %.3f deg beyond rotation_max_degrees'
                               % np.degrees(theta))
        row.update(n_tiles=final['n_tiles'], n_tiles_usable=final['n_usable'],
                   n_tiles_used=final['n_used'], residual_px=final['rms_px'])
        return fit, alignedScore

    def _run_analysis(self, fragmentIndex: int):
        fov = list(self.dataSet.get_fovs())[fragmentIndex]
        measurer = self._measurer
        referenceStack = self.dataSet.get_data_organization()\
            .get_fiducial3D_filename(0, fov)
        items = [(key, members) for key, members
                 in self._stack_groups(fov).items() if key != referenceStack]
        owners = [members[0] for _, members in items]
        onFrame = self.parameters['measure_on'] == 'fiducial_frame'
        try:
            # 1. coarse shift of every non-reference stack (unrotated
            # frames): the rigid offset with the walk, or on the 2D frame
            # its own offset, no walk (f1 of the class docstring)
            coarse = dict(zip(owners, measurer._measure_rigid_offsets(
                fov, dataChannels=owners, walk=not onFrame)))
            walkRecords = measurer._rigidWalkRecords.pop(fov, None)
            fixedFrame = self._fiducial_frame(0, fov) if onFrame else None

            def solve(item):
                _, members = item
                return self._measure_stack(fov, members, *coarse[members[0]],
                                           fixedFrame=fixedFrame)

            threads = max(1, int(self.parameters['stack_num_threads']))
            if threads > 1 and len(items) > 1:
                with ThreadPoolExecutor(
                        max_workers=min(threads, len(items))) as pool:
                    rows = list(pool.map(solve, items))
            else:
                rows = [solve(item) for item in items]
        finally:
            measurer._planeCache.clear()
            measurer._fftCache.clear()

        for row in rows:
            if onFrame:
                where = ('2D fiducial frame (aligned %.2f)'
                         % row['aligned_score'])
            else:
                where = 'depth %+.2f um (score %.2f, aligned %.2f)' % (
                    row['depth_offset_um'], row['depth_score'],
                    row['aligned_score'])
            print('fov %d stack %d (%s): angle %.4f deg (first pass %.4f), '
                  '%s, %d/%d tiles, '
                  'residual %.3f px, scale %+.0f ppm%s'
                  % (fov, row['owner_channel'], row['stack_label'],
                     np.degrees(row['angle_radians']),
                     np.degrees(row['first_pass_radians']),
                     where,
                     row['n_tiles_used'], row['n_tiles'], row['residual_px'],
                     row['scale_ppm'],
                     '' if row['trusted']
                     else '  *** NOT TRUSTED: %s ***' % row['reason']),
                  flush=True)
        self.dataSet.save_dataframe_to_csv(
            pd.DataFrame(rows, columns=self._FRAGMENT_COLUMNS),
            'first_plane_rotation', self.get_analysis_name(),
            resultIndex=fov, subdirectory='transformations', index=False)
        if walkRecords is not None:
            self.dataSet.save_dataframe_to_csv(
                pd.DataFrame(walkRecords, columns=[
                    'fov', 'dataChannel', 'branch', 'rigid_y', 'rigid_x',
                    'snr', 'plane', 'y_2d', 'x_2d', 'snr_2d', 'y_first',
                    'x_first', 'snr_first', 'confirm_plane', 'y_confirm',
                    'x_confirm', 'snr_confirm']),
                'rigid_walk', self.get_analysis_name(), resultIndex=fov,
                subdirectory='transformations', index=False)

    # ==================================================================
    # across fovs
    # ==================================================================

    @staticmethod
    def _text(value) -> str:
        """A text cell read back from csv: NaN (an empty string) -> ''."""
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return ''
        return str(value)

    @staticmethod
    def _is_true(value) -> bool:
        return str(value) == 'True'

    def finalize(self) -> None:
        """The round angle of every stack group and the per-fov flags (see
        the class docstring). Idempotent: it only reads the fragments'
        tables and rewrites round_rotation and fov_rotation from them."""
        fovs = list(self.dataSet.get_fovs())
        tables, missing = [], []
        for fov in fovs:
            try:
                tables.append(self.get_first_plane_rotation(fov))
            except FileNotFoundError:
                missing.append(fov)
        if not tables:
            print('%s: no first_plane_rotation tables, nothing to aggregate'
                  % self.get_analysis_name(), flush=True)
            return
        if missing:
            print('%s: WARNING %d of %d fovs have no first_plane_rotation '
                  'table and are left out: %s'
                  % (self.get_analysis_name(), len(missing), len(fovs),
                     ' '.join(str(f) for f in missing)), flush=True)
        measured = pd.concat(tables, ignore_index=True)
        minDeviation = np.radians(float(
            self.parameters['deviation_min_degrees']))
        sdFactor = float(self.parameters['deviation_robust_sd'])

        firstFov = int(measured.fov.iloc[0])
        referenceStack = self.dataSet.get_data_organization()\
            .get_fiducial3D_filename(0, firstFov)
        referenceMembers = self._stack_groups(firstFov)[referenceStack]
        roundRows = [dict(
            owner_channel=referenceMembers[0],
            members=';'.join(str(c) for c in referenceMembers),
            stack_label=self._stack_label(referenceMembers[0]),
            source='reference', angle_radians=0.0, angle_deg=0.0, n_fovs=0,
            n_measured=0, n_untrusted=0, n_flagged=0, robust_sd_deg=np.nan,
            se_deg=np.nan, deviation_threshold_deg=np.nan,
            plane_index=np.nan, plane_z_um=np.nan, median_residual_px=np.nan,
            median_scale_ppm=np.nan, n_fovs_missing=len(missing))]
        fovRows = []
        for owner, group in measured.groupby('owner_channel', sort=True):
            group = group.sort_values('fov')
            trusted = np.array([self._is_true(v) for v in group.trusted])
            angles = group.angle_radians.to_numpy(float)[trusted]
            count = len(angles)
            if count:
                roundAngle = float(np.median(angles))
                robustSd = float(1.4826 * np.median(
                    np.abs(angles - roundAngle)))
                standardError = 1.2533 * robustSd / np.sqrt(count)
                threshold = max(minDeviation, sdFactor * robustSd)
            else:
                roundAngle = robustSd = standardError = np.nan
                threshold = minDeviation
            memberSets = sorted(set(group.members.astype(str)))
            if len(memberSets) > 1:
                print('%s: WARNING stack %d has different members in '
                      'different fovs: %s' % (self.get_analysis_name(), owner,
                                              memberSets), flush=True)
            flagged = 0
            for row, isTrusted in zip(group.itertuples(), trusted):
                deviation = float(row.angle_radians) - roundAngle
                deviating = bool(isTrusted and np.isfinite(deviation)
                                 and abs(deviation) > threshold)
                if not isTrusted:
                    reason = 'untrusted: %s' % self._text(row.reason)
                elif deviating:
                    reason = ('deviates %+.4f deg from the round angle '
                              '(threshold %.4f deg)'
                              % (np.degrees(deviation),
                                 np.degrees(threshold)))
                else:
                    reason = ''
                flagged += int(bool(reason))
                fovRows.append(dict(
                    fov=int(row.fov), owner_channel=int(owner),
                    members=str(row.members),
                    stack_label=self._text(row.stack_label),
                    angle_radians=float(row.angle_radians),
                    angle_deg=float(np.degrees(row.angle_radians)),
                    trusted=bool(isTrusted),
                    round_angle_radians=roundAngle,
                    deviation_deg=float(np.degrees(deviation)),
                    deviation_threshold_deg=float(np.degrees(threshold)),
                    deviating=deviating, flagged=bool(reason),
                    flag_reason=reason,
                    residual_px=float(row.residual_px),
                    n_tiles_used=row.n_tiles_used,
                    scale_ppm=float(row.scale_ppm),
                    depth_offset_um=float(row.depth_offset_um)))
            roundRows.append(dict(
                owner_channel=int(owner), members=memberSets[0],
                stack_label=self._text(group['stack_label'].iloc[0]),
                source='measured',
                angle_radians=roundAngle,
                angle_deg=float(np.degrees(roundAngle)), n_fovs=count,
                n_measured=len(group), n_untrusted=int((~trusted).sum()),
                n_flagged=flagged, robust_sd_deg=float(np.degrees(robustSd)),
                se_deg=float(np.degrees(standardError)),
                deviation_threshold_deg=float(np.degrees(threshold)),
                plane_index=int(group.plane_index.iloc[0]),
                plane_z_um=float(group.plane_z_um.iloc[0]),
                median_residual_px=float(np.median(
                    group.residual_px.to_numpy(float)[trusted]))
                if count else np.nan,
                median_scale_ppm=float(np.median(
                    group.scale_ppm.to_numpy(float)[trusted]))
                if count else np.nan,
                n_fovs_missing=len(missing)))

        roundTable = pd.DataFrame(roundRows)
        fovTable = pd.DataFrame(fovRows)
        self.dataSet.save_dataframe_to_csv(
            roundTable, 'round_rotation', self.get_analysis_name(),
            subdirectory='transformations', index=False)
        self.dataSet.save_dataframe_to_csv(
            fovTable, 'fov_rotation', self.get_analysis_name(),
            subdirectory='transformations', index=False)
        print('%s: round angles from %d fovs' % (
            self.get_analysis_name(), len(tables)), flush=True)
        print(roundTable[['owner_channel', 'stack_label', 'source', 'angle_deg',
                          'n_fovs', 'n_measured', 'robust_sd_deg', 'se_deg',
                          'n_flagged']].to_string(index=False), flush=True)
        flaggedRows = fovTable[fovTable.flagged]
        if len(flaggedRows):
            print('flagged (fov, stack: reason):', flush=True)
            for row in flaggedRows.itertuples():
                print('  fov %d stack %d: %s' % (row.fov, row.owner_channel,
                                                 row.flag_reason), flush=True)

    # ==================================================================
    # getters
    # ==================================================================

    def _load(self, name: str, fov: int = None) -> pd.DataFrame:
        try:
            return self.dataSet.load_dataframe_from_csv(
                name, self, resultIndex=fov, subdirectory='transformations',
                float_precision='round_trip')
        except FileNotFoundError:
            if fov is not None:
                raise
            raise FileNotFoundError(
                '%s: no %s table yet; run `merlin -t %s --check-done` once '
                'every fragment is done' % (self.get_analysis_name(), name,
                                            self.get_analysis_name()))

    def get_first_plane_rotation(self, fov: int) -> pd.DataFrame:
        """One fragment's measurements, one row per non-reference stack."""
        return self._load('first_plane_rotation', fov)

    def get_round_rotation(self) -> pd.DataFrame:
        """finalize()'s round table, one row per stack group."""
        return self._load('round_rotation')

    def get_fov_rotation(self) -> pd.DataFrame:
        """finalize()'s per-fov table, with the deviation flags."""
        return self._load('fov_rotation')

    def get_round_angles(self) -> dict:
        """{data channel: its round's angle in radians}, for every channel
        of every group (0 on the reference stack, NaN for a round without a
        trusted fov)."""
        angles = {}
        for row in self.get_round_rotation().itertuples():
            for member in str(row.members).split(';'):
                angles[int(member)] = float(row.angle_radians)
        return angles

    def get_round_angle(self, dataChannel: int) -> float:
        """The angle, in radians, of dataChannel's round. Raises if its
        round has no angle."""
        angles = self.get_round_angles()
        if int(dataChannel) not in angles:
            raise KeyError('%s: data channel %d is in no stack group'
                           % (self.get_analysis_name(), dataChannel))
        angle = angles[int(dataChannel)]
        if not np.isfinite(angle):
            raise ValueError('%s: the round of data channel %d has no '
                             'trusted fov, so no angle'
                             % (self.get_analysis_name(), dataChannel))
        return angle

    def get_fov_verdicts(self, fov: int) -> dict:
        """{data channel: (this fov's own angle in radians, NaN if
        untrusted; flagged; flag reason)} for the non-reference stacks of
        one fov."""
        table = self.get_fov_rotation()
        verdicts = {}
        for row in table[table.fov == fov].itertuples():
            own = float(row.angle_radians) if self._is_true(row.trusted) \
                else np.nan
            for member in str(row.members).split(';'):
                verdicts[int(member)] = (own, self._is_true(row.flagged),
                                         self._text(row.flag_reason))
        return verdicts
