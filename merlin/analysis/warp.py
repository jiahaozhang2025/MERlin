from typing import List
from typing import Union
import importlib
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
from skimage import morphology
import cv2

from merlin.core import analysistask
from merlin.util import aberration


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
    extrapolated through depth. FiducialDepthWarp3D measures every plane
    and fits a polynomial instead, and reduces to this one at order 1 with the
    intercept forced through zero.
    """

    default_fragment_batch_size = 4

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

    def _register_fiducial_frames(self, fov, dataChannels):
        """Register each distinct 2D fiducial frame once within this FOV."""
        from scipy.fft import fftn

        org = self.dataSet.get_data_organization()

        def frame_key(ch):
            # Same file can hold several fiducial planes. Use the same
            # identity as MERFISHDataSet.get_fiducial_image.
            return (org.get_fiducial_filename(ch, fov),
                    org.get_fiducial_frame_index(ch))

        def spectrum(ch):
            return fftn(self._filter(self.dataSet.get_fiducial_image(ch, fov)))

        ref_key = frame_key(0)
        fixed = spectrum(0)
        by_frame = {}
        results = []
        for ch in dataChannels:
            key = frame_key(ch)
            if key not in by_frame:
                moving = fixed if key == ref_key else spectrum(ch)
                by_frame[key] = registration.phase_cross_correlation(
                    fixed, moving, space='fourier', upsample_factor=100)
                # Keep only the small result, not an FFT per frame.
                del moving
            results.append(by_frame[key])
        return results

    def _find_2D_offsets(self, fov: int):
        """The per-round xy offset from the 2D coverglass fiducial frame.

        Returns (y, x) shifts, i.e. what has to be added to the moving image to
        bring it onto the reference.
        """
        dataChannels = list(
            self.dataSet.get_data_organization().get_data_channels())
        window = self.parameters.get('search_window_px')
        # Window centers can differ even for channels sharing a frame.
        if not window and not self.parameters['register_3d']:
            results = self._register_fiducial_frames(fov, dataChannels)
            self._windowInfo = [
                {'global_shift_y': float(shift[0]),
                 'global_shift_x': float(shift[1]), 'windowed': False}
                for shift, _, _ in results]
            return dataChannels, results

        fixedImage = self._filter(self.dataSet.get_fiducial_image(0, fov))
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
                    from merlin.util.registration import windowed_phase_cross_correlation
                    result = windowed_phase_cross_correlation(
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


# The depth registration is in merlin.analysis.depth (on the depthwarp
# package). Analysis files and the task.json of analyses run before the move
# name these classes in this module ("module": "merlin.analysis.warp"), so
# they are found here too; imported on first use, since depth.py builds on
# FiducialCorrelationWarp above.
_MOVED_TO_DEPTH = ('FiducialDepthWarp3D', 'FiducialPolynomialWarp3D',
                   'FiducialRoundRotation', 'FieldTransform')


def __getattr__(name):
    if name in _MOVED_TO_DEPTH:
        return getattr(importlib.import_module('merlin.analysis.depth'), name)
    raise AttributeError('module %r has no attribute %r' % (__name__, name))
