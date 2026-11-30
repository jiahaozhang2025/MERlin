"""MERlin's side of the depth registration, for the tasks in
merlin.analysis.depth (FiducialDepthWarp3D, FiducialRoundRotation).

The computations are the depthwarp package's; this module holds what ties
them to a MERlin dataset and its tables:

- which depth curve each step uses, from the task's options (depth_fit_of,
  curve_for, depth_domain);
- the fiducial bead planes, filtered, turned back by a round angle and
  cached (FiducialPlanes);
- the per-fov tables: polynomial_coefficients and transformation_table
  (coefficient_table, transformation_table), the measurements QC table
  (measurement_frames), the status rows and the column lists of
  z_fit_status, rotation_status, affine_fit_status / affine_samples,
  bspline_fit_status / bspline_samples, rigid_walk and fit_quality_flags.
"""

import threading

import numpy as np
import pandas as pd

from depthwarp import affinedepth, bsplinedepth
from depthwarp.affine import ELEMENTS as AFFINE_ELEMENTS
from depthwarp.polynomialcurve import PolynomialCurve
from depthwarp.splinecurve import SplineCurve
from depthwarp.endhold import ClampEndHold, StraightEndHold
from depthwarp.resample import rotate_about_center


# ======================================================================
# which depth curve each step uses
# ======================================================================

# Every curve in depth has a kind: 'z' (z offset), 'xy' (xy shift),
# 'affine' (the linear part's elements) or 'bspline' (the frame B-spline's
# coefficients). Each kind is a polynomial (depthwarp.polynomialcurve) or a
# penalized spline (depthwarp.splinecurve) by its <kind>_depth_fit option,
# else by depth_fit; xy_end_hold and bspline_end_hold hold it beyond its
# samples (depthwarp.endhold).
CURVE_KINDS = ('z', 'xy', 'affine', 'bspline')
ORDER_PARAMETERS = {'z': 'z_polynomial_order',
                    'xy': 'xy_polynomial_order',
                    'affine': 'affine_polynomial_order',
                    'bspline': 'bspline_polynomial_order'}


def depth_fit_of(parameters: dict, kind: str) -> str:
    """The curve type of one kind of depth curve.

    Args:
        parameters: the task's parameters.
        kind: one of CURVE_KINDS.
    Returns:
        'polynomial' or 'pspline': the kind's <kind>_depth_fit option, else
        depth_fit.
    """
    if kind not in CURVE_KINDS:
        raise ValueError('unknown depth curve kind %r' % (kind,))
    value = parameters.get('%s_depth_fit' % kind)
    return parameters['depth_fit'] if value is None else value


def depth_domain(dataSet):
    """The depth range the spline curves cover.

    Args:
        dataSet: the dataset.
    Returns:
        (lo, hi): every depth a curve is evaluated at, the image planes and
        every channel's fiducial planes.
    """
    organization = dataSet.get_data_organization()
    depths = [np.asarray(dataSet.get_z_positions(), dtype=float)]
    for dataChannel in organization.get_data_channels():
        depths.append(np.asarray(
            organization.get_fiducial3D_stack_frame_zPos(dataChannel),
            dtype=float))
    depths = np.concatenate(depths)
    lo, hi = float(depths.min()), float(depths.max())
    if hi <= lo:
        hi = lo + 1.0
    return lo, hi


def curve_for(parameters: dict, kind: str, domain, order=None):
    """The depth curve of one kind, as the options choose it.

    Args:
        parameters: the task's parameters: depth_fit and <kind>_depth_fit
            pick the type; *_polynomial_order, depth_spline_intervals,
            depth_spline_gcv_gamma, robust_trim_iterations and
            robust_trim_sigma set it up; xy_end_hold and bspline_end_hold
            hold it.
        kind: one of CURVE_KINDS.
        domain: (lo, hi) for a spline, or a function returning it.
        order: the polynomial's order (None: the kind's
            *_polynomial_order).
    Returns:
        a PolynomialCurve or SplineCurve; xy polynomials in a
        StraightEndHold with xy_end_hold, the frame B-spline's curves in a
        ClampEndHold with bspline_end_hold.
    """
    spline = depth_fit_of(parameters, kind) == 'pspline'
    if spline:
        curve = SplineCurve(domain, parameters['depth_spline_intervals'],
                            parameters.get('depth_spline_gcv_gamma'),
                            parameters.get('robust_trim_iterations'),
                            parameters.get('robust_trim_sigma'))
    else:
        if order is None:
            order = parameters.get(ORDER_PARAMETERS[kind])
        curve = PolynomialCurve(order,
                                parameters.get('robust_trim_iterations'),
                                parameters.get('robust_trim_sigma'))
    if kind == 'xy' and parameters.get('xy_end_hold') and not spline:
        # xy_end_hold: polynomial xy curves, straight beyond the samples
        # their fit kept
        return StraightEndHold(curve)
    if kind == 'bspline' and parameters.get('bspline_end_hold'):
        # bspline_end_hold: the field's coefficient curves (spline or
        # polynomial), constant beyond the stack's good field samples
        return ClampEndHold(curve)
    return curve


# ======================================================================
# the fiducial bead planes
# ======================================================================

class FiducialPlanes:

    """Filtered planes of a dataset's 3D fiducial bead stacks, read a frame
    at a time and cached.

    A stack is read a frame at a time rather than through
    get_fiducial3D_stack: a 399 plane stack is 3.3 GB as uint16 and twice
    that once filtered, and only a handful of planes are live at once.
    rotation is {(fov, dataChannel): angle} the moving planes are turned
    back by while they are measured (rotation_task); empty otherwise.
    """

    def __init__(self, dataSet, filterImage, cacheSize):
        """
        Args:
            dataSet: the dataset.
            filterImage: raw frame -> filtered frame.
            cacheSize: a function giving the number of planes (and of plane
                transforms) kept before the cache is emptied.
        """
        self.dataSet = dataSet
        self.filterImage = filterImage
        self.cacheSize = cacheSize
        self.rotation = {}
        self.planeCache = {}
        self._planeLock = threading.Lock()
        # rfft2 of the FIXED plane, which is channel 0 and therefore
        # identical for every data channel at a given plane index. Without
        # this it is recomputed once per channel per sampled plane -- many
        # redundant full-frame transforms per fov.
        self.fftCache = {}
        self._fftLock = threading.Lock()

    def plane(self, dataChannel: int, fov: int,
              planeIndex: int) -> np.ndarray:
        """One plane of a channel's 3D fiducial stack.

        Args:
            dataChannel: the data channel.
            fov: the fov.
            planeIndex: the plane, clipped into the stack.
        Returns:
            the filtered plane, float32, turned back by the channel's
            rotation; cached.
        """
        theta = self.rotation.get((fov, dataChannel), 0.0)
        key = (dataChannel, fov, planeIndex, theta)
        cached = self.planeCache.get(key)
        if cached is not None:
            return cached

        dataOrganization = self.dataSet.get_data_organization()
        frameIndices = dataOrganization.get_fiducial3D_stack_frame_indices(
            dataChannel)
        planeIndex = int(np.clip(planeIndex, 0, len(frameIndices) - 1))
        key = (dataChannel, fov, planeIndex, theta)
        cached = self.planeCache.get(key)
        if cached is not None:
            return cached

        rawPlane = self.dataSet.load_image(
            dataOrganization.get_fiducial3D_filename(dataChannel, fov),
            frameIndices[planeIndex])
        filtered = self.filterImage(rawPlane).astype(np.float32)
        if theta != 0.0:
            filtered = rotate_about_center(filtered, theta)
        # Filtering happens outside the lock, so two threads may occasionally
        # compute the same plane; that is wasted work, not a wrong answer.
        # The lock only covers the eviction check, which is the part that is
        # not atomic. plane_cache_size may need raising when threading: many
        # more planes are in flight at once.
        with self._planeLock:
            if len(self.planeCache) >= self.cacheSize():
                self.planeCache.clear()
            self.planeCache[key] = filtered
        return filtered

    def plane_at_z(self, dataChannel: int, fov: int,
                   zPosition: float) -> np.ndarray:
        """A channel's fiducial plane at an arbitrary depth.

        Args:
            dataChannel: the data channel.
            fov: the fov.
            zPosition: the depth.
        Returns:
            the plane linearly interpolated between the two bracketing
            planes.
        """
        zPositions = np.asarray(
            self.dataSet.get_data_organization()
            .get_fiducial3D_stack_frame_zPos(dataChannel), dtype=float)
        planeCount = len(zPositions)
        fractionalIndex = np.interp(zPosition, zPositions,
                                    np.arange(planeCount, dtype=float))
        lowerIndex = int(np.clip(np.floor(fractionalIndex), 0,
                                 planeCount - 2))
        weight = float(fractionalIndex - lowerIndex)
        if weight <= 1e-9:
            return self.plane(dataChannel, fov, lowerIndex)
        return ((1.0 - weight) * self.plane(dataChannel, fov, lowerIndex)
                + weight * self.plane(dataChannel, fov, lowerIndex + 1))

    def fixed_fft(self, fixedImage: np.ndarray, fixedKey):
        """The rfft2 of a reference plane, cached: exactly the same
        transform, computed once instead of once per channel.

        Args:
            fixedImage: the reference plane.
            fixedKey: its cache key (None: not cached).
        Returns:
            np.fft.rfft2(fixedImage).
        """
        if fixedKey is None:
            return np.fft.rfft2(fixedImage)
        cached = self.fftCache.get(fixedKey)
        if cached is not None:
            return cached
        transformed = np.fft.rfft2(fixedImage)
        with self._fftLock:
            if len(self.fftCache) >= self.cacheSize():
                self.fftCache.clear()
            self.fftCache[fixedKey] = transformed
        return transformed

    def clear(self) -> None:
        """Empty both caches."""
        self.planeCache.clear()
        self.fftCache.clear()


# ======================================================================
# per-fov tables
# ======================================================================

WALK_COLUMNS = ['fov', 'dataChannel', 'branch', 'rigid_y', 'rigid_x', 'snr',
                'plane', 'y_2d', 'x_2d', 'snr_2d', 'y_first', 'x_first',
                'snr_first', 'confirm_plane', 'y_confirm', 'x_confirm',
                'snr_confirm']
FLAG_COLUMNS = ['fov', 'dataChannel', 'z_residual_um', 'y_residual_px',
                'x_residual_px', 'fraction_kept', 'reasons']
AFFINE_STATUS_COLUMNS = [
    'fov', 'dataChannel', 'owner_channel', 'n_samples', 'n_good', 'fitted',
    'source', 'reason', 'order', 'z_min_good_um', 'z_max_good_um',
    'kept_fraction', 'residual_ppm', 'max_corner_px']
BSPLINE_STATUS_COLUMNS = [
    'fov', 'dataChannel', 'owner_channel', 'n_samples', 'n_good', 'fitted',
    'source', 'reason', 'depth_fit', 'z_min_good_um', 'z_max_good_um',
    'kept_fraction', 'residual_px', 'max_border_px']


def flag(fov, dataChannel, reasons, zResidual=np.nan, yResidual=np.nan,
         xResidual=np.nan, fractionKept=np.nan) -> dict:
    """One fit_quality_flags row.

    Args:
        fov, dataChannel: the stack.
        reasons: why it is flagged.
        zResidual, yResidual, xResidual, fractionKept: the fit's QC, NaN
            where it does not apply.
    """
    return {'fov': fov, 'dataChannel': dataChannel,
            'z_residual_um': zResidual, 'y_residual_px': yResidual,
            'x_residual_px': xResidual, 'fraction_kept': fractionKept,
            'reasons': reasons}


def walk_flags(fov, walkRecords) -> list:
    """fit_quality_flags rows for the rigid walks worth a look.

    Args:
        fov: the fov.
        walkRecords: the rigid walk's records of its channels.
    Returns:
        one row per walk whose far first plane overruled the 2D answer
        (confirmed) or was thrown away as a ghost (rejected).
    """
    flags = []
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
        flags.append(flag(fov, record['dataChannel'], reason % (values + (
            record['confirm_plane'], record['y_confirm'],
            record['x_confirm']))))
    return flags


def z_status_columns(parameters: dict) -> list:
    """The columns of z_fit_status.

    Args:
        parameters: the task's parameters (xy_reject_zero_lock,
            xy_zero_lock_keep_px and z_xy_refine add columns).
    """
    columns = ['fov', 'dataChannel', 'owner_channel', 'n_samples',
               'n_good', 'n_gated_out', 'fitted', 'source']
    if parameters['xy_reject_zero_lock']:
        columns += ['n_xy_samples', 'n_xy_zero_lock', 'xy_rigid_fallback']
        if float(parameters['xy_zero_lock_keep_px']) > 0:
            columns += ['n_xy_zero_lock_kept']
    if parameters['z_xy_refine']:
        columns += ['n_good_first', 'fitted_first', 'z_refined',
                    'refine_max_shift_px']
        if parameters['xy_reject_zero_lock']:
            columns += ['n_xy_zero_lock_first']
    return columns


def rotation_status_columns(parameters: dict) -> list:
    """The columns of rotation_status.

    Args:
        parameters: the task's parameters (z_xy_refine adds columns).
    """
    columns = ['fov', 'dataChannel', 'owner_channel', 'rotation_radians',
               'measured_radians', 'first_pass_radians', 'spread_radians',
               'n_planes', 'n_sampled', 'trusted', 'reason', 'source']
    if parameters['z_xy_refine']:
        columns += ['unrefined_radians', 'unrefined_trusted']
    return columns


def affine_sample_columns() -> list:
    """The columns of affine_samples."""
    return (['fov', 'dataChannel', 'zPos', 'plane_index', 'ok', 'reason',
             'n_measured', 'n_usable', 'n_used', 'spread_px', 'rms_px']
            + ['d' + n for n in AFFINE_ELEMENTS]
            + ['fit_d' + n for n in AFFINE_ELEMENTS]
            + ['kept_d' + n for n in AFFINE_ELEMENTS]
            + ['first_d' + n for n in AFFINE_ELEMENTS]
            + ['frame_shift_y', 'frame_shift_x', 'tile_shift_y',
               'tile_shift_x', 'centroid_y', 'centroid_x',
               'centre_shift_y', 'centre_shift_x'])


def bspline_sample_columns(count: int) -> list:
    """The columns of bspline_samples.

    Args:
        count: coefficients per component of the field.
    """
    return (['fov', 'dataChannel', 'zPos', 'plane_index', 'ok', 'reason',
             'n_measured', 'n_usable', 'n_used', 'spread_px', 'rms_px',
             'edf', 'kept_fraction', 'frame_shift_y', 'frame_shift_x',
             'tile_shift_y', 'tile_shift_x', 'centroid_y', 'centroid_x',
             'centre_shift_y', 'centre_shift_x']
            + ['gx_%d' % k for k in range(count)]
            + ['gy_%d' % k for k in range(count)])


def owner_rows(stackMembers, rowOf) -> list:
    """Status rows of the channels that share fiducial stacks.

    Channels sharing a fiducial stack share its fit, so they share its
    status.

    Args:
        stackMembers: {stack: [(dataChannel, ...), ...]}.
        rowOf: {dataChannel: row} for the first member of each stack.
    Returns:
        one row per member of every stack: the stack's row with that
        member's dataChannel, and owner_channel naming the channel actually
        measured.
    """
    rows = []
    for key, members in stackMembers.items():
        owner = members[0][0]
        for dataChannel, *_ in members:
            rows.append(dict(rowOf[owner], dataChannel=dataChannel,
                             owner_channel=owner))
    return rows


def round_status_row(fov: int, dataChannel: int, angle: float,
                     onReference: bool, verdicts, zXyRefine) -> dict:
    """One rotation_status row under rotation_task.

    Args:
        fov, dataChannel: the stack.
        angle: its round's angle.
        onReference: whether it is on the reference stack.
        verdicts: {dataChannel: (own angle, flagged, reason)}, the rotation
            task's verdict on this fov's own first-plane angle.
        zXyRefine: the task's z_xy_refine (adds the unrefined columns).
    """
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
    if zXyRefine:
        row.update(unrefined_radians=angle,
                   unrefined_trusted=row['trusted'])
    return row


def affine_status_row(fov: int, dataChannel: int, info: dict, order: int,
                      curve, zPositions, width: int, height: int) -> dict:
    """One affine_fit_status row.

    Args:
        fov, dataChannel: the stack.
        info: depthwarp.affinedepth.fit_affine_depth's result (or the
            unmeasured stack's).
        order: the task's affine_polynomial_order.
        curve, zPositions, width, height: as in
            depthwarp.affinedepth.affine_fit_summary.
    """
    row = {'fov': fov, 'dataChannel': dataChannel,
           'n_samples': info['n_samples'], 'n_good': info['n_good'],
           'fitted': bool(info['fitted']), 'source': info['source'],
           'reason': info['reason'], 'order': int(order),
           'z_min_good_um': np.nan, 'z_max_good_um': np.nan,
           'kept_fraction': np.nan, 'residual_ppm': np.nan,
           'max_corner_px': 0.0}
    row.update(affinedepth.affine_fit_summary(info, curve, zPositions,
                                              width, height))
    return row


def bspline_status_row(fov: int, dataChannel: int, info: dict,
                       depthFit: str, curve, zPositions, intervals: int,
                       width: int, height: int) -> dict:
    """One bspline_fit_status row.

    Args:
        fov, dataChannel: the stack.
        info: depthwarp.bsplinedepth.fit_bspline_depth's result (or the
            unmeasured stack's).
        depthFit: the curve type of the field's depth curves.
        curve, zPositions, intervals, width, height: as in
            depthwarp.bsplinedepth.bspline_fit_summary.
    """
    row = {'fov': fov, 'dataChannel': dataChannel,
           'n_samples': info['n_samples'], 'n_good': info['n_good'],
           'fitted': bool(info['fitted']), 'source': info['source'],
           'reason': info['reason'], 'depth_fit': depthFit,
           'z_min_good_um': np.nan, 'z_max_good_um': np.nan,
           'kept_fraction': np.nan, 'residual_px': np.nan,
           'max_border_px': 0.0}
    row.update(bsplinedepth.bspline_fit_summary(info, curve, zPositions,
                                                intervals, width, height))
    return row


def measurement_frames(dataChannel: int, zCurve, xyCurve, zSamples, firstZ,
                       xySamples, xyFits, zeroLock=None,
                       lockKept=None) -> list:
    """One stack's rows of the measurements QC table.

    Args:
        dataChannel: the stack's channel.
        zCurve, xyCurve: the z and xy curve types.
        zSamples: (z, offset, score, kept, coefficients) of the z samples.
        firstZ: the same for z_xy_refine's first pass, or None.
        xySamples: (z, y, x, snr, onEdge) of the xy samples.
        xyFits: (yCoefficients, yKept, xCoefficients, xKept).
        zeroLock: xy_reject_zero_lock: the xy samples dropped as zero-shift
            locks (adds zero_lock, false on the z rows); None without.
        lockKept: xy_zero_lock_keep_px: the flagged samples kept (adds
            zero_lock_kept); None without.
    Returns:
        one frame per stage: 'z' (the z samples and their fit), 'z_first'
        (z_xy_refine's first pass), 'y' and 'x' (the xy samples and their
        fits).
    """
    zZ, zOffset, zScore, zKept, zCoefficients = zSamples
    xyZ, xyY, xyX, xySnr, xyEdge = xySamples
    yCoefficients, yKept, xCoefficients, xKept = xyFits
    measurements = [pd.DataFrame({
        'dataChannel': dataChannel, 'stage': 'z',
        'zPos': zZ, 'measured': zOffset,
        'fitted': zCurve.evaluate(zCoefficients, zZ),
        'score': zScore, 'kept': zKept,
        'on_edge': False})]
    if firstZ is not None:
        # z_xy_refine: the first pass's z samples (at the rigid offset) and
        # the fit they gave, for comparison
        fZ, fOffset, fScore, fKept, fCoefficients = firstZ
        measurements.append(pd.DataFrame({
            'dataChannel': dataChannel, 'stage': 'z_first',
            'zPos': fZ, 'measured': fOffset,
            'fitted': zCurve.evaluate(fCoefficients, fZ),
            'score': fScore, 'kept': fKept, 'on_edge': False}))
    measurements.append(pd.DataFrame({
        'dataChannel': dataChannel, 'stage': 'y',
        'zPos': xyZ, 'measured': xyY,
        'fitted': xyCurve.evaluate(yCoefficients, xyZ),
        'score': xySnr, 'kept': yKept, 'on_edge': xyEdge}))
    measurements.append(pd.DataFrame({
        'dataChannel': dataChannel, 'stage': 'x',
        'zPos': xyZ, 'measured': xyX,
        'fitted': xyCurve.evaluate(xCoefficients, xyZ),
        'score': xySnr, 'kept': xKept, 'on_edge': xyEdge}))
    if zeroLock is not None:
        for frame in measurements[:-2]:
            frame['zero_lock'] = False
        measurements[-2]['zero_lock'] = zeroLock
        measurements[-1]['zero_lock'] = zeroLock
        if lockKept is not None:
            for frame in measurements[:-2]:
                frame['zero_lock_kept'] = False
            measurements[-2]['zero_lock_kept'] = lockKept
            measurements[-1]['zero_lock_kept'] = lockKept
    return measurements


def coefficient_table(coefficients: dict, dataChannels, curves: dict,
                      rotation: bool) -> pd.DataFrame:
    """The polynomial_coefficients table.

    Args:
        coefficients: {dataChannel: entry}, each entry the channel's rigid
            offset, curves and, with rotation, its round angle (theta).
        dataChannels: the data channels, in table order.
        curves: the curve type of each kind (curve_for); 'affine' and
            'bspline' None without a linear part or a frame field.
        rotation: whether there is a round angle (rotation_task).
    Returns:
        one row per data channel: its rigid offset, round angle and the
        columns of every curve: z, y and x, and the linear part's or the
        frame field's curves.
    """
    rows = []
    for dataChannel in dataChannels:
        entry = coefficients[dataChannel]
        row = {'dataChannel': dataChannel,
               'rigid_y': entry['rigid_y'],
               'rigid_x': entry['rigid_x']}
        if rotation:
            row['rotation_radians'] = entry.get('theta', 0.0)
        for name in ('z', 'y', 'x'):
            row.update(curves['z' if name == 'z' else 'xy'].columns(
                name, entry[name]))
        if curves.get('affine') is not None:
            # curves in z of the elements of D = L - I
            for name in AFFINE_ELEMENTS:
                row.update(curves['affine'].columns(
                    'affine_d' + name, entry['affine'][name]))
        if curves.get('bspline') is not None:
            # curves in z of the frame B-spline's coefficients
            for axis in ('x', 'y'):
                for k, curve in enumerate(entry['bspline'][axis]):
                    row.update(curves['bspline'].columns(
                        'bspline_%s%d' % (axis, k), curve))
        rows.append(row)
    return pd.DataFrame(rows)


def transformation_table(coefficients: dict, dataChannels, zPositions,
                         curves: dict, rotation: bool, imageSize=None,
                         bsplineIntervals=None) -> pd.DataFrame:
    """The transformation_table.

    Args:
        coefficients, dataChannels, curves, rotation: as in
            coefficient_table.
        zPositions: the image planes' depths.
        imageSize: (height, width), needed only with a round angle, a linear
            part or a frame field.
        bsplineIntervals: the frame field's intervals per side.
    Returns:
        one row per data channel and image plane: the depth it is sampled
        at (zPos_new = zPos + z_offset) and the xy transform there: xshift /
        yshift (SimilarityTransform translation, the negated measured shift;
        with a round angle or a linear part the displacement of the frame
        center), with rotation the round angle and its center, with a linear
        part L = I + D and its center, with a frame field its coefficients
        at each plane and the basis they are on.
    """
    tableRows = []
    for dataChannel in dataChannels:
        entry = coefficients[dataChannel]
        zOffset = curves['z'].evaluate(entry['z'], zPositions)
        shiftY = curves['xy'].evaluate(entry['y'], zPositions)
        shiftX = curves['xy'].evaluate(entry['x'], zPositions)
        planeTable = pd.DataFrame({
            'dataChannel': dataChannel,
            'zIndex': np.arange(len(zPositions)),
            'zPos': zPositions,
            'zPos_new': zPositions + zOffset,
            'z_offset': zOffset,
            # stored as transform.SimilarityTransform translation
            # parameters, i.e. the negated measured shift; with
            # rotation_task, the displacement of the frame center
            'xshift': -shiftX,
            'yshift': -shiftY})
        if rotation:
            height, width = imageSize
            planeTable['rotation_radians'] = entry.get('theta', 0.0)
            planeTable['rotation_center_x'] = (width - 1) / 2.0
            planeTable['rotation_center_y'] = (height - 1) / 2.0
        if curves.get('affine') is not None:
            # L(z) = I + D(z), in the measurement frame (see row_transform);
            # exactly the identity where nothing was fitted
            height, width = imageSize
            matrices = affinedepth.affine_matrices(
                curves['affine'], entry['affine'], zPositions)
            planeTable['affine_xx'] = 1.0 + matrices[:, 0, 0]
            planeTable['affine_xy'] = matrices[:, 0, 1]
            planeTable['affine_yx'] = matrices[:, 1, 0]
            planeTable['affine_yy'] = 1.0 + matrices[:, 1, 1]
            planeTable['affine_center_x'] = (width - 1) / 2.0
            planeTable['affine_center_y'] = (height - 1) / 2.0
        if curves.get('bspline') is not None:
            # the frame field g at each plane (FieldTransform): its
            # coefficients, and the basis it is on
            height, width = imageSize
            planeTable['bspline_intervals'] = int(bsplineIntervals)
            planeTable['bspline_width'] = int(width)
            planeTable['bspline_height'] = int(height)
            columns = {}
            for axis in ('x', 'y'):
                for k, curve in enumerate(entry['bspline'][axis]):
                    columns['bspline_%s_%d' % (axis, k)] = \
                        curves['bspline'].evaluate(curve, zPositions)
            planeTable = pd.concat(
                [planeTable, pd.DataFrame(columns)], axis=1)
        tableRows.append(planeTable)
    return pd.concat(tableRows, ignore_index=True)
