"""Registration of thick, gel-embedded samples whose drift changes with
depth: FiducialDepthWarp3D (formerly FiducialPolynomialWarp3D) and
FiducialRoundRotation.

The computations are the depthwarp package's, one module per step; MERlin's
side of them (choosing each step's depth curve from the options, reading the
fiducial bead planes, building the tables) is merlin.util.depth. These tasks
read the images, run the steps per fov and write the tables.
"""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from skimage import morphology
from skimage import transform
import cv2

from merlin.core import analysistask
from merlin.util import aberration
from merlin.util import depth as depth_util
from merlin.analysis.warp import FiducialCorrelationWarp

from depthwarp import affine as dw_affine
from depthwarp import affinedepth as dw_affinedepth
from depthwarp import bspline as dw_bspline
from depthwarp import bsplinedepth as dw_bsplinedepth
from depthwarp import correlation as dw_correlation
from depthwarp import resample as dw_resample
from depthwarp import rigid as dw_rigid
from depthwarp import roundangle as dw_roundangle
from depthwarp import xyshift as dw_xyshift
from depthwarp import zshift as dw_zshift
from depthwarp.polynomialcurve import robust_polyfit
from depthwarp.splinecurve import SplineCurve
from depthwarp.transforms import FieldTransform, row_transform


class FiducialDepthWarp3D(FiducialCorrelationWarp):

    """
    An analysis task that registers each imaging round to the first one in
    three dimensions, modelling the drift as a smooth function of depth: a
    polynomial or a penalised spline, chosen per step (DEPTH CURVES below).

    The computations are the depthwarp package's, one module per step
    (correlation, rigid, zshift, xyshift, affine and affinedepth, bspline
    and bsplinedepth, roundangle; the curves in polynomialcurve,
    splinecurve and endhold); merlin.util.depth chooses each step's curve
    from its options (_curve), reads the fiducial planes and builds the
    tables. This task runs the steps per fov and writes the tables.
    FiducialPolynomialWarp3D is its former name.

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
          both directions (_MIN_SPREAD_TILES);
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
    (bspline_correction, default off; not with affine_correction). A gel can
    bend across the frame, which no linear part removes. With the option on,
    every non-reference stack gets a field g(z)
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

    With rotation_task the field is measured, like every other step, on the
    planes turned back by the round angle, so g lives in that frame and the
    angle comes after it: input = c + R(theta) (p - c + g(p)) + t(z), as for
    a linear part. The rows keep rotation_radians and rotation_center_x/_y
    beside the field columns, and FieldTransform applies both (it needs a
    depthwarp whose FieldTransform carries the angle; __init__ checks).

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
            # with rotation_task the round angle is applied after the field
            # (FieldTransform's theta); a depthwarp without that would apply
            # the field and silently drop the angle
            if self.parameters['rotation_task'] and not getattr(
                    FieldTransform, 'supports_rotation', False):
                raise ValueError('bspline_correction with rotation_task needs '
                                 'a depthwarp whose FieldTransform carries the '
                                 'round angle (newer than 0.1.0); the '
                                 'installed one would drop the angle')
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
        # The fiducial bead planes, filtered and cached (merlin.util.depth).
        # _measurementRotation: (fov, dataChannel) -> angle the moving planes
        # are turned back by while they are measured; empty unless
        # rotation_task is set. _planeCache and _fftCache are its caches.
        self._planes = depth_util.FiducialPlanes(
            dataSet, self._filter,
            lambda: self.parameters['plane_cache_size'])
        self._measurementRotation = self._planes.rotation
        self._planeCache = self._planes.planeCache
        self._fftCache = self._planes.fftCache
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
        carry alignable texture (depthwarp.correlation.filter_fiducial, with
        highpass_sigma, median_filter, edge_width_to_remove and
        zero_below_percentile)."""
        return dw_correlation.filter_fiducial(
            inputImage, self.parameters['highpass_sigma'],
            self.parameters['median_filter'],
            self.parameters['edge_width_to_remove'],
            self.parameters['zero_below_percentile'])

    def _fiducial_plane(self, dataChannel: int, fov: int,
                        planeIndex: int) -> np.ndarray:
        """Filtered plane planeIndex of the 3D fiducial stack, turned back by
        the channel's measurement rotation, cached
        (merlin.util.depth.FiducialPlanes)."""
        return self._planes.plane(dataChannel, fov, planeIndex)

    def _fiducial_plane_at_z(self, dataChannel: int, fov: int,
                             zPosition: float) -> np.ndarray:
        """Filtered fiducial plane at an arbitrary z, linearly interpolated
        between the two bracketing planes."""
        return self._planes.plane_at_z(dataChannel, fov, zPosition)

    @staticmethod
    def _shift_image(image: np.ndarray, dy: float, dx: float) -> np.ndarray:
        """Translate an image by (dy, dx), filling with zeros."""
        return dw_resample.shift_image(image, dy, dx)

    @staticmethod
    def _rotate_about_center(image: np.ndarray, theta: float) -> np.ndarray:
        """out(q) = image(c + R(theta) (q - c)), c the frame centre, zero
        fill: a moving plane put back into the reference orientation."""
        return dw_resample.rotate_about_center(image, theta)

    @staticmethod
    def _rotate_vector(vector, theta: float):
        """R(theta) applied to an (x, y) pair (or to coefficient arrays)."""
        return dw_resample.rotate_vector(vector, theta)

    def _sample_shift(self, rigidY: float, rigidX: float, shiftCoefficients,
                      zPosition: float):
        """The (dy, dx) a moving plane is shifted by when sampled at
        zPosition: the rigid offset, or, given (y, x) curves (z_xy_refine),
        the xy fit at that depth."""
        return dw_xyshift.shift_at(self._curve('xy'), shiftCoefficients,
                                    rigidY, rigidX, zPosition)

    def _zncc(self, first: np.ndarray, second: np.ndarray) -> float:
        """Normalised cross-correlation over the jointly non-zero pixels
        (NaN below minimum_overlap_pixels of them)."""
        return dw_correlation.zncc(first, second,
                                   self.parameters['minimum_overlap_pixels'])

    @staticmethod
    def _parabolic_vertex(left: float, center: float, right: float) -> float:
        """Sub-sample offset of the vertex of the parabola through three
        equally spaced samples, clipped to the central interval."""
        return dw_correlation.parabolic_vertex(left, center, right)

    def _fixed_fft(self, fixedImage: np.ndarray, fixedKey):
        """rfft2 of the fixed plane, cached on fixedKey (None: not cached)."""
        return self._planes.fixed_fft(fixedImage, fixedKey)

    def _bounded_correlation_peak(self, fixedImage: np.ndarray,
                                  movingImage: np.ndarray,
                                  centerY: float, centerX: float,
                                  fixedKey=None, bound=None,
                                  zeroShift=False):
        """depthwarp.correlation.bounded_correlation_peak: the peak of the
        cross-correlation of two frames, searched only within bound
        (default xy_search_bound) pixels of (centreY, centreX); fixedKey
        caches the fixed plane's transform (_fixed_fft).

        Returns (dy, dx, snr, onEdge), (dy, dx) the shift to apply to
        movingImage to bring it onto fixedImage; with zeroShift a fifth
        element (zeroBest, peakDistance) for xy_reject_zero_lock.
        """
        if bound is None:
            bound = self.parameters['xy_search_bound']
        # uncached (fixedKey None), the transform is left to the function:
        # computed there as a temporary, it rounds as it always has (see
        # depthwarp.correlation.bounded_correlation_peak)
        return dw_correlation.bounded_correlation_peak(
            fixedImage, movingImage, centerY, centerX, bound,
            zeroShift=zeroShift,
            fixedFft=(None if fixedKey is None
                      else self._fixed_fft(fixedImage, fixedKey)))

    def _robust_polyfit(self, z: np.ndarray, values: np.ndarray,
                        order: int, usable=None) -> np.ndarray:
        """depthwarp.polynomialcurve.robust_polyfit with robust_trim_iterations
        and robust_trim_sigma: (coefficients in np.polyval order, kept)."""
        return robust_polyfit(z, values, order,
                              self.parameters['robust_trim_iterations'],
                              self.parameters['robust_trim_sigma'], usable)

    # ---- depth curves: the choice made for each step --------------------
    # Every curve in depth is fitted, evaluated, stored and re-fitted through
    # _curve(kind) (merlin.util.depth.curve_for), with its kind: 'z' (z offset), 'xy' (xy shift), 'affine'
    # (the linear part's elements) or 'bspline' (the frame B-spline's
    # coefficients). Each kind is a polynomial (depthwarp.polynomialcurve) or a
    # penalised spline (depthwarp.splinecurve) by its <kind>_depth_fit option,
    # else by depth_fit; xy_end_hold and bspline_end_hold hold it beyond its
    # samples (depthwarp.endhold). A curve is a coefficient array: np.polyval
    # order for 'polynomial', the spline coefficients over _depth_domain() for
    # 'pspline', with the held depth range (lo, hi) appended when held.

    _CURVE_KINDS = depth_util.CURVE_KINDS
    _ORDER_PARAMETERS = depth_util.ORDER_PARAMETERS

    def _depth_fit_of(self, kind: str) -> str:
        """'polynomial' or 'pspline' for curves of this kind."""
        return depth_util.depth_fit_of(self.parameters, kind)

    def _spline_depth(self, kind: str) -> bool:
        return self._depth_fit_of(kind) == 'pspline'

    def _depth_domain(self):
        """(lo, hi): every depth a curve is evaluated at -- the image planes
        and every channel's fiducial planes."""
        if getattr(self, '_depthDomainCache', None) is None:
            self._depthDomainCache = depth_util.depth_domain(self.dataSet)
        return self._depthDomainCache

    def _curve(self, kind: str, order=None):
        """The depth curve of this kind, as the options choose it
        (merlin.util.depth.curve_for): a PolynomialCurve or a SplineCurve,
        held with xy_end_hold or bspline_end_hold."""
        return depth_util.curve_for(self.parameters, kind, self._depth_domain,
                                    order)

    def _curve_size(self, kind: str, order: int) -> int:
        return self._curve(kind, order).size

    def _curve_zero(self, kind: str, order: int) -> np.ndarray:
        return self._curve(kind, order).zero()

    def _curve_constant(self, kind: str, value: float,
                        order: int) -> np.ndarray:
        """The constant curve: for a spline every coefficient is the value
        (the basis sums to 1)."""
        return self._curve(kind, order).constant(value)

    def _end_held(self, kind: str) -> bool:
        """Curves that carry a depth range as two trailing entries, (lo, hi)
        (xy_end_hold on polynomial xy curves, bspline_end_hold)."""
        return self._curve(kind).held

    def _curve_eval(self, kind: str, coefficients, z):
        """The curve at depth(s) z (a float for a scalar z)."""
        return self._curve(kind).evaluate(coefficients, z)

    def _spline_minimum_points(self) -> int:
        return SplineCurve.minimumPoints

    def _robust_curvefit(self, kind: str, z: np.ndarray, values: np.ndarray,
                         order: int, usable=None):
        """The robust fit of the kind's curve: (coefficients, kept), the
        bare curve (callers append a held range)."""
        return self._curve(kind, order).fit(z, values, usable)

    def _refit_curve(self, kind: str, z: np.ndarray, values: np.ndarray,
                     order: int) -> np.ndarray:
        """A curve through a densely given curve (finalize()'s pointwise
        median of donor curves): least squares, no trimming, no penalty."""
        return self._curve(kind, order).refit(z, values)

    def _curve_columns(self, kind: str, prefix: str, coefficients) -> dict:
        """Coefficient-table columns of one curve: '<prefix>_c<k>' (k = power
        of z) for a polynomial, '<prefix>_s<k>' (k = basis index) for a
        spline, then '<prefix>_hold_lo' / '_hold_hi' when held."""
        return self._curve(kind).columns(prefix, coefficients)

    def _curve_from_row(self, kind: str, row, prefix: str,
                        order: int) -> np.ndarray:
        """The inverse of _curve_columns, from a coefficient-table row."""
        return self._curve(kind, order).from_row(row, prefix)

    # ==================================================================
    # tile displacements: FiducialRoundRotation's angle and the affine and
    # bspline frame fits (depthwarp.correlation)
    # ==================================================================

    def _tile_displacements(self, fixedImage: np.ndarray,
                            movingImage: np.ndarray, tiles: int,
                            minSnr: float, weightedPosition: bool = False):
        """depthwarp.correlation.tile_displacements, each tile's peak searched
        within xy_search_bound px of zero: (vx, vy, dx, dy, weight,
        measured)."""
        return dw_correlation.tile_displacements(
            fixedImage, movingImage, tiles, minSnr,
            self.parameters['xy_search_bound'],
            weightedPosition=weightedPosition)

    @staticmethod
    def _correlation_centroid(fixedImage: np.ndarray,
                              movingImage: np.ndarray):
        """depthwarp.correlation.correlation_centroid: (x, y) where a
        correlation of the two aligned images measures its shift."""
        return dw_correlation.correlation_centroid(fixedImage, movingImage)

    @staticmethod
    def _robust_tile_lstsq(design: np.ndarray, target: np.ndarray,
                           weight: np.ndarray, minTiles: int):
        """depthwarp.correlation.robust_tile_lstsq: (solution, keep, rms,
        solve)."""
        return dw_correlation.robust_tile_lstsq(design, target, weight,
                                                minTiles)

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

    def _plane_pair(self, fov: int, dataChannel: int):
        """plane -> (reference fiducial plane, dataChannel's), for the walk."""
        return lambda plane: (self._fiducial_plane(0, fov, plane),
                              self._fiducial_plane(dataChannel, fov, plane))

    def _walk_plane_count(self, dataChannel: int):
        """A function giving the planes both channel 0's and dataChannel's
        bead stacks have."""
        def count():
            dataOrganization = self.dataSet.get_data_organization()
            return min(
                len(dataOrganization.get_fiducial3D_stack_frame_indices(0)),
                len(dataOrganization.get_fiducial3D_stack_frame_indices(
                    dataChannel)))
        return count

    def _measure_rigid_offsets(self, fov: int, dataChannels=None, walk=None):
        """Rigid xy per data channel (depthwarp.rigid.rigid_offset), from the 2D
        fiducial frame or, if rigid_plane_search is on, from whichever early
        plane correlates best.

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
        if walk is None:
            walk = self.parameters['rigid_source'] == 'frame_and_walk'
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
                moving2D = self._rotate_about_center(moving2D, turn)
            best, snr, record = dw_rigid.rigid_offset(
                fixed2D, moving2D, self._plane_pair(fov, dataChannel),
                self._walk_plane_count(dataChannel),
                self.parameters['rigid_search_bound'], walk,
                self.parameters['rigid_plane_search'],
                self.parameters['rigid_plane_step'],
                self.parameters['rigid_snr_ratio'],
                self.parameters['rigid_walk_bound'], confirm,
                recordKeys={'fov': fov, 'dataChannel': int(dataChannel)})
            dy, dx = record['y_2d'], record['x_2d']
            if best[3] >= 0:
                print('fov %d channel %d: rigid offset taken from plane %d '
                      '(snr %.0f) rather than the 2D frame (snr %.0f)'
                      % (fov, dataChannel, best[3], best[2], snr), flush=True)
            if confirm:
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
    _ZERO_LOCK_PX = dw_rigid.ZERO_LOCK_PX

    def _confirm_first_walk_plane(self, fov: int, dataChannel: int,
                                  plane: int, y: float, x: float,
                                  record: dict, answer2D) -> bool:
        """rigid_walk_confirm (depthwarp.rigid.confirm_first_walk_plane): does a
        WIDE search (+-rigid_search_bound about zero) on fiducial plane
        `plane` confirm the first walk plane's answer (y, x)? answer2D =
        (dy, dx, snr) of the 2D frame. It confirms only if its peak lands
        within rigid_walk_bound of (y, x), has snr above rigid_snr_ratio x
        the 2D snr, and is not a zero-shift lock. False without a search when
        `plane` is outside the walk (>= rigid_plane_search) or the stack has
        no such plane. The confirming peak, when searched, is recorded in
        `record`."""
        return dw_rigid.confirm_first_walk_plane(
            self._plane_pair(fov, dataChannel), plane, y, x, record,
            answer2D, self.parameters['rigid_plane_search'],
            self._walk_plane_count(dataChannel),
            self.parameters['rigid_search_bound'],
            self.parameters['rigid_walk_bound'],
            self.parameters['rigid_snr_ratio'])

    def _measure_z_offsets(self, fov: int, dataChannel: int,
                           rigidY: float, rigidX: float,
                           shiftCoefficients=None):
        """Per-plane z offset in microns (depthwarp.zshift.measure_z_offset),
        measured at the rigid xy or, given shiftCoefficients (z_xy_refine),
        with each sample's moving planes shifted by the xy fit at that
        sample's depth."""
        dataOrganization = self.dataSet.get_data_organization()
        zPositions = np.asarray(
            dataOrganization.get_fiducial3D_stack_frame_zPos(dataChannel),
            dtype=float)
        planeCount = len(zPositions)
        planeSpacing = dw_zshift.plane_spacing(zPositions)

        searchRange = self.parameters['z_search_range']
        planeIndices = dw_zshift.z_sample_planes(
            planeCount, searchRange, self.parameters['z_sample_step'])
        minimumOverlap = self.parameters['minimum_overlap_pixels']

        def measure_one(planeIndex):
            fixedImage = self._fiducial_plane(0, fov, planeIndex)
            shiftY, shiftX = self._sample_shift(
                rigidY, rigidX, shiftCoefficients, zPositions[planeIndex])
            offset, score = dw_zshift.measure_z_offset(
                fixedImage,
                lambda delta: self._fiducial_plane(
                    dataChannel, fov, planeIndex + delta),
                shiftY, shiftX, searchRange, planeSpacing, minimumOverlap)
            return zPositions[planeIndex], offset, score

        results = self._map_over_planes(measure_one, planeIndices)
        measuredZ, measuredOffset, measuredScore = (
            zip(*results) if results else ((), (), ()))
        # The ceiling is returned rather than recomputed by the caller so the
        # gate can never disagree with the search that produced the numbers.
        return (np.array(measuredZ), np.array(measuredOffset),
                np.array(measuredScore), searchRange * planeSpacing)

    def _z_sample_gate(self, offsets: np.ndarray, scores: np.ndarray,
                       ceiling: float) -> np.ndarray:
        """Which z samples may enter the fit (depthwarp.zshift.z_sample_gate
        with z_min_score and z_reject_at_search_limit). See the class
        docstring."""
        return dw_zshift.z_sample_gate(
            offsets, scores, ceiling, self.parameters['z_min_score'],
            self.parameters['z_reject_at_search_limit'])

    def _measure_xy_offsets(self, fov: int, dataChannel: int,
                            rigidY: float, rigidX: float,
                            zCoefficients: np.ndarray):
        """Per-plane xy offset (depthwarp.xyshift.measure_xy_shift), measured
        after the z correction is applied.

        Returns (z, dy, dx, snr, onEdge, zeroLock), one entry per sample.
        zeroLock marks the zero-shift locks (xy_reject_zero_lock; all false
        with the option off): see _is_zero_lock."""
        dataOrganization = self.dataSet.get_data_organization()
        zPositions = np.asarray(
            dataOrganization.get_fiducial3D_stack_frame_zPos(dataChannel),
            dtype=float)
        planeCount = len(zPositions)
        planeIndices = dw_xyshift.xy_sample_planes(
            planeCount, self.parameters['xy_sample_step'])
        guard = bool(self.parameters['xy_reject_zero_lock'])
        zeroLock = ((self.parameters['xy_zero_lock_reach_px'],
                     self.parameters['xy_zero_lock_min_rigid_px'])
                    if guard else None)
        bound = self.parameters['xy_search_bound']

        def measure_one(planeIndex):
            zPosition = zPositions[planeIndex]
            zOffset = float(self._curve_eval('z', zCoefficients, float(zPosition)))
            fixedImage = self._fiducial_plane(0, fov, planeIndex)
            movingImage = self._fiducial_plane_at_z(
                dataChannel, fov, zPosition + zOffset)
            dy, dx, snr, onEdge, lock = dw_xyshift.measure_xy_shift(
                fixedImage, movingImage, rigidY, rigidX, bound,
                zeroLock=zeroLock,
                fixedFft=self._fixed_fft(fixedImage, planeIndex))
            return zPosition, dy, dx, snr, onEdge, lock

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
        depthwarp.xyshift.is_zero_lock with xy_zero_lock_reach_px and
        xy_zero_lock_min_rigid_px (see __init__)."""
        return dw_xyshift.is_zero_lock(
            zero, rigidY, rigidX, self.parameters['xy_zero_lock_reach_px'],
            self.parameters['xy_zero_lock_min_rigid_px'])

    def _fit_xy_samples(self, sampleZ, sampleY, sampleX, zeroLock,
                        rigidY: float, rigidX: float, order: int):
        """The y and x curves through the xy samples
        (depthwarp.xyshift.fit_xy_curves with the xy curve and
        xy_reject_zero_lock): ((yCoefficients, yKept), (xCoefficients,
        xKept), rigidFallback). rigidY / rigidX must be in the frame the
        samples are in."""
        return dw_xyshift.fit_xy_curves(
            self._curve('xy', order), sampleZ, sampleY, sampleX, zeroLock,
            rigidY, rigidX, bool(self.parameters['xy_reject_zero_lock']))

    def _end_hold_of(self, sampleZ, fit):
        """xy_end_hold: (coefficients, kept) -> the coefficients with the
        depth range of the kept samples appended (unbounded if none kept);
        without the option, fit unchanged."""
        return dw_xyshift.hold_kept_range(self._curve('xy'), sampleZ, fit)

    def _keep_near_zero_locks(self, sampleZ, sampleY, sampleX, zeroLock):
        """xy_zero_lock_keep_px (depthwarp.xyshift.keep_near_zero_locks):
        (locks, kept)."""
        return dw_xyshift.keep_near_zero_locks(
            sampleZ, sampleY, sampleX, zeroLock,
            self.parameters['xy_zero_lock_keep_px'])

    @staticmethod
    def _row_transform(row):
        """The output->input map of one transformation-table row
        (depthwarp.transforms.row_transform): input = c + R(theta) L (p - c) + t,
        or a FieldTransform with bspline_correction. A row without rotation
        columns and linear part gives exactly the plain translation."""
        return row_transform(row)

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
        get_rotation_status; merlin.util.depth.round_status_row)."""
        return depth_util.round_status_row(fov, dataChannel, angle,
                                           onReference, verdicts,
                                           self.parameters['z_xy_refine'])

    def _to_moving_frame(self, shiftY: float, shiftX: float, angle: float):
        """A shift measured on planes turned back by angle, re-expressed in
        the moving frame: s = R(angle) s'. Unchanged when angle is 0."""
        return dw_resample.to_moving_frame(shiftY, shiftX, angle)

    # ==================================================================
    # tile fits of affine_correction and bspline_correction (shared)
    # ==================================================================

    # A sample counts only if its kept tiles spread over the frame in both
    # directions: the snr-weighted standard deviation of their positions,
    # along the direction where it is smallest, must be at least this many
    # tile sizes (depthwarp.correlation.MIN_SPREAD_TILES).
    _MIN_SPREAD_TILES = dw_correlation.MIN_SPREAD_TILES
    # Where a tile's displacement is taken to be: 'weighted', where its beads
    # are (see depthwarp.correlation.tile_displacements), or 'centre', the tile
    # centre. Deliberately not an option; an attribute only so the two can
    # be compared.
    _tilePosition = 'weighted'

    # ==================================================================
    # affine_correction: a per-fov linear part that changes with depth
    # (depthwarp.affine per plane, depthwarp.affinedepth in depth)
    # ==================================================================

    # Elements of the linear part, L = [[xx, xy], [yx, yy]], acting on (x, y).
    _AFFINE_ELEMENTS = dw_affine.ELEMENTS

    @staticmethod
    def _resample_affine(image: np.ndarray, linear: np.ndarray,
                         shiftX: float, shiftY: float) -> np.ndarray:
        """out(q) = image(c + linear (q - c) - s), c the frame centre,
        s = (shiftX, shiftY), zero fill."""
        return dw_resample.resample_affine(image, linear, shiftX, shiftY)

    def _affine_tile_fit(self, fixedImage: np.ndarray,
                         movingImage: np.ndarray) -> dict:
        """Translation and linear part fitted to the tile displacements of
        movingImage against fixedImage (depthwarp.affine.affine_tile_fit, with
        affine_tiles, affine_tile_min_snr, affine_min_tiles and
        xy_search_bound; tile positions follow _tilePosition).

        Returns a dict: ok, reason, n_measured, n_usable, n_used, spread_px,
        rms_px, D (2x2, acting on (x, y)) and tx, ty."""
        return dw_affine.affine_tile_fit(
            fixedImage, movingImage, self.parameters['affine_tiles'],
            self.parameters['affine_tile_min_snr'],
            self.parameters['affine_min_tiles'],
            self.parameters['xy_search_bound'],
            weightedPosition=self._tilePosition == 'weighted')

    def _measure_affine_samples(self, fov: int, dataChannel: int,
                                zCoefficients, sampleY, sampleX):
        """affine_correction, steps a1-a3 of the class docstring
        (depthwarp.affine.measure_affine_plane with affine_refine_passes), at
        every depth the xy pass sampled, on the same planes it used: the
        reference plane, and the moving plane at the fitted z (turned back by
        the round angle). sampleY, sampleX are the xy pass's frame shifts in
        the measurement frame, in its order. Returns one dict per sample."""
        zPositions = np.asarray(
            self.dataSet.get_data_organization()
            .get_fiducial3D_stack_frame_zPos(dataChannel), dtype=float)
        planeIndices = dw_xyshift.xy_sample_planes(
            len(zPositions), self.parameters['xy_sample_step'])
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
            record = dict(zPos=zPosition, plane_index=int(planeIndex))
            record.update(dw_affine.measure_affine_plane(
                fixedImage, movingImage, frameY, frameX, passes,
                self._affine_tile_fit))
            return record

        return self._map_over_planes(measure_one, planeIndices)

    def _affine_matrices(self, coefficients, zPositions) -> np.ndarray:
        """D(z) = L(z) - I at each depth, from the per-element curves: an
        array (n, 2, 2) acting on (x, y)."""
        return dw_affinedepth.affine_matrices(self._curve('affine'),
                                               coefficients, zPositions)

    def _solve_affine(self, fov: int, dataChannel: int, onReference: bool,
                      zCoefficients, sampleZ, sampleY, sampleX,
                      zUnfitted: str = None) -> dict:
        """affine_correction for one stack: measure (a1-a3), fit in depth
        (a4) and re-reference the xy samples to the frame centre (a5;
        depthwarp.affinedepth.fit_affine_depth); see the class docstring.
        sampleZ/Y/X are the xy pass's samples in the measurement frame.
        zUnfitted: None if the stack's z was fitted, else why not; such a
        stack is not measured.

        Returns a dict: source ('fit', 'identity', or 'reference' for the
        reference stack, which is not measured), fitted, n_samples, n_good,
        reason, coefficients ({element: curve of D's element in z}),
        samples (the per-sample records, with the fit and the kept flags)
        and, if fitted, centre_y / centre_x (the re-referenced xy samples)."""
        order = int(self.parameters['affine_polynomial_order'])
        curve = self._curve('affine', order)
        zeros = {name: curve.zero() for name in self._AFFINE_ELEMENTS}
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
        # the robust fit needs order + 2 points (a spline 4) to trim anything
        minSamples = max(int(self.parameters['affine_min_samples']),
                         curve.minimumPoints)
        height, width = self.dataSet.get_image_dimensions()
        return dw_affinedepth.fit_affine_depth(samples, curve, minSamples,
                                                width, height)

    def _affine_status_row(self, fov: int, dataChannel: int, info: dict,
                           zPositions) -> dict:
        """One affine_fit_status row (see get_affine_fit_status)."""
        height, width = self.dataSet.get_image_dimensions()
        return depth_util.affine_status_row(
            fov, dataChannel, info, self.parameters['affine_polynomial_order'],
            self._curve('affine'), zPositions, width, height)

    # ==================================================================
    # bspline_correction: a per-fov smooth field across the frame that
    # changes with depth (b1-b5 of the class docstring; depthwarp.bspline per
    # plane, depthwarp.bsplinedepth in depth)
    # ==================================================================

    def _bspline_count(self) -> int:
        """Coefficients per component of the frame field."""
        return dw_bspline.coefficient_count(
            self.parameters['bspline_intervals'])

    def _frame_design(self, x, y) -> np.ndarray:
        """(n, count) tensor B-spline design matrix of the frame field at
        points (x, y), coefficient k = (iy, ix) as in FieldTransform."""
        return dw_bspline.frame_design(x, y,
                                       self.dataSet.get_image_dimensions(),
                                       self.parameters['bspline_intervals'])

    def _frame_penalty(self) -> np.ndarray:
        """Second differences along x and along y of the coefficient grid."""
        return dw_bspline.frame_penalty(self.parameters['bspline_intervals'])

    def _frame_field(self, coefficientsX, coefficientsY, x, y):
        return dw_bspline.frame_field(coefficientsX, coefficientsY, x, y,
                                      self.dataSet.get_image_dimensions(),
                                      self.parameters['bspline_intervals'])

    def _resample_field(self, image: np.ndarray, coefficientsX,
                        coefficientsY, shiftX: float,
                        shiftY: float) -> np.ndarray:
        """out(q) = image(q + F(q) - s), zero fill: a moving plane put onto the
        reference by a frame field F and the shift s it is measured about
        (the frame shift, in the sense of _bounded_correlation_peak)."""
        return dw_bspline.resample_field(
            image, coefficientsX, coefficientsY, shiftX, shiftY,
            self.parameters['bspline_intervals'])

    def _bspline_tile_fit(self, fixedImage: np.ndarray,
                          movingImage: np.ndarray) -> dict:
        """The frame field fitted to the tile displacements of movingImage
        against fixedImage (depthwarp.bspline.bspline_tile_fit, with
        bspline_tiles, bspline_tile_min_snr, bspline_min_tiles,
        xy_search_bound, bspline_gcv_gamma and bspline_intervals; tile
        positions follow _tilePosition).

        Returns a dict: ok, reason, n_measured, n_usable, n_used, spread_px,
        rms_px, cx / cy (the coefficients of F's components) and edf."""
        return dw_bspline.bspline_tile_fit(
            fixedImage, movingImage, self.parameters['bspline_tiles'],
            self.parameters['bspline_tile_min_snr'],
            self.parameters['bspline_min_tiles'],
            self.parameters['xy_search_bound'],
            self.parameters['bspline_gcv_gamma'],
            self.parameters['bspline_intervals'],
            self.dataSet.get_image_dimensions(),
            weightedPosition=self._tilePosition == 'weighted')

    def _measure_bspline_samples(self, fov: int, dataChannel: int,
                                 zCoefficients, sampleY, sampleX):
        """bspline_correction, steps b1-b3 of the class docstring
        (depthwarp.bspline.measure_bspline_plane with bspline_refine_passes), at
        every depth the xy pass sampled, on the planes it used. sampleY,
        sampleX are the xy pass's frame shifts, in its order. Returns one dict
        per sample; an ok sample holds gx_k / gy_k, the coefficients of the
        field relative to the frame centre, g = F - F(c)."""
        zPositions = np.asarray(
            self.dataSet.get_data_organization()
            .get_fiducial3D_stack_frame_zPos(dataChannel), dtype=float)
        planeIndices = dw_xyshift.xy_sample_planes(
            len(zPositions), self.parameters['xy_sample_step'])
        if len(planeIndices) != len(sampleY):
            raise ValueError('bspline_correction: %d xy samples for %d sample '
                             'planes' % (len(sampleY), len(planeIndices)))
        frameShift = dict(zip(planeIndices, zip(sampleY, sampleX)))
        passes = int(self.parameters['bspline_refine_passes'])
        intervals = self.parameters['bspline_intervals']
        height, width = self.dataSet.get_image_dimensions()

        def measure_one(planeIndex):
            frameY, frameX = (float(v) for v in frameShift[planeIndex])
            zPosition = float(zPositions[planeIndex])
            fixedImage = self._fiducial_plane(0, fov, planeIndex)
            movingImage = self._fiducial_plane_at_z(
                dataChannel, fov,
                zPosition + float(self._curve_eval('z', zCoefficients, zPosition)))
            record = dict(zPos=zPosition, plane_index=int(planeIndex))
            record.update(dw_bspline.measure_bspline_plane(
                fixedImage, movingImage, frameY, frameX, passes,
                self._bspline_tile_fit, intervals, (height, width)))
            return record

        return self._map_over_planes(measure_one, planeIndices)

    def _correlation_basis_mean(self, fixedImage: np.ndarray,
                                movingImage: np.ndarray):
        """depthwarp.bspline.correlation_basis_mean: the mean of each frame
        basis function over the image, weighted by each pixel's contribution
        to the correlation of the two aligned planes."""
        return dw_bspline.correlation_basis_mean(
            fixedImage, movingImage, self.parameters['bspline_intervals'])

    def _bspline_curves_at(self, curves, zPositions) -> np.ndarray:
        """(n, count) coefficients of one component of the field at each
        depth, from its per-coefficient curves."""
        return dw_bsplinedepth.bspline_curves_at(self._curve('bspline'),
                                                  curves, zPositions)

    def _solve_bspline(self, fov: int, dataChannel: int, onReference: bool,
                       zCoefficients, sampleZ, sampleY, sampleX,
                       zUnfitted: str = None, listed: bool = True) -> dict:
        """bspline_correction for one stack: measure (b1-b3), fit each
        coefficient in depth (b4) and re-reference the xy samples (b5;
        depthwarp.bsplinedepth.fit_bspline_depth); see the class docstring.
        Arguments and result as _solve_affine's, with coefficients = {'x':
        [curve per coefficient], 'y': [...]}. listed false
        (bspline_channels names none of the stack's channels): not measured,
        field zero, source 'not_listed'."""
        order = int(self.parameters['bspline_polynomial_order'])
        count = self._bspline_count()
        curve = self._curve('bspline', order)
        info = {'source': 'reference', 'fitted': False,
                'n_samples': 0, 'n_good': 0, 'reason': '',
                'coefficients': dw_bsplinedepth.zero_field(curve, count),
                'samples': []}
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
        minSamples = max(int(self.parameters['bspline_min_samples']),
                         curve.minimumPoints)
        return dw_bsplinedepth.fit_bspline_depth(samples, curve, count,
                                                  minSamples)

    def _bspline_status_row(self, fov: int, dataChannel: int, info: dict,
                            zPositions) -> dict:
        """One bspline_fit_status row (see get_bspline_fit_status)."""
        height, width = self.dataSet.get_image_dimensions()
        return depth_util.bspline_status_row(
            fov, dataChannel, info, self._depth_fit_of('bspline'),
            self._curve('bspline'), zPositions,
            self.parameters['bspline_intervals'], width, height)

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
        """The fov's rigid transforms (offsets_<fov>), polynomial_coefficients,
        transformation_table and the measurements QC table
        (merlin.util.depth.coefficient_table, transformation_table)."""
        dataOrganization = self.dataSet.get_data_organization()
        dataChannels = list(dataOrganization.get_data_channels())
        zPositions = np.asarray(self.dataSet.get_z_positions(), dtype=float)

        # Rigid transforms, in the same format the other warp tasks use, so
        # anything that only wants a per-channel offset still works.
        self._save_transformations(
            self._rigid_transformations(coefficients, dataChannels), fov)

        curves = {
            'z': self._curve('z'), 'xy': self._curve('xy'),
            'affine': (self._curve('affine')
                       if self.parameters['affine_correction'] else None),
            'bspline': (self._curve('bspline')
                        if self.parameters['bspline_correction'] else None)}
        rotation = bool(self.parameters['rotation_task'])
        imageSize = (self.dataSet.get_image_dimensions()
                     if rotation or curves['affine'] is not None
                     or curves['bspline'] is not None else None)
        self.dataSet.save_dataframe_to_csv(
            depth_util.coefficient_table(coefficients, dataChannels, curves,
                                         rotation),
            'polynomial_coefficients', self.get_analysis_name(),
            resultIndex=fov, subdirectory='transformations', index=False)
        self.dataSet.save_dataframe_to_csv(
            depth_util.transformation_table(
                coefficients, dataChannels, zPositions, curves, rotation,
                imageSize, self.parameters['bspline_intervals']),
            'transformation_table', self.get_analysis_name(),
            resultIndex=fov, subdirectory='transformations', index=False)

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
        """Donor fovs for (fov, dataChannel) (depthwarp.zshift.neighbor_donors):
        the fovs within the first ring of z_neighbor_rings_um that holds
        z_neighbor_min_donors usable stacks, else whatever the widest ring
        holds. Returns (donors, ring)."""
        return dw_zshift.neighbor_donors(
            fov, dataChannel, usable, fovXY,
            int(self.parameters['z_neighbor_min_donors']),
            [float(r) for r in self.parameters['z_neighbor_rings_um']])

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
            curve = dw_zshift.donor_median_curve(
                [z_curve(f, dataChannel) for f in donors])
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
                # depthwarp.zshift.fit_z_curve. With fewer than
                # z_min_good_samples good samples there is no depth
                # information worth having: zero coefficients mean this round
                # falls back to its rigid xy, and finalize() may replace the
                # curve from the neighbouring fovs.
                return dw_zshift.fit_z_curve(
                    self._curve('z', zOrder), gate, sampleZ, sampleOffset,
                    self.parameters['z_min_good_samples'])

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
                # this stack's rows of the measurements QC table
                keepLocks = (zeroGuard and float(
                    self.parameters['xy_zero_lock_keep_px']) > 0)
                stackMeasurements = depth_util.measurement_frames(
                    dataChannel, self._curve('z'), self._curve('xy'),
                    (zSampleZ, zSampleOffset, zSampleScore, zKept,
                     zCoefficients), firstZ,
                    (xySampleZ, xySampleY, xySampleX, xySnr, xyEdge),
                    (yCoefficients, yKept, xCoefficients, xKept),
                    zeroLock=xyLock if zeroGuard else None,
                    lockKept=lockKept if keepLocks else None)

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
                    qcFlags.append(depth_util.flag(
                        fov, status['dataChannel'],
                        'affine: %s; linear part left at the identity'
                        % affineStatus['reason']))
            if bsplineStatus is not None:
                bsplineOf[status['dataChannel']] = bsplineStatus
                bsplineSamples.extend(
                    dict(record, fov=fov, dataChannel=status['dataChannel'])
                    for record in bsplineInfo['samples'])
                if bsplineStatus['source'] == 'identity':
                    qcFlags.append(depth_util.flag(
                        fov, status['dataChannel'],
                        'bspline: %s; field left at zero'
                        % bsplineStatus['reason']))
        if self.parameters['rigid_walk_confirm'] and walkRecords is not None:
            # a far first walk plane either overruled the 2D answer (confirmed)
            # or was thrown away as a ghost (rejected); both are worth a look
            qcFlags.extend(depth_util.walk_flags(fov, walkRecords))
            # one row per data channel: which branch the walk took
            self.dataSet.save_dataframe_to_csv(
                pd.DataFrame(walkRecords, columns=depth_util.WALK_COLUMNS),
                'rigid_walk', self.get_analysis_name(), resultIndex=fov,
                subdirectory='transformations', index=False)
        # Written whether or not anything tripped, so its ABSENCE never has to
        # be read as "the guard did not run".
        self.dataSet.save_dataframe_to_csv(
            pd.DataFrame(qcFlags, columns=depth_util.FLAG_COLUMNS),
            'fit_quality_flags', self.get_analysis_name(), resultIndex=fov,
            subdirectory='transformations', index=False)
        for key, members in stackMembers.items():
            for dataChannel, rigidY, rigidX in members:
                if roundAngles is not None:
                    # measured on turned-back frames -> moving frame (t4)
                    rigidY, rigidX = self._to_moving_frame(
                        rigidY, rigidX, roundAngles[dataChannel])
                coefficients[dataChannel] = dict(
                    entryOf[key], rigid_y=rigidY, rigid_x=rigidX)
        # Channels sharing a fiducial stack share its fit, so they share its
        # status; owner_channel names the one actually measured.
        statusOf = {row['dataChannel']: row for row in zStatus}
        statusRows = depth_util.owner_rows(stackMembers, statusOf)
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
        self.dataSet.save_dataframe_to_csv(
            pd.DataFrame(statusRows,
                         columns=depth_util.z_status_columns(self.parameters))
            .sort_values('dataChannel'),
            'z_fit_status', self.get_analysis_name(), resultIndex=fov,
            subdirectory='transformations', index=False)

        if roundAngles is not None:
            # One row per data channel, like z_fit_status (see
            # get_rotation_status).
            rotationRows = depth_util.owner_rows(stackMembers, rotationOf)
            for dataChannel, _, _ in rigidOnlyMembers:
                # the round angle, as for every stack
                row = self._round_status_row(
                    fov, dataChannel, roundAngles[dataChannel],
                    dataOrganization.get_fiducial3D_filename(
                        dataChannel, fov) == referenceStack, roundVerdicts)
                row.update(owner_channel=dataChannel)
                rotationRows.append(row)
            self.dataSet.save_dataframe_to_csv(
                pd.DataFrame(rotationRows,
                             columns=depth_util.rotation_status_columns(
                                 self.parameters))
                .sort_values('dataChannel'),
                'rotation_status', self.get_analysis_name(), resultIndex=fov,
                subdirectory='transformations', index=False)

        if self.parameters['affine_correction']:
            # One row per data channel, like z_fit_status (see
            # get_affine_fit_status), and one row per measured stack and
            # sample depth (see get_affine_samples).
            affineRows = depth_util.owner_rows(stackMembers, affineOf)
            for dataChannel, _, _ in rigidOnlyMembers:
                affineRows.append(dict(affineOf[dataChannel],
                                       owner_channel=dataChannel))
            self.dataSet.save_dataframe_to_csv(
                pd.DataFrame(affineRows,
                             columns=depth_util.AFFINE_STATUS_COLUMNS)
                .sort_values('dataChannel'),
                'affine_fit_status', self.get_analysis_name(),
                resultIndex=fov, subdirectory='transformations', index=False)
            self.dataSet.save_dataframe_to_csv(
                pd.DataFrame(affineSamples,
                             columns=depth_util.affine_sample_columns()),
                'affine_samples', self.get_analysis_name(), resultIndex=fov,
                subdirectory='transformations', index=False)

        if self.parameters['bspline_correction']:
            # as affine_correction's tables: bspline_fit_status per data
            # channel, bspline_samples per measured stack and sample depth
            bsplineRows = depth_util.owner_rows(stackMembers, bsplineOf)
            for dataChannel, _, _ in rigidOnlyMembers:
                bsplineRows.append(dict(bsplineOf[dataChannel],
                                        owner_channel=dataChannel))
            self.dataSet.save_dataframe_to_csv(
                pd.DataFrame(bsplineRows,
                             columns=depth_util.BSPLINE_STATUS_COLUMNS)
                .sort_values('dataChannel'),
                'bspline_fit_status', self.get_analysis_name(),
                resultIndex=fov, subdirectory='transformations', index=False)
            self.dataSet.save_dataframe_to_csv(
                pd.DataFrame(bsplineSamples,
                             columns=depth_util.bspline_sample_columns(
                                 self._bspline_count())),
                'bspline_samples', self.get_analysis_name(), resultIndex=fov,
                subdirectory='transformations', index=False)

        self._save_results(fov, coefficients, measurements)
        self._planes.clear()

        self._process_transformations(
            self._rigid_transformations(coefficients, dataChannels), fov)


class FiducialPolynomialWarp3D(FiducialDepthWarp3D):

    """FiducialDepthWarp3D under its former name. Analysis files and the
    task.json of analyses run before the rename name this class, and load
    and run exactly as FiducialDepthWarp3D."""


class FiducialRoundRotation(analysistask.ParallelAnalysisTask):

    """
    One in-plane rotation angle per imaging round, shared by every fov, for
    FiducialDepthWarp3D's rotation_task.

    Between rounds the whole sample can turn slightly about the optical
    axis. That is one rigid rotation of the whole slab, so every fov of a
    round turns by the same angle, while the translation differs from fov to
    fov (the stage does not return to exactly the same position). This task
    therefore measures the angle in every fov, on one shallow plane of the
    3D bead stack (measure_on 'stack_plane', the default) or on the 2D
    fiducial frame (measure_on 'fiducial_frame', below), and takes the
    median over the fovs as the round's angle. FiducialDepthWarp3D then
    applies that one angle to every fov and measures only translation and
    depth.

    Channels are grouped by fiducial bead stack, as FiducialDepthWarp3D
    groups them: the channels of one imaging round share a stack, and a
    separately acquired stack (a nuclear stack with its own beads, say) is a
    group of its own. A group is named by its first data channel
    (owner_channel). Channel 0's stack is the reference and has angle 0.

    PER FOV (one fragment), for every non-reference stack:

      1. coarse shift: FiducialDepthWarp3D's rigid offset on unrotated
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

    A fov's angle is trusted when FiducialDepthWarp3D's z sample gate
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
          of the two filtered 2D frames -- FiducialDepthWarp3D's 2D
          answer, with no walk into the bead stack (the walk options are not
          used; with rigid_walk_confirm on, the rigid_walk table reads
          branch 'frame');
      f2. rotation: steps 3-6 on the 2D frames, from that shift (step 2 is
          skipped).

    FiducialDepthWarp3D with rigid_source 'frame' then measures the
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
    FiducialDepthWarp3D refuses to run on it rather than assume 0.
    finalize() aggregates whatever fragments have written their table and
    reports how many fovs were missing.

    OUTPUTS, under transformations/:

      first_plane_rotation_<fov>.csv  per fragment, one row per stack group
      rigid_walk_<fov>.csv            per fragment, with rigid_walk_confirm
      round_rotation.csv              finalize(): one row per stack group
      fov_rotation.csv                finalize(): one row per fov and group,
                                      with the deviation and the flag

    Conventions are FiducialDepthWarp3D's: the content at reference
    position p sits in the moving frame at c + R(theta) (p - c) + t, c the
    frame centre, theta in radians; xshift/yshift is t, the displacement of
    the frame centre, as in its transformation table. scale_ppm > 0 means
    the moving frame's content lies further from the centre than the
    reference's.

    The measurement code (filtering, cached planes, bounded correlation,
    rigid walk, z gate) is FiducialDepthWarp3D's own, run by an
    internal instance of it built from this task's parameters. The shared
    parameters have the same names, meanings and defaults; give them the
    same values as the registration task that uses this one.
    """

    outputGroup = 'Prepare'

    # Passed to the internal FiducialDepthWarp3D; their defaults are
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

        defaults = FiducialDepthWarp3D(dataSet).parameters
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
        # snr (as FiducialDepthWarp3D's bounded correlation defines it)
        # reaches this.
        if 'rotation_tile_min_snr' not in self.parameters:
            self.parameters['rotation_tile_min_snr'] = 8.0
        # A fit needs at least this many usable tiles.
        if 'rotation_min_tiles' not in self.parameters:
            self.parameters['rotation_min_tiles'] = 8
        # Index of the reference bead-stack plane the angle is measured on.
        # None = z_search_range + 1, the shallowest plane whose depth search
        # stays inside the stack and the first plane FiducialDepthWarp3D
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

        self._measurer = FiducialDepthWarp3D(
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
        FiducialDepthWarp3D groups them."""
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
        return dw_resample.resample_rigid(image, theta, tx, ty)

    def _tile_fit(self, fixedImage: np.ndarray, movingImage: np.ndarray):
        """Rigid fit (translation + small rotation about the frame centre)
        to the tile displacements of movingImage against fixedImage
        (depthwarp.roundangle.rotation_tile_fit, with rotation_tiles,
        rotation_tile_min_snr, rotation_min_tiles and the measurement's
        xy_search_bound; tile positions are tile centres), plus a similarity
        fit as a diagnostic.

        Returns a dict: ok, reason, n_tiles, n_measured, n_usable, n_used,
        theta, tx, ty (displacement sense: the content at reference p sits in
        movingImage at c + R(theta) (p - c) + t), rms_px and scale_ppm."""
        return dw_roundangle.rotation_tile_fit(
            fixedImage, movingImage, self.parameters['rotation_tiles'],
            self.parameters['rotation_tile_min_snr'],
            self.parameters['rotation_min_tiles'],
            self._measurer.parameters['xy_search_bound'])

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
        spacing = dw_zshift.plane_spacing(zPositions)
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

        minimumOverlap = measurer.parameters['minimum_overlap_pixels']

        def score(delta):
            return dw_zshift.depth_score(
                fixedImage,
                measurer._fiducial_plane(owner, fov, plane + delta),
                coarseY, coarseX, minimumOverlap)

        scores = np.asarray(measurer._map_over_planes(
            score, list(range(-searchRange, searchRange + 1))), dtype=float)
        depthOffset, depthScore = dw_zshift.peak_depth(scores, searchRange,
                                                        spacing)
        row.update(depth_offset_um=float(depthOffset),
                   depth_score=depthScore)

        # 3. tile fit on the plane at the matched depth, coarse-shifted
        movingImage = measurer._fiducial_plane_at_z(
            owner, fov, zPositions[plane] + depthOffset)
        fit, alignedScore = self._fit_rotation(
            fixedImage, movingImage, coarseY, coarseX, row, reasons)
        # FiducialDepthWarp3D's z sample gate, on the aligned planes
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
        columns, newReasons, fit, alignedScore = dw_roundangle.fit_rotation(
            fixedImage, movingImage, coarseY, coarseX,
            self.parameters['refine_passes'],
            self.parameters['rotation_max_degrees'], self._tile_fit,
            self._measurer.parameters['minimum_overlap_pixels'])
        row.update(columns)
        reasons.extend(newReasons)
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
            measurer._planes.clear()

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
            roundAngle, robustSd, standardError, threshold = \
                dw_roundangle.round_angle_statistics(angles, minDeviation,
                                                      sdFactor)
            memberSets = sorted(set(group.members.astype(str)))
            if len(memberSets) > 1:
                print('%s: WARNING stack %d has different members in '
                      'different fovs: %s' % (self.get_analysis_name(), owner,
                                              memberSets), flush=True)
            flagged = 0
            for row, isTrusted in zip(group.itertuples(), trusted):
                deviation, deviating = dw_roundangle.fov_deviation(
                    row.angle_radians, isTrusted, roundAngle, threshold)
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
