"""Native-bead XY detection and translation helpers for one Z=0 plane pair.

No volumetric fit is loaded. A single reference plane cannot measure Z.
Native inputs must already have the metadata camera orientation applied.
"""
import hashlib
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

import acquisition

_G = acquisition.current()
CFG = dict(microns_per_pixel=_G.microns_per_pixel, camera_width_px=_G.frame_px,
           detection_highpass_threshold_minimum=300., detection_noise_multiple=8.,
           detection_minimum_separation_px=7, detection_border_px=5,
           search_um=8., vote_bin_um=.30, train_match_gate_um=.90,
           heldout_match_gate_um=1.50, minimum_training_pairs=12,
           minimum_heldout_pairs=5, holdout_end_fraction=.20,
           xy_median_gate_px=1., xy_p95_gate_px=2.)


def hash_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def detect(image):
    """Subpixel positive-signal centroids around isolated high-pass maxima."""
    image = np.asarray(image, np.float32)
    high = ndimage.gaussian_filter(image, .7)-ndimage.gaussian_filter(image, 4.5)
    noise_image = image-ndimage.gaussian_filter(image, 1.)
    noise = float(1.4826*np.median(np.abs(noise_image-np.median(noise_image))))
    threshold = max(CFG['detection_highpass_threshold_minimum'],
                    CFG['detection_noise_multiple']*noise)
    maxima = (high == ndimage.maximum_filter(high, CFG['detection_minimum_separation_px'])) & (high > threshold)
    border = CFG['detection_border_px']
    maxima[:border] = False; maxima[-border:] = False
    maxima[:, :border] = False; maxima[:, -border:] = False
    yy, xx = np.nonzero(maxima)
    points, amplitudes, rejected = [], [], 0
    gy, gx = np.mgrid[-3:4, -3:4]
    for y, x in zip(yy, xx):
        patch = high[y-3:y+4, x-3:x+4]
        if np.max(image[y-2:y+3, x-2:x+3]) >= 65530:
            rejected += 1
            continue
        weights = np.maximum(patch-.15*high[y, x], 0)
        total = weights.sum()
        if total <= 0:
            rejected += 1
            continue
        dx, dy = float((weights*gx).sum()/total), float((weights*gy).sum()/total)
        if abs(dx) > 1.5 or abs(dy) > 1.5:
            rejected += 1
            continue
        points.append([x+dx, y+dy]); amplitudes.append(float(high[y, x]))
    return np.asarray(points, float).reshape(-1, 2)*CFG['microns_per_pixel'], np.asarray(amplitudes), {
        'noise_robust_adu': noise, 'threshold_highpass_adu': threshold,
        'local_maxima': int(len(yy)), 'retained_features': len(points),
        'saturated_or_unstable_rejected': rejected,
        'detector_note': 'Features are bright pointlike reference-image peaks; identity as fiducial beads requires image inspection.'}


def split_edge(a, b, seed):
    width = CFG['camera_width_px']*CFG['microns_per_pixel']
    low = np.maximum(np.zeros(2), seed)
    high = np.minimum(np.full(2, width), seed+width)
    axis = int(np.argmax(high-low))
    left, right = low[axis]+.2*(high[axis]-low[axis]), low[axis]+.8*(high[axis]-low[axis])
    guard = CFG['search_um']+CFG['heldout_match_gate_um']
    def choose(p):
        inside = np.all((p >= low-CFG['search_um']) & (p <= high+CFG['search_um']), axis=1)
        held = inside & ((p[:, axis] <= left) | (p[:, axis] >= right))
        training = inside & (p[:, axis] > left+guard) & (p[:, axis] < right-guard)
        return np.flatnonzero(training), np.flatnonzero(held)
    ta, ha = choose(a); tb, hb = choose(b+seed)
    return ta, tb, ha, hb, dict(long_axis='xy'[axis], overlap_low_um=low.tolist(),
        overlap_high_um=high.tolist(), heldout_end_boundaries_um=[left, right], guard_um=guard,
        rule='Outer 20% at both ends held out; central 60% trains after guard bands. All graph-wide heldout feature IDs excluded from training.')


def reciprocal(a, b, shift, gate):
    if min(len(a), len(b)) == 0:
        return np.empty((0, 2), int), np.empty((0, 2))
    aa = cKDTree(a); bb = cKDTree(b+shift)
    dist, ai = aa.query(b+shift)
    _, bi = bb.query(a)
    take = (bi[ai] == np.arange(len(b))) & (dist <= gate)
    pairs = np.column_stack([ai[take], np.flatnonzero(take)])
    return pairs, a[pairs[:, 0]]-b[pairs[:, 1]]-shift


def fit_translation(a, b, seed):
    radius = CFG['search_um']
    bins = np.linspace(-radius, radius, int(np.ceil(2*radius/CFG['vote_bin_um']))+1)
    hist = np.zeros((len(bins)-1, len(bins)-1))
    tree = cKDTree(a)
    candidates = 0
    for p in b+seed:
        neighbors = tree.query_ball_point(p, radius*np.sqrt(2))
        d = a[neighbors]-p
        d = d[np.all(np.abs(d) <= radius, axis=1)]
        if len(d):
            hist += np.histogramdd(d, bins=[bins, bins])[0]
            candidates += len(d)
    if not candidates:
        raise ValueError('No point pairs in fixed stage search')
    smooth = ndimage.gaussian_filter(hist, .7)
    peak = np.unravel_index(np.argmax(smooth), smooth.shape)
    if any(i in (0, len(bins)-2) for i in peak):
        raise ValueError('Translation vote at search boundary')
    shift = seed+np.array([(bins[i]+bins[i+1])/2 for i in peak])
    initial = shift.copy()
    for iteration in range(20):
        gate = 1.5 if iteration < 2 else CFG['train_match_gate_um']
        pairs, _ = reciprocal(a, b, shift, gate)
        if len(pairs) < CFG['minimum_training_pairs']:
            raise ValueError('Too few reciprocal training pairs: %d' % len(pairs))
        differences = a[pairs[:, 0]]-b[pairs[:, 1]]
        result = least_squares(lambda t: ((t-differences)/CFG['microns_per_pixel']).ravel(),
                               np.median(differences, axis=0), loss='soft_l1', f_scale=1.)
        change = np.linalg.norm(result.x-shift)
        shift = result.x
        if iteration >= 2 and change < 1e-7:
            break
    if np.any(np.abs(shift-seed) >= radius):
        raise ValueError('Refined translation exceeds stage search')
    pairs, residual = reciprocal(a, b, shift, CFG['train_match_gate_um'])
    return shift, pairs, residual, dict(candidate_pairs=candidates, initial_shift_um=initial.tolist(),
        vote_peak=float(smooth[peak]), iterations=iteration+1)


def stats(residual, denominator=None):
    radius = np.linalg.norm(residual, axis=-1)/CFG['microns_per_pixel']
    out = dict(pairs=len(radius), median_pixels=float(np.median(radius)) if len(radius) else None,
               p95_pixels=float(np.percentile(radius, 95)) if len(radius) else None,
               fraction_above_one_pixel=float(np.mean(radius > 1)) if len(radius) else None)
    if denominator is not None:
        out['matched_fraction_of_smaller_feature_set'] = len(radius)/max(1, denominator)
    return out
