"""Native-bead translation helpers for the within-round FOV graph.

Clouds are native XYZ microns (keys xyz_um and amplitude). No existing image
warp or decoded barcode is used in fitting. Convention: native XYZ + origin XYZ
= global XYZ; thus a global depth Z samples the native depth Z-origin_Z.
Thresholds are fixed before fitting. Failure is reported, never silently relaxed.
"""
import hashlib
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

import acquisition


_G = acquisition.current()
FOVS = ()          # set by the workflow for each fit
STAGES = {}        # FOV -> stage XY (um), set by the workflow from positions.csv
SIDES = set()      # set by the workflow for each fit
CFG = dict(microns_per_pixel=_G.microns_per_pixel, image_width_pixels=_G.frame_px,
           stage_x_sign=-1., stage_y_sign=-1.,
           amplitude_minimum=500., search_xy_um=8., search_z_um=4.,
           vote_xy_bin_um=.30, vote_z_bin_um=.5,
           fit_match_xy_um=.60, fit_match_z_um=1.5,
           validation_match_xy_um=.90, validation_match_z_um=2.,
           min_fit_pairs=30, min_holdout_pairs=20,
           min_holdout_match_fraction=.25,
           xy_median_max_pixels=1., xy_p95_max_pixels=2.,
           z_median_max_um=.5, z_p95_max_um=1.,
           reverse_xy_max_pixels=1., reverse_z_max_um=.5,
           cycle_xy_max_pixels=2., cycle_z_max_um=1.)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def seed_origin(fov):
    x, y = STAGES[fov]
    xa, ya = STAGES[acquisition.current().anchor_fov]
    # Stage axes run opposite to native camera axes (stage_x_sign,
    # stage_y_sign); established from native bead clouds, not from
    # historical image-layout transforms.
    return np.array([CFG['stage_x_sign']*(x-xa), CFG['stage_y_sign']*(y-ya), 0.])


def reciprocal_matches(a, b, translation, xy_gate, z_gate):
    """One-to-one reciprocal nearest neighbors; no fitting happens here."""
    if len(a) == 0 or len(b) == 0:
        return np.empty((0, 2), int), np.empty((0, 3), float)
    scale = np.array([xy_gate, xy_gate, z_gate])
    aa, bb = a/scale, (b+translation)/scale
    ta, tb = cKDTree(aa), cKDTree(bb)
    _, a_of_b = ta.query(bb, k=1)
    _, b_of_a = tb.query(aa, k=1)
    bi = np.arange(len(b))
    reciprocal = b_of_a[a_of_b] == bi
    residual = a[a_of_b] - (b + translation)
    accepted = reciprocal & (np.linalg.norm(residual[:, :2], axis=1) <= xy_gate)
    accepted &= np.abs(residual[:, 2]) <= z_gate
    pairs = np.column_stack([a_of_b[accepted], bi[accepted]])
    return pairs, residual[accepted]


def coarse_vote(a, b, seed, cfg):
    """Translation histogram from training points only; robust to unmatched beads."""
    limits = np.array([cfg['search_xy_um']]*2+[cfg['search_z_um']])
    binsize = np.array([cfg['vote_xy_bin_um']]*2+[cfg['vote_z_bin_um']])
    edges = [np.linspace(-r, r, int(np.ceil(2*r/s))+1)
             for r, s in zip(limits, binsize)]
    hist = np.zeros(tuple(len(e)-1 for e in edges), np.float64)
    tree = cKDTree(a/limits)
    candidate_count = 0
    # Chunking bounds peak memory for point clouds with many unrelated features.
    for start in range(0, len(b), 500):
        bb = b[start:start+500] + seed
        neighbors = tree.query_ball_point(bb/limits, np.sqrt(3.))
        differences = []
        for p, nn in zip(bb, neighbors):
            if not nn:
                continue
            d = a[np.asarray(nn)] - p
            d = d[np.all(np.abs(d) <= limits, axis=1)]
            if len(d):
                differences.append(d)
        if differences:
            differences = np.concatenate(differences)
            hist += np.histogramdd(differences, bins=edges)[0]
            candidate_count += len(differences)
    if candidate_count == 0:
        raise ValueError('No training candidate pairs inside frozen search range')
    smooth = ndimage.gaussian_filter(hist, sigma=.7)
    index = np.unravel_index(np.argmax(smooth), smooth.shape)
    correction = np.array([.5*(e[i]+e[i+1]) for e, i in zip(edges, index)])
    on_edge = any(i in (0, n-1) for i, n in zip(index, hist.shape))
    return seed+correction, dict(candidate_pairs=int(candidate_count),
        peak_smoothed_votes=float(smooth[index]), peak_raw_votes=float(hist[index]),
        correction_um=correction.tolist(), search_boundary_peak=bool(on_edge))


def fit_translation(a, b, seed, cfg):
    if min(len(a), len(b)) < cfg['min_fit_pairs']:
        raise ValueError('Insufficient training beads')
    translation, vote = coarse_vote(a, b, seed, cfg)
    if vote['search_boundary_peak']:
        raise ValueError('Training translation vote reaches frozen search boundary')
    scale = np.array([cfg['microns_per_pixel']]*2+[.5])
    # Broad initial basin, then the same fixed matching radius at every fine step.
    for iteration in range(15):
        xy = max(1.5, cfg['fit_match_xy_um']) if iteration < 2 else cfg['fit_match_xy_um']
        pairs, _ = reciprocal_matches(a, b, translation, xy, cfg['fit_match_z_um'])
        if len(pairs) < cfg['min_fit_pairs']:
            raise ValueError('Insufficient reciprocal training matches: %d' % len(pairs))
        differences = a[pairs[:, 0]] - b[pairs[:, 1]]
        fit = least_squares(lambda t: ((t-differences)/scale).ravel(),
                            np.median(differences, axis=0), loss='soft_l1', f_scale=1.,
                            max_nfev=100, ftol=1e-12, xtol=1e-12, gtol=1e-12)
        change = np.linalg.norm(fit.x-translation)
        translation = fit.x
        if iteration >= 2 and change < 1e-7:
            break
    pairs, residual = reciprocal_matches(a, b, translation,
        cfg['fit_match_xy_um'], cfg['fit_match_z_um'])
    if np.any(np.abs(translation[:2]-seed[:2]) >= cfg['search_xy_um']) or \
            abs(translation[2]-seed[2]) >= cfg['search_z_um']:
        raise ValueError('Refined translation exceeds frozen search range')
    return translation, pairs, residual, dict(vote=vote, iterations=iteration+1)


def metrics(residual, denominator, cfg):
    if not len(residual):
        return dict(pairs=0, match_fraction=0., xy_median_pixels=None,
                    xy_p95_pixels=None, z_median_um=None, z_p95_um=None)
    xy = np.linalg.norm(residual[:, :2], axis=1)/cfg['microns_per_pixel']
    zz = np.abs(residual[:, 2])
    return dict(pairs=int(len(residual)), match_fraction=float(len(residual)/max(1, denominator)),
                xy_median_pixels=float(np.median(xy)), xy_p95_pixels=float(np.percentile(xy, 95)),
                z_median_um=float(np.median(zz)), z_p95_um=float(np.percentile(zz, 95)),
                signed_median_xyz_um=np.median(residual, axis=0).tolist())


def gate_metrics(m, prefix, minimum, cfg, include_fraction=False):
    reasons = []
    if m['pairs'] < minimum:
        reasons.append('%s pairs %d < %d' % (prefix, m['pairs'], minimum))
    for name, threshold in [('xy_median_pixels', cfg['xy_median_max_pixels']),
                            ('xy_p95_pixels', cfg['xy_p95_max_pixels']),
                            ('z_median_um', cfg['z_median_max_um']),
                            ('z_p95_um', cfg['z_p95_max_um'])]:
        if m[name] is None or m[name] >= threshold:
            reasons.append('%s %s %s >= %s' % (prefix, name, m[name], threshold))
    if include_fraction and m['match_fraction'] < cfg['min_holdout_match_fraction']:
        reasons.append('%s match fraction %.3f < %.3f' %
                       (prefix, m['match_fraction'], cfg['min_holdout_match_fraction']))
    return reasons
