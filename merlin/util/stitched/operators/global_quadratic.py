"""Alignment-only global quadratic candidate, with a new spatial holdout.

Public mapping functions accept any (...,3) XYZ-micron array:
    apply_global(native_points, fov, model_json_dict)
    inverse_global(global_points, fov, model_json_dict)
Native means the camera orientation already applied by bead_cloud.py. A source
image must be sampled in that orientation, using the returned per-pixel XYZ.
This module never launches decoding or modifies an existing analysis.
"""
import numpy as np

import acquisition
import fit_graph as fg


FOVS = fg.FOVS     # set by the workflow for each fit
SIDE_EDGES = []    # set by the workflow for each fit
FEATURE_NAMES = ['1', 'qx', 'qy', 'qz', 'qx2', 'qy2', 'qx_qy']


def basis(points, center, scale):
    q = (points-center)/scale
    return np.stack([np.ones(q.shape[:-1]), q[..., 0], q[..., 1], q[..., 2],
                     q[..., 0]**2, q[..., 1]**2, q[..., 0]*q[..., 1]], axis=-1)


def apply_global(points, fov, model):
    """Native camera XYZ microns -> anchor-FOV global XYZ microns."""
    points = np.asarray(points, float)
    entry = model['models'][str(fov)]
    if points.shape[-1] != 3:
        raise ValueError('Expected (...,3) XYZ-micron coordinates')
    features = basis(points, np.asarray(model['normalization']['center_xyz_um']),
                     np.asarray(model['normalization']['scale_xyz_um']))
    return points + np.asarray(entry['stage_origin_xyz_um']) + features@np.asarray(entry['coefficients_7x3_um'])


def inverse_global(points, fov, model, tolerance_um=1e-7, max_iterations=40):
    """Global -> native XYZ by fixed point; fails if a map cannot be inverted.

    The gate on the displacement Jacobian ensures contraction for an accepted
    model. No camera-edge or Z-range clipping is performed: the renderer must
    mark a sample invalid when its native coordinates lie outside real data.
    """
    points = np.asarray(points, float)
    entry = model['models'][str(fov)]
    target = points - np.asarray(entry['stage_origin_xyz_um'])
    native = target.copy()
    center = np.asarray(model['normalization']['center_xyz_um'])
    scale = np.asarray(model['normalization']['scale_xyz_um'])
    coefficients = np.asarray(entry['coefficients_7x3_um'])
    if not points.size:
        return native
    for _ in range(max_iterations):
        updated = target-basis(native, center, scale)@coefficients
        error = np.max(np.abs(updated-native))
        native = updated
        if error < tolerance_um:
            return native
    raise RuntimeError('Inverse map did not converge for FOV%s; max update %.6g um' % (fov, error))


def jacobian(points, fov, model):
    points = np.asarray(points, float)
    scale = np.asarray(model['normalization']['scale_xyz_um'])
    center = np.asarray(model['normalization']['center_xyz_um'])
    q = (points-center)/scale
    beta = np.asarray(model['models'][str(fov)]['coefficients_7x3_um'])
    result = np.broadcast_to(np.eye(3), (*points.shape[:-1], 3, 3)).copy()
    result[..., :, 0] += (beta[1]+2*q[..., 0, None]*beta[4]+q[..., 1, None]*beta[6])/scale[0]
    result[..., :, 1] += (beta[2]+2*q[..., 1, None]*beta[5]+q[..., 0, None]*beta[6])/scale[1]
    result[..., :, 2] += beta[3]/scale[2]
    return result


def new_spatial_split(a, b, seed, cfg):
    """Frozen before the quadratic fit: outer 20% slabs held out, center trains."""
    width = cfg['image_width_pixels']*cfg['microns_per_pixel']
    lo = np.maximum([0., 0., a[:, 2].min()], np.array([0., 0., b[:, 2].min()])+seed)
    hi = np.minimum([width, width, a[:, 2].max()], np.array([width, width, b[:, 2].max()])+seed)
    # Four side neighbors only: choose the longer XY overlap dimension.
    axis = int(np.argmax((hi-lo)[:2]))
    left, right = lo[axis]+.20*(hi[axis]-lo[axis]), lo[axis]+.80*(hi[axis]-lo[axis])
    guard = cfg['search_xy_um']+cfg['validation_match_xy_um']
    expansion = np.array([cfg['search_xy_um']]*2+[cfg['search_z_um']])

    def select(p):
        inside = np.all((p >= lo-expansion) & (p <= hi+expansion), axis=1)
        train = inside & (p[:, axis] > left+guard) & (p[:, axis] < right-guard)
        holdout = inside & ((p[:, axis] <= left) | (p[:, axis] >= right))
        return np.flatnonzero(train), np.flatnonzero(holdout)
    ta, ha = select(a); tb, hb = select(b+seed)
    assert not np.intersect1d(ta, ha).size and not np.intersect1d(tb, hb).size
    return ta, tb, ha, hb, dict(axis='xy'[axis], boundaries_um=[float(left), float(right)],
        guard_um=guard, training_counts=[len(ta), len(tb)], heldout_counts=[len(ha), len(hb)],
        nominal_overlap_low_um=lo.tolist(), nominal_overlap_high_um=hi.tolist(),
        rule='Held out: outer20% at either end of longXY overlap axis. Train:center60% minus guardbands.')


def assess(clouds, edges, model, archive, cfg):
    reasons, evidence = [], []
    for e in edges:
        k, n = e['k'], e['n']; key = '%s_%s_' % (k, n)
        record = {name: val for name, val in e.items() if name not in ['training_pairs', 'heldout_pairs']}
        for split in ['training', 'heldout']:
            pair = e[split+'_pairs']
            residual = apply_global(clouds[k][pair[:, 0]], k, model)-apply_global(clouds[n][pair[:, 1]], n, model)
            metrics = fg.metrics(residual, min(e['spatial_split'][split+'_counts']), cfg)
            record['quadratic_'+split] = metrics
            archive[key+'quadratic_'+split+'_residual_xyz_um'] = residual
            archive[key+split+'_native_a_xyz_um'] = clouds[k][pair[:, 0]]
            archive[key+split+'_native_b_xyz_um'] = clouds[n][pair[:, 1]]
            minimum = cfg['min_fit_pairs'] if split == 'training' else cfg['min_holdout_pairs']
            reasons += ['%s-%s %s' % (k, n, reason) for reason in fg.gate_metrics(metrics, split, minimum, cfg, split == 'heldout')]
        evidence.append(record)
    width = cfg['image_width_pixels']*cfg['microns_per_pixel']
    depth = acquisition.current().z_um[1]
    xx, yy, zz = np.meshgrid(np.linspace(0, width, 17), np.linspace(0, width, 17),
                             np.linspace(0, depth, 5), indexing='ij')
    grid = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
    jacobians = {}
    for fov in FOVS:
        jj = jacobian(grid, fov, model)
        det, sv = np.linalg.det(jj), np.linalg.svd(jj, compute_uv=False)
        contraction = np.linalg.svd(jj-np.eye(3), compute_uv=False)[:, 0]
        back = inverse_global(apply_global(grid, fov, model), fov, model)
        inverse_error = float(np.max(np.linalg.norm(grid-back, axis=1)))
        passed = det.min() > .95 and det.max() < 1.05 and sv.min() > .97 and sv.max() < 1.03
        passed &= contraction.max() < .05 and inverse_error < 1e-5
        jacobians[str(fov)] = dict(determinant_min=float(det.min()), determinant_max=float(det.max()),
            singular_value_min=float(sv.min()), singular_value_max=float(sv.max()),
            displacement_jacobian_norm_max=float(contraction.max()), inverse_error_max_um=inverse_error,
            passed=bool(passed), sample_grid='17x17XY across complete camera;5Z across0..%gum' % depth)
        if not passed:
            reasons.append('FOV%s camera-wide Jacobian or inverse gate failed' % fov)
    if not model['optimization']['success']:
        reasons.append('Optimizer did not converge')
    return dict(status='EXPLORATORY_ALIGNMENT_PASS' if not reasons else 'FAIL', reasons=reasons,
        edges=evidence, camera_grid_jacobians=jacobians,
        frozen_jacobian_gates=dict(determinant=[.95, 1.05], singular_values=[.97, 1.03],
            displacement_jacobian_norm_max=.05, inverse_error_max_um=1e-5),
        interpretation='Passing supports review of this alignment candidate only; no decoding is authorized by this script.')
