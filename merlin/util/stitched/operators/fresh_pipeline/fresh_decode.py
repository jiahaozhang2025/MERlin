"""Decode arrays of one preprocessed plane of the stitched volume.

Requires accepted fresh intensity optimization and exact codebook bit order.
This module never reads a production dataset or any old fitted calibration.
"""
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from fresh_optimize import sha256
import acquisition

MPP=acquisition.current().mpp
DECODE_PARAMETERS=dict(distance_threshold=.65,minimum_area=4,magnitude_threshold=1.,lowpass_sigma=0)


def load_accepted_optimization(root,manifest):
    root=Path(root).resolve()
    report=json.loads((root/'optimization.json').read_text())
    if (report.get('status')!='converged' or not report.get('convergence_passed')
            or not report.get('fresh') or report.get('reused_fitted_calibration')
            or not report.get('all_hashed_inputs_unchanged')):
        raise RuntimeError('Fresh optimization is not accepted and converged')
    if report.get('bit_names')!=manifest['bit_names']:
        raise RuntimeError('Optimization/codebook bit order mismatch')
    inputs=json.loads((root/'inputs.json').read_text())
    original=inputs['manifest']
    if original['bit_names']!=manifest['bit_names']:
        raise RuntimeError('Optimization input bit order mismatch')
    expected=inputs['input_sha256'].get(str(Path(original['codebook_path']).resolve()))
    if expected is None or sha256(manifest['codebook_path'])!=expected:
        raise RuntimeError('Codebook differs from fresh optimization input')
    old_registration=original.get('registration_manifest')
    new_registration=manifest.get('registration_manifest')
    if bool(old_registration)!=bool(new_registration):
        raise RuntimeError('Registration provenance differs from optimization')
    if old_registration:
        expected=inputs['input_sha256'].get(str(Path(old_registration).resolve()))
        if expected is None or sha256(new_registration)!=expected:
            raise RuntimeError('Registration changed after fresh optimization')
    sf=np.load(root/'scale_factors.npy',allow_pickle=False)
    bg=np.load(root/'backgrounds.npy',allow_pickle=False)
    if sf.shape!=(len(manifest['bit_names']),) or bg.shape!=sf.shape or not np.isfinite(sf).all() or not np.isfinite(bg).all() or np.any(sf<=0):
        raise RuntimeError('Invalid fresh calibration arrays')
    if not np.array_equal(sf,np.asarray(report['final_scale_factors'])) or not np.array_equal(bg,np.asarray(report['final_backgrounds'])):
        raise RuntimeError('Fresh calibration arrays disagree with accepted report')
    return sf,bg,inputs


def decode_arrays(image,support,owners,codebook,Decoder,scales,backgrounds,z_index,
                  physical_z_um,origin_xy_um,num_threads=1):
    """Canonical decode/extraction; annotations cover each whole component."""
    mask=np.asarray(support,bool).copy()
    mask[[0,-1],:]=False;mask[:,[0,-1]]=False
    decoder=Decoder(codebook)
    di,pm,traces,distances=decoder.decode_pixels(image,scales,backgrounds,
        distanceThreshold=.65,magnitudeThreshold=1.,lowPassSigma=0,
        distanceMetric='euclidean',decodeMask=mask,useGpu=False,tilingFactor=None,
        neighborNumJobs=int(num_threads),accumulatePixelTraces=True,tilingOverlap=20)
    if np.any(di[~mask]>=0):
        raise AssertionError('Canonical decoder assigned pixels outside complete support')
    frame,labels=decoder.extract_barcodes_with_index(di,pm,traces,distances,
        fov=0,cropWidth=0,zIndex=int(z_index),globalAligner=None,
        minimumArea=4,outputLabels=True,extractIntensityTraces=True)
    if np.any(labels[~mask]!=0):
        raise AssertionError('Barcode labels extend outside complete support')
    origin=np.asarray(origin_xy_um,dtype=float)
    frame['global_x']=origin[0]+frame.x.astype(float)*MPP
    frame['global_y']=origin[1]+frame.y.astype(float)*MPP
    frame['global_z']=float(physical_z_um)
    frame['physical_z_um']=float(physical_z_um)
    frame['is_blank']=frame.barcode_id.isin(set(codebook.get_blank_indexes()))
    frame['pilot_barcode_id']=[f'tile0_z{int(z_index):03d}_label{int(v)}' for v in frame.unique_id]
    mixed=(owners.min(axis=0)!=owners.max(axis=0))&mask
    seam=np.zeros(mask.shape,bool)
    for owner in owners:
        seam|=ndimage.maximum_filter(owner,size=5,mode='constant',cval=0)!=ndimage.minimum_filter(owner,size=5,mode='constant',cval=0)
    boundary=~ndimage.minimum_filter(mask,size=5,mode='constant',cval=0)
    flags=dict(mixed_source_across_bits=mixed,source_seam_within_2px=seam&mask,
               coverage_boundary_within_2px=boundary&mask)
    ids=frame.unique_id.to_numpy(dtype=int)
    for name,raster in flags.items():
        touched=np.bincount(labels.ravel(),weights=raster.ravel(),minlength=int(labels.max())+1)>0
        frame[name]=touched[ids]
    yi=np.clip(np.rint(frame.y).astype(int),0,mask.shape[0]-1)
    xi=np.clip(np.rint(frame.x).astype(int),0,mask.shape[1]-1)
    for bit in range(len(owners)):
        frame[f'source_owner_bit_{bit}']=owners[bit,yi,xi]
    if len(frame) and (not np.all(frame.z.to_numpy()==z_index) or not frame.pilot_barcode_id.is_unique):
        raise AssertionError('Unstable canonical Z index or barcode IDs')
    report=dict(z_index=int(z_index),physical_z_um=float(physical_z_um),
        acquired_pixels=int(support.sum()),decode_pixels=int(mask.sum()),
        outside_support_assigned_pixels=int(np.count_nonzero(di[~mask]>=0)),
        raw_barcodes=len(frame),raw_blank_barcodes=int(frame.is_blank.sum()),
        mixed_source_barcodes=int(frame.mixed_source_across_bits.sum()),
        seam_barcodes=int(frame.source_seam_within_2px.sum()),
        coverage_boundary_barcodes=int(frame.coverage_boundary_within_2px.sum()))
    return frame,dict(barcode_id=di,magnitude=pm,distance=distances,labels=labels,decode_mask=mask),report
