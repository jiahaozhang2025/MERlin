"""Archived segmentation masks reused in the stitched frame.

Archive layout (the mask_archive configuration entry):
  data/positions.csv                     stage positions of the segmented FOVs
  segmentation/aff_constants.json        per-FOV crop origins (stage um)
  segmentation/offsets.json              per-FOV and pairwise mask offsets ('own', 'pairs')
  segmentation/fragments.csv             stack, label -> cell_uid
  segmentation/cells.csv                 one row per cell_uid, 1..n
  segmentation/cells/cells_NN.csv        per-FOV fragment centres (cx_ds, cy_ds, cz_ds, nvox)
  segmentation/masks/masks_NN.npz        per-FOV label stack 'masks', planes x rows x columns
Masks may be downsampled in XY by an integer factor; the depth of mask plane 0
and the plane step come from the configuration (mask_first_plane_um,
mask_plane_step_um). Existing cell identities, offsets and candidate order are
preserved. Out-of-depth points are left unassigned, never clipped.
"""
import zipfile
from pathlib import Path

import numpy as np

import acquisition

OFFSETS = 'segmentation/offsets.json'
FRAGMENTS = 'segmentation/fragments.csv'
CELLS = 'segmentation/cells.csv'


def mask_path(archive, fov):
    return Path(archive)/f'segmentation/masks/masks_{fov:02d}.npz'


def mask_layout(archive, config, geometry=None):
    """Mask stack shape, XY downsampling and plane depths, read from the archive header."""
    g = geometry or acquisition.current()
    with zipfile.ZipFile(mask_path(archive, g.fovs[0])) as z, z.open('masks.npy') as f:
        version = np.lib.format.read_magic(f)
        reader = {(1, 0): np.lib.format.read_array_header_1_0, (2, 0): np.lib.format.read_array_header_2_0}[version]
        shape, _, dtype = reader(f)
    planes, rows, columns = shape
    downsample = g.frame_px//columns
    if rows != columns or downsample*columns != g.frame_px:
        raise ValueError('Mask planes must be square and an integer downsampling of the camera frame')
    for name in ['mask_first_plane_um', 'mask_plane_step_um']:
        if not isinstance(config.get(name), (int, float)):
            raise ValueError('Configuration needs %s for the mask archive' % name)
    first, step = float(config['mask_first_plane_um']), float(config['mask_plane_step_um'])
    return dict(planes=int(planes), size_px=int(columns), downsample=int(downsample), dtype=str(dtype),
                first_plane_um=first, plane_step_um=step, last_plane_um=first+step*(planes-1))


def plane_index(native_z, layout, dz=0):
    """Nearest mask plane of native depths (um); dz is the archive's global plane offset."""
    return np.rint((native_z-layout['first_plane_um'])/layout['plane_step_um']+dz)


def plane_depth(index, layout, dz=0):
    """Native depth (um) of (fractional) mask plane indices."""
    return index*layout['plane_step_um']+layout['first_plane_um']-dz*layout['plane_step_um']


def candidate_catalog(offsets, fovs=None):
    catalog = {k: [] for k in (acquisition.current().fovs if fovs is None else fovs)}
    for k, v in offsets['own'].items():
        if v and v.get('t'):
            catalog[int(k)].append((int(k), *v['t'], v.get('how', 'unknown')))
    for key, v in offsets['pairs'].items():
        k, j = map(int, key.split('_'))
        catalog[k].append((j, *v['t'], v.get('how', 'unknown')))
    return catalog
