"""Acquisition geometry of one stitched run.

Nothing here is specific to a dataset. Preflight measures every value from the
run's own metadata (microscope_parameters.json, filemap.csv and the fiducial
depth schedule in dataorganization.csv), takes the anchor FOV from the analysis
configuration, and records the result under 'geometry' in inventory.json.
Scripts read it from there on first use; tests and preflight set it with use().
"""
import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Geometry:
    microns_per_pixel: float
    frame_px: int            # square camera frames, frame_px x frame_px pixels
    fovs: tuple              # source FOV ids, numbered 0..n-1
    anchor_fov: int          # its round-0 camera frame defines the global frame
    z_um: tuple              # (first, last) fiducial plane depth, um

    def __post_init__(self):
        object.__setattr__(self, 'fovs', tuple(int(f) for f in self.fovs))
        object.__setattr__(self, 'z_um', tuple(float(z) for z in self.z_um))
        if list(self.fovs) != list(range(len(self.fovs))):
            raise ValueError('Source FOVs must be numbered 0..n-1')
        if self.anchor_fov not in self.fovs:
            raise ValueError('The anchor FOV must be one of the source FOVs')
        if self.microns_per_pixel <= 0 or self.frame_px <= 1 or not self.z_um[0] < self.z_um[1]:
            raise ValueError('Invalid acquisition geometry')

    @property
    def mpp(self):
        return self.microns_per_pixel

    @property
    def last_px(self):
        """Largest valid pixel coordinate along either camera axis."""
        return self.frame_px-1

    @property
    def width_um(self):
        return self.frame_px*self.microns_per_pixel

    @property
    def fov_count(self):
        return len(self.fovs)

    def as_dict(self):
        d = asdict(self)
        d['fovs'], d['z_um'] = list(self.fovs), list(self.z_um)
        return d


_current = None


def use(geometry):
    """Set the geometry for this process (preflight and tests)."""
    global _current
    _current = geometry if isinstance(geometry, Geometry) else Geometry(**geometry)
    return _current


def from_inventory(inventory):
    if 'geometry' not in inventory:
        raise ValueError('inventory.json has no acquisition geometry; rerun preflight')
    return Geometry(**inventory['geometry'])


def current():
    """The run's geometry, read once from <run>/inventory.json."""
    global _current
    if _current is None:
        from stitched_config import ROOT
        _current = from_inventory(json.loads((Path(ROOT)/'inventory.json').read_text()))
    return _current


def depth_bins(count=6, geometry=None):
    """Equal depth bins from 0 to the deepest fiducial plane, for QA summaries."""
    top = (geometry or current()).z_um[1]
    width = top/count
    return [(i*width, (i+1)*width) for i in range(count)]
