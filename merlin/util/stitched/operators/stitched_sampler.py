"""Single-sampling native XYZ -> within-round mosaic -> reference mosaic.

Acquired support is tracked independently of intensity. The output-to-input
composition evaluates the new cross-round map inverse and new mosaic inverse,
then samples original native raw planes once. No production fitted task is read.
"""
import csv,hashlib,json,sys,time,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from scipy import ndimage
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import global_quadratic as gq
import acquisition
from bead_cloud import numbers

G=acquisition.current()
MPP=G.mpp

def pixel_xy(native_xyz):
 xy=np.asarray(native_xyz)[...,:2]/MPP
 # Remove floating point roundoff at exact pixel centers only; this does not
 # admit any measurable out-of-camera support or pad missing acquisitions.
 xy=np.where(np.abs(xy)<1e-9,0.,xy)
 return np.where(np.abs(xy-G.last_px)<1e-9,float(G.last_px),xy)

class NativeAcquisition:
 def __init__(self,data_dir,raw_root):
  self.data_dir=Path(data_dir);self.raw_root=Path(raw_root)
  with (self.data_dir/'dataorganization.csv').open() as f:self.organization=list(csv.DictReader(f))
  with (self.data_dir/'filemap.csv').open() as f:self.filemap=list(csv.DictReader(f))
  self.microscope=json.loads((self.data_dir/'microscope_parameters.json').read_text())
  if self.microscope['microns_per_pixel']!=MPP:raise ValueError('Unexpected pixel calibration')
  self.movies={};self.schedules={};self.schedule_provenance={};self.raw_stats={}
 def bit_row(self,bit):
  return next(r for r in self.organization if r['readoutName']==bit)
 def movie_path(self,row,fov):
  entry=next(r for r in self.filemap if int(r['fov'])==fov and int(r['imagingRound'])==int(row['imagingRound']) and r['imageType']==row['imageType'])
  return self.raw_root/Path(entry['imagePath']).name
 def frame_grid(self,row,fov):
  path=self.movie_path(row,fov);frames=numbers(row['frame']).astype(int)
  if path not in self.schedules:
   xml=path.with_suffix('.xml');doc=ET.parse(xml)
   values=[e.text for e in doc.iter() if e.tag=='z_offsets']
   if len(values)!=1:raise ValueError(f'Expected one acquisition Z schedule: {xml}')
   zs=np.array([float(x) for x in values[0].split(',')])
   h,w=self.microscope['image_dimensions']
   if len(zs)!=path.stat().st_size//(h*w*2):raise ValueError('XML andDAXframecounts differ')
   self.schedules[path]=zs
   self.schedule_provenance[str(xml)]={'sha256':hashlib.sha256(xml.read_bytes()).hexdigest(),
    'frame_count':len(zs),'interpretation':'Recorded targetZschedule; not independent encoder measurement'}
  zs=self.schedules[path][frames]
  if len(zs)<2 or np.any(np.diff(zs)<=0):raise ValueError('Signal physicalZschedule must be increasing')
  return frames,zs
 def movie(self,row,fov):
  path=self.movie_path(row,fov)
  if path not in self.movies:
   h,w=self.microscope['image_dimensions'];framebytes=h*w*2
   if path.stat().st_size%framebytes:raise ValueError('Incomplete raw movie')
   self.raw_stats[path]=(path.stat().st_size,path.stat().st_mtime_ns)
   self.movies[path]=np.memmap(path,dtype='<u2',mode='r',shape=(path.stat().st_size//framebytes,h,w))
  return self.movies[path]
 def plane(self,row,fov,frame):
  p=self.movie(row,fov)[int(frame)]
  if self.microscope.get('transpose'):p=p.T
  if self.microscope.get('flip_horizontal'):p=p[:,::-1]
  if self.microscope.get('flip_vertical'):p=p[::-1,:]
  return p
 def sample(self,row,fov,native_xyz):
  """Linear XY and physical-Z sampling; never declares clipped depths valid."""
  shape=native_xyz.shape[:-1];p=np.asarray(native_xyz).reshape(-1,3)
  frames,zs=self.frame_grid(row,fov)
  if len(frames)!=len(zs) or np.any(np.diff(zs)<=0):raise ValueError('Bad signal frame/Z ordering')
  xy=pixel_xy(p)
  valid=np.isfinite(p).all(1)&(xy[:,0]>=0)&(xy[:,0]<=G.last_px)&(xy[:,1]>=0)&(xy[:,1]<=G.last_px)&(p[:,2]>=zs[0])&(p[:,2]<=zs[-1])
  output=np.zeros(len(p),np.float32)
  if np.any(valid):
   inds=np.flatnonzero(valid); pp=p[valid]; coords=xy[valid]
   upper=np.searchsorted(zs,pp[:,2],side='right');upper=np.clip(upper,1,len(zs)-1);lower=upper-1
   fraction=(pp[:,2]-zs[lower])/(zs[upper]-zs[lower])
   vals=np.zeros(len(pp),np.float32)
   for indexes,weights in [(lower,1-fraction),(upper,fraction)]:
    for zi in np.unique(indexes[weights>0]):
     keep=(indexes==zi)&(weights>0)
     plane=self.plane(row,fov,frames[zi])
     values=ndimage.map_coordinates(plane.astype(np.float32),[coords[keep,1],coords[keep,0]],order=1,mode='constant',cval=0,prefilter=False)
     vals[keep]+=values*weights[keep]
   output[inds]=vals
  return output.reshape(shape),valid.reshape(shape)

def reference_grid(origin_xy_um,z_um,shape,halo=0):
 yy,xx=np.mgrid[-halo:shape[0]+halo,-halo:shape[1]+halo]
 return np.stack([origin_xy_um[0]+xx*MPP,origin_xy_um[1]+yy*MPP,np.full(xx.shape,z_um)],axis=-1)

def canonical_preprocessor(fork):
 sys.path.insert(0,str(fork))
 from merlin.analysis.preprocess import DeconvolutionPreprocess
 p=object.__new__(DeconvolutionPreprocess)
 p.parameters=dict(highpass_sigma=3,fft_highpass_sigma=0,lowpass_sigma=1,decon_sigma=2,decon_iterations=5,
  decon_filter_size=9,deconvolve_after_highpass=True,threshold_subtract_n=0.,threshold_subtract_mode='none',lowpass_after_deconvolution=False,decon_method='lucyrichardson',fft_highpass_clip=True)
 p._highPassSigma=3;p._fftHighPassSigma=0;p._fftTransfer=None;p._lowPassSigma=1
 p._deconSigma=2;p._deconIterations=5;p._fftHighPassClip=True;p._thresholdSubtractN=0.;p._thresholdSubtractMode='none'
 return p
