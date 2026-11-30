# confocal.json

A complete MERlin analysis for a confocal MERFISH acquisition: a deep z stack
(0.5 um planes), a constant-weight bit codebook, polyT and DAPI acquired in
their own file separately from the bit rounds, and a protein channel on a late
round.

Pass it with `-a`, together with your own data organization (`-o`), codebook
(`-c`), microscope parameters (`-m`) and positions (`-p`).

## Pipeline

    GlobalAlign ─┬───────────────────────────────────────────────┐
                 │                                               │
    PolyWarp ────┼─> Preprocess ─> Optimize1 ─> ... ─> Optimize10
                 │       ^                                       │
    HotPixels ───┼───────┘                                       v
                 │       Decode ─> Dedup ─> MoleculeThreshold ─> FilterBarcodes
                 │                                               │
                 └─> Segment ─> CleanBoundaries ─> CombineBoundaries ─> RefineCells
                        │                                        │
                        │                                        v
                        │                    Partition ─> ExportPartitioned
                        └─> SumSignal ─> ExportSumSignals
                        └─> CellMetadata          FilterBarcodes ─> ExportBarcodes

Twenty-nine tasks. Dependencies are declared by `analysis_name`, so renaming a
task means renaming it in its dependents too. Registration, preprocessing,
optimize, decode and filtering use the settings of the newest dataset run with
this pipeline. Adapt in particular `max_z_gap_um` (to the plane spacing), the
misidentification rate and all of `Segment`.

## Data organization

- Give every channel a row, including a protein channel on its own round
  (`imagingRound`, `fiducialImagingRound` and `fiducial3DImagingRound` set to
  that round). A channel the data organization does not describe is not
  registered.
- Point a separately acquired channel (polyT, DAPI) at its own file's bead
  frame: `fiducialImageType` = that file's image type, `fiducialImagingRound`
  -1, `fiducialFrame` 0. Pointed at the bit rounds' round-0 bead frame instead,
  the correlation compares a frame with itself and returns exactly (0, 0) for
  every FOV.

## Registration (`FiducialPolynomialWarp3D`)

- `rigid_only_channels`: polyT and DAPI carry beads only near the coverslip, so
  they keep their rigid offset and skip the depth fit. An acquisition without
  them leaves the list empty.
- `rigid_source` `frame`, `rigid_search_bound` 500: The rigid offset comes from
  the 2D fiducial frame alone, one correlation searched up to 500 px from zero.
  The walk into the bead stack (`rigid_plane_search`, `rigid_plane_step`,
  `rigid_walk_bound`, `rigid_walk_confirm`) is then not used. With
  `frame_and_walk` (the default) the walk refines or overrules the 2D answer,
  and `rigid_walk_confirm` makes a far first step be confirmed one step deeper,
  so a ghost peak on a dense, self-similar bead field cannot overrule it.
- `zero_below_percentile` 99: The fiducial filter keeps only the brightest 1%
  of each high-passed frame, the beads (the code default, 5, keeps 95%).
- `z_search_range` 16, `z_min_score` 0.2: z is searched up to 16 fiducial
  planes either way, and a z sample enters the fit when its correlation peak
  scores at least 0.2 (default 0.5).
- `z_polynomial_order` 1 (the default): z drift is a straight line in depth;
  in leave-one-out tests on bead stacks, order 1 predicted held-out samples
  better than order 3 on most stacks. xy stays cubic (`xy_polynomial_order` 3).
- `z_xy_refine` (on): z is sampled a second time at each depth's own xy and
  refitted, and the refined samples are kept unless fewer pass the gate. It
  rescues stacks whose xy moves by a few pixels with depth, which otherwise
  show few good z samples in `z_fit_status` although their xy fits are clean;
  `n_good_first` keeps the first pass's count.
- `xy_reject_zero_lock` (on): xy samples that read (0, 0) in stacks whose rigid
  offset is more than `xy_zero_lock_min_rigid_px` (2) from zero (the camera's
  fixed pattern on beadless planes) are left out of the xy fit; the
  `measurements` QC table marks them, `n_xy_zero_lock` in `z_fit_status` counts
  them, and `xy_rigid_fallback` marks stacks left with too few samples, which
  keep their rigid offset at every depth. `xy_zero_lock_keep_px` 1 keeps a
  flagged sample within 1 px of the line between its unflagged neighbours (a
  stack whose xy drifts through zero), and `xy_end_hold` (on) continues the
  cubic as a straight line beyond the outermost kept samples instead of
  letting it run on.
- `bspline_correction` (on): Each FOV and stack also gets a smooth field across
  the frame (a cubic B-spline, `bspline_intervals` per side) that changes with
  depth, for gel that bends across the frame; `bspline_fit_status_<fov>.csv`
  says which stacks were fitted. `bspline_end_hold` (on) holds the field at
  its value at the stack's outermost good samples: without it the field's
  depth curves run on beyond them and can reach hundreds of px at the frame
  border, which Decode's adaptive crop then trims from the whole FOV. Not with
  `affine_correction` or `rotation_task`, and not with
  `CrossFOVCompositeWarp`, which reads the registration as a translation.
  `bspline_channels` limits the field to the listed channels' stacks.
- `depth_fit` `pspline` with `z_depth_fit` and `xy_depth_fit` `polynomial`:
  only the field's coefficient curves in depth are penalised splines
  (`depth_spline_intervals` 4), a straight line unless the samples call for
  more; z and xy stay polynomials, which every sample holds.
- `max_z_fit_residual`, `max_xy_fit_residual`, `min_xy_planes_kept`: A wrong
  rigid offset shows up as a large residual of the fit on top of it; such fits
  are listed in `transformations/fit_quality_flags_<fov>.csv`.
- `per_z_slice_num_threads` x `stack_num_threads` should stay near the number
  of allocated cores.

Not used here:

- `rotation_task`: When the sample turns between rounds, give every round one
  angle. Add a `FiducialRoundRotation` task before `PolyWarp`, with the same
  filter, `rigid_*` and `z_search_range` / `z_min_score` settings, and set
  `rotation_task` to its name in `PolyWarp`:

      {"task": "FiducialRoundRotation", "module": "merlin.analysis.warp",
       "analysis_name": "RoundRotation", "parameters": {...}}

  Run `merlin -t RoundRotation --check-done` once its fragments are done and
  before `PolyWarp` (snakemake does this through the dependency).
  `round_rotation.csv` holds the round angles; `fov_rotation.csv` lists the
  FOVs whose own angle was untrusted or deviated (flagged, not corrected).
  `measure_on` `fiducial_frame` measures the angle on the 2D fiducial frames
  instead of a bead-stack plane; with `rigid_source` `frame` that registers
  surface first: surface shift, angle, surface shift again, then the depth
  fit. Not with `bspline_correction` or `CrossFOVCompositeWarp`.
- `affine_correction`: Instead of the field, a linear part per FOV and stack
  that changes with depth, for FOVs at the edge of the sample that stay off at
  the frame corners (the gel stretches or shears there);
  `affine_fit_status_<fov>.csv` says which stacks were fitted. Without
  `rotation_task` the linear part also takes up the turn of the whole sample.
  Not with `bspline_correction` or `CrossFOVCompositeWarp`.

## Preprocess

- `HotPixels` (`HotPixelMap`) finds the camera's hot pixels from raw frames
  sampled across FOVs and planes, and `hot_pixel_task` replaces them in every
  raw frame before the warp (the registration is unchanged). With more than
  one camera, list each camera's colours in `camera_colors`. `hot_pixels.csv`
  lists the pixels found.
- A Gaussian high-pass (`highpass_sigma` 2) and a low-pass (`lowpass_sigma` 1)
  after it. No deconvolution: `decon_sigma` -1 turns it off (any non-positive
  value does).

## Optimize

- Ten iterations, each from 30 random FOVs (`fov_per_iteration`, a different
  `random_seed` per iteration) and the previous iteration's scale factors,
  with the chromatic correction on and `distance_threshold` 0.6.
- Give every `Optimize` task the same `crop_width`, `adaptive_crop`,
  `adaptive_crop_channels` and `adaptive_edge_margin` as `Decode`; the scale
  factors are then measured on the pixels Decode decodes
  (`scale_factor_region` `crop`, the default).
- Optimize does not read Decode's `magnitude_threshold`; its decode pass uses
  `optimize_magnitude_threshold` (default 1.0, what Optimize has always used).

## Decode

- `distance_threshold` 0.65, `magnitude_threshold` 20, `minimum_area` 2 (the
  default).
- `crop_in_image_space` with `crop_width` 50 (the default; was 100) and
  `adaptive_crop`: only each FOV's crop region is decoded, the fixed crop
  widened on edges where the warp leaves missing data, and x, y stay in the
  full frame. At 50 px, neighbouring FOVs' decoded regions overlap by more
  than a cell at the usual ~10 % FOV overlap; keep `crop_width` at most
  (overlap - cell diameter) / 2.
- `adaptive_crop_channels` `codebook` (the default): with two libraries
  registered by one `PolyWarp`, each decode is cropped by its own bits'
  channels only.
- `resumable_z_decoding` (on): a rerun keeps the planes already decoded.
- `per_z_slice_num_threads` is the setting that scales, because z planes are
  independent. Leave `torch_num_threads` null so torch is pinned to one thread
  per plane while planes run in parallel.
- `decode_chunk_size` changes speed only; results are identical at every value.

## Segmentation

An example only: single-channel DAPI with `cpsam_v2`, segmented plane by plane
and linked across z (`cellpose_3d_stitching`). Replace it with the channels and
model suited to the tissue.

## Filtering

`AdaptiveFilterBarcodes` targets a blank-based misidentification rate (0.05).
The blank rate also falls when calls concentrate on a few abundant genes, so
check the share of the top genes before reading a low rate as good decoding.

A deep stack images most molecules on several planes, and `Decode` calls each
of them once per plane. For the target to hold per molecule, `Dedup` merges
those detections before the threshold, which is why
`remove_z_duplicated_barcodes` is false in `Decode` (it would delete detections
before they are merged). `max_z_gap_um` must be at least the plane spacing;
1.25 on 0.5 um planes also bridges one plane a molecule was not called on.
`molecule_features` `sum` forms a molecule's intensity, distance and area from
all its detections.

`MoleculeThreshold` bins intensity, distance and area 20 ways each (the
default; the former 199 / 66 / 33 overfit the blank fraction) and takes the
bin ranges from a sample of 30 FOVs (`bin_sample_fovs`); the threshold may not
overshoot toward the target (`overshoot_toward_target` false, the default). A
run made with the old bins must pin them before it is regenerated.

For a thin sample with one plane per molecule, drop `Dedup`, replace
`MoleculeThreshold` with a `GenerateAdaptiveThreshold`
(`merlin.analysis.filterbarcodes`, same settings) on `Decode`, and point
`FilterBarcodes` at `Decode`.
