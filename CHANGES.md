# Changes from the `gpu_decoding` fork

Compared with `aaronhalpern/MERlin:gpu_decoding` at commit
`15ce55f919eed7e986c7a9c79eb59ef41f39e1c8`. Contributed work is marked
(from ...). [DETAILED_WALKTHROUGH.md](DETAILED_WALKTHROUGH.md) explains why each
major change was made.

## Major changes

### Decode (`merlin/analysis/decode.py`, `merlin/util/decoding.py`)

- `Decode` now selects the accelerated CPU pipeline by default. The
  [detailed walkthrough](DETAILED_WALKTHROUGH.md#decode) covers installation,
  compatibility and the previous settings. The [timing comparison](DETAILED_WALKTHROUGH.md#decode-speed-across-versions)
  separates complete fields from smaller regions and reports where calls differ.
  - `decode_row_strip_height` defaults to `"auto"`. Compatible 2D translations
    and local filters run in 256-row strips. Other preprocessing recipes
    keep full planes, including depth registration and deconvolution.
  - For eligible uint16 channels, Decode feeds chromatically corrected
    rows directly into round translation. Both bilinear interpolations
    retain double precision. Ambiguous clipping uses the full corrected
    frame. Rebuild the native extension to enable this automatically.
  - `single_pass_warp` defaults to `false`. Enabling it in Decode combines
    the two coordinate transforms before sampling and can change barcode
    calls. [See the comparison](DETAILED_WALKTHROUGH.md#single-pass-warp).
  - Adjacent strips reuse translated rows that both strips need for
    filtering. Decode saves these rows before filtering to preserve the
    original values. AVX-512 builds also check the corrected pixel range
    in four independent groups. The analysis settings stay the same.
  - On supported AVX-512 CPUs, the Gaussian filter processes up to 384
    columns at a time when writing a decoder band. Smaller row buffers
    and reuse of neighboring pixels reduce memory traffic. The OpenCV
    rounding checks and fallback still apply. No new settings are needed.
  - `decode_read_threads` defaults to 4. A sequential strip run reads ahead
    from local DAX files, with at most one extra raw plane in flight.
    Setting this to 0 disables read-ahead.
  - `distance_metric` still defaults to `dot_product`. Untiled CPU tasks
    default to `dot_product_backend` set to `sparse`, with a native kernel
    for four on-bits per word and a blocked PyTorch fallback. Tasks requesting
    a GPU, tiling or other metrics retain their previous matching path.
  - The sparse kernel uses reciprocal multiplication for calibration when
    two bounds give the same float32 result. Ambiguous groups use division.
    Strip decoding writes optional per-bit traces into the final plane,
    avoiding an intermediate copy. Rebuild the native extension to use
    the new calibration kernel.
  - Decode now accepts [experimental pixel scoring](docs/analysis/standard.md#experimental-pixel-scoring)
    with `dot_product_backend` set to `fused`. It combines float32 calibration,
    weight-four matching and distance calculation. The altered rounding can
    change calls near a tie or cutoff. The default remains `sparse` on
    compatible CPU analyses.
  - `decode_chunk_size` defaults to 2,048 for `sparse` and `fused` and 8,192 for
    other backends. Explicit and saved chunk sizes are preserved.
  - `spot_extraction_backend` defaults to `grouped`. It reuses the pixels
    of each connected component for all measurements, including optional
    per-bit traces. When no label image is requested, the rebuilt native
    extension counts areas while labeling and preserves the original spot
    IDs. With global alignment, pandas can reuse the finished columns.
    NumPy handles unsupported inputs.
  - `barcode_write_backend` defaults to `batched` for Decode. It writes
    numeric HDF5 tables in bounded batches. Row labels are preserved.
    Select `pandas` to build an auxiliary search index on new tables.
    Rebuilding the native extensions enables single-pass row packing for
    standard tables. The [output guide](docs/analysis/standard.md#choosing-what-to-store-per-barcode)
    explains when the 15 common columns suffice and when to keep per-bit
    intensities.
  - The optional [compact writer](docs/analysis/standard.md#optional-compact-barcode-files)
    stores constant metadata once per batch and stores varying columns
    separately. MERlin can read both layouts. Leave the default writer
    enabled for direct pandas HDF5 access.
  - The optional [packed writer](docs/analysis/standard.md#packing-sparse-intensity-traces)
    keeps a bitmap and the exact nonzero words for sparse per-bit traces.
    Packed files need an updated MERlin reader. Existing files and the
    default writer keep their original layouts.
  - New compact and packed files use a 13-column filter summary plus
    optional traces. Set `barcode_summary` to `full` to keep
    `max_intensity` and `mean_distance`. The writer saves scale and
    offset in place of global x or y arrays only when the reader can
    reconstruct every coordinate bit for bit.
  - Fresh compact and packed Decode runs defer standard global x and y
    calculations to the reader. Filter summaries also skip computing peak
    magnitude and mean distance in the native and NumPy spot extractors.
    Rebuild the optional `_spot_groups` extension for the native speedup.
- `softmax_temperature`: Controls optional softmax top-1 probabilities for
  machine-learning and confidence-based workflows.
- `crop_in_image_space` (default true): Cuts each FOV to its crop region before
  decoding, so pixels outside are never decoded; barcode x, y are written in
  the full frame (the crop corner is added back). Off: the whole frame is
  decoded and only `crop_width` is filtered.
- `crop_width`: One integer for every edge or `[top, bottom, left, right]`;
  each edge is cropped by max(its `crop_width`, its adaptive margin). Default
  50 px (was 100), so neighbouring FOVs' decoded regions overlap by more than a
  cell; datasets generated with the old default must pin 100 before
  regenerating.
- `adaptive_crop`: Defaults to excluding each FOV's unaligned warp margins so
  invalid image regions do not contaminate barcode extraction; the margins come
  from the warp's corner displacements, so rotated transforms are covered.
- `adaptive_crop_channels`: `codebook` (default) takes the adaptive margin from
  the decode codebook's own data channels only, so each library gets its own
  crop; `all` uses every warp transformation (the previous behaviour).
- `adaptive_edge_margin` (default 2 px, image space): Drops the barcodes within
  that distance of an edge whose crop the adaptive margin set (missing data
  just outside), where the cut leaves molecule fragments; edges set by the
  fixed `crop_width` are left alone.
- `crop_bounds_<fov>.json`: Decode records each FOV's crop (bounds, fixed and
  adaptive margins, channels, the edge margin and the kept barcode bounds);
  read with `get_crop_record`, `get_crop_bounds` or `get_crop_bounds_table`.
- Decode tasks saved before `adaptive_crop_channels` and `adaptive_edge_margin`
  load with their defaults, so a fragment rerun uses the new region; an
  analysis that must match an older decode sets `all` and 0.

### Registration (`merlin/analysis/warp.py`, `merlin/analysis/depth.py`, `merlin/util/depth.py`, [depth-warp](https://github.com/jiahaozhang2025/depth-warp))

- Standard 2D `FiducialCorrelationWarp` now registers each distinct fiducial
  file and frame once per FOV and reuses the reference Fourier transform.
  Channels keep their original output order and individual metrics. Windowed
  and 3D registration retain their existing behavior.
- `FiducialDepthWarp3D` (replaces `FiducialCorrelationWarp3D`): Registers
  every round to the first in three dimensions, per FOV and fiducial stack, for
  gel-embedded thick samples whose drift changes with depth. Every channel the
  data organization describes is registered. Options under Minor changes.
  - Source: [jiahaozhang2025/depth-warp](https://github.com/jiahaozhang2025/depth-warp),
    installed with MERlin. It holds the computations, one module per step,
    with the polynomial and spline depth curves as separate implementations
    (`PolynomialCurve`, `SplineCurve`). MERlin keeps the tasks
    (`merlin/analysis/depth.py`) and, in `merlin/util/depth.py`, the choice of
    each step's curve from the options, the reading of the bead planes and
    the tables.
  - Named `FiducialPolynomialWarp3D` in `merlin/analysis/warp.py` until
    2026-11-30. Both still load, so existing analysis files and analyses run
    before the move work unchanged.
  - Rigid offset from the 2D fiducial frame, refined or overruled by a walk
    into the bead stack (`rigid_source`, `rigid_walk_confirm`);
    `rigid_only_channels` keep it at every depth.
  - Depth drift: z measured plane by plane by correlating the bead stacks, then
    xy at each corrected depth within a bound of the rigid offset; each a
    robustly trimmed curve in depth, a polynomial or a penalised spline
    (`depth_fit`). Weak or railed z samples are dropped, and a stack left with
    too few takes the same round's z curve from neighbouring FOVs.
    `z_xy_refine` samples z again at each depth's own xy; `xy_reject_zero_lock`
    drops xy samples locked on the camera's fixed pattern, and `xy_end_hold`
    straightens xy beyond the kept samples (all three off by default).
  - In-plane models, all off by default: one angle per round (`rotation_task`,
    from `FiducialRoundRotation`); per FOV and stack, either a 2x2 linear part
    (`affine_correction`) or a smooth B-spline field across the frame
    (`bspline_correction`), each changing with depth and fitted from tile
    displacements at the xy sample depths; `bspline_end_hold` holds the field
    beyond the stack's good samples.
  - One resampling applies the whole transform. The table keeps
    `xshift`/`yshift` as the frame centre's displacement and adds each model's
    columns; Decode's adaptive crop reads the field's displacement at the
    border. `z_fit_status`, `fit_quality_flags`, `rotation_status`,
    `affine_fit_status` and `bspline_fit_status` say which stacks were fitted,
    substituted or flagged.
- `FiducialRoundRotation` (new task; source: depth-warp's `roundangle`): One
  in-plane angle per imaging round, shared by all FOVs, for PolyWarp's
  `rotation_task`; the only rotation estimate. Per FOV and fiducial stack, a
  rigid angle on one shallow bead plane (`measure_plane`): coarse shift, depth
  match, snr-weighted tile fit
  (`rotation_tiles`, `rotation_tile_min_snr`, `rotation_min_tiles`),
  `refine_passes` residual passes; angles beyond `rotation_max_degrees` are
  untrusted, and a scale is recorded as a diagnostic only. `finalize()` takes
  the median over trusted FOVs and flags FOVs that are untrusted or deviate
  (`deviation_min_degrees`, `deviation_robust_sd`): `round_rotation.csv`,
  `fov_rotation.csv`, `first_plane_rotation_<fov>.csv`.
- `CrossFOVCompositeWarp` (from Lida Cheng): Fills the margins that stage drift
  moved out of a FOV's frame with the same tissue imaged by the neighbouring FOV.
  `fill_threshold` (planes shifted by at most this are not filled) defaults to
  the decode `crop_width` default, 50 (was 100); keep it at most the
  `crop_width` of the tasks that decode the warp's images. A PolyWarp with
  `rotation_task` or `affine_correction` is refused.

### Optimize (`merlin/analysis/optimize.py`)

- `optimize_backend` defaults to `auto`. Compatible CPU jobs reuse Decode's
  row strips and sparse or blocked dot products. Standard 2D fragments
  sample registered raw neighborhoods from the same readouts, batch the
  radial fits and measure scale factors in groups of equally sized spot
  bounding boxes. Set it to `legacy` for the previous execution path.
- With `scale_factor_region: "crop"`, compatible 2D fragments match only
  pixels inside the calibration window, reuse spot labels, and retain
  intensity traces for the fit. Segmentation masks, full-frame calibration
  and diagnostic TIFFs keep full-frame matching.
- `optimize_read_threads` defaults to 0 for synchronous reads. Set it to 4
  to stage one upcoming DAX plane during matching and calibration.
  Repeated draws within a round share work while retaining separate outputs
  and their original weight in the calibration.
- Each OptimizeLoop worker loads the previous calibration and prepares
  the decoder once per round. It computes adaptive margins once per field
  in that batch. Optimize and Decode load the 2D registration table once
  per strip-processed plane and reuse the sparse codebook plan across bands.
- The optional cross-round cache for filtered reference channels stays
  off by default (`reference_cache_mib` = 0). In the [single-worker
  benchmark](DETAILED_WALKTHROUGH.md#optimize), an 800 MiB cache used
  more CPU time and memory without improving elapsed time. All filtered
  barcode records matched.
- The optional `_spot_fit` extension samples and fits registered raw spot
  windows. Singular fits use the scalar reference calculation.
- Fragment timing now includes chromatic measurements and diagnostic TIFFs.
- `finalize()`: Computes shared scale factors, backgrounds, barcode counts, and
  chromatic corrections once instead of repeating them in downstream tasks.
- `chromatic_from_fragments`: Defaults to collecting chromatic displacement
  samples during enabled chromatic optimization and pooling one final fit.
- `chromatic_on_preprocessed` selects filtered pixels for chromatic sampling.
  This changes the measured positions and remains off by default.
- `chromatic_threads`: Parallelizes FOV/z chromatic sampling only when
  `chromatic_from_fragments` is disabled.
- `OptimizeLoop`: Declares a chain of optimize iterations once in the analysis
  json; it expands into ordinary `OptimizeIteration` tasks and runs them in order.
- `ImageScaleFactors`: New task that estimates per-bit scale factors and
  backgrounds from the preprocessed images alone, without decoding.
- Per-bit bias freeze (`bias_freeze_reference`): Rolls back a bit's scale-factor
  update when it moves the bit's gene-abundance bias further from a reference.
- `scale_factor_region` (default `crop`): The scale factors, backgrounds,
  barcode counts, stored barcodes and chromatic samples come only from the
  decoded pixels inside each FOV's crop region, as an image-space Decode keeps
  them. `full_frame` is the previous behaviour (every decoded pixel; barcodes
  kept by centroid, ends included, 1 px wider than Decode's region). Tasks
  saved before the option load as `crop`, so rerun fragments of an older run
  would mix the two; an analysis that must match one pins `full_frame`.

### Per-bit alignment (`merlin/analysis/rawcalibration.py`, `merlin/util/bitregistration.py`)

Opt-in tasks; nothing changes unless an analysis lists them
([docs/analysis/bit_alignment.md](docs/analysis/bit_alignment.md)).

- `OptimizeBitAlignment`: Fits one xy shift per bit for each (fov, z) from the
  decoded molecules' positions in their ON bits; a plane whose shifts do not
  lower the held-out (checkerboard tile) error gets none.
- `BitAlignedWarp`: The base warp with those shifts composed into the codebook
  channels' transformations (still one resampling); refuses a base warp that
  moves with depth. `apply_bit_alignment`, `common_support_with_bit_alignment`.
- `OptimizeRawCalibration`: Freezes an Optimize run's chromatic map, absolute
  scale factors and backgrounds (checksummed) for the two tasks above and the
  aligned Decode; needs `normalize_scale_factors` false.
- `PooledRawHistogram`: Adaptive threshold that bins only after every selected
  fov has decoded.
- Decode takes its adaptive crop from a warp's `get_crop_transformations` when
  it has one (only `BitAlignedWarp`).

### Preprocess (`merlin/analysis/preprocess.py`)

- `fft_highpass_sigma`: Applies FFT-space high-pass filtering to remove broad
  background artifacts before decoding.
- `HotPixelMap` (`merlin/analysis/hotpixel.py`): New task that finds the
  camera's hot pixels from raw frames sampled across FOVs and planes (a pixel
  above its 5 x 5 median in the median frame of at least two channels of one
  camera). `sample_fovs`, `sample_planes`, `data_channels` choose the frames;
  `excess_threshold` (50), `median_filter_size` (5), `min_channels` (2) the
  test; `camera_colors` lists each camera's colours (default one camera);
  `hot_pixels.csv` lists the pixels.
- `hot_pixel_task` (`DeconvolutionPreprocess`, off by default): Replaces those
  pixels in every raw frame by the median of their non-hot 3 x 3 neighbours
  (wider up to `replace_max_radius` when all are hot), in camera space before
  the depth blend and the warp (`get_aligned_image`'s new `hotPixels`
  argument); the warp task is unchanged.

### Barcode filtering (`merlin/analysis/filterbarcodes.py`)

- `GenerateAdaptiveThreshold` now shares the filter's exact bin lookup for
  floating-point intensities and distances, including on existing tables.
- `write_threshold_cache` on Decode saves a compressed four-column copy
  next to each barcode table. The standard analysis example enables it.
  Other workflows default to off. Missing or stale caches fall back to
  the original barcode table.
- Pooled `AdaptiveFilterBarcodes` can store a one-bit selection per
  Decode row with `barcode_write_backend` set to `reference`. The default
  remains a standalone table. The reference reader preserves row order,
  labels and values, checks for missing or changed source files and
  supports the usual MERlin barcode queries. See
  [Filter05 options](docs/analysis/standard.md#save-only-the-rows-selected-by-filter05).
- `AdaptiveFilterBarcodes` now filters standard pooled PyTables data in
  batches. It builds a DataFrame only for surviving rows, preserves
  duplicate row labels and builds the normal index on the output table.
  The default `filter_backend` is `auto`. Set it to `legacy` for the
  previous whole-field implementation. Location-stratified filters and
  custom selection rules keep their existing implementations.
- `GenerateAdaptiveThreshold` now reads pooled PyTables barcodes in batches
  by default. It caches transformed intensity and a combined blank/coding,
  distance and area bin for sampled fields. This avoids a second read for
  fields that fit. The bins, cutoff rule and checkpoint format are unchanged.
- `threshold_cache_mb` limits the cached arrays to 1024 MiB by default.
  Set it to 0 to stream without retaining samples. Set `threshold_backend`
  to `legacy` to use the original DataFrame path. Location-stratified fits
  continue to use that path automatically.
- `threshold_solver_method`: Adds cumulative-bin threshold selection for better
  control of the requested misidentification rate.
- `intensity_transform`: Selects linear or log10 intensity space for adaptive
  thresholding.
- `overshoot_toward_target`: Controls whether a discrete adaptive threshold may
  move toward the requested misidentification rate.
- `overshoot_tolerance`: Limits the permitted overshoot when selecting an
  adaptive threshold.
- `LogisticFilterBarcodes`: Adds logistic filtering based on barcode intensity,
  decoding distance, and area.
- `l2_regularization`: Controls regularization strength for the logistic filter.
- `max_iterations`: Limits logistic-model optimization iterations.
- `location_strata_path` (`GenerateAdaptiveThreshold` and
  `GenerateMoleculeAdaptiveThreshold`, unset by default): A directory of
  per-FOV location label volumes (`merlin/util/locationstrata.py`, new). The
  task also builds one blank / coding histogram per location (same bins; the
  pooled histograms are unchanged and equal their sum) and records the
  directory's sidecar digest.
- `location_stratified`, `location_min_blank_molecules`
  (`AdaptiveFilterBarcodes`, off by default; minimum 50000): One threshold per
  location at `misidentification_rate`, each from that location's own
  histogram with the same solver (`cumulative_bins` only); a location with
  fewer fit blanks than the minimum, or without coding molecules, keeps the
  pooled rule. The filter writes a `location_stratum` column (uint8) and a
  per-FOV `location_filter_summary`; `location_filter_report` sums them. With
  the options unset, task.json and every output are unchanged. Example:
  `docs/analysis/location_filter.json`.

### Molecule deduplication (`merlin/analysis/deduplicate.py`)

- `DeduplicateBarcodes`: New task between Decode and the adaptive threshold.
  It merges a molecule's detections on nearby z planes (same barcode,
  `xy_radius_px`, `max_z_gap_um`) into one row, so the misidentification
  target holds per molecule; `molecule_features` sets how a molecule's
  intensity, distance and area are formed: `sum` (default; area-weighted means,
  summed area), `average` (plain means over the detections, mean area rounded
  down) or `brightest` (the brightest detection's). The former names `summed`
  and `all_planes` are read as `sum`.
  The row keeps the brightest detection's barcode and plane and adds
  `n_detections`, `n_planes`, `area_sum` and depths in um (`z_um`, the
  centroid; `z_first_um` to `z_last_um`, the span).
- `crop_to_valid_box` (`DeduplicateBarcodes`, off by default): Drops the
  detections outside the decode task's recorded per-codebook region
  (`Decode.get_crop_bounds`), which Decode itself applies only with
  `crop_in_image_space`.
- `GenerateMoleculeAdaptiveThreshold`: The adaptive threshold with area bin
  edges taken from the molecules' areas, as summed areas run past the default
  edges: `area_bin_edges` `equal_count` (default; about equal molecule counts
  per bin, `area_bins` bins kept) or `unit` (the base edges).

### Example images (Preprocess, Decode, adaptive filters; `merlin/util/imagesample.py`)

- Preprocess, Decode and the adaptive filters write example images by default,
  for the same few FOVs and one z plane drawn from `write_images_seed`.
- `decoded_image_format`: `tif` (default) writes one 2D file per channel and
  plane; `zarr` keeps one array per FOV. `Decode.get_decoded_image` reads both.

### Grouped output layout (`merlin/core/dataset.py`, `merlin/util/regroup.py`)

- New datasets put task folders under `Prepare`, `Optimize`, `Decode`,
  `Segment`, `Export` and `Other`, and the dataset files under `Files`.
- Older flat datasets are unchanged; `python -m merlin.util.regroup` converts one.

### Segmentation (`merlin/analysis/segment.py`)

- Cellpose-SAM replaces cellpose 2/3: the 3D cellpose tasks run cellpose >= 4
  (default model `cpsam_v2`); `CellPoseSegment` and `CellPoseSegmentSingleChannel` are removed.
- `z_index`: Segments one z plane and repeats its outlines on every plane.
- `cellpose_3d_stitching` (default true): Segments each plane in 2D and links
  planes whose masks overlap by `stitch_threshold` (IoU); false runs cellpose's
  3D mode with z scaled by `anisotropy`. `dump_segmented_fovs` picks the FOVs
  whose masks and images are dumped.
- `FilterCells`: New task that removes non-cell objects after a provisional
  partition, by footprint area, width, barcode count and barcode density.
- `CellPoseSegmentBitComposite3D`: New task for datasets without a cell stain;
  segments a per-colour composite of the blurred, stretched bit images
  (`bit_channel_prefix`, `composite_colors`, `blur_sigma`, `stretch_percentiles`).

### Mosaic (`merlin/analysis/generatemosaic.py`)

- `frame_channels`: Mosaic channels made from listed frames of a data channel's
  image file (e.g. a 545 label frame of the 473/DAPI movie), registered with that
  channel's transformation and max-projected; `data_channels` may name them to set the order.
- Fovs are downsampled by area averaging before placement and overlaps are
  averaged with float accumulators (was: bilinear warp of the full-resolution
  image and a uint16 add-then-halve).
- `flat_field` (off by default): divides each channel by a smoothed per-pixel
  median over up to `flat_field_fovs` fovs. Also `fovs`, `num_threads` and
  `write_preview` (8-bit per-channel and composite PNGs per z slice in the task's images folder).
- `z_index` takes a list (indexes and/or `maximum_projection`). `separate_files`:
  `'z'` writes `mosaic_z<i>.tif` per z slice (every channel), `'channel'`/`true`
  writes `mosaic_z<i>_<channel>.tif` (was `mosaic_<channel>_<i>.tif`); `zmax` for the projection.
- `channel_names` renames output channels; `tiff_compression` (default none), e.g. `'zlib'` (lossless).

### Stitched decoding (`merlin/analysis/stitched.py`, `merlin/util/stitched/`) (from Lida Cheng)

- `StitchedInitialize`, `StitchedStage`, `StitchedFragments`: Decode a whole
  sample as one stitched volume, so molecules at FOV boundaries are decoded once.
- Requires a reviewed registration before decoding and runs each stage against
  frozen copies of its inputs and code. The acquisition geometry is measured from the metadata;
  the anchor FOV, search offsets for FOVs with a wrong stage record, the mask plane spacing and
  the random seeds are settings.

## Minor changes

### Python startup

- The [standard workflow](docs/analysis/standard.md#reusing-a-worker-across-fields)
  defaults to four fields per worker for FiducialCorrelationWarp,
  DeconvolutionPreprocess, Decode and AdaptiveFilterBarcodes. Set
  `fragment_batch_size` next to `analysis_name` to override the default.
  Other task types keep their existing scheduling. Indexed retries
  check each requested field for completion.
- Standalone DeconvolutionPreprocess jobs now cover only fields that
  write histograms or example images. When neither is requested, the
  workflow passes registration and hot-pixel dependencies through to
  consumers. Optimize and Decode still process images on demand.
- Tasks now load several libraries only when their features run. For
  example, barcode filtering can read decoded tables without importing
  PyTorch, and DAX readers can open images without importing Zarr.
  The pixel decoder still checks for PyTorch before selecting a backend.
  Each Python process reuses its imported modules across fragments.

### Decode (`merlin/analysis/decode.py`, `merlin/util/decoding.py`)

- `tiling_factor`: Divides large images into overlapping tiles to reduce peak
  decoding memory. With `crop_in_image_space` the tiled path keeps every
  barcode and adds the crop corner, as the untiled path does (it filtered
  `crop_width` again and offset the global coordinates by `crop_width`).
- `tiling_overlap`: Preserves barcodes crossing tile boundaries and supports
  overlap-duplicate removal.
- `tiling_num_threads`: Decodes the tiles of one z plane concurrently.
- `per_z_slice_num_threads`: Decodes z planes concurrently.
- `torch_num_threads`: Pins torch's thread pool while z planes run concurrently
  (default automatic), so the threads do not contend.
- `magnitude_threshold`: Filters low-magnitude pixels before barcode matching.
- `nn_algorithm`: Selects the scikit-learn nearest-neighbor algorithm.
- `decode_z_index`: Restricts decoding to selected z planes.
- `fovs`: Declares the FOVs a subset run covers, so downstream tasks treat it as
  complete.
- `extract_intensity_traces`: Saves per-barcode intensity traces.
- `write_unique_id_images`: Writes decoded images with globally unique barcode
  labels.
- `write_decoded_z`: Selects z planes for decoded-image output.
- `crop_offset`: The crop corner `(colStart, rowStart)`, added to x, y and the
  global coordinates after the edge filter.
- Edge filter: Compares x with the image width and y with its height (they were
  swapped, which dropped barcodes on non-square images and tiles).
- `use_segmentation_mask`: The mask is cropped with the image in image space
  (a full-frame mask no longer mismatches the cropped image).
- `minimum_area`: Now defaults to 2 (was 0), dropping single-pixel barcodes.
- `resumable_z_decoding: false` now empties the barcode table on rerun instead
  of appending a second copy.
- Removed `decode_3d` and `memory_map`.

### Optimize (`merlin/analysis/optimize.py`)

- `adaptive_crop`, `adaptive_crop_channels` (default `codebook`), `crop_width`
  (default 50, was 100; per edge), `adaptive_edge_margin` (default 2): The
  FOV's crop region for `scale_factor_region`, computed as Decode computes it
  (give both tasks the same values); recorded per FOV
  (`crop_bounds_<fov>.json`).
- Chromatic samples on raw-warped images (`chromatic_on_preprocessed` off):
  Get the preprocess task's camera hot-pixel correction (`hot_pixel_task`).
- `OptimizeIterationFOV`: No longer fails in `extract_refactors`
  (`min_barcodes_for_refactoring` was not passed to the decoder).
- `normalize_scale_factors`: Returns scale factors as mean-one ratios for
  consistency across preprocessing configurations.
- `cleanup_fragment_results`: Removes fragment-level intermediate arrays after
  their merged results are safely written.
- `get_previous_chromatic_corrector()`: Keeps Decode in the same chromatic image
  space used to estimate its scale factors and backgrounds.
- `chromatic_max_barcodes_per_group`, `chromatic_max_groups`: Limit the barcode
  samples and FOV/z workers for chromatic fitting when `chromatic_from_fragments` is off.
- Chromatic fit: each bit's colour is read through its data channel; the bit index was
  used as a data-channel index, mislabelling bits whose dataorganization rows are not in
  codebook order. The single-job path (`chromatic_from_fragments: false`) now shares the
  fragments' measurement.
- `optimize_magnitude_threshold` (default 1.0 = the decoder's own default): Pixel
  magnitude threshold for Optimize's decode pass, as Decode's `magnitude_threshold`.
  Optimize never read `magnitude_threshold`; it now warns when given it.
- `scale_factor_floor_ratio` (default 0, off): Raises every scale factor to at
  least this fraction of the largest.
- `initial_scale_factors` (`ones` or `image_mean`), `initial_scale_factor_planes`:
  Seeds the first iteration from the per-bit mean of a few preprocessed planes.
- `scale_factor_source` (`barcodes` or `image_mean`): `image_mean` uses the
  plane-mean factors as the final answer and skips the barcode refactor.
- `tiling_overlap`, `tiling_num_threads`: As in Decode.

### Preprocess (`merlin/analysis/preprocess.py`)

- `preprocess_threads`: Parallelizes independent bit and z-plane preprocessing.
- `lowpass_sigma`: Moved from Decode to Preprocess, so Optimize and Decode use
  the same filtered images.
- `lowpass_after_deconvolution`: Applies the low-pass after deconvolution
  instead of before it.
- `deconvolve_after_highpass`: Selects whether deconvolution runs before or
  after high-pass filtering.
- `decon_method`: `lucyrichardson` (default) or `guo` (Wiener-Butterworth
  accelerated, converges in fewer iterations).
- `threshold_subtract_n`: Sets the amount of global background subtraction.
- `threshold_subtract_mode`: Selects mean-, standard-deviation-, or combined
  background subtraction.
- `highpass_clip` (default true): Whether to zero the negative half of the
  high-passed image.
- `clip_stage`: Now defaults to `lowpass`, clipping after the low-pass instead
  of straight after the high-pass, which leaves a smaller positive background.
- `fft_highpass_clip` (default true): The same clip for the FFT high-pass.
- `preprocess_z_index`: Restricts preprocessing to selected z planes.
- `write_preprocessed_z`: Selects z planes for preprocessed-image output.
- Zero-iteration bypass: Skips Lucy-Richardson allocation when deconvolution is
  disabled.

### Barcode filtering (`merlin/analysis/filterbarcodes.py`)

- `report_bracketing_thresholds`: Reports the available adaptive thresholds
  around the requested misidentification rate for diagnostics.
- `intensity_bins`, `distance_bins`, `area_bins`: The adaptive-threshold
  histogram bin counts, previously fixed. Default 20 each (was 199 / 66 / 33,
  which overfits the blank fraction); datasets generated with the old defaults
  must pin those values in their analysis json before regenerating.
- `fovs`, `bin_sample_fovs`: Let the adaptive threshold run on a subset of FOVs.
- `poll_interval`: Seconds between checks while decode fragments are still
  arriving.
- `write_filtered_images`: Writes decoded images containing only retained
  barcodes.
- `write_filtered_fovs`: Selects FOVs for filtered-image output.
- `write_filtered_z`: Selects z planes for filtered-image output.

### Registration (`merlin/analysis/warp.py`, `merlin/analysis/depth.py`, [depth-warp](https://github.com/jiahaozhang2025/depth-warp))

- `median_filter` (default true): The fiducial hot-pixel median filter, always
  applied before, can be turned off.
- `search_window_px` + `window_reference_task` (FiducialCorrelationWarp, off by
  default): Each channel's median shift over all FOVs is taken from a completed
  first-pass warp task; a FOV whose own phase-correlation peak lies further than
  `search_window_px` from it is re-measured with the peak search confined to
  that window (same sub-pixel refinement as skimage), so a stronger spurious
  peak hundreds of pixels away no longer wins. FOVs within the window keep the
  unrestricted result unchanged. The metrics table gains `global_shift_y/x` and
  `windowed`.
- `register_3d`: `FiducialCorrelationWarp` option that applies one 3D bead
  correlation per round through depth (the model of the removed
  `FiducialCorrelationWarp3D`); `interpolation` sets the depth resampling.
- `clip_negative_after_highpass`: Clips negative values of the high-passed
  fiducial image.
- `write_fiducial_fovs`, `write_aligned_fovs`, `write_aligned_z`: Select FOVs
  and z planes for fiducial- and aligned-image output.
- `write_averaged_aligned_images`: Writes the average of all aligned channels
  at each z plane (`write_averaged_*` set its filtering and orientation).
- Registration metrics: Saves per-channel x/y shifts, registration error, and
  phase difference.
- `FiducialDepthWarp3D` options:
  - `z_polynomial_order` (default 1), `xy_polynomial_order` (default 3): Degrees
    of the depth fits.
  - `z_sample_step`, `xy_sample_step`: Plane spacing of the z and xy samples.
  - `z_search_range` (default 6): Half-width of the z search, in fiducial
    planes.
  - `xy_search_bound`, `minimum_overlap_pixels`, `zero_below_percentile`: Bound
    and gate each correlation.
  - `robust_trim_iterations`, `robust_trim_sigma`: Trim outlying samples from
    the fits.
  - `rigid_plane_search`, `rigid_plane_step`, `rigid_snr_ratio`: Refine the
    rigid offset by stepping into the stack while correlation improves.
  - `rigid_search_bound`, `rigid_walk_bound`: Bound the first step and each
    later step of that search.
  - `rigid_walk_confirm` (default false): A first step far from the 2D answer
    counts only if a wide search on the next walk plane agrees with it, passes
    the same snr test and is not a zero-shift (fixed-pattern) lock; otherwise
    the 2D answer is kept. This stops a ghost peak
    from overruling the 2D frame. The branch taken per channel goes to
    `rigid_walk_<fov>.csv`, and far first steps get a `fit_quality_flags` row.
  - `rigid_only_channels`: Channels that keep the rigid offset (a constant xy in
    the transformation table) and skip the depth fit.
  - `z_min_score`, `z_reject_at_search_limit`, `z_min_good_samples`: Drop weak
    z samples and skip the z fit when too few remain.
  - `z_xy_refine` (default false): After the first z and xy fits, re-measures
    z with each sample shifted by the xy fit at its depth (not the one rigid
    offset), refits z and re-measures xy. For stacks whose xy moves with
    depth. `z_fit_status` records the first pass alongside.
  - `z_neighbor_substitution` (with `z_neighbor_rings_um`,
    `z_neighbor_min_donors`, `z_neighbor_min_samples`): Gives an unfitted stack
    the median curve of the same round in neighbouring FOVs.
  - `max_z_fit_residual`, `max_xy_fit_residual`, `min_xy_planes_kept`: Flag
    suspect fits in `fit_quality_flags_<fov>.csv`.
  - `rigid_source` (default `frame_and_walk`): `frame` takes the rigid offset
    from the 2D fiducial frame alone (turned back by the round angle with
    `rotation_task`), no walk; z and xy are then fitted from it. With
    `measure_on` `fiducial_frame`: surface shift, angle, surface shift again,
    depth fit.
  - `xy_reject_zero_lock` (default false, with `xy_zero_lock_reach_px` 3 and
    `xy_zero_lock_min_rigid_px` 2): Drops an xy sample that is the camera's
    fixed pattern at zero shift (the correlation at zero shift is at least
    the window's best, the window's best pixel is within the reach of zero
    shift, and the stack's rigid offset is more than the minimum from zero),
    the same lock `rigid_walk_confirm` rejects. Dropped samples leave the xy
    fit and `z_xy_refine`'s xy fit and count as not kept; too few left and xy
    is the rigid offset at every depth. Beyond the outermost kept sample xy
    is the cubic through the kept samples (straight with `xy_end_hold`).
    `z_fit_status` gains
    `n_xy_samples`, `n_xy_zero_lock`, `xy_rigid_fallback` (and
    `n_xy_zero_lock_first`), the QC table `zero_lock`.
  - `measure_on` (`FiducialRoundRotation`, default `stack_plane`):
    `fiducial_frame` measures the angle on the 2D fiducial frames instead,
    starting from the frames' own rigid offset (one bounded 2D correlation, no
    walk into the bead stack; same tile fit, residual pass and alignment check,
    no depth match); the gate's depth test is dropped (`aligned_score` >=
    `z_min_score` stays), and `plane_index` is -1 with the depth columns empty.
  - `rotation_task` (default unset): In-plane rotation, one angle per round.
    Names a `FiducialRoundRotation` task, and every stack of a round gets that
    task's round angle: its frames are turned back by it before the rigid
    offset, z and xy are measured. The table gains `rotation_radians` and
    `rotation_center_x/y` (xshift/yshift = displacement of the frame centre);
    `offsets_<fov>.npy` and fiducial QC images include the angle;
    `rigid_only_channels` get it too. `rotation_status_<fov>.csv` (source
    `round`) repeats the round task's verdict on the FOV's own angle. Unset:
    no rotation. This is the only way an angle is estimated. Lida Cheng's
    `rotation_correction` (one angle per FOV from the 2D frame) was the
    starting point.
  - `affine_correction` (default false): Per-FOV 2x2 linear part L(z) on top
    of the round angle, fitted in depth from tile fits at the xy sample depths
    (`affine_*` options); table `affine_xx/xy/yx/yy`, `affine_center_x/y`; QC
    `affine_fit_status_<fov>.csv`, `affine_samples_<fov>.csv`. Without
    `rotation_task`, L also takes up the whole-sample turn. A stack with too few
    usable samples or an unfitted z keeps the identity, with a flag.
  - `bspline_correction` (default false): Per-FOV smooth field g(z) across the
    frame (cubic tensor B-spline, `bspline_intervals` per side) instead of the
    linear part, fitted per xy sample depth by GCV-penalised least squares on
    `bspline_tiles`^2 tile shifts, each coefficient a curve in depth
    (`bspline_*` options); the xy samples are moved by the frame-correlation
    weighted mean of g. Table `bspline_intervals/width/height`,
    `bspline_x_k/y_k`; `_row_transform` gives a `FieldTransform`;
    `get_crop_transformations()` feeds Decode's adaptive crop; QC
    `bspline_fit_status_<fov>.csv`, `bspline_samples_<fov>.csv`. Not with
    `affine_correction`. With `rotation_task` the field is measured on the
    turned-back planes and the round angle is applied after it,
    c + R(theta) (p - c + g(p)) + t (needs depth-warp 0.2.0 or newer, whose
    `FieldTransform` carries the angle). `bspline_channels` (default all)
    limits the field to the stacks of the listed data channels; the others
    are registered as without it (status source `not_listed`).
    `bspline_end_hold` (default false) holds the field constant beyond its
    stack's good-sample depths (coefficient columns
    `bspline_<axis><k>_hold_lo/hi`) instead of the depth curves running on,
    which can blow up at the frame border and widen Decode's adaptive crop for
    the whole fov.
  - `depth_fit` (default `polynomial`): `pspline` makes every curve in depth (z,
    xy, linear part, field coefficients) a cubic B-spline with
    `depth_spline_intervals` intervals and a GCV-chosen second-difference
    penalty (`depth_spline_gcv_gamma`; a line unless the samples call for
    more), same robust trimming;
    coefficient columns `<name>_s<k>`. `z_depth_fit`, `xy_depth_fit`,
    `affine_depth_fit`, `bspline_depth_fit` (absent = `depth_fit`) choose per
    curve. Splines are local: at the stack ends they follow the last samples.
  - `xy_zero_lock_keep_px` (default 0, off): With `xy_reject_zero_lock`, a
    flagged sample within this distance of the line between its nearest
    unflagged neighbours above and below is kept (a stack that really drifts
    within reach of zero); `n_xy_zero_lock_kept`, QC `zero_lock_kept`.
  - `xy_end_hold` (default false): A polynomial xy curve is straight (value and
    slope) beyond the outermost kept samples; coefficient columns
    `y_hold_lo/hi`, `x_hold_lo/hi`.
  - `z_fit_status_<fov>.csv`, `z_neighbor_substitutions.csv`, `write_qc_table`:
    QC outputs.
  - `stack_num_threads`, `per_z_slice_num_threads`, `plane_cache_size`:
    Concurrency and memory.

### Segmentation (`merlin/analysis/segment.py`, `merlin/util/spatialfeature.py`)

- Defaults: `diameter` now `null` (native resolution); `flow_threshold` and
  `cellprob_threshold` are now passed to cellpose.
- `path_to_user_model`: Takes a model path or a cellpose-4 model name and
  overrides `model_type`.
- Cell outlines are traced on each label's bounding box: identical polygons,
  much faster.
- `feature_labels_<fov>.csv`: Maps each mask label to its feature id. Mask dumps
  are zlib-compressed.
- `FilterCells` outputs: `cell_qc_<fov>.csv` (status of every label) and
  `filtered_mask<fov>.tif` (labels before and after filtering; `write_masks`,
  default true).
- `read_feature_metadata`: A FOV with no features returns an empty table.
- Cell ids read back from CSV are always strings, as pandas >= 3 parses them as
  integers.
- `contains_positions`: No longer writes into its input array (read-only under
  pandas >= 3).
- FOV boxes (`GlobalAlignment.fov_global_extent`, used by cell cleaning and
  partition): Sized from the microscope's `image_dimensions` instead of a fixed
  2048 x 2048 px. With 3200-px frames the boxes were two thirds of the FOV,
  neighbouring FOVs never overlapped, and cross-FOV duplicate cells were kept.
- `PartitionBarcodes`: Barcodes from overlapping FOVs are taken only outside the
  decoded regions (decode crop bounds) of the current FOV and of neighbours
  already taken, so a molecule decoded by two FOVs in their shared strip is
  counted once.
- `fovs` (cellpose Segment and `PartitionBarcodes`, optional): FOVs outside the
  list get no cells and are not pooled into neighbours' partitions, so excluded
  FOVs (e.g. poor registration or imaging) are used nowhere downstream.
- `FilterCells`: A FOV without labels no longer crashes when writing its mask.

### Barcode database (`merlin/util/barcodedb.py`)

- `barcode_complib`, `barcode_complevel`: Compress barcode tables (default
  `blosc:lz4`, level 5).
- Intensity columns are stored only when Decode extracts intensity traces.

### Restoration (`merlin/analysis/preprocess.py`, `merlin/analysis/modelrestore.py`)

- `CARERestorePreprocess` (replaces `CAREPreprocess`): Applies per-channel CARE
  restoration before the normal preprocessing filters.
- `care_camera_offset`: Sets the camera offset used for CARE normalization.
- `care_input_scale`: Sets the fixed input scale used for CARE normalization.
- `care_use_csbdeep_normalizer`: Enables optional csbdeep percentile
  normalization.
- `care_n_tiles`: Tiles CARE inference to limit peak memory.
- `ModelRestorePreprocess`: Adds joint restoration of all MERFISH bit channels
  with a trained soft-decoding model.

### Plots (`merlin/plots/`, `merlin/analysis/plotperformance.py`)

- `BlankFractionFOVDistributionPlot`: Blank fraction by position within the
  FOV, pooled over FOVs, as a coarse map and a radial profile.
- Radial barcode density: Computed with vectorised numpy instead of a per-row
  `iterrows` loop (0.5 s per FOV at 37k barcodes -> ~1 ms; same counts); each
  codeword's colours are read through the bit's data channel, so the single /
  multi colour split no longer depends on the data organization row order.
- Minimum-distance distribution: Counted on the linear bins it is plotted
  with; it histogrammed log10 distances into linear bins and stayed empty. Bins
  loaded on resume are no longer discarded.
- `PlotPerformance`: `poll_interval` (default 30 s) between passes while input
  tasks are still running, instead of an unbroken polling loop;
  `exclude_plots` now defaults to an empty list and is honoured.
- `default.mplstyle`: Arial when installed, otherwise another sans-serif font
  without a `findfont` warning for every text element.

### Pipeline and compatibility

- Python 3.12 / numpy 2 / pandas 3: `setup_merlin_env.sh` builds the `merlin`
  env (cellpose 4); outputs match the previous Python 3.9 env.
- Option names are lowercase (e.g. `write_decoded_FOVs` -> `write_decoded_fovs`,
  `z_duplicate_zPlane_threshold` -> `z_duplicate_z_threshold`); old names are still read.
- Tests (`python -m unittest discover tests`): stitched workflow, chromatic fit on
  synthetic spots, windowed fiducial peak search, PolyWarp rigid-only channels, rigid walk and `z_xy_refine`,
  PolyWarp round angle (`rotation_task`), round rotation
  (`FiducialRoundRotation`), surface-first registration (`measure_on`
  `fiducial_frame` with `rigid_source` `frame`), xy zero-shift locks
  (`xy_reject_zero_lock`), PolyWarp linear part (`affine_correction`,
  restored 2026-11, now also without `rotation_task`).
- Removed: PolyWarp's per-stack in-plane angle (`rotation_correction` without
  `rotation_task`, with `rotation_tiles`, `rotation_tile_min_snr`,
  `rotation_min_tiles`, `rotation_min_planes`, `rotation_max_degrees`,
  `rotation_max_spread_degrees` and `rotation_neighbor_substitution`). Old task
  files still load: these options and `rotation_correction` false are ignored,
  and `rotation_correction` true is redundant next to `rotation_task`. A task
  with `rotation_correction` true alone keeps its tables readable (Decode
  applies their angle) but refuses to run.
- More tests: molecule deduplication and its area bins, camera hot pixels, the
  image-space and tiled decode crops, and Optimize's crop region.
- `-i`: Accepts a fragment range (`0-25`) or list (`3,8,11`), run in one process.
- snakemake: Imported only when running a whole analysis with snakemake; an
  optional extra.
- Snakemake latency wait: Increases shared-filesystem latency handling from 10
  to 60 seconds.
- tifffile: `TiffWriter.save` (removed from tifffile) -> `TiffWriter.write`.
- Fiducial file parsing: Supports separate fiducial capture groups in data
  organization files.
- Dependency compatibility: Updates NumPy and pandas dtype and concatenation
  behavior.
- Deconvolution utilities: Replaces the legacy MATLAB Gaussian-kernel helper
  with a local implementation.
- Repository cleanup: Removes obsolete utility modules and inherited CI service
  configuration.
