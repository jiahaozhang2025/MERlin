# Detailed walkthrough of the major changes

Why each major change in [CHANGES.md](CHANGES.md) was made, compared with the
`gpu_decoding` baseline, and how related options work together. Minor changes
are self-explanatory and listed there only.

## Decode

### What runs by default

`Decode` selects the accelerated path on the worker that runs each field.
The task stores `"auto"` for strip height so the machine that generates
the analysis can have different hardware from the worker. Existing
analysis parameters take precedence. No raw image conversion is needed.

| Decode parameter | Default | When the default changes behavior |
| --- | --- | --- |
| `decode_row_strip_height` | `"auto"` | Use 256 rows for eligible CPU preprocessing. Otherwise use full planes. |
| `single_pass_warp` | `false` | Keep both interpolations. [Enabling one pass](#single-pass-warp) can change filtered barcode calls. |
| `decode_read_threads` | `4` | Read ahead for sequential strips with local DAX files. |
| `dot_product_backend` | `"sparse"` for untiled CPU dot products | Other metrics, tiled tasks and GPU requests default to `"torch"`. |
| `decode_chunk_size` | `2048` for sparse or fused, `8192` otherwise | Limits the similarity matrix in the fallback and controls the single-trace rounding check. |
| `spot_extraction_backend` | `"grouped"` | Reuse component membership for spot measurements when supported. |
| `barcode_write_backend` | `"batched"` | Pack numeric HDF5 rows in bounded batches. |

Install PyTorch and build the optional C extensions with
`python -m pip install -e ".[model]"` from a checkout with a C compiler.
Without PyTorch, the default CPU dot product uses full planes and NumPy.
If an extension is missing, each stage can still use its own fallback.
This selection leaves registration, deconvolution, filtering, thresholds,
trace export and image export under the control of the analysis recipe.

To reproduce the previous Decode defaults, set these values in the task's
`parameters` object. When regenerating an existing analysis, match the
chunk size saved in its `task.json`. Older tasks commonly stored 8192.

```json
{
  "decode_row_strip_height": 0,
  "decode_read_threads": 0,
  "dot_product_backend": "torch",
  "decode_chunk_size": 8192,
  "spot_extraction_backend": "numpy",
  "barcode_write_backend": "pandas"
}
```

### Pixel matching

**`distance_metric: dot_product`** (default). MERlin decodes a pixel by
normalising its intensity trace to unit length and finding the nearest codeword.
For unit vectors the Euclidean distance is `sqrt(2 - 2 cos θ)`, so the codeword
with the largest dot product is the nearest one. A binary codebook with
four on-bits permits a direct sum. The general calculation uses matrix
multiplication through PyTorch or NumPy.

**`decode_chunk_size`**. The dot product creates a pixels x codewords similarity
matrix. Processing the pixels in chunks caps that matrix's size, so memory stays
bounded on large images and many concurrent planes. A final chunk of one
trace can change floating-point reduction order. Pin this setting when
reproducing a reference run.

**`dot_product_backend: blocked`** (optional). In a `Decode` task, this
processes groups of image rows through scaling, normalization, and PyTorch
dot-product matching. NumPy selects the winning codeword from each score row.
For one-core jobs, start with `per_z_slice_num_threads: 1`,
`torch_num_threads: 1`, and `decode_chunk_size: 2048`. Explicitly selecting
`torch` with automatic strip height uses the previous full-plane decoder.

**`dot_product_backend: sparse`** (untiled CPU dot-product default).
For binary codebooks with four
on-bits per word, each nonzero normalized weight is exactly 0.5. The decoder
calibrates in float64, rounds each channel to float32 and accumulates the
squared norm in bit order. It scores the four on-bits of every word in the
same order, keeping the first winner on ties. Only the best score per pixel
is converted to a distance with PyTorch. This avoids building the full
similarity matrix. A scratch buffer holds at most 8,192 traces.

Calibration uses one float64 reciprocal per channel and block. Multiplying
by a rounded reciprocal can put a value on the wrong side of a float32
rounding boundary. For each group of eight pixels, the native kernel rounds
two bounds around the product to float32. When both bounds agree for all
eight pixels, that result is also the rounded quotient. If any pair differs,
the group uses float64 division. The relative margin of `2^-49` covers the
roundings of the reciprocal, multiplication, bounds and reference division.
Extreme calibration values and short tails use division directly. The norm
still accumulates in bit order, with a vector square root for full groups.
The codeword scores, tie rule and PyTorch distance calculation are unchanged.

With intensity traces enabled, Decode gives each sparse strip a view into
the final trace plane. Each block writes its normalized traces into that
view. If a strip switches to blocked PyTorch after processing some blocks,
the returned traces replace the entire strip. Without traces, Decode keeps
only the temporary block and the per-pixel outputs.

The native path requires a Linux x86-64 build with GCC 8 or later, AVX-512F
at runtime, PyTorch, 4 to 64 channels, contiguous float32 images, and
contiguous float64 calibration arrays. Use it on already filtered data
(`lowPassSigma=0` inside `decode_pixels`). The sparse option falls
back to blocked PyTorch for unsupported codebooks, CPUs and layouts. It
also uses that fallback when a blocked chunk would contain a single active
trace, because matrix-vector reduction can round differently. Keep
`decode_chunk_size` at the value used for the reference run. The sparse
path scores masked pixels before excluding them, so highly restrictive
masks can favor blocked decoding.

### Experimental pixel scoring

Set `"dot_product_backend": "fused"` on Decode to opt in. The default
`sparse` scorer and Optimize calibration remain unchanged. Both scorers
test every codeword. A unit-length codeword with four on-bits has a
coefficient of 0.5 at each of those positions. If their calibrated
intensities sum to S and the length of the full pixel trace is L, its
similarity is S/(2L). The denominator is common to every candidate, so
the largest S wins. The winner's distance is sqrt(max(0, 2 - S/L)).
All channels still contribute to L. Zero norms use a safe divisor of one.

The native kernel processes 64 adjacent pixels at a time. Four independent
vectors each track 16 winners in codebook order, keeping the first row on
ties. It uses the loaded codebook and needs no dataset-specific compilation.
It applies float32 backgrounds and reciprocal scales, accumulates squared
signals with fused multiply-add and adds the four selected channels in
pairs. The resulting rounding can change labels and threshold decisions.
When per-bit traces are requested it also normalizes every channel into
the output plane. Without traces it skips those divisions and stores.

Use the same CPU, codebook and image requirements as the sparse kernel.
Rebuild the optional extension after updating. If the fused path is
unavailable the decoder can use sparse or blocked matching. Use fresh
Decode, Threshold and Filter05 outputs when switching scorers.

**Fused scoring benchmark.** Two paired passes per field reversed the
method order, with seven z planes, one CPU and 4 GiB per worker.
Times below are means in seconds per field. Pixel time is included
in Decode time. Each complete field includes loading, registration
application, preprocessing, scoring, spot extraction and output.
Worker startup, fitting calibration, Threshold and Filter05 are outside
these timers. The earlier single-pass warp option stayed off.

| Input | Pixel sparse | Pixel fused | Decode sparse | Decode fused | Decode time saved |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0528 LOW, 12 fields with traces | 4.84 | 3.72 | 20.37 | 19.32 | 5.1% |
| 0521, 8 fields without traces | 3.80 | 2.55 | 14.18 | 12.83 | 9.5% |

Each scorer used its own pooled threshold refit at the 5% target.
One-to-one matches required the same field, plane and barcode within
one pixel. On 0528 both runs retained 4,865,446 calls. Two were unique
to each scorer. On 0521 the sparse run retained 2,618,939 calls, of
which the fused run retained 2,618,938 with no additions. Eleven matched
spots across the two datasets changed their centroids and areas, with
a maximum shift of 0.293 pixels. Many stored distances and intensities
differ in their low bits. Keep sparse scoring for exact reproducibility.

With thresholds fitted on the opposite half of each acquisition, both
scorers gave a misidentification estimate of 5.618% on 0528 and 5.222%
on 0521, rounded to three decimals. This is a comparison of the two
scorers under fixed calibration. Agreement alone cannot establish the
biological accuracy of either result.

### Spot extraction and I/O

**`spot_extraction_backend: grouped`** (default). This setting applies to
spot extraction in the Decode task, independently of the pixel decoder.
The native CPU extension labels a decoded plane and counts component areas
in the same scan. Pixels of the same code connect along edges or diagonals.
The background value is −1, so barcode 0 remains a valid call. When a pixel
joins two regions, the one encountered first in row-major order determines
their position in the final numbering. Components smaller than
`minimum_area` still consume an ID. This preserves gaps in `unique_id`.

The scan uses temporary 32-bit component numbers. It avoids constructing
the shifted input and the full scikit-image label image. When
`write_unique_id_images` is enabled, the extractor uses scikit-image and
reuses its labels for grouping. An older native build also uses this path.
Rebuild the extension to enable the combined scan.

The extractor gathers each surviving component's pixel indices in row-major
order. It reuses those indices for intensity, distance, centroid and
optional per-bit intensity measurements. Each mean uses float64 summation
in the original pixel order before conversion to float32. The same Python
code applies crop offsets, global alignment and output column ordering.
With global alignment the grouped extractor passes the finished columns
directly to pandas, avoiding a copy of all per-bit traces. The batched
writer can read these columns individually.
The grouping step takes place after strip assembly, so spots can span
multiple strips.

The grouped option falls back to `numpy` when the
extension is unavailable or arrays are incompatible. For the native path
use a 2D contiguous int32 decoded image, contiguous float32 measurement
arrays and a positive integer minimum area. The extension builds alongside
the strip extensions and does not require AVX-512. The setting leaves
`extract_intensity_traces` unchanged.

**`decode_read_threads: 4`** (default). For sequential
row-strip decoding of local DAX files, including mounted filesystems, this
lets up to four I/O workers load frames while the current plane is processed.
Use `per_z_slice_num_threads: 1`. Multiple z workers, full-plane processing,
remote data portals, non-DAX inputs and repeated channel IDs retain the
usual synchronous reads. Zero disables read-ahead.

Each DAX file has one reader per FOV. It reads just the selected frame
numbers in ascending file order and returns the camera-oriented images in
codebook order. When the last channel from a file has been consumed, that
file starts on the next requested, unfinished plane. A read error is
propagated to the consumer. The task joins the I/O workers and closes its
readers even after an error.

Queued frames occupy at most one additional raw plane, about 430 MiB for
22 channels of 3200 by 3200 uint16 pixels. Allow additional memory for the
worker threads and allocator. The largest benefit is on storage with
significant read latency. Repeated reads from cache may save little time.
The retrieval timer includes waiting for the next image and spatial
preprocessing. Background reads overlap with other stages, so adding their
individual durations to the wall time would double count that work.

**`barcode_write_backend: batched`** (Decode default). For
large numeric barcode tables, this option uses pandas to create or check
the HDF5 schema with the first 4,096 rows. It packs the remaining rows in
batches of 8,192 using the column order and types in the actual table.
This avoids making extra copies of an entire plane. The usual compression
settings and `extract_intensity_traces` still apply. Unsupported column or
index types use pandas. If the table layout is unfamiliar, pandas writes
only the remaining rows.

When the table has a 64-bit index followed by a float32 block, two
int32 columns and three uint16 columns, the optional `_barcode_rows`
extension interleaves a batch in a single pass. NumPy still performs
all dtype conversions. The extension copies the resulting bits, using
four-row transposes on SSE2 builds. The writer checks field order, sizes
and offsets against the HDF5 table, including when appending to existing
files. Other numeric layouts and installations without this extension
retain the NumPy packing path. Compression, indexing and HDF5 chunk
selection are unchanged.

To reduce the number of columns, see
[Choosing what to store per barcode](docs/analysis/standard.md#choosing-what-to-store-per-barcode).
Setting `extract_intensity_traces` to false also skips the work of
assembling and averaging the optional pixel traces. This is independent
of the choice of writer.

Row labels, including repeated labels across planes, are stored as usual.
The batched path skips creating the auxiliary PyTables search index for
new tables. MERlin reads entire tables or selected columns without this
index. Select `pandas` if downstream tools frequently query specific
labels with predicates such as `where="index == 200000"`. Those queries
can scan the whole table without an index. Existing indexed tables retain
their index when the batched writer appends rows.

**`barcode_write_backend: compact`** (opt-in). The compact writer keeps
one HDF5 file per field. Each append becomes a group under
`/merlin_barcodes`, in append order. In sequential Decode, a group
usually covers one z plane. Before writing `fov`, `z`, `global_z` and
`cell_index`, the writer compares the stored bits of every value in
that column. A constant becomes a scalar. For example, an unassigned
cell index of −1 takes one scalar per batch. A column with multiple
assignments stays a full array. A unit-step RangeIndex needs only a
start and a count. Other row indices are stored explicitly, including
repeated labels.

New compact and packed files use schema version 3. The default
`barcode_summary` setting for these writers is `filter`. It retains
`mean_intensity`, `min_distance` and `area`, omitting `max_intensity`
and `mean_distance`. The result has 13 columns plus optional readout
traces. Set `barcode_summary` to `full` to keep both extra summaries.
These choices apply to storage. The pixel matcher and the rules for
filtering spots stay the same.

On fresh Decode runs, the filter summary skips the peak magnitude and
distance sum during spot extraction. The native reducer allocates two
summary columns instead of four. Optional traces follow the two summaries
in the same bit order. The NumPy fallback skips the same reductions.
An older native extension can still supply the four summaries. Full
summaries and resumable Decode runs keep the original reductions.

With SimpleGlobalAlignment, Decode can pass the scale and offsets
directly to a new compact or packed file. It skips the full centroid
matrix, coordinate projection and verification arrays. The reader
multiplies the full-frame local pixel coordinate by the pixel size in
microns and adds the stage offset. It uses the aligner's float32
coefficients, float64 arithmetic and a final float32 cast. Tile offsets
and crop margins are already included in the saved local x and y.

Custom aligners, resumable runs and callers supplying explicit global
coordinates still use the checked path. For each batch, the writer
tests the simple transform independently on x and y. If every stored
bit matches, it saves the coefficients. A single difference keeps the
entire axis explicit. This also preserves adjusted centroids.
The reader uses only the saved coefficients, including when it reads
global coordinates alone or returns just the rows selected by the filter.
Global z keeps its own value, usually one scalar per plane.

Other varying columns have their own compressed arrays. With Blosc LZ4,
the optional per-bit intensity columns use bit shuffle. This rearranges
bits before compression and preserves the original float32 values.
Threshold can read its four columns directly. The pooled filter builds
a mask from three columns, then gathers the surviving values one column
at a time. Full reads restore column order, dtypes and row labels.

Use the [compact settings](docs/analysis/standard.md#optional-compact-barcode-files)
with readers that use the MERlin barcode database. The compact layout
does not provide the pandas `barcodes` table. Appending to an existing
file keeps its layout. Compact appends require dense numeric columns
with a consistent schema and int64 row labels. The writer publishes a
group after writing its arrays. A retry can discard an incomplete group
without discarding earlier complete batches.

**`barcode_write_backend: packed`** (opt-in). This compact layout
can store sparse intensity traces without compressing the zeros
in every record. Within each batch, a packed float32 column uses a
uint32 array named `pN` in place of the ordinary `cN` array. The first
`ceil(rows / 32)` words hold one bit per row, least significant bit
first. A set bit consumes the next uint32 payload word. A clear bit
restores a positive zero. This preserves signed zeros, NaN payloads and
all finite values without a threshold or a precision change.

The writer uses this representation only when there are at least
32 entries and the bitmap plus payload takes at most 80% of the raw
column size. This is a heuristic relative to uncompressed values.
Dense columns still use the compact writer's usual compression. Fields
without traces cannot benefit from packing. Version 1 and 2 files retain
their original layout and summaries on append. Older readers reject
version 3, so upgrade all readers before using it.

The optional native extension packs and expands 32 values at a time
on supported AVX-512 processors. A scalar loop handles other processors
and short tails. NumPy can also encode and restore the same words.
Column projections for Threshold skip the trace data entirely. See the
[packed example](docs/analysis/standard.md#packing-sparse-intensity-traces)
for a configuration that retains every readout without a threshold cache.

### Spatial preprocessing

**`decode_row_strip_height: "auto"`** (default). Decode applies chromatic
correction, round translation and local filters one row strip at a time,
then feeds each strip to the selected CPU dot-product decoder. Strip boundaries
include the neighboring rows needed by the spatial filters. Spot extraction
uses the assembled plane, including spots that cross strip boundaries. Use a
multiple of 32 to align strips with decoder row blocks. Zero selects full-plane
processing. An explicit positive height requires a supported recipe and
reports an error if the requirements are unmet. Automatic selection uses
full planes for incompatible recipes, transforms or camera data. Strips
need the native extension built by MERlin's installation
and a `DeconvolutionPreprocess` task using 2D `FiducialCorrelationWarp`, with
FFT filtering, global threshold subtraction, deconvolution, boundary smoothing,
and hot-pixel correction disabled. For a one-core job set
`per_z_slice_num_threads: 1` and `torch_num_threads: 1`.

Each strip needs extra rows above and below it for the filters. The
sigma-3 high-pass needs six rows on each side and the optional sigma-1
low-pass adds two. Adjacent strips therefore share 12 or 16 rows. Before
filtering can overwrite those pixels, Decode saves the translated float32
rows for each readout. It fills the next strip with those rows and only
translates the missing rows. Each filter sees its original full neighborhood.
The last short strip can sometimes come entirely from the saved rows.

For 22 readouts at width 3,200 the extra storage is 3.22 or 4.30 MiB per
active plane. The working strip is shared across readouts. Single-strip
planes, unfiltered inputs and overlaps wider than a strip skip the cache.
This also applies to the strip pass on prepared Optimize planes. The
double-precision calibration patches still use the original source data.

By default, strip decoding keeps chromatic correction and round translation as two
separate bilinear interpolations. For a shared color transform it caches
the source origin of each group of 32 consecutive pixels that samples the
same two source rows at unit stride. The other pixels use the general affine
calculation. Each 3200 by 3200 map uses about 2.44 MiB, with up to four maps
cached per process. Translation still truncates camera data to uint16 where
required before producing a private float32 strip for the spatial filters.

For an eligible uint16 channel with affine chromatic correction, Decode
keeps the camera frame and computes each needed corrected row on demand.
One double-precision row feeds two horizontally translated rows. At width
3,200 these three rows occupy 75 KiB. The previous corrected frame alone
occupied 78.125 MiB per channel. The raw frame, cached map, filter buffers
and decoder output are separate. Combining the transforms into a single
resampling would change the interpolation weights.

Both warps depend on image-wide clipping bounds. Decode checks the
corrected rows against the camera range, then checks translated values
against the local corrected range after float32 rounding. A round shift
of at least one pixel on either axis guarantees a zero somewhere in the
translated frame. Otherwise the lower-bound check includes every column
in the crop and the full filter halo. If these checks cannot establish
the same values, Decode computes the full corrected frame once and reuses
it for the rest of that channel and plane.

Optimize keeps the full corrected frame for double-precision calibration
patches. Older native builds also keep the full-frame correction. Rebuild
with `python setup.py build_ext --inplace --force` in the MERlin environment
to enable streaming with the existing strip settings.

On x86-64 Linux, GCC 8 or later also builds kernels for CPUs with AVX-512F,
BW, VL and FMA. The extension selects the implementation at import. For
`highpass_sigma: 3`, the fast path stores 13 rows of the horizontal Gaussian
in a circular buffer and subtracts the vertical blur as each row is ready.
It uses the installed OpenCV Gaussian coefficients. A bitwise comparison
against OpenCV on a test strip checks the accumulation order once per cached
width. The ordinary OpenCV filter remains in use if the check fails, if
OpenCV optimizations are disabled, if the width is not a multiple of 16,
if fewer than 13 rows are available, or if the CPU lacks these instructions.

For a horizontally flipped uint16 camera frame, a contiguous reversal
prepares the source for interpolation. On supported AVX-512 CPUs the
affine warp tracks minima and maxima for four independent groups of eight
pixels, then combines those bounds for the row. The translation
clips groups of eight camera samples in double precision and truncates
them before conversion to float32.

With clipping enabled at `clip_stage: lowpass` and `lowpass_sigma` set
to 0 or 1, the native 13-tap path can write clipped pixels directly into
the cropped decoder band. For sigma 1 it keeps five rows of the second
Gaussian in another circular buffer. A separate bitwise check against
OpenCV guards the rounding order for this filter. Other settings retain
the existing filter sequence. Decode reuses the band allocation after
copying each strip's results into the plane. These optimizations require
no new analysis parameters.

Within a strip, the native Gaussian filter works on up to 384 columns at
a time when writing to a separate output band. At width 3,200, the
scratch space for both blurs drops from about 238 KiB to 29 KiB. The
active rows can fit in the CPU's first-level cache. Interior tiles
read the original six neighboring pixels on either side for the 13-tap
blur. Only the image edges replicate pixels. For the 5-tap blur, tiles
overlap enough to include two neighboring residuals on each side. Each
output column is written once. In-place filtering keeps full-width rows
so that later tiles cannot read pixels already changed by the filter.

The horizontal 13-tap pass evaluates eight independent vectors at a
time. It alternates loading pixels directly and shifting neighboring
vectors already in registers. The vertical pass processes four vectors
together. These changes keep the per-pixel arithmetic order checked
against OpenCV. Rebuild the native extension to pick up the new kernels.

### Single-pass warp

**`single_pass_warp` (Decode only, default `false`).** Set this boolean to
`true` to apply one bilinear interpolation to a chromatically corrected
readout. Both transforms map output coordinates back into the input frame.
Decode applies the round translation to the output coordinate, then the
chromatic transform, and samples the raw camera image at that location.
Readouts without a chromatic transform use the original translation.
Optimize and its calibration patches are unchanged.

One interpolation changes the effective blur and can change spot boundaries,
intensity and barcode calls. Use separate Decode outputs when comparing
settings and refit the adaptive threshold for a new analysis. An omitted or
false setting keeps the original sampling rule and fallback behavior.
When explicitly enabled, this option requires the native row-strip path
with affine correction, 2D uint16 corrected channels and round translations.
Decode stops with an error on incompatible inputs to keep the sampling rule
consistent across planes. Rebuild the extension with
`python setup.py build_ext --inplace --force` in the MERlin environment.

The prototype was tested on 12 LOW fields, seven planes per field, one
CPU core and 4 GiB, using the 13-column compact output. Over 24 paired
comparisons, complete Decode averaged 15.04 s with two passes and 14.68 s
with one. With a fixed filter, one pass kept 4,855,168 calls compared with
4,865,446 for two passes. Only 94.66% of two-pass calls matched a one-pass
call with the same field, z plane and barcode ID within one pixel.
Independent filter fits at a nominal 5% misidentification target produced
3.15% more calls with one pass. When fitting on six fields and scoring
the other six in both directions, estimated misidentification was 5.62%
for two passes and 5.52% for one. These comparisons measure agreement
and blank-based estimates on one acquisition.

### Decode speed across versions

We timed Decode from reading the raw DAX frames to closing the barcode
file. With one CPU core and 4 GiB, the two fields with 22 intensity
traces and a threshold cache averaged 19.30 s each. The other two fields,
with neither output, averaged 12.93 s. Each had seven planes, 22 readouts
and a 3,200 × 3,200 camera.
The acquisitions also differed in spot density and preprocessing.

| Comparison | Earlier | Updated | Speedup |
| --- | ---: | ---: | ---: |
| Four complete fields, mean per field against `dd553a0` | 16.18 s | 16.11 s | 1.004× |
| Two complete fields, sum against archived `dbf4275` | 402.25 s | 32.35 s | 12.44× |
| Four 768 × 768 regions, mean per region against `dbf4275` | 7.253 s | 1.315 s | 5.52× |
| Same regions against the upstream fork point `15ce55f` | 54.365 s | 1.315 s | 41.35× |

The first comparison ran each field twice per version in opposite
orders. Both versions used two interpolations, the batched writer and
the same columns per field. The updated version took 0.4% less time
overall and finished sooner in 4 of 8 pairs. The difference in total time
is within run-to-run variation. With images in memory, spatial preprocessing
went from 6.33 to 6.14 s per field.
Both repetitions matched all 5,925,920,000 filtered float32 inputs and
29,451,344 saved rows, including row order, indices, types and numeric
bytes.

The second comparison uses the two fields with archived full-plane
PyTorch timings from before CPU acceleration. The original jobs needed
more than 6 GiB of memory and ran on a different day with an 8 GiB
allocation. The updated jobs used 4 GiB, retained the same output
columns and added a threshold cache on the trace field. All 14,734,448
rows matched. This measures elapsed
time across runs, including changes in storage conditions. Both full
comparisons exclude decoded-image export and cross-plane deduplication.

For the last two rows, all three versions ran on the same CPU core per
field with 4 GiB, rotating the order across seven planes. Each read the
same locally staged camera region and wrote all 22 traces. Staging the
DAX data was outside the timer. The pre-acceleration version and the
updated one agreed on every pixel label and all 1,834,314 saved rows.
**The upstream comparison measures different workflows.** Aaron's
implementation handles chromatic correction and clipping differently.
Pixel labels differed at 67.87% of locations. The time ratio cannot be
interpreted as a speedup at equal output.

These timings cover Decode only. [Optimize](#optimize) and
[barcode filtering](#barcode-filtering) have separate benchmarks.

### Verification on complete fields

Four fields of 3,200 × 3,200 pixels, each with 22 readouts and seven z
planes, ran on one CPU core with a 4 GiB allocation per field. With the
six performance parameters omitted, Decode chose 256-row strips, four
read workers, sparse matching, grouped extraction and batched writing.
All 29,451,344 saved rows matched the explicitly configured accelerated
run at `0ee48f3`, including row order, index, data types and numeric bytes.
Two fields included per-bit traces. The comparison covered DAX loading
through HDF5 output with decoded-image export disabled.

For the streaming correction comparison against `9f260c1`, each of these
four fields ran twice per version, reversing the run order on the second
pass. Both versions used 256-row strips, four read workers, one CPU core
and 4 GiB per field. The two fields with traces also wrote threshold
caches. The table shows means over the eight runs per version.

| Measure per field | Previous main | Streaming | Reduction |
| --- | ---: | ---: | ---: |
| Spatial preprocessing with raw images in memory | 7.74 s | 7.05 s | 9.0% |
| Spatial preprocessing during Decode | 8.40 s | 7.93 s | 5.7% |
| Complete Decode through barcode writing | 19.49 s | 18.93 s | 2.9% |
| Mean peak process memory | 2,991 MiB | 2,560 MiB | 14.4% |

The first two rows measure the same stage under different conditions.
The in-memory test alternated versions on each raw plane and hashed each
filtered band outside the timer. The integrated measurement subtracts
foreground reader wait from retrieval time. Seven of eight complete
runs were faster. Timing varies with file caching and node load. Both
passes matched all 28 planes of float32 decoder inputs and all 29,451,344
barcode rows, including the saved traces. The four cached threshold
columns also matched their source tables.

The Gaussian filter comparison used `5b744ac` as the baseline, with
streaming correction enabled in both versions. We repeated the same
four-field protocol on an AVX-512 node, reversing the order for each
field. Two fields used the sigma-3 high-pass alone and two added a
sigma-1 low-pass. Compare times within this benchmark because CPU load
and filesystem caching can vary between runs.

| Measure per field | `5b744ac` | Tiled Gaussian | Reduction |
| --- | ---: | ---: | ---: |
| Gaussian filters and clipping with raw images in memory | 3.08 s | 1.90 s | 38.3% |
| Spatial preprocessing during Decode | 7.84 s | 6.75 s | 14.0% |
| Complete Decode through barcode writing | 18.85 s | 17.75 s | 5.8% |

All eight complete runs were faster. Mean peak process memory was similar
at 2,548 and 2,555 MiB. Both repetitions matched the filtered decoder inputs
and saved barcode rows bit for bit, including the optional intensity traces.
The cached threshold columns matched the corresponding barcode tables.

**Reusing translated rows.** We tested the overlap cache and parallel
range check against the previous local implementation on four fields
from two datasets. We reversed the run order for each field. Standard
Decode used batched output and retained traces on the two dense fields.
A separate test on those two fields used the 13-column compact writer.
Each job had one pinned CPU core and 4 GiB. Times are mean seconds per
seven-plane field.

| Measurement | Before | After | Time saved | Faster pairs |
| --- | ---: | ---: | ---: | ---: |
| Warp and translation with resident images | 2.855 | 2.618 | 8.3% | 8/8 |
| Spatial preprocessing with resident images | 6.402 | 6.231 | 2.7% | 8/8 |
| Spatial preprocessing during standard Decode | 7.469 | 7.281 | 2.5% | 6/8 |
| Complete standard Decode | 17.253 | 17.084 | 1.0% | 6/8 |
| Spatial preprocessing during compact Decode | 7.225 | 7.074 | 2.1% | 4/4 |
| Complete compact Decode | 12.852 | 12.629 | 1.7% | 4/4 |

The first two rows came from a separate test with the same raw planes
in memory. The warp timer covers the translation and corrected-row
readers. The wider spatial timer includes setup, copying the overlap
and filtering. Complete Decode includes loading through barcode file
close, with image export disabled. The stages overlap in scope.
File-read delays varied, especially on the first pass.

Both passes matched all 5,925,920,000 filtered float32 input values and
29,451,344 standard barcode rows, including indices, order, dtypes and
intensity traces. The compact test also matched all 21,804,360 rows
and the same 877,400 passing calls at the saved pooled cutoff.

We also tested storing the two interpolation fractions at every pixel.
This added 156.25 MiB per 3,200 × 3,200 transform. On one plane from each
dataset, corrected readouts took 3.0% and 1.2% longer even after excluding
cache construction. Decode continues to compute the fractions on demand.

The pixel decoder comparison used `7336c52` as its baseline. Both versions
used the tiled Gaussian filter and the same sparse matching kernel. Each
version ran twice on each of the four fields with the order reversed,
one pinned CPU core and 4 GiB per field. The two trace fields also wrote
threshold caches. Times below are seconds per field from this comparison.

| Measure | `7336c52` | Updated | Time saved |
| --- | ---: | ---: | ---: |
| Calibration, normalization and trace writes | 2.65 | 2.20 | 0.45 |
| Matching, distances and thresholds | 2.10 | 2.11 | −0.01 |
| Remaining pixel work including plane assembly | 1.10 | 0.26 | 0.84 |
| Total pixel decoding | 5.85 | 4.58 | 1.28 |
| Complete Decode through barcode writing | 20.94 | 19.87 | 1.07 |

The first three rows partition the pixel timer. Savings use unrounded
means. Pixel decoding fell by 29.2% on the fields with traces and 10.7%
on the other fields. All eight pixel timings improved. Seven of the
eight complete runs were faster, with 5.1% less wall time on average.
Node activity and filesystem caching affect the complete run. Use the
paired baseline for each comparison when evaluating a change.

Both repetitions matched all labels, magnitudes and distances for
269,360,000 pixels, all 2,772,000,000 returned trace values and all
29,451,344 saved barcode rows bit for bit. Separate numerical tests
covered calibration values near rounding boundaries and a blocked
fallback that replaces partially written traces.

The spot extraction comparison used `97cad3f` as its baseline. Both
versions ran twice on the same four fields with one pinned core and
4 GiB per job. Run order reversed on the second pass. Times are mean
seconds per seven-plane field. Extraction excludes barcode writing.

| Measure | `97cad3f` | Updated | Time saved | Reduction |
| --- | ---: | ---: | ---: | ---: |
| Spot extraction with 22 traces | 5.79 | 3.32 | 2.47 | 42.6% |
| Spot extraction without traces | 1.79 | 1.29 | 0.51 | 28.3% |
| Spot extraction across all fields | 3.79 | 2.30 | 1.49 | 39.2% |
| Barcode writing across all fields | 2.33 | 2.67 | -0.33 | -14.3% |
| Complete Decode through barcode writing | 18.89 | 17.83 | 1.06 | 5.6% |

The first two rows split the fields by trace setting. Savings use
unrounded means. Writing took longer on the trace fields, offsetting
part of the extraction savings. All eight extraction times and all
eight complete runs improved. Mean peak process memory went from
2,571 to 2,360 MiB.

Both repetitions matched all 29,451,344 saved rows, including row order,
indices, column types and numeric bytes. Threshold caches matched the
source tables. Alternating extractors on identical decoded arrays also
gave identical in-memory columns before the writer's type conversions,
including 479,695,920 per-bit means per repetition.

The writer comparison used `cf652a3` as the baseline. Both versions
kept the original columns and compression on each field. Each ran twice,
reversing the order, on one pinned CPU core with 4 GiB per field. The
first two rows separate the two acquisitions. Times are seconds per
seven-plane field.

| Measure | `cf652a3` | Native row packing | Reduction |
| --- | ---: | ---: | ---: |
| Writing with 22 traces and threshold cache | 4.70 | 4.48 | 4.7% |
| Writing without traces or cache | 0.50 | 0.45 | 9.4% |
| Writing across all fields | 2.60 | 2.46 | 5.2% |
| Complete Decode across all fields | 17.70 | 17.77 | -0.4% |

Writing took less time in all eight pairs. Complete Decode was faster
in five, with no overall speedup. The other stages and filesystem
load varied between runs. Both repetitions matched all 29,451,344 saved
rows, including the index, column order, numeric bytes and threshold
cache values.

We also tested reducing output on the **same two fields with 22 traces**.
All rows below use the updated writer. Storage includes the threshold
cache where enabled. Each row averages four complete runs.

| Output | Writing | Complete Decode | Storage per field |
| --- | ---: | ---: | ---: |
| All 37 columns and cache | 4.48 s | 21.44 s | 1,214 MiB |
| 15 columns and cache | 1.51 s | 15.63 s | 359 MiB |
| 15 columns without cache | 1.12 s | 15.29 s | 268 MiB |

All 15 retained columns and indices matched across 21,804,360 rows
per repetition. Using the same saved bin edges, the blank and coding
histograms matched. Applying the existing pooled cutoff for the 5% target
selected the same 877,400 rows with identical retained values.
These measurements exclude diagnostic image export, threshold fitting
and filtering from Decode time. A new analysis can omit traces when it
does not need per-bit values. Older saved tables are unchanged.

**Compact storage.** The compact writer comparison used `6961e9f` as the batched baseline.
We ran both versions in opposite orders on one core and 4 GiB per job.
All four fields had a 15-column run without the threshold cache. The
two dense fields also had a 37-column run with all per-bit intensities
and the threshold cache. Compare writers within each row. The two sets
of fields have different average numbers of calls.

| Seconds per seven-plane field | Batched | Compact | Reduction |
| --- | ---: | ---: | ---: |
| Writing 15 columns | 0.80 | 0.66 | 16.7% |
| Complete Decode, 15 columns | 14.92 | 14.67 | 1.7% |
| Writing 37 columns with cache | 4.40 | 2.93 | 33.4% |
| Complete Decode, 37 columns with cache | 21.41 | 20.05 | 6.4% |
| Read four of 15 columns | 0.37 | 0.14 | 62.5% |
| Read four of 37 columns | 1.38 | 0.20 | 85.6% |

The 15-column writer took less time in 7 of 8 pairs and the 37-column
writer took less time in all 4 pairs. Complete Decode took less time in
6 of 8 and 4 of 4 pairs respectively. Filesystem load and time
spent waiting for images varied across runs.

The four-column reads scanned the primary files directly with the
threshold cache bypassed. The compressed primary files shrank by
3.4% for 15 columns and 5.5% for 37 columns.
The two dense fields took 1.11 s to write with 15 columns in the batched
layout and 0.84 s in compact. The two smaller fields averaged 0.48 s
and 0.49 s respectively, with no clear speedup.

Reading a few columns benefits from skipping the rest of each record.
There are tradeoffs for workloads that need all columns. With traces,
mean full read time rose from 1.67 to 1.87 s. Gathering the rows selected
by the pooled filter took 1.48 s with batched storage and 1.68 s with
compact. Mean peak Decode memory rose by about 98 MiB with traces.
All Decode runs stayed below 2.9 GiB.

To isolate the benefit of storing repeated values once, we replayed a
single plane of 1,595,730 calls with the compact writer, alternating
between compressed arrays and scalars for the four constant columns.
Everything else stayed the same, including the implicit row index. Across
eight pairs on temporary storage, mean write time fell from 99.7 to
93.1 ms with 15 columns and from 247.8 to 239.0 ms with 37 columns.
The file shrank by 101 KiB in both cases.

Both repetitions preserved all 29,451,344 rows in the 15-column runs
and all 21,804,360 rows in the 37-column runs, including row order,
indices, dtypes and numeric bytes. The two dense fields gave identical
blank and coding histograms and the same 877,400 selected calls
at the saved pooled cutoff for the 5% target.

**Packed traces.** On the two dense fields, 186,090,986 of 479,695,920
per-bit measurements were exact positive zeros (38.8%). The table below
compares the compact writer from `dd553a0` with the packed writer on these
fields. Both save the same 37 columns. Each field ran in both A–B–C and
C–B–A order on a single CPU core with 4 GiB. The middle run always used
compact storage without a cache. Times are means per seven-plane field.

| Measurement | A compact with cache | B compact without cache | C packed without cache |
| --- | ---: | ---: | ---: |
| Write barcodes | 2.70 s | 2.42 s | 1.53 s |
| Complete Decode through file close | 18.56 s | 17.98 s | 17.43 s |
| Total storage | 1,152 MiB | 1,062 MiB | 847 MiB |
| Full read | 2.10 s | 2.51 s | 1.20 s |
| Select and gather passing calls | 1.82 s | 1.83 s | 1.05 s |

With the cache off in both runs, packing reduced mean write time by
37.0% and file size by 20.2%. Actual gains depend on the fraction of
zeros and storage performance. The read and selection timings were
measured separately. Decode excluded image export, and selection
excluded writing filtered tables. Every repetition matched all 37
columns and row indices over 21,804,360 calls. The threshold histograms
matched and the existing pooled cutoff selected the same 877,400 calls,
including all per-bit values.

**Filter summaries and global coordinates.** The previous two comparisons
used both signal and distance summaries. For the following comparison,
the new writers kept only the summaries used for filtering, and derived
global x and y wherever the calculated coordinates matched exactly.
Both layouts disabled the threshold cache. The same two dense fields
ran twice in reversed order on one core with 4 GiB per job. Times are
mean seconds per seven-plane field, including an unusually slow 1.21 s
compact write.

| Measurement | Compact 15 → 13 columns | Packed 37 → 35 columns |
| --- | ---: | ---: |
| Storage (MiB) | 258.7 → 141.3 | 847.4 → 729.9 |
| Barcode writing | 0.869 → 0.825 | 1.413 → 1.343 |
| Complete Decode | 13.90 → 13.74 | 16.95 → 17.01 |
| Read all retained columns | 0.546 → 0.394 | 0.758 → 0.700 |
| Select and gather passing calls | 0.696 → 0.588 | 0.967 → 0.859 |

The two unused summaries accounted for 69.4 MiB per field. Global x and y
accounted for another 48.0 MiB. The compact file shrank by 45.4%, while
the packed file with all 22 traces shrank by 13.9%. Total Decode time
changed little. Each repetition matched every retained value, including
all six coordinates over 21,804,360 rows. The threshold histograms and
the 877,400 calls selected at the saved pooled cutoff also matched.

**Skipping unused spot calculations.** We repeated the two-field test
with the same 13- and 35-column formats on both sides. The baseline
calculated all four summaries and global x and y before writing. The
new path computes only mean intensity and minimum distance, and saves
the standard alignment transform directly. Each field ran in both
orders on one core with 4 GiB. Times are mean seconds per seven-plane
field, with the threshold cache and image export disabled.

| Stage | Compact 13 | Time saved | Packed 35 | Time saved |
| --- | ---: | ---: | ---: | ---: |
| Spot extraction | 1.890 → 1.535 | 18.8% | 3.199 → 2.794 | 12.7% |
| Barcode writing | 0.694 → 0.605 | 12.8% | 1.264 → 1.216 | 3.8% |
| Extraction and writing | 2.584 → 2.140 | 17.2% | 4.464 → 4.010 | 10.2% |
| Complete Decode | 13.714 → 13.257 | 3.3% | 16.884 → 16.448 | 2.6% |

The largest saving came after grouping pixels into spots. The remaining
work to assemble the spot table fell by about 0.25 s per field in both
formats. Complete Decode took less time in all eight pairs. File sizes
were unchanged. All retained values, indices and dtypes matched over
21,804,360 calls per repetition, including reconstructed coordinates
and all 22 traces in packed mode. The blank and coding histograms
and the same 877,400 passing calls matched at the saved pooled cutoff.

### Other decoding options

**`softmax`, `softmax_dot_product`, `softmax_temperature`**. Besides the best
codeword, these modes compute a softmax over the dot products, which gives each
pixel the probability of its top codeword. `softmax_temperature` sets how sharp
that distribution is. This gives a per-pixel confidence instead of a single
distance, for workflows that weigh calls by confidence or train models on them.

**`adaptive_crop`** (default on). After registration, each FOV has margins where
the warped image has no data, because the round was shifted relative to the
reference. The baseline excluded one fixed `crop_width` from every edge of every
FOV, which is too little where the shift is large (empty pixels get decoded) and
too much where it is small (valid pixels are thrown away). `adaptive_crop`
reads each FOV's own transformations and excludes exactly its invalid region.
Each edge is cropped by the larger of the fixed `crop_width` and that edge's
invalid margin, not their sum, and `crop_width` can differ per edge. The
margin is taken from how far the warp moves the frame's four corners, so a
registration with a rotation is covered as well as a pure shift.

Only the decode codebook's own bits enter a pixel's call, so only their
missing data can corrupt it: the margin is taken over that codebook's data
channels (`adaptive_crop_channels` `codebook`). Rounds that only another
library or a stain uses can drift further; counting them would cut pixels
where every bit of this codebook is valid. Two libraries registered with one
warp task therefore get different crops.

With `crop_in_image_space` (default on) the image is cut to that region
before decoding, so the invalid strip is never decoded. (Without it the whole
frame is decoded and only `crop_width` is filtered afterwards, so barcodes
from the strip are kept.) Barcode x, y are written in the full frame (the
crop corner is added back), the same frame as segmentation and the stage
positions, by the tiled and the untiled decode alike. A molecule cut by the
crop edge keeps only its inside part.

**Crop records** (`crop_bounds_<fov>.json`). Each FOV's crop is saved when
the FOV is decoded: its bounds, the fixed crop and the adaptive margin of each
edge, the channels the margin was taken over, and the bounds of the barcodes
kept. Steps that need to know which part of a FOV was decoded read the record
(`get_crop_record`, `get_crop_bounds`, `get_crop_bounds_table`) instead of
recomputing the crop from settings or transformations that may have changed
since. `DeduplicateBarcodes` uses it to drop a barcode-space decode's
detections outside the valid region (`crop_to_valid_box`), and Optimize
writes the same record for the region it measured its scale factors on.
Cell assignment pools the barcodes of overlapping FOVs, and neighbouring
FOVs' decoded regions overlap (next paragraph), so a molecule in the shared
strip is in both FOVs' barcode tables; the records give each FOV's decoded
region, so a step that pools neighbouring FOVs can tell where those regions
overlap.

**`crop_width` default 50** (was 100). Neighbouring FOVs share a strip of
tissue. A cell in that strip is decoded whole by at least one of the two FOVs
only when each FOV's fixed crop is at most (overlap - cell diameter) / 2.
With 100 px on each edge of a 2048 px frame and the usual ~10 % overlap, the
two decoded regions barely meet, so seam cells are cut in both copies. 50 px
leaves room for cells up to about 100 px at that overlap. Edges where the
warp leaves missing data are still cut at the adaptive margin, which can be
wider than the overlap; there the seam keeps a gap. Optimize uses the same
default, and so does `CrossFOVCompositeWarp`'s `fill_threshold` (see
Registration).

**`adaptive_edge_margin`** (default 2 px). Where the adaptive margin sets an
edge, the pixels just outside have no data in at least one bit. The image is
cut there, so a molecule crossing the edge keeps only a fragment, next to
pixels whose filtering saw the empty strip. In image space the barcodes
whose centroid lies within this margin of such an edge are dropped. Edges set
by the fixed `crop_width` have valid data outside and keep every barcode.
The record lists which edges the margin applied to and the bounds of the
kept centroids (`barcode_bounds`).

## Reusing Python processes

The [standard workflow](docs/analysis/standard.md#reusing-a-worker-across-fields)
uses one interpreter for up to four fields of the same task. Each worker
imports libraries and loads the task once. A group processes its fields
in order, and a separate group can start on another worker. Each field
with standalone work retains its own files and completion marker.

Preprocess only writes histograms and QC examples. With histograms
disabled, its jobs and completion check cover just the QC fields. For
example, fields 4, 5 and 9 share one command with `-i 4,5,9`. When
there are no outputs, the generated workflow omits both the field
jobs and the Preprocess completion check. The saved task is still
loaded by Optimize and Decode, and their inputs include the upstream
dependencies needed to process the images.

The four-field workflow was checked on 12 LOW fields from 0528 and
eight fields from 0521, using one CPU and 4 GiB per worker. LOW ran
one standalone Preprocess group for its three QC fields. The 0521
run needed none. Compared with earlier runs that scheduled every field,
all 166,918,646 raw rows and 7,785,748 filtered calls matched exactly,
including row order and values. The comparison reused the fitted
Optimize calibration. LOW refit the pooled threshold and reproduced its
six arrays and cutoff exactly. The 0521 check reused the reference
threshold.

### Earlier comparison of process reuse

The following benchmark predates the four-field default and the
removal of empty Preprocess jobs.

On 12 paired 0528 LOW fields, a worker had one CPU and 4 GiB. Each group
ran both ways on the same worker, with the order reversed between groups.
The following seconds per field include launching Python through exit,
including all image reads, computation and output writes for each command.

| Task | One field per process | Three fields per process |
|---|---:|---:|
| RigidWarp | 14.87 | 13.04 |
| Preprocess | 4.92 | 2.60 |
| Decode | 25.66 | 21.83 |
| Filter05 | 6.79 | 4.33 |
| **Summed worker time per field** | **52.24** | **41.80** |

The four tasks used 20.0% less worker time in total. Two 0521 fields
processed together showed a similar reduction. The test held Optimize
calibration and the filtering threshold fixed. Independent threshold fits
from each set of Decode tables reproduced the same histograms and cutoff
within each acquisition. All 140,515,295 raw and 5,343,798 filtered rows
matched exactly. Scheduling, queue time, calibration, threshold fitting
and task-wide completion checks are excluded. Actual turnaround depends
on available workers, storage and how evenly the groups finish.

## Registration

### Shared fiducial frames in 2D

`RigidWarp` estimates the translation of each round before Optimize. Two
readouts can point to the same fiducial camera frame. For each FOV,
`FiducialCorrelationWarp` uses the source filename and frame index together
to identify repeats. It filters the reference once, computes its Fourier
transform once, then correlates each distinct frame against that reference
with the same 100× subpixel upsampling. The reference is also correlated
with itself to preserve its error and phase measurements.

For example, 22 channels sharing 11 frames including the reference require
11 forward transforms and 11 correlations, down from 44 and 22. The task
retains only the reference spectrum and each small registration result
between frames. It still writes one transformation and one metrics row per
channel in the original order. Each FOV starts with an empty cache.

This runs automatically for 2D registration without a search window.
Window centers can differ between channels that share a frame, so
`search_window_px` keeps the per-channel search. The `register_3d` path
and fluorescence image resampling are unchanged.

On 14 paired MOP fields, registration fell from 28.09 to 12.39 seconds
per FOV against `85a8dd3` with one CPU and 4 GiB per worker. Each field
ran once per version on the same worker, alternating order across fields.
These times include fiducial reads and output writes and exclude Python
startup. Acquisitions with fewer shared frames can save less.

| Dataset | FOVs | Previous s/FOV | Reuse s/FOV | Identical Filter05 rows |
|---|---:|---:|---:|---:|
| 0528 LOW | 12 | 27.98 | 12.37 | 4,865,446 |
| 0521 | 2 | 28.80 | 12.52 | 478,352 |

Each run used its own regenerated transformations and the same saved
Optimize calibration for that dataset. Decode covered all seven z planes.
Each version fitted its own pooled threshold at a nominal 5% misidentification
target. All 312 transformation matrices, registration metrics, 140,515,295
raw barcode records and 5,343,798 filtered records matched exactly, including
the saved row order and index. The three filtered QC images also matched.

### Depth registration

**`FiducialDepthWarp3D`** (replaces `FiducialCorrelationWarp3D`). In thick,
expanded tissue, the drift between rounds is not one offset: the gel swells
or shrinks between rounds, so z shifts by an amount that grows with depth, and
xy drifts by different amounts at different depths. The removed task measured
the bead stack once per round and spread the result linearly through depth.
The new task measures the z offset plane by plane by correlating the bead
stacks, fits it as a polynomial in depth, then measures xy at each corrected
depth and fits that as a polynomial too. Plain cross-correlation is used
throughout, with searches bounded around the expected answer. The rigid offset
can be refined through the stack (`rigid_plane_search`), and fits with large
residuals are flagged. When a stack has too few usable bead samples, it
borrows the curve of the same round from neighbouring FOVs instead of fitting
noise. With `depth_fit` `pspline` (default `polynomial`) every curve in depth
(z, xy, and the coefficients of the linear part or the field below) is instead
a penalised cubic spline, a straight line unless the samples call for more;
`z_depth_fit`, `xy_depth_fit`, `affine_depth_fit` and `bspline_depth_fit`
choose per curve. A spline is local: at the stack ends it follows the last few
samples and extrapolates their slope, where a polynomial is held by every
sample.

The computations are a separate package,
[depth-warp](https://github.com/jiahaozhang2025/depth-warp), with one module per step
(rigid offset, z shift, xy shift, the linear part and the field on one plane
pair and in depth, the round angle) and the polynomial and spline curves as
two implementations of the same methods. The registration had grown to most of
the warp code and is independent of the rest of MERlin; as a package it can be
tested, versioned and reused on its own, and the per-plane fits work on any
pair of 2D planes. MERlin keeps its side: the tasks in
`merlin/analysis/depth.py`, and in `merlin/util/depth.py` the choice of each
step's curve from the options, the reading of the bead planes and the tables.
Until 2026-11-30 the task was `FiducialPolynomialWarp3D` in
`merlin/analysis/warp.py`, which still loads; moving the code changed no
result.

*In-plane rotation, one angle per round (`FiducialRoundRotation` with
`rotation_task`, off by default).* The sample can also turn slightly about the
optical axis between rounds. A translation then aligns the middle of the frame
and leaves the corners off by the angle times the distance from the centre,
which a per-plane xy offset cannot remove. The design takes the turn to come
from the stage: the whole sample turns as one rigid body, so every FOV of a
round turns by the same angle, while the translation differs from FOV to FOV
because the stage does not return to exactly the same place. The angle is
therefore measured once per round, not per stack, and this round angle is the
only rotation MERlin estimates.

The round task measures, in every FOV and for every fiducial stack, a rigid
angle on one shallow plane of the 3D bead stack: the first plane the z samples
use, compared at the depth that correlates best. The coarse shift comes from
the usual rigid offset. The two planes are cut into tiles, each tile is
correlated within the usual bounded window, and the tile displacements are
fitted with a shift and a rotation about the frame centre (no scale), weighted
by tile snr and robustly trimmed. One residual pass on the plane turned back by
the first estimate removes the few-percent underestimate of a single tile fit.
The median over FOVs is the round's angle. FOVs whose own angle is untrusted,
or deviates from the round angle by more than a few robust standard deviations,
are flagged in the round task's tables and in `rotation_status`, but still get
the round angle. A scale is fitted alongside the angle as a diagnostic and
never applied.

The registration task then turns every moving stack back by its round's angle
before it measures anything, and from there it measures only the rigid offset,
the z drift and the xy drift, on the turned-back planes, per FOV as usual. The
angle and the depth-dependent shift are applied together in a single
resampling. Without `rotation_task` nothing is turned and the tables have no
rotation columns. A FOV whose bead field deforms with depth (stretch or shear
of the gel) is not described by the round angle, which is the rigid part only;
`affine_correction` (below) models that part.

By default the angle is taken from the bead stack, not from the 2D coverglass
frame: the frame is imaged at one depth only, and in late rounds its angle
disagreed with the bead stack's, FOV by FOV and in the round median. Lida
Cheng's `rotation_correction`, which fits one angle per FOV on the 2D frame,
was the starting point. `measure_on` `fiducial_frame` measures the same tile
fit on the 2D frame instead. There the beads lie on the coverglass, where
swelling or shear of the gel between rounds cannot move them, there is no
depth to match, and the frame often holds the most beads. The trust gate
then has no depth to check and keeps only the alignment score. Which of the
two follows the turn of the sample better can differ between datasets, so
compare them on a dataset before relying on either.

On the 2D frame the tile fit starts from the frame's own rigid offset, not
from the registration's walk into the bead stack. The tiles search only a
small window around the coarse shift, and the stack's offset a few microns
deep can sit several pixels from the coverglass beads' offset, which would
use up that window. The registration can then follow the same surface-first
order (`rigid_source` `frame`): the surface shift and the angle from the
round task, the surface shift measured again on the 2D frame turned back by
the round angle, and the depth fit (z search, xy polynomial, `z_xy_refine`)
from that shift. One reference, the coverglass beads, then sets both the
shift and the angle, and everything below the surface is left to the depth
fit, which searches its usual window around the surface shift at each depth.

The angle is measured on one shallow plane, not through the whole stack.
Angles fitted per stack through its whole depth scattered more than the turn
of a rigid sample allows, mostly at the edges of the sample, and where a FOV
deviated, the deviation came from the deeper planes; on the shallowest bead
plane it agreed with the rest. A bead field that changes with depth is
therefore treated as deformation of the gel, not as a turn of its own, and no
per-stack angle is fitted. (Task files written with the removed per-stack
option, `rotation_correction` without `rotation_task`, are read as CHANGES.md
says.)

In the transformation table, `xshift`/`yshift` remain the displacement of the
frame centre, and the angle and its centre go in their own columns. A reader
that ignores the new columns is therefore still right at the centre and off
only by the turn towards the corners. If the table held the shift applied
before the rotation instead, that reader would also be off at the centre, by
about the angle (in radians) times the shift, 0.7 px for a 400 px shift at
0.1 deg. The rigid transforms in `offsets_<fov>.npy` and the fiducial QC
images include the angle. A `rigid_only_channels` channel gets the round angle
too, with its rigid offset measured on turned-back frames.

*A per-FOV linear part that changes with depth (`affine_correction`, off by
default).* The gel need not move as a rigid body. Near the edges of a sample a
FOV's bead field can stretch, shear and turn a little further than the round
angle, by amounts that grow with depth, and a translation per depth cannot
remove that either: the centre is aligned and the corners stay off. With the
option on, each FOV and stack also gets a 2x2 linear part L(z) about the frame
centre, which may change with depth. It is measured where and how the xy shift
is. At every depth the xy pass samples, the moving plane is taken at the
fitted z, turned back by the round angle (with `rotation_task`) and shifted
by that depth's xy sample. Both planes are cut into tiles, as for the round
angle, and the tile displacements are fitted with a translation and a linear
part, weighted by tile snr and robustly trimmed. One residual pass on the
plane resampled with that fit removes the few-percent underestimate of a
single fit. Each of L's four elements is then fitted as a curve in depth
(a polynomial unless `depth_fit` says otherwise), with the same robust
trimming as the xy fit. A stack with too few usable samples keeps the identity
and is registered exactly as without the option, with a flag. So does a stack
whose z fit failed: its planes would be compared at a zero z curve, so it is
not measured, and it keeps the identity when `finalize()` gives it the
neighbours' z curve. With `rotation_task` the round angle stays the only
rotation that is estimated for the whole round, and L's small rotation part is
per FOV and is treated as part of the gel's deformation. Without it the planes
are not turned back and L also takes up the turn of the whole sample, FOV by
FOV, for datasets whose round angle cannot be measured reliably.

Two details matter when the beads cover only part of the frame, as they often
do at a sample edge. A tile that beads cover only partly measures the
displacement where its beads are, so the fit uses the centroid of the tile's
correlation weight, not the tile centre. Likewise a whole-frame correlation
measures the shift where the frame's beads are. With a linear part, the shift
at the frame centre then differs from it by L(z) - I times the distance from
the beads' centroid to the centre, and that difference is added before the
shift is fitted in depth. The table keeps `xshift`/`yshift` as the
displacement of the frame centre and gains L's elements and its centre; the
transform is centre + R L (p - centre) + shift, the order in which the
measurement composed them. The z offset is untouched, and a per-plane z tilt
across the frame is not modelled. That tilt matters for L too: the tiles of a
sample are compared at one depth, so with a tilt they are compared at
different relative defocus across the frame, and a tile's apparent
displacement can change with defocus. This shows up as scatter of the samples
about the depth fit (`affine_fit_status` reports it). Each element is fitted
as a straight line in depth by default: on real stacks, higher orders
predicted held-out samples no better and extrapolated to the deepest samples
worse.

*A per-FOV smooth field across the frame that changes with depth
(`bspline_correction`, off by default).* A gel can also bend across the frame,
which no linear part removes. With the option on, each FOV and stack instead
gets a smooth displacement field g(z) over the frame, a cubic tensor B-spline
with `bspline_intervals` intervals per side, zero at the frame centre. It is
measured at the same depths and in the same way as the linear part, from
`bspline_tiles` x `bspline_tiles` tile displacements, but fitted by penalised
least squares with a smoothness penalty whose weight generalised
cross-validation picks per sample; heavily penalised, the field is bilinear
and so still holds every linear map. Each coefficient is then a curve in
depth, and the xy samples are moved by the field's mean over the frame,
weighted where the frame correlation's beads are, for the same reason as
above. A stack with too few usable samples, or whose z fit failed, has no
field and is registered exactly as without the option. The option is not
combined with `affine_correction`, which the field already contains. With
`rotation_task` the field is measured, like every other step, on planes
turned back by the round angle, and the angle is applied after it, as for a
linear part: the round angle is pooled over every FOV, while the field is
fitted per FOV. `bspline_channels`
limits the field to the stacks of the listed data channels, e.g. to test a
field on one round against the field on every round. Beyond the depths of a
stack's good samples the coefficient curves run on across planes no sample
saw, and over a long gap the field can reach hundreds of pixels at the frame
border, which Decode's adaptive crop then trims from the whole FOV;
`bspline_end_hold` holds each coefficient at its value at the outermost good
sample instead.

*Confirming the rigid walk (`rigid_walk_confirm`, off by default).* The walk
searches its first plane wide, about zero, so that it can overrule a 2D frame
that is badly wrong. Every later plane is searched only close to the running
best. On a dense, self-similar bead field, the wide search can lock onto a
ghost peak hundreds of pixels from the true one, with a marginally higher
score. No later plane then corrects it. With the option on, a first-plane
answer far from the 2D answer must be confirmed by a wide search one walk step
deeper. If it is not confirmed, the 2D answer is kept and the walk stops. The
check starts from the first plane on purpose: two deeper planes can agree on
the same ghost. The confirming peak must pass the same snr test as the first
plane, and a peak at zero shift does not count when the 2D answer is far from
zero: two frames from the same camera share its fixed pattern, which
correlates at exactly zero shift whatever the sample did.

*Sampling z at each depth's own xy (`z_xy_refine`, off by default).* The z
offset of each sampled plane is found by correlating the moving planes,
shifted by one xy, against the fixed plane. That xy is the rigid offset, which
describes the bead stack only near the depth where it was measured. In some
stacks the xy moves by a few pixels with depth, as a step or a ramp. The deeper
z samples then compare bead textures a few pixels apart, which do not
correlate, so they fail the score gate and the z fit is lost or rests on a few
shallow samples. The xy pass does not have this problem: it searches a window
around the rigid offset at every depth and finds the drift. No single rigid
offset can fix this, because none is right at every depth; taking it from a
deeper plane only moves the problem to the shallow samples. With the option
on, the z samples are measured a second time, each shifted by the fitted xy at
its own depth, and z is refitted and xy measured again on the new z curve.
The refined samples are used unless fewer of them pass the gate.

*Dropping zero-shift locks among the xy samples (`xy_reject_zero_lock`, off
by default).* The camera's fixed pattern, which `rigid_walk_confirm` keeps
out of the rigid offset, also reaches the per-depth xy samples. On a plane
with little bead texture, such as the glass beyond the tissue or a deep plane
without beads, the zero-shift spike of the fixed pattern can beat the beads
inside the xy window, and the sample reads (0, 0) although the stack is
offset. When the window misses zero shift by a pixel or two, its best pixel
is the spike's shoulder at the window edge facing zero. A run of such samples
pulls the top or the bottom of the cubic towards zero, and where nearly every
sample of a stack locks, the stack is registered at zero shift. With the
option on, a sample counts as a lock when the correlation at zero shift is at
least the window's best, the window's best pixel is within 3 px of zero shift,
and the stack's rigid offset is more than 2 px from zero. Near-zero samples of
stacks within 2 px of zero score like every other sample (they really sit
there), while beyond 2 px they score far lower. A lock is left out of the xy
fit, as if trimmed. When fewer samples are left than the polynomial needs
(`xy_polynomial_order` + 2), the stack takes its rigid offset at every depth,
which is what the coverglass beads measured. Otherwise xy is the cubic through
the kept samples at every depth, also beyond the outermost of them, so where
most of a stack locks, on glass for example, the cubic can run off beyond the
kept samples: check the stacks with many locks, or set `xy_end_hold` (off by
default), which continues a polynomial xy curve beyond the outermost kept
samples as a straight line with the polynomial's value and slope there.

The test takes the rigid offset for where the stack sits. A stack whose xy
drifts by a few pixels with depth can really pass within reach of zero, and its
samples there are flagged although they are measurements; dropping them leaves
the cubic to cross the gap alone. With `xy_zero_lock_keep_px` (default 0, off)
a flagged sample is kept when it lies within that distance of the straight line
between the nearest unflagged samples above and below it: a true lock reads
about zero while its neighbours sit where the stack is. A block of flags at an
end of the stack, with no unflagged sample beyond it, stays dropped.

Two additions were tried and left out of the default. Holding xy at its value
beyond the outermost kept sample, always on, changed almost nothing once the
fiducial filter kept only the brightest pixels (`zero_below_percentile` 99);
`xy_end_hold` is its opt-in, straight-line form. A larger minimum rigid offset
(3.5 px) kept near-zero samples that were mostly camera locks.

**`CrossFOVCompositeWarp`** (from Lida Cheng). When the stage drifts between
rounds, part of a FOV's field in a late round was imaged by the neighbouring FOV
instead. Per-FOV registration can only mark that strip invalid, so its molecules
are lost even though the pixels exist. This task links each FOV to its
neighbours through their round-0 beads, measured with a self-test. It fills the
invalid strip with the neighbour's registered image and tells Decode to crop
only what still could not be filled. Planes shifted by at most `fill_threshold`
are not filled, since the fixed crop removes such a margin anyway; that only
holds while `fill_threshold` is no larger than the decode's `crop_width`, so it
defaults to the decode default (50 px). The warp cannot read the crop of the
tasks that use it, so a different `crop_width` needs the matching
`fill_threshold`. The margins and the fill read the registration as a pure
translation, so a `PolyWarp` with `rotation_task` is refused.

## Optimize

**`optimize_backend`** defaults to `auto`. Set it in `OptimizeLoop` or in an
individual `OptimizeIteration`. Each fragment still uses the selected FOV
and z plane, the previous iteration's calibration and the same thresholds.
Use `legacy` to run the original whole-plane matching, region measurements
and per-spot fitting for comparison.

For untiled CPU dot products with PyTorch, Optimize tries the sparse
weight-four matcher and falls back to blocked matching. The first
iteration's float32 scale factors can use the same kernel because
subtracting float64 backgrounds already makes the division float64.
The scale factors saved on disk keep their original type.

The standard 2D workflow loads each bit once. With the native warp
extension and compatible local filters, Optimize decodes in 256-row
bands and assembles the entire calibration region before labeling spots.
A spot can therefore span a band boundary. Optimize retains the corrected frames
and round translations until the spot positions are known. On square
frames with the same warp task, it interpolates only the 6 by 6 raw
neighborhoods needed for chromatic measurements. This avoids a second
read and warp of the full stack. Incompatible settings keep the original
image source, including any requested hot-pixel correction.

The codebook lookup gathers all required words at once. The optional
`_spot_fit` extension combines raw pixel interpolation and radial fitting.
It checks the reduction order against NumPy at runtime. Without a matching
build, MERlin uses the batched Python calculation. Singular gradients use
the reference fit. Each color pair retains the original barcode and on-bit
order.

**`optimize_read_threads`** defaults to 0 for synchronous reads. Set it
to 4 to try read-ahead on local DAX data. Each worker then opens DAX
files in parallel and reads the requested channels in file order.
During an OptimizeLoop it can prepare the next field and z plane while
the current fragment is being matched and measured. Only one upcoming
raw plane is queued.
Other formats, remote portals and incompatible preprocessing recipes
keep the usual reader.

**Repeated draws.** When the same field and z index are sampled twice
in one eligible round, OptimizeLoop assigns both to the same worker.
It materializes separate barcode tables, samples and refactors for
every draw, so each retains its weight. Each worker loads the previous
calibration once per batch, builds one decoder and computes the adaptive
margin once per field. Each draw still records the calibration it used.
A new batch, including a retry, loads the inputs again.

For compatible 2D planes, Optimize and Decode read the registration table
once when preparing the channels. They index the table by data channel in
codebook bit order. The decoder builds the sparse codebook lookup once
and shares it across row bands. The score calculation and tie order stay
the same.

**Reusing reference channels across rounds.** `reference_cache_mib` is an
optional memory budget on `OptimizeLoop` with `num_workers` set to 1 and
the standard `OptimizeIteration` task. The default is 0. On the accelerated
crop path it can keep the filtered float32 reference channels for a field
and z plane that will be drawn again. The saved draw order gives priority
to planes needed sooner. Entries live only until the loop exits or the
space is needed for another plane.

A hit requires matching reference pixels, shifts, bit positions, image
dimensions, crop, strip height and filter settings. MERlin checks the
camera pixels by SHA-256. It still loads the raw planes for chromatic
sampling, processes the other colors, applies the current intensity
calibration and recomputes the calls and fits.

**Single-worker cache benchmark.** Leave the cache off for the
[standard workflow](docs/analysis/standard.json). On 12 fields with seven
z planes each, the 800 MiB cache held two crops. Across ten rounds of
12 draws, ten hits saved 0.50 seconds while 14 cache writes added
3.62 seconds. These figures come from replaying the 24 affected draws
twice, reversing the test order on each draw.

| Optimize configuration | Mean elapsed (s) | Mean CPU (s) | Peak memory (MiB) |
| --- | ---: | ---: | ---: |
| Before the calibration and registration reuse changes | 392.2 | 288.26 | 2,392 |
| Updated defaults, cache off | 392.2 | 283.54 | 2,036 |
| Updated defaults with an 800 MiB cache | 392.2 | 286.53 | 2,792 |

Each configuration ran three times with one CPU and 4 GiB. The workers
read the same images concurrently from shared storage, so their elapsed
times tracked one another closely. One complete calibration from each
configuration fed an independent Decode and adaptive filtering run.
All 4,865,446 filtered records matched across all 37 columns in row order.

Fragment totals include setup, calibration, barcode output, chromatic
measurements and optional TIFF writing. Earlier totals stopped after
barcode writing. Compare complete fragment times when benchmarking.

**Four-worker benchmark.** On 3200 × 3200 DAX images with 22 readouts and a
252-word codebook, ten iterations of 12 draws took 94.2 seconds, down
from 128.5 seconds at `ac69855`. Four persistent workers each had one CPU
core and 4 GiB. The benchmark started with saved registration transforms,
ran the iteration tasks and finalizers in order and excluded worker startup
and output verification. It left Optimize TIFFs off, as in
[standard.json](docs/analysis/standard.json). That example uses one worker,
so its elapsed time will differ. Shared storage and cache state also affect
these timings.

| Mean seconds per computed plane | ac69855 | Updated |
| --- | ---: | ---: |
| Read, register, filter and assemble bands | 1.80 | 1.51 |
| Match pixels | 0.80 | 0.71 |
| Measure scale factors and extract spots | 0.59 | 0.37 |
| Measure chromatic samples | 0.64 | 0.15 |
| Setup, output and remaining work | 0.14 | 0.15 |
| Complete plane | 3.98 | 2.89 |

Times include only the part of input latency visible to the worker.
The updated run computed 112 planes and populated eight repeated draws,
reading 2,464 frames in total. Peak worker RSS fell from 3,406 to
2,263 MiB. Enabling four DAX readers took 94.3 seconds and raised peak
RSS to 3,119 MiB. The timing difference was too small to justify that
extra memory by default. All 120 saved fragment results, including 2,575,418 barcode
rows, 15,452,508 chromatic sample pairs and all ten rounds of calibration,
matched the archived run exactly. On a second acquisition with TIFF input,
two single-worker rounds also matched across all 24 draws.

**`finalize()`**. Each optimize iteration's scale factors, backgrounds,
barcode counts and chromatic corrections used to be computed lazily, on the
first request. That came when the next iteration's fragments started, all at
once, so every fragment missed the cache and recomputed them, the chromatic fit
included. `finalize()` computes them once when the iteration completes, and
everything downstream reads the saved result.

**`chromatic_from_fragments`** (default on). The chromatic correction used to be
fitted in one job after the iteration, which reloaded every image and barcode.
Each fragment already holds its FOV's images and barcodes, so it now saves raw
displacement samples, and `finalize()` pools them into a single fit. That gives
the same fit as one job. Averaging per-fragment fits instead would let fragments
with few barcodes distort the rotation and scale.

**`chromatic_on_preprocessed`** selects the preprocessed stack for these
measurements. Preprocessing clips negative values, which can shift the spot
centroids slightly. This setting stays off by default, so the fit uses
registered raw intensities.

**Crop region** (`scale_factor_region` `crop`). Decode applies the scale
factors only inside each FOV's crop region, the per-codebook region (fixed
crop per edge, widened by the adaptive margin) it decodes. Optimize now
measures them on exactly those pixels. On the standard 2D path, Optimize
filters with a halo outside the crop and matches just its interior.
Full-frame diagnostics and segmentation masks still require whole-frame
matching. Optimize labels the molecules inside the region,
as an image-space Decode does: a molecule on the edge keeps only its inside
part, and molecules within `adaptive_edge_margin` of an edge the adaptive
margin set are left out. The scale factors, backgrounds and barcode counts,
the stored barcodes and the chromatic samples measured on them all come from
what is left. A pixel's call depends on its own trace only, so this is what
decoding the region alone would give.

The scale calculation reuses the area-filtered spot labels after any
edge exclusions. On the cropped strip path it retains the normalized
traces of called pixels and a lookup table for the fit. Grouping spot
rectangles by size preserves the zeros outside each component, including
their contribution to the mean and the optional background minimum.

Before, only the stored barcodes were taken from the region (by centroid,
whole molecules, the last row and column included), and the scale factors,
backgrounds and counts came from every decoded pixel of the frame. That
included the strip the warp leaves without data, where a pixel's trace lacks
at least one bit and Decode never looks. How much of that strip entered the
estimate depended on each FOV's drift, not on the signal. `full_frame` keeps
that behaviour, so older runs can be reproduced.

Optimize runs before Decode and cannot read its settings, so it computes the
region from its own `crop_width`, `adaptive_crop`, `adaptive_crop_channels`
and `adaptive_edge_margin`. Their defaults are Decode's; the two tasks should
keep the same values, or the factors are measured on a different region from
the one they are applied to. Each FOV's region is recorded as Decode records
its own (`crop_bounds_<fov>.json`).

**`chromatic_threads`**. When `chromatic_from_fragments` is off and the
correction is fitted in one job, this parallelises that job over FOV/z planes.

**`OptimizeLoop`**. A barcode optimize run is a chain of `OptimizeIteration`
tasks, each starting from the previous one's scale factors. Writing ten of them
by hand in the analysis json is long and error-prone. `OptimizeLoop` declares
the chain once and expands into the same ordinary iteration tasks, so nothing
downstream changes. `per_iteration` varies a setting between iterations.
`num_workers` runs fragments in parallel processes.

**`ImageScaleFactors`**. The barcode optimizer sets each bit's scale factor so
that the mean intensity of decoded "on" pixels matches across bits. For a
genuinely dim bit, that mean includes background that the decoder itself pulled
in. The loop answers by lowering the factor, which inflates the bit and pulls in
more background. It can then converge to a stable but wrong value, and the
codewords containing that bit get over-called. Blank-based filtering cannot
detect this, because the extra calls look like real ones. `ImageScaleFactors`
estimates each bit's signal amplitude and background directly from the
preprocessed images, with no decoding, so there is no feedback loop.
It can replace the optimize task for Decode, or seed a short barcode-based
refinement. It also records how much each bit's estimate moves across a range
of settings, so its sensitivity to them is measured on every run.

**Per-bit bias freeze**. The barcode optimizer does not settle on a fixed answer
for a dim bit: every round pushes it further in the same direction, so more
iterations are not better. Given a reference of expected gene abundances, each
round estimates every bit's bias, i.e. how far genes using that bit are over-
or under-called against the reference. If an update made a bit's bias worse, it
is rolled back for that bit only. Bits that are still improving keep updating,
and bits that have turned are held in place.

## Per-bit alignment

Registration aligns each round by its fiducial beads, and the chromatic map
aligns each colour to the reference colour once for the whole dataset. The RNA
signal of one bit can still sit a fraction of a pixel away from another's.
Pixel-based decoding compares one pixel across all bits, so such an offset
lowers a molecule's magnitude and raises its distance, and the filter then
loses real molecules.

The molecules measure the offset themselves. A confidently decoded molecule
appears in several bits, and its localized position in two of its ON bits
differs by the two bits' relative offset. Over many molecules a robust
least-squares fit gives one xy shift per bit. Only differences are observed,
so the shifts are fixed to mean zero. `OptimizeBitAlignment` fits each
(fov, z) on its own, because the offsets differ between fields.

- **Held-out validation**: the shifts are fitted on the molecules they are then
  judged on. Splitting the plane into checkerboard tiles, fitting on one set
  and validating on the other, tests whether they generalize. A plane whose
  held-out error does not fall keeps zero shift, so a poor fit cannot make a
  plane worse than registration alone.
- **One resampling**: `BitAlignedWarp` composes the shift into the base
  transformation instead of shifting the registered image again, which would
  interpolate twice.
- **Frozen calibration**: molecule selection and decoding must use the same
  chromatic map, scale factors and backgrounds. `OptimizeRawCalibration` stores
  them once with a checksum, and the alignment results carry it, so shifts are
  never applied under a different calibration. Scale factors are not refitted
  after alignment.
- **Depth-independent base warp only**: the aligned sampler reads each plane at
  its own z with one transformation per channel. A base warp that resamples
  depth or moves xy with depth would lose that correction, so it is refused
  rather than flattened.

## Preprocess

**`fft_highpass_sigma`**. A high-pass filter applied in the frequency domain,
before the usual spatial high pass. It removes broad, slowly varying background
across the whole field at a cost that does not grow with the filter width. This
also lets MERlin reproduce filter chains of the form FFT high pass -> spatial
high pass -> low pass.

**Camera hot pixels (`HotPixelMap`, `hot_pixel_task`)**. A hot pixel is a
camera defect that reads high at the same camera position in every frame.
Registration moves each round by its own shift, so the same defect lands at a
different registered position in each round; where rounds of one codeword have
nearly the same shift, the defect lights several of its bits at one position
and decodes as a molecule on every plane. The map is made from the data: per
channel, the median of raw frames from many FOVs and planes removes the tissue
and keeps fixed camera features; a pixel more than `excess_threshold` above
its 5 x 5 median there is a candidate. It is called hot only when it is a
candidate in at least `min_channels` channels of the same camera, because a
bright feature of a single channel is not a camera defect. The pixels are
replaced, by the median of their non-hot 3 x 3 neighbours, in each raw frame
before anything moves them (depth blend, chromatic correction, warp), where
they are still single pixels at known positions. The correction is a
preprocess option, so registration and its saved transformations do not
change, and without it the images are exactly as before.

## Barcode filtering

**Sharing decoded records.** The standard workflow fits a pooled
threshold before it can decide which records to keep. Decode already
has all the data needed for that fit when it writes each plane. With
`write_threshold_cache` enabled on Decode, it also writes
`barcode_data_<fov>.h5.threshold` alongside the complete barcode table.
This compressed HDF5 file contains the stored barcode ID and area
(uint16), mean intensity and minimum distance (float32). These are the
original values, so changing the histogram resolution or intensity
transform requires no new decoding. By default Filter reads the complete
records once to preserve all columns of the surviving rows.

The option is enabled in [standard.json](docs/analysis/standard.json)
and defaults to off elsewhere. It trades disk space and a small increase
in write time for a faster pooled fit. The main table remains authoritative.
The reader checks the source file identity, size, timestamps, row count
and cache schema. HDF5 checksums protect compressed chunks. If the cache
is missing, stale or unreadable, the reader continues from the main table
at the first unread row. Resetting an enabled Decode fragment removes its
cache. The cache files can also be removed after a run. Existing decoded
tables can use the faster bin lookup without any extra files.

**Measured cost of the disk cache.** Each acquisition contained 12 fields
of seven planes with per-bit traces. On one core with 4 GiB, repeating
Threshold twice per method on the same tables gave these mean times.
The updated path uses the same exact float32 bin lookup as Filter.

| Acquisition | `39d59e4` | Updated without disk cache | Updated with disk cache | Extra storage |
| --- | ---: | ---: | ---: | ---: |
| LOW | 38.45 s | 32.89 s | 7.28 s | 1.15 GB |
| HIGH | 35.66 s | 30.40 s | 7.08 s | 1.05 GB |

In a separate replay through the Decode writer, Threshold and Filter,
the extra files cost 5.8 s on LOW and 6.2 s on HIGH to write. The sum
of the three stages fell from 132.8 to 103.7 s on LOW and from 124.0 to
98.7 s on HIGH. The replay includes writing all decoded tables, filtered
tables and sampled images. It excludes reconstructing the input planes,
image processing, startup and verification. These are storage-dependent
timings for those three stages. Shared storage load can change them.

**Building the pooled histogram.** `GenerateAdaptiveThreshold` samples up
to 20 completed fields by default to choose the intensity range. The
distance and area edges are already known. With `threshold_backend` set
to its default of `auto`, the task reads up to 131,072 records at a time
from the disk cache or the complete table. For each sampled barcode it keeps
the transformed intensity and a single index encoding blank or coding,
distance bin and area bin. With float32 intensity and the standard grid
these arrays use six bytes per barcode.

Once the intensity edges are known, the task bins the cached intensities
and counts the combined indices with `numpy.bincount`. As before, intensity
and distance use right-closed bins, area uses left-closed bins, and values
outside the grid fall into the nearest edge bin. Unknown barcode IDs can
affect the sampled range and contribute to neither count histogram.
Fields outside the sample are read once as they become available.

`threshold_cache_mb` caps the retained sample arrays at 1024 MiB by
default. A sampled field that exceeds the remaining space is reread in
full batches during counting. No partial field is counted twice. Set the
limit to 0 to keep only the current batch. The worker also needs space
for the reader, temporary arrays, histograms and Python runtime. The
cache lives only in memory. Resuming from saved bins and counts skips
completed fields and needs no cache.

Set `threshold_backend` to `legacy` for the DataFrame implementation.
Location strata, custom database implementations, overridden counting
methods and overlapping blank and coding IDs use that path automatically.
Both paths use the same sampling rule, saved arrays and cutoff solver.

**Earlier threshold benchmark without the disk cache.** Each acquisition had 12 completed fields with
per-bit traces. All 12 fit in the sample cache. Times include reading
the decoded tables and saving the threshold task results. They exclude
worker startup, the separate cutoff calculation and downstream filtering.
Each time is the mean of two runs on the same worker per acquisition,
reversing the order of the implementations for the second comparison.
Each worker requested one core and 4 GiB. Shared storage and file cache
state can affect these measurements.

| Acquisition | Input rows | `cdd633b` | Updated | Peak RSS before → after |
| --- | ---: | ---: | ---: | ---: |
| LOW | 132,868,311 | 71.5 s | 27.7 s | 4,238 → 1,635 MiB |
| HIGH | 120,360,580 | 64.0 s | 25.6 s | 3,911 → 1,549 MiB |

The original LOW task finished despite its reported peak exceeding the
requested memory. The bin edges, histograms and cutoffs matched exactly.
Applying the 5% target and reopening the saved results reproduced all
11,974,873 retained rows across both acquisitions, including row order
and all 37 columns. For larger runs, most fields may fall outside the
sample. With saved bin edges, counting the same fields once took 27.0 s
versus 46.0 s on LOW and 25.5 s versus 39.3 s on HIGH.

**Applying the pooled cutoff.** With `filter_backend` set to its default
of `auto`, `AdaptiveFilterBarcodes` reads standard numeric PyTables records
into a reusable buffer of 16,384 rows. HDF5 still decompresses full records,
including per-bit traces. Only intensity, distance and area determine the
decision. The filter saves complete records for surviving rows, in order,
and builds one DataFrame from them. Memory therefore depends on how many
rows pass. Optional z duplicate removal still sees all survivors in the
field together. Diagnostic images still use the final surviving labels.

The filter computes the keep mask once per field using the strict
blank-fraction cutoff. For float32 intensity after transformation and
float32 distance, it groups values by the high 16 bits. If both ends of
that range fall in the same bin, a lookup gives the exact answer.
For a range that crosses an edge, it searches the saved edges with the
original value. Other precisions use the original values throughout.
The 65,536 possible uint16 area values each have their own lookup entry.

Filtered tables keep their row labels, column types and auxiliary search
index. By default the writer packs batches and builds the index after
writing. An explicit `barcode_write_backend` still takes precedence.
Choose `pandas` for the pandas writer or `batched` to skip index creation.
Use `filter_backend` = `legacy` for the previous whole-field read and
selection. Custom selection methods, nonstandard table layouts and
location-stratified filtering keep their existing paths.

**Filter benchmark.** On the same two acquisitions as the threshold
benchmark, the filter used the saved thresholds with the nominal 5%
target. Each time covers 12 fields, including cutoff calculation, table
reads and writes, index creation and the three sampled TIFFs. The two
implementations ran in both orders on the same worker per acquisition.
Times are means of two runs, and peak memory is the higher of the two
measurements. Each worker had one core and 4 GiB. The measurements
exclude worker startup and output verification.

| Acquisition | `5847494` | Updated | Time saved | Peak RSS before → after |
| --- | ---: | ---: | ---: | ---: |
| LOW | 42.6 s | 28.5 s | 33.0% | 3,096 → 1,105 MiB |
| HIGH | 45.8 s | 32.1 s | 30.0% | 2,919 → 1,161 MiB |

Every run reproduced the 11,974,873 retained rows across both acquisitions,
including row order, index and all 37 columns. Indexed queries returned
the same rows. The six filtered images matched pixel for pixel.

**`threshold_solver_method: cumulative_bins`** (default). The adaptive filter
bins barcodes by intensity, distance and area, ranks the bins by blank
fraction, and keeps the best bins up to the target misidentification rate.
Because whole bins are kept, the rate as a function of the threshold is a step
function. The baseline searched it with Newton's method, which assumes a smooth
function, so on a step function it can stall on a flat step or jump past the
target.
`cumulative_bins` sorts the bins by blank fraction and adds them one at a time,
which finds the largest set of bins at or below the target directly and the
same way every time.

**`overshoot_toward_target`, `overshoot_tolerance`**. With whole bins the exact
target is usually unreachable: the last bin below it can leave the rate well
under target. These options allow the next bin when it lands closer to the
target, as long as it stays within the tolerance above it.

**`intensity_transform`**. The baseline always binned log10 intensity, which
spreads the bins evenly over the large intensity range. That remains the
default; `linear` is available as an alternative.

**`LogisticFilterBarcodes`, `l2_regularization`, `max_iterations`**. A
per-FOV filter that fits a logistic regression to separate blank from coding
barcodes using mean intensity, distance and area. It then keeps barcodes below
the blank-probability cut that meets the target misidentification rate. It is a
smooth model with three coefficients instead of a histogram with thousands of
bins, so it does not depend on bins being well populated. It needs no separate
threshold task. `l2_regularization` and `max_iterations` control the fit.

**Location-stratified filter (`location_strata_path`,
`location_stratified`)**. The adaptive threshold fits one histogram over all
barcodes, so a location where blank calls are more common than average passes
at a threshold set mostly by the other locations, so the misidentification
rate can sit above the target there and below it elsewhere. With
`location_strata_path` the threshold task
reads, for each barcode, a location code from a per-FOV label volume made from
the segmentation (`merlin/util/locationstrata.py`: `codes[plane, row, col]` at
`rint` of the barcode's z, y, x minus the volume's origin; outside the volume
the sidecar's `outside_code`), and also builds one histogram per location with
the same bins. `location_stratified` on the filter then fits each location's
threshold on its own histogram, so the target holds in each location. A
location with too few blank molecules for a stable fit
(`location_min_blank_molecules`) keeps the pooled rule, i.e. exactly the
unstratified filter there. For a deduplicated molecule z is its brightest
detection's plane, so the location is read at the voxel a partition by plane
would assign. The filter refuses to run if the volumes' sidecar changed since
the threshold was fit.

### Reference filter output

Set `"barcode_write_backend": "reference"` on the pooled
`AdaptiveFilterBarcodes` task to store a selection instead of copying
the surviving rows. This is useful when Decode will stay in place
and few downstream steps need a full table. Copied HDF5 tables remain
the default. See the [reader example](docs/analysis/standard.md#save-only-the-rows-selected-by-filter05).

Threshold fitting needs the barcode ID to distinguish blank and coding
calls. Once the threshold is fitted, selection needs only mean intensity,
minimum distance and area. On preview fields the filter also reads z
and the component label (`unique_id`) to mask the image. Standard Decode
can supply the first three columns from its threshold cache. Packed and
compact Decode tables can read the requested columns directly.

A component label can recur on another plane, and a barcode ID can recur
many times in one field. The file `barcode_data_<fov>.bits` therefore
stores one bit per physical Decode row. The reader preserves the original
column types, row order and pandas index, including duplicate labels.
It checks a SHA-256 digest of the header and mask, the task names, field,
target, selection count and the source file identity, size and timestamps.
The header also records the fitted cutoff. The source check uses metadata
and does not hash every Decode row.

Keep the original Decode tables. A missing or changed source, a missing
mask or a corrupt selection raises an error. Rerun the filter after
replacing a source or refitting Threshold. A field with zero surviving
calls is valid. If Decode omitted a table for an empty field, use copied
output. Reference output requires the native pooled threshold from the
same Decode, `filter_backend` set to `auto`, and z deduplication disabled.
It supports read-only queries through MERlin. Choose copied output for
direct HDF5 access, independent archives or repeated full-table reads.

**Matched Filter05 replay.** One CPU and 4 GiB per worker, seven planes
per field. Each row sums elapsed seconds over the fields, with source
files preloaded before timing each method. Timings include cutoff lookup,
selection, output and requested preview images. They exclude startup,
Decode, threshold fitting, preloading and verification. The last two
columns include a single full read through the MERlin reader.

| Decode source | Fields | Copy | Reference | Copy + read | Reference + read |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0528 LOW, 37 columns and threshold cache | 12 | 22.53 | 10.21 | 23.20 | 21.99 |
| 0528 LOW, packed, 37 columns | 12 | 17.98 | 6.10 | 18.63 | 14.19 |
| 0521, 15 columns and threshold cache | 8 | 4.46 | 1.84 | 4.63 | 3.26 |

For each source the copied and reference outputs matched the corresponding
saved result exactly. The 0528 checks covered 4,865,446 calls and three
preview images. The earlier packed source had a different plane order
and index from the newer standard run. Matching by field, plane and
component gave identical values in every column. The 0521 check covered
2,920,302 calls with previews disabled. Filter output alone fell from
572.8 to 16.6 MB on standard 0528 and from 92.3 to 4.3 MB on 0521.

Storage conditions matter. Without explicit preloading, filtering and
one full read took 39.34 s copied and 38.33 s by reference on standard
0528. On 0521 the corresponding times were 5.47 s and 6.92 s. Reading
the full source repeatedly can outweigh the initial filtering savings.

## Molecule deduplication

**`DeduplicateBarcodes`**. Decode works plane by plane, so a molecule in focus
over several planes is called once on each of them. The adaptive threshold
counts what it is given: fitted on those per-plane detections, it meets its
misidentification target per detection. Real molecules repeat across planes
far more often than blank calls do, so once the repeats are collapsed (the
filter's `remove_z_duplicated_barcodes` keeps the brightest of them) the rate
per molecule is above the target. Merging the detections first, on the raw
decode, makes the target hold per molecule:

    Decode -> DeduplicateBarcodes -> GenerateMoleculeAdaptiveThreshold
           -> AdaptiveFilterBarcodes

The threshold and the filter take the deduplication task as their
`decode_task`: it has the barcode table, codebook and decode settings they
read. Detections are linked when they have the same barcode, lie within
`xy_radius_px` of each other and sit on different planes at most
`max_z_gap_um` apart; a molecule is a connected group of links, so it can span
more than the gap. The gap is a depth in um, read from the dataset's z
positions, so one setting means the same physical gap at any plane spacing; it
must be at least the plane spacing for adjacent planes to link. Each molecule
keeps the barcode, plane and `unique_id` of its brightest detection, so
per-plane consumers (the filtered images, partition by plane) find it on a
plane where it was detected, and it records how many planes it was seen on and
the depths it spans.

`molecule_features` sets the three numbers the threshold bins. `sum`
(default) uses the whole molecule: the area summed over its planes, and its
detections' intensity and distance averaged with their areas as weights (the
intensity is then the mean over all its pixels). `average` counts each
detection once, whatever its size: the intensity and distance are the plain
means over the detections, and the area is their mean area rounded down to
whole pixels. The barcode table stores area as an integer and the
threshold's area edges are whole numbers, so the rounded-down area lands in
the bin the exact mean would; the exact mean is `area_sum` / `n_detections`.
`brightest` takes all three from the brightest plane, the detection
`remove_z_duplicated_barcodes` keeps. All other columns are the same in the
three modes, and several deduplication tasks can read one decode, one per
setting. `summed` and `all_planes`, the former names of `sum`, are still read
as `sum`, so analysis files and saved tasks that use them load unchanged.

Leave `remove_z_duplicated_barcodes` off in Decode and in the filter of this
chain: in Decode it deletes detections before they can be merged, and after
the merge every row is already a molecule.

**`GenerateMoleculeAdaptiveThreshold`**. A molecule's summed area is several
planes' worth, while the base threshold's area bins are the unit edges 1 to
`area_bins` + 1, so most molecules would share the top bin and area would stop
separating good calls from bad ones. This threshold sets the edges from the
molecules' own areas, with about equal numbers of molecules per bin. Most
molecules share a few small areas, so a heavily tied area gets a bin of its
own and the remaining bins are shared out over the rest; the requested number
of bins is kept unless there are fewer distinct areas. The edges are saved and
reused on a rerun.

**`crop_to_valid_box`** (off by default). A barcode-space decode
(`crop_in_image_space` off) decodes the whole frame and filters only
`crop_width`, so its detections in the strip the warp leaves without data
reach the threshold. With the option on they are dropped before linking,
using the region the decode recorded for the FOV. An image-space decode has
nothing outside that region to drop.

## Settings that must agree

These tasks do not check each other's settings, so a few values have to be
kept equal by hand:

- Optimize and Decode: the same `crop_width`, `adaptive_crop`,
  `adaptive_crop_channels` and `adaptive_edge_margin` (the defaults agree),
  so the scale factors are measured on the pixels they are applied to.
- `CrossFOVCompositeWarp`: `fill_threshold` at most the smallest `crop_width`
  edge of the tasks that decode its images.
- `FiducialRoundRotation` and the `PolyWarp` that names it in `rotation_task`:
  the same filter, rigid-walk and z-gate settings, since the round task runs
  the registration's own measurement code.
- The deduplicated chain: `GenerateMoleculeAdaptiveThreshold` and
  `AdaptiveFilterBarcodes` take the `DeduplicateBarcodes` task as
  `decode_task`, with `remove_z_duplicated_barcodes` off in Decode and the
  filter.
- Location strata: the volumes must be in the barcode table's frame (the
  registration the segmentation was made on, full-frame x, y, and z = plane
  index). The stratified filter and its threshold task read the same
  directory; the sidecar digest recorded at the fit is checked when filtering.

## Example images

Every run now leaves a few images to inspect without anyone having to ask:
preprocessed images, decoded images and filtered images. All three tasks draw
the same few FOVs and z plane from `write_images_seed`, so the same field can be
compared before decoding, after decoding and after filtering. Images used to be
off by default or written for every FOV, which was either nothing to look at or
an enormous amount of output. Decoded images are now plain 2D TIFFs per channel
that open directly in Fiji. The older zarr format remains readable.

## Grouped output layout

A dataset's analysis folder used to hold every task folder and every dataset
file side by side, which becomes hard to navigate with dozens of tasks. New
datasets group task folders by pipeline stage (Prepare, Optimize, Decode,
Segment, Export, Other) and put codebooks, data organization and other dataset
files under `Files`. Existing flat datasets keep working unchanged, and
`merlin.util.regroup` converts one when wanted.

## Segmentation

**Cellpose-SAM**. Cellpose 4 (Cellpose-SAM) segments well across tissues and
stains without training a model per tissue, and it cannot load cellpose 2/3
models. Supporting both versions meant two code paths with different APIs, and
some of the old ones were silently broken. The segmentation tasks now use
cellpose 4 only, which keeps one maintained path; older segmentations are redone
with Cellpose-SAM.

**`z_index`**. Segmenting every plane and linking the planes in z adds
errors where cells are out of focus or split between planes. Many tissue
sections are thin compared with a cell, so one well-focused plane holds most
cells. `z_index` segments that one plane and uses its outlines on every plane,
so barcodes from all planes are assigned to the 2D cells. This is a common
convention for MERFISH tissue sections.

**`FilterCells`**. Segmentation also outlines objects that are not cells: tiny
fragments, thin slivers, and large empty shapes in background areas. Size and
shape alone cannot separate all of them from small real cells. Barcode content
can, but barcodes are only assigned to cells after partitioning. `FilterCells`
therefore runs after a provisional partition and removes objects that are too
small, too thin, have too few barcodes, or have too low a barcode density. It
saves a before/after mask and a per-object status table, so every removal can
be checked. Final partitioning then uses the kept cells.

**`CellPoseSegmentBitComposite3D`**. Some runs image no cell stain (no polyT or
DAPI), but the MERFISH bit images themselves outline cells: mRNA is dense in the
cytoplasm and sparse between cells. Blurring each bit turns its spots into a
smooth density, stretching each bit to the same range keeps a bright bit from
dominating, and averaging the bits of each colour gives a three-channel image
that cellpose can read like a stain. Off-the-shelf models do not recognise
cells in this image well, so the task is meant for a model finetuned on the
same composite against stained segmentations from a related run.

## Stitched decoding (from Lida Cheng)

Decoding FOV by FOV loses or duplicates molecules near FOV edges: a spot cut by
the edge is decoded from partial image data, and overlapping FOVs decode the
same molecule twice. The stitched workflow first registers all FOVs and rounds
into one coordinate system using bead measurements. It then decodes the sample
as one volume, giving every molecule near a boundary the surrounding image from
the neighbouring FOVs. Each molecule belongs to exactly one output tile, and
duplicates across tiles and z are removed globally.

- **Required review**: registration errors spread silently into every later
  step, so decoding does not start until a reviewer accepts the registration
  evidence with a decision file. That file names the hash of the evidence that
  was reviewed.
- **Frozen inputs and code**: a full run is long. Each run copies its
  metadata, stage scripts and MERlin code at the start and checks their hashes
  before every stage, so editing the repository mid-run cannot change a run in
  progress. Every stage writes a receipt with output hashes, which lets a rerun
  skip finished work safely.
- **Validated profile only**: the registration and sampling steps were checked
  for one acquisition geometry. Other geometries are rejected until they are
  validated, rather than run on unchecked assumptions.
