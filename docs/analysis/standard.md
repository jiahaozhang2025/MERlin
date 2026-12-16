# Standard MERFISH analysis

[standard.json](standard.json) takes a MERFISH acquisition from
fiducial registration to a table of filtered barcodes for each field of
view (FOV). It ends at `Filter05`. Segmentation and cell assignment are
separate analyses.

Use this example when per-round 2D translations and chromatic correction
are appropriate. MERlin reads field and z counts from your dataset and
readout names from your codebook. Choose the crop width, filter scales,
area thresholds and distance thresholds for your acquisition. Use the
[confocal example](confocal.md) for a workflow with depth-dependent
registration and cell assignment.

## Generate the workflow

Copy `standard.json` into the `analysis` subdirectory of your MERlin
`PARAMETERS_HOME`. Supply the dataset's own data organization, microscope
parameters, codebook and stage positions in the corresponding
`dataorganization`, `microscope`, `codebooks` and `positions` directories.
Use a fresh analysis directory. Replace the file names and dataset name
in the command below.

```bash
merlin sample_name --generate-only \
  -a standard.json -o data_organization.csv -m microscope.json \
  -c codebook.csv -p positions.csv
```

Check the readout names, frame indexes,
fiducial frames, z order, camera orientation, pixel size and stage positions
before running. To execute the generated workflow with Snakemake, run the same command without
`--generate-only` and add `-n` with your available core count. See the
[installation instructions](../../README.md#installation) for dependencies.

## What the seven tasks do

| Task | Role and settings |
| --- | --- |
| `GlobalAlign` | Use the field positions to place barcode coordinates in the sample. |
| `RigidWarp` | Register the fiducials in 2D with a 3-pixel high-pass sigma. |
| `Preprocess` | Apply a 3-pixel high-pass and 1-pixel low-pass, then clip negatives. Deconvolution and pixel histograms are off. |
| `Optimize` | Fit scale factors and chromatic corrections in ten successive iterations. Each samples 12 FOV and z pairs with replacement, using seeds 1 through 10. |
| `Decode` | Decode every z plane with the fitted calibration. Save per-bit intensity traces. |
| `Threshold` | Pool all decoded fields into 20 × 20 × 20 bins of log intensity, distance and area. |
| `Filter05` | Apply the adaptive threshold with a nominal misidentification target of 0.05. Keep calls from separate z planes. |

The loop creates `Optimize1` through `Optimize10`. A draw of 12 pairs can
include the same field more than once. Both Optimize and Decode use a
100-pixel crop per edge, enlarged where registration requires it. Optimize
uses an area threshold of 5, distance threshold of 0.5176 and magnitude
threshold of 1. Decode uses 2, 0.8 and 0 respectively. Preserve that
distinction when reproducing the example. Chromatic calibration measures
positions on registered raw images.

The 5% setting is a target estimated on the fitted sample. Check the
achieved rate and the call distribution on independent fields before
transferring these settings to a different experiment.

## Resource and output choices

### Reusing a worker across fields

RigidWarp, Preprocess, Decode and Filter05 default to four fields per
Python process. The example shows `"fragment_batch_size": 4` next to
each task's `analysis_name`. Set it to 1 for one job per field or to
retain the original wildcard rule names. This scheduling option stays
out of saved scientific parameters. Regenerate the workflow after
changing it. Optimize and Threshold keep their existing scheduling.

For 12 fields, RigidWarp, Decode and Filter05 each have three field
jobs. Snakemake can schedule these groups in parallel. Names such as
`Decode_batch_0` and `Decode_batch_4` identify the first field in each
group. Allow enough job time for all fields in a group.

Preprocess remains available to Optimize and Decode for on-demand image
processing. With `save_pixel_histogram` disabled, only the selected QC
fields get standalone work. The default three QC fields share one job
and retain their original field numbers. If `write_preprocessed_images`
is also disabled, there is no Preprocess job or completion rule. Its
consumers wait directly for the warp and any hot-pixel correction.
Enabling histograms schedules all fields.

With a separate cluster launcher, `python -m merlin -t Decode -i 0-3 sample_name`
runs fields 0 through 3 sequentially. A comma-separated selection such as
`-i 4,5,9` runs only those fields. An indexed CLI retry skips completed
fields whose markers remain on disk.

### Worker resources

The example starts with one Optimize worker and one z plane at a time
in Decode. Increase `num_workers` on the `Optimize` task after measuring the
memory needed by one worker. Iterations depend on one another, so the
workers parallelize fragments within an iteration.

[Optimize](../../DETAILED_WALKTHROUGH.md#optimize) uses
`"optimize_backend": "auto"` by default. With compatible native extensions,
this example reads each bit once per distinct field and z plane in a
round and reuses the registered raw pixels for chromatic calibration.
Keep `chromatic_on_preprocessed` off to preserve that calibration.
To reproduce the previous execution
path, set `"optimize_backend": "legacy"` in the Optimize parameters.
Full-plane fallbacks and larger acquisitions can exceed 4 GiB per worker.

Each worker automatically reuses the previous calibration and decoder
within a round. Leave `reference_cache_mib` at its default of 0 for this
workflow. In the [single-worker benchmark](../../DETAILED_WALKTHROUGH.md#optimize),
storing and checking filtered reference channels across rounds cost more
time than the cache hits saved. One 3000 × 3000 crop with 11 reference
channels needs about 378 MiB in addition to normal processing memory.

Optimize uses synchronous reads by default. On slow local DAX storage,
try `"optimize_read_threads": 4` in the Optimize parameters. Each worker
can then load one upcoming plane while processing the current one.
Measure the effect on elapsed time and peak memory. TIFFs use the standard
reader. The number of read threads is independent of `num_workers`.

The [accelerated Decode defaults](../../DETAILED_WALKTHROUGH.md#decode)
select compatible strip processing and DAX read-ahead automatically.
The example keeps sampled diagnostic images for preprocessing, decoding
and filtering. It skips intermediate Optimize TIFFs and starts each
Decode fragment fresh.

### Experimental pixel scoring

For an untiled CPU Decode with four on-bits per codeword, set
`"dot_product_backend": "fused"` in **Decode** to rank each pixel's
calibrated channel sums before dividing the winner by the trace length.
The [fused scorer](../../DETAILED_WALKTHROUGH.md#experimental-pixel-scoring)
uses float32 calibration and can change which calls pass filtering.
Keep the default `sparse` for reproducibility with previous runs.

Rebuild the native extension to use this option on an AVX-512 CPU.
Unsupported configurations fall back to the existing decoding paths.
Use a new Decode output and rerun Threshold and Filter05. The option
leaves Optimize, spatial processing and the trace output setting unchanged.

### Optional single-pass warp

The Decode parameter `"single_pass_warp": false` keeps chromatic correction
and round translation as separate interpolations. Omitting it has the same
effect. Set it to `true` in **Decode** to sample the camera image once using
the composed transform. Optimize and readouts without chromatic correction
keep their existing behavior.

This option changes which barcodes pass filtering. Use a new Decode output
and rerun Threshold and Filter05 when switching modes. It requires native
CPU row-strip decoding, 2D uint16 camera images for corrected channels,
affine chromatic transforms and pure round translations. Rebuild the native
extension after updating MERlin. See the
[single-pass comparison](../../DETAILED_WALKTHROUGH.md#single-pass-warp).

### Choosing what to store per barcode

For calls, positions and adaptive filtering, set
`"extract_intensity_traces": false` in the **Decode** parameters before a
fresh run. Decode defaults to false when the key is absent. This example
explicitly enables traces so that individual readouts can be inspected
later. Use the same setting for all planes written to a given table.

| Saved on every call in this example | Columns |
| --- | --- |
| Identity and assignment | `unique_id`, `barcode_id`, `fov`, `cell_index` |
| Local and global coordinates | `x`, `y`, `z`, `global_x`, `global_y`, `global_z` |
| Spot size and signal | `area`, `mean_intensity`, `max_intensity` |
| Distance to the assigned codeword | `mean_distance`, `min_distance` |

With traces enabled, each readout adds one float32 column. For a 22-bit
codebook, `intensity_0` through `intensity_21` store the mean normalized
signal per bit across the pixels in that spot. Those columns add 88 bytes
to a 62-byte numeric table record including its row index, before
compression. The 15 common columns cannot reconstruct the per-bit signal.
Keep traces for readout-level quality checks or downstream models that
use them. Turning them off skips accumulating and averaging the per-bit
traces for output. It leaves the codebook and pixel matching unchanged.

Threshold uses `barcode_id`, `mean_intensity`, `min_distance` and `area`.
Filter05 can select calls with either output. Both settings preserve
`unique_id` for linking calls to the optional label images.

### Optional compact barcode files

For new compact and packed files, `"barcode_summary": "filter"` is
the default. These 13 columns cover positions, assignments, spot size
and the measurements used by the standard adaptive filter. Threshold
reads four columns directly from the primary file.

```json
{
  "barcode_write_backend": "compact",
  "barcode_summary": "filter",
  "extract_intensity_traces": false,
  "write_threshold_cache": false
}
```

**Omitted measurements.** The filter uses `mean_intensity`, `min_distance`
and `area`. It does not need `max_intensity` or `mean_distance`, so the
filter summary omits both. They cannot be recovered from this file.
Use `"barcode_summary": "full"` for those two measurements, for the
`get_barcode_distances()` mean-distance API or for later reanalysis
that requires them. The default batched output stays unchanged.
Per-bit traces are a separate choice.

The MERlin reader still returns all six coordinates. With the standard
alignment, a fresh compact or packed Decode saves pixel size and stage
offsets directly. It computes global x and y only when requested during
reading. For custom alignments the writer checks every coordinate before
using that formula and stores any nonmatching axis in full. The reader
needs no external position file to restore the coordinates.
When every row in a batch shares a field number, z value, global z value
or cell assignment, MERlin stores that value once. It keeps all individual
values for a column that varies, including different cells in one plane.

**Compatibility.** Compact files use a different HDF5 layout. Use MERlin's
`decode_task.get_barcode_database().get_barcodes(fov=5)` to read either
format. Keep the default `"batched"` writer if a script uses
`pandas.read_hdf(path, "barcodes")`, reads PyTables rows directly or runs
an older MERlin release. Existing FOV files retain their original format
on append. Use a fresh Decode task when changing formats.
For faster extraction, rebuild the optional `_spot_groups` extension.
Fresh filter-summary runs skip computing the two unused measurements.
Resumable runs keep the full calculation to support older files.

### Packing sparse intensity traces

If you need per-readout measurements, these **Decode** parameters
keep all of them and avoid a duplicate copy of the four threshold inputs.

```json
{
  "barcode_write_backend": "packed",
  "barcode_summary": "filter",
  "extract_intensity_traces": true,
  "write_threshold_cache": false
}
```

For a 22-bit codebook this stores 35 columns. To keep all 37 columns
of the standard example, change `barcode_summary` to `"full"`.
This uses the compact layout with a presence bitmap for sparse
`intensity_*` columns. Each missing word expands to an exact positive
zero. Every other value keeps its original float32 bits, including small
signals. Dense traces retain ordinary array compression. Packing can
save time and space when many readouts are zero. If traces are already
off, use `compact` instead. The threshold cache is independent of the
trace encoding and can still be enabled.

Start a fresh Decode task. All processes reading these files need a
MERlin version that supports the packed layout. Rebuild the optional
`_barcode_rows` extension for speed. A NumPy fallback can read and write
the same format without it. Direct pandas HDF5 access requires the
default `batched` writer.

### Threshold cache

The example enables `"write_threshold_cache": true` in Decode. Each
`barcode_data_<fov>.h5.threshold` file holds four compressed columns for
[Threshold](../../DETAILED_WALKTHROUGH.md#barcode-filtering). On the two
tested acquisitions with per-bit traces, this added about 8% to the
barcode storage. For less disk use, set the option to `false` or omit it.
Existing tables work without rerunning Decode. You can delete the
`.threshold` files after the tasks finish. Keep the original `.h5` tables.

For a single pooled threshold pass without readout-level analysis,
try turning off both `extract_intensity_traces` and `write_threshold_cache`.
On the [two dense fields tested](../../DETAILED_WALKTHROUGH.md#verification-on-complete-fields),
storage fell from 1,214 to 268 MiB per field. With traces off, skipping
the cache saved 0.34 seconds per field during Decode and added 0.37
seconds when projecting the threshold histogram. Keep the cache for
repeated threshold fits if the extra 90 MiB per field is worthwhile.

Separately, `threshold_cache_mb` in Threshold limits the sampled arrays
kept in memory to 1024 MiB by default. Lower it for smaller workers, or
use 0 to disable the in-memory cache. To reproduce the original DataFrame
implementation, set `"threshold_backend": "legacy"`. These settings leave
the 5% target unchanged.

`Filter05` applies the pooled cutoff to batches of decoded records and
keeps the full columns of surviving rows. The filtered table still has
its row index, and the sampled TIFFs use the same surviving labels.
For a comparison with the previous whole-field filter, set
`"filter_backend": "legacy"` in the Filter05 parameters. This setting is
independent of `threshold_backend` on Threshold.

### Save only the rows selected by Filter05

By default, Filter05 writes a standalone HDF5 table. If you keep the
original Decode files and want smaller filter outputs, add
`"barcode_write_backend": "reference"` to the **Filter05** parameters
in a new analysis or a new filter task.

Open the results through MERlin. The same calls work for copied tables.

```python
db = ds.load_analysis_task("Filter05").get_barcode_database()
calls = db.get_barcodes(fov=0, columnList=["barcode_id", "x", "y", "z"])
```

Each `barcode_data_<fov>.bits` file stores one bit per Decode row and
a small header. It depends on the original Decode table for every field.
Keep copied output for standalone exports, direct HDF5 access, repeated
full reads, or runs where empty fields have no Decode table. Reading all
columns reconstructs each selection from Decode and can cost most of the
time saved during filtering.

This option requires the standard pooled threshold on the same Decode
task, `filter_backend` set to `auto` and z duplicate removal disabled.
Keep `write_threshold_cache` enabled for fast selection on standard
Decode tables with traces. Packed and compact tables can read the
decision columns directly. After replacing Decode files, refit Threshold
as needed and rerun the filter. See the
[storage and timing details](../../DETAILED_WALKTHROUGH.md#reference-filter-output).
