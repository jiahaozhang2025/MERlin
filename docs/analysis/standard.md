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

To keep every column from the standard example, add only
`"barcode_write_backend": "compact"` to the **Decode** parameters.
The example will still write the per-bit traces and threshold cache.

If you need just the 15 common columns, use the settings below.
Threshold can read its four inputs directly from the compact file.

```json
{
  "barcode_write_backend": "compact",
  "extract_intensity_traces": false,
  "write_threshold_cache": false
}
```

Compact storage is lossless for the columns you request. Set
`extract_intensity_traces` to true to preserve all per-bit values as well.
When every row in a batch shares a field number, z value, global z value
or cell assignment, MERlin stores that value once. It keeps all individual
values for a column that varies, including different cells in one plane.

**Compatibility.** Compact files use a different HDF5 layout. Use MERlin's
`decode_task.get_barcode_database().get_barcodes(fov=5)` to read either
format. Keep the default `"batched"` writer if a script uses
`pandas.read_hdf(path, "barcodes")`, reads PyTables rows directly or runs
an older MERlin release. Existing FOV files retain their original format
on append. Use a fresh Decode task when changing formats.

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
