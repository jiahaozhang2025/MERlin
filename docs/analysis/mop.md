# MOp MERFISH example

[mop.json](mop.json) takes a primary motor cortex (MOp) acquisition from
fiducial registration to a table of filtered barcodes for each field of
view (FOV). It ends at `Filter05`. Segmentation and cell assignment are
separate analyses.

The reference acquisition has 12 fields, seven z planes, 3,200 × 3,200
pixels and 22 readouts. Its codebook has 242 coding and 10 blank words.
It uses per-round 2D translations and chromatic correction. Use the
[confocal example](confocal.md) for a workflow with depth-dependent
registration and cell assignment.

## Generate the workflow

Copy `mop.json` into the `analysis` subdirectory of your MERlin
`PARAMETERS_HOME`. Supply the dataset's own data organization, microscope
parameters, codebook and stage positions in the corresponding
`dataorganization`, `microscope`, `codebooks` and `positions` directories.
Use a fresh analysis directory. Replace the file names and dataset name
in the command below.

```bash
merlin mop_sample --generate-only \
  -a mop.json -o data_organization.csv -m microscope.json \
  -c codebook.csv -p positions.csv
```

Workflow generation was checked with two acquisition-specific data
organizations from the same sample. Each produced seven top-level tasks
and ten saved Optimize iterations. Check the readout names, frame indexes,
fiducial frames, z order, camera orientation, pixel size and stage positions
before running. To execute the
generated workflow with Snakemake, run the same command without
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
in Decode. The reference run used 12 Optimize workers and four simultaneous
Decode planes. Increase `num_workers` on the `Optimize` task after measuring the
memory needed by one worker. Iterations depend on one another, so the
workers parallelize fragments within an iteration. A full-resolution
Optimize fragment can exceed 4 GiB even with one worker.

The [accelerated Decode defaults](../../DETAILED_WALKTHROUGH.md#decode)
select compatible strip processing and DAX read-ahead automatically.
The example keeps sampled diagnostic images for preprocessing, decoding
and filtering. It skips intermediate Optimize TIFFs and starts each
Decode fragment fresh. The original acquisition saved those intermediate
TIFFs and enabled resumable decoding.
