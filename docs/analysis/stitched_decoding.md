# stitched_decoding.json

The stitched decoding pipeline (from Lida Cheng): the whole sample is registered
and decoded as one stitched volume instead of FOV by FOV, so a molecule at a FOV
boundary is decoded once, with the surrounding image from the neighbouring FOVs.
This file is what the configure command below writes, with placeholder paths.

The acquisition geometry is measured, not assumed: `StitchedInitialize` reads
the pixel size and frame size from `microscope_parameters.json`, the FOVs from
`filemap.csv` and the depth range from the fiducial schedule, and writes them
to `inventory.json`. Frames must be square, FOVs numbered 0..n-1, and every
FOV and round must share one fiducial depth schedule; anything else is
rejected.

## Create the json

    python -m pip install -e '.[stitched]'            # through partition
    python -m pip install -e '.[stitched-analysis]'   # also the report

    python -m merlin.util.stitched.configure \
      --output stitched_decoding.json \
      --cluster-output stitched_cluster.json \
      --metadata-dir /path/to/metadata \
      --raw-root /path/to/raw \
      --codebook-index 0 \
      --anchor-fov 20 \
      --review-decision /path/to/alignment_decision.json \
      --mask-archive /path/to/mask_archive \
      --mask-first-plane-um 1 --mask-plane-step-um 1 \
      --analysis-report

- `--metadata-dir`: `positions.csv`, `dataorganization.csv`, `filemap.csv`,
  `microscope_parameters.json` and `codebook_<index>_<name>.csv`.
- `--anchor-fov`: the FOV whose round-0 camera frame defines the global
  frame. Pick one near the middle of the tissue with neighbours on all sides.
- One codebook per run; give each codebook its own `--prefix` or analysis
  directory.
- `--search-offsets offsets.json`: only for FOVs whose recorded stage position
  is off by more than the within-round search window (8 um in x and y). The file
  maps round -> FOV -> `[x, y, z]` um added to the stage position before the
  search, e.g. `{"0": {"0": [-40, -80, 0]}}`. It only moves where the search starts.
- `--decode-workers` (default 32): parallel fragments of `StitchedDecode`.
- `--partition-seed`, `--analysis-seed` (default 0): random seeds for
  assigning barcodes shared by several cells and for the report's clustering.
- Omit `--mask-archive` and `--analysis-report` for barcodes only.
- `--reuse-registration <accepted manifest>` replaces `--review-decision` to
  reuse an already reviewed registration of the same sample.
- `--cluster-output` writes per-task CPU, memory and time requests for a
  Snakemake cluster run.

Use the json like any analysis json (`merlin -a ... --generate-only`, then run
the tasks).

## Mask archive

`--mask-archive` points to an existing 3-D segmentation, one label volume per
FOV in that FOV's native camera frame:

| Path | Content |
| --- | --- |
| `segmentation/masks/masks_NN.npz` | label stack `masks` (planes, rows, columns) of FOV `NN`; rows and columns may be downsampled by an integer factor |
| `segmentation/cells/cells_NN.csv` | fragment centres of FOV `NN` |
| `segmentation/fragments.csv` | stack, label -> `cell_uid` |
| `segmentation/cells.csv` | one row per `cell_uid` |
| `segmentation/offsets.json` | per-FOV and pairwise mask offsets |
| `segmentation/aff_constants.json` | per-FOV crop origins (stage um) |
| `data/positions.csv` | stage positions of the segmented FOVs |

The plane count, the frame size and the downsampling are read from the npz
headers. `--mask-first-plane-um` and `--mask-plane-step-um` give the native
fiducial depth of mask plane 0 and the depth between planes.

## Tasks

| Stage | Tasks |
| --- | --- |
| Inputs | `StitchedInitialize` freezes metadata, stage scripts and MERlin code, and checks every raw file |
| Registration | `StitchedExtract`, `StitchedWithin`, `StitchedPool`, `StitchedCross` (bead-based, within and across rounds) |
| Review | `StitchedQAWindows`, `StitchedQA`, `StitchedReview` |
| Optimize | `StitchedCalibrationPlan`, `StitchedCalibrationImages`, `StitchedCalibrationFinalize`, `StitchedOptimize` |
| Decode | `StitchedDecodePlan`, `StitchedDecode`, `StitchedRawFinalize` |
| Filter | `StitchedAdaptiveFilter`, `StitchedDeduplicate`, `StitchedExport`, `StitchedQuality` |
| Partition | `StitchedPartitionSetup`, `StitchedPartitionGeometry`, `StitchedPartitionCoordinates`, `StitchedPartitionJoin`, `StitchedPartitionExport`, `StitchedPartitionVerify`, `StitchedCellCenters` |
| Report | `StitchedAnalysis` (H5AD, clusters, notebook, HTML) |

## Registration review

`StitchedReview` stops until a reviewer accepts the registration. It writes
`summary.json`, `evidence.json`, `all_windows.json` and
`raw_image_overlays.png` under
`StitchedInitialize/stitched_run/registration_review/`. Accept by writing the
decision file named in the json:

    {
      "decision": "accept_common_support",
      "evidence_sha256": "<hash from the current evidence>",
      "reviewed_by": "<name>",
      "acknowledged_pointwise_exceptions": [],
      "acknowledged_unsupported_sources": {},
      "limitations": ["<reviewed limitations>"]
    }

Copy the exception list and the unsupported-source map from `summary.json`,
then rerun `StitchedReview`.

## Outputs

Under `StitchedInitialize/stitched_run/`:

| Output | Path |
| --- | --- |
| Accepted registration | `registration_accepted_radial_v1.json` |
| Scale factors and convergence | `full_optimization_v1/optimization.json` |
| Filtered, deduplicated barcodes | `full_filter_v1/exports/adaptive_filtered_z_deduplicated.csv.gz` |
| Counts and blank estimate | `full_filter_v1/exports/complete.json` |
| Cell x gene matrix and metadata | `partition_sjoin_v2/exports/` |
| Report | `basic_analysis/` |

Each stage writes a receipt with file hashes; a stage whose receipt verifies is
not rerun, and a failed partial stage is not overwritten.
