# MERlin 

This repository is a research fork of **MERlin**, an extensible pipeline for
decoding and analyzing MERFISH data. 

<p align="center">
  <img src="docs/merlin-illustration.png" width="63%" alt="A star-tipped wand sprays colored dots toward an outlined cell.">
</p>

## Provenance

The project lineage is:

1. [emanuega/MERlin](https://github.com/emanuega/MERlin) — the original MERlin
   repository developed in the Xiaowei Zhuang laboratory.
2. [aaronhalpern/MERlin](https://github.com/aaronhalpern/MERlin) — Aaron
   Halpern's fork.
3. Aaron Halpern's `gpu_decoding` branch at commit
   [`15ce55f`](https://github.com/aaronhalpern/MERlin/commit/15ce55f919eed7e986c7a9c79eb59ef41f39e1c8)
   — the baseline for this fork.
4. [jiahaozhang2025/MERlin](https://github.com/jiahaozhang2025/MERlin) — this
   repository, containing the subsequent adaptations.

## What MERlin does

MERlin organizes a MERFISH workflow as a collection of analysis tasks. Tasks
can run locally or be split into fragments for parallel execution through
Snakemake and a cluster scheduler. The pipeline covers image registration,
preprocessing, barcode decoding and filtering, cell segmentation, and export
of spatial features and barcode data.

## What this fork adds

- **Registration for thick tissue.** `FiducialPolynomialWarp3D` measures each
  round's z and xy drift plane by plane on the fiducial bead stack and fits
  them as curves in depth (polynomials, or penalised splines with `depth_fit`
  `pspline`). Optional on top: one in-plane angle per round
  (`FiducialRoundRotation`), and per FOV either a linear part
  (`affine_correction`) or a smooth field across the frame
  (`bspline_correction`) that changes with depth. `CrossFOVCompositeWarp`
  (from Lida Cheng) fills the margins that stage drift moved out of a FOV from
  its neighbours.
- **Preprocess.** Camera hot pixels replaced in camera space before the warp
  (`HotPixelMap`); FFT high-pass filtering.
- **Decode.** Chunked dot-product decoding; each FOV cut to its crop region
  before decoding, with x, y kept in the full frame.
- **Optimize.** Scale factors, backgrounds and chromatic corrections computed
  once per iteration, from the pixels Decode decodes.
- **Filtering.** A molecule's detections on neighbouring z planes merged into
  one (`DeduplicateBarcodes`), so the misidentification target holds per
  molecule; cumulative-bin adaptive thresholds, optionally one per tissue
  location.
- **Per-bit alignment** (opt-in): each bit's residual offset measured from the
  decoded molecules, then removed in a second decode.
- **Segmentation and output.** Cellpose-SAM (cellpose 4) 3D segmentation,
  including from the bit images for runs without a cell stain; mosaics; task
  folders grouped by stage; stitched decoding of a whole sample (from Lida
  Cheng).

New options are off by default unless CHANGES.md says otherwise.

See [CHANGES.md](CHANGES.md) for a concise list of major and minor changes from
the `gpu_decoding` baseline, and [DETAILED_WALKTHROUGH.md](DETAILED_WALKTHROUGH.md)
for why each major change was made. Example analysis files are in
[docs/analysis](docs/analysis):

- [thick_tissue_confocal](docs/analysis/thick_tissue_confocal.md): a complete
  analysis for a thick-tissue confocal acquisition, with notes on when to turn
  on each registration option.
- [stitched_decoding](docs/analysis/stitched_decoding.md): the whole sample
  registered and decoded as one stitched volume (from Lida Cheng).
- [bit_alignment](docs/analysis/bit_alignment.md): optional tasks that measure
  each bit's residual offset from the decoded molecules and decode again
  without it. Off unless an analysis lists them.
- [location_filter](docs/analysis/location_filter.md): optional tasks that fit
  one adaptive-filter threshold per location (for example nucleus, cytoplasm
  and outside cells) instead of one over every barcode.

## Installation

MERlin supports Python 3.9 through 3.12. Create an isolated environment,
install system-level dependencies such as `rtree` and PyTables as appropriate
for the platform, then install the core package:

```bash
git clone https://github.com/jiahaozhang2025/MERlin.git
cd MERlin
python -m pip install -e .
```

Optional components can be installed as needed:

```bash
python -m pip install -e ".[snakemake]"     # run a whole analysis (no -t)
python -m pip install -e ".[segmentation]"  # Cellpose-SAM (cellpose >= 4)
python -m pip install -e ".[plots]"         # QC figures (PlotPerformance)
python -m pip install -e ".[stitched]"      # stitched decoding
python -m pip install -e ".[care]"          # CARE restoration
python -m pip install -e ".[model]"         # PyTorch decoding/restoration
python -m pip install -e ".[gui]"           # MERlin viewer
```

`python -m pip install -r requirements.txt` installs all optional components.
`bash setup_merlin_env.sh <env path>` builds the `merlin` conda env (Python 3.12,
cellpose 4) with the package versions MERlin was checked against.

## Configuration and use

MERlin reads its main paths from `~/.merlinenv`:

```dotenv
DATA_HOME=/path/to/raw-data
ANALYSIS_HOME=/path/to/analysis-output
PARAMETERS_HOME=/path/to/merfish-parameters
```

`PARAMETERS_HOME` contains analysis JSON files, codebooks, data-organization
tables, microscope parameters, positions, and Snakemake settings. MERlin can
create the environment file interactively:

```bash
merlin --configure .
```

A typical local run is:

```bash
merlin \
  -a analysis_parameters.json \
  -m microscope.json \
  -o data_organization.csv \
  -c codebook.csv \
  -n 5 \
  dataset_name
```

Without `-t`, MERlin runs every task of the analysis through Snakemake. With
`-t <task>` it runs one task, and `-i` picks its fragment: one index, a range
(`0-25`) or a list (`3,8,11`), run in one process. `-t <task> --check-done`
checks that all of the task's fragments have finished, then marks it done and
runs its `finalize()`.

## Original authors and citation

The original MERlin repository identifies:

- George Emanuel — initial work
- Stephen Eichhorn
- Leonardo Sepulveda

If MERlin is useful for your research, cite:

> Emanuel, G., Eichhorn, S. W., and Zhuang, X. (2020). *MERlin — scalable and
> extensible MERFISH analysis software*, v0.1.6.
> [doi:10.5281/zenodo.3758540](https://doi.org/10.5281/zenodo.3758540)

This fork also acknowledges Aaron Halpern's additional work, from which the
current branch descends.

## License

MERlin is distributed under the [MIT License](LICENSE).
