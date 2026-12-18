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
4. [jiahaozhang2025/MERlin](https://github.com/jiahaozhang2025/MERlin) — Jiahao
   Zhang's fork, containing the subsequent adaptations described in
   [CHANGES.md](CHANGES.md) and [DETAILED_WALKTHROUGH.md](DETAILED_WALKTHROUGH.md).
5. [KANG-BIOINFO/MERlin](https://github.com/KANG-BIOINFO/MERlin) — this
   repository, Kang Jin's fork of Jiahao Zhang's `main` at commit
   [`1fa3b69`](https://github.com/jiahaozhang2025/MERlin/commit/1fa3b69)
   (2026-11-18), for liver perturbation MERFISH and multiplexed protein imaging.

Branches in this repository:

- `main` — kept identical to Jiahao Zhang's `main`; updated by syncing with
  that repository, not by direct commits.
- `kang-fixes` — small general bug fixes intended to be offered back to
  Jiahao Zhang's repository as pull requests.
- `kang-protein-features` — development branch for new functions; includes
  `kang-fixes`.

## What MERlin does

MERlin organizes a MERFISH workflow as a collection of analysis tasks. Tasks
can run locally or be split into fragments for parallel execution through
Snakemake and a cluster scheduler. The pipeline covers image registration,
preprocessing, barcode decoding and filtering, cell segmentation, and export
of spatial features and barcode data.

See [CHANGES.md](CHANGES.md) for a concise list of major and minor changes from
the `gpu_decoding` baseline, and [DETAILED_WALKTHROUGH.md](DETAILED_WALKTHROUGH.md)
for why each major change was made. The 3D registration of thick samples
(`FiducialDepthWarp3D`) is built from the
[depth-warp](https://github.com/jiahaozhang2025/depth-warp) package, which is installed
with MERlin. Example analysis files are in
[docs/analysis](docs/analysis):

- [Standard MERFISH](docs/analysis/standard.md) uses 2D fiducial registration,
  iterative calibration and adaptive barcode filtering. The
  [analysis JSON](docs/analysis/standard.json) uses the accelerated
  [Optimize](DETAILED_WALKTHROUGH.md#optimize) and Decode defaults.
- [confocal](docs/analysis/confocal.md): a complete analysis for a confocal
  acquisition.
- [stitched_decoding](docs/analysis/stitched_decoding.md): the whole sample
  registered and decoded as one stitched volume (from Lida Cheng).
- [bit_alignment](docs/analysis/bit_alignment.md): optional tasks that measure
  each bit's residual offset from the decoded molecules and decode again
  without it. Off unless an analysis lists them.

## Installation

MERlin supports Python 3.9 through 3.12. Create an isolated environment,
install system-level dependencies such as `rtree` and PyTables as appropriate
for the platform, then install the core package:

```bash
git clone https://github.com/KANG-BIOINFO/MERlin.git
cd MERlin
git checkout kang-protein-features
python -m pip install -e .
```

Optional components can be installed as needed:

```bash
python -m pip install -e ".[segmentation]"  # Cellpose
python -m pip install -e ".[care]"          # CARE restoration
python -m pip install -e ".[model]"         # PyTorch decoding/restoration
python -m pip install -e ".[gui]"           # MERlin viewer
```

`python -m pip install -r requirements.txt` installs all optional components.
`bash setup_merlin_env.sh <env path>` builds the `merlin` conda env (Python 3.12,
cellpose 4) with the package versions MERlin was checked against.

For the accelerated CPU decoder, install with a C compiler available and
run `python -m pip install -e ".[model]"`. After updating an existing source
checkout, rebuild the extensions with `python setup.py build_ext --inplace --force`.
`Decode` selects compatible optimizations automatically. See the
[decoder defaults and fallbacks](DETAILED_WALKTHROUGH.md#decode).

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
