<img src="https://raw.githubusercontent.com/ylaboratory/ARUNA/master/assets/aruna_logo.png" alt="ARUNA icon" width="150" height="150"/>


**ARUNA**: Slice-based self-supervised imputation enables upscaling of sequencing-based DNA methylation assays


## Overview

Whole-genome bisulfite sequencing (WGBS) provides near-comprehensive, base-resolution maps of DNA methylation, but its cost limits large-scale studies. Reduced representation bisulfite sequencing (RRBS) and related protocols offer cost-effective alternatives, but measure only a sparse subset of CpGs, creating substantial coverage mismatches across assays.

**ARUNA** is a self-supervised denoising convolutional autoencoder designed to *upscale sparse, sequencing-based methylomes to whole-genome resolution*. ARUNA operates on **methylation slices**: spatially stacked genomic windows that preserve local CpG correlation and cross-sample structure, allowing it to generalize across assays, donors, tissues, and datasets.

This repository provides:
1. The `aruna` command-line tool, which imputes genome-wide methylation from Bismark CpG coverage files.
2. Pretrained ARUNA models for every autosome (chr1–chr22, hg38), trained on GTEx WGBS.
3. Core ARUNA model and data-processing code, with example notebooks for data preparation, inference, and training.
4. Precomputed example datasets (GTEx chr21 subset).



## Quick Navigation

- [Installation](#installation)
- [Quick Start: Imputing Your Own Samples](#quick-start-imputing-your-own-samples)
- [Pretrained models and data](#pretrained-models-and-data)
- [Repository Structure](#repository-structure)
- [Data and Preprocessing](#data-and-preprocessing)
  - [Preprocessing FASTQ files](#preprocessing-fastq-files)
- [Running the Examples](#running-the-examples)
  - [Data creation](#data-creation)
  - [Inference with a Pretrained Model](#inference-with-a-pretrained-model)
  - [Training a Model](#training-a-model)
- [Reproducibility Notes](#reproducibility-notes)
- [Citation](#citation)

---

## Installation

ARUNA needs Python 3.9 or newer. We recommend a fresh environment:

```bash
conda create -n aruna python=3.11
conda activate aruna

pip install aruna
```

This installs the `aruna` command, which is all you need to impute your own samples.

### Running the paper notebooks

The notebooks, example data, training code and FASTQ preprocessing scripts are only in the [GitHub repository](https://github.com/ylaboratory/ARUNA), not in the pip package. To use them, install from a clone:

```bash
git clone https://github.com/ylaboratory/ARUNA.git
cd ARUNA
pip install -e .
pip install -r requirements.txt   # exact dependency versions used in the paper
pip install notebook              # Jupyter
```

The notebooks assume they are run from the repository root. Run `notebooks/data_prep.ipynb` first; the other two use its output.

## Quick Start: Imputing Your Own Samples

```bash
aruna impute -i data/my_cohort/*.cov -o results/imputed/
```

**Input.** One Bismark merged-CpG coverage file per sample, aligned to hg38. These are produced by `coverage2cytosine --merge_CpG --zero_based`; see [Preprocessing FASTQ files](#preprocessing-fastq-files) for the exact pipelines used in the paper. The six tab-separated columns are `chrom, start (0-based), end, methylation %, count methylated, count unmethylated`. Only chr1–chr22 are used; chrX/Y/M and unplaced scaffolds are ignored. Each sample is named after its file name up to the first `_`. To set names explicitly, pass `--input-list samples.tsv` with one `name<TAB>path` per line.

**Cohorts.** ARUNA imputes each sample in the context of other samples. Every 128-CpG patch of a target sample is stacked with patches from 7 other samples of the same cohort into a *slice*. This is repeated 5 times, and the predictions are averaged. As a result, imputations depend somewhat on which samples are in the cohort, so impute samples you want to compare in the same run.

**Fewer than 8 samples.** Slices are then completed with a reference panel shipped with the models: the 23 ENCODE RRBS primary-tissue samples from the paper. Every slice uses all of your other samples plus randomly chosen panel samples. Panel samples only provide context; no output is written for them. The panel is downloaded the first time a run needs it. To use your own panel instead, pass `--reference-panel` with their coverage files. With 8 or more samples, the panel is not used.

**Output.** One `<sample>.aruna.bedGraph.gz` per sample covering every hg38 CpG on chr1–chr22, with columns `chrom, start (0-based), end, beta (0–1)`. Measured CpGs keep their measured value; all other CpGs get the ARUNA imputation.

**Models.** Downloaded automatically on first use; see [Pretrained models and data](#pretrained-models-and-data).

Run `aruna impute --help` for all options, including `--chromosomes` to restrict the run, and `--seed` for reproducible slice sampling.

### Pretrained models and data

The pretrained files are hosted on HuggingFace. `aruna impute` downloads them on first use into `~/.cache/aruna/aruna-hg38-gtex-v1/` (set `ARUNA_HOME` to change the location), checks their sha256 checksums, and reuses them afterwards.

| File | HuggingFace repository | Size | Downloaded |
|---|---|---|---|
| `chr1.pth` … `chr22.pth`: one pretrained model per autosome | [ylab/ARUNA](https://huggingface.co/ylab/ARUNA) | 262 MB in total | on first use |
| `hg38_cpg.npz`: 0-based start of every hg38 CpG on chr1–chr22 (27.9 M) | [ylab/ARUNA](https://huggingface.co/ylab/ARUNA) | 54 MB | on first use |
| `panel.npz`: reference panel of 23 ENCODE RRBS primary-tissue samples | [ylab/encode_preprocessed](https://huggingface.co/datasets/ylab/encode_preprocessed) | 121 MB | only when a cohort has fewer than 8 samples |

In total, 316 MB, or 437 MB with the panel. The model configuration and checksums ship with the package (`aruna/resources/`).

On machines without internet access, run `aruna download` (add `--panel` for the reference panel) on a connected machine and copy the folder over, then pass it with `--model-dir`, or place it in `$ARUNA_HOME`.

### Hardware and resource guidelines

- **RAM:** 8 GB is enough for most cohorts (about 5.5 GB plus 0.03 GB per sample).
- **GPU:** optional; any CUDA GPU with at least 4 GB of memory. CPU-only runs work but are about 13 times slower.
- **CPU threads:** set with `--threads` (default: up to 8).
- **Disk:** 316 MB for the models (437 MB with the panel), plus about 0.4 GB per sample for outputs and temporary files. Temporary files go in the output directory unless you pass `--tmp-dir`, and are deleted when the run ends.

**Choosing devices.** By default ARUNA uses the first GPU, or the CPU if none is visible. Pass `--device cuda:1` to use another GPU, `--device cuda:0,cuda:1` or `--device all` to split chromosomes across several GPUs, or `--device cpu`. The number of GPUs does not change the results. If GPU memory is tight, lower `--batch-size` (default 1024).

**Runtime.** On one NVIDIA A100 GPU, a genome-wide run takes about 20 seconds per sample: 3 minutes for 8 samples, 8 minutes for 23 and 15 minutes for 46.

## Repository Structure
```text
ARUNA/
├── aruna/                  # The pip package: model and the `aruna` CLI
├── aruna_paper/            # Data preparation, training and evaluation code used by the notebooks
├── assets/preprocessing/   # FASTQ -> coverage pipelines (WGBS PE/SE, RRBS)
├── checkpoints/            # Demonstration checkpoint used by the notebooks (chr21)
├── configs/                # Example configuration YAML files
├── data/
│   ├── gtex_subset/        # Example GTEx WGBS input data (chr21 only)
│   ├── metadata/           # Reference genome and RRBS metadata    
├── notebooks/              # Example notebooks 
├── scripts/                # Notebook inference helpers; bundle builder (models + reference panel)
├── tests/                  # Tests for the `aruna` CLI (pytest)
├── results/                # Output storage
├── pyproject.toml
└── requirements.txt        # Exact versions used for the paper
```
Large intermediate files and derived datasets are intentionally excluded from version control.

## Data and Preprocessing

### Preprocessing FASTQ files

[`assets/preprocessing/`](https://github.com/ylaboratory/ARUNA/tree/master/assets/preprocessing) in the GitHub repository holds the pipelines used in the paper (Trim Galore, Bismark, `coverage2cytosine --merge_CpG --zero_based`). Each one takes one sample's FASTQ files and writes the coverage file that `aruna impute` reads:

```bash
assets/preprocessing/wgbs_pe.sh -1 R1.fastq.gz -2 R2.fastq.gz -g GENOME -o OUT   # paired-end WGBS
assets/preprocessing/wgbs_se.sh -i reads.fastq.gz -g GENOME -o OUT               # single-end WGBS
assets/preprocessing/rrbs.sh    -i reads.fastq.gz -g GENOME -o OUT               # single-end RRBS (not deduplicated)
```

`GENOME` is an hg38 folder prepared with `bismark_genome_preparation`. Run `-h` on a script for its options. Tool versions used in the paper: Trim Galore 0.6.10, Cutadapt 4.6, Bismark 0.24.2, Bowtie 2 2.5.3, Samtools 1.19.2.


### Patch Creation
ARUNA operates on a patch-centric representation of the methylome and also creates chrom-centric data in the preprocessing pipeline.

#### Input data
Input data are BED-like CpG-level methylation files (e.g. Bismark *.cov) produced from the initial bioinformatics pipeline, organized as:

```text
data/gtex_subset/
└── <sample_id>/
    └── *.cpgMerged.CpG_report.merged_CpG_evidence.cov
```
An example GTEx subset (16 samples and chromosome 21 only) is included for demonstration.

#### Chrom-centric
- Shape: (num_cpgs, num_samples)
- Canonical CpG set derived from the reference genome (hg38)
- Stores fractional methylation and read depth

#### Patch-centric
- Fixed-size windows defined by number of CpGs per patch
- Enables convolutional modeling of local methylation structure


### Reference metadata
Located under: `data/metadata/`

Includes:
- Canonical CpG coordinates (hg38, 0-indexed)
- Chromosome lengths (hg38)
- Optional RRBS CpG observation probabilities for realistic rrbs-like missingness simulation


## Running the Examples

### Data creation
The subsequent step converts sample-wise methylation files into chrom-centric and patch-centric formats.

Relevant code:

- ```aruna_paper/process_dataset.py```
- ```aruna_paper/patch_metadata.py```

Example notebook: `notebooks/data_prep.ipynb`

Running this notebook produces:

```text
data/gtex/
├── chrom_centric/
│   ├── true/
│   ├── mcar_90/
│   └── rrbs_sim/
└── patch_centric/
    └── numCpg128/
        ├── true/
        ├── mcar_90/
        └── rrbs_sim/
```

### Inference with a Pretrained Model
- A pretrained ARUNA model is provided in: ```checkpoints/trained_model.pth```.
- You can run inference using: ```notebooks/example_infer.ipynb```.
- Predicted methylation values and evaluation artifacts will be written to: ```results/```.

### Training a Model

An example training workflow is provided in: `notebooks/example_train.ipynb`.

This notebook demonstrates:
- Loading and batching training data.
- Initializing and training ARUNA from scratch on simulated sparse methylomes.
- Saving model checkpoints for downstream inference to: ```checkpoints/```.

Note: Training is computationally intensive and was performed on GPU hardware for the experiments reported in the paper.

## Reproducibility Notes
- Example data are restricted to chromosome 21 for tractability.
- Noise simulation for inference is performed once and saved to disk.
- Exact Python dependencies are specified in requirements.txt.

## Citation

If you use ARUNA, please cite:

Singh, J., Lee, W. H., Yu, G., & Yao, V. (2026). ARUNA: Slice-based self-supervised imputation for upscaling DNA methylation sequencing assays. *bioRxiv*, 2026-01.