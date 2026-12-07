<img src="assets/aruna_logo.png" alt="ARUNA icon" width="150" height="150"/>


**ARUNA**: Slice-based self-supervised imputation enables upscaling of sequencing-based DNA methylation assays


## Overview

Whole-genome bisulfite sequencing (WGBS) provides near-comprehensive, base-resolution maps of DNA methylation, but its cost limits large-scale studies. Reduced representation bisulfite sequencing (RRBS) and related protocols offer cost-effective alternatives, but measure only a sparse subset of CpGs, creating substantial coverage mismatches across assays.

**ARUNA** is a self-supervised denoising convolutional autoencoder designed to *upscale sparse, sequencing-based methylomes to whole-genome resolution*. ARUNA operates on **methylation slices**: spatially stacked genomic windows that preserve local CpG correlation and cross-sample structure, allowing it to generalize across assays, donors, tissues, and datasets.

This repository provides:
1. The `aruna` command-line tool: Bismark CpG coverage files in, genome-wide imputed bedGraphs out.
2. Pretrained ARUNA models for every autosome (chr1–chr22, hg38), trained on GTEx WGBS.
3. Core ARUNA model and data-processing code, with example notebooks for data preparation, inference, and training.
4. Precomputed example datasets (GTEx chr21 subset).



## Quick Navigation

- [Installation](#installation)
- [Quick Start: Imputing Your Own Samples](#quick-start-imputing-your-own-samples)
- [Pretrained models and data](#pretrained-models-and-data)
- [Repository Structure](#repository-structure)
- [Data and Preprocessing](#data-and-preprocessing)
- [Running the Examples](#running-the-examples)
  - [Data creation](#data-creation)
  - [Inference with a Pretrained Model](#inference-with-a-pretrained-model)
  - [Training a Model](#training-a-model)
- [Notes on Reproducibility](#notes-on-reproducibility)
- [Citation](#citation)

---

## Installation


```bash
# Clone the repository:
git clone https://github.com/ylaboratory/ARUNA.git
cd ARUNA

# Create and activate a Python environment (Python ≥ 3.9 recommended):
conda create -n aruna python=3.11
conda activate aruna

# Install ARUNA and the `aruna` command:
pip install -e .
```

To rerun the paper notebooks, install the exact dependency versions used in the paper with `pip install -r requirements.txt`. The notebooks assume they are run from the repository root.

## Quick Start: Imputing Your Own Samples

```bash
aruna impute -i data/my_cohort/*.cov -o results/imputed/
```

**Input.** One Bismark merged-CpG coverage file per sample, aligned to hg38. These are produced by `coverage2cytosine --merge_CpG --zero_based`; see [Preprocessing FASTQ files](#preprocessing-fastq-files) for the exact pipelines used in the paper. The six tab-separated columns are `chrom, start (0-based), end, methylation %, count methylated, count unmethylated`. Only chr1–chr22 are used; chrX/Y/M and unplaced scaffolds are ignored. Each sample is named after its file name up to the first `_`. To set names explicitly, pass `--input-list samples.tsv` with one `name<TAB>path` per line.

**Cohorts.** ARUNA imputes each sample in the context of other samples. Every 128-CpG patch of a target sample is stacked with patches from 7 other samples of the same cohort into a *slice*. This is repeated 5 times, and the predictions are averaged. This is exactly how the ENCODE RRBS samples in the paper were upscaled. A consequence is that imputations depend somewhat on which samples are in the cohort, so impute samples you want to compare in the same run.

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

| Resource | Minimum | Scales with | Notes |
|---|---|---|---|
| RAM | 8 GB | ~5.5 GB + 0.03 GB per sample | 16 GB is enough for a few hundred samples. |
| GPU | any CUDA GPU with 4 GB | ~3 GB per GPU, almost independent of cohort size | Optional, but CPU-only runs are ~13x slower. |
| CPU threads | 4 | `--threads` (default: min(8, #cores)) | Used to read inputs, write outputs, and for inference on CPU. |
| Disk | 316 MB for the models (437 MB with the panel), plus ~0.4 GB per sample | ~0.27 GB of output + ~0.11 GB of scratch per sample | Scratch goes to the output directory unless you pass `--tmp-dir`; it is deleted at the end of the run. |

**Choosing devices.** By default ARUNA uses the first GPU, or the CPU if none is visible. Pass `--device cuda:1` to use another GPU, `--device cuda:0,cuda:1` or `--device all` to split chromosomes across several GPUs, or `--device cpu`. Results are identical whatever devices you use. If GPU memory is tight, lower `--batch-size` (default 1024).

**Measured runtimes** (ENCODE RRBS samples, genome-wide, NVIDIA A100 40 GB, `--threads 8`):

| Setup | 8 samples | 23 samples | 46 samples | Peak RAM |
|---|---|---|---|---|
| 1 GPU | 3 min | 8 min | 15 min | 5.6 / 6.0 / 6.7 GB |
| 2 GPUs | – | 4.5 min | – | 5.9 GB |
| CPU only, 16 threads (extrapolated from chr21) | – | ~3 h | – | – |

Runtime grows linearly with the number of samples: about 20 seconds per sample per GPU.

## Repository Structure
```text
ARUNA/
├── aruna/                  # Core model, data-processing code, and the `aruna` CLI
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

`assets/preprocessing/` holds the pipelines used in the paper. Each one processes one sample from FASTQ to the strand-merged, 0-based coverage file that `aruna impute` reads:

| Assay | Script | Steps |
|---|---|---|
| WGBS, paired-end | `wgbs_pe.sh -1 R1.fastq.gz -2 R2.fastq.gz -g GENOME -o OUT` | Trim Galore → Bismark → deduplicate → extractor (`--no_overlap --ignore_r2 2`) → `coverage2cytosine --merge_CpG --zero_based` |
| WGBS, single-end | `wgbs_se.sh -i reads.fastq.gz -g GENOME -o OUT` | same, in single-end mode |
| RRBS, single-end | `rrbs.sh -i reads.fastq.gz -g GENOME -o OUT` | Trim Galore `--rrbs` → Bismark → extractor → merge CpGs; **no deduplication** |

`GENOME` is an hg38 folder prepared with `bismark_genome_preparation`. Run one script per sample; use `-h` for core options and `--keep-intermediates`. Tool versions used in the paper: Trim Galore 0.6.10, Cutadapt 4.6, Bismark 0.24.2, Bowtie 2 2.5.3, Samtools 1.19.2.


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

- ```aruna/process_dataset.py```
- ```aruna/patch_metadata.py```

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