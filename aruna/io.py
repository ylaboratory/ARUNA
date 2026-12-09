"""
Input/output for `aruna impute`.

Input: one Bismark merged-CpG coverage file per sample, as produced by
``coverage2cytosine --merge_CpG --zero_based`` (see assets/ for the full
pipeline). Columns, tab-separated, no header:

    chrom  start(0-based)  end  methylation(%)  count_methylated  count_unmethylated

Only autosomes chr1-chr22 are used; chrX/Y/M and unplaced scaffolds are ignored.
Chromosome names may be given with or without the "chr" prefix.

Output: one bedGraph per sample covering every hg38 CpG on chr1-chr22:

    chrom  start(0-based)  end(start+2)  beta(0-1)

Measured CpGs keep their measured beta; all other CpGs get the ARUNA imputation.
"""

import gzip
import io
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

AUTOSOME_NAMES = {str(i): f"chr{i}" for i in range(1, 23)}


def sample_name_from_path(path):
    """Sample name = file name up to the first underscore (ENCFFxxx_..., GSMxxx_...)."""
    base = Path(path).name
    for ext in (".gz", ".cov", ".txt", ".bedGraph", ".bed"):
        if base.endswith(ext):
            base = base[: -len(ext)]
    return base.split("_")[0] or base


def read_input_list(path):
    """
    Read a sample sheet: one sample per line, either ``path`` or ``name<TAB>path``.
    Blank lines and lines starting with '#' are skipped.
    Returns a list of (name, path).
    """
    samples = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            fields = line.split("\t")
            if len(fields) == 1:
                samples.append((sample_name_from_path(fields[0]), fields[0]))
            elif len(fields) == 2:
                samples.append((fields[0], fields[1]))
            else:
                raise ValueError(f"{path}: expected 'path' or 'name<TAB>path', got: {line!r}")
    return samples


def read_bismark_cov(path, cpg_positions, chromosomes):
    """
    Read a merged-CpG Bismark coverage file and align it to the hg38 CpG reference.

    Parameters
    ----------
    path : str
    cpg_positions : callable chrom -> sorted int64 array of CpG starts
    chromosomes : list of chrom names ("chr1", ...) to keep

    Returns
    -------
    dict chrom -> float32 array (len = #reference CpGs), beta in [0, 1], NaN = unmeasured
    """
    df = pd.read_csv(
        path, sep="\t", header=None, usecols=[0, 1, 3],
        names=["chrom", "start", "pct"],
        dtype={"chrom": str, "start": np.int64, "pct": np.float64},
    )
    df["chrom"] = df["chrom"].str.removeprefix("chr").map(AUTOSOME_NAMES)
    df = df[df["chrom"].isin(chromosomes)]

    out = {}
    n_rows = n_matched = 0
    for chrom, group in df.groupby("chrom", sort=False):
        ref = cpg_positions(chrom)
        starts = group["start"].to_numpy()
        idx = np.searchsorted(ref, starts)
        hit = idx < ref.size
        hit[hit] = ref[idx[hit]] == starts[hit]
        values = np.full(ref.size, np.nan, dtype=np.float32)
        values[idx[hit]] = group["pct"].to_numpy()[hit] / 100.0
        out[chrom] = values
        n_rows += starts.size
        n_matched += int(hit.sum())

    for chrom in chromosomes:
        if chrom not in out:
            out[chrom] = np.full(cpg_positions(chrom).size, np.nan, dtype=np.float32)

    if n_rows == 0:
        raise ValueError(f"{path}: no rows on chr1-chr22.")
    frac = n_matched / n_rows
    if frac < 0.9:
        raise ValueError(
            f"{path}: only {frac:.1%} of autosomal rows match hg38 CpG positions. "
            "ARUNA expects CpG-merged, 0-based Bismark output "
            "(coverage2cytosine --merge_CpG --zero_based) aligned to hg38."
        )
    logger.info("%s: %d CpGs measured on %d chromosomes", Path(path).name, n_matched, len(out))
    return out


# "0.0000" ... "1.0000": betas are written with 4 decimals via table lookup,
# which is much faster than float formatting for tens of millions of rows.
_BETA_STRINGS = np.array([f"{i / 10000:.4f}\n" for i in range(10001)], dtype=object)


def bedgraph_prefixes(chrom, starts):
    """'chrom<TAB>start<TAB>end<TAB>' for every CpG; computed once per chromosome."""
    return np.array([f"{chrom}\t{s}\t{s + 2}\t" for s in starts.tolist()], dtype=object)


def format_bedgraph(prefixes, values):
    """Text block for one sample/chromosome; values must be finite betas in [0, 1]."""
    idx = np.rint(np.clip(values, 0.0, 1.0) * 10000).astype(np.int64)
    return "".join((prefixes + _BETA_STRINGS[idx]).tolist())


def write_bedgraph_chunk(path, prefixes, values, rows_per_block=1 << 17, compresslevel=3):
    """
    Write one sample/chromosome block as bedGraph text, gzip-compressed if
    ``path`` ends in .gz. Formatting is done in blocks of ``rows_per_block``
    rows to keep per-thread memory small.
    """
    path = Path(path)
    # mtime=0: no timestamp in the gzip header, so identical runs give identical files
    opener = (lambda p: io.TextIOWrapper(gzip.GzipFile(p, "wb", compresslevel=compresslevel, mtime=0))) \
        if path.suffix == ".gz" else (lambda p: open(p, "w"))
    with opener(path) as fh:
        for b0 in range(0, len(values), rows_per_block):
            fh.write(format_bedgraph(prefixes[b0:b0 + rows_per_block], values[b0:b0 + rows_per_block]))
