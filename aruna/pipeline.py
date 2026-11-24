"""
End-to-end driver: Bismark coverage files in, imputed bedGraphs out.
"""

import logging
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch

from aruna.impute import impute_chromosome
from aruna.io import BedGraphWriter, bedgraph_prefixes, format_bedgraph, read_bismark_cov

logger = logging.getLogger(__name__)


class _CpgLookup:
    """Picklable chrom -> CpG starts lookup for worker processes."""

    def __init__(self, positions):
        self.positions = positions

    def __call__(self, chrom):
        return self.positions[chrom]


def _read_all(paths, lookup, chromosomes, workers):
    reader = partial(read_bismark_cov, cpg_positions=lookup, chromosomes=chromosomes)
    if workers <= 1 or len(paths) == 1:
        return [reader(p) for p in paths]
    with ProcessPoolExecutor(max_workers=min(workers, len(paths))) as pool:
        return list(pool.map(reader, paths))


def resolve_device(device):
    if device in (None, "auto"):
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def run_cohort(samples, out_dir, bundle, *, panel=None, chromosomes=None,
               device="auto", batch_size=1024, seed=0, workers=4,
               compress=True):
    """
    Impute a cohort and write one bedGraph per sample.

    samples : list of (name, path) for the cohort (outputs are written for these)
    panel   : optional list of paths to reference-panel samples (support only)
    Returns list of output paths.
    """
    names = [n for n, _ in samples]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise ValueError(f"Duplicate sample names {dupes}; give explicit names in an input list.")

    cfg = bundle.config["data"]
    sps, spp, num_cpgs, nan_sub = cfg["sps"], cfg["test_spp"], cfg["num_cpgs"], cfg["nan_sub"]
    n_panel = len(panel or [])
    if len(samples) < sps and len(samples) + n_panel < sps:
        raise ValueError(
            f"ARUNA needs at least {sps} samples per run; got {len(samples)}"
            + (f" plus {n_panel} reference-panel samples." if n_panel else ".")
        )
    use_panel = panel if (panel and len(samples) < sps) else None
    if panel and use_panel is None:
        logger.info("Cohort has >= %d samples; reference panel not needed and ignored.", sps)

    chromosomes = chromosomes or bundle.chromosomes
    unknown = [c for c in chromosomes if c not in bundle.chromosomes]
    if unknown:
        raise ValueError(f"No ARUNA model for {unknown}; supported: chr1-chr22.")

    device = resolve_device(device)
    rng = np.random.default_rng(seed)
    lookup = _CpgLookup({c: bundle.cpg_positions(c) for c in chromosomes})

    t0 = time.time()
    logger.info("Reading %d cohort samples ...", len(samples))
    cohort = _read_all([p for _, p in samples], lookup, chromosomes, workers)
    panel_data = None
    if use_panel:
        logger.info("Reading %d reference-panel samples ...", len(use_panel))
        panel_data = _read_all(list(use_panel), lookup, chromosomes, workers)
    logger.info("Inputs read in %.0fs", time.time() - t0)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = ".aruna.bedGraph.gz" if compress else ".aruna.bedGraph"
    out_paths = [out_dir / f"{name}{suffix}" for name in names]
    writers = [BedGraphWriter(p) for p in out_paths]
    try:
        for chrom in chromosomes:
            t1 = time.time()
            obs = np.stack([s[chrom] for s in cohort])
            pnl = np.stack([s[chrom] for s in panel_data]) if panel_data else None
            model = bundle.load_model(chrom, device)
            preds = impute_chromosome(
                model, obs, lookup(chrom), panel=pnl, sps=sps, spp=spp,
                num_cpgs=num_cpgs, nan_sub=nan_sub, batch_size=batch_size,
                device=device, rng=rng,
            )
            filled = np.where(np.isnan(obs), preds, obs)
            starts = lookup(chrom)
            prefixes = bedgraph_prefixes(chrom, starts)
            # formatting holds the GIL; gzip compression in write_block releases it
            with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                list(pool.map(lambda wv: wv[0].write_block(format_bedgraph(prefixes, wv[1])),
                              zip(writers, filled)))
            del model
            logger.info("%s: %d CpGs x %d samples imputed in %.0fs",
                        chrom, starts.size, len(samples), time.time() - t1)
    except BaseException:
        for w in writers:
            w.abort()
        raise
    for w in writers:
        w.close()
    logger.info("Done in %.0fs; outputs in %s", time.time() - t0, out_dir)
    return out_paths
