"""
Impute a cohort of Bismark coverage files and write one bedGraph per sample.

Three stages, designed so peak RAM depends on (cohort size x largest
chromosome), not on (cohort size x genome):

1. read      Each input file is parsed by a worker process and written straight
             into per-chromosome scratch arrays on disk
             (<tmp>/obs/<chrom>.npy, shape (n_samples, n_cpg), float32).
2. impute    Chromosomes are spread over the requested devices (largest first).
             Each device worker loads one chromosome at a time, imputes it,
             copies measured values over, and writes one gzip chunk per sample.
3. assemble  Each sample's chunks are concatenated in chromosome order
             (concatenated gzip members form a valid .gz file).

Every chromosome uses its own random stream derived from (seed, chromosome),
so results do not depend on how many devices are used.
"""

import logging
import os
import shutil
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from aruna.bundle import Bundle
from aruna.impute import impute_chromosome
from aruna.io import bedgraph_prefixes, read_bismark_cov, write_bedgraph_chunk

logger = logging.getLogger(__name__)

LOG_FORMAT = "[%(asctime)s] %(message)s"
LOG_DATEFMT = "%H:%M:%S"


# ------------------------------------------------------------------ devices

def resolve_devices(device):
    """
    'auto'            -> first GPU if available, else CPU
    'all'             -> every visible GPU
    'cpu'             -> CPU
    'cuda', 'cuda:1'  -> that device
    'cuda:0,cuda:1'   -> several devices (chromosomes are split across them)
    """
    n_gpu = torch.cuda.is_available() and torch.cuda.device_count()
    if device in (None, "auto"):
        return ["cuda:0"] if n_gpu else ["cpu"]
    if device == "all":
        if not n_gpu:
            raise ValueError("--device all: no GPU is visible.")
        return [f"cuda:{i}" for i in range(n_gpu)]
    devices = []
    for d in (s.strip() for s in device.split(",")):
        if d == "cuda":
            d = "cuda:0"
        if d.startswith("cuda"):
            idx = int(d.split(":")[1])
            if not n_gpu or idx >= n_gpu:
                raise ValueError(f"Device {d} requested but only {n_gpu or 0} GPU(s) are visible.")
        elif d != "cpu":
            raise ValueError(f"Unrecognised device {d!r}.")
        devices.append(d)
    if len(set(devices)) != len(devices):
        raise ValueError(f"Duplicate devices in {device!r}.")
    if "cpu" in devices and len(devices) > 1:
        raise ValueError("Mixing CPU and GPU devices is not supported.")
    return devices


def split_chromosomes(chromosomes, sizes, n_devices):
    """Greedy largest-first assignment of chromosomes to devices by CpG count."""
    loads = [0] * n_devices
    groups = [[] for _ in range(n_devices)]
    for chrom in sorted(chromosomes, key=lambda c: -sizes[c]):
        i = loads.index(min(loads))
        groups[i].append(chrom)
        loads[i] += sizes[chrom]
    return [g for g in groups if g]


# ------------------------------------------------------------------ workers

_BUNDLES = {}


def _bundle(path):
    if path not in _BUNDLES:
        _BUNDLES[path] = Bundle(path)
    return _BUNDLES[path]


def _read_worker(row, path, obs_dir, bundle_path, chromosomes):
    """Parse one input file and write it into row ``row`` of every chromosome array."""
    b = _bundle(bundle_path)
    data = read_bismark_cov(path, b.cpg_positions, chromosomes)
    for chrom in chromosomes:
        arr = np.load(obs_dir / f"{chrom}.npy", mmap_mode="r+")
        arr[row] = data[chrom]
        arr.flush()
        del arr
    return row


def _impute_worker(device, chroms, job):
    """Impute a list of chromosomes on one device and write per-sample chunks."""
    if not logging.getLogger().handlers:  # fresh (spawned) process
        logging.basicConfig(format=LOG_FORMAT, datefmt=LOG_DATEFMT, level=logging.INFO)
    torch.set_num_threads(job["torch_threads"])
    b = _bundle(job["bundle_path"])
    cfg = b.config["data"]
    n = job["n_cohort"]
    chunk_dir = Path(job["chunk_dir"])

    for chrom in chroms:
        t0 = time.time()
        rows = np.load(Path(job["obs_dir"]) / f"{chrom}.npy")
        cohort, panel = rows[:n], (rows[n:] if rows.shape[0] > n else None)
        starts = b.cpg_positions(chrom)
        model = b.load_model(chrom, device)
        rng = np.random.default_rng([job["seed"], job["chrom_ids"][chrom]])
        preds = impute_chromosome(
            model, cohort, starts, panel=panel, sps=cfg["sps"], spp=cfg["test_spp"],
            num_cpgs=cfg["num_cpgs"], nan_sub=cfg["nan_sub"],
            batch_size=job["batch_size"], device=device, rng=rng,
        )
        del model, panel
        measured = ~np.isnan(cohort)
        preds[measured] = cohort[measured]  # copy measured values over
        del rows, cohort, measured
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

        prefixes = bedgraph_prefixes(chrom, starts)
        ext = ".gz" if job["compress"] else ".txt"
        with ThreadPoolExecutor(max_workers=job["write_threads"]) as pool:
            list(pool.map(
                lambda i: write_bedgraph_chunk(chunk_dir / f"{i}.{chrom}{ext}", prefixes, preds[i]),
                range(n),
            ))
        logging.getLogger(__name__).info(
            "%s on %s: %d CpGs x %d samples in %.0fs", chrom, device, starts.size, n, time.time() - t0)
    return chroms


def _assemble(out_path, chunk_paths):
    tmp = out_path.with_name(out_path.name + ".part")
    with open(tmp, "wb") as out:
        for p in chunk_paths:
            with open(p, "rb") as f:
                shutil.copyfileobj(f, out, 16 << 20)
    os.replace(tmp, out_path)
    for p in chunk_paths:
        p.unlink()


# ------------------------------------------------------------------ driver

def run_cohort(samples, out_dir, bundle, *, panel=None, chromosomes=None,
               device="auto", threads=None, batch_size=1024, seed=0,
               compress=True, tmp_dir=None):
    """
    Impute a cohort and write one bedGraph per sample.

    samples  : list of (name, path); outputs are written for these
    panel    : optional list of paths to reference-panel samples (support only);
               default for cohorts < 8 is the panel bundled with the models
    device   : see resolve_devices()
    threads  : CPU threads for reading, writing and (on CPU) inference
    tmp_dir  : where scratch files go (default: out_dir); needs ~0.4 GB per sample
    Returns the list of output paths.
    """
    names = [n for n, _ in samples]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise ValueError(f"Duplicate sample names {dupes}; give explicit names in an input list.")

    cfg = bundle.config["data"]
    sps = cfg["sps"]
    # Reference panel: only for cohorts smaller than sps. User-supplied files take
    # precedence over the panel bundled with the models. Panel samples named like a
    # cohort sample are dropped so that no sample supports its own imputation.
    use_panel, use_bundled = [], []
    if len(samples) >= sps:
        if panel:
            logger.info("Cohort has >= %d samples; reference panel not needed and ignored.", sps)
    elif panel:
        use_panel = [p for p in panel if Path(p).resolve() not in {Path(q).resolve() for _, q in samples}]
    else:
        use_bundled = [s for s in bundle.panel_samples if s not in names]
        if use_bundled:
            bundle._load_panel()  # fetch it now (once), before any work starts
        if use_bundled:
            logger.info("Cohort has %d < %d samples: slices are completed with %d samples of the "
                        "bundled reference panel.", len(samples), sps, len(use_bundled))
    n_panel = len(use_panel) + len(use_bundled)
    if len(samples) + n_panel < sps:
        raise ValueError(
            f"ARUNA needs at least {sps} samples per run; got {len(samples)}"
            + (f" plus {n_panel} reference-panel samples." if n_panel else
               " and no reference panel is available.")
        )

    chromosomes = chromosomes or bundle.chromosomes
    unknown = [c for c in chromosomes if c not in bundle.chromosomes]
    if unknown:
        raise ValueError(f"No ARUNA model for {unknown}; supported: chr1-chr22.")
    chromosomes = [c for c in bundle.chromosomes if c in chromosomes]  # canonical order

    devices = resolve_devices(device)
    threads = threads or min(8, os.cpu_count() or 1)
    sizes = {c: bundle.cpg_positions(c).size for c in chromosomes}
    paths = [p for _, p in samples] + use_panel
    n_cohort, n_rows = len(samples), len(paths) + len(use_bundled)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_root = Path(tmp_dir) if tmp_dir else out_dir
    tmp_root.mkdir(parents=True, exist_ok=True)
    need = n_rows * sum(sizes.values()) * 4 + n_cohort * 300e6
    free = shutil.disk_usage(tmp_root).free
    if free < need:
        logger.warning("Scratch space in %s may be insufficient: ~%.1f GB needed, %.1f GB free. "
                       "Use --tmp-dir to choose another location.", tmp_root, need / 1e9, free / 1e9)
    scratch = Path(tempfile.mkdtemp(prefix=".aruna_tmp_", dir=tmp_root))
    obs_dir, chunk_dir = scratch / "obs", scratch / "chunks"
    obs_dir.mkdir()
    chunk_dir.mkdir()

    t0 = time.time()
    try:
        # ---- 1. read
        logger.info("Reading %d samples (%d cohort + %d panel) with %d processes ...",
                    n_rows, n_cohort, n_panel, min(threads, len(paths)))
        for chrom in chromosomes:
            np.lib.format.open_memmap(obs_dir / f"{chrom}.npy", mode="w+",
                                      dtype=np.float32, shape=(n_rows, sizes[chrom]))
        bundle_path = str(bundle.path)
        with ProcessPoolExecutor(max_workers=min(threads, len(paths))) as pool:
            futures = [pool.submit(_read_worker, i, p, obs_dir, bundle_path, chromosomes)
                       for i, p in enumerate(paths)]
            for f in futures:
                f.result()
        if use_bundled:
            for chrom in chromosomes:
                arr = np.load(obs_dir / f"{chrom}.npy", mmap_mode="r+")
                arr[len(paths):] = bundle.panel_rows(chrom, use_bundled)
                arr.flush()
                del arr
        logger.info("Inputs read in %.0fs", time.time() - t0)

        # ---- 2. impute
        groups = split_chromosomes(chromosomes, sizes, len(devices))
        job = {
            "bundle_path": bundle_path, "obs_dir": str(obs_dir), "chunk_dir": str(chunk_dir),
            "n_cohort": n_cohort, "seed": seed, "batch_size": batch_size, "compress": compress,
            "chrom_ids": {c: int(c[3:]) for c in chromosomes},
            "write_threads": max(1, threads // len(groups)),
            "torch_threads": threads if devices == ["cpu"] else 1,
        }
        logger.info("Imputing %d chromosomes on %s", len(chromosomes), ", ".join(devices))
        if len(groups) == 1:
            _impute_worker(devices[0], groups[0], job)
        else:
            with ProcessPoolExecutor(max_workers=len(groups), mp_context=get_context("spawn")) as pool:
                futures = [pool.submit(_impute_worker, d, g, job) for d, g in zip(devices, groups)]
                for f in futures:
                    f.result()

        # ---- 3. assemble
        ext = ".gz" if compress else ".txt"
        suffix = ".aruna.bedGraph.gz" if compress else ".aruna.bedGraph"
        out_paths = [out_dir / f"{name}{suffix}" for name in names]
        with ThreadPoolExecutor(max_workers=threads) as pool:
            list(pool.map(
                lambda i: _assemble(out_paths[i], [chunk_dir / f"{i}.{c}{ext}" for c in chromosomes]),
                range(n_cohort),
            ))
    finally:
        shutil.rmtree(scratch, ignore_errors=True)

    logger.info("Done in %.0fs; outputs in %s", time.time() - t0, out_dir)
    return out_paths
