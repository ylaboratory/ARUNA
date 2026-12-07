"""
Locate, download, verify and load the ARUNA pretrained bundle.

The bundle has two parts:

* Resources shipped inside the package (``aruna/resources/``): the shared model
  config (``config.yaml``), the hg38 CpG reference (``hg38_cpg.npz``) and
  ``manifest.json``, which lists the downloadable files, where they are
  hosted and their sha256 checksums.
* Downloadable files, hosted on HuggingFace: one checkpoint per autosome
  (``chr1.pth`` ... ``chr22.pth``, model repo ylab/ARUNA) and the reference
  panel (``panel.npz``, dataset repo ylab/encode_preprocessed). They are
  cached in ``$ARUNA_HOME/<bundle name>`` (``~/.cache/aruna/...``) on first
  use; ``--model-dir`` points at a local copy instead.

A directory that holds its own manifest.json (with config.yaml and
hg38_cpg.npz) is treated as a self-contained bundle; the tests use this.
See scripts/build_bundle.py for how bundles are made.
"""

import hashlib
import json
import logging
import os
import tempfile
import urllib.request
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import yaml

from aruna.models import DCAE_MSLICE

logger = logging.getLogger(__name__)

AUTOSOMES = [f"chr{i}" for i in range(1, 23)]
DEFAULT_BUNDLE = "aruna-hg38-gtex-v1"
RESOURCES = Path(__file__).resolve().parent / "resources"


def cache_root():
    return Path(os.environ.get("ARUNA_HOME", Path.home() / ".cache" / "aruna")).expanduser()


def _sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _resources_dir(path):
    """A directory with its own manifest is self-contained; otherwise use the package's."""
    return path if (path / "manifest.json").is_file() else RESOURCES


def _load_manifest(path):
    return json.loads((_resources_dir(Path(path)) / "manifest.json").read_text())


def missing_files(path):
    path = Path(path)
    return [f for f in _load_manifest(path)["files"] if not (path / f).is_file()]


def download_bundle(dest):
    """Download the bundle's missing files into ``dest`` and verify their checksums."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    manifest = _load_manifest(dest)
    for fname, info in manifest["files"].items():
        target = dest / fname
        if target.is_file():
            continue
        url = f"{manifest['sources'][info['source']].rstrip('/')}/{fname}"
        logger.info("Downloading %s", url)
        fd, tmp = tempfile.mkstemp(dir=dest, prefix=f".{fname}.", suffix=".part")
        os.close(fd)
        try:
            urllib.request.urlretrieve(url, tmp)
            if _sha256(tmp) != info["sha256"]:
                raise RuntimeError(f"Checksum mismatch for {fname} downloaded from {url}.")
            os.replace(tmp, target)  # only complete, verified files get their final name
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
    return dest


class Bundle:
    """Read-only handle on a bundle: package resources + a directory of downloaded files."""

    def __init__(self, path):
        self.path = Path(path).expanduser()
        res = _resources_dir(self.path)
        self.manifest = json.loads((res / "manifest.json").read_text())
        absent = missing_files(self.path)
        if absent:
            raise FileNotFoundError(f"Bundle {self.path} is incomplete; missing {absent}. "
                                    "Run `aruna download` or pass --model-dir.")
        with open(res / "config.yaml") as f:
            self.config = yaml.safe_load(f)
        self._cpg = np.load(res / "hg38_cpg.npz")
        self._cpg_delta = self.manifest.get("cpg_encoding") == "delta"
        panel_path = self.path / "panel.npz"
        self._panel = np.load(panel_path) if panel_path.is_file() else None

    @property
    def chromosomes(self):
        return list(self.manifest["chromosomes"])

    def verify(self):
        """Recompute checksums of all downloaded files; raises on mismatch."""
        for fname, info in self.manifest["files"].items():
            if _sha256(self.path / fname) != info["sha256"]:
                raise RuntimeError(f"Checksum mismatch for {self.path / fname}")

    @lru_cache(maxsize=None)
    def cpg_positions(self, chrom):
        """Sorted 0-based starts of all hg38 CpGs on ``chrom`` (int64)."""
        arr = self._cpg[chrom]
        return np.cumsum(arr, dtype=np.int64) if self._cpg_delta else arr.astype(np.int64)

    @property
    def panel_samples(self):
        """Names of the bundled reference-panel samples (empty if none)."""
        return [] if self._panel is None else [str(s) for s in self._panel["samples"]]

    def panel_rows(self, chrom, samples):
        """Dense (len(samples), n_cpg) float32 betas of panel samples; NaN = unmeasured."""
        names = self.panel_samples
        ptr, idx, val = (self._panel[f"{chrom}_{k}"] for k in ("ptr", "idx", "val"))
        out = np.full((len(samples), self.cpg_positions(chrom).size), np.nan, dtype=np.float32)
        for r, name in enumerate(samples):
            j = names.index(name)
            out[r, idx[ptr[j]:ptr[j + 1]]] = val[ptr[j]:ptr[j + 1]]
        return out

    def load_model(self, chrom, device="cpu"):
        model = DCAE_MSLICE(config=self.config["model"])
        state = torch.load(self.path / f"{chrom}.pth", map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        return model.to(device).eval()


def resolve_bundle(model_dir=None, name=DEFAULT_BUNDLE, download=True):
    """Return a Bundle from ``model_dir``, or from the cache (downloading missing files)."""
    if model_dir:
        return Bundle(model_dir)
    path = cache_root() / name
    if missing_files(path):
        if not download:
            raise FileNotFoundError(
                f"Pretrained files not found in {path}. Run `aruna download` or pass --model-dir.")
        download_bundle(path)
    return Bundle(path)
