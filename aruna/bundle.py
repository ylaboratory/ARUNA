"""
Locate, download, verify and load the ARUNA pretrained bundle.

A bundle is a directory holding one model checkpoint per autosome, a shared
model config, and the hg38 CpG reference (see scripts/build_bundle.py).
By default it lives in ``$ARUNA_HOME/<bundle name>`` (``~/.cache/aruna/...``)
and is downloaded on first use; ``--model-dir`` points at a local copy instead.
"""

import hashlib
import json
import logging
import os
import shutil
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

# Base URL per bundle; each file is fetched from f"{base}/{filename}".
# TODO(authors): fill in once the hosting location (HF / Zenodo / GH release) is final.
BUNDLE_URLS = {
    DEFAULT_BUNDLE: None,
}


def cache_root():
    return Path(os.environ.get("ARUNA_HOME", Path.home() / ".cache" / "aruna")).expanduser()


def _sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def download_bundle(name=DEFAULT_BUNDLE, dest=None):
    """Download every file of a bundle into ``dest`` and verify checksums."""
    base = BUNDLE_URLS.get(name)
    if not base:
        raise RuntimeError(
            f"No download location is configured for bundle '{name}'. "
            "Download the bundle manually and pass its directory with --model-dir."
        )
    dest = Path(dest or cache_root() / name)
    dest.mkdir(parents=True, exist_ok=True)

    def fetch(fname):
        tmp = tempfile.NamedTemporaryFile(dir=dest, delete=False, suffix=".part")
        tmp.close()
        logger.info("Downloading %s ...", fname)
        urllib.request.urlretrieve(f"{base.rstrip('/')}/{fname}", tmp.name)
        return Path(tmp.name)

    manifest_tmp = fetch("manifest.json")
    manifest = json.loads(manifest_tmp.read_text())
    for fname, expected in manifest["files"].items():
        target = dest / fname
        if target.is_file() and _sha256(target) == expected:
            continue
        part = fetch(fname)
        if _sha256(part) != expected:
            part.unlink()
            raise RuntimeError(f"Checksum mismatch for {fname}; download aborted.")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(part, target)
    shutil.move(manifest_tmp, dest / "manifest.json")  # written last: marks bundle complete
    return dest


class Bundle:
    """Read-only handle on a bundle directory."""

    def __init__(self, path):
        self.path = Path(path).expanduser()
        manifest_path = self.path / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"No manifest.json in {self.path}; not an ARUNA bundle.")
        self.manifest = json.loads(manifest_path.read_text())
        absent = [f for f in self.manifest["files"] if not (self.path / f).is_file()]
        if absent:
            raise FileNotFoundError(f"Bundle {self.path} is incomplete; missing {absent}")
        with open(self.path / "config.yaml") as f:
            self.config = yaml.safe_load(f)
        self._cpg = np.load(self.path / "hg38_cpg.npz")
        panel_path = self.path / "panel.npz"
        self._panel = np.load(panel_path) if panel_path.is_file() else None

    @property
    def chromosomes(self):
        return list(self.manifest["chromosomes"])

    def verify(self):
        """Recompute checksums of all bundle files; raises on mismatch."""
        for fname, expected in self.manifest["files"].items():
            if _sha256(self.path / fname) != expected:
                raise RuntimeError(f"Checksum mismatch for {self.path / fname}")

    @lru_cache(maxsize=None)
    def cpg_positions(self, chrom):
        """Sorted 0-based starts of all hg38 CpGs on ``chrom`` (int64)."""
        return self._cpg[chrom]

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
    """Return a Bundle from ``model_dir``, the cache, or a fresh download."""
    if model_dir:
        return Bundle(model_dir)
    path = cache_root() / name
    if not (path / "manifest.json").is_file():
        if not download:
            raise FileNotFoundError(
                f"Bundle '{name}' not found in {path}. Run `aruna download` or pass --model-dir."
            )
        download_bundle(name, path)
    return Bundle(path)
