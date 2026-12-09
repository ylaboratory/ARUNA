"""
Build the ARUNA pretrained bundle that `aruna impute` consumes.

Run this once (by the authors). End users do not need this script.

Outputs
-------
    <resources_dir>/       (default aruna/resources/, committed to the repository)
        config.yaml        architecture + inference settings shared by all chromosomes
        manifest.json      chromosomes, panel samples, and for every file to download:
                           its sha256 and which host it comes from

    <out_dir>/             (uploaded to HuggingFace; also a ready-to-use local cache)
        chr1.pth ... chr22.pth   -> model repo ylab/ARUNA
        hg38_cpg.npz             -> model repo ylab/ARUNA
                           one int64 array per chromosome (chr1 ... chr22):
                           sorted 0-based starts of every hg38 CpG
        panel.npz                -> dataset repo ylab/encode_preprocessed
                           reference panel (--panel): measured CpGs of the support
                           samples used for cohorts smaller than 8, stored sparsely
                           per chromosome as <chrom>_ptr / _idx / _val

Each run dir must hold config.yaml and FoldAll.pth. Runs may differ in training
settings, but must share the architecture and inference settings. Training-only
settings and run names are not shipped.

Example
-------
    python scripts/build_bundle.py \
        --run-dirs models/*/ \
        --cpg-reference /path/to/hg38_cpg_py0idx.parquet \
        --panel /path/to/encode_pt/RRBS/*/*merged_CpG_evidence.cov \
        --out-dir ~/.cache/aruna/aruna-hg38-gtex-v1
"""

import argparse
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run from a checkout
from aruna.io import read_bismark_cov, sample_name_from_path

AUTOSOMES = [f"chr{i}" for i in range(1, 23)]
SOURCES = {
    "model": "https://huggingface.co/ylab/ARUNA/resolve/main",
    "dataset": "https://huggingface.co/datasets/ylab/encode_preprocessed/resolve/main",
}
# Config keys that determine the network and how inference is run. These must be
# identical across chromosomes; training-only keys (learning rate, epochs, split,
# early stopping, ...) may differ and are not shipped.
INFERENCE_KEYS = {
    "model": ["arch", "posn_embed", "stem_dict", "kernel_sizes", "out_channels", "strides",
              "activation", "last_activation", "enc_last_activation", "stem_activation",
              "use_bnorm", "stem_bnorm"],
    "data": ["kind", "num_cpgs", "feat_type", "nan_sub", "apply_noise", "sps", "test_spp"],
}


class _RunConfigLoader(yaml.SafeLoader):
    """Safe loader that also accepts the !!python/tuple tags in saved run configs."""


_RunConfigLoader.add_constructor(
    "tag:yaml.org,2002:python/tuple",
    lambda loader, node: list(loader.construct_sequence(node)),
)


def load_run_config(path):
    with open(path) as f:
        return yaml.load(f, Loader=_RunConfigLoader)


def sha256sum(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def shared_config(cfg):
    """The inference-relevant subset of a run config."""
    return {sec: {k: cfg[sec].get(k) for k in keys} for sec, keys in INFERENCE_KEYS.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dirs", nargs="+", required=True,
                    help="Training run dirs, each holding config.yaml and FoldAll.pth.")
    ap.add_argument("--cpg-reference", required=True,
                    help="hg38 CpG table (parquet or csv) with columns seqname,start (0-based).")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--resources-dir", default=str(Path(__file__).resolve().parents[1] / "aruna" / "resources"))
    ap.add_argument("--name", default="aruna-hg38-gtex-v1")
    ap.add_argument("--panel", nargs="+", metavar="COV",
                    help="Bismark merged-CpG files of the reference-panel samples.")
    args = ap.parse_args()

    out = Path(args.out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    res = Path(args.resources_dir).expanduser()
    res.mkdir(parents=True, exist_ok=True)
    # Older builds kept everything in one directory; a stale manifest there would
    # make it look like a self-contained bundle.
    for stale in ["manifest.json", "config.yaml"]:
        if (out / stale).exists() and out != res:
            (out / stale).unlink()

    # ---- checkpoints: exactly one run per autosome, identical configs ----
    runs = {}
    for d in map(Path, args.run_dirs):
        m = re.search(r"CHR(\d+)", d.name)
        if not m:
            raise ValueError(f"Cannot infer chromosome from run dir name: {d}")
        chrom = f"chr{int(m.group(1))}"
        if chrom in runs:
            raise ValueError(f"Two run dirs for {chrom}: {runs[chrom]} and {d}")
        runs[chrom] = d
    missing = [c for c in AUTOSOMES if c not in runs]
    if missing:
        raise ValueError(f"Missing run dirs for: {missing}")

    ref_cfg = None
    if (out / "training_configs").is_dir():  # left over from older bundle builds
        shutil.rmtree(out / "training_configs")
    for chrom in AUTOSOMES:
        cfg = load_run_config(runs[chrom] / "config.yaml")
        if cfg["data"]["chrom"] != chrom:
            raise ValueError(f"{runs[chrom]} config says {cfg['data']['chrom']}, expected {chrom}")
        if ref_cfg is None:
            ref_cfg = shared_config(cfg)
        elif shared_config(cfg) != ref_cfg:
            raise ValueError(f"Architecture/inference settings for {chrom} differ from chr1.")
        shutil.copyfile(runs[chrom] / "FoldAll.pth", out / f"{chrom}.pth")
        print(f"{chrom}: {runs[chrom].name}  (split={cfg.get('exp', {}).get('split')})")

    with open(res / "config.yaml", "w") as f:
        yaml.safe_dump(ref_cfg, f, sort_keys=False)

    # ---- hg38 CpG reference ----
    src = Path(args.cpg_reference)
    df = pd.read_parquet(src) if src.suffix == ".parquet" else pd.read_csv(src)
    arrays = {}
    for chrom in AUTOSOMES:
        starts = df.loc[df["seqname"] == chrom, "start"].to_numpy(dtype=np.int64)
        if starts.size == 0 or np.any(np.diff(starts) <= 0):
            raise ValueError(f"CpG starts for {chrom} are empty or not strictly increasing.")
        arrays[chrom] = starts
    np.savez_compressed(out / "hg38_cpg.npz", **arrays)
    if (res / "hg38_cpg.npz").exists() and out != res:  # older builds kept it in the package
        (res / "hg38_cpg.npz").unlink()

    # ---- reference panel ----
    panel_names = []
    if args.panel:
        panel_names = [sample_name_from_path(p) for p in args.panel]
        if len(set(panel_names)) != len(panel_names):
            raise ValueError(f"Duplicate panel sample names: {panel_names}")
        per_sample = [read_bismark_cov(p, arrays.__getitem__, AUTOSOMES) for p in args.panel]
        packed = {"samples": np.array(panel_names)}
        for chrom in AUTOSOMES:
            idx = [np.flatnonzero(~np.isnan(d[chrom])).astype(np.uint32) for d in per_sample]
            packed[f"{chrom}_ptr"] = np.concatenate([[0], np.cumsum([i.size for i in idx])]).astype(np.int64)
            packed[f"{chrom}_idx"] = np.concatenate(idx)
            packed[f"{chrom}_val"] = np.concatenate([d[chrom][i] for d, i in zip(per_sample, idx)])
        np.savez_compressed(out / "panel.npz", **packed)
        print(f"Reference panel: {len(panel_names)} samples")
    elif (out / "panel.npz").exists():
        (out / "panel.npz").unlink()

    # ---- manifest ----
    files = {"hg38_cpg.npz": "model", **{f"{c}.pth": "model" for c in AUTOSOMES}}
    if panel_names:
        files["panel.npz"] = "dataset"
    manifest = {
        "name": args.name,
        "genome": "hg38",
        "chromosomes": AUTOSOMES,
        "panel_samples": panel_names,
        "sources": SOURCES,
        "files": {f: {"source": src, "sha256": sha256sum(out / f),
                      **({"on_demand": True} if f == "panel.npz" else {})}
                  for f, src in files.items()},
    }
    with open(res / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Resources written to {res}; files to upload in {out}")


if __name__ == "__main__":
    main()
