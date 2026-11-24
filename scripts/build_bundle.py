"""
Build the ARUNA pretrained bundle that `aruna impute` consumes.

Run this once (by the authors) to package the 22 per-chromosome checkpoints and
the hg38 CpG reference into a directory that can be uploaded to the model host.
End users do not need this script.

Bundle layout
-------------
    <out_dir>/
        manifest.json      name, genome, chromosomes, sha256 of every file
        config.yaml        model + data config shared by all chromosomes
        chr1.pth ... chr22.pth
        hg38_cpg.npz       one int64 array per chromosome: 0-based CpG starts

Example
-------
    python scripts/build_bundle.py \
        --run-dirs /path/to/saved_models/ALL-GTEX-CHR*-LONG-* \
        --cpg-reference /path/to/hg38_cpg_py0idx.parquet \
        --out-dir ~/.cache/aruna/aruna-hg38-gtex-v1
"""

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

AUTOSOMES = [f"chr{i}" for i in range(1, 23)]
# Keys that legitimately differ between per-chromosome runs.
PER_RUN_KEYS = {("data", "chrom"), ("model", "device"), ("name",), ("notes",)}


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
    """Drop per-run keys so configs from different chromosomes can be compared."""
    out = {"data": dict(cfg["data"]), "model": dict(cfg["model"])}
    for path in PER_RUN_KEYS:
        if len(path) == 2:
            out[path[0]].pop(path[1], None)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dirs", nargs="+", required=True,
                    help="Training run dirs, each holding config.yaml and FoldAll.pth.")
    ap.add_argument("--cpg-reference", required=True,
                    help="hg38 CpG table (parquet or csv) with columns seqname,start (0-based).")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--name", default="aruna-hg38-gtex-v1")
    args = ap.parse_args()

    out = Path(args.out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)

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
    for chrom in AUTOSOMES:
        cfg = load_run_config(runs[chrom] / "config.yaml")
        if cfg["data"]["chrom"] != chrom:
            raise ValueError(f"{runs[chrom]} config says {cfg['data']['chrom']}, expected {chrom}")
        if ref_cfg is None:
            ref_cfg = shared_config(cfg)
        elif shared_config(cfg) != ref_cfg:
            raise ValueError(f"Config for {chrom} differs from chr1; refusing to share one config.")
        shutil.copyfile(runs[chrom] / "FoldAll.pth", out / f"{chrom}.pth")
        print(f"{chrom}: {runs[chrom].name}")

    ref_cfg["model"]["device"] = "cpu"  # chosen at runtime by the CLI
    with open(out / "config.yaml", "w") as f:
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

    # ---- manifest ----
    files = ["config.yaml", "hg38_cpg.npz"] + [f"{c}.pth" for c in AUTOSOMES]
    manifest = {
        "name": args.name,
        "genome": "hg38",
        "chromosomes": AUTOSOMES,
        "training_runs": {c: runs[c].name for c in AUTOSOMES},
        "files": {name: sha256sum(out / name) for name in files},
    }
    with open(out / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Bundle written to {out}")


if __name__ == "__main__":
    main()
