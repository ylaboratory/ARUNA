"""
Fast tests for the `aruna impute` path. They use a tiny synthetic CpG reference
and randomly initialised models, so they need neither GPUs nor the real bundle.

    pip install -e ".[test]" && pytest tests/
"""

import gzip
import hashlib
import json

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from aruna.bundle import Bundle
from aruna.impute import (draw_support, impute_chromosome, patch_positions,
                          patchify, type1_positional_embedding)
from aruna.io import (format_bedgraph, bedgraph_prefixes, read_bismark_cov,
                      read_input_list, sample_name_from_path)
from aruna.models import DCAE_MSLICE
from aruna.pipeline import resolve_devices, run_cohort, split_chromosomes

MODEL_CFG = {
    "arch": "dcae", "posn_embed": "type1_concat", "stem_dict": None,
    "kernel_sizes": [5, 5, 5, 5, 5], "out_channels": [4, 4, 4, 4, 4],
    "strides": [[1, 1], [1, 1], [2, 2], [2, 2], [2, 2]],
    "activation": "relu", "last_activation": "sigmoid", "enc_last_activation": True,
    "stem_activation": None, "use_bnorm": False, "stem_bnorm": None,
}
DATA_CFG = {"sps": 8, "test_spp": 2, "num_cpgs": 128, "nan_sub": 0.5}


def _training_type1_pe(posns, num_cpgs):
    """The embedding used in training (aruna_paper.model_utils.compute_type1_pe), per patch."""
    vec = np.zeros(num_cpgs)
    idx = np.arange(1, num_cpgs + 1)
    w = 10000 ** (2 * idx / num_cpgs)
    even = np.arange(2, num_cpgs + 1, 2) - 1
    odd = np.arange(1, num_cpgs + 1, 2) - 1
    posns = list(posns) + [-1] * (num_cpgs - len(posns))
    posns = np.array(posns)
    vec[even] = np.sin(posns / w)[even]
    vec[odd] = np.cos(posns / w)[odd]
    return vec


def test_positional_embedding_matches_training():
    starts = np.sort(np.random.default_rng(0).choice(10**8, 300, replace=False))
    ours = type1_positional_embedding(patch_positions(starts, 128))
    for p in range(ours.shape[0]):
        ref = _training_type1_pe(starts[p * 128:(p + 1) * 128], 128)
        np.testing.assert_allclose(ours[p], ref, rtol=1e-6, atol=1e-6)


def test_patchify_fills_nan_and_zero_pads():
    vals = np.array([[np.nan, 0.2, 0.9]], dtype=np.float32)
    out = patchify(vals, 2, 0.5)
    assert out.shape == (1, 2, 2)
    np.testing.assert_array_equal(out[0].ravel(), np.array([0.5, 0.2, 0.9, 0.0], dtype=np.float32))


def test_support_sampling_cohort_mode():
    rng = np.random.default_rng(0)
    s = draw_support(3, 10, 0, 5000, 7, rng)
    assert s.shape == (5000, 7) and s.min() == 0 and s.max() == 9
    assert (s == 3).any()  # with replacement from the whole cohort, target included


def test_support_sampling_panel_mode():
    rng = np.random.default_rng(0)
    s = draw_support(1, 3, 10, 200, 7, rng)
    np.testing.assert_array_equal(s[:, :2], np.broadcast_to([0, 2], (200, 2)))
    panel = s[:, 2:]
    assert panel.min() >= 3 and panel.max() <= 12
    assert all(len(set(row)) == 5 for row in panel)  # no repeats within a slice
    with pytest.raises(ValueError):
        draw_support(0, 2, 3, 10, 7, rng)


def test_impute_chromosome_requires_8_samples():
    model = DCAE_MSLICE(MODEL_CFG).eval()
    starts = np.arange(0, 300 * 10, 10)
    obs = np.random.default_rng(0).random((7, 300)).astype(np.float32)
    with pytest.raises(ValueError, match="at least 8"):
        impute_chromosome(model, obs, starts, spp=1)
    preds = impute_chromosome(model, obs, starts, panel=obs[:1], spp=1)
    assert preds.shape == (7, 300) and np.isfinite(preds).all()


def test_impute_chromosome_shapes_and_seed():
    torch.manual_seed(0)
    model = DCAE_MSLICE(MODEL_CFG).eval()
    starts = np.arange(0, 300 * 10, 10)
    obs = np.random.default_rng(0).random((9, 300)).astype(np.float32)
    obs[obs < 0.7] = np.nan
    a = impute_chromosome(model, obs, starts, spp=2, rng=np.random.default_rng(1))
    b = impute_chromosome(model, obs, starts, spp=2, rng=np.random.default_rng(1))
    assert a.shape == obs.shape and ((a >= 0) & (a <= 1)).all()
    np.testing.assert_array_equal(a, b)


def test_sample_names_and_input_list(tmp_path):
    assert sample_name_from_path("/x/ENCFF000LUN_trimmed_bismark.cov") == "ENCFF000LUN"
    assert sample_name_from_path("liver.cov.gz") == "liver"
    sheet = tmp_path / "s.tsv"
    sheet.write_text("# comment\n/a/ENCFF1_x.cov\nmy_name\t/b/c.cov\n\n")
    assert read_input_list(sheet) == [("ENCFF1", "/a/ENCFF1_x.cov"), ("my_name", "/b/c.cov")]


def test_bedgraph_formatting():
    text = format_bedgraph(bedgraph_prefixes("chr1", np.array([5, 9])), np.array([0.12344, 1.0]))
    assert text == "chr1\t5\t7\t0.1234\nchr1\t9\t11\t1.0000\n"


# ---------------------------------------------------------------- end to end

def _make_bundle(path, chroms, n_cpg, panel_names=()):
    path.mkdir()
    rng = np.random.default_rng(0)
    positions = {c: np.sort(rng.choice(10**6, n_cpg, replace=False)).astype(np.int64) for c in chroms}
    np.savez_compressed(path / "hg38_cpg.npz", **positions)
    extra = []
    if panel_names:
        packed = {"samples": np.array(panel_names)}
        for c in chroms:
            idx = [np.flatnonzero(rng.random(n_cpg) < 0.3).astype(np.uint32) for _ in panel_names]
            packed[f"{c}_ptr"] = np.concatenate([[0], np.cumsum([i.size for i in idx])])
            packed[f"{c}_idx"] = np.concatenate(idx)
            packed[f"{c}_val"] = rng.random(packed[f"{c}_idx"].size).astype(np.float32)
        np.savez_compressed(path / "panel.npz", **packed)
        extra = ["panel.npz"]
    with open(path / "config.yaml", "w") as f:
        yaml.safe_dump({"data": DATA_CFG, "model": MODEL_CFG}, f)
    for c in chroms:
        torch.manual_seed(int(c[3:]))
        torch.save(DCAE_MSLICE(MODEL_CFG).state_dict(), path / f"{c}.pth")
    files = ["hg38_cpg.npz"] + extra + [f"{c}.pth" for c in chroms]
    sha = {f: {"source": "local", "sha256": hashlib.sha256((path / f).read_bytes()).hexdigest()}
           for f in files}
    (path / "manifest.json").write_text(json.dumps({"name": "test", "chromosomes": chroms, "files": sha}))
    return positions


def _write_cov(path, positions, rng, chr_prefix=False, extra_rows=True):
    rows = []
    for chrom, starts in positions.items():
        keep = starts[rng.random(starts.size) < 0.3]
        name = chrom if chr_prefix else chrom[3:]
        for s in keep:
            m, u = rng.integers(0, 10, 2)
            rows.append((name, s, s + 2, 100 * m / max(m + u, 1), m, u))
    if extra_rows:
        rows += [("X", 100, 102, 50.0, 1, 1), ("KI270330.1", 224, 226, 100.0, 1, 0)]
    pd.DataFrame(rows).to_csv(path, sep="\t", header=False, index=False)


def test_end_to_end(tmp_path):
    chroms = ["chr21", "chr22"]
    positions = _make_bundle(tmp_path / "bundle", chroms, 400)
    bundle = Bundle(tmp_path / "bundle")
    bundle.verify()

    rng = np.random.default_rng(1)
    samples = []
    for i in range(8):
        p = tmp_path / f"S{i}_merged.cov"
        _write_cov(p, positions, rng, chr_prefix=(i % 2 == 0))
        samples.append((f"S{i}", str(p)))

    outs = run_cohort(samples, tmp_path / "out", bundle, device="cpu", threads=2)
    assert len(outs) == 8
    assert not list((tmp_path / "out").glob(".aruna_tmp_*"))  # scratch cleaned up

    # Per-chromosome seeding: running chromosomes separately (as different GPUs
    # would) gives exactly the same output as one combined run.
    for chrom in chroms:
        run_cohort(samples, tmp_path / chrom, bundle, device="cpu", threads=1, chromosomes=[chrom])
    for (name, _), out in zip(samples, outs):
        split = "".join(gzip.open(tmp_path / c / out.name, "rt").read() for c in chroms)
        assert gzip.open(out, "rt").read() == split
    for (name, cov), out in zip(samples, outs):
        df = pd.read_csv(out, sep="\t", header=None, names=["chrom", "start", "end", "beta"])
        assert list(df["chrom"].unique()) == chroms
        assert len(df) == 800 and df["beta"].between(0, 1).all()
        assert (df["end"] - df["start"] == 2).all()
        obs = read_bismark_cov(cov, bundle.cpg_positions, chroms)
        measured = np.concatenate([obs[c] for c in chroms])
        m = ~np.isnan(measured)
        np.testing.assert_allclose(df["beta"].to_numpy()[m], measured[m], atol=5e-5)


def test_device_parsing_and_split():
    assert resolve_devices("cpu") == ["cpu"]
    with pytest.raises(ValueError):
        resolve_devices("tpu")
    with pytest.raises(ValueError):
        resolve_devices("cuda:999")
    sizes = {"chr1": 10, "chr2": 9, "chr3": 5, "chr4": 4}
    groups = split_chromosomes(list(sizes), sizes, 2)
    assert sorted(sum(groups, [])) == sorted(sizes)
    assert sorted(sum(sizes[c] for c in g) for g in groups) == [14, 14]
    assert split_chromosomes(["chr1"], sizes, 4) == [["chr1"]]


def test_rejects_one_based_input(tmp_path):
    positions = _make_bundle(tmp_path / "bundle", ["chr21"], 400)
    bundle = Bundle(tmp_path / "bundle")
    shifted = {c: s + 1 for c, s in positions.items()}
    p = tmp_path / "bad.cov"
    _write_cov(p, shifted, np.random.default_rng(0), extra_rows=False)
    with pytest.raises(ValueError, match="0-based"):
        read_bismark_cov(p, bundle.cpg_positions, ["chr21"])


def test_small_cohort_uses_bundled_panel(tmp_path):
    chroms = ["chr21"]
    panel_names = [f"P{i}" for i in range(7)]
    positions = _make_bundle(tmp_path / "bundle", chroms, 400, panel_names)
    bundle = Bundle(tmp_path / "bundle")
    assert bundle.panel_samples == panel_names
    rows = bundle.panel_rows("chr21", ["P3", "P0"])
    assert rows.shape == (2, 400) and np.isnan(rows).any() and not np.isnan(rows).all()

    rng = np.random.default_rng(2)
    samples = []
    for name in ["S0", "P0"]:  # P0 shares a name with a panel sample -> P0 is dropped from the panel
        p = tmp_path / f"{name}_merged.cov"
        _write_cov(p, positions, rng)
        samples.append((name, str(p)))
    outs = run_cohort(samples, tmp_path / "out", bundle, device="cpu", threads=1)
    assert [o.name for o in outs] == ["S0.aruna.bedGraph.gz", "P0.aruna.bedGraph.gz"]
    # 2 cohort + 6 remaining panel samples = 8: enough. One sample alone needs all 7.
    run_cohort(samples[:1], tmp_path / "one", bundle, device="cpu", threads=1)
    with pytest.raises(ValueError, match="at least 8"):
        run_cohort([("P0", samples[1][1])], tmp_path / "bad", bundle, device="cpu", threads=1)


def test_panel_is_on_demand(tmp_path):
    positions = _make_bundle(tmp_path / "bundle", ["chr21"], 400, [f"P{i}" for i in range(7)])
    m = json.loads((tmp_path / "bundle" / "manifest.json").read_text())
    m["files"]["panel.npz"]["on_demand"] = True
    m["panel_samples"] = [f"P{i}" for i in range(7)]
    (tmp_path / "bundle" / "manifest.json").write_text(json.dumps(m))
    (tmp_path / "bundle" / "panel.npz").unlink()
    bundle = Bundle(tmp_path / "bundle")  # loads fine without the panel
    bundle.verify()
    p = tmp_path / "S0_merged.cov"
    _write_cov(p, positions, np.random.default_rng(0))
    with pytest.raises(FileNotFoundError, match="reference panel"):
        run_cohort([("S0", str(p))], tmp_path / "out", bundle, device="cpu", threads=1)
