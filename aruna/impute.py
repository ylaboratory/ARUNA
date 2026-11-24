"""
Cohort-mode ARUNA imputation (the setting used for ENCODE RRBS in the paper).

For each target sample and each 128-CpG patch, a slice is built with the target
in row 0 and ``sps - 1`` supporting rows drawn from the input cohort. This is
repeated ``spp`` times with fresh supporting rows, and the row-0 predictions are
averaged. No ground truth or simulated masking is involved: the sparse input is
fed to the model as-is.

This mirrors the paper's inference code:
  * slice sampling  - MSliceCentricDatasetReduced (supporting rows drawn with
                      replacement from all cohort samples, target included)
  * reference panel - MSliceCentricDatasetReducedSpecial (used only when the
                      cohort has fewer than ``sps`` samples)
  * preprocessing   - NaN -> nan_sub, last patch zero-padded, type-1 positional
                      embedding with padded positions set to -1
"""

import logging

import numpy as np
import torch

logger = logging.getLogger(__name__)


def type1_positional_embedding(positions):
    """
    Sinusoidal CpG-position embedding (paper "type1"), vectorised over patches.

    positions : (n_patches, L) int array of CpG starts, -1 for padding.
    Returns (n_patches, L) float32. Even dims use cos, odd dims use sin, with
    frequency w_j = 10000 ** (2 j / L), j = 1..L.
    """
    n_cpg = positions.shape[1]
    w = 10000.0 ** (2.0 * np.arange(1, n_cpg + 1) / n_cpg)
    angles = positions.astype(np.float64) / w
    pe = np.empty_like(angles)
    pe[:, 0::2] = np.cos(angles[:, 0::2])
    pe[:, 1::2] = np.sin(angles[:, 1::2])
    return pe.astype(np.float32)


def patchify(values, num_cpgs, fill_value):
    """
    (n_samples, n_cpg) betas with NaN -> (n_samples, n_patches, num_cpgs).
    NaNs become ``fill_value``; the tail of the last patch is zero-padded.
    """
    n_samples, n_cpg = values.shape
    n_patches = -(-n_cpg // num_cpgs)
    out = np.zeros((n_samples, n_patches * num_cpgs), dtype=np.float32)
    out[:, :n_cpg] = np.where(np.isnan(values), fill_value, values)
    return out.reshape(n_samples, n_patches, num_cpgs)


def patch_positions(cpg_starts, num_cpgs):
    n_patches = -(-cpg_starts.size // num_cpgs)
    pos = np.full(n_patches * num_cpgs, -1, dtype=np.int64)
    pos[: cpg_starts.size] = cpg_starts
    return pos.reshape(n_patches, num_cpgs)


def draw_support(target, n_cohort, n_panel, n_patches, n_support, rng):
    """
    Indices of supporting rows for every patch of one slice repeat,
    shape (n_patches, n_support). Indices >= n_cohort refer to panel samples.

    n_cohort >= n_support + 1: draw with replacement from the whole cohort
                               (target included), as in the paper's ENCODE run.
    otherwise:                 all other cohort samples, then fill the remaining
                               rows from the panel without replacement.
    """
    if n_cohort >= n_support + 1:
        return rng.integers(0, n_cohort, size=(n_patches, n_support))

    others = np.array([i for i in range(n_cohort) if i != target], dtype=np.int64)
    n_fill = n_support - others.size
    if n_panel < n_fill:
        raise ValueError(f"Need {n_fill} reference-panel samples, only {n_panel} available.")
    panel = np.argsort(rng.random((n_patches, n_panel)), axis=1)[:, :n_fill] + n_cohort
    return np.concatenate([np.broadcast_to(others, (n_patches, others.size)), panel], axis=1)


@torch.no_grad()
def impute_chromosome(model, cohort, cpg_starts, *, panel=None, sps=8, spp=5,
                      num_cpgs=128, nan_sub=0.5, batch_size=1024,
                      device="cpu", rng=None):
    """
    Impute one chromosome for every sample in the cohort.

    Parameters
    ----------
    model : DCAE_MSLICE in eval mode, on ``device``
    cohort : (n_samples, n_cpg) float32 betas, NaN = unmeasured
    cpg_starts : (n_cpg,) reference CpG starts for this chromosome
    panel : optional (n_panel, n_cpg) float32 reference samples (support only)

    Returns
    -------
    (n_samples, n_cpg) float32 raw model predictions (not merged with measured values)
    """
    rng = rng if rng is not None else np.random.default_rng()
    n_cohort, n_cpg = cohort.shape
    n_panel = 0 if panel is None else panel.shape[0]
    if n_cohort < sps and n_cohort + n_panel < sps:
        raise ValueError(
            f"ARUNA needs at least {sps} samples per run (got {n_cohort}"
            + (f" + {n_panel} reference-panel samples)." if n_panel else ").")
        )

    rows = cohort if n_panel == 0 else np.concatenate([cohort, panel], axis=0)
    x_all = torch.from_numpy(patchify(rows, num_cpgs, nan_sub)).to(device)
    pe = torch.from_numpy(type1_positional_embedding(patch_positions(cpg_starts, num_cpgs))).to(device)
    n_patches = pe.shape[0]

    preds = np.empty((n_cohort, n_patches, num_cpgs), dtype=np.float32)
    for target in range(n_cohort):
        acc = torch.zeros((n_patches, num_cpgs), device=device)
        for _ in range(spp):
            support = torch.from_numpy(
                draw_support(target, n_cohort, n_panel, n_patches, sps - 1, rng)
            ).to(device)
            for b0 in range(0, n_patches, batch_size):
                b1 = min(b0 + batch_size, n_patches)
                pids = torch.arange(b0, b1, device=device)
                slice_rows = torch.cat(
                    [torch.full((b1 - b0, 1), target, device=device), support[b0:b1]], dim=1
                )
                x = x_all[slice_rows, pids[:, None], :]               # (B, sps, L)
                batch_pe = pe[b0:b1, None, :].expand(-1, sps, -1)      # (B, sps, L)
                out = model(x, batch_pe)                               # (B, 1, sps, L)
                acc[b0:b1] += out[:, 0, 0, :]
        preds[target] = (acc / spp).cpu().numpy()
    return preds.reshape(n_cohort, -1)[:, :n_cpg]
