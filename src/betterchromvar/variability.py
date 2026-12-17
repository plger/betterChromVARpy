"""Motif variability across cells (port of ``computeMotifVariability``)."""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

from . import _utils as U

__all__ = ["compute_motif_variability"]


def _frame(variability, lower, upper, pval, names):
    return pd.DataFrame({
        "variability": variability,
        "var.lower": lower,
        "var.upper": upper,
        "var.pval": pval,
        "var.adjPval": U.benjamini_hochberg(pval),
    }, index=names)


def _normal(z, conf_int):
    n = z.shape[0]
    df = n - 1
    sd = z.std(axis=0, ddof=1)
    v = sd ** 2
    alpha2 = (1 - conf_int) / 2
    chi = stats.chi2.ppf([1 - alpha2, alpha2], df)
    pval = stats.chi2.sf(df * v, df)
    return sd, np.sqrt(df * v / chi[0]), np.sqrt(df * v / chi[1]), pval


def _bonett(z, conf_int):
    """Kurtosis-adjusted variability (Bonett, CSDA 2006)."""
    nC = z.shape[0]
    sd = z.std(axis=0, ddof=1)
    v = sd ** 2
    zc = z - z.mean(axis=0)
    m2 = (zc ** 2).mean(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        kurt = np.where(m2 == 0, 3.0, (zc ** 4).mean(axis=0) / m2 ** 2)
    z_crit = stats.norm.ppf(1 - (1 - conf_int) / 2)
    se_ln_var = np.sqrt((kurt - (nC - 3) / nC) / (nC - 1))
    c = nC / (nC - z_crit)
    ln_var = np.log(c * np.maximum(v, 1e-16))
    lower = np.exp(0.5 * (ln_var - z_crit * se_ln_var))
    upper = np.exp(0.5 * (ln_var + z_crit * se_ln_var))
    lower[v == 0] = 0
    upper[v == 0] = 0
    pval = stats.norm.sf(ln_var / se_ln_var)
    return sd, lower, upper, pval


def _bootstrap(z, conf_int, n, rng):
    rng = np.random.default_rng(rng)
    bsd = np.empty((z.shape[1], n))
    for i in range(n):
        idx = rng.integers(0, z.shape[0], size=z.shape[0])
        bsd[:, i] = z[idx].std(axis=0, ddof=1)
    a2 = (1 - conf_int) / 2
    lo, hi = np.quantile(bsd, [a2, 1 - a2], axis=1)
    pval = ((bsd <= 1).sum(axis=1) + 1) / (n + 1)
    return z.std(axis=0, ddof=1), lo, hi, pval


def compute_motif_variability(z, conf_int: float = 0.95, n: int = 100,
                              method: str = "bonett", z_layer: str = "z",
                              rng: Optional[int] = None):
    """Variability of each motif across cells, with confidence interval and p-value.

    Parameters
    ----------
    z : (n_cells, n_motifs) array, or AnnData with the z-scores in
        ``layers[z_layer]`` (as produced by :func:`better_chromvar`).
    conf_int : float
        Confidence level (0-1).
    method : {"bonett", "normal", "bootstrap"}
        'normal' assumes normally-distributed z-scores; 'bonett' (default)
        adjusts for kurtosis; 'bootstrap' resamples the cells (``n`` times).

    Returns
    -------
    DataFrame (one row per motif). If ``z`` is an AnnData, the columns are
    instead written to its ``var`` and the AnnData is returned.
    """
    if not 0 < conf_int < 1:
        raise ValueError("`conf_int` should be between 0 and 1.")
    if method not in ("bonett", "normal", "bootstrap"):
        raise ValueError("`method` should be 'bonett', 'normal' or 'bootstrap'.")
    names = None
    adata = None
    if U.is_anndata(z):
        adata = z
        names = adata.var_names
        z = adata.layers[z_layer] if z_layer in adata.layers else adata.X
    elif isinstance(z, pd.DataFrame):
        names = z.columns
    z = np.asarray(U.to_dense(z), dtype=np.float64)
    if method == "bonett":
        res = _bonett(z, conf_int)
    elif method == "normal":
        res = _normal(z, conf_int)
    else:
        res = _bootstrap(z, conf_int, n, rng)
    out = _frame(*res, names=names if names is not None else pd.RangeIndex(z.shape[1]))
    if adata is not None:
        for c in out.columns:
            adata.var[c] = out[c].values
        return adata
    return out
