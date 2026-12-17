"""Analytic motif deviations and z-scores (port of ``computeDeviationsAnalytic``)."""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad

from . import _utils as U
from .background import BcvBackground
from .variability import compute_motif_variability

__all__ = ["compute_deviations_analytic"]


# ----------------------------------------------------------------------------
# annotation-level statistics (independent of the cells)
# ----------------------------------------------------------------------------
def _fpc_stats(A, bg: BcvBackground) -> dict:
    """Quantities for the finite-population correction (bins x motifs).

    For motif m the deviation of a cell is S = sum_q c_q x_q, with
    c_q = a_qm - g_b(q),  g_b' = sum_b N_b P_bb',  and the null variance is
    sum_b V_b coef_b with  coef_b = A2_b - 2 g_b N_b + n_b g_b^2.
    """
    nb = bg.bin_density
    b2p = bg.bin2peak()
    N = U.to_dense(b2p @ A)
    A2 = U.to_dense(b2p @ U.square(A))
    g = U.to_dense(bg.bin_bin_probs.T @ N)
    return dict(N=N, A2=A2, g=g, coef=A2 - 2 * g * N + nb[:, None] * g ** 2)


def _annotation_stats(A, bg: BcvBackground, expectation=None) -> dict:
    """Output of `_fpc_stats` plus the global expectation of each motif and of
    its background (used by the ratio correction)."""
    if expectation is None:
        expectation = bg.expectation
    st = _fpc_stats(A, bg)
    st["globalAvg"] = np.asarray(A.T @ expectation).ravel()
    bin_exp = bg.bin2peak() @ expectation
    st["bgExp"] = st["N"].T @ np.asarray(bg.bin_bin_probs @ bin_exp).ravel()
    return st


def _signal_stats(bg: BcvBackground, expectation, st) -> dict:
    bin_exp = bg.bin2peak() @ expectation
    Eb = np.asarray(bg.bin_bin_probs @ bin_exp).ravel()
    return dict(
        Eb=Eb,
        X=(Eb[:, None] * st["N"]).sum(axis=0),
        signal=(Eb[:, None] * (st["A2"] - st["g"] * st["N"])).sum(axis=0),
    )


def _effective_n(A, bg, expectation, fpc=True, st=None):
    """Effective number of peaks of each motif (see the R documentation)."""
    st = st or _fpc_stats(A, bg)
    ss = _signal_stats(bg, expectation, st)
    variance = (ss["Eb"][:, None] * (st["coef"] if fpc else st["N"])).sum(axis=0)
    return st["N"].sum(axis=0) * ss["signal"] ** 2 / (variance * ss["X"])


def _attenuation(A, bg, expectation, st=None):
    """Fraction of the expected signal of the motif's peaks that is not
    absorbed by the expectation (estimated from the same peaks)."""
    st = st or _fpc_stats(A, bg)
    ss = _signal_stats(bg, expectation, st)
    return ss["signal"] / ss["X"]


# ----------------------------------------------------------------------------
# cell-level computations
# ----------------------------------------------------------------------------
def _is_sparse_annotation(A, max_density=0.2) -> bool:
    return sp.issparse(A) and A.nnz / np.prod(A.shape) < max_density


def _row_blocks(n_rows, n_cols, block_cells=2.5e7):
    step = max(1, int(block_cells // max(n_cols, 1)))
    return [np.arange(i, min(i + step, n_rows)) for i in range(0, n_rows, step)]


def _annot_crossprod(A, counts, max_density=0.2, block_cells=2.5e7) -> np.ndarray:
    """Motif sums, counts @ A (cells x motifs), as a dense matrix. Annotations
    that are neither sparse nor sparse enough (e.g. graded matches) are
    processed as dense blocks of peaks to limit memory usage."""
    if (not sp.issparse(A)) or _is_sparse_annotation(A, max_density):
        return U.to_dense(U.mm(counts, A))
    A = A.tocsr()
    C = counts.tocsc() if sp.issparse(counts) else counts
    res = np.zeros((counts.shape[0], A.shape[1]))
    for i in _row_blocks(A.shape[0], A.shape[1], block_cells):
        res += U.to_dense(U.mm(C[:, i], A[i].toarray()))
    return res


def _weighted_crossprod(A, w, max_density=0.2, block_cells=2.5e7) -> np.ndarray:
    """A^T diag(w) A for non-negative weights."""
    if np.any(w < 0):
        raise ValueError("weights should be non-negative")
    sw = np.sqrt(w)
    if not sp.issparse(A):
        Aw = np.asarray(A) * sw[:, None]
        return Aw.T @ Aw
    if _is_sparse_annotation(A, max_density):
        Aw = sp.diags(sw) @ A
        return U.to_dense(Aw.T @ Aw)
    A = A.tocsr()
    res = np.zeros((A.shape[1], A.shape[1]))
    for i in _row_blocks(A.shape[0], A.shape[1], block_cells):
        Ab = A[i].toarray() * sw[i][:, None]
        res += Ab.T @ Ab
    return res


def _fpc_variance(bg, V, st):
    return U.to_dense(U.mm(V, st["coef"]))


def _compute_deviations(counts, bg: BcvBackground, A, st, depth=None,
                        compute=("deviations", "z"), denominator="global",
                        fpc=True, ridge=None, verbose=False) -> dict:
    """Core computation for a (chunk of) cells. Returns dense cells x motifs
    arrays 'deviations' and/or 'z', plus the 'total' of each motif."""
    from .ridge import ridge_operator  # local import (avoids a cycle)

    if depth is None:
        depth = U.row_sums(counts)
    compute = set(compute)
    if "variability" in compute:
        compute.add("z")

    motif_bg_exp = U.to_dense(U.mm(bg.E, st["N"]))
    observed = _annot_crossprod(A, counts)

    # first-order version of chromVAR's normalisation of each background set by
    # its own expected total
    with np.errstate(divide="ignore", invalid="ignore"):
        motif_bg_exp = motif_bg_exp * (st["globalAvg"] / st["bgExp"])[None, :]
    deviations = observed - motif_bg_exp

    if ridge is not None:
        ridge = ridge_operator(A, bg, ridge, st=st)
    if ridge is not None:
        if verbose:
            print("Decorrelating motifs")
        deviations = deviations @ ridge["L"].T

    out = {}
    if "z" in compute:
        if fpc:
            var = _fpc_variance(bg, bg.V, st)
        else:
            var = U.to_dense(U.mm(bg.V, st["N"]))
        if ridge is not None:
            var = var * ridge["varRatio"][None, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            out["z"] = deviations / np.sqrt(np.maximum(0, var))
    if "deviations" in compute:
        with np.errstate(divide="ignore", invalid="ignore"):
            if denominator == "local":
                deviations = deviations / motif_bg_exp
            elif denominator == "global":
                sf = np.asarray(depth, dtype=np.float64) / bg.expectation.sum()
                deviations = deviations / np.outer(sf, st["globalAvg"])
        out["deviations"] = deviations
    out["total"] = observed.sum(axis=0)
    return out


# ----------------------------------------------------------------------------
# output packaging
# ----------------------------------------------------------------------------
def _package(res: dict, inp, motif_names, motif_df, var_stats: pd.DataFrame):
    """Assemble the output AnnData (cells x motifs)."""
    var = var_stats.copy()
    var.index = pd.Index(motif_names, name=None)
    if motif_df is not None:
        extra = motif_df.copy()
        extra.index = var.index
        extra = extra[[c for c in extra.columns if c not in var.columns]]
        var = pd.concat([extra, var], axis=1)
    first = "deviations" if "deviations" in res else "z"
    layers = {"z": res["z"]} if (first == "deviations" and "z" in res) else {}
    a = inp.adata
    if a is not None:
        obs = a.obs.copy()
        out = ad.AnnData(X=res[first], obs=obs, var=var, layers=layers)
        out.obsm = {k: v for k, v in a.obsm.items()}
        out.obsp = {k: v for k, v in a.obsp.items()}
        out.uns = dict(a.uns)
    else:
        obs = pd.DataFrame(index=pd.Index(
            inp.obs_names if inp.obs_names is not None
            else [str(i) for i in range(inp.n_cells)]))
        out = ad.AnnData(X=res[first], obs=obs, var=var, layers=layers)
    out.obs_names = out.obs_names.astype(str)
    return out


def _stats_frame(A, bg, expectation, fpc, st, total) -> pd.DataFrame:
    return pd.DataFrame({
        "N": np.asarray(A.sum(axis=0)).ravel(),
        "Neff": _effective_n(A, bg, expectation, fpc, st=st),
        "attenuation": _attenuation(A, bg, expectation, st=st),
        "total": total,
    })


# ----------------------------------------------------------------------------
# public function
# ----------------------------------------------------------------------------
def compute_deviations_analytic(
    data,
    background: BcvBackground,
    annotations,
    *,
    layer: Optional[str] = None,
    depth=None,
    compute: Sequence[str] = ("deviations", "z", "variability"),
    denominator: str = "global",
    fpc: bool = True,
    ridge=None,
    return_anndata: bool = True,
    verbose: bool = False,
):
    """Analytic motif deviations and z-scores given per-cell backgrounds.

    Parameters
    ----------
    data : AnnData or (sparse) cells x peaks matrix of counts
    background : BcvBackground
        With ``E``/``V`` filled, as produced by :func:`compute_backgrounds`.
    annotations : (sparse) peaks x motifs matrix, DataFrame, AnnData (peaks as
        observations, motifs as variables) or a key of ``data.varm``
        Binary or (graded) values between 0 and 1.
    layer : str, optional
        Layer holding the counts if ``data`` is an AnnData (default ``X``).
    depth : array (n_cells,), optional
        Defaults to ``data.obs['depth']`` if present, else the cells' totals.
    compute : subset of {"deviations", "z", "variability"}
    denominator : {"global", "local", "none"}
        Denominator of the deviations: the global expectation of the motif's
        peaks (original chromVAR; recommended), the cell's background
        expectation, or none.
    fpc : bool
        Finite-population correction of the null variance (``False``
        reproduces the original chromVAR).
    ridge : float, optional
        Positive number enabling the decorrelation of motifs sharing peaks
        (smaller = stronger; 1 to 3 recommended). ``None``/``inf``: disabled.
    return_anndata : bool
        If False, a dict of arrays is returned instead.

    Returns
    -------
    AnnData (cells x motifs) with ``X`` = deviations, ``layers['z']`` = z-scores
    and, in ``var``, the number of matches (``N``), effective number of peaks
    (``Neff``), ``attenuation``, ``total`` and (if requested) the motif
    variability. If ``compute`` excludes deviations, ``X`` holds the z-scores.
    """
    compute = list(compute)
    bad = set(compute) - {"deviations", "z", "variability"}
    if bad:
        raise ValueError(f"Unknown `compute` value(s): {sorted(bad)}")
    if denominator not in ("global", "local", "none"):
        raise ValueError("`denominator` should be 'global', 'local' or 'none'.")
    if not isinstance(background, BcvBackground):
        raise TypeError("`background` should be a BcvBackground object.")
    if background.E is None or len(background.depth) == 0 or len(background.expectation) == 0:
        raise ValueError("Incomplete background; please run compute_backgrounds() first.")

    inp = U.resolve_counts(data, layer)
    X = inp.counts
    if background.n_cells != X.shape[0] or background.n_peaks != X.shape[1]:
        raise ValueError("The `background` object does not match the dimensions of the counts.")
    A, motif_names, motif_df = U.resolve_annotations(annotations, inp.adata, X.shape[1])
    depth = U.resolve_depth(depth, inp.adata, X.shape[0])

    st = _annotation_stats(A, background)
    res = _compute_deviations(X, background, A, st, depth=depth, compute=compute,
                              denominator=denominator, fpc=fpc, ridge=ridge, verbose=verbose)
    if not return_anndata:
        return res
    d = _stats_frame(A, background, background.expectation, fpc, st, res["total"])
    out_res = {k: v for k, v in res.items() if k in ("deviations", "z")}
    if "variability" in compute:
        d = pd.concat([d, compute_motif_variability(res["z"])], axis=1)
    return _package(out_res, inp, motif_names, motif_df, d)
