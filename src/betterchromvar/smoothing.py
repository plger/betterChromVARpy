"""Adaptive kNN smoothing of single-cell motif deviations
(port of ``smoothDeviationsKNN``)."""
from __future__ import annotations

from typing import Optional, Union

import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import _utils as U

__all__ = ["smooth_deviations_knn", "knn_from_embedding"]


def knn_from_embedding(emb, k: int = 50) -> np.ndarray:
    """Convenience: indices (n_cells x k, 0-based, nearest first, self excluded)
    of the k nearest neighbours in an embedding (uses scipy's cKDTree).

    The embedding should be independent of the motif deviations, e.g. an LSI
    or PCA of the peak counts.
    """
    from scipy.spatial import cKDTree

    emb = np.asarray(emb, dtype=np.float64)
    n = emb.shape[0]
    if k >= n:
        raise ValueError("`k` should be smaller than the number of cells.")
    _, idx = cKDTree(emb).query(emb, k=k + 1)
    out = np.empty((n, k), dtype=np.int64)
    for i in range(n):  # drop the cell itself (not necessarily first with ties)
        r = idx[i]
        r = r[r != i]
        out[i] = r[:k]
    return out


def _knn_to_graph(knn, n_cells: int, k: Optional[int]):
    """Binary cells x cells sparse matrix W (W[i, j]=1 if j is a neighbour of
    i; self-neighbours are ignored) and the number of neighbours used."""
    if isinstance(knn, dict):
        knn = knn["index"]
    if sp.issparse(knn):
        if knn.shape != (n_cells, n_cells):
            raise ValueError("A sparse `knn` should be a cells x cells matrix.")
        if k is not None:
            raise ValueError("`k` cannot be used with a sparse `knn` graph "
                             "(all of its neighbours are used).")
        W = (abs(knn.tocsr()) > 0).astype(np.float64)
        W = (W - sp.diags(W.diagonal())).tocsr()   # a cell is not its own neighbour
        W.eliminate_zeros()
        return W
    knn = np.asarray(knn)
    if knn.ndim != 2 or knn.shape[0] != n_cells or not np.issubdtype(knn.dtype, np.number):
        raise ValueError(
            "`knn` should be a (cells x neighbours) array of 0-based indices "
            "(or a dict with an 'index' entry, or a sparse neighbour graph)."
        )
    if np.isnan(knn.astype(float)).any() or knn.min() < 0 or knn.max() >= n_cells:
        raise ValueError("Invalid neighbour indices in `knn` (expected 0-based).")
    if k is None:
        k = min(50, knn.shape[1])
    if k < 1 or k > knn.shape[1]:
        raise ValueError("`k` should be a single number, not greater than the "
                         "number of neighbours in `knn`.")
    knn = knn[:, :k].astype(np.int64)
    i = np.repeat(np.arange(n_cells), k)
    j = knn.ravel()
    keep = i != j
    return sp.csr_matrix((np.ones(keep.sum()), (i[keep], j[keep])), shape=(n_cells, n_cells))


def _check_kappa(kappa, n: int) -> np.ndarray:
    if isinstance(kappa, pd.DataFrame):
        kappa = kappa["kappa"].values
    kappa = np.atleast_1d(np.asarray(kappa, dtype=np.float64))
    if kappa.ndim != 1 or len(kappa) not in (1, n) or np.isnan(kappa).any() or (kappa <= 0).any():
        raise ValueError("`kappa` should be a positive number, or a vector of positive "
                         "numbers with one value per motif.")
    return np.repeat(kappa, n) if len(kappa) == 1 else kappa


def _smooth_block(d, z, W, k, kappa, tau_scale, niter: int = 3):
    """Smoothing of a block of motifs; d, z: cells x motifs (see R source for
    the derivation)."""
    # noise variance of each deviation, on the scale of the deviations
    with np.errstate(divide="ignore", invalid="ignore"):
        s2 = (d / z) ** 2
    bad = ~np.isfinite(s2) | (s2 <= 0) | ~np.isfinite(d)
    s2[bad] = np.nan
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(s2, axis=0)
    med[~np.isfinite(med)] = 1.0
    s2 = np.where(np.isnan(s2), med[None, :], s2) * kappa[None, :]
    d = np.where(np.isfinite(d), d, 0.0)

    # precision-weighted mean of the neighbours, and its sampling variance
    prec = 1.0 / s2
    sp_ = W @ prec
    nb = sp_ > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        mu = (W @ (d * prec)) / sp_
        v = 1.0 / sp_
    mu = np.where(nb, mu, d)
    v = np.where(nb, v, np.inf)

    # tau2: variance of the true activity of a cell around its neighbours'
    # mean (method of moments, iteratively re-weighted)
    res2 = (d - mu) ** 2 - s2 - v
    res2 = np.where(nb, res2, 0.0)
    tau2 = np.zeros(d.shape[1])
    for _ in range(niter):
        w = 1.0 / (s2 + v + tau2[None, :]) ** 2
        tau2 = np.maximum(0.0, (w * res2).sum(axis=0) / w.sum(axis=0) / (1 + 1 / k))
    tau2 = tau2 * tau_scale

    with np.errstate(invalid="ignore"):
        lam = (tau2[None, :] + v) / (tau2[None, :] + v + s2)
    lam = np.where(nb, lam, 1.0)
    est = mu + lam * (d - mu)
    vnull = lam ** 2 * s2 + (1 - lam) ** 2 * np.where(nb, v, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        zout = est / np.sqrt(vnull)
    return dict(est=est, z=zout, lambda_=lam, tau2=tau2)


def smooth_deviations_knn(
    dev,
    knn=None,
    k: Optional[int] = None,
    kappa=1,
    tau_scale: float = 3,
    use_rep: Optional[str] = None,
    ret_weights: bool = False,
    block_size: int = 250,
    deviations_layer: Optional[str] = None,
    z_layer: str = "z",
    copy: bool = False,
    verbose: bool = False,
):
    """Adaptive smoothing of single-cell motif deviations across nearest neighbours.

    The deviation of each cell is shrunk towards the (precision-weighted) mean
    deviation of its ``k`` nearest neighbours, the weight kept on the cell's
    own value being ``(tau2 + v) / (tau2 + v + s2)``, where ``s2`` is the noise
    variance of the cell's own deviation (``deviations/z``, times ``kappa``),
    ``v`` the sampling variance of the neighbours' mean and ``tau2`` the
    motif-specific biological variance of the cells around the mean of their
    neighbourhood (estimated across cells, method of moments). Informative cells
    and motifs that truly vary between neighbouring cells are smoothed less.

    Parameters
    ----------
    dev : AnnData (cells x motifs)
        As produced by :func:`better_chromvar` /
        :func:`compute_deviations_analytic`: deviations in ``X`` (or
        ``layers[deviations_layer]``) and z-scores in ``layers[z_layer]``.
    knn : array, dict, sparse matrix, optional
        Neighbours of each cell: an (n_cells x n_neighbours) integer array of
        **0-based** indices ordered by distance (e.g. from
        :func:`knn_from_embedding` or ``sklearn``/``pynndescent``), a dict with an
        ``'index'`` entry, or a sparse cells x cells graph (e.g. scanpy's
        ``adata.obsp['distances']``; all stored entries are neighbours). The
        cell itself is ignored if present. Should be computed from an
        embedding that is independent of the motif deviations (e.g. of the
        peak counts). If None, it is computed from ``dev.obsm[use_rep]``.
    k : int, optional
        Number of neighbours to use (default ``min(50, knn.shape[1])``).
    kappa : float or array (one per motif), or DataFrame with a 'kappa' column
        Multiplier of the analytic noise variance, for calibration (default 1,
        i.e. none).
    tau_scale : float
        Multiplier of the estimated biological variance; larger = less smoothing.
    use_rep : str, optional
        Key of ``dev.obsm`` holding an embedding, used if ``knn`` is None.
    ret_weights : bool
        Also return, in ``layers['own_weight']``, the weight given to each
        cell's own value.
    copy : bool
        If True, work on (and return) a copy of ``dev``; otherwise ``dev`` is
        modified in place (and also returned).

    Returns
    -------
    AnnData with additional layers ``'smoothed'`` (smoothed deviations),
    ``'smoothed_z'`` (their z-scores under the null of no deviation, using the
    calibrated noise variance), optionally ``'own_weight'``, and
    ``var['tau2']``.
    """
    if not U.is_anndata(dev):
        raise TypeError("`dev` should be an AnnData, as produced by better_chromvar().")
    if z_layer not in dev.layers:
        raise ValueError(f"`dev` should have z-scores in `layers['{z_layer}']`.")
    if not tau_scale >= 0:
        raise ValueError("`tau_scale` should be non-negative.")
    if copy:
        dev = dev.copy()
    n_cells, n_motifs = dev.shape
    kappa = _check_kappa(kappa, n_motifs)

    if knn is None:
        if use_rep is None:
            raise ValueError("Provide `knn`, or `use_rep` (a key of `dev.obsm`).")
        knn = knn_from_embedding(dev.obsm[use_rep], k=50 if k is None else k)
    W = _knn_to_graph(knn, n_cells, k)
    k_eff = float(np.asarray(W.sum(axis=1)).mean())
    if k_eff == 0:
        raise ValueError("No neighbours found.")

    D = dev.X if deviations_layer is None else dev.layers[deviations_layer]
    D = U.to_dense(D).astype(np.float64, copy=False)
    Z = U.to_dense(dev.layers[z_layer]).astype(np.float64, copy=False)
    est = np.full(D.shape, np.nan)
    zout = np.full(D.shape, np.nan)
    lam = np.full(D.shape, np.nan) if ret_weights else None
    tau2 = np.zeros(n_motifs)
    for b, start in enumerate(range(0, n_motifs, block_size)):
        sl = slice(start, min(start + block_size, n_motifs))
        if verbose:
            print(f"Smoothing motifs, block {b + 1}/{int(np.ceil(n_motifs / block_size))}")
        r = _smooth_block(D[:, sl].copy(), Z[:, sl], W, k_eff, kappa[sl], tau_scale)
        est[:, sl] = r["est"]
        zout[:, sl] = r["z"]
        if ret_weights:
            lam[:, sl] = r["lambda_"]
        tau2[sl] = r["tau2"]
    dev.layers["smoothed"] = est
    dev.layers["smoothed_z"] = zout
    if ret_weights:
        dev.layers["own_weight"] = lam
    dev.var["tau2"] = tau2
    return dev
