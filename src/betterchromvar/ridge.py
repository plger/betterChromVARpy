"""Decorrelation of motifs sharing peaks (ridge deconvolution).

The motif sums of a cell are S = T x, with T the annotation after subtraction
of the background. If the accessibility of the peaks of each motif m changes
by a relative amount beta_m, S is approximately sf * O beta, with
``O = T diag(e) T'`` the overlap between motifs after background subtraction,
weighted by the expected accessibility e of the peaks.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from . import _utils as U
from .background import BcvBackground

__all__ = ["motif_overlap", "ridge_operator"]


def motif_overlap(A, bg: BcvBackground, expectation=None, st=None) -> np.ndarray:
    """Overlap matrix O (motifs x motifs), see module docstring."""
    from .deviations import _fpc_stats, _weighted_crossprod

    if expectation is None:
        expectation = bg.expectation
    if st is None:
        st = _fpc_stats(A, bg)
    b2p = bg.bin2peak()
    Aw = sp.diags(expectation) @ A if sp.issparse(A) else np.asarray(A) * expectation[:, None]
    Q = U.to_dense(b2p @ Aw)
    bin_exp = np.asarray(b2p @ expectation).ravel()
    Qg = Q.T @ st["g"]
    O = _weighted_crossprod(A, expectation) - Qg - Qg.T + st["g"].T @ (bin_exp[:, None] * st["g"])
    return (O + O.T) / 2


def ridge_operator(A, bg: BcvBackground, ridge, expectation=None, st=None):
    """Ridge deconvolution of the motif sums: ``L = (1 + ridge) D (O + ridge D)^-1``
    with ``D = diag(O)``. Returns a dict with ``L``, ``varRatio`` (the factor by
    which the null variance of the motif sums changes) and ``ridge``; or None
    if ``ridge`` is None/inf."""
    if isinstance(ridge, dict) and "L" in ridge:
        return ridge  # already computed
    if ridge is None:
        return None
    if not np.isscalar(ridge) or np.isnan(ridge) or ridge <= 0:
        raise ValueError("`ridge` should be None or a single positive number.")
    if np.isinf(ridge):
        return None
    O = motif_overlap(A, bg, expectation, st=st)
    D = np.diag(O).copy()
    ok = np.nonzero(D > 0)[0]
    m = O.shape[0]
    L = np.eye(m)
    var_ratio = np.ones(m)
    if len(ok):
        Ook = O[np.ix_(ok, ok)]
        Lok = (1 + ridge) * D[ok][:, None] * np.linalg.inv(Ook + np.diag(ridge * D[ok]))
        L[np.ix_(ok, ok)] = Lok
        var_ratio[ok] = ((Lok @ Ook) * Lok).sum(axis=1) / D[ok]
    return dict(L=L, varRatio=var_ratio, ridge=ridge)
