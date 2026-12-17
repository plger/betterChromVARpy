"""Bias bins, bin-to-bin background probabilities and per-cell backgrounds.

Port of ``getExpectation``, ``getBackgroundBins`` and ``computeBackgrounds``.
Matrices are cells x peaks (AnnData convention); the R package uses peaks x
cells, so what is ``E`` (bins x samples) in R is (cells x bins) here.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field, replace
from typing import Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.linalg import solve_triangular
from scipy.spatial.distance import cdist

from . import _utils as U

__all__ = ["BcvBackground", "get_expectation", "get_background_bins", "compute_backgrounds"]


# ----------------------------------------------------------------------------
# container
# ----------------------------------------------------------------------------
@dataclass
class BcvBackground:
    """Bins and background data (equivalent of R's ``bcvBackground``).

    Attributes
    ----------
    dims : tuple of int
        Number of bins along each bias dimension.
    peak2bin : ndarray of int (n_peaks,)
        0-based bin of each peak.
    bin_density : ndarray of int (n_bins,)
        Number of peaks per bin.
    bin_bin_probs : sparse matrix (n_bins, n_bins)
        Probability with which each *peak* of the column bin is drawn as
        background of the peaks of the row bin.
    E, V : sparse or dense (n_cells, n_bins), optional
        Mean and variance of the counts of the background of each bin, in each
        cell (filled by :func:`compute_backgrounds`).
    expectation : ndarray (n_peaks,), optional
    depth : ndarray (n_cells,), optional
    """

    dims: Tuple[int, ...]
    peak2bin: np.ndarray
    bin_density: np.ndarray
    bin_bin_probs: sp.spmatrix
    E: Optional[object] = None
    V: Optional[object] = None
    expectation: np.ndarray = field(default_factory=lambda: np.zeros(0))
    depth: np.ndarray = field(default_factory=lambda: np.zeros(0))

    # -- dimensions --------------------------------------------------------
    @property
    def n_peaks(self) -> int:
        return len(self.peak2bin)

    @property
    def n_bins(self) -> int:
        return len(self.bin_density)

    @property
    def n_cells(self) -> int:
        return 0 if self.E is None else self.E.shape[0]

    def validate(self):
        if int(np.prod(self.dims)) != self.n_bins:
            raise ValueError("bin dimensions do not match the actual bins.")
        if self.bin_bin_probs.shape != (self.n_bins, self.n_bins):
            raise ValueError("bin_density length must match bin_bin_probs dims.")
        if len(self.expectation) and len(self.expectation) != self.n_peaks:
            raise ValueError("peak2bin and expectation must have the same length.")
        if self.E is not None:
            if self.E.shape[1] != self.n_bins:
                raise ValueError("ncol(E) must match the number of bins.")
            if self.V is not None and self.V.shape != self.E.shape:
                raise ValueError("E and V must have the same dimensions.")
            if len(self.depth) and self.E.shape[0] != len(self.depth):
                raise ValueError("nrow(E) must match length(depth).")

    # -- helpers -----------------------------------------------------------
    def bin2peak(self) -> sp.csr_matrix:
        """Sparse (n_bins x n_peaks) membership matrix."""
        n = self.n_peaks
        return sp.csr_matrix(
            (np.ones(n), (self.peak2bin, np.arange(n))), shape=(self.n_bins, n)
        )

    def __getitem__(self, idx) -> "BcvBackground":
        """Subset the cells (the per-cell background and depth)."""
        out = replace(self)
        if self.E is not None:
            out.E = self.E[idx]
            out.V = self.V[idx] if self.V is not None else None
        if len(self.depth):
            out.depth = np.asarray(self.depth)[idx]
        out.validate()
        return out

    def as_dict(self) -> dict:
        return dict(
            dims=self.dims, peak2bin=self.peak2bin, bin_density=self.bin_density,
            bin_bin_probs=self.bin_bin_probs, E=self.E, V=self.V,
            expectation=self.expectation, depth=self.depth,
        )

    def __repr__(self) -> str:
        s = (f"BcvBackground with {self.n_peaks} peaks, split into "
             f"{'*'.join(map(str, self.dims))} ({self.n_bins}) bins.")
        if self.E is not None:
            s += f"\nBackground data filled for {self.n_cells} cells."
        return s


# ----------------------------------------------------------------------------
# expectation
# ----------------------------------------------------------------------------
def get_expectation(counts, grouping=None, normalize: bool = True, layer: Optional[str] = None) -> np.ndarray:
    """Expected counts of each peak (a glorified column mean).

    Parameters
    ----------
    counts : AnnData or (sparse) matrix, cells x peaks
    grouping : array-like of length n_cells (or an ``obs`` column name), optional
        If given, cells are averaged by group before averaging across groups,
        so that rare groups weigh as much as abundant ones.
    normalize : bool
        Whether to normalise the group profiles to a common depth (median of
        the groups' depths) before averaging across groups (recommended).
    """
    inp = U.resolve_counts(counts, layer)
    X = inp.counts
    grouping = U.resolve_grouping(grouping, inp.adata, X.shape[0])
    if grouping is None or len(pd.unique(grouping)) == 1:
        return U.col_sums(X) / X.shape[0]
    codes, _ = pd.factorize(pd.Series(grouping), sort=True)
    G = codes.max() + 1
    ind = sp.csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))), shape=(G, X.shape[0]))
    agg = U.to_dense(ind @ X)  # groups x peaks
    if normalize:
        cs = agg.sum(axis=1)
        agg = agg / cs[:, None] * np.median(cs)
    return agg.mean(axis=0)


# ----------------------------------------------------------------------------
# bins
# ----------------------------------------------------------------------------
def _dnorm(x, sd):
    return np.exp(-0.5 * (x / sd) ** 2) / (sd * np.sqrt(2 * np.pi))


def _adaptive_kernel(W, D, w, min_count, max_width, peak2bin):
    """Widen the Gaussian kernel of the bins that contain fewer than
    ``min_count`` peaks (in steps of 25%, up to ``max_width`` times ``w``)
    until the kernel-weighted number of peaks reaches ``min_count``."""
    n = np.bincount(peak2bin, minlength=W.shape[0])
    for u in np.nonzero((n > 0) & (n < min_count))[0]:
        m = 1.0
        Wu = W[u]
        while (Wu @ n) / Wu[u] < min_count and m < max_width:
            m = min(m * 1.25, max_width)
            Wu = _dnorm(D[u], w * m)
        W[u] = Wu
    return W


def _balance_bin_probs(P: sp.csr_matrix, n, tol, maxit: int = 5000):
    """Sinkhorn-Knopp balancing of the bin-to-bin probabilities, so that each
    bin is both drawn from and drawn as background with a total weight of 1.
    Empty bins are left out."""
    ok = np.nonzero(n > 0)[0]
    Pm = P[ok][:, ok].tocsr()
    tPm = Pm.T.tocsr()
    nn = n[ok].astype(np.float64)
    u = np.ones(len(ok))
    v = np.ones(len(ok))
    converged = False
    failed = False
    err = np.inf
    for _ in range(maxit):
        s = Pm @ (v * nn)
        if not np.all(np.isfinite(1 / s)) or np.any(s <= 0):
            failed = True
            break
        u = 1 / s
        cs = tPm @ (nn * u)
        if not np.all(np.isfinite(1 / cs)) or np.any(cs <= 0):
            failed = True
            break
        err = np.max(np.abs(v * cs - 1))
        if err < tol:
            converged = True
            break
        v = 1 / cs
    if not converged:
        if failed:
            warnings.warn("The balancing of the bin-to-bin probabilities failed; "
                          "they were left unchanged.")
            return P
        warnings.warn(
            f"The bin-to-bin probabilities could not be balanced to the requested "
            f"tolerance in {maxit} iterations (maximum deviation: {err:.2g})."
        )
        u = 1 / (Pm @ (v * nn))
    uu = np.ones(P.shape[0])
    vv = np.ones(P.shape[0])
    uu[ok] = u
    vv[ok] = v
    return (sp.diags(uu) @ P @ sp.diags(vv)).tocsr()


def get_background_bins(
    x,
    bias=None,
    flbias=None,
    w: float = 0.1,
    bs: Union[None, int, Sequence[int]] = None,
    min_count: Optional[float] = 10,
    max_width_factor: float = 4,
    pseudo: float = 0,
    tol: Optional[float] = 1e-3,
    verbose: bool = True,
    layer: Optional[str] = None,
) -> BcvBackground:
    """Compute chromVAR-like bias bins and bin-to-bin background probabilities.

    Parameters
    ----------
    x : AnnData, (sparse) cells x peaks matrix, or 1-D vector of expected counts
        If an AnnData, ``bias`` / ``flbias`` default to ``x.var['bias']`` /
        ``x.var['flbias']``.
    bias : array (n_peaks,)
        Per-peak bias, i.e. GC content (see :func:`add_gc_bias`).
    flbias : array (n_peaks,), optional
        Per-peak fragment-length bias (e.g. log10 median length of fragments
        overlapping the region). If given, 3-dimensional bins are used.
    w : float
        Standard deviation of the Gaussian kernel.
    bs : int or sequence of int
        Number of bins per dimension (enrichment, GC and, if used, fragment
        length). Defaults to 50 (x50) without ``flbias`` and (30, 30, 6) with.
    min_count : float or None
        Minimum number of peaks the background of a bin should draw from; the
        kernel width of sparser bins is increased (up to ``max_width_factor``
        times ``w``) until it is reached. ``None``/0 reproduces the traditional
        chromVAR sampling.
    pseudo : float
        Optional pseudocount (not needed with standard workflows).
    tol : float or None
        Tolerance of the balancing of the bin-to-bin probabilities; ``None``
        disables it.
    """
    adata = None
    if U.is_anndata(x):
        adata = x
        x = U.resolve_counts(x, layer).counts
    if isinstance(x, pd.DataFrame):
        x = x.values
    if sp.issparse(x) or (isinstance(x, np.ndarray) and x.ndim == 2):
        expectation = U.col_sums(x) / x.shape[0]
    else:
        expectation = np.asarray(x, dtype=np.float64).ravel()
    n = len(expectation)
    bias = U.resolve_peak_vector(bias, adata, "bias", n, required=True)
    flbias = U.resolve_peak_vector(flbias, adata, "flbias", n)
    if np.any(expectation == 0):
        raise ValueError("Some peaks have zero counts; please remove them.")

    if flbias is not None:
        bs = (30, 30, 6) if bs is None else bs
        bs = np.atleast_1d(bs)
        if len(bs) != 3:
            raise ValueError("`bs` should have length 3 when `flbias` is used.")
    else:
        bs = 50 if bs is None else bs
        bs = np.atleast_1d(bs)
        if len(bs) == 1:
            bs = np.repeat(bs, 2)
        if len(bs) != 2:
            raise ValueError("`bs` should have length 1 or 2 when `flbias` is not used.")
    bs = tuple(int(b) for b in bs)
    if min(bs) < 1:
        raise ValueError("`bs` should be positive.")
    if tol is not None and not tol > 0:
        raise ValueError("`tol` should be a positive number or None.")
    if verbose:
        print(f"Creating {'*'.join(map(str, bs))}={int(np.prod(bs))} bias bins "
              "and computing their sampling distances")

    # Mahalanobis transformation (whitening, without centering)
    cols = [np.log10(expectation + pseudo), bias]
    if flbias is not None:
        cols.append(flbias)
    norm_mat = np.column_stack(cols)
    cv = np.atleast_2d(np.cov(norm_mat, rowvar=False))
    cv = cv + np.eye(cv.shape[0]) * (pseudo / 1000)
    L = np.linalg.cholesky(cv)
    trans = solve_triangular(L, norm_mat.T, lower=True).T

    mn = trans.min(axis=0)
    mx = trans.max(axis=0)
    rng = mx - mn
    idx = []
    for d in range(trans.shape[1]):
        if rng[d] > 0:
            i = np.rint((trans[:, d] - mn[d]) / rng[d] * (bs[d] - 1)).astype(np.int64)
        else:
            i = np.zeros(n, dtype=np.int64)
        idx.append(np.clip(i, 0, bs[d] - 1))
    # linearised, first dimension varying fastest (as in R's expand.grid)
    peak2bin = idx[0] + idx[1] * bs[0]
    if len(bs) == 3:
        peak2bin = peak2bin + idx[2] * (bs[0] * bs[1])
    nbins = int(np.prod(bs))
    bin_density = np.bincount(peak2bin, minlength=nbins).astype(np.int64)

    # bin centres, for the distance calculations
    grids = [np.linspace(mn[d], mx[d], bs[d]) for d in range(len(bs))]
    mesh = np.meshgrid(*grids, indexing="ij")
    bin_data = np.column_stack([m.ravel(order="F") for m in mesh])
    D = cdist(bin_data, bin_data)
    W = _dnorm(D, w)

    if min_count is not None and min_count > 0:
        if not max_width_factor >= 1:
            raise ValueError("`max_width_factor` should be >= 1.")
        W = _adaptive_kernel(W, D, w, min_count, max_width_factor, peak2bin)
    del D

    normalizer = W @ bin_density
    normalizer[normalizer < 1e-9] = 1.0
    probs = W / normalizer[:, None]
    probs[probs < 1e-6] = 0
    probs = sp.csr_matrix(probs)
    if tol is not None:
        probs = _balance_bin_probs(probs, bin_density, tol)

    return BcvBackground(
        dims=bs, peak2bin=peak2bin.astype(np.int64), bin_density=bin_density,
        bin_bin_probs=probs,
    )


# ----------------------------------------------------------------------------
# per-cell backgrounds
# ----------------------------------------------------------------------------
def compute_backgrounds(
    counts,
    bins: BcvBackground,
    grouping=None,
    expectation: Optional[np.ndarray] = None,
    depth: Optional[np.ndarray] = None,
    verbose: bool = False,
    layer: Optional[str] = None,
) -> BcvBackground:
    """Compute the mean and variance of the background of each bin, in each cell.

    Parameters
    ----------
    counts : AnnData or (sparse) cells x peaks matrix
    bins : BcvBackground
        As produced by :func:`get_background_bins`.
    grouping : array-like or ``obs`` column name, optional
        Used to compute the expectation (see :func:`get_expectation`).
    expectation : array (n_peaks,), optional
        Expected counts. Defaults to ``bins.expectation`` if filled, else to the
        (grouped) mean counts.
    depth : array (n_cells,), optional
        Defaults to ``bins.depth``, then ``adata.obs['depth']``, then the total
        counts of each cell.

    Returns
    -------
    A new :class:`BcvBackground` with ``E``, ``V``, ``expectation`` and
    ``depth`` filled, for use with :func:`compute_deviations_analytic`.
    """
    inp = U.resolve_counts(counts, layer)
    X = inp.counts
    n_cells, n_peaks = X.shape
    if len(bins.peak2bin) != n_peaks:
        raise ValueError("The number of peaks in the `bins` object does not match "
                         "the columns of the counts.")
    if expectation is not None and len(expectation) != n_peaks:
        raise ValueError("`expectation` should have one value per peak.")
    if len(bins.depth):
        depth = bins.depth
    elif depth is None:
        depth = U.resolve_depth(None, inp.adata, n_cells)
        if depth is None:
            depth = U.row_sums(X)
    depth = np.asarray(depth, dtype=np.float64)

    if expectation is None:
        if len(bins.expectation) == n_peaks:
            if verbose:
                print("Using pre-computed expectation")
            expectation = bins.expectation
        else:
            grouping = U.resolve_grouping(grouping, inp.adata, n_cells)
            expectation = get_expectation(X, grouping)
    expectation = np.asarray(expectation, dtype=np.float64)
    U.check_annotation_stats_inputs(expectation)

    b2p = bins.bin2peak().T.tocsr()          # peaks x bins
    P = bins.bin_bin_probs
    bin_counts = U.mm(X, b2p)                 # cells x bins
    E = U.mm(bin_counts, P.T)
    V = U.mm(U.mm(U.square(X), b2p), P.T)
    if sp.issparse(V):
        V = (V - E.multiply(E)).tocsr()
        V.data[V.data < 0] = 0
        V.eliminate_zeros()
    else:
        V = np.maximum(V - E ** 2, 0)

    out = replace(bins, E=E, V=V, expectation=expectation, depth=depth)
    out.validate()
    return out
