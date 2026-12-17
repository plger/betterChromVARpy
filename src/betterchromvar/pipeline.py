"""The main ``better_chromvar`` wrapper."""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from . import _utils as U
from .background import get_expectation, get_background_bins, compute_backgrounds
from .deviations import (_annotation_stats, _compute_deviations, _package,
                         _stats_frame)
from .ridge import ridge_operator
from .variability import compute_motif_variability

__all__ = ["better_chromvar"]


def better_chromvar(
    data,
    annotations,
    *,
    grouping=None,
    layer: Optional[str] = None,
    bias=None,
    flbias=None,
    depth=None,
    fpc: bool = True,
    ridge=None,
    chunk_size: int = 5000,
    verbose: bool = False,
    return_anndata: bool = True,
    **bin_kwargs,
):
    """Fast, analytic implementation of (and improvement over) chromVAR.

    Wrapper around :func:`get_background_bins`, :func:`compute_backgrounds` and
    :func:`compute_deviations_analytic`. It is entirely deterministic, and
    computes expectations and variances analytically at the level of bias bins
    instead of sampling background peaks.

    Parameters
    ----------
    data : AnnData or (sparse) matrix
        Peak counts, **cells x peaks** (AnnData convention; counts in ``X`` or
        ``layers[layer]``). Regions should have similar widths, and no peak
        should have zero counts. For AnnData, per-peak GC content is read from
        ``var['bias']`` (see :func:`add_gc_bias`), optionally fragment-length
        bias from ``var['flbias']``, and per-cell depth from ``obs['depth']``.
    annotations : (sparse) peaks x motifs matrix, DataFrame, AnnData or str
        Motif matches (binary or weights between 0 and 1). An AnnData is
        expected to have peaks as observations and motifs as variables; a string
        is a key of ``data.varm``.
    grouping : array-like or ``obs`` column name, optional
        Groups of cells (e.g. sample x cell type), used to compute the baseline
        expectation so that rare groups weigh as much as abundant ones.
    bias, flbias, depth : arrays, optional
        Override/replace ``var['bias']``, ``var['flbias']``, ``obs['depth']``
        (required, for ``bias``, when ``data`` is not an AnnData).
    fpc : bool
        Finite-population correction of the null variance (``False``
        reproduces the original chromVAR).
    ridge : float, optional
        Decorrelates motifs that share peaks (smaller = stronger; 1-3
        recommended). Default: no decorrelation.
    chunk_size : int
        Number of cells processed at a time (bounds memory usage; has no
        effect on the results).
    return_anndata : bool
        If False, a dict with 'deviations', 'z', 'total', and 'stats' (a
        DataFrame of per-motif statistics) is returned instead.
    **bin_kwargs
        Passed to :func:`get_background_bins` (``w``, ``bs``, ``min_count``,
        ``max_width_factor``, ``pseudo``, ``tol``).

    Returns
    -------
    AnnData (cells x motifs): ``X`` holds the deviations and ``layers['z']``
    the z-scores; ``obs`` (plus ``obsm``/``obsp``/``uns``) are carried over
    from the input; ``var`` contains the number of motif matches ``N``,
    effective number of peaks ``Neff``, ``attenuation``, ``total`` counts and
    the motif variability (``variability``, ``var.lower``, ``var.upper``,
    ``var.pval``, ``var.adjPval``).

    Examples
    --------
    >>> adata = add_gc_bias(adata, "genome.fa")              # doctest: +SKIP
    >>> dev = better_chromvar(adata, motif_matches)          # doctest: +SKIP
    >>> dev = smooth_deviations_knn(dev, knn)                # doctest: +SKIP
    """
    inp = U.resolve_counts(data, layer)
    X, adata = inp.counts, inp.adata
    n_cells, n_peaks = X.shape
    bias = U.resolve_peak_vector(bias, adata, "bias", n_peaks, required=True)
    flbias = U.resolve_peak_vector(flbias, adata, "flbias", n_peaks)
    depth = U.resolve_depth(depth, adata, n_cells)
    A, motif_names, motif_df = U.resolve_annotations(annotations, adata, n_peaks)
    grouping = U.resolve_grouping(grouping, adata, n_cells)
    if chunk_size < 1:
        raise ValueError("`chunk_size` should be a positive integer.")
    bin_kwargs.setdefault("verbose", verbose)

    if verbose:
        print("Preparing bias bins")
    expectation = get_expectation(X, grouping)
    bg = get_background_bins(expectation, bias=bias, flbias=flbias, **bin_kwargs)

    # what depends only on the annotations is computed once, not for each chunk
    st = _annotation_stats(A, bg, expectation)
    if ridge is not None:
        if verbose:
            print("Computing the overlap between motifs")
        ridge = ridge_operator(A, bg, ridge, expectation=expectation, st=st)

    n_motifs = A.shape[1]
    dev = np.empty((n_cells, n_motifs))
    z = np.empty((n_cells, n_motifs))
    total = np.zeros(n_motifs)
    starts = range(0, n_cells, chunk_size)
    for ci, s in enumerate(starts):
        idx = slice(s, min(s + chunk_size, n_cells))
        if verbose:
            print(f"Computing backgrounds and deviations (chunk {ci + 1}/{len(starts)})")
        Xc = X[idx]
        bgc = compute_backgrounds(Xc, bg, expectation=expectation)
        r = _compute_deviations(Xc, bgc, A, st, depth=None if depth is None else depth[idx],
                                compute=("deviations", "z"), fpc=fpc, ridge=ridge)
        dev[idx], z[idx] = r["deviations"], r["z"]
        total += r["total"]
    res = dict(deviations=dev, z=z, total=total)

    d = _stats_frame(A, bg, expectation, fpc, st, total)
    d = pd.concat([d, compute_motif_variability(z)], axis=1)
    if not return_anndata:
        res["stats"] = d.set_index(pd.Index(motif_names))
        return res
    return _package(dict(deviations=dev, z=z), inp, motif_names, motif_df, d)
