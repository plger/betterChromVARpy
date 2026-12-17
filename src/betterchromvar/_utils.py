"""Input handling and small helpers shared across modules."""
from __future__ import annotations

import warnings
from typing import Any, Optional, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp

try:  # anndata is a hard dependency, but keep import errors readable
    import anndata as ad
except ImportError as e:  # pragma: no cover
    raise ImportError("betterchromvar requires the `anndata` package.") from e


# ----------------------------------------------------------------------------
# generic matrix helpers
# ----------------------------------------------------------------------------
def is_anndata(x: Any) -> bool:
    return isinstance(x, ad.AnnData)


def to_dense(x) -> np.ndarray:
    """Dense float ndarray from a sparse/dense matrix."""
    if sp.issparse(x):
        return x.toarray()
    return np.asarray(x)


def mm(a, b):
    """``a @ b`` for any mix of sparse/dense operands (dense result unless both
    operands are sparse)."""
    if sp.issparse(a):
        return a @ b
    if sp.issparse(b):
        return np.asarray((b.T @ np.asarray(a).T).T)
    return np.asarray(a) @ np.asarray(b)


def square(x):
    return x.multiply(x).tocsr() if sp.issparse(x) else np.asarray(x) ** 2


def col_sums(x) -> np.ndarray:
    return np.asarray(x.sum(axis=0)).ravel()


def row_sums(x) -> np.ndarray:
    return np.asarray(x.sum(axis=1)).ravel()


def as_counts(x):
    """Counts as float64 CSR (if sparse) or ndarray; cells in rows."""
    if isinstance(x, pd.DataFrame):
        x = x.values
    if sp.issparse(x):
        return x.tocsr().astype(np.float64, copy=False)
    x = np.asarray(x)
    if x.ndim != 2:
        raise ValueError("`counts` must be a 2-dimensional (cells x peaks) matrix.")
    return x.astype(np.float64, copy=False)


def as_annotations(x):
    """Annotation matrix as float64 CSR/ndarray (peaks x motifs)."""
    if sp.issparse(x):
        return x.tocsr().astype(np.float64, copy=False)
    x = np.asarray(x)
    if x.ndim != 2:
        raise ValueError("`annotations` must be a 2-dimensional (peaks x motifs) matrix.")
    return x.astype(np.float64, copy=False)


# ----------------------------------------------------------------------------
# resolving user inputs (AnnData / matrix)
# ----------------------------------------------------------------------------
class CountsInput:
    """Container for what is extracted from the cell-level input."""

    def __init__(self, counts, adata=None, obs_names=None):
        self.counts = counts
        self.adata = adata
        self.obs_names = obs_names

    @property
    def n_cells(self):
        return self.counts.shape[0]

    @property
    def n_peaks(self):
        return self.counts.shape[1]


def resolve_counts(data, layer: Optional[str] = None) -> CountsInput:
    """Extract the (cells x peaks) counts from an AnnData or a (sparse) matrix."""
    if is_anndata(data):
        x = data.X if layer is None else data.layers[layer]
        if x is None:
            raise ValueError("The AnnData has no counts (`X` is None).")
        return CountsInput(as_counts(x), adata=data, obs_names=data.obs_names)
    names = data.index if isinstance(data, pd.DataFrame) else None
    return CountsInput(as_counts(data), adata=None, obs_names=names)


def resolve_peak_vector(arg, adata, key: str, n: int, required: bool = False):
    """A per-peak vector from an explicit argument or from `adata.var[key]`."""
    if arg is None and adata is not None and key in adata.var.columns:
        arg = adata.var[key].values
    if arg is None:
        if required:
            raise ValueError(
                f"`{key}` not provided, and not found in `adata.var['{key}']`. "
                "See add_gc_bias() to add the GC content."
            )
        return None
    arg = np.asarray(arg, dtype=np.float64).ravel()
    if arg.shape[0] != n:
        raise ValueError(f"`{key}` has length {arg.shape[0]}, expected {n} (one value per peak).")
    return arg


def resolve_depth(arg, adata, n_cells: int):
    if arg is None and adata is not None and "depth" in adata.obs.columns \
            and pd.api.types.is_numeric_dtype(adata.obs["depth"]):
        arg = adata.obs["depth"].values
    if arg is None:
        return None
    arg = np.asarray(arg, dtype=np.float64).ravel()
    if arg.shape[0] != n_cells:
        raise ValueError("`depth` should have one value per cell.")
    return arg


def resolve_annotations(annotations, adata=None, n_peaks: Optional[int] = None):
    """Returns ``(matrix, motif_names, motif_df)``.

    Accepted: a (sparse) peaks x motifs matrix, a DataFrame (columns = motifs),
    an AnnData with peaks as observations and motifs as variables, or a string
    key into ``adata.varm`` (a matrix or DataFrame).
    """
    names = None
    motif_df = None
    if isinstance(annotations, str):
        if adata is None or annotations not in adata.varm:
            raise ValueError(f"'{annotations}' not found in `adata.varm`.")
        annotations = adata.varm[annotations]
    if is_anndata(annotations):
        names = list(annotations.var_names)
        motif_df = annotations.var.copy()
        annotations = annotations.X
    elif isinstance(annotations, pd.DataFrame):
        names = list(map(str, annotations.columns))
        annotations = annotations.values
    A = as_annotations(annotations)
    if n_peaks is not None and A.shape[0] != n_peaks:
        raise ValueError(
            f"`annotations` has {A.shape[0]} rows but the counts have {n_peaks} peaks."
        )
    if A.size and (A.max() > 1 or A.min() < 0):
        warnings.warn("`annotations` should be either binary or weights from 0 to 1.")
    if names is None:
        names = [f"motif_{i}" for i in range(A.shape[1])]
    return A, names, motif_df


def resolve_grouping(grouping, adata, n_cells: int):
    """Grouping vector (or None) from an obs key or an array-like."""
    if grouping is None:
        return None
    if isinstance(grouping, str) and adata is not None and grouping in adata.obs.columns:
        grouping = adata.obs[grouping].values
    grouping = np.asarray(grouping)
    if grouping.shape[0] != n_cells:
        raise ValueError("`grouping` should have one value per cell.")
    return grouping


def check_annotation_stats_inputs(expectation):
    if np.any(expectation == 0):
        raise ValueError(
            "Some peaks have an expectation of zero, most likely because they "
            "have zero counts. Please remove them."
        )


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    """BH-adjusted p-values (same as R's p.adjust(method='BH'), NaN-aware)."""
    p = np.asarray(p, dtype=np.float64)
    out = np.full(p.shape, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    n = pv.size
    if n == 0:
        return out
    order = np.argsort(-pv, kind="stable")
    ranks = n - np.arange(n)
    adj = np.minimum.accumulate(pv[order] * n / ranks)
    res = np.empty(n)
    res[order] = np.minimum(1.0, adj)
    out[ok] = res
    return out
