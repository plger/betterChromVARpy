"""GC content of genomic regions (port of ``addGCBias``)."""
from __future__ import annotations

import os
import re
from typing import Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd

from . import _utils as U

__all__ = ["add_gc_bias"]

_CHROM_NAMES = ("chrom", "chr", "seqnames", "seqname", "chromosome", "contig")
_START_NAMES = ("start", "chromstart", "chrom_start")
_END_NAMES = ("end", "chromend", "chrom_end", "stop")
_REGION_RE = re.compile(r"^(.+?)[:_\-](\d+)[\-_](\d+)$")


def _read_fasta(path) -> Mapping[str, str]:
    try:
        from pyfaidx import Fasta  # indexed: no need to load the genome
        return Fasta(str(path), as_raw=True)
    except ImportError:
        seqs, name, buf = {}, None, []
        with open(path) as f:
            for line in f:
                if line.startswith(">"):
                    if name is not None:
                        seqs[name] = "".join(buf)
                    name, buf = line[1:].split()[0], []
                else:
                    buf.append(line.strip())
        if name is not None:
            seqs[name] = "".join(buf)
        return seqs


def _gc(seq: str) -> float:
    s = seq.upper()
    gc = s.count("G") + s.count("C")
    acgt = gc + s.count("A") + s.count("T")
    return gc / acgt if acgt else np.nan


def _find(cols, candidates, given):
    if given is not None:
        if given not in cols:
            raise KeyError(f"Column '{given}' not found.")
        return given
    low = {c.lower(): c for c in cols}
    for c in candidates:
        if c in low:
            return low[c]
    return None


def _regions(obj, chrom_col, start_col, end_col):
    """DataFrame-like (chrom, start, end), BED coordinates, from `obj`."""
    if U.is_anndata(obj):
        df, names = obj.var, list(obj.var_names)
    elif isinstance(obj, pd.DataFrame):
        df, names = obj, list(map(str, obj.index))
    else:
        df, names = None, list(map(str, obj))
    if df is not None:
        cc = _find(df.columns, _CHROM_NAMES, chrom_col)
        sc = _find(df.columns, _START_NAMES, start_col)
        ec = _find(df.columns, _END_NAMES, end_col)
        if cc and sc and ec:
            return df[cc].astype(str).values, df[sc].astype(np.int64).values, df[ec].astype(np.int64).values
    chroms, starts, ends = [], [], []
    for n in names:
        m = _REGION_RE.match(n)
        if not m:
            raise ValueError(
                f"Could not determine the coordinates of '{n}': provide columns "
                "chrom/start/end (see `chrom_col`, `start_col`, `end_col`), or names "
                "of the form 'chr:start-end'."
            )
        chroms.append(m.group(1)); starts.append(int(m.group(2))); ends.append(int(m.group(3)))
    return np.array(chroms), np.array(starts), np.array(ends)


def add_gc_bias(
    obj,
    genome,
    *,
    chrom_col: Optional[str] = None,
    start_col: Optional[str] = None,
    end_col: Optional[str] = None,
    one_based: bool = False,
    key: str = "bias",
):
    """Compute the GC content (proportion of G/C among A/C/G/T) of each region.

    Parameters
    ----------
    obj : AnnData, DataFrame, or sequence of region strings
        Regions are read from the columns ``chrom``/``start``/``end`` (or
        similar names, see ``chrom_col`` etc.) of ``adata.var`` / the DataFrame,
        or else parsed from the (var) names, e.g. ``'chr1:1000-1500'`` or
        ``'chr1_1000_1500'``.
    genome : str/path (FASTA), mapping of chromosome name to sequence, or
        ``pyfaidx.Fasta``
        A path to a FASTA file is read with ``pyfaidx`` if installed (indexed,
        low memory), else loaded fully into memory.
    one_based : bool
        If True, coordinates are 1-based and end-inclusive (as in R GRanges /
        UCSC browser); by default BED-like (0-based, end-exclusive).
    key : str
        Name of the column to write (default ``'bias'``, which is what
        :func:`better_chromvar` looks for).

    Returns
    -------
    The same AnnData with ``var[key]`` filled (modified in place); a copy of
    the DataFrame with the new column; or an array for a plain sequence of
    regions.
    """
    if isinstance(genome, (str, os.PathLike)):
        genome = _read_fasta(genome)
    chroms, starts, ends = _regions(obj, chrom_col, start_col, end_col)
    if one_based:
        starts = starts - 1
    gc = np.full(len(chroms), np.nan)
    for i, (c, s, e) in enumerate(zip(chroms, starts, ends)):
        try:
            seq = genome[c]
        except KeyError:
            raise KeyError(f"Chromosome '{c}' not found in the genome.") from None
        gc[i] = _gc(str(seq[int(s):int(e)]))
    if np.isnan(gc).any():
        import warnings
        warnings.warn(f"{int(np.isnan(gc).sum())} region(s) have no A/C/G/T bases; their bias is NaN.")
    if U.is_anndata(obj):
        obj.var[key] = gc
        return obj
    if isinstance(obj, pd.DataFrame):
        obj = obj.copy()
        obj[key] = gc
        return obj
    return gc
