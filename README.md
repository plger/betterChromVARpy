# betterChromVARpy

This is a python port of the main functionalities of the R package
[betterChromVAR](https://github.com/plger/betterChromVAR): a fast, deterministic,
analytic implementation of chromVAR, which computes motif deviations and z-scores
from (sc)ATAC-seq peak counts). The port includes the main function (as 
`better_chromvar()` ) and its individual steps (including optional ridge 
decorrelation), as well as the optional kNN network smoothing.

This is a fully AI-generated port, tested to produce the same results as the R 
version.

## Installation

```
pip install git+https://github.com/plger/betterChromVARpy
```

## Usage

```python
import anndata as ad
import betterchromvar as bcv

# adata: cells x peaks counts in .X (or a layer); peaks with zero counts removed
adata = bcv.add_gc_bias(adata, "genome.fa")          # writes adata.var["bias"]
# optional: adata.var["flbias"] (fragment-length bias), adata.obs["depth"]

# motif_matches: peaks x motifs sparse matrix / DataFrame / AnnData(peaks x motifs)
# / key of adata.varm. Binary or graded (0-1).
dev = bcv.better_chromvar(adata, motif_matches, grouping="sample_celltype", ridge=None)
dev          # AnnData cells x motifs: X = deviations, layers["z"] = z-scores,
             # var: N, Neff, attenuation, total, variability, etc.
```

Or the step by step version (equivalent to the wrapper):

```python
bg = bcv.get_background_bins(adata)               # bias bins and bin-to-bin probabilities
bg = bcv.compute_backgrounds(adata, bg)           # per-cell background mean/variance
dev = bcv.compute_deviations_analytic(adata, bg, motif_matches)
```

GPL-3.0, like the R package.
