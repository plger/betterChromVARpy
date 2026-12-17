"""betterchromvar: Python port of the main functionalities of betterChromVAR.

Conventions: AnnData-style, i.e. counts are **cells x peaks**; annotations are
**peaks x motifs**; outputs are AnnData objects of **cells x motifs**.
"""
from importlib.metadata import PackageNotFoundError, version as _version

from .background import BcvBackground, compute_backgrounds, get_background_bins, get_expectation
from .deviations import compute_deviations_analytic
from .gc import add_gc_bias
from .pipeline import better_chromvar
from .smoothing import knn_from_embedding, smooth_deviations_knn
from .variability import compute_motif_variability

try:
    __version__ = _version("betterchromvar")
except PackageNotFoundError:  # not installed
    __version__ = "0.1.0"

# aliases mirroring the R function names
betterChromVAR = better_chromvar
addGCBias = add_gc_bias
smoothDeviationsKNN = smooth_deviations_knn
getBackgroundBins = get_background_bins
computeBackgrounds = compute_backgrounds
computeDeviationsAnalytic = compute_deviations_analytic
computeMotifVariability = compute_motif_variability
getExpectation = get_expectation

__all__ = [
    "better_chromvar", "add_gc_bias", "smooth_deviations_knn", "knn_from_embedding",
    "get_background_bins", "compute_backgrounds", "compute_deviations_analytic",
    "compute_motif_variability", "get_expectation", "BcvBackground",
    "betterChromVAR", "addGCBias", "smoothDeviationsKNN", "getBackgroundBins",
    "computeBackgrounds", "computeDeviationsAnalytic", "computeMotifVariability",
    "getExpectation",
]
