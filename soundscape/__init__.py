"""soundscape: cluster the sounds of a forest recording by their spectral shape.

Pipeline: audio snippet -> STFT / MFCC frames -> StandardScaler -> PCA ->
agglomerative clustering -> diagnostics (dendrogram, mean MFCC heatmap and
lines, violin plots) -> one audio clip per cluster.
"""
from .pipeline import ClusterResult, SnippetConfig, cluster_snippet, export

__all__ = ["ClusterResult", "SnippetConfig", "cluster_snippet", "export"]
__version__ = "0.1.0"
