from sklearn.decomposition import PCA
import umap
from sklearn.manifold import TSNE

def pca_reduction(text, n_components):
    reduction = PCA(n_components=n_components)
    return reduction.fit_transform(text), reduction

def umap_reduction(text, n_components, n_neighbors, min_dist, metric):
    reduction = umap.UMAP(n_components=n_components, n_neighbors=n_neighbors, min_dist=min_dist, metric=metric, random_state=42)
    return reduction.fit_transform(text), reduction

def tsne_reduction(text, n_components, perplexity, metric):
    reduction = TSNE(n_components=n_components, perplexity=perplexity, metric=metric)
    return reduction.fit_transform(text), reduction
