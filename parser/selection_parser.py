from pipeline.reduction.dimension_reduction import pca_reduction, umap_reduction, tsne_reduction
from pipeline.embeddings.sbert import sbert_model
from pipeline.embeddings.herbert import herbert_model
from pipeline.embeddings.fasttext import fasttext_model
from pipeline.clustering import kmeans_clustering, hierarchical_clustering, hdbscan_clustering

def get_embedding(model, data):
    if model == "herbert":
        return herbert_model(data)
    elif model == "sbert":
        return sbert_model(data)
    elif model == "fasttext":
        return fasttext_model(data)
    else:
        raise ValueError(f"Unknown model: {model}")

def get_dimension_reduction(method, data, n_components, neighbours, min_dist, perplexity, metric):
    if method == "pca":
        return pca_reduction(data, n_components)
    elif method == "umap":
        return umap_reduction(data, n_components, neighbours, min_dist, metric)
    elif method == "tsne":
        return tsne_reduction(data, n_components, perplexity, metric)
    else:
        raise ValueError(f"Unknown reduction method: {method}")


def get_clustering(method, reduced_data, n_clusters, min_cluster_size, metric="euclidean", linkage="ward"):
    if method == "kmeans":
        return kmeans_clustering(reduced_data, n_clusters)
    elif method == "hierarchical":
        return hierarchical_clustering(reduced_data, n_clusters, metric=metric, linkage=linkage)
    elif method == "hdbscan":
        return hdbscan_clustering(reduced_data, min_cluster_size, metric=metric)
    else:
        raise ValueError(f"Unknown clustering method: {method}")
