from dimension_reduction import pca_reduction, umap_reduction, tsne_reduction
from embeddings.sbert import sbert_model
from embeddings.herbert import herbert_model
from embeddings.fasttext import fasttext_model

def get_embedding(model, data):
    if model == "herbert":
        return herbert_model(data)
    elif model == "sbert":
        return sbert_model(data)
    elif model == "fasttext":
        return fasttext_model(data)
    else:
        raise ValueError(f"Unknown model: {model}")

def get_dimension_reduction(method, data, n_components, neighbours, min_dist, perplexity):
    if method == "pca":
        return pca_reduction(data, n_components)
    elif method == "umap":
        return umap_reduction(data, n_components, neighbours, min_dist)
    elif method == "tsne":
        return tsne_reduction(data, n_components, perplexity)
    else:
        raise ValueError(f"Unknown method: {method}")