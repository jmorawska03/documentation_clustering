def get_component_limits(reduction_method, n_samples, n_features):
    if reduction_method == "pca":
        max_components = min(n_samples, n_features)
        default_components = min(5, max_components)
    elif reduction_method == "tsne":
        max_components = 3
        default_components = 2
    else:
        max_components = min(50, n_samples - 2, n_features)
        default_components = min(5, max_components)
    return max_components, default_components

def get_max_neighbors(reduction_method, n_samples):
    if reduction_method != "umap":
        return None
    return n_samples-1

def get_max_perplexity(reduction_method, n_samples):
    if reduction_method != "tsne":
        return None
    return n_samples-1