from sklearn.preprocessing import normalize
import numpy as np
import pytest
from parser.selection_parser import get_dimension_reduction
from pipeline.reduction.dimension_reduction_utils import get_component_limits, get_max_neighbors, get_max_perplexity

METHOD = [pytest.param("pca", 2, None, None, None, None),
          pytest.param("pca", 5, None, None, None, None),
          pytest.param("umap", 2, 15, 0.1, None, "cosine"),
          pytest.param("umap", 3, 30, 0.5, None, "euclidean"),
          pytest.param("tsne", 2, None, None, 40, "cosine"),
          pytest.param("tsne", 3, None, None, 60, "euclidean")]

LIMITS = [pytest.param("pca", 100, 200, 100, 5, None, None),
          pytest.param("pca", 200, 10, 10, 5, None, None),
          pytest.param("pca", 3, 10, 3, 3, None, None),
          pytest.param("umap", 102, 200, 50, 5, 101, None),
          pytest.param("umap", 5, 100, 3, 3, 4, None),
          pytest.param("umap", 100, 10, 10, 5, 99, None),
          pytest.param("tsne", 100, 200, 3, 2, None, 99),
          pytest.param("tsne", 50, 100, 3, 2, None, 49),
          pytest.param("tsne", 6, 10, 3, 2, None, 5)]

@pytest.fixture
def embedding_data():
    np.random.seed(42)
    X = np.random.rand(100, 384)
    return normalize(X, norm="l2")


@pytest.mark.parametrize("method, n_components, neighbours, min_dist, perplexity, metric", METHOD)
def test_dimension_reduction_dimensions(embedding_data, method, n_components, neighbours, min_dist, perplexity, metric):
    reduction, reduction_info = get_dimension_reduction(method, embedding_data, n_components, neighbours, min_dist, perplexity, metric)
    assert reduction.shape[0] == embedding_data.shape[0]
    assert reduction.shape[1] == n_components


@pytest.mark.parametrize("reduction_method, n_samples, n_features, max_value, default_value, max_neighbor, max_perplexity", LIMITS)
def test_dimension_reduction_limits(reduction_method, n_samples, n_features, max_value, default_value, max_neighbor, max_perplexity):
    max_components, default_components = get_component_limits(reduction_method, n_samples, n_features)
    max_component_neighbor = get_max_neighbors(reduction_method, n_samples)
    max_component_perplexity = get_max_perplexity(reduction_method, n_samples)
    assert max_components == max_value
    assert default_components == default_value
    assert max_component_neighbor == max_neighbor
    assert max_component_perplexity == max_perplexity


