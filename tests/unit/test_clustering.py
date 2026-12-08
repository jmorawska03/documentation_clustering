import pytest
from sklearn.datasets import make_blobs
from parser.selection_parser import get_clustering

METHOD = [pytest.param("kmeans", 3, 5, "euclidean", "ward"),
          pytest.param("hierarchical", 3, 5, "euclidean", "ward"),
          pytest.param("hierarchical", 4, 5, "cosine", "average"),
          pytest.param("hierarchical", 3, 5, "manhattan", "complete"),
          pytest.param("hdbscan", 3, 5, "euclidean", "ward"),
          pytest.param("hdbscan", 3, 10, "manhattan", "ward")]

LIMITS = [pytest.param("kmeans", 2, 5, "euclidean", "ward"),
          pytest.param("kmeans", 99, 5, "euclidean", "ward"),
          pytest.param("hierarchical", 2, 5, "euclidean", "ward"),
          pytest.param("hierarchical", 99, 5, "euclidean", "ward"),
          pytest.param("hierarchical", 2, 5, "cosine", "single"),
          pytest.param("hierarchical", 99, 5, "manhattan", "complete"),
          pytest.param("hdbscan", 2, 2, "euclidean", "ward"),
          pytest.param("hdbscan", 2, 100, "euclidean", "ward"),
          pytest.param("hdbscan", 2, 2, "manhattan", "ward")]

@pytest.fixture
def reduced_data():
    X, _ = make_blobs(n_samples=100, n_features=5, centers=3, cluster_std=0.5, random_state=42)
    return X

@pytest.mark.parametrize("method, n_clusters, min_cluster_size, metric, linkage", METHOD)
def test_clustering_labels_count(reduced_data, method, n_clusters, min_cluster_size, metric, linkage):
    labels, model = get_clustering(method, reduced_data, n_clusters, min_cluster_size, metric=metric, linkage=linkage)
    assert len(labels) == reduced_data.shape[0]

@pytest.mark.parametrize("method, n_clusters, min_cluster_size, metric, linkage", LIMITS)
def test_clustering_limits(reduced_data, method, n_clusters, min_cluster_size, metric, linkage):
    labels, model = get_clustering(method, reduced_data, n_clusters, min_cluster_size, metric=metric, linkage=linkage)
    assert len(labels) == reduced_data.shape[0]
    assert labels.min() >= -1

