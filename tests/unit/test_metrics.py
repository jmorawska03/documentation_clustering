import pytest
from sklearn.datasets import make_blobs
from parser.selection_parser import get_clustering
from pipeline.metrics import base_metrics, true_labels_metrics

METHOD = [pytest.param("kmeans", 3, 5, "euclidean", "ward"),
          pytest.param("hierarchical", 3, 5, "euclidean", "ward"),
          pytest.param("hdbscan", 3, 5, "euclidean", "ward")]

@pytest.fixture
def blobs():
    X, y = make_blobs(n_samples=100, n_features=5, centers=3, cluster_std=0.5, random_state=42)
    return X, [str(label) for label in y]

@pytest.mark.parametrize("method, n_clusters, min_cluster_size, metric, linkage", METHOD)
def test_internal_metrics(blobs, method, n_clusters, min_cluster_size, metric, linkage):
    X, _ = blobs
    labels, model = get_clustering(method, X, n_clusters, min_cluster_size, metric=metric, linkage=linkage)
    s_score, db_score = base_metrics(X, labels)
    assert -1 <= s_score <= 1
    assert db_score >= 0


@pytest.mark.parametrize("method, n_clusters, min_cluster_size, metric, linkage", METHOD)
def test_external_metrics(blobs, method, n_clusters, min_cluster_size, metric, linkage):
    X, y_true = blobs
    labels, model = get_clustering(method, X, n_clusters, min_cluster_size, metric=metric, linkage=linkage)
    ari_score, nmi_score = true_labels_metrics(y_true, labels)
    assert -1 <= ari_score <= 1
    assert nmi_score >= 0
