import pytest
from io import BytesIO
from pathlib import Path
from parser.selection_parser import get_embedding,get_dimension_reduction,get_clustering
from pipeline.loader.data_loader import read_data
from pipeline.metrics import base_metrics, true_labels_metrics

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
DATASETS = [("sygnalisci_obowiazki_zakazy.json", "obligation", "type"),("przepisy_prawne.txt", "Kolumna 1", "Kolumna 2"),]
MODELS = [pytest.param("fasttext"),pytest.param("herbert"),pytest.param("sbert"),]
METHOD = [
    pytest.param("pca", True, 2, None, None, None, None),
    pytest.param("umap", True, 3, 5, 0.5, None, "euclidean"),
    pytest.param("tsne", False, 2, None, None, 5, "cosine"),
]
ALGORITHM = [
    pytest.param("kmeans", 2, None, None, None),
    pytest.param("hierarchical", 3, None, "cosine", "average"),
    pytest.param("hdbscan", None, 2, "euclidean", None),
]


@pytest.fixture(scope="module", params=DATASETS)
def dataset(request):
    file_name, text_column, label_column = request.param
    path = DATA_DIR / file_name
    file = BytesIO(path.read_bytes())
    file.name = path.name
    df = read_data(file).head(10)
    data = df[text_column].tolist()
    reference_labels = df[label_column].tolist()
    return data, reference_labels


@pytest.fixture(scope="module", params=MODELS)
def embeddings(request, dataset):
    model = request.param
    data, _ = dataset
    return get_embedding(model, data)


@pytest.mark.parametrize("method, reduce_before, n_components, neighbours, min_dist, perplexity, reduction_metric",METHOD)
@pytest.mark.parametrize("algorithm, n_clusters, min_cluster_size,clustering_metric, linkage",ALGORITHM)
@pytest.mark.parametrize("references", [True, False])
def test_pipeline(dataset, embeddings, method, reduce_before,n_components, neighbours, min_dist, perplexity,reduction_metric, algorithm, n_clusters,min_cluster_size, clustering_metric, linkage,references):
    data, reference_labels = dataset
    n_samples = len(data)
    y_true = reference_labels if references else None

    assert embeddings.shape[0] == n_samples

    if reduce_before:
        reduction, reduced_info = get_dimension_reduction(method, embeddings, n_components, neighbours,min_dist, perplexity, reduction_metric)
        assert reduction.shape == (n_samples, n_components)
        labels, clustering_model = get_clustering(algorithm, reduction, n_clusters,min_cluster_size, clustering_metric, linkage)

    else:
        labels, clustering_model = get_clustering(algorithm, embeddings, n_clusters,min_cluster_size, clustering_metric, linkage)
        reduction, reduced_info = get_dimension_reduction(method, embeddings, n_components, neighbours,min_dist, perplexity, reduction_metric)
        assert reduction.shape == (n_samples, n_components)

    assert len(labels) == n_samples
    unique_labels = set(labels) - {-1}

    if algorithm != "hdbscan":
        assert len(unique_labels) == n_clusters
    else:
        assert len(unique_labels) <= n_samples
    data_for_metrics = reduction if reduce_before else embeddings

    if len(unique_labels) > 1:
        s_score, db_score = base_metrics(data_for_metrics, labels)
        assert s_score is not None
        assert db_score is not None
    else:
        with pytest.raises(ValueError):
            base_metrics(data_for_metrics, labels)

    if references:
        ari_score, nmi_score = true_labels_metrics(y_true, labels)
        assert ari_score is not None
        assert nmi_score is not None