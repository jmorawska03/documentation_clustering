import pytest
from parser.selection_parser import get_embedding, get_dimension_reduction, get_clustering
from pipeline.metrics import base_metrics, true_labels_metrics

DATA = ["organ publiczny zgłaszanie informacji o naruszeniach prawa",
        "obywatel zgłaszanie informacji o naruszeniach prawa w określonych przypadkach",
        "podmiot prawny, Rzecznik Praw Obywatelskich, organ publiczny mogą przyjmować zgłoszenia dokonane anonimowo",
        "Rzecznik Praw Obywatelskich wykonywanie zadań związanych ze zgłaszaniem informacji o naruszeniach prawa",
        "obywatel ujawnianie publiczne informacji o naruszeniach prawa w określonych przypadkach",
        "organ publiczny zapewnienie bezpieczeństwa danych osobowych sygnalistów w przypadku zgłaszania informacji o naruszeniach prawa",
        "organ publiczny zapewnienie poufności danych osobowych sygnalistów w przypadku zgłaszania informacji o naruszeniach prawa",
        "przepis na puszystą szarlotkę z jabłkami, cynamonem i kruszonką",
        "jak upiec idealny sernik krakowski w nagrzanym piekarniku",
        "składniki na biszkopt: mąka pszenna, jajka, cukier puder oraz proszek do pieczenia",
        "domowe ciasto drożdżowe ze śliwkami wymaga wyrośnięcia w ciepłym miejscu"]

REFERENCE_LABELS = ["obowiązek", "obowiązek", "prawo", "obowiązek", "obowiązek", "obowiązek", "obowiązek", "kuchnia", "kuchnia", "kuchnia", "kuchnia"]
MODELS = [pytest.param("fasttext"), pytest.param("herbert"), pytest.param("sbert")]
METHOD = [pytest.param("pca", True, 2, None, None, None, None),
          pytest.param("umap", True, 3, 30, 0.5, None, "euclidean"),
          pytest.param("tsne", False, 2, None, None, 5, "cosine")]
ALGORITHM = [pytest.param("kmeans", 2, None, None, None),
          pytest.param("hierarchical", 3, None, "cosine", "average"),
          pytest.param("hdbscan", None, 2, "euclidean", None)]

@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("method, reduce_before, n_components, neighbours, min_dist, perplexity, reduction_metric", METHOD)
@pytest.mark.parametrize("algorithm, n_clusters, min_cluster_size, clustering_metric, linkage", ALGORITHM)
@pytest.mark.parametrize("references", [True, False])
def test_pipeline(model, method, reduce_before, n_components, neighbours, min_dist, perplexity, reduction_metric, algorithm, n_clusters, min_cluster_size, clustering_metric, linkage, references):
    n_samlpes = len(DATA)
    y_true = REFERENCE_LABELS if references else None
    embeddings = get_embedding(model, DATA)
    assert embeddings.shape[0] == n_samlpes

    if reduce_before:
        reduction, reduced_info = get_dimension_reduction(method, embeddings,  n_components, neighbours, min_dist, perplexity, reduction_metric)
        assert reduction.shape == (n_samlpes, n_components)
        labels, clustering_model = get_clustering(algorithm, reduction, n_clusters, min_cluster_size, clustering_metric, linkage)
    else:
        labels, clustering_model = get_clustering(algorithm, embeddings, n_clusters, min_cluster_size, clustering_metric, linkage)
        reduction, reduced_info = get_dimension_reduction(method, embeddings, n_components, neighbours, min_dist, perplexity, reduction_metric)
        assert reduction.shape == (n_samlpes, n_components)

    assert len(labels) == n_samlpes
    unique_labels = set(labels) - {-1}

    if algorithm != "hdbscan":
        assert len(unique_labels) == n_clusters
    else:
        assert len(unique_labels) >= 1

    data_for_metrics = embeddings if method == "tsne" else reduction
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


