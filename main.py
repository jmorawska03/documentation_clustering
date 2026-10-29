from parser.argument_parser import argument_parser
from data_loader import read_data
from parser.selection_parser import get_embedding, get_dimension_reduction, get_clustering
from embeddings.embedding_loader import load_embedding
from metrics import base_metrics, true_labels_metrics
from pathlib import Path

def main():
    parser = argument_parser()
    data, data_labels = read_data(parser.file)
    file_name = Path(parser.file).name
    embeddings = load_embedding(file_name, parser.model, data, lambda x: get_embedding(parser.model, x))
    if parser.reduction == "tsne":
        labels, clustering_model = get_clustering(parser.clustering, embeddings, parser.n_clusters, parser.min_cluster_size)
        reduction, reduction_info = get_dimension_reduction(parser.reduction, embeddings, parser.n_components, parser.neighbors, parser.min_dist, parser.perplexity, parser.dim_metric)
    else:
        reduction, reduction_info = get_dimension_reduction(parser.reduction, embeddings, parser.n_components, parser.neighbors, parser.min_dist, parser.perplexity, parser.dim_metric)
        labels, clustering_model = get_clustering(parser.clustering, reduction, parser.n_clusters, parser.min_cluster_size)
    base_metrics(embeddings if parser.reduction == "tsne" else reduction, labels)
    if data_labels:
        true_labels_metrics(data_labels, labels)


if __name__ == "__main__":
    main()