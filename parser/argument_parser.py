import argparse

def argument_parser():
    parser = argparse.ArgumentParser(
        description = "Document clustering",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog = """
        Examples:
        python main.py -file data/sygnalisci_obowiazki_zakazy.txt -model herbert -reduction pca -n_components 30 -clustering kmeans -n_clusters 5
        python main.py -file data/sygnalisci_obowiazki_zakazy.txt -model sbert -reduction umap -n_components 50 -neighbors 15 -min_dist 0.1 -dim_metric euclidean -clustering hdbscan -min_cluster_size 5 
        python main.py -file data/sygnalisci_obowiazki_zakazy.txt -model fasttext -reduction tsne -n_components 2 -perplexity 40 -dim_metric cosine -clustering hierarchical -n_clusters 4
        """
    )

    parser.add_argument(
        "-file",
        required=True,
        type=str,
        metavar="TEXT_FILE",
        help="Path to input text file"
    )
    parser.add_argument(
        "-model",
        required=True,
        type=str,
        choices=["fasttext", "herbert", "sbert"],
        metavar="NLP_MODEL",
        help="NLP model for embeddings: fasttext, herbert or sbert"
    )
    parser.add_argument(
        "-reduction",
        required=True,
        type=str,
        choices=["pca", "umap", "tsne"],
        metavar="DIMENSION_REDUCTION",
        help="Dimension reduction method: pca, umap or tsne"
    )
    parser.add_argument(
        "-n_components",
        required=True,
        type=int,
        metavar="DIMENSION_COMPONENT",
        help="Number of dimensions after reduction"
    )
    parser.add_argument(
        "-neighbors",
        type=int,
        metavar="NEIGHBORS",
        help="Number of neighbors used in UMAP"
    )
    parser.add_argument(
        "-min_dist",
        type=float,
        metavar="MINIMUM_DISTANCE",
        help="Minimum distance between points in UMAP"
    )
    parser.add_argument(
        "-dim_metric",
        type=str,
        choices=["euclidean", "cosine"],
        metavar="DIMENSION_METRIC",
        help="Dimension metric: euclidean or cosine"
    )
    parser.add_argument(
        "-perplexity",
        type=float,
        metavar="PERPLEXITY",
        help="Number of nearest neighbors considered by t-SNE"
    )
    parser.add_argument(
        "-clustering",
        required=True,
        type=str,
        choices=["kmeans", "hierarchical", "hdbscan"],
        metavar="CLUSTERING_METHOD",
        help="Clustering method: kmeans, hierarchical or hdbscan"
    )
    parser.add_argument(
        "-n_clusters",
        type=int,
        metavar="NUM_CLUSTERS",
        help="Number of clusters (required for kmeans and hierarchical)"
    )
    parser.add_argument(
        "-min_cluster_size",
        type=int,
        metavar="MIN_CLUSTER_SIZE",
        help="Minimum cluster size (required for hdbscan)"
    )

    args = parser.parse_args()

    if args.reduction in ("umap", "tsne"):
        if args.dim_metric not in ("euclidean", "cosine"):
            parser.error(f"{args.reduction.upper()} requires -dim_metric (euclidean or cosine).")
    if args.reduction in ("pca", "umap") and args.n_components < 1:
        parser.error("N_components must be greater than 0.")
    elif args.reduction == "tsne" and args.n_components not in (2, 3):
        parser.error("t-SNE n_components must be 2 or 3.")
    if args.reduction == "umap":
        if args.neighbors is None or args.neighbors < 1:
            parser.error("UMAP requires -neighbors.")
        if args.min_dist is None or args.min_dist < 0:
            parser.error("UMAP requires -min_dist.")
    if args.reduction == "tsne" and (args.perplexity is None or args.perplexity < 0):
        parser.error("t-SNE requires -perplexity.")


    if args.clustering in ["kmeans", "hierarchical"]:
        if args.n_clusters is None or args.n_clusters < 2:
            parser.error(f"Algorithm {args.clustering} requires -n_clusters (minimum 2).")
        if args.min_cluster_size is not None:
            parser.error(f"ERROR: Algorithm {args.clustering} does not use the parameter -min_cluster_size.")
    elif args.clustering == "hdbscan":
        if args.min_cluster_size is None or args.min_cluster_size < 2:
            parser.error("Algorithm hdbscan requires -min_cluster_size (minimum 2).")
        if args.n_clusters is not None:
            parser.error("ERROR: Algorithm hdbscan does not use the parameter -n_clusters")

    return args

