from sklearn.cluster import KMeans, AgglomerativeClustering
import hdbscan


def kmeans_clustering(reduced_data, n_clusters):
    clustering = KMeans(n_clusters=n_clusters, random_state=42)
    labels = clustering.fit_predict(reduced_data)
    return labels, clustering


def hierarchical_clustering(reduced_data, n_clusters, metric="euclidean", linkage="ward"):
    clustering = AgglomerativeClustering(n_clusters=n_clusters, metric=metric, linkage=linkage)
    labels = clustering.fit_predict(reduced_data)
    return labels, clustering


def hdbscan_clustering(reduced_data, min_cluster_size, metric="euclidean", min_samples=None):
    clustering = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric=metric,
        gen_min_span_tree=True
    )
    labels = clustering.fit_predict(reduced_data)
    return labels, clustering
