from sklearn.metrics import silhouette_score
from sklearn.metrics import davies_bouldin_score
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics import normalized_mutual_info_score

def base_metrics(data, labels):
    s_score = silhouette_score(data, labels)
    print(f"Silhouette score: {s_score:.4f}")
    db_score = davies_bouldin_score(data, labels)
    print(f"Davies Bouldin score: {db_score:.4f}")

def true_labels_metrics(y_true, y_pred):
    ari_score = adjusted_rand_score(y_true, y_pred)
    print(f"ARI score: {ari_score:.4f}")
    nmi_score = normalized_mutual_info_score(y_true, y_pred)
    print(f"NMI score: {nmi_score:.4f}")


