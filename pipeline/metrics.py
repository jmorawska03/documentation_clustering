from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score, normalized_mutual_info_score

def base_metrics(data, labels):
    s_score = silhouette_score(data, labels)
    db_score = davies_bouldin_score(data, labels)
    return s_score, db_score

def true_labels_metrics(y_true, y_pred):
    ari_score = adjusted_rand_score(y_true, y_pred)
    nmi_score = normalized_mutual_info_score(y_true, y_pred)
    return ari_score, nmi_score


