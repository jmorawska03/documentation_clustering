import streamlit as st
import pandas as pd
from pipeline.loader.data_loader import read_data
from parser.selection_parser import get_embedding, get_dimension_reduction, get_clustering
from pipeline.loader.embedding_loader import load_embedding
from pipeline.metrics import base_metrics, true_labels_metrics
import plotly.express as px
import hashlib
import json

# streamlit run app.py

st.set_page_config(page_title="Grupowanie Dokumentów", layout="wide")
st.title("Silnik Analizy i Grupowania Tekstu")
st.markdown("Narzędzie wspomagające testowanie metod grupowania danych tekstowych krok po kroku.")

st.sidebar.header("Krok 1: Wprowadzanie danych")
uploaded_file = st.sidebar.file_uploader("Wgraj plik z danymi (.json, .txt)", type=["json", "txt"])
st.sidebar.markdown("---")

if uploaded_file is not None:
    try:
        df = read_data(uploaded_file)
    except Exception as e:
        st.error(f"Nie udało się wczytać pliku: {e}")
        st.stop()

    st.subheader("Krok 1: Eksploracja zbioru danych")
    available_fields = df.columns.tolist()
    text_fields = st.multiselect("Wybierz pola wykorzystywane do grupowania", options=available_fields)
    true_label_options = (["Brak etykiet"]
                          + [field for field in available_fields if field not in text_fields])
    label_field = st.selectbox("Wybierz pole z etykietami referencyjnymi (opcjonalnie)", options=true_label_options)

    if not text_fields:
        st.warning("Wybierz przynajmniej jedno pole.")
        st.stop()

    data = df[text_fields].fillna("").astype(str).agg(" ".join, axis=1).tolist()
    data_labels = df[label_field].astype(str).tolist() if label_field != "Brak etykiet" else None

    # Czy zmieniła się konfiguracja danych (nazwa, pola, etykiety referencyjne i sama zawartość)
    config = {
        "file": uploaded_file.name,
        "text_fields": text_fields,
        "label_field": label_field,
        "data": data
    }
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode("utf-8")).hexdigest()
    previous_hash = st.session_state.get("config_hash")

    if previous_hash != config_hash:
        st.session_state["config_hash"] = config_hash
        # Usunięcie wyników poprzedniej analizy
        for key in ("embeddings", "model_name", "reduction", "reduction_method", "clustering_method", "labels", "metrics_available"):
            st.session_state.pop(key, None)
        # Przejście dalej przy pierwszej konfiguracji, każdą kolejną trzeba zatwierdzić
        st.session_state["config_confirmed"] = previous_hash is None

    st.session_state["data"] = data
    st.session_state["data_labels"] = data_labels

    st.write(f"Zidentyfikowano i wyodrębniono **{len(data)}** dokumentów do analizy.")
    df_preview = pd.DataFrame({"Tekst wyodrębniony (Dokument)": data})
    if data_labels is not None:
        df_preview["Etykieta referencyjna"] = data_labels
    st.dataframe(df_preview.head(5), use_container_width=True)
    st.success("Dane załadowane poprawnie! Zbiór jest gotowy do wektoryzacji.")
    st.markdown("---")

else:
    st.info("Czekam na wgranie pliku wejściowego...")
    st.stop()

# Zatwierdzenie zmian w przypadku zmiany konfiguracji danych
if not st.session_state.get("config_confirmed"):
    st.info("Konfiguracja danych uległa zmianie. Poprzednie wyniki zostały wyczyszczone.")
    if st.button("Zatwierdź dane i przejdź do kroku 2"):
        st.session_state["config_confirmed"] = True
        st.rerun()
    else:
        st.stop()



st.sidebar.header("Krok 2: Wektoryzacja tekstu")
model_name = st.sidebar.selectbox("Wybierz model językowy", ["sbert", "herbert", "fasttext"])
run_vectorization = st.sidebar.button("Wektoryzuj dane")

if run_vectorization:
    with st.spinner(f'Trwa wektoryzacja za pomocą modelu {model_name} (może potrwać przy pierwszym uruchomieniu)...'):
        data_to_embed = st.session_state['data']
        file_name = uploaded_file.name
        embeddings = load_embedding(file_name, model_name, data_to_embed, lambda x: get_embedding(model_name, x))
        st.session_state['embeddings'] = embeddings
        st.session_state['model_name'] = model_name

if st.session_state.get('embeddings') is not None:
    st.subheader("Krok 2: Macierz Osadzeń (Embeddings)")
    current_embeddings = st.session_state['embeddings']
    st.write(f"Aktywny model: **{st.session_state['model_name']}**")
    st.success(f"Pomyślnie wygenerowano macierz o wymiarach: {current_embeddings.shape[0]} (dokumenty) x {current_embeddings.shape[1]} (wielowymiarowe cechy).")
    st.markdown("---")
else:
    st.info("Wybierz model w panelu bocznym i uruchom wektoryzację, aby przejść dalej.")
    st.stop()



st.sidebar.header("Krok 3: Redukcja wymiarowości")
reduction_method = st.sidebar.selectbox("Wybierz metodę redukcji", ["umap", "pca", "tsne"])
n_samples, n_features = current_embeddings.shape

if reduction_method == "pca":
    max_components = min(n_samples, n_features)
    default_components = 5
elif reduction_method == "tsne":
    max_components = 3
    default_components = 2
else:
    max_components = min(50, n_samples-2)
    default_components = 5

n_components = st.sidebar.slider("Liczba wymiarów (-n_components)", min_value=2, max_value=max_components, value=default_components, key=f"{reduction_method}_comp")

neighbors = 15
min_dist = 0.1
perplexity = 30.0
metric = "cosine"

if reduction_method == "umap":
    neighbors = st.sidebar.number_input("Liczba sąsiadów (-n_neighbors)", min_value=2, max_value=100, value=15)
    min_dist = st.sidebar.slider("Min. dystans (-min_dist)", min_value=0.0, max_value=1.0, value=0.1, step=0.05)
    metric = st.sidebar.selectbox("Metryka odległości (-metric)", ["cosine", "euclidean", "manhattan"], key="umap_metric")
elif reduction_method == "tsne":
    perplexity = st.sidebar.number_input("Perplexity", min_value=5.0, max_value=50.0, value=30.0, step=1.0)
    metric = st.sidebar.selectbox("Metryka odległości (-metric)", ["cosine", "euclidean", "manhattan"], key="tsne_metric")

run_reduction = st.sidebar.button("Redukuj wymiary")

# Aktualna konfiguracja redukcji
current_reduction_config = (reduction_method, n_components, neighbors, min_dist, perplexity, metric)
# Czy zmieniła się konfiguracja od ostatnio wykonanej redukcji
config_reduction_changed = st.session_state.get("reduction") is not None and st.session_state.get("reduction_config") != current_reduction_config
# Usunięcie wyników poprzedniej analizy
if config_reduction_changed and not run_reduction:
    for key in ("reduction", "reduction_method", "reduction_config", "clustering_method", "clustering_config", "labels", "metrics_available"):
        st.session_state.pop(key, None)
    st.info("Zmieniono parametry redukcji wymiarowości. Uruchom ponownie, aby przejść do kolejnych etapów.")
    st.stop()

if run_reduction:
    with st.spinner(f"Trwa redukcja wymiarów metodą {reduction_method}..."):
        embeddings = st.session_state["embeddings"]
        reduction, reduction_info = get_dimension_reduction(reduction_method, embeddings, n_components, neighbors, min_dist, perplexity, metric)
        st.session_state["reduction"] = reduction
        st.session_state["reduction_method"] = reduction_method
        st.session_state["reduction_config"] = current_reduction_config

if st.session_state.get('reduction') is not None:
    st.subheader("Krok 3: Zredukowana Przestrzeń")
    current_reduction = st.session_state['reduction']
    st.write(f"Zastosowana metoda: **{st.session_state['reduction_method']}**")
    st.success(f"Pomyślnie skompresowano macierz. Nowe wymiary: {current_reduction.shape[0]} (dokumenty) x {current_reduction.shape[1]} (cechy).")
    st.markdown("---")
else:
    st.info("Skonfiguruj parametry w panelu bocznym i uruchom redukcję, aby przejść do klastrowania.")
    st.stop()



st.sidebar.header("Krok 4: Klastrowanie danych")
clustering_method = st.sidebar.selectbox("Wybierz algorytm klastrowania", ["hdbscan", "kmeans", "hierarchical"])

n_clusters = 5
min_cluster_size = 5
clustering_metric = "euclidean"
linkage = "ward"

if clustering_method == "kmeans":
    n_clusters = st.sidebar.number_input("Liczba klastrów (-n_clusters)", min_value=2, max_value=n_samples-1, value=min(5, n_samples-1))
elif clustering_method == "hierarchical":
    n_clusters = st.sidebar.number_input("Liczba klastrów (-n_clusters)", min_value=2, max_value=n_samples-1, value=min(5, n_samples-1))
    clustering_metric = st.sidebar.selectbox("Miara odległości (-metric)", ["euclidean", "cosine", "manhattan"])
    if clustering_metric == "euclidean":
        linkage = st.sidebar.selectbox("Metoda łączenia (-linkage)", ["ward", "average", "complete", "single"])
    else:
        linkage = st.sidebar.selectbox("Metoda łączenia (-linkage)", ["average", "complete", "single"])
elif clustering_method == "hdbscan":
    min_cluster_size = st.sidebar.number_input("Min. wielkość klastra (-min_cluster_size)", min_value=2, value=min(5, n_samples))
    clustering_metric = st.sidebar.selectbox("Miara odległości (-metric)", ["euclidean", "manhattan"])

run_clustering = st.sidebar.button("Uruchom Klastrowanie")

# Aktualna konfiguracja klasteryzacji
current_clustering_config = (clustering_method, n_clusters, min_cluster_size, clustering_metric, linkage)
# Czy zmieniła się konfiguracja od ostatnio wykonanej klasteryzacji
config_clustering_changed = st.session_state.get("labels") is not None and st.session_state.get("clustering_config") != current_clustering_config
# Usunięcie wyników poprzedniej analizy
if config_clustering_changed and not run_clustering:
    for key in ("clustering_method", "clustering_config", "labels", "metrics_available"):
        st.session_state.pop(key, None)
    st.info("Zmieniono parametry klasteryzacji. Uruchom ponownie, aby przejść do kolejnych etapów.")
    st.stop()

if run_clustering:
    with st.spinner(f'Trwa podział na grupy algorytmem {clustering_method}...'):
        embeddings = st.session_state['embeddings']
        reduction = st.session_state['reduction']
        reduction_method = st.session_state['reduction_method']
        data_labels = st.session_state['data_labels']
        data_for_clustering = embeddings if reduction_method == "tsne" else reduction
        labels, clustering_model = get_clustering(clustering_method, data_for_clustering, n_clusters, min_cluster_size, metric=clustering_metric, linkage=linkage)
        st.session_state['labels'] = labels
        st.session_state["clustering_method"] = clustering_method
        st.session_state["clustering_config"] = current_clustering_config

        st.subheader("Krok 4: Wyniki i Ewaluacja")
        st.success("Grupowanie zakończone! Poniżej znajdują się twarde metryki jakości.")

        if clustering_method == "hdbscan":
            unique_labels = set(labels) - {-1}
        else:
            unique_labels = set(labels)

        metrics_available = 2 <= len(unique_labels) < len(labels)

        if metrics_available:
            s_score, db_score = base_metrics(data_for_clustering, labels)
            col1, col2 = st.columns(2)
            col1.metric("Silhouette Score (Współczynnik sylwetki)", f"{s_score:.4f}", help="Bliżej 1 = lepiej, poniżej 0 = nakładające się klastry")
            col2.metric("Davies Bouldin Score", f"{db_score:.4f}", help="Bliżej 0 = lepiej zdefiniowane grupy")
        else:
            st.warning("Ocena jakości grupowania jest niedostępna. Wyznaczona wielkość klastrów nie pozwala na obliczenie metryk.")
        st.session_state['metrics_available'] = metrics_available

        if data_labels is not None and metrics_available:
            st.markdown("##### Ewaluacja względem prawdziwych etykiet (Ground Truth)")
            ari_score, nmi_score = true_labels_metrics(data_labels, labels)
            col3, col4 = st.columns(2)
            col3.metric("ARI Score (Adjusted Rand Index)", f"{ari_score:.4f}", help="Bliżej 1 = idealne pokrycie z etykietami eksperta")
            col4.metric("NMI Score", f"{nmi_score:.4f}", help="Bliżej 1 = maksimum wspólnej informacji")



if st.session_state.get("clustering_config") == current_clustering_config and st.session_state.get("labels") is not None and st.session_state.get("metrics_available"):
    st.markdown("---")
    st.subheader("Wizualizacja Przestrzenna")

    labels = st.session_state["labels"]
    reduction = st.session_state["reduction"]
    data_labels = st.session_state["data_labels"]

    df_viz = pd.DataFrame({
        "Wymiar 1": reduction[:, 0],
        "Wymiar 2": reduction[:, 1],
        "Grupa (Klaster)": [f"Klaster {label}" if label != -1 else "Szum (-1)" for label in labels],
        "Fragment dokumentu": [text[:100] + "..." if len(text) > 100 else text for text in st.session_state['data']]
    })

    if data_labels:
        df_viz["Prawdziwa Etykieta"] = data_labels

    col_plot1, col_plot2 = st.columns([2, 1])

    with col_plot1:
        st.markdown("**Interaktywna mapa semantyczna (2D)**")
        st.caption("Wykres przedstawia dwie pierwsze składowe przestrzeni zredukowanej. Pozostałe wymiary nie są widoczne.")
        hover_fields = ["Fragment dokumentu", "Prawdziwa Etykieta"] if data_labels else ["Fragment dokumentu"]

        fig_scatter = px.scatter(
            df_viz,
            x="Wymiar 1",
            y="Wymiar 2",
            color="Grupa (Klaster)",
            hover_data=hover_fields,
            title="Rozkład dokumentów w zredukowanej przestrzeni",
            template="plotly_dark"
        )
        fig_scatter.update_traces(marker=dict(size=9, opacity=0.75))
        st.plotly_chart(fig_scatter, use_container_width=True, key="scatter_plot_main")

    with col_plot2:
        st.markdown("**Rozkład liczebności klastrów**")
        cluster_counts = df_viz["Grupa (Klaster)"].value_counts().reset_index()
        cluster_counts.columns = ["Grupa (Klaster)", "Liczba dokumentów"]

        fig_bar = px.bar(
            cluster_counts,
            x="Grupa (Klaster)",
            y="Liczba dokumentów",
            color="Grupa (Klaster)",
            title="Wielkość wygenerowanych grup",
            template="plotly_dark"
        )
        st.plotly_chart(fig_bar, use_container_width=True, key="bar_plot_main")