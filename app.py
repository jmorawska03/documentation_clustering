import streamlit as st
import pandas as pd
from parser.argument_parser import argument_parser
from data_loader import read_data
from parser.selection_parser import get_embedding, get_dimension_reduction, get_clustering
from embeddings.embedding_loader import load_embedding
from metrics import base_metrics, true_labels_metrics
import plotly.express as px

# streamlit run app.py

st.set_page_config(page_title="Grupowanie Dokumentów", layout="wide")
st.title("Silnik Analizy i Grupowania Tekstu")
st.markdown("Narzędzie wspomagające testowanie metod grupowania danych tekstowych krok po kroku.")

if 'data' not in st.session_state:
    st.session_state['data'] = None
if 'data_labels' not in st.session_state:
    st.session_state['data_labels'] = None
if 'labels' not in st.session_state:
    st.session_state['labels'] = None

st.sidebar.header("Krok 1: Wprowadzanie danych")
uploaded_file = st.sidebar.file_uploader("Wgraj plik z danymi (.json, .txt)", type=["json", "txt"])
st.sidebar.markdown("---")


if uploaded_file is not None:
    data, data_labels = read_data(uploaded_file)

    st.session_state['data'] = data
    st.session_state['data_labels'] = data_labels

    st.subheader("Krok 1: Eksploracja zbioru danych")
    st.write(f"Zidentyfikowano i wyodrębniono **{len(data)}** dokumentów/zdań do analizy.")

    df_preview = pd.DataFrame({"Tekst wyodrębniony (Dokument)": data})
    if data_labels:
        df_preview["Prawdziwa Etykieta (Ground Truth)"] = data_labels

    st.dataframe(df_preview.head(5), use_container_width=True)
    st.success("Dane załadowane poprawnie! Zbiór jest gotowy do wektoryzacji.")

    st.markdown("---")
else:
    st.info("Czekam na wgranie pliku wejściowego...")
    st.stop()


st.sidebar.header("Krok 2: Wektoryzacja tekstu")
model_name = st.sidebar.selectbox("Wybierz model językowy", ["sbert", "herbert", "fasttext"])

run_vectorization = st.sidebar.button("Wektoryzuj dane")

if 'embeddings' not in st.session_state:
    st.session_state['embeddings'] = None

if run_vectorization:
    with st.spinner(f'Trwa wektoryzacja za pomocą modelu {model_name} (może potrwać przy pierwszym uruchomieniu)...'):
        data_to_embed = st.session_state['data']
        file_name = uploaded_file.name
        embeddings = load_embedding(file_name, model_name, data_to_embed, lambda x: get_embedding(model_name, x))
        st.session_state['embeddings'] = embeddings
        st.session_state['model_name'] = model_name


if st.session_state['embeddings'] is not None:
    st.subheader("Krok 2: Macierz Osadzeń (Embeddings)")
    current_embeddings = st.session_state['embeddings']

    st.write(f"Aktywny model: **{st.session_state['model_name']}**")
    st.success(
        f"Pomyślnie wygenerowano macierz o wymiarach: {current_embeddings.shape[0]} (dokumenty) x {current_embeddings.shape[1]} (wielowymiarowe cechy).")
    st.markdown("---")
else:
    st.info("Wybierz model w panelu bocznym i uruchom wektoryzację, aby przejść dalej.")
    st.stop()

st.sidebar.header("Krok 3: Redukcja wymiarowości")
reduction_method = st.sidebar.selectbox("Wybierz metodę redukcji", ["umap", "pca", "tsne"])

if reduction_method == "tsne":
    n_components = st.sidebar.slider("Liczba wymiarów (n_components)", min_value=2, max_value=3, value=2,
                                     key="tsne_comp")
else:
    n_components = st.sidebar.slider("Liczba wymiarów (n_components)", min_value=2, max_value=50, value=5,
                                     key="other_comp")

neighbors = 15
min_dist = 0.1
perplexity = 30.0
metric = "cosine"

if reduction_method == "umap":
    neighbors = st.sidebar.number_input("Liczba sąsiadów (n_neighbors)", min_value=2, max_value=100, value=15)
    min_dist = st.sidebar.slider("Min. dystans (min_dist)", min_value=0.0, max_value=1.0, value=0.1, step=0.05)
    metric = st.sidebar.selectbox("Metryka odległości", ["cosine", "euclidean", "manhattan"], key="umap_metric")
elif reduction_method == "tsne":
    perplexity = st.sidebar.number_input("Perplexity", min_value=5.0, max_value=50.0, value=30.0, step=1.0)
    metric = st.sidebar.selectbox("Metryka odległości", ["cosine", "euclidean", "manhattan"], key="tsne_metric")

run_reduction = st.sidebar.button("Redukuj wymiary")

if 'reduction' not in st.session_state:
    st.session_state['reduction'] = None
if 'reduction_method' not in st.session_state:
    st.session_state['reduction_method'] = None

if run_reduction:
    with st.spinner(f'Trwa redukcja wymiarów metodą {reduction_method}...'):
        embeddings = st.session_state['embeddings']
        reduction, reduction_info = get_dimension_reduction(
            reduction_method, embeddings, n_components, neighbors, min_dist, perplexity, metric
        )
        st.session_state['reduction'] = reduction
        st.session_state['reduction_method'] = reduction_method

if st.session_state['reduction'] is not None:
    st.subheader("Krok 3: Zredukowana Przestrzeń")
    current_reduction = st.session_state['reduction']

    st.write(f"Zastosowana metoda: **{st.session_state['reduction_method']}**")
    st.success(
        f"Pomyślnie skompresowano macierz. Nowe wymiary: {current_reduction.shape[0]} (dokumenty) x {current_reduction.shape[1]} (cechy).")

    if st.session_state['reduction_method'] == "tsne":
        st.info(
            "💡 Inżynierski detal: Ponieważ wybrano t-SNE, w kolejnym kroku klastrowanie odbędzie się na oryginalnych wektorach, aby nie zakłócić matematycznych odległości między dokumentami!")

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
    n_clusters = st.sidebar.number_input("Liczba klastrów (-n_clusters)", min_value=2, value=5)

elif clustering_method == "hierarchical":
    n_clusters = st.sidebar.number_input("Liczba klastrów (-n_clusters)", min_value=2, value=5)
    clustering_metric = st.sidebar.selectbox("Miara odległości (metric)", ["euclidean", "cosine", "manhattan"])

    if clustering_metric == "euclidean":
        linkage = st.sidebar.selectbox("Metoda łączenia (linkage)", ["ward", "average", "complete", "single"])
    else:
        linkage = st.sidebar.selectbox("Metoda łączenia (linkage)", ["average", "complete", "single"])

elif clustering_method == "hdbscan":
    min_cluster_size = st.sidebar.number_input("Min. wielkość klastra (-min_cluster_size)", min_value=2, value=5)
    clustering_metric = st.sidebar.selectbox("Miara odległości (metric)", ["euclidean", "manhattan"])

run_clustering = st.sidebar.button("Uruchom Klastrowanie", type="primary")

if run_clustering:
    with st.spinner(f'Trwa podział na grupy algorytmem {clustering_method}...'):
        embeddings = st.session_state['embeddings']
        reduction = st.session_state['reduction']
        reduction_method = st.session_state['reduction_method']
        data_labels = st.session_state['data_labels']

        data_for_clustering = embeddings if reduction_method == "tsne" else reduction

        labels, clustering_model = get_clustering(clustering_method, data_for_clustering, n_clusters, min_cluster_size, metric=clustering_metric, linkage=linkage)
        st.session_state['labels'] = labels

        st.subheader("Krok 5: Wyniki i Ewaluacja")
        st.success("Grupowanie zakończone! Poniżej znajdują się twarde metryki jakości.")


        if clustering_method == "hdbscan":
            unique_labels = set(labels) - {-1}
        else:
            unique_labels = set(labels)

        n_actual_clusters = len(unique_labels)
        metrics_available = 2 <= n_actual_clusters < len(labels)

        if metrics_available:
            s_score, db_score = base_metrics(data_for_clustering, labels)
            col1, col2 = st.columns(2)
            col1.metric("Silhouette Score (Współczynnik sylwetki)", f"{s_score:.4f}",
                        help="Bliżej 1 = lepiej, poniżej 0 = nakładające się klastry")
            col2.metric("Davies Bouldin Score", f"{db_score:.4f}", help="Bliżej 0 = lepiej zdefiniowane grupy")
        else:
            st.warning(
                "Ocena jakości grupowania jest niedostępna. "
                "Liczba wyznaczonych klastrów nie pozwala na obliczenie metryk."
            )
        st.session_state['metrics_available'] = metrics_available

        if data_labels:
            st.markdown("##### Ewaluacja względem prawdziwych etykiet (Ground Truth)")
            ari_score, nmi_score = true_labels_metrics(data_labels, labels)
            col3, col4 = st.columns(2)
            col3.metric("ARI Score (Adjusted Rand Index)", f"{ari_score:.4f}",
                        help="Bliżej 1 = idealne pokrycie z etykietami eksperta")
            col4.metric("NMI Score", f"{nmi_score:.4f}", help="Bliżej 1 = maksimum wspólnej informacji")


if st.session_state['labels'] is not None and st.session_state.get('metrics_available', False):
    st.markdown("---")
    st.subheader("Wizualizacja Przestrzenna")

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