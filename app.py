import streamlit as st
import pandas as pd
import numpy as np
from pipeline.loader.data_loader import read_data
from parser.selection_parser import get_embedding, get_dimension_reduction, get_clustering
from pipeline.loader.embedding_loader import load_embedding
from pipeline.metrics import base_metrics, true_labels_metrics
from pipeline.reduction.dimension_reduction_utils import get_component_limits, get_max_perplexity, get_max_neighbors
import plotly.express as px
import hashlib
import json
import io
import zipfile
from datetime import datetime
from pathlib import Path

# streamlit run app.py

MANUAL_KEYS = ("labels_manual", "metrics_manual")

def cluster_display_name(label):
    """Nazwa grupy do wyświetlania na wykresach i w filtrach."""
    label = int(label)
    return "Szum (-1)" if label == -1 else f"Grupa {label}"


def compute_metrics(data_for_clustering, labels, data_labels):
    """Zwraca (czy_metryki_dostępne, słownik_metryk). Etykieta -1 traktowana jest jako szum."""
    labels = np.asarray(labels)
    unique_labels = set(labels.tolist()) - {-1}
    available = 2 <= len(unique_labels) < len(labels)
    metrics = {}
    if available:
        s_score, db_score = base_metrics(data_for_clustering, labels)
        metrics["silhouette"] = float(s_score)
        metrics["davies_bouldin"] = float(db_score)
        if data_labels is not None:
            ari_score, nmi_score = true_labels_metrics(data_labels, labels)
            metrics["ari"] = float(ari_score)
            metrics["nmi"] = float(nmi_score)
    return available, metrics


def render_metrics(m, ref=None):
    """Wyświetla metryki; jeśli podano ref, pokazuje różnicę względem wyników algorytmu."""
    def delta(key):
        if ref is None or key not in ref or key not in m:
            return None
        return f"{m[key] - ref[key]:+.4f}"

    col1, col2 = st.columns(2)
    col1.metric("Silhouette Score (Współczynnik sylwetki)", f"{m['silhouette']:.4f}", delta=delta("silhouette"),
                help="Bliżej 1 = lepiej, poniżej 0 = nakładające się grupy")
    col2.metric("Davies Bouldin Score", f"{m['davies_bouldin']:.4f}", delta=delta("davies_bouldin"),
                delta_color="inverse", help="Bliżej 0 = lepiej zdefiniowane grupy")

    if "ari" in m:
        st.markdown("**Ewaluacja względem prawdziwych etykiet (Ground Truth)**")
        col3, col4 = st.columns(2)
        col3.metric("ARI Score (Adjusted Rand Index)", f"{m['ari']:.4f}", delta=delta("ari"),
                    help="Bliżej 1 = idealne pokrycie z etykietami eksperta")
        col4.metric("NMI Score", f"{m['nmi']:.4f}", delta=delta("nmi"),
                    help="Bliżej 1 = maksimum wspólnej informacji")


def bump_editor_version():
    """Zmiana wersji powoduje utworzenie nowych widgetów (czyści stan edytora tabeli i pól formularzy)."""
    st.session_state["editor_version"] = st.session_state.get("editor_version", 0) + 1


def commit_manual_labels(new_labels, data_for_clustering, data_labels):
    """Zapisuje skorygowane etykiety, przelicza metryki i odświeża aplikację."""
    original = np.asarray(st.session_state["labels"]).astype(int)
    new_labels = np.asarray(new_labels).astype(int)

    if np.array_equal(new_labels, original):
        # Korekty cofnięte ręcznie do stanu z algorytmu
        st.session_state.pop("labels_manual", None)
        st.session_state.pop("metrics_manual", None)
    else:
        st.session_state["labels_manual"] = new_labels
        try:
            with st.spinner("Przeliczanie metryk dla skorygowanych grup..."):
                available, m = compute_metrics(data_for_clustering, new_labels, data_labels)
            st.session_state["metrics_manual"] = {"available": available, **m}
        except Exception as e:
            st.session_state["metrics_manual"] = {"available": False, "error": str(e)}

    bump_editor_version()
    st.rerun()


st.set_page_config(page_title="Grupowanie Dokumentów", layout="wide")
st.title("Silnik Analizy i Grupowania Tekstu")
st.markdown("Narzędzie wspomagające testowanie metod grupowania danych tekstowych.")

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
        for key in ("embeddings", "model_name", "reduction", "reduction_method", "reduction_config",
                    "clustering_method", "clustering_config", "labels", "metrics", "metrics_available",
                    *MANUAL_KEYS):
            st.session_state.pop(key, None)
        # Przejście dalej przy pierwszej konfiguracji, każdą kolejną trzeba zatwierdzić
        st.session_state["config_confirmed"] = previous_hash is None

    st.session_state["data"] = data
    st.session_state["data_labels"] = data_labels
    # Informacje o danych potrzebne przy eksporcie wyników
    st.session_state["data_info"] = {
        "plik": uploaded_file.name,
        "pola_tekstowe": text_fields,
        "pole_etykiet": None if label_field == "Brak etykiet" else label_field,
        "liczba_dokumentow": len(data),
    }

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
max_components, default_components = get_component_limits(reduction_method, n_samples, n_features)
n_components = st.sidebar.slider("Liczba wymiarów (-n_components)", min_value=2, max_value=max_components, value=default_components, key=f"{reduction_method}_comp")

neighbors = 15
min_dist = 0.1
perplexity = 30.0
metric = "cosine"

if reduction_method == "umap":
    neighbors = st.sidebar.number_input("Liczba sąsiadów (-n_neighbors)", min_value=2, max_value=get_max_neighbors(reduction_method, n_samples), value=min(15, get_max_neighbors(reduction_method, n_samples)))
    min_dist = st.sidebar.slider("Min. dystans (-min_dist)", min_value=0.0, max_value=1.0, value=0.1, step=0.05)
    metric = st.sidebar.selectbox("Metryka odległości (-metric)", ["cosine", "euclidean", "manhattan"], key="umap_metric")
elif reduction_method == "tsne":
    max_perplexity = min(50.0, n_samples - 1)
    perplexity = st.sidebar.number_input("Perplexity", min_value=5.0, max_value=get_max_perplexity(reduction_method, n_samples), value=min(30.0, get_max_perplexity(n_samples)), step=1.0)
    metric = st.sidebar.selectbox("Metryka odległości (-metric)", ["cosine", "euclidean", "manhattan"], key="tsne_metric")

run_reduction = st.sidebar.button("Redukuj wymiary")

# Aktualna konfiguracja redukcji
current_reduction_config = (reduction_method, n_components, neighbors, min_dist, perplexity, metric)
# Czy zmieniła się konfiguracja od ostatnio wykonanej redukcji
config_reduction_changed = st.session_state.get("reduction") is not None and st.session_state.get("reduction_config") != current_reduction_config
# Usunięcie wyników poprzedniej analizy
if config_reduction_changed and not run_reduction:
    for key in ("reduction", "reduction_method", "reduction_config", "clustering_method", "clustering_config",
                "labels", "metrics", "metrics_available", *MANUAL_KEYS):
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
    st.info("Skonfiguruj parametry w panelu bocznym i uruchom redukcję, aby przejść do grupowania.")
    st.stop()



st.sidebar.header("Krok 4: Grupowanie danych")
clustering_method = st.sidebar.selectbox("Wybierz algorytm grupowania", ["hdbscan", "kmeans", "hierarchical"])

n_clusters = 5
min_cluster_size = 5
clustering_metric = "euclidean"
linkage = "ward"

if clustering_method == "kmeans":
    n_clusters = st.sidebar.number_input("Liczba grup (-n_clusters)", min_value=2, max_value=n_samples-1, value=min(5, n_samples-1))
elif clustering_method == "hierarchical":
    n_clusters = st.sidebar.number_input("Liczba grup (-n_clusters)", min_value=2, max_value=n_samples-1, value=min(5, n_samples-1))
    clustering_metric = st.sidebar.selectbox("Miara odległości (-metric)", ["euclidean", "cosine", "manhattan"])
    if clustering_metric == "euclidean":
        linkage = st.sidebar.selectbox("Metoda łączenia (-linkage)", ["ward", "average", "complete", "single"])
    else:
        linkage = st.sidebar.selectbox("Metoda łączenia (-linkage)", ["average", "complete", "single"])
elif clustering_method == "hdbscan":
    min_cluster_size = st.sidebar.number_input("Min. wielkość grupy (-min_cluster_size)", min_value=2, value=min(5, n_samples))
    clustering_metric = st.sidebar.selectbox("Miara odległości (-metric)", ["euclidean", "manhattan"])

run_clustering = st.sidebar.button("Uruchom Grupowanie")

# Aktualna konfiguracja grupowania
current_clustering_config = (clustering_method, n_clusters, min_cluster_size, clustering_metric, linkage)
# Czy zmieniła się konfiguracja od ostatnio wykonanego grupowania
config_clustering_changed = st.session_state.get("labels") is not None and st.session_state.get("clustering_config") != current_clustering_config
# Usunięcie wyników poprzedniej analizy
if config_clustering_changed and not run_clustering:
    for key in ("clustering_method", "clustering_config", "labels", "metrics", "metrics_available", *MANUAL_KEYS):
        st.session_state.pop(key, None)
    st.info("Zmieniono parametry grupowania. Uruchom ponownie, aby przejść do kolejnych etapów.")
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

        for key in MANUAL_KEYS:
            st.session_state.pop(key, None)
        bump_editor_version()

        metrics_available, metrics = compute_metrics(data_for_clustering, labels, data_labels)
        st.session_state['metrics_available'] = metrics_available
        st.session_state['metrics'] = metrics



if st.session_state.get("clustering_config") == current_clustering_config and st.session_state.get("labels") is not None:
    reduction = st.session_state["reduction"]
    data_labels = st.session_state["data_labels"]
    metrics = st.session_state.get("metrics", {})
    data_for_clustering = st.session_state["embeddings"] if st.session_state["reduction_method"] == "tsne" else reduction

    labels_orig = np.asarray(st.session_state["labels"]).astype(int)
    labels = np.asarray(st.session_state.get("labels_manual", labels_orig)).astype(int)
    has_manual = "labels_manual" in st.session_state
    version = st.session_state.get("editor_version", 0)

    st.subheader("Krok 4: Wyniki i Ewaluacja")
    st.success("Grupowanie zakończone! Poniżej znajdują się twarde metryki jakości.")

    if st.session_state.get("metrics_available"):
        render_metrics(metrics)
    else:
        st.warning("Ocena jakości grupowania jest niedostępna. Wyznaczona wielkość grup nie pozwala na obliczenie metryk.")

    if has_manual:
        st.markdown("##### Metryki po ręcznej korekcie")
        metrics_manual = st.session_state.get("metrics_manual") or {}
        if metrics_manual.get("error"):
            st.warning(f"Nie udało się obliczyć metryk dla skorygowanych grup: {metrics_manual['error']}")
        elif metrics_manual.get("available"):
            render_metrics(metrics_manual, ref=metrics if st.session_state.get("metrics_available") else None)
            st.caption("Różnica pokazana jest względem wyniku algorytmu. Metryki wewnętrzne (Silhouette, Davies-Bouldin) "
                       "oceniają dopasowanie grup do geometrii danych, więc ręczne korekty mogą je pogarszać.")
        else:
            st.warning("Dla skorygowanych grup ocena jakości jest niedostępna (zbyt mało grup lub same szumy).")

    st.markdown("---")
    st.subheader("Wizualizacja Przestrzenna")

    df_viz = pd.DataFrame({
        "Wymiar 1": reduction[:, 0],
        "Wymiar 2": reduction[:, 1],
        "Grupa": [cluster_display_name(label) for label in labels],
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
            color="Grupa",
            hover_data=hover_fields,
            title="Rozkład dokumentów w zredukowanej przestrzeni",
            template="plotly_dark"
        )
        fig_scatter.update_traces(marker=dict(size=9, opacity=0.75))
        st.plotly_chart(fig_scatter, use_container_width=True, key="scatter_plot_main")

    with col_plot2:
        st.markdown("**Rozkład liczebności grup**")
        cluster_counts = df_viz["Grupa"].value_counts().reset_index()
        cluster_counts.columns = ["Grupa", "Liczba dokumentów"]

        fig_bar = px.bar(
            cluster_counts,
            x="Grupa",
            y="Liczba dokumentów",
            color="Grupa",
            title="Wielkość wygenerowanych grup",
            template="plotly_dark"
        )
        st.plotly_chart(fig_bar, use_container_width=True, key="bar_plot_main")

    # ------------------------------------------------------------------
    # Podgląd dokumentów i ręczna korekta
    # ------------------------------------------------------------------
    st.markdown("---")
    st.subheader("Podgląd dokumentów i ręczna korekta")

    existing = sorted(set(labels.tolist()))

    if has_manual:
        if st.button("Cofnij wszystkie korekty (przywróć wynik algorytmu)", key=f"reset_manual_{version}"):
            for key in MANUAL_KEYS:
                st.session_state.pop(key, None)
            bump_editor_version()
            st.rerun()

    ids = np.arange(len(labels))
    df_table = pd.DataFrame({
        "id": ids,
        "Dokument": st.session_state["data"],
        "Grupa": labels,
    }, index=ids)
    if has_manual:
        df_table["Grupa pierwotna"] = labels_orig
    if data_labels is not None:
        df_table["Etykieta referencyjna"] = data_labels

    if "filter_clusters" in st.session_state:
        st.session_state["filter_clusters"] = [c for c in st.session_state["filter_clusters"] if c in existing]
    fc1, fc2 = st.columns(2)
    cluster_filter = fc1.multiselect("Pokaż tylko wybrane grupy", options=existing,
                                     format_func=cluster_display_name, key="filter_clusters")
    search_text = fc2.text_input("Szukaj w treści dokumentu", key="doc_search")

    mask = pd.Series(True, index=df_table.index)
    if cluster_filter:
        mask &= df_table["Grupa"].isin(cluster_filter)
    if search_text:
        mask &= df_table["Dokument"].str.contains(search_text, case=False, regex=False)
    df_view = df_table[mask]

    st.caption(f"Wyświetlono {len(df_view)} z {len(df_table)} dokumentów.")

    if df_view.empty:
        st.info("Brak dokumentów spełniających kryteria filtra.")
    else:
        filter_sig = hashlib.sha256(f"{cluster_filter}|{search_text}".encode("utf-8")).hexdigest()[:8]
        with st.form(key=f"corrections_form_{version}"):
            edited = st.data_editor(
                df_view,
                key=f"editor_{version}_{filter_sig}",
                hide_index=True,
                use_container_width=True,
                height=420,
                disabled=[c for c in df_view.columns if c != "Grupa"],
                column_config={
                    "id": st.column_config.NumberColumn("id", format="%d", width="small"),
                    "Dokument": st.column_config.TextColumn("Dokument", width="large"),
                    "Grupa": st.column_config.NumberColumn(
                        "Grupa", min_value=-1, step=1, format="%d", required=True,
                        help="-1 = szum. Wpisz numer istniejącej lub nowej grupy."),
                },
            )
            submitted = st.form_submit_button("Zastosuj korekty")

        if submitted:
            new_vals = pd.to_numeric(edited["Grupa"], errors="coerce")
            invalid = new_vals.isna() | (new_vals < -1) | (new_vals % 1 != 0)
            if invalid.any():
                st.error("Numer grupy musi być liczbą całkowitą nie mniejszą niż -1. Popraw wartości i zatwierdź ponownie.")
            else:
                changed = new_vals.astype(int) != df_view["Grupa"].astype(int)
                if not changed.any():
                    st.info("Brak zmian do zastosowania.")
                else:
                    updated = labels.copy()
                    updated[changed[changed].index.to_numpy()] = new_vals[changed].astype(int).to_numpy()
                    commit_manual_labels(updated, data_for_clustering, data_labels)

    # ------------------------------------------------------------------
    # Krok 5: Eksport wyników
    # ------------------------------------------------------------------
    st.markdown("---")
    st.subheader("Krok 5: Eksport wyników")

    include_coords = st.checkbox(
        "Dołącz współrzędne zredukowanej przestrzeni do pliku CSV",
        value=False,
        key="export_include_coords",
    )

    df_export = pd.DataFrame({
        "id": range(len(labels)),
        "dokument": st.session_state["data"],
        "grupa": [int(label) for label in labels],
    })
    if has_manual:
        df_export["grupa_algorytm"] = [int(label) for label in labels_orig]
        df_export["skorygowano"] = labels != labels_orig
    if data_labels is not None:
        df_export["etykieta_referencyjna"] = data_labels
    if include_coords:
        for i in range(reduction.shape[1]):
            df_export[f"wymiar_{i + 1}"] = reduction[:, i]

    # Podsumowanie analizy: dane, parametry kolejnych etapów, metryki i liczebność grup
    red_method, red_n_components, red_neighbors, red_min_dist, red_perplexity, red_metric = st.session_state["reduction_config"]
    reduction_params = {"metoda": red_method, "liczba_wymiarow": int(red_n_components)}
    if red_method == "umap":
        reduction_params.update({"n_neighbors": int(red_neighbors), "min_dist": float(red_min_dist), "metryka": red_metric})
    elif red_method == "tsne":
        reduction_params.update({"perplexity": float(red_perplexity), "metryka": red_metric})

    clust_method, clust_n, clust_min_size, clust_metric, clust_linkage = st.session_state["clustering_config"]
    clustering_params = {"algorytm": clust_method}
    if clust_method == "kmeans":
        clustering_params["n_clusters"] = int(clust_n)
    elif clust_method == "hierarchical":
        clustering_params.update({"n_clusters": int(clust_n), "metryka": clust_metric, "linkage": clust_linkage})
    elif clust_method == "hdbscan":
        clustering_params.update({"min_cluster_size": int(clust_min_size), "metryka": clust_metric})

    summary = {
        "wygenerowano": datetime.now().isoformat(timespec="seconds"),
        "dane": st.session_state["data_info"],
        "wektoryzacja": {"model": st.session_state["model_name"]},
        "redukcja": reduction_params,
        "grupowanie": clustering_params,
        "metryki": metrics if st.session_state.get("metrics_available") else None,
        "liczebnosc_grup": {str(k): int(v) for k, v in df_export["grupa"].value_counts().sort_index().items()},
    }
    if has_manual:
        metrics_manual = st.session_state.get("metrics_manual") or {}
        summary["korekty_reczne"] = {
            "liczba_zmienionych_dokumentow": int((labels != labels_orig).sum()),
            "metryki_po_korekcie": (
                {k: v for k, v in metrics_manual.items() if k != "available"} if metrics_manual.get("available") else None
            ),
        }

    csv_bytes = df_export.to_csv(index=False).encode("utf-8-sig")
    json_bytes = json.dumps(summary, ensure_ascii=False, indent=2).encode("utf-8")
    scatter_html = fig_scatter.to_html(include_plotlyjs="cdn").encode("utf-8")
    bar_html = fig_bar.to_html(include_plotlyjs="cdn").encode("utf-8")

    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("wyniki_grupowania.csv", csv_bytes)
        zf.writestr("podsumowanie_analizy.json", json_bytes)
        zf.writestr("mapa_semantyczna.html", scatter_html)
        zf.writestr("rozklad_grup.html", bar_html)

    file_stem = f"{Path(uploaded_file.name).stem}_{clust_method}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    if has_manual:
        file_stem += "_skorygowane"

    col_e1, col_e2, col_e3, col_e4 = st.columns(4)
    col_e1.download_button(
        "Pobierz wyniki (CSV)", data=csv_bytes, file_name=f"{file_stem}.csv",
        mime="text/csv", use_container_width=True, key="download_csv",
    )
    col_e2.download_button(
        "Pobierz podsumowanie (JSON)", data=json_bytes, file_name=f"{file_stem}_podsumowanie.json",
        mime="application/json", use_container_width=True, key="download_json",
    )
    col_e3.download_button(
        "Pobierz wykres (HTML)", data=scatter_html, file_name=f"{file_stem}_mapa.html",
        mime="text/html", use_container_width=True, key="download_html",
    )
    col_e4.download_button(
        "Pobierz wszystko (ZIP)", data=zip_buffer.getvalue(), file_name=f"{file_stem}.zip",
        mime="application/zip", use_container_width=True, key="download_zip",
    )
    with st.expander("Podgląd podsumowania (JSON)"):
        st.json(summary)