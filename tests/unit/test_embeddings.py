import numpy as np
import pytest
from io import BytesIO
from pathlib import Path
from parser.selection_parser import get_embedding
from pipeline.loader.embedding_loader import load_embedding
from pipeline.loader.data_loader import read_data

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
MODELS = [pytest.param("fasttext"),pytest.param("herbert"),pytest.param("sbert"),]
DATASETS = [("sygnalisci_obowiazki_zakazy.json", "obligation"),("przepisy_prawne.txt", "Kolumna 1"),]

@pytest.fixture(params=DATASETS)
def dataset(request):
    file_name, column = request.param
    path = DATA_DIR / file_name
    file = BytesIO(path.read_bytes())
    file.name = path.name
    df = read_data(file)
    data = df[column].head(10).tolist()
    return file_name, data


@pytest.mark.parametrize("model", MODELS)
def test_embedding_dimensions(model, dataset):
    file_name, data = dataset
    embeddings = get_embedding(model, data)
    assert embeddings.shape[0] == len(data)
    assert embeddings.shape[1] > 0


@pytest.mark.parametrize("model", MODELS)
def test_embedding_loading(model, dataset):
    file_name, data = dataset
    load_embedding(file_name, model, data, lambda x: get_embedding(model, x))
    load_data = load_embedding(file_name, model, data, lambda x: get_embedding(model, x))
    embeddings = get_embedding(model, data)
    assert load_data.shape == embeddings.shape


@pytest.mark.parametrize("model", MODELS)
def test_embedding_normalization(model, dataset):
    file_name, data = dataset
    embeddings = get_embedding(model, data)
    normalized = np.linalg.norm(embeddings, axis=1)
    assert np.allclose(normalized, 1.0, atol=1e-5)