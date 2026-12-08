import numpy as np
import pytest
from parser.selection_parser import get_embedding
from pipeline.loader.embedding_loader import load_embedding

MODELS = [pytest.param("fasttext"), pytest.param("herbert"), pytest.param("sbert")]
DATA = ["organ publiczny zgłaszanie informacji o naruszeniach prawa", "obywatel zgłaszanie informacji o naruszeniach prawa w określonych przypadkach", "podmiot prawny, Rzecznik Praw Obywatelskich, organ publiczny mogą przyjmować zgłoszenia dokonane anonimowo"]

@pytest.mark.parametrize("model", MODELS)
def test_embedding_dimensions(model):
    embeddings = get_embedding(model, DATA)
    assert embeddings.shape[0] == len(DATA)
    assert embeddings.shape[1] > 0


@pytest.mark.parametrize("model", MODELS)
def test_embedding_loading(model):
    load_embedding("file.txt", model, DATA, lambda x: get_embedding(model, x))
    load_data = load_embedding("file.txt", model, DATA, lambda x: get_embedding(model, x))
    embeddings = get_embedding(model, DATA)
    assert load_data.shape == embeddings.shape


@pytest.mark.parametrize("model", MODELS)
def test_embedding_normalization(model):
    embeddings = get_embedding(model, DATA)
    normalized = np.linalg.norm(embeddings, axis=1)
    assert np.allclose(normalized, 1.0, atol=1e-5)


