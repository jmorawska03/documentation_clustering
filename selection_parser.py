from embeddings.sbert import sbert_model
from embeddings.herbert import herbert_model
from embeddings.fasttext import fasttext_model

def get_embedding(model, data):
    if model == "herbert":
        return herbert_model(data)
    elif model == "sbert":
        return sbert_model(data)
    elif model == "fasttext":
        return fasttext_model(data)
    else:
        raise ValueError(f"Nieznany model: {model}")