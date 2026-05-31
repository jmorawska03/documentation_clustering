from embeddings.sbert import sbert_model
from embeddings.herbert import herbert_model

def get_embedding(model, data):
    if model == "herbert":
        return herbert_model(data)
    elif model == "sbert":
        return sbert_model(data)