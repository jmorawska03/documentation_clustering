from sentence_transformers import SentenceTransformer


def sbert_model(data):
    model = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')
    return model.encode(data, normalize_embeddings=True)