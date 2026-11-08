import spacy
import numpy as np
from sklearn.preprocessing import normalize


def preprocess_text(text, nlp):
    doc = nlp(text)
    processed_tokens = []

    for token in doc:
        if not token.is_punct and not token.is_space:
            processed_tokens.append(token.lemma_.lower())

    return " ".join(processed_tokens)


def fasttext_model(data):
    nlp = spacy.load("pl_core_news_lg")
    document_embeddings = []

    for text in data:
        clean_text = preprocess_text(text, nlp)

        if not clean_text.strip():
            clean_text = "pusty"

        clean_doc = nlp(clean_text)
        vector = clean_doc.vector
        document_embeddings.append(vector)

    embeddings = np.array(document_embeddings)
    return normalize(embeddings, norm="l2", axis=1)
