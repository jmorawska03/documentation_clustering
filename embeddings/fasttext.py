import spacy
import numpy as np

print("Ładowanie dużego modelu spaCy (wektory statyczne)...")
nlp = spacy.load("pl_core_news_lg")


def preprocess_text(text):
    doc = nlp(text)
    processed_tokens = []

    for token in doc:
        if not token.is_punct and not token.is_space:
            processed_tokens.append(token.lemma_.lower())

    return " ".join(processed_tokens)


def fasttext_model(data):

    document_embeddings = []

    for text in data:
        clean_text = preprocess_text(text)

        if not clean_text.strip():
            clean_text = "pusty"

        clean_doc = nlp(clean_text)
        vector = clean_doc.vector
        document_embeddings.append(vector)

    return np.array(document_embeddings)