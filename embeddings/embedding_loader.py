import os
import numpy as np

def load_embedding(model_name, data, embedding):
    filename = f"embedding_data/{model_name}.npy"

    if os.path.isfile(filename):
        return np.load(filename)

    embedding_data = embedding(data)
    os.makedirs("embedding_data", exist_ok=True)
    np.save(filename, embedding_data)
    return embedding_data

