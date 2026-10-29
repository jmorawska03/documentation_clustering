import os
import numpy as np

def load_embedding(file_name, model_name, data, embedding):
    base_name = os.path.splitext(os.path.basename(file_name))[0]
    file_type = os.path.splitext(os.path.basename(file_name))[1]
    filename = f"embedding_data/{base_name}_{file_type}_{model_name}.npy"

    if os.path.isfile(filename):
        return np.load(filename)

    embedding_data = embedding(data)
    os.makedirs("embedding_data", exist_ok=True)
    np.save(filename, embedding_data)
    return embedding_data

