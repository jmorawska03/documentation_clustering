import os
import hashlib
import json
import numpy as np


def load_embedding(file_name, model_name, data, embedding):
    os.makedirs("embedding_data", exist_ok=True)
    base_name = os.path.splitext(os.path.basename(file_name))[0]

    config = {
        "file": base_name,
        "model": model_name,
        "data": data
    }

    config_string = json.dumps(config, sort_keys=True, ensure_ascii=False)
    config_hash = hashlib.sha256(config_string.encode("utf-8")).hexdigest()[:16]
    filename = os.path.join("embedding_data", f"{base_name}_{model_name}_{config_hash}.npy")

    if os.path.isfile(filename):
        return np.load(filename)

    embedding_data = embedding(data)
    np.save(filename, embedding_data)
    return embedding_data