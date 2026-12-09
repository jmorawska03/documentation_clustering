import json
import pandas as pd
from io import StringIO
import os
import csv


def read_data(file):
    file_name = file.name
    extension = os.path.splitext(file_name)[1]

    if extension == ".json":
        data = json.load(file)

        if isinstance(data, dict):
            list_values = [v for v in data.values() if isinstance(v, list)]
            if list_values and all(isinstance(item, dict) for item in list_values[0]):
                data = list_values[0]
            else:
                data = [data]
        if not isinstance(data, list) or not all(isinstance(item, dict) for item in data):
            raise ValueError("JSON wymaga poprawnej struktury pól.")
        df = pd.json_normalize(data)

    elif extension == ".txt":
        content = file.getvalue().decode("utf-8-sig")

        if not content.strip():
            raise ValueError("Plik nie zawiera rekordów.")
        rows = [
            line.rsplit(";", 1)
            for line in content.splitlines()
            if line.strip()
        ]
        df = pd.DataFrame(rows, dtype=str)
        df.columns = [f"Kolumna {i + 1}" for i in range(len(df.columns))]

    else:
        raise ValueError("Obsługiwane formaty: JSON i TXT.")

    if df.empty:
        raise ValueError("Plik nie zawiera rekordów.")

    return df