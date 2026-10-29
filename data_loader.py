import json


def read_data(file):
    if isinstance(file, str):
        with open(file, 'r', encoding='utf-8') as f:
            data = json.load(f)
    else:
        data = json.load(file)

    records = []
    labels = []

    for item in data["obligations"]:
        subject = item.get("subject")
        obligation = item.get("obligation")
        deadline = item.get("deadline")

        if deadline:
            combined_text = f"{subject} {obligation} {deadline}."
        else:
            combined_text = f"{subject} {obligation}."
        records.append(combined_text)
        labels.append(item.get("type"))

    if any(label is None for label in labels):
        labels = None

    return records, labels
