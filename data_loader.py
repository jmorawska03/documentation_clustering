import json

def read_data(file):
    with open(file) as f:
        data = json.load(f)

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

    return records, labels

