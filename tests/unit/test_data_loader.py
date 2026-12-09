import pandas as pd
import pytest
from io import BytesIO
from pathlib import Path
from pipeline.loader.data_loader import read_data


DATA_DIR = Path(__file__).resolve().parents[2] / "data"
JSON_CONTENT_FAILED = '["organ publiczny zgłaszanie informacji o naruszeniach prawa", "obywatel zgłaszanie informacji o naruszeniach prawa w określonych przypadkach"]'


def create_file(name, content):
    file = BytesIO(content.encode("utf-8"))
    file.name = name
    return file


@pytest.mark.parametrize("file_name, expected_rows", [("sygnalisci_obowiazki_zakazy.json", 111),("przepisy_prawne.txt", 7791),])
def test_correct_file_format(file_name, expected_rows):
    path = DATA_DIR / file_name
    file = BytesIO(path.read_bytes())
    file.name = path.name
    result = read_data(file)

    assert isinstance(result, pd.DataFrame)
    assert len(result) == expected_rows
    assert not result.empty


def test_csv_format():
    path = DATA_DIR / "przepisy_prawne.csv"
    file = BytesIO(path.read_bytes())
    file.name = path.name

    with pytest.raises(ValueError):
        read_data(file)


def test_structure_json_file():
    file = create_file("test.json", JSON_CONTENT_FAILED)

    with pytest.raises(ValueError):
        read_data(file)


@pytest.mark.parametrize("file_name, content", [("test.txt", ""),("test.json", "[]"),])
def test_empty_file(file_name, content):
    file = create_file(file_name, content)

    with pytest.raises(ValueError):
        read_data(file)