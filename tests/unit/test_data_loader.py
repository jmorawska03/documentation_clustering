import pandas as pd
import pytest
from io import BytesIO
from pipeline.loader.data_loader import read_data

CSV_CONTENT = "1,organ publiczny ustalenie wewnętrznej procedury zgłaszania informacji o naruszeniach prawa i podejmowania działań następczych"
JSON_CONTENT = '{"id": 1, "obligation": "organ publiczny ustalenie wewnętrznej procedury zgłaszania informacji o naruszeniach prawa i podejmowania działań następczych"}'
TXT_CONTENT = "organ publiczny ustalenie wewnętrznej procedury zgłaszania informacji o naruszeniach prawa i podejmowania działań następczych;obowiązek"
JSON_CONTENT_FAILED = '["organ publiczny zgłaszanie informacji o naruszeniach prawa", "obywatel zgłaszanie informacji o naruszeniach prawa w określonych przypadkach", "podmiot prawny, Rzecznik Praw Obywatelskich, organ publiczny mogą przyjmować zgłoszenia dokonane anonimowo"]'

def create_file(name, content):
    file = BytesIO(content.encode("utf-8"))
    file.name = name
    return file


def test_csv_format():
    file = create_file("test.csv", CSV_CONTENT)
    with pytest.raises(ValueError):
        read_data(file)


def test_json_format():
    file = create_file("test.json", JSON_CONTENT)
    result = read_data(file)

    assert isinstance(result, pd.DataFrame)
    assert len(result) == 1
    assert list(result.columns) == ["id", "obligation"]


def test_txt_format():
    file = create_file("test.txt", TXT_CONTENT)
    result = read_data(file)

    assert isinstance(result, pd.DataFrame)
    assert len(result) == 1
    assert list(result.columns) == ["Kolumna 1", "Kolumna 2"]


def test_structure_json_file():
    file = create_file("test.json", JSON_CONTENT_FAILED)
    with pytest.raises(ValueError):
        read_data(file)


def test_empty_txt_file():
    file = create_file("test.txt", "")
    with pytest.raises(ValueError):
        read_data(file)


def test_empty_json_file():
    file = create_file("test.json", "[]")
    with pytest.raises(ValueError):
        read_data(file)