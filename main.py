from argument_parser import argument_parser
from data_loader import read_data
from selection_parser import get_embedding

parser = argument_parser()
data = read_data(parser.file)
embedding = get_embedding(parser.model, data)
print(embedding.shape)