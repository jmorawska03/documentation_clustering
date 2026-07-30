from parser.argument_parser import argument_parser
from data_loader import read_data
from parser.selection_parser import get_embedding, get_dimension_reduction
from embeddings.embedding_loader import load_embedding

parser = argument_parser()
data = read_data(parser.file)
embeddings = load_embedding(parser.model, data, lambda x: get_embedding(parser.model, x))
reduction, reduction_info = get_dimension_reduction(parser.reduction, embeddings, parser.n_components, parser.neighbors, parser.min_dist, parser.perplexity)
print(reduction.shape)
